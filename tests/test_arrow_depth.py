import asyncio
import json
import ssl
import struct
from threading import RLock
from types import SimpleNamespace
from time import time, time_ns

import zstandard

from app.brokers.arrow_depth import ArrowDepthFeed, ArrowSocket
from app.brokers.base import Depth
from app.brokers.fyers import FYERS_NSE_FO_MASTER, FyersBroker, resolve_arrow_tokens
from tests.test_fyers import FakeModel, FakeSocket


def test_arrow_depth_through_fyers_with_sdk_packets(monkeypatch, tmp_path):
    future = "NSE:NIFTY26DECFUT"
    equity = "NSE:SBIN-EQ"
    index = "NSE:NIFTY50-INDEX"

    async def run():
        loop = asyncio.get_running_loop()
        sockets = []
        sent = asyncio.Queue()
        downloads = []

        async def master(url):
            downloads.append(url)
            symbol = future if url == FYERS_NSE_FO_MASTER else equity
            # Reuse a token across segments to exercise the full exchange/token key.
            return f",,,,,,,,,{symbol},,,3045\n"

        def connect(socket):
            sockets.append(socket)
            socket.ws = SimpleNamespace(
                sock=SimpleNamespace(connected=True),
                send=lambda payload: loop.call_soon_threadsafe(sent.put_nowait, json.loads(payload)),
                close=lambda: None,
            )
            socket._on_open(socket.ws)

        def packet(segment, bid, ask, timestamp=None):
            data = bytearray(196)
            struct.pack_into("<hBBi", data, 0, 196, 2, segment, 3045)
            struct.pack_into("<i", data, 72, bid)
            struct.pack_into("<i", data, 92, ask)
            struct.pack_into("<i", data, 112, 25)
            struct.pack_into("<i", data, 132, 50)
            struct.pack_into("<Q", data, 180, timestamp if timestamp is not None else time_ns())
            sockets[0]._on_message(sockets[0].ws, zstandard.ZstdCompressor().compress(data))

        monkeypatch.setattr("app.brokers.fyers._exchange_tokens", {})
        monkeypatch.setattr("app.brokers.fyers._download_master", master)
        monkeypatch.setattr(ArrowSocket, "connect", connect)
        monkeypatch.setattr(ArrowSocket, "_start_read_timer", lambda _: None)
        feed = ArrowDepthFeed("app-id", "token", resolve_arrow_tokens)
        broker = FyersBroker(
            client_id="account", access_token="token", log_dir=str(tmp_path), model=FakeModel(),
            data_socket_factory=FakeSocket, order_socket_factory=FakeSocket, arrow_depth=feed,
        )
        await broker.start()
        try:
            await broker.subscribe([future, index, equity])
            subscription = {
                "code": "sub", "mode": "full", "latency": 50,
                "symIds": [{"exch_seg": 0, "ids": [3045]}, {"exch_seg": 1, "ids": [3045]}],
            }
            assert await asyncio.wait_for(sent.get(), 1) == subscription
            assert len(downloads) == 2
            assert sockets[0]._run_forever_kwargs("wss://socket.arrow.trade")["sslopt"] == {
                "cert_reqs": ssl.CERT_REQUIRED, "check_hostname": True,
            }

            await broker._apply_market_update(
                {"symbol": future, "ltp": 99, "bid_price": 98, "ask_price": 100},
                broker._data_generation, asyncio.get_running_loop().time(),
            )
            packet(0, 80125, 80175)
            packet(1, 10025, 10075)
            assert broker.stream_depth_snapshot(equity) == Depth(801.25, 801.75)
            quote = await broker.get_depth(future)
            assert quote == Depth(100.25, 100.75)
            assert (quote.bid_quantity, quote.ask_quantity) == (25, 50)
            assert broker.health()["arrow_depth"]["quotes_received"] == 2

            packet(1, 0, 0)
            assert broker.stream_depth_snapshot(future) == Depth(98, 100)
            packet(1, 10025, 10075, time_ns() - 5_000_000_000)
            assert broker.stream_depth_snapshot(future) == Depth(98, 100)

            socket = sockets[0]
            socket.config.enable_reconnect = False
            socket._on_close(socket.ws)
            assert broker.stream_depth_snapshot(equity) is None
            socket._on_open(socket.ws)
            assert await asyncio.wait_for(sent.get(), 1) == subscription
            assert len(downloads) == 2
            await broker.unsubscribe([future])
            assert await asyncio.wait_for(sent.get(), 1) == {
                "code": "unsub", "mode": "full", "symIds": [{"exch_seg": 1, "ids": [3045]}],
            }
            packet(1, 10025, 10075)
            assert broker.stream_depth_snapshot(future) is None
        finally:
            await broker.stop()
        assert not broker.health()["arrow_depth"]["connected"]

    asyncio.run(run())


def test_standalone_arrow_index_uses_latest_server_timestamp():
    index = "NSE:NIFTY50-INDEX"
    token = (1, 26000)
    feed = ArrowDepthFeed("app", "token", None, lambda *args: None)
    feed._connected = True
    feed._wanted = {index}
    feed._active[token] = index
    tick = {"exch_seg": token[0], "token": token[1], "bid_px": [0], "ask_px": [0],
            "ltp": 2_500_025, "ts": 1_800_000_000_500_000_000}
    feed._on_tick(tick)
    assert feed.index_snapshot(index) == (25_000.25, 1_800_000_000)
    assert feed.snapshot(index, 1) is None
    feed._on_tick(tick | {"ltp": 2_499_900, "ts": tick["ts"] - 1})
    assert feed.index_snapshot(index) == (25_000.25, 1_800_000_000)
    asyncio.run(feed.stop())
    assert feed.index_snapshot(index) is None


def test_arrow_book_updates_do_not_republish_a_trade():
    symbol = "NFO:NIFTY22DEC26C25400"
    trades = []
    feed = ArrowDepthFeed("app", "token", None, lambda *args: trades.append(args))
    feed._connected = True
    feed._wanted = {symbol}
    feed._active[(1, 123)] = symbol
    packet = {
        "exch_seg": 1, "token": 123, "bid_px": [26525], "ask_px": [26535],
        "bid_size": [65], "ask_size": [65], "ltp": 26530,
        "ltt": int(time()), "volume": 10_000,
    }
    feed._on_tick(packet)
    feed._on_tick(packet | {"bid_px": [26520]})
    assert trades == []
    assert feed.snapshot(symbol, 1).bid == 265.20

    trade = packet | {"volume": 10_065, "ltp": 26540}
    feed._on_tick(trade)
    feed._on_tick(trade | {"bid_px": [26515]})
    feed._on_tick(packet | {"volume": 10_130, "ltt": packet["ltt"] - 1})
    assert [(s, price, traded, volume) for s, price, _, traded, volume in trades] == [
        (symbol, 265.40, packet["ltt"], 10_065),
    ]
    feed._on_tick(trade | {"volume": 10_130})
    assert len(trades) == 2  # Another fill at the same price and second is a new trade.


def test_arrow_retries_subscription_send_and_only_unconfirmed_books(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()
        subscriptions = asyncio.Queue()
        symbols = {"CE": (1, 123), "PE": (1, 456)}

        async def resolve(wanted):
            return {s: symbols[s] for s in wanted}

        class Socket:
            subscription_lock = RLock()

            def __init__(self, _config):
                self.attempt = 0

            def connect(self):
                self.on_connect()

            def connected(self):
                return True

            def disconnect(self):
                pass

            def subscribe_by_segment(self, _mode, segments, *, latency):
                assert latency == 50
                self.attempt += 1
                loop.call_soon_threadsafe(subscriptions.put_nowait, segments)
                if self.attempt == 1:
                    raise ConnectionError("simulated send failure")
                if self.attempt == 2:
                    self.on_full_tick({
                        "exch_seg": 1, "token": 123, "bid_px": [10000], "ask_px": [10100],
                        "bid_size": [65], "ask_size": [65], "ltp": 10050,
                    })
                    self.on_response({"request_type": 0, "error_code": "E_PARTIAL", "error_count": 1})
                else:
                    self.on_response({"request_type": 0, "error_code": "SUCCESS", "error_count": 0})

        monkeypatch.setattr("app.brokers.arrow_depth.ArrowSocket", Socket)
        monkeypatch.setattr("app.brokers.arrow_depth.SUBSCRIPTION_RETRY_SECONDS", 0.01)
        feed = ArrowDepthFeed("app", "token", resolve, lambda *_: None)
        feed.watch(set(symbols))
        try:
            assert await asyncio.wait_for(subscriptions.get(), 1) == {1: [123, 456]}
            assert await asyncio.wait_for(subscriptions.get(), 1) == {1: [123, 456]}
            assert await asyncio.wait_for(subscriptions.get(), 1) == {1: [456]}
            await asyncio.sleep(0.05)
            assert subscriptions.empty()
            assert feed.health()["error"] is None
        finally:
            await feed.stop()

    asyncio.run(run())
