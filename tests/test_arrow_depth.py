import asyncio
import json
import ssl
import struct
from types import SimpleNamespace
from time import time_ns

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
