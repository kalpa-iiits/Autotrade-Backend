import asyncio
import json
import struct
from datetime import datetime, time, timedelta

import pytest
from starlette.websockets import WebSocketDisconnect

from app.brokers.base import Depth, OptionContract, OrderError
from app.brokers.zerodha import ZerodhaBroker
from app.orders.schemas import Order, OrderType, Side
from app.strategies.builtin import manual_trading
from tests.conftest import AUTH, TOKEN, add_user, run
from tests.test_arrow_strategies import CALL, connect_arrow
from tests.test_zerodha import FakeConnect, FakeKite, until


@pytest.mark.parametrize(("price", "reason", "exit_limit"), [(94, "stop-loss", 91.15), (108, "take-profit", 104.75)])
def test_manual_buy_uses_stream_depth_and_protects_the_fill(client, monkeypatch, price, reason, exit_limit):
    account_id, sdk, broker = connect_arrow(client, monkeypatch)
    runner = client.app.state.strategy_runner
    monkeypatch.setattr(runner.settings, "option_reprice_interval", 5.0)
    path = f"/api/accounts/{account_id}"
    day = datetime.now(manual_trading.IST).date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    market_time = datetime.combine(day, time(10), tzinfo=manual_trading.IST)
    monkeypatch.setattr(manual_trading, "utcnow", lambda: market_time)
    depth = None

    async def catalogue():
        return {"NIFTY": [OptionContract(CALL, "CE", 24_000, day, 65)]}

    monkeypatch.setattr(broker, "get_option_catalogue", catalogue)
    monkeypatch.setattr(broker, "stream_depth_snapshot", lambda *_args, **_kwargs: depth)
    form = {"symbol": CALL, "side": "CE", "lots": 1, "stop_loss_points": 5, "take_profit_points": 8}
    prepared = client.post(f"{path}/manual-trading/prepare", headers=AUTH, json=form)
    assert prepared.status_code == 200, prepared.text
    config = prepared.json()
    assert config["running"] and config["quantity"] == 65
    assert CALL in broker._symbols
    inst = runner.running[config["instance_id"]]

    async def tick(value):
        await runner.on_tick(account_id, CALL, value, at=market_time)
        await runner.drain()

    run(client, tick, 100)
    assert sdk.calls == []
    with client.websocket_connect(f"{path}/ws/manual-trading?token={TOKEN}") as socket:
        assert socket.receive_json()["type"] == "welcome"
        command = {
            "action": "buy", "request_id": "test-buy", "instance_id": inst.id, "revision": config["revision"],
        }
        socket.send_json(command)
        assert "fresh two-sided" in socket.receive_json()["error"]
        depth = Depth(bid=99.95, ask=100, source="stream", age_ms=0, bid_quantity=65, ask_quantity=65)
        with monkeypatch.context() as entry:
            def forbid_rest_price(*_args, **_kwargs):
                raise OrderError("Entry must use the streamed quote")

            entry.setattr(sdk, "get_quote", forbid_rest_price)
            socket.send_json(command | {"request_id": "valid-buy"})
            ack = socket.receive_json()
        assert ack["outcome"] == "placed", ack
        assert 0 <= ack["dispatch_ms"] <= ack["sdk_start_ms"] <= ack["broker_reply_ms"]
        assert len(sdk.calls) == 1
        assert sdk.calls[0]["price"] == 100
        assert sdk.calls[0]["quantity"] == 65
        assert str(sdk.calls[0]["transaction_type"]) == "B"

        socket.send_json(command | {"request_id": "valid-buy"})
        assert "already processed" in socket.receive_json()["error"]
        socket.send_json(command | {"request_id": "duplicate-buy"})
        assert "already has" in socket.receive_json()["error"]

    async def fill():
        sdk.orders[0] |= {"orderStatus": "COMPLETE", "cumulativeFillQty": "65", "averagePrice": "100"}
        broker._socket.on_order_update(dict(sdk.orders[0]))
        for _ in range(100):
            if inst.position == 65:
                return
            await asyncio.sleep(0.01)
        pytest.fail("The runner did not apply the broker fill")

    run(client, fill)
    assert client.post(f"{path}/manual-trading/prepare", headers=AUTH, json=form | {
        "stop_loss_points": 10,
    }).status_code == 409
    with client.websocket_connect(f"{path}/ws/tickers?token={TOKEN}") as quotes:
        assert quotes.receive_json()["type"] == "welcome"
        quotes.send_json({"action": "subscribe", "symbols": [CALL], "include_depth": True})
        assert quotes.receive_json()["type"] == "ack"
        message = quotes.receive_json()
        assert message["type"] == "bbo" and message["depth"]["ask"] == 100

    assert CALL in broker._symbols
    depth = Depth(bid=price, ask=price + 0.05, source="stream", age_ms=0)
    run(client, tick, price)
    assert len(sdk.calls) == 2
    assert str(sdk.calls[-1]["transaction_type"]) == "S"
    assert sdk.calls[-1]["quantity"] == 65
    assert sdk.calls[-1]["price"] == pytest.approx(exit_limit)
    signals = client.get(f"/api/strategies/{inst.id}/signals", headers=AUTH).json()
    buy = next(signal for signal in signals if signal["reason"] == "Manual option buy")
    assert buy["timings"]["phase"] == "entry"
    assert buy["timings"]["dispatch_target_ms"] == 1.0
    assert any(signal["reason"] == f"Manual trading {reason}" for signal in signals)
    latency = client.get(f"/api/strategies/{inst.id}/latency", headers=AUTH).json()
    assert latency["submit"]["samples"] >= 1


def test_manual_trading_socket_checks_account_owner(client, monkeypatch):
    account_id, _, _ = connect_arrow(client, monkeypatch)
    add_user(client, "other", token="other-token", paper=False)
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(
        f"/api/accounts/{account_id}/ws/manual-trading?token=other-token",
    ):
        pass


def test_zerodha_manual_trading_uses_kite_depth_for_buy_and_protection(client, monkeypatch):
    symbol, token = "NFO:NIFTY26DEC24000CE", (48704 << 8) | 2
    net_positions = []
    day = datetime.now(manual_trading.IST).date() + timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    market_time = datetime.combine(day, time(10), tzinfo=manual_trading.IST)
    monkeypatch.setattr(manual_trading, "utcnow", lambda: market_time)

    class OptionKite(FakeKite):
        def instruments(self, exchange):
            assert exchange == "NFO"
            return [{"name": "NIFTY", "tradingsymbol": symbol.split(":")[1], "instrument_type": "CE",
                     "expiry": day, "strike": 24000, "lot_size": 65, "tick_size": 0.05}]

        def ltp(self, symbols):
            return {symbol: {"instrument_token": token, "last_price": 100}} if symbol in symbols else {}

        def positions(self):
            return {"net": net_positions.copy()}

        def orders(self):
            return []

        def quote(self, symbols):
            pytest.fail(f"Unexpected quote REST lookup for {symbols}")

    kite, connect = OptionKite(), FakeConnect()
    broker = ZerodhaBroker("test-key", "test-token", kite=kite, connect=connect)
    monkeypatch.setattr("app.accounts.registry.create_broker", lambda *args, **kwargs: broker)
    created = client.post("/api/accounts", headers=AUTH, json={
        "broker": "zerodha", "label": "Mock Kite",
        "credentials": {"api_key": "test-key", "api_secret": "test-secret"},
    })
    assert created.status_code == 201, created.text
    path = f"/api/accounts/{created.json()['id']}"
    spec = client.get(f"{path}/manual-trading/tick-size", params={"symbol": symbol}, headers=AUTH)
    assert spec.status_code == 200, spec.text
    assert spec.json() == {"tick_size": 0.05}
    prepared = client.post(f"{path}/manual-trading/prepare", headers=AUTH, json={
        "symbol": symbol, "side": "CE", "lots": 1, "stop_loss_points": 5, "take_profit_points": 8,
    })
    assert prepared.status_code == 200, prepared.text
    config = prepared.json()
    runner = client.app.state.strategy_runner
    monkeypatch.setattr(runner.settings, "option_exit_max_buffer_pct", 8.0)
    # Keep the single replayed WebSocket book fresh through the exit repricer's next check.
    monkeypatch.setattr(runner.settings, "option_exit_stream_bbo_max_age", 2.0)
    inst = runner.running[config["instance_id"]]
    run(client, until, lambda: connect.ws is not None and {"a": "mode", "v": ["full", [token]]} in connect.ws.sent)

    def packet(ltp, bid, ask):
        payload = bytearray(184)
        struct.pack_into(">II", payload, 0, token, round(ltp * 100))
        struct.pack_into(">II", payload, 64, 65, round(bid * 100))
        struct.pack_into(">II", payload, 124, 130, round(ask * 100))
        return struct.pack(">HH", 1, len(payload)) + payload

    with client.websocket_connect(f"{path}/ws/tickers?token={TOKEN}") as quotes:
        assert quotes.receive_json()["broker"] == "zerodha"
        quotes.send_json({"action": "subscribe", "symbols": [symbol], "include_depth": True})
        assert quotes.receive_json()["type"] == "ack"
        run(client, connect.ws.frames.put, packet(100, 99.95, 100.05))
        tick = quotes.receive_json()
        book = quotes.receive_json()
        assert tick["ltp"] == 100
        assert book["depth"]["bid"] == 99.95
        assert book["depth"]["ask"] == 100.05
        assert book["depth"]["ask_quantity"] == 130

    with client.websocket_connect(f"{path}/ws/manual-trading?token={TOKEN}") as orders:
        assert orders.receive_json()["broker"] == "zerodha"
        command = {"action": "buy", "instance_id": inst.id, "revision": config["revision"]}
        external = {"exchange": "NFO", "tradingsymbol": "NIFTY26DEC24200CE", "quantity": 130, "average_price": 99}
        net_positions[:] = [external]
        orders.send_json(command | {"request_id": "ce-already-open"})
        assert "A CE position is already open" in orders.receive_json()["error"]

        net_positions[:] = [external | {"tradingsymbol": "NIFTY26DEC24200PE"}]
        with monkeypatch.context() as pending:
            async def get_orders():
                return [Order(symbol="NFO:NIFTY26DEC24200CE", side=Side.BUY, quantity=65, order_type=OrderType.LIMIT)]

            pending.setattr(broker, "get_orders", get_orders)
            orders.send_json(command | {"request_id": "ce-already-pending"})
            assert "A CE order is already in progress" in orders.receive_json()["error"]
        assert kite.placed == []

        orders.send_json(command | {"request_id": "kite-buy"})
        ack = orders.receive_json()
        assert ack["outcome"] == "placed", ack
        assert 0 <= ack["dispatch_ms"] <= ack["broker_reply_ms"]
        assert kite.placed[0]["price"] == 100.05
        assert kite.placed[0]["quantity"] == 65
        assert kite.placed[0]["product"] == "MIS"

    def fill_order(order_id, submitted):
        update = {
            "order_id": order_id, "exchange": submitted["exchange"], "tradingsymbol": submitted["tradingsymbol"],
            "product": submitted["product"], "transaction_type": submitted["transaction_type"],
            "quantity": submitted["quantity"], "filled_quantity": submitted["quantity"],
            "order_type": submitted["order_type"], "price": submitted["price"],
            "average_price": submitted["price"], "status": "COMPLETE", "tag": submitted["tag"],
        }
        run(client, connect.ws.frames.put, json.dumps({"type": "order", "data": update}))

    fill_order(ack["order_id"], kite.placed[0])
    run(client, until, lambda: inst.position == 65)
    run(client, connect.ws.frames.put, packet(94, 93.95, 94.05))
    run(client, until, lambda: len(kite.placed) == 2)
    assert kite.placed[1]["transaction_type"] == "SELL"
    assert kite.placed[1]["quantity"] == 65
    assert kite.placed[1]["product"] == "MIS"
    assert kite.placed[1]["price"] == pytest.approx(91.10)
    run(client, until, lambda: inst.pending_order_id is not None)
    run(client, connect.ws.frames.put, packet(90, 89.95, 91))
    run(client, until, lambda: bool(kite.modified))
    assert kite.modified[-1][1]["price"] == pytest.approx(87.25)
    fill_order(inst.pending_order_id, kite.placed[1] | {"price": 87.25})
    run(client, until, lambda: inst.position == 0 and inst.pending_order_id is None)
