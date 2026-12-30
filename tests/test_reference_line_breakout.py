import asyncio
import csv
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.market import IST
from app.strategies.base import Tick
from app.strategies.builtin.reference_line_breakout import (
    STOP_REASON, TARGET_REASON, ReferenceLineBreakout,
)
from tests.conftest import ACCOUNT, AUTH, run, runtime


def test_reference_price_is_required_and_editable(client, monkeypatch):
    key = "reference-line-breakout"
    catalog = client.get(f"/api/strategies/catalog/{key}", headers=AUTH)
    assert catalog.status_code == 200
    assert catalog.json()["reference_price"] is None
    assert catalog.json()["max_orders_per_day"] == 100

    body = {"deployment_key": key, "account_id": ACCOUNT, "symbol": "NSE:SBIN-EQ", "timeframe": "1m"}
    assert client.post("/api/strategies", json=body, headers=AUTH).status_code == 422
    assert client.post("/api/strategies", json=body | {"reference_price": 0}, headers=AUTH).status_code == 422

    created = client.post("/api/strategies", json=body | {"reference_price": 100.25}, headers=AUTH)
    assert created.status_code == 201, created.text
    assert created.json()["params"]["reference_price"] == 100.25
    instance_id = created.json()["id"]
    updated = client.patch(f"/api/strategies/{instance_id}", json={"reference_price": 101.5}, headers=AUTH)
    assert updated.status_code == 200, updated.text
    assert updated.json()["params"]["reference_price"] == 101.5

    today = datetime.now(IST).date()
    day = today - timedelta(days=today.weekday() + 7)
    performance = f"/api/strategies/catalog/{key}/performance"
    query = {"account_id": ACCOUNT, "symbol": body["symbol"], "timeframe": "1m", "start": day, "end": day}
    assert client.get(performance, params=query, headers=AUTH).status_code == 422
    tested = client.get(performance, params=query | {"reference_price": 101.5}, headers=AUTH)
    assert tested.status_code == 200, tested.text
    assert tested.json()["reference_price"] == 101.5

    start = datetime(2026, 12, 28, 10, tzinfo=IST)
    monkeypatch.setattr("app.strategies.runner.utcnow", lambda: start)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text
    runner = client.app.state.strategy_runner
    broker = runtime(client).service.broker
    symbol = body["symbol"]

    async def replay():
        prices = [(101, 101), (102, 103), (102.51, 102.51), (102.5, 102.5)]
        for second, (tick_price, fill_price) in enumerate(prices):
            broker.prices[symbol] = fill_price
            await runner.on_tick(ACCOUNT, symbol, tick_price, at=start + timedelta(seconds=second))
            await runner.drain()
            assert len(broker.orders) == (0, 1, 1, 2)[second]

    run(client, replay)
    assert symbol not in broker.positions


def test_five_second_tester_replays_saved_candles_and_fills(client, monkeypatch, tmp_path):
    key = "reference-line-breakout"
    catalog = client.get(f"/api/strategies/catalog/{key}", headers=AUTH).json()
    assert "5s" in catalog["timeframes"]
    assert catalog["backtest_native_five_second"]

    today = datetime.now(IST).date()
    day = today - timedelta(days=today.weekday() + 7)
    symbol = "NSE:SBIN-EQ"
    start = datetime.combine(day, datetime.min.time(), IST).replace(hour=10)
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    history = tmp_path / f"{day.isoformat()}_5s"
    history.mkdir()
    with (history / "SBIN-EQ.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["timestamp", "open", "high", "low", "close"])
        bars = [
            (99, 102, 99, 102), (103, 183, 103, 183), (181, 181, 99, 99),
            (101, 101, 101, 101), (102, 102, 101.5, 101.5), (97, 97, 97, 97),
        ]
        for index, bar in enumerate(bars):
            writer.writerow([int(start.timestamp()) + 5 * index, *bar])

    path = f"/api/strategies/catalog/{key}/performance"
    query = {
        "account_id": ACCOUNT, "symbol": symbol, "timeframe": "5s", "start": day, "end": day,
        "reference_price": 100, "size_mode": "fixed", "quantity": 1,
    }
    response = client.get(path, params=query, headers=AUTH)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["timeframe"] == "5s"
    assert result["candles"] == len(bars)
    assert result["reference_price"] == 100
    assert [(t["entry_price"], t["exit_price"], t["exit_reason"]) for t in result["trades"]] == [
        (103, 181, TARGET_REASON),
        (102, 97, STOP_REASON),
    ]
    assert client.get(path, params=query | {"symbol": "NSE:TEST-EQ"}, headers=AUTH).status_code == 422


@pytest.mark.parametrize(("boundary", "reason"), [(102.5, STOP_REASON), (183.0, TARGET_REASON)])
def test_entry_requires_crossing_and_exit_uses_average_fill(boundary, reason):
    async def replay():
        ctx = SimpleNamespace(
            symbol="NSE:SBIN-EQ", position=0, order_pending=False, buy=AsyncMock(),
            symbol_entry_fill=lambda symbol: (103.0, 0), close_position=AsyncMock(),
        )
        strategy = ReferenceLineBreakout(ReferenceLineBreakout.Params(reference_price=100), ctx)
        await strategy.on_start()
        now = datetime(2026, 12, 28, 10, tzinfo=IST)

        async def tick(price):
            nonlocal now
            now += timedelta(seconds=1)
            await strategy.on_tick(Tick(ctx.symbol, price, now))

        for price in (102, 100, 102, 99, 100):
            await tick(price)
        ctx.buy.assert_not_awaited()
        await tick(101)
        ctx.buy.assert_awaited_once()

        ctx.position = 1
        await tick(103)
        ctx.close_position.assert_not_awaited()
        await tick(boundary)
        ctx.close_position.assert_awaited_once_with(ctx.symbol, 1, reason, product=None)

        ctx.position = 0
        await tick(102)
        ctx.buy.assert_awaited_once()
        await tick(99)
        await tick(101)
        assert ctx.buy.await_count == 2

    asyncio.run(replay())
