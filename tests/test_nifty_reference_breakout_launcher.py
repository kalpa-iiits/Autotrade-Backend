import asyncio
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Depth, OptionContract
from app.core.market import IST
from app.strategies.base import Tick
from app.strategies.builtin.nifty_reference_breakout_launcher import (
    NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY, NiftyReferenceBreakoutLauncher, crossed_levels, matching_pairs,
)
from app.strategies.builtin.reference_line_breakout import REFERENCE_LINE_BREAKOUT_KEY
from app.strategies.opening_option_pairs import NIFTY_SPOT
from tests.conftest import ACCOUNT, AUTH, run, runtime
from tests.test_arrow_broker import CATALOGUE
from tests.test_arrow_strategies import LocalArrow, connect_arrow


@pytest.mark.parametrize(("before", "after", "expected"), [
    (24_999, 25_000, (25_000,)),
    (25_000, 25_001, ()),
    (25_101, 24_999, (25_100, 25_050, 25_000)),
    (24_999, 25_101, (25_000, 25_050, 25_100)),
    (25_051, 25_050, (25_050,)),
    (25_050, 25_050, ()),
])
def test_crossed_levels(before, after, expected):
    assert crossed_levels(before, after) == expected


def test_selection_uses_exact_100_point_strikes_on_nearest_expiry():
    day = date(2026, 12, 28)
    expiry = day + timedelta(days=1)
    call = OptionContract("call", "CE", 24_900, expiry, 65)
    put = OptionContract("put", "PE", 25_300, expiry, 65)
    chain = [
        call, put,
        OptionContract("other strike", "CE", 24_800, expiry, 65),
        OptionContract("expired", "PE", 25_200, day - timedelta(days=1), 65),
        OptionContract("later expiry", "PE", 25_200, expiry + timedelta(days=7), 65),
    ]
    assert matching_pairs(chain, (25_000, 25_100), day) == {25_100: (call, put)}


def test_launches_at_1330_and_rounds_50_point_crossings_to_100():
    opening_at = datetime(2026, 12, 28, 13, 30, tzinfo=IST)
    expiry = opening_at.date() + timedelta(days=1)
    opening_pair = (
        OptionContract("25100CE", "CE", 25_100, expiry, 65),
        OptionContract("25500PE", "PE", 25_500, expiry, 65),
    )
    crossing_pair = (
        OptionContract("25200CE", "CE", 25_200, expiry, 65),
        OptionContract("25600PE", "PE", 25_600, expiry, 65),
    )
    state = {}
    ctx = SimpleNamespace(
        symbol=NIFTY_SPOT, strategy_state=state,
        option_contracts=AsyncMock(return_value=[*opening_pair, *crossing_pair]),
        launch_reference_breakouts=AsyncMock(),
        save_strategy_state=AsyncMock(side_effect=state.update),
    )
    strategy = NiftyReferenceBreakoutLauncher(NiftyReferenceBreakoutLauncher.Params(), ctx)

    async def scenario():
        await strategy.on_start()
        for second, price in [(-2, 25_299), (-1, 25_301)]:
            await strategy.on_tick(Tick(NIFTY_SPOT, price, opening_at + timedelta(seconds=second)))
        ctx.option_contracts.assert_not_awaited()

        await strategy.on_tick(Tick(NIFTY_SPOT, 25_332, opening_at))
        ctx.launch_reference_breakouts.assert_awaited_once_with({25_300: opening_pair}, opening_day=opening_at.date())
        await strategy.on_tick(Tick(NIFTY_SPOT, 25_351, opening_at + timedelta(seconds=1)))
        ctx.launch_reference_breakouts.assert_awaited_with({25_400: crossing_pair}, opening_day=None)

        await strategy.on_start()
        await strategy.on_tick(Tick(NIFTY_SPOT, 25_334, opening_at + timedelta(seconds=2)))
        assert ctx.launch_reference_breakouts.await_count == 2
        ctx.save_strategy_state.assert_awaited_once()

    asyncio.run(scenario())


def test_launcher_creates_and_starts_reference_breakouts_on_arrow(client, monkeypatch):
    call, put = "NFO:NIFTY29DEC26C24800", "NFO:NIFTY29DEC26P25200"
    template = next(line for line in CATALOGUE.splitlines() if "NIFTY29DEC26C24000" in line)
    catalogue = CATALOGUE + "\n".join([
        template.replace("24000", "24800").replace("48704", "48705"),
        template.replace("C24000", "P25200").replace(",CE,", ",PE,").replace("24000", "25200").replace("48704", "48706"),
    ]) + "\n"
    monkeypatch.setattr(LocalArrow, "get_instruments", lambda self: catalogue.encode())
    account_id, sdk, broker = connect_arrow(client, monkeypatch)
    monkeypatch.setattr(broker, "get_history", AsyncMock(return_value=[]))
    get_quotes = AsyncMock(side_effect=[
        {call: 120.25}, {call: 120.25, put: 112.5}, {call: 122.25, put: 118.5},
    ])
    monkeypatch.setattr(broker, "get_quotes", get_quotes)
    body = {"deployment_key": NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY, "symbol": NIFTY_SPOT, "timeframe": "1m"}
    assert client.post("/api/strategies", json=body | {"account_id": ACCOUNT}, headers=AUTH).status_code == 422
    created = client.post("/api/strategies", json=body | {"account_id": account_id}, headers=AUTH)
    assert created.status_code == 201, created.text
    launcher_id = created.json()["id"]
    assert client.post(f"/api/strategies/{launcher_id}/start", headers=AUTH).status_code == 200
    runner = client.app.state.strategy_runner
    now = datetime(2026, 12, 28, 13, 29, 59, tzinfo=IST)

    async def tick(price, second):
        await runner.on_tick(account_id, NIFTY_SPOT, price, at=now + timedelta(seconds=second))
        await runner.drain()

    def children():
        response = client.get("/api/strategies", params={"account_id": account_id}, headers=AUTH)
        return [row for row in response.json()["strategies"] if row["deployment_key"] == REFERENCE_LINE_BREAKOUT_KEY]

    run(client, tick, 24_999, 0)
    run(client, tick, 25_012, 1)
    assert not children()  # The first quote response had only one premium.
    run(client, tick, 24_999, 2)
    first = children()
    assert {row["symbol"]: (row["status"], row["params"]["reference_price"], row["lot_size"])
            for row in first} == {
        call: ("running", 120.25, 65), put: ("running", 112.5, 65),
    }
    assert not sdk.orders
    assert {call, put} <= broker._symbols

    run(client, tick, 25_001, 3)
    repeated = children()
    assert len({row["id"] for row in repeated}) == 4
    assert sorted(row["params"]["reference_price"] for row in repeated if row["symbol"] == call) == [120.25, 122.25]
    assert sorted(row["params"]["reference_price"] for row in repeated if row["symbol"] == put) == [112.5, 118.5]
    assert get_quotes.await_count == 3

    assert client.post(f"/api/strategies/{launcher_id}/stop", headers=AUTH).status_code == 200
    assert all(row["status"] == "running" for row in children())

    depth = AsyncMock(return_value=Depth(120.2, 120.3))
    monkeypatch.setattr(broker, "get_depth", depth)
    service = runtime(client, account_id).service

    async def cross_option_reference():
        async def option_tick(price, second):
            await runner.on_tick(account_id, call, price, at=now + timedelta(seconds=second))
            await runner.drain()

        await option_tick(120.2, 4)
        await option_tick(120.3, 5)
        entry, = sdk.orders
        entry.update(orderStatus="COMPLETE", cumulativeFillQty="65", averagePrice="120.3")
        await service.resync()
        await runner.drain()
        depth.return_value = Depth(122.2, 122.3)
        await option_tick(122.3, 6)

    run(client, cross_option_reference)
    assert [(buy["symbol"], str(buy["transaction_type"]), buy["quantity"]) for buy in sdk.calls] == [
        (call.split(":")[1], "B", 65), (call.split(":")[1], "B", 65),
    ], [client.get(f"/api/strategies/{row['id']}/signals", headers=AUTH).json() for row in repeated]

    put_instance = next(row for row in repeated if row["symbol"] == put)
    path = f"/api/strategies/{put_instance['id']}"
    assert client.post(f"{path}/stop", headers=AUTH).status_code == 200
    monkeypatch.setattr(broker, "get_funds", AsyncMock(return_value={"cash": None}))
    updated = client.patch(path, headers=AUTH, json={"reference_price": 123.45})
    assert updated.status_code == 200, updated.text
    assert updated.json()["params"]["reference_price"] == 123.45
