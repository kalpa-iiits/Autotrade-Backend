from datetime import date, datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Depth, OptionContract
from app.core.market import IST
from app.strategies.builtin.nifty_reference_breakout_launcher import (
    NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY, crossed_levels, matching_pairs,
)
from app.strategies.builtin.reference_line_breakout import REFERENCE_LINE_BREAKOUT_KEY
from app.strategies.opening_option_pairs import NIFTY_SPOT
from tests.conftest import ACCOUNT, AUTH, run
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


def test_selection_uses_exact_50_point_strikes_on_nearest_expiry():
    day = date(2026, 12, 28)
    expiry = day + timedelta(days=1)
    call = OptionContract("call", "CE", 24_850, expiry, 65)
    put = OptionContract("put", "PE", 25_250, expiry, 65)
    chain = [
        call, put,
        OptionContract("other strike", "CE", 24_800, expiry, 65),
        OptionContract("expired", "PE", 25_200, day - timedelta(days=1), 65),
        OptionContract("later expiry", "PE", 25_200, expiry + timedelta(days=7), 65),
    ]
    assert matching_pairs(chain, (25_000, 25_050), day) == {25_050: (call, put)}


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
    get_quotes = AsyncMock(side_effect=[{call: 120.25}, {call: 120.25, put: 112.5}])
    monkeypatch.setattr(broker, "get_quotes", get_quotes)
    body = {"deployment_key": NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY, "symbol": NIFTY_SPOT, "timeframe": "1m"}
    assert client.post("/api/strategies", json=body | {"account_id": ACCOUNT}, headers=AUTH).status_code == 422
    created = client.post("/api/strategies", json=body | {"account_id": account_id}, headers=AUTH)
    assert created.status_code == 201, created.text
    launcher_id = created.json()["id"]
    assert client.post(f"/api/strategies/{launcher_id}/start", headers=AUTH).status_code == 200
    runner = client.app.state.strategy_runner
    now = datetime(2026, 12, 28, 10, tzinfo=IST)

    async def tick(price, second):
        await runner.on_tick(account_id, NIFTY_SPOT, price, at=now + timedelta(seconds=second))
        await runner.drain()

    def children():
        response = client.get("/api/strategies", params={"account_id": account_id}, headers=AUTH)
        return {row["symbol"]: row for row in response.json()["strategies"]
                if row["deployment_key"] == REFERENCE_LINE_BREAKOUT_KEY}

    run(client, tick, 24_999, 0)
    run(client, tick, 25_001, 1)
    assert not children()  # The first quote response had only one premium.
    run(client, tick, 24_999, 2)
    first = children()
    assert {symbol: (row["status"], row["params"]["reference_price"], row["lot_size"])
            for symbol, row in first.items()} == {
        call: ("running", 120.25, 65), put: ("running", 112.5, 65),
    }
    assert not sdk.orders
    assert {call, put} <= broker._symbols

    run(client, tick, 25_001, 3)
    assert {symbol: row["id"] for symbol, row in children().items()} == {
        symbol: row["id"] for symbol, row in first.items()
    }
    assert get_quotes.await_count == 2

    assert client.post(f"/api/strategies/{launcher_id}/stop", headers=AUTH).status_code == 200
    assert all(row["status"] == "running" for row in children().values())

    monkeypatch.setattr(broker, "get_depth", AsyncMock(return_value=Depth(120.2, 120.3)))

    async def cross_option_reference():
        for second, price in enumerate((120.2, 120.3), start=4):
            await runner.on_tick(account_id, call, price, at=now + timedelta(seconds=second))
            await runner.drain()

    run(client, cross_option_reference)
    buy, = sdk.calls
    assert (buy["symbol"], str(buy["transaction_type"]), buy["quantity"]) == (call.split(":")[1], "B", 65)
