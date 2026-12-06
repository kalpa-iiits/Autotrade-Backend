import asyncio
from dataclasses import replace
from datetime import time, timedelta

import pytest

from app.orders.schemas import Product, Side
from app.strategies.backtest import Simulation
from app.strategies.builtin.nifty_immediate_100_reversal_atm_options import NiftyImmediate100ReversalATMOptions
from app.strategies.deployments import DEPLOYMENTS
from tests.conftest import run
from tests.test_nifty_opening_close_fyers import CE, NIFTY, opening_close_fyers_session
from tests.test_nifty_opening_close_reversal_atm_options import (
    REFERENCE_READY,
    OptionContext,
    observe_opening_candle,
    send_tick,
)
from tests.test_nifty_opening_close_reversal_replay import SYMBOL, session


def test_immediate_100_and_opening_close_trade_independently_on_the_same_fyers_account(
    empty_client, opening_close_fyers_session,
):
    auth, opening_id, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    runner = empty_client.app.state.strategy_runner
    account_id = runner.running[opening_id].account_id
    response = empty_client.post("/api/strategies", headers=auth, json={
        "deployment_key": "nifty-immediate-100-reversal-atm-options",
        "account_id": account_id,
        "symbol": NIFTY,
        "timeframe": "1m",
    })
    assert response.status_code == 201, response.text
    second_id = response.json()["id"]
    response = empty_client.post(f"/api/strategies/{second_id}/start", headers=auth)
    assert response.status_code == 200, response.text

    async def session():
        at = await warm_open(25_800.0)
        await market_tick(at, 25_800.05)
        upper_pair = {"NSE:NIFTY26D0825850CE", "NSE:NIFTY26D0825850PE"}
        lower_pair = {"NSE:NIFTY26D0825750CE", "NSE:NIFTY26D0825750PE"}
        second_ce = "NSE:NIFTY26D0825850CE"
        assert upper_pair | lower_pair <= broker.subscribed
        await market_tick(at + timedelta(seconds=1), 25_900.0)
        assert [(order.side, order.symbol) for order in await broker.get_orders()] == [(Side.BUY, CE)]
        await market_tick(at + timedelta(seconds=2), 25_900.05)
        assert broker.option_unsubscriptions == lower_pair
        assert await broker.get_position_quantity(CE, Product.INTRADAY) == 65
        assert await broker.get_position_quantity(second_ce, Product.INTRADAY) == 65

        await market_tick(at + timedelta(seconds=3), 25_918.05)
        await market_tick(at + timedelta(seconds=4), 25_917.05)
        await market_tick(at + timedelta(seconds=5), 25_920.0)
        assert [(order.side, order.symbol) for order in await broker.get_orders()] == [
            (Side.BUY, CE), (Side.BUY, second_ce), (Side.SELL, second_ce),
        ]
        assert await broker.get_position_quantity(CE, Product.INTRADAY) == 65

    run(empty_client, session)


def test_immediate_100_skips_an_atm_pair_shared_with_the_opening_reference():
    async def scenario():
        ctx = OptionContext()
        strategy = NiftyImmediate100ReversalATMOptions(NiftyImmediate100ReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await send_tick(strategy, ctx, REFERENCE_READY, 25_101.0)
            assert ctx.orders == []
            assert any("no distinct ATM pair" in message for message in ctx.logs)
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("path, expected", [
    ("high_first", [("LONG", 25_100.05, 25_117.05), ("SHORT", 25_099.95, 25_000)]),
    ("low_first", [("SHORT", 24_899.95, 24_882.95), ("LONG", 24_900.05, 25_000)]),
])
def test_immediate_100_uses_first_touch_and_replays_each_segment_once(path, expected):
    deployment = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-immediate-100-reversal-atm-options")
    deployment = replace(deployment, params=deployment.params.model_copy(update={"replay_path": path}))
    sim = Simulation(deployment, SYMBOL, "1m", daily=[])
    bars = list(session({time(9, 20): (25_000, 25_118.10, 24_881.90, 25_000)}))
    asyncio.run(sim.run(bars))

    assert [(t.direction, t.entry_price, t.exit_price) for t in sim.trades] == expected
    assert [t.exit_reason for t in sim.trades] == ["TRADE_SL", "EOD"]


def test_immediate_100_gap_uses_open_fill_and_keeps_fixed_threshold():
    deployment = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-immediate-100-reversal-atm-options")
    sim = Simulation(deployment, SYMBOL, "1m", daily=[])
    bars = list(session({
        time(9, 20): (25_000, 25_099.95, 24_900.05, 25_000),
        time(9, 21): (25_120, 25_125, 25_099.95, 25_099.95),
    }))
    asyncio.run(sim.run(bars))

    assert [(t.direction, t.entry_price, t.exit_price, t.exit_reason) for t in sim.trades] == [
        ("LONG", 25_120, 25_099.95, "REVERSE"),
        ("SHORT", 25_099.95, 25_099.95, "EOD"),
    ]
