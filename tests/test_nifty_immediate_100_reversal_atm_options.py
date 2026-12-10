import asyncio
from dataclasses import replace
from datetime import datetime, time, timedelta, timezone
from time import monotonic_ns
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Candle, OptionContract
from app.orders.schemas import Product, Side
from app.strategies.backtest import Simulation
from app.strategies.builtin import nifty_opening_close_reversal_atm_options as opening_close
from app.strategies.builtin.nifty_immediate_100_reversal_atm_options import (
    NiftyImmediate100ReversalATMOptions,
    _first_historical_touch,
)
from app.strategies.deployments import DEPLOYMENTS
from tests.conftest import run
from tests.test_nifty_opening_close_fyers import CE, NIFTY, opening_close_fyers_session
from tests.test_nifty_opening_close_reversal_atm_options import (
    LOT,
    START,
    OptionContext,
    observe_opening_candle,
    send_tick,
)
from tests.test_nifty_opening_close_reversal_replay import SYMBOL, session


REFERENCE_READY = START + timedelta(minutes=5)
ACTIVATION_LEVELS = (24_900.0, 25_100.0)


def history_candle(minute, open_price=25_000.0, high=25_050.0, low=24_950.0):
    start = (REFERENCE_READY + timedelta(minutes=minute)).astimezone(timezone.utc)
    return Candle(start, open_price, high, low, open_price)


async def add_offset_contracts(ctx):
    ctx.option_contracts = AsyncMock(return_value=[
        *await ctx.option_contracts(),
        *(OptionContract(f"NSE:NIFTY26D03{strike:.0f}{kind}", kind, strike, ctx.session_day, LOT)
          for strike in ACTIVATION_LEVELS for kind in ("CE", "PE")),
    ])


@pytest.mark.parametrize(("open_price", "high", "low", "expected"), [
    (25_000.0, 25_099.95, 24_900.05, None),
    (25_000.0, 25_100.0, 24_900.05, 25_100.0),
    (25_000.0, 25_099.95, 24_900.0, 24_900.0),
    (25_100.0, 25_110.0, 24_890.0, 25_100.0),
    (24_899.95, 25_110.0, 24_890.0, 24_900.0),
], ids=["no-touch", "upper-touch", "lower-touch", "opens-at-upper", "opens-below-lower"])
def test_first_historical_touch_uses_only_completed_post_reference_minutes(open_price, high, low, expected):
    candles = [
        history_candle(-1, high=25_110.0, low=24_890.0),
        history_candle(0),
        history_candle(1, open_price, high, low),
        history_candle(2, high=25_110.0, low=24_890.0),
    ]
    through = REFERENCE_READY + timedelta(minutes=2)
    assert _first_historical_touch(candles, REFERENCE_READY, through, ACTIVATION_LEVELS) == expected


@pytest.mark.parametrize(
    "minutes", [(0, 2), (0, 0, 1, 2), (1, 0, 2), (0, 1)],
    ids=["gap", "duplicate", "out-of-order", "missing-last-completed"],
)
def test_first_historical_touch_rejects_incomplete_or_unordered_rows(minutes):
    candles = [history_candle(minute) for minute in minutes]
    through = REFERENCE_READY + timedelta(minutes=3)
    with pytest.raises(ValueError):
        _first_historical_touch(candles, REFERENCE_READY, through, ACTIVATION_LEVELS)


def test_first_historical_touch_cannot_order_both_levels_inside_one_candle():
    candles = [history_candle(0), history_candle(1, high=25_110.0, low=24_890.0)]
    through = REFERENCE_READY + timedelta(minutes=2)
    with pytest.raises(ValueError):
        _first_historical_touch(candles, REFERENCE_READY, through, ACTIVATION_LEVELS)


def test_first_historical_touch_is_fixed_before_any_later_data_gap():
    candles = [history_candle(0, high=25_100.0), history_candle(2, low=24_900.0)]
    through = REFERENCE_READY + timedelta(minutes=3)
    assert _first_historical_touch(candles, REFERENCE_READY, through, ACTIVATION_LEVELS) == 25_100.0


@pytest.mark.parametrize(("historical_touch", "activated_level"), [
    (25_100.0, 25_100.0),
    (None, 24_900.0),
], ids=["historical-touch-takes-precedence", "first-buffered-live-touch"])
def test_midday_immediate_recovery_bridges_to_a_fresh_cross(monkeypatch, historical_touch, activated_level):
    through = REFERENCE_READY + timedelta(minutes=2)
    resumed_at = through - timedelta(seconds=4)

    class StartupDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return resumed_at.astimezone(tz)

    monkeypatch.setattr(opening_close, "datetime", StartupDateTime)

    async def scenario():
        ctx = OptionContext()
        ctx.take_opening_close_recovery_day = lambda: resumed_at.date()
        ctx.history = AsyncMock(return_value=[history_candle(minute) for minute in range(-5, 1)])
        await add_offset_contracts(ctx)
        strategy = NiftyImmediate100ReversalATMOptions(NiftyImmediate100ReversalATMOptions.Params(), ctx)
        overlap_started = asyncio.Event()
        release_overlap = asyncio.Event()

        async def load_overlap(history_through, levels):
            assert history_through == through
            assert levels == ACTIVATION_LEVELS
            overlap_started.set()
            await release_overlap.wait()
            return historical_touch, None

        async def live_print(at, price):
            await send_tick(strategy, ctx, at, price, received_ns=monotonic_ns())

        monkeypatch.setattr(strategy, "_load_activation_overlap", load_overlap)
        await strategy.on_start()
        try:
            ctx.history.assert_awaited_once_with("1", days=0)
            await live_print(resumed_at, 25_000.0)
            assert not overlap_started.is_set()
            await live_print(through, 24_899.95)
            await asyncio.wait_for(overlap_started.wait(), timeout=1)
            await live_print(through + timedelta(seconds=1), 25_100.05)
            assert ctx.orders == []

            release_overlap.set()
            await asyncio.sleep(0)
            await live_print(through + timedelta(seconds=2), activated_level - 0.05)
            await live_print(through + timedelta(seconds=3), activated_level + 0.05)
            await live_print(through + timedelta(seconds=4), activated_level + 0.10)
            assert ctx.orders == []

            await live_print(through + timedelta(seconds=5), activated_level - 0.05)
            assert ctx.orders == [("BUY", f"NSE:NIFTY26D03{activated_level:.0f}PE", LOT)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_spot_gap_restarts_immediate_activation_overlap(monkeypatch):
    first_overlap = REFERENCE_READY + timedelta(minutes=1)
    startup = first_overlap - timedelta(seconds=2)
    next_overlap = first_overlap + timedelta(minutes=1)

    class StartupDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return startup.astimezone(tz)

    monkeypatch.setattr(opening_close, "datetime", StartupDateTime)

    async def scenario():
        ctx = OptionContext()
        peers_flat = True
        ctx.spot_feed_recovery_is_flat = lambda: peers_flat
        ctx.take_opening_close_recovery_day = lambda: startup.date()
        ctx.history = AsyncMock(return_value=[history_candle(minute) for minute in range(-5, 0)])
        await add_offset_contracts(ctx)
        strategy = NiftyImmediate100ReversalATMOptions(NiftyImmediate100ReversalATMOptions.Params(), ctx)
        first_overlap_started = asyncio.Event()
        first_overlap_cancelled = asyncio.Event()
        load_requests = []

        async def load_overlap(through, levels):
            assert levels == ACTIVATION_LEVELS
            load_requests.append(through)
            if through == first_overlap:
                first_overlap_started.set()
                try:
                    await asyncio.Future()
                finally:
                    first_overlap_cancelled.set()
            assert through == next_overlap
            return 25_100.0, None

        async def live_print(at, price):
            await send_tick(strategy, ctx, at, price, received_ns=monotonic_ns())

        monkeypatch.setattr(strategy, "_load_activation_overlap", load_overlap)
        await strategy.on_start()
        try:
            await live_print(startup, 25_000.0)
            await live_print(first_overlap, 24_899.95)
            await asyncio.wait_for(first_overlap_started.wait(), timeout=1)

            await strategy.on_clock(first_overlap + timedelta(seconds=6))
            await asyncio.wait_for(first_overlap_cancelled.wait(), timeout=1)
            assert strategy._buffered_activation is None
            assert ctx.orders == []

            for second in range(7, 60, 4):
                await live_print(first_overlap + timedelta(seconds=second), 25_000.0)
            await live_print(next_overlap, 24_899.95)
            await asyncio.sleep(0)
            assert load_requests == [first_overlap, next_overlap]

            peers_flat = False
            await live_print(next_overlap + timedelta(seconds=1), 25_100.05)
            assert strategy._recovering_live_activation
            assert ctx.orders == []

            peers_flat = True
            await live_print(next_overlap + timedelta(seconds=2), 25_100.10)
            await live_print(next_overlap + timedelta(seconds=3), 25_100.10)
            assert ctx.orders == []

            await live_print(next_overlap + timedelta(seconds=4), 25_099.95)
            assert ctx.orders == [("BUY", "NSE:NIFTY26D0325100PE", LOT)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_spot_gap_keeps_an_already_activated_offset_without_history():
    async def scenario():
        ctx = OptionContext()
        ctx.history = AsyncMock()
        await add_offset_contracts(ctx)
        strategy = NiftyImmediate100ReversalATMOptions(NiftyImmediate100ReversalATMOptions.Params(), ctx)

        async def live_print(seconds, price):
            at = REFERENCE_READY + timedelta(seconds=seconds)
            await send_tick(strategy, ctx, at, price, received_ns=monotonic_ns())

        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await live_print(0, 25_100.0)
            await strategy.on_clock(REFERENCE_READY + timedelta(seconds=6))
            await live_print(7, 24_899.95)
            await live_print(8, 25_099.95)
            assert ctx.orders == []

            await live_print(9, 25_100.05)
            assert ctx.orders == [("BUY", "NSE:NIFTY26D0325100CE", LOT)]
            ctx.history.assert_not_awaited()
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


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
        at = await warm_open(25_800.0, opening_minutes=5, later_price=25_800.50)
        await market_tick(at, 25_803.05)
        upper_pair = {"NSE:NIFTY26D0825850CE", "NSE:NIFTY26D0825850PE"}
        lower_pair = {"NSE:NIFTY26D0825750CE", "NSE:NIFTY26D0825750PE"}
        second_ce = "NSE:NIFTY26D0825850CE"
        assert upper_pair | lower_pair <= broker.subscribed
        await market_tick(at + timedelta(seconds=1), 25_900.50)
        assert [(order.side, order.symbol) for order in await broker.get_orders()] == [(Side.BUY, CE)]
        await market_tick(at + timedelta(seconds=2), 25_900.55)
        assert broker.option_unsubscriptions == lower_pair
        assert await broker.get_position_quantity(CE, Product.INTRADAY) == 65
        assert await broker.get_position_quantity(second_ce, Product.INTRADAY) == 65

        await market_tick(at + timedelta(seconds=3), 25_918.55)
        await market_tick(at + timedelta(seconds=4), 25_917.55)
        await market_tick(at + timedelta(seconds=5), 25_921.0)
        assert [(order.side, order.symbol) for order in await broker.get_orders()] == [
            (Side.BUY, CE), (Side.BUY, second_ce), (Side.SELL, second_ce),
        ]
        assert await broker.get_position_quantity(CE, Product.INTRADAY) == 65

    run(empty_client, session)


@pytest.mark.parametrize("uses_0916_strike", [False, True])
def test_immediate_100_skips_an_atm_pair_shared_with_the_opening_reference(uses_0916_strike):
    async def scenario():
        ctx = OptionContext()
        if uses_0916_strike:
            ctx.option_contracts = AsyncMock(return_value=[
                OptionContract(f"NSE:NIFTY26D03{strike}{kind}", kind, strike, ctx.session_day, LOT)
                for strike in (25_000, 25_100) for kind in ("CE", "PE")
            ])
        strategy = NiftyImmediate100ReversalATMOptions(NiftyImmediate100ReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            if uses_0916_strike:
                for second in range(0, 300, 4):
                    price = 25_100.0 if 60 <= second < 120 else 25_000.0
                    await send_tick(strategy, ctx, START + timedelta(seconds=second), price)
                    if second == 0:
                        await asyncio.sleep(0)
            else:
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
