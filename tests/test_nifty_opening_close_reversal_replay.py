import asyncio
from datetime import date, datetime, time, timedelta, timezone
from functools import partial

import pytest

from app.brokers.base import Candle
from app.strategies.backtest import BacktestContext, History, Simulation, _run_sync
from app.strategies.base import MARKET_OPEN, Strategy
from app.strategies.deployments import DEPLOYMENTS
from app.strategies.builtin.nifty_opening_close_reversal_replay import (
    IST,
    ONE_MINUTE,
    SESSION_CLOSE,
    OpeningCloseReversalReplay,
    ReplayPath,
    complete_session_candles,
    opening_close_trailing_stop,
)
from app.strategies.deployment import Deployment


DAY = date(2026, 12, 3)
SYMBOL = "NSE:NIFTY50-INDEX"


class ReplayStrategy(Strategy):
    name = "nifty_opening_close_replay_test"
    backtest_candles = staticmethod(complete_session_candles)

    class Params(Strategy.Params):
        replay_path: ReplayPath

    def __init__(self, params, ctx, bar_seconds):
        super().__init__(params, ctx, bar_seconds)
        self.replay = OpeningCloseReversalReplay(ctx, params.replay_path)

    async def on_backtest_candle(self, candle):
        await self.replay.on_backtest_candle(candle)


def session(overrides, *, day=DAY, reference=25_000.0, remaining=None, neutral_open=False):
    opened = datetime.combine(day, MARKET_OPEN, IST)
    minutes = int((datetime.combine(day, SESSION_CLOSE, IST) - opened) / ONE_MINUTE)
    price = reference
    for minute in range(minutes):
        at = opened + minute * ONE_MINUTE
        if minute >= 2 and remaining is not None:
            price = remaining
        elif neutral_open and minute == 2 and price == reference:
            price = reference + 0.5
        ohlc = overrides.get(at.time(), (price,) * 4)
        yield Candle(at.astimezone(timezone.utc), *ohlc)
        price = ohlc[-1]


def simulation(path="high_first"):
    deployment = Deployment(
        key="nifty-opening-close-replay-test",
        strategy=ReplayStrategy,
        timeframe="1m",
        params=ReplayStrategy.Params(replay_path=path),
        quantity=65,
        max_orders_per_day=5_000,
        backtest_fixed_quantity=1,
    )
    return Simulation(deployment, SYMBOL, "1m", daily=[])


buffered_session = partial(session, neutral_open=True)


def test_stop_stages_reversal_and_last_minute_square_off():
    sim = simulation()
    bars = list(buffered_session({
        time(9, 15): (25_000, 25_002, 24_930, 24_950),
        time(9, 16): (24_950, 25_002, 24_930, 25_000),
        time(9, 17): (25_000.50, 25_001, 25_000.50, 25_001),
        time(9, 21): (25_022, 25_023, 25_004, 25_010),
        time(9, 22): (25_010, 25_083, 25_010, 25_055),
        time(9, 23): (25_055, 25_055, 25_000, 25_003),
        time(15, 29): (25_003, 25_005, 25_001, 25_005),
    }))
    bars.append(Candle(datetime.combine(DAY, SESSION_CLOSE, IST), *(25_099,) * 4))
    asyncio.run(sim.run(bars))

    assert [(t.direction, t.entry_price, t.exit_price, t.exit_reason) for t in sim.trades] == [
        ("LONG", 25_001, 25_051, "TRADE_SL"),
        ("SHORT", 25_000, 25_001, "REVERSE"),
        ("LONG", 25_001, 25_005, "EOD"),
    ]
    assert sum(t.pnl for t in sim.trades) == pytest.approx(53)
    assert sim.trades[0].entry_at == datetime.combine(DAY, time(9, 17), IST)
    assert sim.trades[-1].exit_at == datetime.combine(DAY, SESSION_CLOSE, IST)
    assert sim.position == 0


@pytest.mark.parametrize("path, expected", [
    ("high_first", [("LONG", 25_001, 25_051), ("SHORT", 25_000, 24_950)]),
    ("low_first", [("SHORT", 25_000, 24_950), ("LONG", 25_001, 25_051)]),
])
def test_ohlc_path_controls_intraminute_crossing_order(path, expected):
    sim = simulation(path)
    candles = list(buffered_session({time(9, 20): (25_000.50, 25_100, 24_900, 25_000.50)}))
    asyncio.run(sim.run(candles))

    assert [(t.direction, t.entry_price, t.exit_price) for t in sim.trades] == expected
    assert [t.exit_reason for t in sim.trades] == ["TRADE_SL", "TRADE_SL"]
    assert sorted(t.run_up for t in sim.trades) == pytest.approx([99, 100])
    assert sim.position == 0


def test_cross_and_stop_gaps_fill_at_the_observed_minute_open():
    sim = simulation()
    candles = list(buffered_session({
        time(9, 20): (24_980, 24_990, 24_980, 24_985),
        time(9, 21): (24_895, 24_950, 24_890, 24_950),
        time(9, 22): (24_950, 25_000, 24_950, 25_000),
        time(9, 23): (25_030, 25_035, 25_020, 25_030),
        time(9, 24): (25_050, 25_052, 25_048, 25_050),
        time(9, 25): (24_980, 24_990, 24_975, 24_990),
    }))
    asyncio.run(sim.run(candles))

    assert [(t.direction, t.entry_price, t.exit_price, t.exit_reason) for t in sim.trades] == [
        ("SHORT", 24_980, 24_930, "TRADE_SL"),
        ("LONG", 25_030, 24_980, "TRADE_SL"),
        ("SHORT", 24_980, 24_990, "EOD"),
    ]


@pytest.mark.parametrize(("side", "direction"), [(1, "LONG"), (-1, "SHORT")])
def test_five_second_replay_fills_after_the_first_touch_of_the_edge(side, direction):
    sim = simulation()
    inside = 25_000.50
    edge = 25_001 if side > 0 else 25_000
    near = edge - side * 0.01
    next_open = edge + side * 0.02
    at = datetime.combine(DAY, time(9, 20), IST)
    candles = list(buffered_session({
        at.time(): (inside, max(inside, next_open), min(inside, next_open), inside),
    }))
    detail = tuple(
        Candle(at + timedelta(seconds=offset), price, price, price, price)
        for offset, price in [(0, inside), (5, near), (10, edge), (15, next_open), (20, inside)]
    )
    asyncio.run(sim.run(candles, detail))

    [trade] = sim.trades
    assert trade.direction == direction
    assert trade.entry_at == at + timedelta(seconds=15)
    assert trade.entry_price == next_open
    assert trade.exit_reason == "EOD"


@pytest.mark.parametrize("entry, side", [(25_000.05, 1), (24_999.95, -1)])
def test_stop_advances_on_exact_trigger_ticks_and_never_loosens(entry, side):
    def advance(move, stop=None):
        return opening_close_trailing_stop(entry, side, round(entry + side * move, 2), stop)

    assert advance(19.95) is None
    breakeven = advance(20)
    assert breakeven == entry
    assert advance(79.95, breakeven) == breakeven
    highest = advance(80, breakeven)
    assert highest == round(entry + side * 50, 2)
    assert advance(100) == highest
    assert advance(30, highest) == highest


def test_incomplete_sessions_are_skipped_and_each_day_has_a_fresh_reference():
    sim = simulation()
    second_day = DAY + timedelta(days=1)
    third_day = DAY + timedelta(days=2)
    bars = list(buffered_session({time(9, 20): (25_010,) * 4}))
    incomplete = list(buffered_session({time(9, 20): (25_030,) * 4}, day=second_day))
    incomplete.pop(3)
    third = list(buffered_session({time(9, 20): (25_020,) * 4}, day=third_day, reference=25_040))
    asyncio.run(sim.run([*bars, *incomplete, *third]))

    assert [(t.entry_at.date(), t.direction, t.entry_price) for t in sim.trades] == [
        (DAY, "LONG", 25_010), (third_day, "SHORT", 25_020),
    ]
    assert sim.position == 0


def test_replay_hook_without_a_complete_opening_candle_never_opens():
    async def play():
        sim = simulation()
        replay = OpeningCloseReversalReplay(BacktestContext(sim))
        bars = list(buffered_session({time(9, 20): (25_100,) * 4}))
        bars.pop(1)
        for candle in bars:
            await replay.on_backtest_candle(candle)
        return sim

    sim = asyncio.run(play())
    assert sim.trades == []
    assert sim.position == 0


def test_deployment_report_uses_gross_pnl_and_annual_realized_drawdown():
    deployment = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-opening-close-reversal-atm-options")
    next_year = date(2027, 1, 4)
    opening_cross = {time(9, 17): (25_050,) * 4}
    bars = [
        *buffered_session(opening_cross, day=DAY, remaining=25_001),
        *buffered_session(opening_cross, day=next_year, remaining=25_001),
    ]
    history = History(bars, daily=[], since=DAY)
    report = _run_sync(deployment, SYMBOL, "1m", history, DAY, next_year, 500_000, 100).report()

    assert report["fixed_quantity"] == 65
    assert report["commission_per_unit"] == 0
    assert report["summary"]["all"]["trades"] == 2
    assert report["summary"]["all"]["net_pnl"] == -98 * 65
    assert report["summary"]["all"]["max_drawdown"] == 49 * 65
    assert "open–high–low–close" in report["assumptions"][0]
