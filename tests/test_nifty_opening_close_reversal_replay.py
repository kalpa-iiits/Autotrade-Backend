import asyncio
from datetime import date, datetime, time, timedelta, timezone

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


def session(overrides, *, day=DAY, reference=25_000.0, remaining=None):
    opened = datetime.combine(day, MARKET_OPEN, IST)
    minutes = int((datetime.combine(day, SESSION_CLOSE, IST) - opened) / ONE_MINUTE)
    price = reference
    for minute in range(minutes):
        at = opened + minute * ONE_MINUTE
        if minute >= 5 and remaining is not None:
            price = remaining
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
        backtest_commission_per_unit=1,
    )
    return Simulation(deployment, SYMBOL, "1m", daily=[])


def test_pdf_worked_example_and_last_minute_square_off():
    sim = simulation()
    bars = list(session({
        time(9, 18): (25_000, 25_002, 24_930, 24_950),
        time(9, 19): (24_950, 25_002, 24_930, 25_000),
        time(9, 20): (25_000, 25_050.05, 25_000, 25_010),
        time(9, 21): (25_010, 25_060, 24_999.95, 25_000.05),
        time(15, 29): (25_000.05, 25_020, 25_000, 25_020),
    }))
    bars.append(Candle(datetime.combine(DAY, SESSION_CLOSE, IST), *(25_099,) * 4))
    asyncio.run(sim.run(bars))

    assert [(t.direction, t.entry_price, t.exit_price, t.exit_reason) for t in sim.trades] == [
        ("LONG", 25_000.05, 25_050.05, "TRADE_TP"),
        ("SHORT", 24_999.95, 25_000.05, "REVERSE"),
        ("LONG", 25_000.05, 25_020, "EOD"),
    ]
    assert sum(t.pnl for t in sim.trades) == pytest.approx(63.85)
    assert sum(t.commission for t in sim.trades) == 6
    assert sim.trades[-1].exit_at == datetime.combine(DAY, SESSION_CLOSE, IST)
    assert sim.position == 0


@pytest.mark.parametrize("path, expected", [
    ("high_first", [("LONG", 25_000.05, 25_050.05), ("SHORT", 24_999.95, 24_949.95)]),
    ("low_first", [("SHORT", 24_999.95, 24_949.95), ("LONG", 25_000.05, 25_050.05)]),
])
def test_ohlc_path_controls_intraminute_crossing_order(path, expected):
    sim = simulation(path)
    candles = list(session({time(9, 20): (25_000, 25_060, 24_940, 25_000)}))
    asyncio.run(sim.run(candles))

    assert [(t.direction, t.entry_price, t.exit_price) for t in sim.trades] == expected
    assert [t.exit_reason for t in sim.trades] == ["TRADE_TP", "TRADE_TP"]
    assert [t.run_up for t in sim.trades] == [50, 50]
    assert sim.position == 0


def test_cross_and_target_gaps_fill_at_the_observed_minute_open():
    sim = simulation()
    candles = list(session({
        time(9, 20): (24_980, 24_990, 24_980, 24_985),
        time(9, 21): (24_920, 24_950, 24_915, 24_950),
        time(9, 22): (24_950, 25_000, 24_950, 25_000),
        time(9, 23): (25_030, 25_035, 25_020, 25_030),
        time(9, 24): (24_980, 24_990, 24_975, 24_990),
    }))
    asyncio.run(sim.run(candles))

    assert [(t.direction, t.entry_price, t.exit_price, t.exit_reason) for t in sim.trades] == [
        ("SHORT", 24_980, 24_920, "TRADE_TP"),
        ("LONG", 25_030, 24_980, "REVERSE"),
        ("SHORT", 24_980, 24_990, "EOD"),
    ]


def test_incomplete_sessions_are_skipped_and_each_day_has_a_fresh_reference():
    sim = simulation()
    second_day = DAY + timedelta(days=1)
    third_day = DAY + timedelta(days=2)
    bars = list(session({time(9, 20): (25_010,) * 4}))
    incomplete = list(session({time(9, 20): (25_030,) * 4}, day=second_day))
    incomplete.pop(3)
    third = list(session({time(9, 20): (25_020,) * 4}, day=third_day, reference=25_040))
    asyncio.run(sim.run([*bars, *incomplete, *third]))

    assert [(t.entry_at.date(), t.direction, t.entry_price) for t in sim.trades] == [
        (DAY, "LONG", 25_010), (third_day, "SHORT", 25_020),
    ]
    assert sim.position == 0


def test_replay_hook_without_a_complete_opening_candle_never_opens():
    async def play():
        sim = simulation()
        replay = OpeningCloseReversalReplay(BacktestContext(sim))
        bars = list(session({time(9, 20): (25_100,) * 4}))
        bars.pop(3)
        for candle in bars:
            await replay.on_backtest_candle(candle)
        return sim

    sim = asyncio.run(play())
    assert sim.trades == []
    assert sim.position == 0


def test_deployment_report_uses_pdf_costs_and_annual_realized_drawdown():
    deployment = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-opening-close-reversal-atm-options")
    next_year = date(2027, 1, 4)
    opening_cross = {time(9, 20): (25_050,) * 4}
    bars = [
        *session(opening_cross, day=DAY, remaining=25_001),
        *session(opening_cross, day=next_year, remaining=25_001),
    ]
    history = History(bars, daily=[], since=DAY)
    report = _run_sync(deployment, SYMBOL, "1m", history, DAY, next_year, 500_000, 100).report()

    assert report["fixed_quantity"] == report["commission_per_unit"] == 1
    assert report["summary"]["all"]["trades"] == 2
    assert report["summary"]["all"]["net_pnl"] == -102
    assert report["summary"]["all"]["max_drawdown"] == 51
    assert "open–high–low–close" in report["assumptions"][0]
