import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.brokers.base import Candle
from app.core.market import IST
from app.orders.schemas import Side
from app.strategies.base import Tick
from app.strategies.builtin import nifty_opening_ema_auto as live
from app.strategies.builtin.nifty_opening_ema_auto import FillSummary, PremiumPoints
from app.strategies.opening_ema_basket import CompletedMinuteEMA, SecondConfirmation, replay_ema_basket


OPEN = datetime(2026, 12, 10, 9, 20, tzinfo=IST)
CLOSE = OPEN.replace(hour=15, minute=0)


def bar(at, price, close=None, *, high=None, low=None):
    close = price if close is None else close
    return Candle(at, price, max(price, close) if high is None else high,
                  min(price, close) if low is None else low, close)


def second(offset, price, close=None, **kwargs):
    return bar(OPEN + timedelta(seconds=offset), price, close, **kwargs)


def replay(call, put):
    previous = OPEN - timedelta(minutes=1)
    return replay_ema_basket(OPEN.date(), {"CE": call, "PE": put},
                             {"CE": [bar(previous, 100)], "PE": [bar(previous, 200)]})


def test_confirmed_ema_rolls_only_after_the_minute_closes():
    ema = CompletedMinuteEMA([bar(OPEN - timedelta(minutes=1), 100), bar(OPEN, 201)])
    assert ema.at(OPEN - timedelta(seconds=1)) is None
    assert ema.at(OPEN + timedelta(seconds=59)) == 100
    assert ema.at(OPEN + timedelta(minutes=1)) == pytest.approx(102)


def test_equal_close_and_missing_second_reset_the_count():
    confirms = SecondConfirmation()
    closes = [(0, 101), (1, 100), (2, 101), (4, 101), (5, 101), (6, 99), (7, 99)]
    assert [confirms.observe(OPEN + timedelta(seconds=i), price, 100) for i, price in closes] == [0, 0, 0, 0, 1, 0, -1]


@pytest.mark.parametrize("direction", [1, -1])
def test_first_entry_waits_for_a_strict_crossover_and_two_consecutive_closes(direction):
    result = replay([
        second(offset, 100 + direction * move) for offset, move in (
            (0, 10), (1, 10), (2, 10), (3, -10), (4, 0), (5, 10), (6, 10),
            (7, -10), (9, 10), (10, 10), (11, -10), (12, 10), (13, 10), (14, 12),
        )
    ], [second(0, 200)])
    position, = result.open_positions
    assert (position.side, position.opened_at, position.entry) == (
        direction, OPEN + timedelta(seconds=14), 100 + direction * 12,
    )


@pytest.mark.parametrize("recovery", ["within_window", "late_receipt", "next_second", "still_stale"])
def test_live_ce_confirmation_waits_for_pe_quote_only_within_order_window(monkeypatch, recovery):
    basket = live.LiveEmaBasket()
    tick_received = 1_000_000_000
    entry_open = OPEN + timedelta(seconds=3)
    for side, strike in (("CE", 25400), ("PE", 25700)):
        context = SimpleNamespace(
            symbol=f"NSE:NIFTY26D22{strike}{side}", position=0, auto_option_entry_enabled=True,
            has_fresh_stream_bbo=Mock(return_value=side == "CE"), opening_exit_action_pending=False,
            log=Mock(),
        )
        leg = live.NiftyAutoOpeningEmaLeg(live.NiftyAutoOpeningEmaLeg.Params(), context)
        leg.side, leg.basket, leg.points = side, basket, PremiumPoints({})
        leg.queued = leg._reversing = 0
        leg._ema = None
        leg.confirmation = SecondConfirmation()
        leg._dropped_second = leg._quote_wait = leg._last_slot = None
        leg._selection_day = OPEN.date()
        leg._entry_deadline = CLOSE
        leg._set_ema(OPEN - live.MINUTE, 100)
        leg._route = Mock()
        leg._waiting_on_legacy_stops = AsyncMock(return_value=False)
        leg._refresh_reference = Mock()
        basket.legs[side] = leg
    ce, pe = basket.legs["CE"], basket.legs["PE"]
    for offset, price in enumerate((99, 101, 102, 103)):
        stamp = OPEN + timedelta(seconds=offset)
        tick = Tick(ce.ctx.symbol, price, stamp, received_ns=tick_received)
        basket.trade(ce, stamp, tick)
    ce._route.assert_not_called()
    assert pe.ctx.symbol in ce.ctx.log.call_args.args[0]

    pe.ctx.has_fresh_stream_bbo.return_value = recovery != "still_stale"
    elapsed = 250_000_000 if recovery == "late_receipt" else 100_000_000
    now = entry_open + (live.SECOND if recovery == "next_second" else timedelta(milliseconds=100))
    monkeypatch.setattr(live, "utcnow", lambda: now)
    monkeypatch.setattr(live, "monotonic_ns", lambda: tick_received + elapsed)

    async def run_clock():
        await ce.on_clock(now)
        await ce.on_clock(now)

    asyncio.run(run_clock())

    if recovery == "within_window":
        ce._route.assert_called_once_with(1, live.REVERSAL_REASON, entry_open, tick)
    else:
        ce._route.assert_not_called()


def test_crossover_qualifies_and_tp_blocks_the_same_side():
    result = replay([
        second(0, 90), second(1, 110), second(2, 111), second(3, 112, 150, high=162),
        second(4, 153, 130), second(5, 90), second(6, 89),
        second(8, 88), bar(CLOSE + timedelta(seconds=3), 80),
    ], [second(0, 200), bar(CLOSE, 200)])
    target, session = result.trades
    assert (target.position.side, target.position.opened_at, target.position.entry) == (1, OPEN + timedelta(seconds=3), 112)
    assert (target.exit, target.points, target.reason, target.phase) == (162, 50, "take_profit", "intrabar")
    assert (session.position.side, session.position.opened_at, session.exit) == (-1, OPEN + timedelta(seconds=8), 80)
    assert session.closed_at == CLOSE + timedelta(seconds=3)
    assert not result.open_positions


def test_take_profit_gap_has_the_observed_open_price():
    result = replay([second(0, 90), second(1, 110), second(2, 110), second(3, 110), second(4, 171)], [second(0, 200)])
    target, = result.trades
    assert (target.exit, target.points, target.phase) == (171, 61, "open")


def test_target_gap_cancels_the_reversal_confirmed_before_the_target():
    result = replay([
        second(0, 90), second(1, 110), second(2, 110), second(3, 110), second(4, 99),
        second(5, 98), second(6, 171), second(7, 170), bar(CLOSE, 170),
    ], [second(0, 200)])
    target, = result.trades
    assert (target.reason, target.exit) == ("take_profit", 171)
    assert not result.open_positions


def test_basket_open_uses_both_prices_and_has_priority_over_trade_targets():
    result = replay([
        second(0, 90), second(1, 110), second(2, 110), second(3, 110), second(4, 180), second(5, 100),
    ], [second(0, 190), second(1, 210), second(2, 210), second(3, 210), second(4, 240), second(5, 200)])
    assert result.stop_phase == "open" and result.stopped_at == OPEN + timedelta(seconds=4)
    assert [trade.reason for trade in result.trades] == ["basket_target", "basket_target"]
    assert result.realized_points == 100


def test_basket_close_uses_realized_and_open_points_and_waits_for_each_next_open():
    result = replay([
        second(0, 90), second(1, 110), second(2, 110), second(3, 110), second(4, 99), second(5, 98),
        second(6, 115), second(7, 115, 66), second(8, 75),
    ], [second(0, 190), second(1, 210), second(2, 210), second(3, 210), second(7, 210, 259), second(9, 250)])
    reversal, call_exit, put_exit = result.trades
    assert reversal.reason == "reversal" and reversal.points == 5
    assert call_exit.position.side == -1
    assert result.stop_phase == "close" and result.stopped_at == OPEN + timedelta(seconds=8)
    assert (call_exit.closed_at, put_exit.closed_at) == (OPEN + timedelta(seconds=8), OPEN + timedelta(seconds=9))
    assert result.realized_points == 85


def test_missing_exit_candle_is_reported_without_inventing_a_fill():
    result = replay([second(0, 90), second(1, 110), second(2, 110), second(3, 110)], [second(0, 200), bar(CLOSE, 200)])
    assert not result.trades
    assert [position.symbol for position in result.open_positions] == ["CE"]


def test_partial_reversal_prices_the_exit_and_new_position_separately():
    points = PremiumPoints({
        "entry": FillSummary(Side.BUY, 65, 110),
        "reverse": FillSummary(Side.SELL, 130, 85, parts=((65, 90), (65, 80))),
    })
    assert points.position == -65
    assert points.realized == -20
    assert points.entered_cost / points.units == 80
    assert points.points_at(70) == -10
