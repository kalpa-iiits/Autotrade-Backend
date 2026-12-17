import asyncio
from datetime import datetime, timedelta
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from app.brokers.base import Candle, OptionContract, OrderError
from app.core.config import OpeningCloseRecovery, Settings
from app.orders.schemas import Product
from app.strategies.base import Tick
from app.strategies.builtin import nifty_opening_close_reversal_atm_options as opening_close
from app.strategies.builtin.nifty_opening_close_reversal_atm_options import (
    NiftyOpeningCloseReversalATMOptions,
)
from app.strategies.instruments import option_side
from app.strategies.runner import StrategyContext, StrategyRunner
from tests.conftest import ACCOUNT, AUTH, runtime


IST = ZoneInfo("Asia/Kolkata")
START = datetime(2026, 12, 3, 9, 15, tzinfo=IST)
REFERENCE_READY = START + timedelta(minutes=2)
CUTOFF = START.replace(hour=15, minute=24)
SYMBOL = "NSE:NIFTY50-INDEX"
REFERENCE = 25_000.0
MID_BUFFER = REFERENCE + 0.50
LOT = 65
CE = "NSE:NIFTY26D0325000CE"
PE = "NSE:NIFTY26D0325000PE"


def test_opening_close_startup_permission_is_scoped_and_consumed_once():
    regular_key = "nifty-opening-close-reversal-atm-options"
    immediate_key = "nifty-immediate-100-reversal-atm-options"
    regular = OpeningCloseRecovery(instance_id=11, trading_day=START.date())
    immediate = OpeningCloseRecovery(instance_id=12, trading_day=START.date(), deployment_key=immediate_key)
    runner = StrategyRunner(SimpleNamespace(), Settings(_env_file=None, opening_close_recoveries=[regular, immediate]))

    def context(instance_id, key):
        return StrategyContext(runner, SimpleNamespace(id=instance_id, config=SimpleNamespace(deployment_key=key)))

    assert context(12, regular_key).take_opening_close_recovery_day() is None
    assert context(11, immediate_key).take_opening_close_recovery_day() is None
    assert context(11, regular_key).take_opening_close_recovery_day() == START.date()
    assert context(11, regular_key).take_opening_close_recovery_day() is None
    assert context(12, immediate_key).take_opening_close_recovery_day() == START.date()
    assert context(12, immediate_key).take_opening_close_recovery_day() is None

    runner = StrategyRunner(SimpleNamespace(), Settings(_env_file=None, opening_close_recovery=regular))
    assert context(11, regular_key).take_opening_close_recovery_day() == START.date()
    assert context(12, immediate_key).take_opening_close_recovery_day() is None

    with pytest.raises(ValidationError, match="duplicate instance IDs"):
        Settings(_env_file=None, opening_close_recoveries=[regular, regular])
    with pytest.raises(ValidationError, match="duplicate instance IDs"):
        Settings(_env_file=None, opening_close_recovery=regular, opening_close_recoveries=[regular])
    with pytest.raises(ValidationError, match="singular opening-close recovery requires the regular deployment"):
        Settings(_env_file=None, opening_close_recovery=immediate)


class OptionContext:
    symbol = SYMBOL
    quantity = 650  # Strategy always buys a single exchange lot.
    entry_orders_available = True
    recoverable_strategy_state = None

    def __init__(self, *, defer_close=False, defer_entry=False):
        self.session_day = START.date()
        self.position = 0
        self.held_symbol = None
        self.last_price = None
        self.last_fill_price = None
        self.order_pending = False
        self.entry_order_pending = False
        self.strategy_state = {}
        self.defer_close = defer_close
        self.defer_entry = defer_entry
        self.entry_outcome = "placed"
        self.orders = []
        self.exit_reasons = []
        self.entry_limits = []
        self.logs = []
        self.cancellations = []
        self.flat_confirmed_ns = None
        self.flat_trace_origins = []
        self.reported_position = None
        self.option_subscriptions = []

    @property
    def positions(self):
        return {self.held_symbol: self.position} if self.position else {}

    async def option_contracts(self):
        return [
            OptionContract(CE, "CE", REFERENCE, self.session_day, LOT),
            OptionContract(PE, "PE", REFERENCE, self.session_day, LOT),
            OptionContract("NSE:NIFTY26D1025000PE", "PE", REFERENCE,
                           START.date() + timedelta(days=7), LOT),
        ]

    async def broker_position_quantity(self, symbol, product):
        assert symbol == self.held_symbol and product == Product.INTRADAY
        return self.position if self.reported_position is None else self.reported_position

    async def preselect_option_symbols(self, symbols):
        self.option_subscriptions.append(set(symbols))
        return True

    async def stream_executable_quote(self, _symbol, _side, *, max_age_seconds):
        assert max_age_seconds == 0.05
        return SimpleNamespace(bid=119.95, ask=120.0)

    async def buy(self, quantity, _reason, *, symbol, product, option_entry_limits):
        assert not self.position and not self.order_pending
        assert product == Product.INTRADAY
        self.orders.append(("BUY", symbol, quantity))
        self.entry_limits.append(option_entry_limits)
        if self.entry_outcome != "placed":
            return SimpleNamespace(outcome=self.entry_outcome, message="Entry ended without a fill")
        self.held_symbol = symbol
        if self.defer_entry:
            self.order_pending = self.entry_order_pending = True
        else:
            self.position = quantity
            self.last_fill_price = 120.0
        return SimpleNamespace(outcome="placed")

    async def sell(self, quantity, reason, *, symbol, product):
        assert self.position >= quantity > 0 and symbol == self.held_symbol
        assert product == Product.INTRADAY
        self.orders.append(("SELL", symbol, quantity))
        self.exit_reasons.append(reason)
        if self.defer_close:
            self.order_pending = True
        else:
            self.complete_close()
        return SimpleNamespace(outcome="placed")

    def complete_close(self):
        self.position = 0
        self.held_symbol = None
        self.order_pending = False
        self.defer_close = False

    def complete_pending_entry(self, filled_units):
        assert self.entry_order_pending
        self.order_pending = self.entry_order_pending = False
        self.position = filled_units

    async def cancel_pending_entry(self, reason):
        assert self.entry_order_pending
        self.cancellations.append(reason)
        self.order_pending = self.entry_order_pending = False
        self.position = 25  # A partial execution reaches the broker before cancellation.

    async def save_strategy_state(self, state):
        self.strategy_state = dict(state)

    def start_execution_trace(self, _phase="entry", *, flat_ns=None):
        if flat_ns is not None:
            self.flat_trace_origins.append(flat_ns)

    def log(self, message, *, level=None):
        self.logs.append(message)


async def send_tick(strategy, ctx, at, price, *, received_ns=None):
    ctx.last_price = price
    await strategy.on_tick(Tick(ctx.symbol, price, at, received_ns=received_ns))


async def observe_opening_candle(strategy, ctx, *, omit_middle=False, start=START):
    ready = datetime.combine(start.date(), strategy.reference_ready, IST)
    seconds_until_ready = int((ready - start).total_seconds())
    for second in range(seconds_until_ready):
        if omit_middle and 90 <= second < 150:
            continue
        price = {10: 25_030.0, 90: 24_970.0, seconds_until_ready - 2: 25_010.0}.get(second, REFERENCE)
        await send_tick(strategy, ctx, start + timedelta(seconds=second), price)
        if second == 0:
            await asyncio.sleep(0)
    assert ctx.orders == []


class DirectContext(OptionContext):
    def __init__(self, symbol, lot_size, quantity):
        super().__init__()
        self.symbol, self.lot_size, self.quantity = symbol, lot_size, quantity

    async def option_contracts(self):
        pytest.fail("A selected stock or option must use its own chart")

    async def buy(self, quantity, _reason, *, symbol, product, option_entry_limits):
        self._enter("BUY", quantity, symbol, product, option_entry_limits)

    async def sell(self, quantity, _reason, *, symbol, product, option_entry_limits):
        self._enter("SELL", quantity, symbol, product, option_entry_limits)

    def _enter(self, side, quantity, symbol, product, limits):
        assert self.position == 0 and not self.order_pending
        assert symbol == self.symbol and quantity == self.quantity and product == Product.INTRADAY
        assert (limits is not None) == (option_side(symbol) is not None)
        self.held_symbol = symbol
        self.position = quantity if side == "BUY" else -quantity
        self.orders.append((side, symbol, quantity))

    async def close_position(self, symbol, quantity, reason, *, product):
        assert symbol == self.symbol and quantity == self.position and product == Product.INTRADAY
        self.orders.append(("CLOSE", symbol, quantity))
        if self.defer_close:
            self.order_pending = True
        else:
            self.complete_close()


@pytest.mark.parametrize(("symbol", "lot", "quantity"), [("NSE:RELIANCE-EQ", 1, 17), ("NSE:RELIANCE26DEC1400CE", 500, 500),
    ("NFO:NIFTY29DEC26C24000", 65, 65),
])
def test_opening_close_trades_the_selected_instrument_and_waits_until_flat(symbol, lot, quantity):
    async def scenario():
        ctx = DirectContext(symbol, lot, quantity)
        assert not NiftyOpeningCloseReversalATMOptions.reconciles_all_options(symbol)
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at - timedelta(seconds=40), 99)
            await send_tick(strategy, ctx, at - timedelta(seconds=1), 100)
            await send_tick(strategy, ctx, at, 100.5)
            assert ctx.orders == []
            await send_tick(strategy, ctx, at + timedelta(seconds=1), 100)
            assert ctx.orders == [("SELL", symbol, quantity)]
            ctx.defer_close = True
            await send_tick(strategy, ctx, at + timedelta(seconds=2), 101)
            assert ctx.orders == [("SELL", symbol, quantity), ("CLOSE", symbol, -quantity)]
            ctx.complete_close()
            await strategy.on_clock(at + timedelta(seconds=3))
            assert ctx.orders[-1] == ("BUY", symbol, quantity)
            await strategy.on_clock(datetime.combine(at.date(), CUTOFF.time(), IST))
            assert ctx.orders[-1] == ("CLOSE", symbol, quantity)
            assert ctx.position == 0
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_opening_close_rejects_a_fractional_exchange_lot_for_a_selected_option():
    ctx = DirectContext("NSE:RELIANCE26DEC1400CE", 500, 65)
    strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
    with pytest.raises(OrderError, match="500-unit exchange lot"):
        asyncio.run(strategy.on_start())
    assert ctx.orders == []


@pytest.fixture
def midday_recovery(monkeypatch):
    resumed_at = START + timedelta(hours=1)

    class StartupDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return resumed_at.astimezone(tz)

    monkeypatch.setattr(opening_close, "datetime", StartupDateTime)
    closes = [24_990.0, 24_995.0, 25_000.0, 25_005.0, 25_010.0, 24_980.0]
    candles = [
        Candle(START + timedelta(minutes=index), close, close + 1, close - 1, close)
        for index, close in enumerate(closes)
    ]
    ctx = OptionContext()
    ctx.opening_close_recovery_day = START.date()
    ctx.history = AsyncMock(return_value=candles)

    def take_recovery_day():
        day = ctx.opening_close_recovery_day
        ctx.opening_close_recovery_day = None
        return day

    ctx.take_opening_close_recovery_day = take_recovery_day
    return ctx, resumed_at, candles


@pytest.mark.parametrize("first_tick_neutral", [False, True])
def test_midday_recovery_seeds_live_side_and_trades_only_a_later_cross(midday_recovery, first_tick_neutral):
    async def scenario():
        ctx, resumed_at, candles = midday_recovery
        reference = candles[1].close
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            ctx.history.assert_awaited_once_with("1", days=0)
            await strategy.on_clock(resumed_at)
            first_price = reference + 0.5 if first_tick_neutral else reference + 3.05
            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=1), first_price,
                            received_ns=monotonic_ns())
            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=2), reference + 3.10,
                            received_ns=monotonic_ns())
            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=3), reference + 0.5,
                            received_ns=monotonic_ns())
            assert ctx.orders == []

            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=4), reference,
                            received_ns=monotonic_ns())
            assert ctx.orders == [("BUY", PE, LOT)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("invalid_input", ["missing", "duplicate", "out_of_order", "stale_date"])
def test_midday_recovery_requires_a_complete_ordered_window_for_today(midday_recovery, invalid_input):
    async def scenario():
        ctx, resumed_at, candles = midday_recovery
        reference = candles[1].close
        if invalid_input == "missing":
            del candles[1]
        elif invalid_input == "duplicate":
            candles.insert(1, candles[1])
        elif invalid_input == "out_of_order":
            candles[0], candles[1] = candles[1], candles[0]
        else:
            ctx.opening_close_recovery_day -= timedelta(days=1)
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            if invalid_input == "stale_date":
                ctx.history.assert_not_awaited()
            else:
                ctx.history.assert_awaited_once_with("1", days=0)
            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=1), reference + 3.05,
                            received_ns=monotonic_ns())
            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=2), reference - 0.05,
                            received_ns=monotonic_ns())
            assert ctx.orders == []
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_trails_each_spot_entry_in_memory_and_waits_for_the_opposite_cross():
    async def scenario():
        ctx = OptionContext()
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY

            await send_tick(strategy, ctx, at, MID_BUFFER)
            assert ctx.orders == []

            await send_tick(strategy, ctx, at + timedelta(seconds=1), 25_003.05)
            assert ctx.orders == [("BUY", CE, LOT)]
            assert ctx.entry_limits[0].submit_before == CUTOFF

            for second, (spot, stop) in enumerate([
                (25_014.05, None),  # The previous first trigger no longer arms a stop.
                (25_023.00, None),
                (25_023.05, 25_003.05),
                (25_016.05, 25_003.05),
                (25_083.00, 25_003.05),
                (25_083.05, 25_053.05),
                (25_103.05, 25_053.05),
                (25_053.10, 25_053.05),
            ], start=2):
                await send_tick(strategy, ctx, at + timedelta(seconds=second), spot)
                assert strategy._trailing_stop == stop
                assert ctx.orders == [("BUY", CE, LOT)]
            assert all("stop" not in key for key in strategy.submission_recovery_state())
            assert ctx.strategy_state == {}

            await send_tick(strategy, ctx, at + timedelta(seconds=10), 25_053.05)
            assert ctx.position == 0
            assert strategy._trailing_stop is None

            await send_tick(strategy, ctx, at + timedelta(seconds=11), 25_020.0)
            await send_tick(strategy, ctx, at + timedelta(seconds=12), MID_BUFFER)
            await send_tick(strategy, ctx, at + timedelta(seconds=13), 25_003.05)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]

            await send_tick(strategy, ctx, at + timedelta(seconds=14), 24_999.95)
            assert ctx.orders[-1] == ("BUY", PE, LOT)
            assert strategy._trailing_stop is None
            await send_tick(strategy, ctx, at + timedelta(seconds=15), 24_919.95)
            assert strategy._trailing_stop == 24_949.95  # A jump can arm the final stage directly.
            await send_tick(strategy, ctx, at + timedelta(seconds=16), 24_949.90)
            assert ctx.position == LOT
            await send_tick(strategy, ctx, at + timedelta(seconds=17), 24_949.95)
            assert ctx.orders[-1] == ("SELL", PE, LOT)
            assert ctx.position == 0
            assert ctx.exit_reasons == ["NIFTY spot trailing stop"] * 2

            await send_tick(strategy, ctx, at + timedelta(seconds=18), 25_003.05)
            await send_tick(strategy, ctx, at + timedelta(seconds=19), 24_999.95)
            await send_tick(strategy, ctx, at + timedelta(seconds=20), 25_003.05)
            assert ctx.orders == [
                ("BUY", CE, LOT), ("SELL", CE, LOT), ("BUY", PE, LOT), ("SELL", PE, LOT),
                ("BUY", CE, LOT), ("SELL", CE, LOT), ("BUY", PE, LOT), ("SELL", PE, LOT),
                ("BUY", CE, LOT),
            ]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_live_flips_on_touches_of_both_buffer_edges_and_holds_inside():
    async def scenario():
        ctx = OptionContext()
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at, MID_BUFFER)
            assert ctx.orders == []
            await send_tick(strategy, ctx, at + timedelta(seconds=1), REFERENCE + 1)
            assert ctx.orders == [("BUY", CE, LOT)]
            await send_tick(strategy, ctx, at + timedelta(seconds=2), REFERENCE + 0.01)
            assert ctx.orders == [("BUY", CE, LOT)]
            await send_tick(strategy, ctx, at + timedelta(seconds=3), REFERENCE)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT), ("BUY", PE, LOT)]
            await send_tick(strategy, ctx, at + timedelta(seconds=4), REFERENCE + 0.99)
            assert ctx.orders[-1] == ("BUY", PE, LOT)
            await send_tick(strategy, ctx, at + timedelta(seconds=5), REFERENCE + 1)
            assert ctx.orders[-2:] == [("SELL", PE, LOT), ("BUY", CE, LOT)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize(("first_outcome", "terminal_on"), [
    ("blocked", None),
    ("rejected", None),
    ("placed", "clock"),
    ("placed", "opposite_cross"),
])
def test_zero_fill_first_entry_waits_for_a_new_cross(first_outcome, terminal_on):
    async def scenario():
        ctx = OptionContext(defer_entry=terminal_on is not None)
        ctx.entry_outcome = first_outcome
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at, REFERENCE + 3.05)
            assert ctx.orders == [("BUY", CE, LOT)]
            assert ctx.position == 0

            if ctx.defer_entry:
                assert ctx.order_pending
                await send_tick(strategy, ctx, at + timedelta(milliseconds=100), REFERENCE + 4)
                assert ctx.order_pending
                assert ctx.orders == [("BUY", CE, LOT)]
            if terminal_on == "clock":
                ctx.complete_pending_entry(0)
                ctx.defer_entry = False
                await strategy.on_clock(at + timedelta(milliseconds=200))

            ctx.entry_outcome = "placed"
            await send_tick(strategy, ctx, at + timedelta(seconds=1), REFERENCE + 4)
            assert ctx.orders == [("BUY", CE, LOT)]
            if terminal_on == "opposite_cross":
                ctx.complete_pending_entry(0)
                ctx.defer_entry = False
            await send_tick(strategy, ctx, at + timedelta(seconds=2), REFERENCE - 0.05)
            assert ctx.orders == [("BUY", CE, LOT), ("BUY", PE, LOT)]
            assert ctx.position == LOT
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("filled_units", [0, LOT], ids=["zero-fill", "late-full-fill"])
def test_crossing_during_pending_entry_invalidates_the_working_entry(filled_units):
    async def scenario():
        ctx = OptionContext(defer_entry=True)
        position_quantity = AsyncMock(wraps=ctx.broker_position_quantity)
        ctx.broker_position_quantity = position_quantity

        async def request_entry_cancellation(reason):
            assert ctx.entry_order_pending
            ctx.cancellations.append(reason)

        ctx.cancel_pending_entry = request_entry_cancellation
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at, REFERENCE + 3.05)
            assert ctx.order_pending

            await send_tick(strategy, ctx, at + timedelta(seconds=1), REFERENCE - 0.05)
            await send_tick(strategy, ctx, at + timedelta(milliseconds=1100), REFERENCE - 1)
            assert len(ctx.cancellations) == 1
            assert ctx.order_pending
            assert ctx.orders == [("BUY", CE, LOT)]

            ctx.complete_pending_entry(filled_units)
            ctx.defer_entry = False
            if filled_units:
                await send_tick(strategy, ctx, at + timedelta(seconds=2), REFERENCE + 3.05)
                position_quantity.assert_awaited_once_with(CE, Product.INTRADAY)
                assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
                assert ctx.position == 0
                await send_tick(strategy, ctx, at + timedelta(seconds=3), REFERENCE - 0.05)
                assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
            else:
                await strategy.on_clock(at + timedelta(milliseconds=1200))
                await send_tick(strategy, ctx, at + timedelta(seconds=2), REFERENCE - 1)
                assert ctx.orders == [("BUY", CE, LOT)]
                assert ctx.position == 0

                await send_tick(strategy, ctx, at + timedelta(seconds=3), REFERENCE + 3.05)
                assert ctx.orders == [("BUY", CE, LOT), ("BUY", CE, LOT)]
                assert ctx.position == LOT
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_full_fill_during_spot_pause_flattens_before_rearming():
    async def scenario():
        ctx = OptionContext(defer_entry=True)
        ctx.cancel_pending_entry = AsyncMock()
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at, REFERENCE + 3.05)
            assert ctx.order_pending
            await send_tick(strategy, ctx, at + timedelta(milliseconds=250), REFERENCE - 0.05,
                            received_ns=monotonic_ns() - 1_000_000_001)
            ctx.cancel_pending_entry.assert_awaited_once()

            ctx.complete_pending_entry(LOT)
            ctx.defer_entry = False
            await strategy.on_clock(at + timedelta(seconds=1))
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
            assert ctx.position == 0

            await send_tick(strategy, ctx, at + timedelta(seconds=2), REFERENCE + 3.05)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
            await send_tick(strategy, ctx, at + timedelta(seconds=3), REFERENCE - 0.05)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT), ("BUY", PE, LOT)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_terminal_partial_entry_flattens_and_blocks_later_crosses():
    async def scenario():
        ctx = OptionContext(defer_entry=True)
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at, REFERENCE + 3.05)
            assert ctx.order_pending

            ctx.complete_pending_entry(25)
            ctx.defer_entry = False
            await strategy.on_clock(at + timedelta(milliseconds=100))
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, 25)]
            assert ctx.position == 0

            await send_tick(strategy, ctx, at + timedelta(seconds=1), REFERENCE - 0.05)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, 25)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("armed_stop", [False, True])
def test_reversal_closes_and_waits_for_terminal_fill_before_new_entry(armed_stop):
    async def scenario():
        ctx = OptionContext(defer_close=True)
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at, 25_003.05)
            if armed_stop:
                await send_tick(strategy, ctx, at + timedelta(milliseconds=500), 25_023.05)
            await send_tick(strategy, ctx, at + timedelta(seconds=1), 24_999.95)
            await send_tick(strategy, ctx, at + timedelta(seconds=2), 24_999.90)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
            assert ctx.exit_reasons == [
                "NIFTY spot trailing stop" if armed_stop else "Opposite cross of the 09:16 NIFTY spot reference",
            ]
            assert ctx.order_pending and ctx.position == LOT

            ctx.complete_close()
            ctx.flat_confirmed_ns = 1_000_000_000
            await strategy.on_clock(at + timedelta(seconds=3))
            assert ctx.orders[-1] == ("BUY", PE, LOT)
            assert ctx.flat_trace_origins == [ctx.flat_confirmed_ns]
            assert ctx.entry_limits[-1].dispatch_before_ns == ctx.flat_confirmed_ns + 50_000_000

            # The stop stages use the new side's crossing print during an asynchronous exit.
            await send_tick(strategy, ctx, at + timedelta(seconds=4), 24_919.95)
            assert ctx.position == LOT
            assert strategy._trailing_stop == 24_949.95
            await send_tick(strategy, ctx, at + timedelta(seconds=5), 24_949.95)
            assert ctx.orders[-1] == ("SELL", PE, LOT)
            assert ctx.position == 0
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_late_reversal_close_continues_to_flat_without_opening_another_option():
    async def scenario():
        ctx = OptionContext(defer_close=True)
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(max_close_seconds=2), ctx, 60,
        )
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            at = REFERENCE_READY
            await send_tick(strategy, ctx, at, 25_003.05)
            await send_tick(strategy, ctx, at + timedelta(seconds=1), 24_999.95)
            await send_tick(strategy, ctx, at + timedelta(seconds=2), 24_999.90)
            await strategy.on_clock(at + timedelta(seconds=3, milliseconds=100))
            assert ctx.order_pending

            ctx.complete_close()
            await strategy.on_clock(at + timedelta(seconds=4))
            await send_tick(strategy, ctx, at + timedelta(seconds=5), 25_003.05)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
            assert ctx.position == 0
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("defer_entry", [False, True])
@pytest.mark.parametrize("start, cutoff_minute", [(START, 24), (START.replace(day=7), 19)])
def test_cutoff_clock_flattens_even_without_a_new_tick_and_contains_partial_fill(
    defer_entry, start, cutoff_minute,
):
    async def scenario():
        ctx = OptionContext(defer_entry=defer_entry)
        ctx.session_day = start.date()
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx, start=start)
            cutoff = start.replace(hour=15, minute=cutoff_minute)
            at = datetime.combine(start.date(), strategy.reference_ready, IST)
            while at < cutoff - timedelta(seconds=1):
                await send_tick(strategy, ctx, at, MID_BUFFER)
                at += timedelta(seconds=4)
            await send_tick(strategy, ctx, cutoff - timedelta(seconds=1), 24_999.95)
            await strategy.on_clock(cutoff - timedelta(milliseconds=100))
            assert ctx.orders == [("BUY", PE, LOT)]
            assert ctx.entry_limits[0].submit_before == cutoff

            await strategy.on_clock(cutoff)
            assert len(ctx.cancellations) == int(defer_entry)
            assert ctx.orders == [("BUY", PE, LOT), ("SELL", PE, 25 if defer_entry else LOT)]
            assert ctx.position == 0

            await send_tick(strategy, ctx, cutoff + timedelta(seconds=1), 25_003.05)
            assert len(ctx.orders) == 2
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_missing_ticks_disable_the_opening_reference_and_new_entries():
    async def scenario():
        ctx = OptionContext()
        ctx.spot_feed_recovery_is_flat = Mock(return_value=True)
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx, omit_middle=True)
            await send_tick(strategy, ctx, REFERENCE_READY, 24_999.95)
            await send_tick(strategy, ctx, REFERENCE_READY + timedelta(seconds=1), 25_003.05)
            assert ctx.orders == []
            assert ctx.logs
            assert strategy._halted and strategy._reference is None
            ctx.spot_feed_recovery_is_flat.assert_not_called()
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("ready_before_reference", [True, False])
def test_catalog_refresh_does_not_block_opening_ticks(monkeypatch, ready_before_reference):
    previous_day = START - timedelta(days=1)

    class StartupDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return previous_day.astimezone(tz)

    monkeypatch.setattr(opening_close, "datetime", StartupDateTime)

    async def scenario():
        ctx = OptionContext()
        ctx.session_day = previous_day.date()
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        ctx.session_day = START.date()
        stored_contracts = ctx.option_contracts
        load_started = asyncio.Event()
        allow_load = asyncio.Event()
        load_returned = asyncio.Event()

        async def refresh_contracts():
            load_started.set()
            await allow_load.wait()
            contracts = await stored_contracts()
            load_returned.set()
            return contracts

        ctx.option_contracts = refresh_contracts
        try:
            await asyncio.wait_for(strategy.on_clock(START - timedelta(minutes=15)), timeout=1)
            await asyncio.wait_for(load_started.wait(), timeout=1)
            await asyncio.wait_for(observe_opening_candle(strategy, ctx), timeout=1)
            assert not load_returned.is_set()

            if ready_before_reference:
                allow_load.set()
                await asyncio.wait_for(load_returned.wait(), timeout=1)
            await strategy.on_clock(REFERENCE_READY)
            await send_tick(strategy, ctx, REFERENCE_READY, REFERENCE + 3.05)

            if ready_before_reference:
                assert ctx.orders == [("BUY", CE, LOT)]
            else:
                assert ctx.orders == []
                assert ctx.option_subscriptions == []
                allow_load.set()
                await asyncio.wait_for(load_returned.wait(), timeout=1)
                await send_tick(strategy, ctx, REFERENCE_READY + timedelta(seconds=1), REFERENCE + 4)
                assert ctx.orders == []
                await send_tick(strategy, ctx, REFERENCE_READY + timedelta(seconds=2), REFERENCE - 0.05)
                assert ctx.orders == [("BUY", PE, LOT)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_nearest_expiry_without_a_complete_pair_blocks_entries():
    async def scenario():
        ctx = OptionContext()
        next_expiry = START.date() + timedelta(days=7)

        async def incomplete_nearest_expiry():
            return [
                OptionContract(CE, "CE", REFERENCE, START.date(), LOT),
                OptionContract("NSE:NIFTY26D1025000CE", "CE", REFERENCE, next_expiry, LOT),
                OptionContract("NSE:NIFTY26D1025000PE", "PE", REFERENCE, next_expiry, LOT),
            ]

        ctx.option_contracts = incomplete_nearest_expiry
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await send_tick(strategy, ctx, REFERENCE_READY, 25_003.05)
            assert ctx.option_subscriptions == []
            assert ctx.orders == []
            assert any("nearest expiry" in message for message in ctx.logs)
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_next_session_releases_the_previous_pair_and_pins_a_new_one():
    async def scenario():
        ctx = OptionContext()
        tomorrow = START + timedelta(days=1)
        new_call, new_put = "NSE:NIFTY26D0425100CE", "NSE:NIFTY26D0425100PE"
        first_contracts = ctx.option_contracts

        async def both_expiries():
            return [*await first_contracts(),
                    OptionContract(new_call, "CE", 25_100, tomorrow.date(), LOT),
                    OptionContract(new_put, "PE", 25_100, tomorrow.date(), LOT)]

        ctx.option_contracts = both_expiries
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await strategy.on_clock(REFERENCE_READY)
            await asyncio.sleep(0)
            assert ctx.option_subscriptions == [{CE, PE}]

            await strategy.on_clock(tomorrow)
            await asyncio.sleep(0)
            assert ctx.option_subscriptions[-1] == set()
            for second in range(300):
                price = 25_100.0 if second < 120 else 25_100.50
                await send_tick(strategy, ctx, tomorrow + timedelta(seconds=second), price)
            await strategy.on_clock(tomorrow + timedelta(minutes=5))
            await asyncio.sleep(0)
            assert ctx.option_subscriptions == [{CE, PE}, set(), {new_call, new_put}]
            assert ctx.orders == []
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("disruption", ["clock-silence", "tick-gap", "aged-tick"])
def test_stale_spot_feed_flattens_then_waits_for_a_fresh_cross(disruption):
    async def scenario():
        ctx = OptionContext(defer_close=True)
        ctx.spot_feed_recovery_is_flat = Mock(return_value=True)
        ctx.history = AsyncMock(side_effect=AssertionError("Spot feed recovery should not replay history"))
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await send_tick(strategy, ctx, REFERENCE_READY, 24_999.95)
            assert ctx.orders == [("BUY", PE, LOT)]
            ctx.spot_feed_recovery_is_flat.assert_not_called()

            if disruption == "aged-tick":
                interrupted_at = REFERENCE_READY + timedelta(seconds=2)
                await send_tick(strategy, ctx, interrupted_at, 25_003.05,
                                received_ns=monotonic_ns() - 1_000_000_001)
            else:
                interrupted_at = REFERENCE_READY + timedelta(seconds=6)
                if disruption == "clock-silence":
                    await strategy.on_clock(interrupted_at)
                else:
                    await send_tick(strategy, ctx, interrupted_at, 25_003.05,
                                    received_ns=monotonic_ns())
            assert ctx.orders == [("BUY", PE, LOT), ("SELL", PE, LOT)]
            assert ctx.position == LOT and ctx.order_pending

            await send_tick(strategy, ctx, interrupted_at + timedelta(seconds=1), 25_003.05,
                            received_ns=monotonic_ns())
            assert ctx.orders == [("BUY", PE, LOT), ("SELL", PE, LOT)]

            ctx.complete_close()
            ctx.spot_feed_recovery_is_flat.reset_mock()
            ctx.spot_feed_recovery_is_flat.return_value = False
            await send_tick(strategy, ctx, interrupted_at + timedelta(seconds=2), 24_999.95,
                            received_ns=monotonic_ns())
            assert ctx.spot_feed_recovery_is_flat.called
            assert ctx.orders == [("BUY", PE, LOT), ("SELL", PE, LOT)]

            ctx.spot_feed_recovery_is_flat.return_value = True
            await send_tick(strategy, ctx, interrupted_at + timedelta(seconds=3), 25_003.05,
                            received_ns=monotonic_ns())
            await send_tick(strategy, ctx, interrupted_at + timedelta(seconds=4), 25_003.10,
                            received_ns=monotonic_ns())
            assert ctx.orders == [("BUY", PE, LOT), ("SELL", PE, LOT)]

            await send_tick(strategy, ctx, interrupted_at + timedelta(seconds=5), 24_999.95,
                            received_ns=monotonic_ns())
            assert ctx.orders == [("BUY", PE, LOT), ("SELL", PE, LOT), ("BUY", PE, LOT)]
            ctx.history.assert_not_awaited()
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("aged_tick", [False, True], ids=["tick-gap", "aged-tick"])
def test_first_fresh_tick_after_flat_feed_interruption_is_a_baseline_only(aged_tick):
    async def scenario():
        ctx = OptionContext()
        ctx.spot_feed_recovery_is_flat = Mock(return_value=True)
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await send_tick(strategy, ctx, REFERENCE_READY, MID_BUFFER, received_ns=monotonic_ns())
            ctx.spot_feed_recovery_is_flat.assert_not_called()

            if aged_tick:
                stale_at = REFERENCE_READY + timedelta(seconds=2)
                await send_tick(strategy, ctx, stale_at, REFERENCE - 0.05,
                                received_ns=monotonic_ns() - 1_000_000_001)
                ctx.spot_feed_recovery_is_flat.assert_not_called()
                resumed_at = stale_at + timedelta(seconds=1)
            else:
                resumed_at = REFERENCE_READY + timedelta(seconds=6)

            await send_tick(strategy, ctx, resumed_at, REFERENCE + 3.05, received_ns=monotonic_ns())
            assert ctx.spot_feed_recovery_is_flat.called
            assert ctx.orders == []

            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=1), REFERENCE + 3.10,
                            received_ns=monotonic_ns())
            assert ctx.orders == []

            await send_tick(strategy, ctx, resumed_at + timedelta(seconds=2), REFERENCE - 0.05,
                            received_ns=monotonic_ns())
            assert ctx.orders == [("BUY", PE, LOT)]
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_stop_flattens_a_held_option_without_waiting_for_the_next_spot_tick():
    async def scenario():
        ctx = OptionContext()
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        await observe_opening_candle(strategy, ctx)
        await send_tick(strategy, ctx, REFERENCE_READY, 25_003.05)
        assert ctx.orders == [("BUY", CE, LOT)]

        await strategy.on_stop()

        assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
        assert ctx.position == 0

    asyncio.run(scenario())


@pytest.fixture
def exit_wall_clock(monkeypatch):
    clock = SimpleNamespace(now=REFERENCE_READY)

    class ExitDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.now.astimezone(tz)

    monkeypatch.setattr(opening_close, "datetime", ExitDateTime)
    return clock


@pytest.mark.parametrize("retry_via_clock", [True, False], ids=["clock", "spot-tick"])
def test_recent_fill_with_zero_fyers_position_can_reverse_after_confirmation(exit_wall_clock, retry_via_clock):
    async def scenario():
        ctx = OptionContext()
        position_quantity = AsyncMock(wraps=ctx.broker_position_quantity)
        ctx.broker_position_quantity = position_quantity
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await send_tick(strategy, ctx, REFERENCE_READY, REFERENCE + 3.05)
            ctx.entry_fill_at = REFERENCE_READY
            ctx.reported_position = 0
            crossing = REFERENCE_READY + timedelta(milliseconds=250)
            exit_wall_clock.now = crossing
            await send_tick(strategy, ctx, crossing, REFERENCE - 0.05)
            position_quantity.assert_awaited_once_with(CE, Product.INTRADAY)
            assert ctx.orders == [("BUY", CE, LOT)]
            assert not strategy._halted

            ctx.reported_position = None
            exit_wall_clock.now = crossing + timedelta(milliseconds=499)
            await strategy.on_clock(exit_wall_clock.now)
            assert position_quantity.await_count == 1
            assert ctx.orders == [("BUY", CE, LOT)]

            ctx.flat_confirmed_ns = monotonic_ns()
            exit_wall_clock.now = crossing + timedelta(milliseconds=500)
            if retry_via_clock:
                await strategy.on_clock(exit_wall_clock.now)
            else:
                await send_tick(strategy, ctx, exit_wall_clock.now, REFERENCE - 1)
            assert position_quantity.await_args_list == [call(CE, Product.INTRADAY)] * 2
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT), ("BUY", PE, LOT)]
            assert ctx.flat_trace_origins == [ctx.flat_confirmed_ns]
            assert ctx.entry_limits[-1].dispatch_before_ns == ctx.flat_confirmed_ns + 50_000_000
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("reported_quantity", [0, LOT - 1], ids=["persistent-zero", "nonzero-mismatch"])
def test_recent_fill_position_mismatch_halts_when_not_transient(exit_wall_clock, reported_quantity):
    async def scenario():
        ctx = OptionContext()
        strategy = NiftyOpeningCloseReversalATMOptions(NiftyOpeningCloseReversalATMOptions.Params(), ctx)
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await send_tick(strategy, ctx, REFERENCE_READY, REFERENCE + 3.05)
            ctx.entry_fill_at = REFERENCE_READY
            ctx.reported_position = reported_quantity
            exit_wall_clock.now = REFERENCE_READY + timedelta(milliseconds=250)
            await send_tick(strategy, ctx, exit_wall_clock.now, REFERENCE - 0.05)
            assert ctx.orders == [("BUY", CE, LOT)]
            if reported_quantity == 0:
                assert not strategy._halted
                exit_wall_clock.now = REFERENCE_READY + timedelta(seconds=2, milliseconds=1)
                await strategy.on_clock(exit_wall_clock.now)

            assert strategy._halted
            assert ctx.orders == [("BUY", CE, LOT)]
            assert ctx.position == LOT

            ctx.reported_position = None
            exit_wall_clock.now += timedelta(milliseconds=500)
            await strategy.on_clock(exit_wall_clock.now)
            assert ctx.orders == [("BUY", CE, LOT), ("SELL", CE, LOT)]
            assert ctx.position == 0
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("reported_quantity", [0, 25, -65, 130])
def test_live_exit_requires_exact_intraday_ownership(reported_quantity):
    async def scenario():
        ctx = OptionContext()
        strategy = NiftyOpeningCloseReversalATMOptions(
            NiftyOpeningCloseReversalATMOptions.Params(), ctx, 60,
        )
        await strategy.on_start()
        try:
            await observe_opening_candle(strategy, ctx)
            await send_tick(strategy, ctx, REFERENCE_READY, 25_003.05)
            ctx.reported_position = reported_quantity
            await send_tick(strategy, ctx, REFERENCE_READY + timedelta(seconds=1), 24_999.95)
            assert ctx.orders == [("BUY", CE, LOT)]
            assert any("FYERS reports" in message for message in ctx.logs)
        finally:
            await strategy.on_stop()

    asyncio.run(scenario())


def test_deployment_rejects_other_brokers_before_resync(client, monkeypatch):
    runner = client.app.state.strategy_runner
    (deployment,) = [
        deployment for deployment in runner.deployments.values()
        if deployment.strategy is NiftyOpeningCloseReversalATMOptions
    ]
    created = client.post("/api/strategies", headers=AUTH, json={
        "deployment_key": deployment.key,
        "account_id": ACCOUNT,
        "symbol": SYMBOL,
        "timeframe": "1m",
    })
    assert created.status_code == 201, created.text
    instance_id = created.json()["id"]
    start = f"/api/strategies/{instance_id}/start"
    service = runtime(client).service

    async def unexpected_resync():
        pytest.fail("Account validation must precede broker operations")

    monkeypatch.setattr(service, "resync", unexpected_resync)
    for broker in ("paper", "zerodha"):
        monkeypatch.setattr(service, "name", broker)
        blocked = client.post(start, headers=AUTH)
        assert blocked.status_code == 409, blocked.text
        assert blocked.json()["detail"] == "This strategy requires a live FYERS or ARROW account"
