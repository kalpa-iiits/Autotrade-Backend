"""Live legs for the paired opening EMA strategy."""

import asyncio
import logging
from dataclasses import dataclass
from datetime import date, datetime, time
from math import fsum, isfinite
from time import monotonic_ns

from app.core.db import utcnow
from app.orders.schemas import Order, OrderStatus, Side
from app.strategies.instruments import option_side
from app.strategies.base import OPENING_EXECUTION_BROKERS, MARKET_OPEN, OptionEntryLimits, Tick
from app.strategies.builtin.nifty_open_reference_futures import (
    EXIT_RETRY, IST, MAX_OPTION_BOOK_AGE_MS, MAX_ENTRY_TICK_AGE_NS, PRODUCT, NiftyOpenReferenceFutures,
)
from app.strategies.opening_ema_basket import (
    ARM_AT, BASKET_TARGET, EMA_LENGTH, EXIT_AT, MINUTE, SECOND, SIGNALS_FROM, TRADE_TARGET, SecondConfirmation,
)
from app.strategies.opening_option_pairs import SELECT_AT, SELECTION_END, STRIKE_OFFSET, STRIKE_STEP

TP_REASON = "50-point EMA leg target"
BASKET_REASON = "100-point EMA basket target"
SESSION_REASON = "15:00 IST EMA basket square-off"
REVERSAL_REASON = "Opposite one-second EMA confirmation"
BREAKOUT_REFERENCE = SELECT_AT
BREAKOUT_FROM = SELECTION_END
BREAKOUT_WINDOW = f"{BREAKOUT_REFERENCE:%H:%M:%S}–{BREAKOUT_FROM:%H:%M:%S}"
BREAKOUT_ENTRY_CUTOFF = time(13, 0)
BREAKOUT_STOP_POINTS = 5
BREAKOUT_TARGET_POINTS = 80
BREAKOUT_ENTRY_REASON = "Opening option body high breakout"
BREAKOUT_STOP_REASON = "Opening option body high minus 5-point stop"
LEGACY_BREAKOUT_STOP_REASON = "09:22 option high minus 5-point stop"
LEGACY_BREAKOUT_LOCK_REASON = "09:22 profit-lock stop"
BREAKOUT_TARGET_REASON = f"{BREAKOUT_TARGET_POINTS}-point breakout target"
LEGACY_BREAKOUT_TARGET_REASONS = ("120-point breakout target", "200-point breakout target", "440-point breakout target")


@dataclass(frozen=True)
class FillSummary:
    side: Side
    units: int
    price: float | None
    reason: str | None = None
    parts: tuple[tuple[int, float], ...] = ()


class PremiumPoints:
    """Account for partial fills in premium points per completed position."""

    def __init__(self, fills: dict[str, FillSummary]) -> None:
        self.fills = fills
        self.recalculate()

    def recalculate(self) -> None:
        self.position = self.units = self.tp_side = 0
        self.cash = self.realized = self.entered_cost = 0.0
        self.priced = True
        self.has_entered = False
        for fill in self.fills.values():
            if not fill.units:
                continue
            direction = 1 if fill.side == Side.BUY else -1
            self.priced = self.priced and fill.price is not None
            for units, price in fill.parts or ((fill.units, fill.price or 0.0),):
                self._apply_fill(direction, units, price, fill.reason)

    def _apply_fill(self, direction: int, units: int, price: float, reason: str | None) -> None:
        if direction * self.position < 0:
            closing = min(abs(self.position), units)
            self.position += direction * closing
            self.cash -= direction * closing * price
            units -= closing
            if not self.position:
                self.realized += self.cash / self.units
                self.tp_side = -direction if reason == TP_REASON else 0
                self.units = 0
                self.cash = self.entered_cost = 0.0
        if units:
            self.has_entered = True
            self.position += direction * units
            self.units += units
            self.entered_cost += units * price
            self.cash -= direction * units * price
            self.tp_side = 0

    def points_at(self, price: float) -> float:
        return self.realized + ((self.cash + self.position * price) / self.units if self.units else 0)


class LiveEmaBasket:
    """Share the confirmation clock and daily stop between both owned contracts."""

    def __init__(self) -> None:
        self.legs: dict[str, NiftyAutoOpeningEmaLeg] = {}
        self.second: datetime | None = None
        self.closes: dict[str, float] = {}
        self.opens: dict[str, Tick] = {}
        self.processed_opens: set[str] = set()
        self.marks: dict[str, float] = {}
        self.halt_reason: str | None = None

    def halt(self, reason: str) -> None:
        if self.halt_reason is None:
            self.halt_reason = reason
            self.processed_opens.clear()
            for leg in self.legs.values():
                leg.queued = 0
                leg.ctx.checkpoint_in_background({"ema_basket_halt": reason})

    def check_target(self) -> None:
        if len(self.legs) != 2 or not all(leg.basket_target_enabled and leg.priced for leg in self.legs.values()):
            return
        points = fsum(leg.points.points_at(self.marks.get(side, 0.0)) for side, leg in self.legs.items())
        if all(not leg.ctx.position or side in self.marks for side, leg in self.legs.items()):
            if round(points, 9) >= BASKET_TARGET:
                self.halt(BASKET_REASON)

    def advance(self, second: datetime) -> None:
        previous = self.second
        if previous is not None and previous >= second:
            return
        if previous is not None and self.closes and self.halt_reason is None:
            if self.opens.keys() - self.processed_opens:
                self.check_target()
            self.marks.update(self.closes)
            self.check_target()
            if self.halt_reason is None and SIGNALS_FROM <= (previous + SECOND).time() < EXIT_AT:
                for side, close in self.closes.items():
                    if (leg := self.legs.get(side)) is not None:
                        leg.confirm(previous, close)
        self.second = second
        self.closes.clear()
        self.opens.clear()
        self.processed_opens.clear()

    def trade(self, leg: "NiftyAutoOpeningEmaLeg", second: datetime, tick: Tick) -> None:
        self.advance(second)
        if second != self.second:
            return
        side = leg.side
        opened = side not in self.closes
        self.closes[side] = tick.price
        if opened:
            self.opens[side] = tick
            self.marks[side] = tick.price
            if second.time() >= EXIT_AT:
                self.halt(SESSION_REASON)
            elif self.halt_reason is None and all(not current.ctx.position or key in self.opens
                                                  for key, current in self.legs.items()):
                self.check_target()
        if self.halt_reason is None:
            leg.observe_target(tick.price, second)
        if opened and (self.halt_reason is not None or all(
            not current.ctx.position or key in self.opens for key, current in self.legs.items()
        )):
            for key, observed in self.opens.items():
                if key not in self.processed_opens and (current := self.legs.get(key)) is not None:
                    self.processed_opens.add(key)
                    current.observe_open(second, observed)


class NiftyAutoOpeningEmaLeg(NiftyOpenReferenceFutures):
    name = "nifty_preopen_option_reference"
    target_points = TRADE_TARGET
    basket_target_enabled = True
    square_off_time = EXIT_AT
    ema_seed_period = 1
    required_execution_brokers = OPENING_EXECUTION_BROKERS
    allow_recovery_with_invalid_size = True
    low_latency_order_submission = False
    description = (
        f"Automatically selects a NIFTY call and put at {ARM_AT:%H:%M} IST. Either leg can go long or short "
        f"against its own one-minute EMA({EMA_LENGTH}) and reverse on an opposite confirmation. "
        f"The trade target is {TRADE_TARGET} points and the daily basket target is {BASKET_TARGET} points."
    )
    tags = ("NIFTY Options", "Long and short", "Live ticks")
    backtest_unavailable = "Use scripts.replay_opening_ema_basket with one-second and one-minute CSVs for both option contracts."
    backtest_note = backtest_unavailable

    @classmethod
    def rules(cls, params) -> list[dict]:
        return [
            {"kind": "filter", "title": f"{ARM_AT:%H:%M} IST option selection", "conditions": [
                "Select a call and put on the nearest expiry using 100-point strikes, each more than 100 points in the money.",
                f"Update each leg’s EMA({EMA_LENGTH}) using completed one-minute candles.",
                "Require a fresh two-sided broker WebSocket book on both contracts for entries and reversals.",
                f"Evaluate closes from {SIGNALS_FROM:%H:%M:%S} IST. An equal close or a missing second resets confirmation.",
            ]},
            {"kind": "entry_long", "title": "Long entry", "conditions": [
                "Two consecutive one-second closes strictly above the EMA confirm a long entry.",
                "A first long entry requires a close strictly below the EMA immediately before the two above-EMA closes.",
            ]},
            {"kind": "entry_short", "title": "Short entry", "conditions": [
                "Two consecutive one-second closes strictly below the EMA confirm a short entry.",
                "A first short entry requires a close strictly above the EMA immediately before the two below-EMA closes.",
            ]},
            {"kind": "exit", "title": "Reversal", "conditions": [
                "Act at the next observed one-second open. Opposite confirmation closes the current position and opens the reverse position.",
            ]},
            {"kind": "exit", "title": "Trade and basket exits", "conditions": [
                f"Take profit at {TRADE_TARGET} premium points per trade. Only an opposite confirmation can re-enter after a target.",
                f"When combined realized and open P&L reaches {BASKET_TARGET} points at a one-second open or close, flatten both legs and stop trading for the day.",
                f"A close-based basket exit waits for the next observed open. Close remaining positions at the first observed one-second open at or after {EXIT_AT:%H:%M} IST.",
            ]},
        ]

    async def on_start(self) -> None:
        state = self.ctx.strategy_state
        self._selection_day = date.fromisoformat(state["selection_day"])
        if state["contract"] != self.ctx.symbol:
            raise ValueError("The selected option does not match this instance")
        await super().on_start()
        self._capture_open = self._day == self._selection_day
        self._ema_valid_until = datetime.combine(self._day, ARM_AT, IST)
        self._last_slot: tuple[datetime, float] | None = None
        self.confirmation = SecondConfirmation()
        self.queued = 0
        self._reversing = 0
        self._quote_wait: tuple[int, datetime, Tick] | None = None
        self._tp_pending = False
        self._submitted_reason: str | None = None
        self._entry_transition: tuple[int, int] | None = None
        self._pending_direction = 0
        self._dropped_second: datetime | None = None
        self.side = option_side(self.ctx.symbol)
        if self.side is None:
            raise ValueError("The selected contract is not a call or put")
        self.points = PremiumPoints(await self.ctx.opening_ema_fills(self._selection_day))
        self.basket = self.ctx.live_ema_basket(self._selection_day)
        self.basket.legs[self.side] = self
        halt = state.get("ema_basket_halt")
        if halt is not None and (self.basket_target_enabled or halt != BASKET_REASON):
            self.basket.halt(halt)
        elif self.basket.halt_reason is not None:
            self.ctx.checkpoint_in_background({"ema_basket_halt": self.basket.halt_reason})

    def on_opening_ema_order(self, order: Order, reason: str | None) -> None:
        units = order.filled_quantity or (order.quantity if order.status == OrderStatus.FILLED else 0)
        if not units:
            return
        previous = self.points.fills.get(order.id)
        average = (previous.price if previous and units == previous.units and order.filled_price is None
                   else order.filled_price)
        parts = ()
        if previous is not None and previous.price is not None and average is not None:
            if units == previous.units and average == previous.price:
                parts = previous.parts
            elif units > previous.units:
                added = units - previous.units
                price = (units * average - previous.units * previous.price) / added
                if isfinite(price) and price > 0:
                    prior_parts = previous.parts or ((previous.units, previous.price),)
                    parts = (*prior_parts, (added, price))
        fill = FillSummary(order.side, units, average,
                           reason or (previous.reason if previous else self._submitted_reason), parts)
        if fill != previous:
            self.points.fills[order.id] = fill
            self.points.recalculate()

    @property
    def priced(self) -> bool:
        return self.points.priced and self.points.position == self.ctx.position

    def _set_ema(self, minute: datetime, ema: float) -> None:
        if self._ema is not None:
            self._last_slot = self._ema_valid_until, self._ema
        super()._set_ema(minute, ema)

    def confirm(self, second: datetime, close: float) -> None:
        if second == self._dropped_second:
            return
        ema = None
        if self._ema_valid_until - MINUTE <= second < self._ema_valid_until:
            ema = self._ema
        elif self._last_slot is not None and self._last_slot[0] - MINUTE <= second < self._last_slot[0]:
            ema = self._last_slot[1]
        confirmed = self.confirmation.observe(second, close, ema, require_crossing=not self.points.has_entered)
        current = (self.ctx.position > 0) - (self.ctx.position < 0) or self.points.tp_side
        if confirmed and confirmed != current:
            self.queued = confirmed
        elif confirmed and self._reversing and confirmed != self._reversing:
            self._reversing = 0

    def observe_open(self, second: datetime, tick: Tick) -> None:
        self._quote_wait = None
        if self.basket.halt_reason is not None:
            self._route(0, self.basket.halt_reason, second)
            return
        if second.time() < SIGNALS_FROM:
            return
        if self.queued:
            self._reversing, self.queued = self.queued, 0
        if self.ctx.position * self._reversing > 0:
            self._reversing = 0
        if not self._reversing:
            return
        if not self._basket_entry_ready():
            self._reversing = 0
            return
        missing_books = self._missing_live_books()
        if missing_books:
            self._quote_wait = (self._reversing, second, tick)
            self._reversing = 0
            self.ctx.log(f"EMA entry at {second:%H:%M:%S} IST waiting for fresh bid and ask on "
                         f"{', '.join(missing_books)}")
            return
        self._route(self._reversing, REVERSAL_REASON, second, tick)

    def _basket_entry_ready(self) -> bool:
        return self.basket.halt_reason is None and len(self.basket.legs) == 2 and all(
            leg.ctx.auto_option_entry_enabled and leg.priced for leg in self.basket.legs.values()
        )

    def _missing_live_books(self) -> list[str]:
        return [leg.ctx.symbol for leg in self.basket.legs.values()
                if not leg.ctx.has_fresh_stream_bbo(MAX_OPTION_BOOK_AGE_MS)]

    def _basket_can_enter(self) -> bool:
        return self._basket_entry_ready() and not self._missing_live_books()

    def _retry_quote_wait(self, now: datetime) -> None:
        if self._quote_wait is None:
            return
        direction, second, tick = self._quote_wait
        # A new quote can unblock the order only until the original opening tick expires.
        if (self.basket.second != second or now >= min(second + SECOND, self._entry_deadline)
                or tick.received_ns is None or monotonic_ns() >= tick.received_ns + MAX_ENTRY_TICK_AGE_NS
                or self.ctx.position * direction > 0 or not self._basket_entry_ready()):
            self._quote_wait = None
            return
        if self.ctx.opening_exit_action_pending or self._missing_live_books():
            return
        self._quote_wait = None
        self._reversing = direction
        self._route(direction, REVERSAL_REASON, second, tick)

    def opening_ema_entry_allowed(self, side: Side, units: int) -> bool:
        if self._entry_transition is None or self.ctx.order_pending or not self._basket_can_enter():
            return False
        before, after = self._entry_transition
        return self.ctx.position == before and before + (units if side == Side.BUY else -units) == after

    def submission_recovery_state(self) -> dict | None:
        if self._entry_transition is not None and self._entry_transition[0]:
            return {"signal_option": self.ctx.symbol, "option_reversal_from": self._entry_transition[0]}
        return None

    def observe_target(self, price: float, second: datetime) -> None:
        if not self.ctx.position:
            self._tp_pending = False
            return
        if not self.priced or not self.points.units:
            return
        basis = self.points.entered_cost / self.points.units
        side = 1 if self.ctx.position > 0 else -1
        if not self._tp_pending and round(side * (price - basis), 9) >= TRADE_TARGET:
            self._tp_pending = True
            self.queued = self._reversing = 0
            self._quote_wait = None
        if self._tp_pending:
            self._route(0, TP_REASON, second)

    def _route(self, desired: int, reason: str, second: datetime, tick: Tick | None = None) -> None:
        if self.ctx.opening_exit_action_pending:
            return
        if self.ctx.position or self.ctx.order_pending or desired:
            self.ctx.start_opening_exit_action(self._execute, desired, reason, second, tick)

    async def _execute(self, desired: int, reason: str, second: datetime, tick: Tick | None) -> None:
        if self.basket.halt_reason is not None:
            desired, reason = 0, self.basket.halt_reason
            self._reversing = 0
        position = self.ctx.position
        current = (position > 0) - (position < 0)
        if self.ctx.order_pending:
            if not desired or (current and desired != current and desired != self._pending_direction):
                await self.ctx.cancel_symbol_entry(self.ctx.symbol, reason)
            return
        if not desired and position:
            self._submitted_reason = reason
            self.ctx.start_execution_trace("exit")
            await self.ctx.close_position(self.ctx.symbol, position, reason, product=PRODUCT)
            return
        if not desired or desired == current or tick is None:
            return
        if not self._basket_can_enter() or not self.ctx.entry_orders_available:
            return
        quantity = self.ctx.quantity
        if not self.ctx.lot_size or quantity <= 0 or quantity % self.ctx.lot_size:
            return
        target = desired * quantity
        units = abs(target - position)
        if units > self.ctx.max_order_quantity:
            # A combined order can exceed the venue's order-size cap even when both sides fit.
            if position:
                self._submitted_reason = reason
                self.ctx.start_execution_trace("exit")
                await self.ctx.close_position(self.ctx.symbol, position, reason, product=PRODUCT)
            return
        deadline = min(second + SECOND, self._entry_deadline)
        limits = OptionEntryLimits(
            max_quote_age_ms=MAX_OPTION_BOOK_AGE_MS, max_spread_pct=None, submit_before=deadline,
            stream_only=True, dispatch_before_ns=(
                tick.received_ns + MAX_ENTRY_TICK_AGE_NS if tick.received_ns is not None else None
            ),
        )
        self.ctx.start_execution_trace("entry")
        order = self.ctx.buy if desired > 0 else self.ctx.sell
        self._submitted_reason = reason if position or reason == BREAKOUT_ENTRY_REASON else "Two one-second EMA closes"
        self._entry_transition = (position, target)
        self._pending_direction = desired
        try:
            await order(units, self._submitted_reason, product=PRODUCT, option_entry_limits=limits)
        finally:
            self._entry_transition = None
        if self.ctx.position * desired > 0:
            self._reversing = 0

    async def on_tick(self, tick: Tick) -> None:
        if tick.symbol != self.ctx.symbol or tick.traded_epoch is None or not isfinite(tick.price) or tick.price <= 0:
            return
        second = datetime.fromtimestamp(tick.traded_epoch, IST)
        if second.date() > self._selection_day and second.time() >= MARKET_OPEN:
            if not await self._waiting_on_legacy_stops(second):
                self._route(0, SESSION_REASON, second)
            return
        if second.date() != self._selection_day or second.time() < ARM_AT:
            return
        if await self._waiting_on_legacy_stops(second):
            return
        if self.ctx.dropped_ticks != self._dropped_ticks:
            self._dropped_ticks = self.ctx.dropped_ticks
            self._dropped_second = second
            self.confirmation = SecondConfirmation()
            self.queued = self._reversing = 0
            self._quote_wait = None
        self._refresh_reference(second)
        self.basket.trade(self, second, tick)
        if self._quote_wait is not None:
            self._retry_quote_wait(utcnow())

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST).replace(microsecond=0)
        if await self._waiting_on_legacy_stops(now):
            return
        self._retry_quote_wait(utcnow())
        if now.date() == self._selection_day:
            self._refresh_reference(now)
            if ((self.basket.halt_reason is not None or now.time() >= EXIT_AT)
                    and self.ctx.opening_ema_entry_pending and not self.ctx.opening_exit_action_pending):
                self.ctx.start_opening_exit_action(self.ctx.cancel_symbol_entry, self.ctx.symbol,
                                                   self.basket.halt_reason or SESSION_REASON)

    async def on_stop(self) -> None:
        if self.basket.legs.get(self.side) is self:
            del self.basket.legs[self.side]
            self.basket.closes.pop(self.side, None)
            self.basket.opens.pop(self.side, None)
            self.basket.marks.pop(self.side, None)
        await super().on_stop()

    def opening_status(self, now: datetime) -> str:
        if self.basket.halt_reason is not None:
            return self.basket.halt_reason
        if now.astimezone(IST).time() >= EXIT_AT:
            return "Entry window closed"
        if len(self.basket.legs) != 2:
            return "Waiting for both option legs"
        if not all(leg.ctx.has_fresh_stream_bbo(MAX_OPTION_BOOK_AGE_MS) for leg in self.basket.legs.values()):
            return "Waiting for live bid and ask on both option legs"
        return "EMA(100) reference ready" if self._ema is not None else "Waiting for 1-minute EMA(100)"


class NiftyAutoOpeningEmaLegTP50(NiftyAutoOpeningEmaLeg):
    name = "nifty_preopen_option_reference_tp50"
    target_points = BREAKOUT_TARGET_POINTS
    basket_target_enabled = False
    low_latency_order_submission = True
    inline_arrow_dispatch = True
    description = (
        f"Select NIFTY options at {SELECT_AT:%H:%M:%S} IST. Buy on the first trade above each option’s "
        f"{BREAKOUT_WINDOW} IST candle body from {BREAKOUT_FROM:%H:%M:%S} IST. "
        "After a stop, wait for a trade strictly inside the body before buying a fresh break above it. "
        f"The stop is {BREAKOUT_STOP_POINTS} points below that high. "
        f"Take profit at +{BREAKOUT_TARGET_POINTS} premium points from the actual entry fill. "
        f"New entries close at {BREAKOUT_ENTRY_CUTOFF:%H:%M} IST."
    )
    tags = ("NIFTY Options", "Long only", "Live ticks")
    backtest_unavailable = "This strategy requires intraminute trade data for both selected option contracts."
    backtest_note = backtest_unavailable

    @classmethod
    def rules(cls, params) -> list[dict]:
        return [
            {"kind": "filter", "title": f"{SELECT_AT:%H:%M:%S} IST option selection", "conditions": [
                f"Round NIFTY spot to the nearest {STRIKE_STEP} points to set ATM, rounding halfway values up.",
                f"Select the nearest-expiry CE at ATM minus {STRIKE_OFFSET} and PE at ATM plus {STRIKE_OFFSET}.",
                f"Use the open and close of each option’s {BREAKOUT_WINDOW} IST candle as the body boundaries.",
            ]},
            {"kind": "entry_long", "title": "Opening body high breakout", "conditions": [
                f"From {BREAKOUT_FROM:%H:%M:%S} IST, buy on the first trade tick strictly above this option’s body high.",
                "Price the order using this option’s own fresh streaming quote.",
                "After a stop-loss exit, wait until this option is flat and its orders are settled.",
                "A trade strictly between the body low and high then re-arms a fresh break above the high.",
                "A take-profit exit ends entries for that option for the session.",
                f"Stop new entries and re-entries at {BREAKOUT_ENTRY_CUTOFF:%H:%M} IST.",
            ]},
            {"kind": "exit", "title": "Stop, target and square-off", "conditions": [
                f"Exit when the option premium reaches or falls below the stop, "
                f"{BREAKOUT_STOP_POINTS} points below the body high.",
                f"Take profit at +{cls.target_points} premium points from the actual entry fill.",
                f"Exit remaining positions at or after {EXIT_AT:%H:%M} IST.",
            ]},
        ]

    async def on_start(self) -> None:
        await super().on_start()
        self._entry_deadline = datetime.combine(self._selection_day, BREAKOUT_ENTRY_CUTOFF, IST)
        self._breakout_start = datetime.combine(self._selection_day, BREAKOUT_REFERENCE, IST)
        self._breakout_from = datetime.combine(self._selection_day, BREAKOUT_FROM, IST)
        self._capture_breakout = utcnow() <= self._breakout_start
        self._capture_open_price: float | None = None
        self._capture_close_price: float | None = None
        self._range_task: asyncio.Task[tuple[float, float] | None] | None = None
        self._range_retry_at = self._breakout_from
        high = self.ctx.strategy_state.get("breakout_high")
        self.reference_high = high if type(high) in (float, int) and isfinite(high) and high > 0 else None
        low = self.ctx.strategy_state.get("breakout_low")
        self.reference_low = low if (type(low) in (float, int) and isfinite(low)
                                     and self.reference_high is not None and 0 < low <= self.reference_high) else None
        # Older same-session bindings may still need their saved stop to manage exposure.
        spot_epoch = self.ctx.strategy_state.get("spot_epoch")
        self._legacy_range = not self.ctx.strategy_state.get("breakout_body") and (
            self.reference_high is not None
            or (type(spot_epoch) is int and spot_epoch >= int(self._breakout_from.timestamp()))
        )
        reentry_after = self.ctx.strategy_state.get("breakout_reentry_after")
        self._reentry_after = reentry_after if isinstance(reentry_after, str) else None
        reason = self.ctx.strategy_state.get("breakout_exit_reason")
        self._risk_exit_reason = reason if reason in (
            BREAKOUT_STOP_REASON, LEGACY_BREAKOUT_STOP_REASON, LEGACY_BREAKOUT_LOCK_REASON,
            BREAKOUT_TARGET_REASON, *LEGACY_BREAKOUT_TARGET_REASONS,
        ) else None
        if self._risk_exit_reason is None and self.ctx.strategy_state.get("breakout_stop_hit") is True:
            self._risk_exit_reason = BREAKOUT_STOP_REASON
        if self._risk_exit_reason:
            self._exit_reason = self._risk_exit_reason

    async def _load_breakout_range(self) -> tuple[float, float] | None:
        try:
            async with asyncio.timeout(5):
                candles = await self.ctx.five_second_history(self._selection_day, self._selection_day)
        except Exception as error:
            self.ctx.log(f"Opening reference candle unavailable: {error}", level=logging.WARNING)
            return None
        rows = sorted({(c.start, c.open, c.close) for c in candles
                       if self._breakout_start <= c.start < self._breakout_from})
        if not rows or len(rows) != len({row[0] for row in rows}):
            return None
        opened, closed = rows[0][1], rows[-1][2]
        if all(isfinite(price) and price > 0 for price in (opened, closed)):
            return max(opened, closed), min(opened, closed)
        return None

    def _refresh_breakout_range(self, now: datetime, *, trade: bool = False) -> None:
        if self._legacy_range or self.reference_low is not None or now < self._breakout_from:
            return
        observed = None
        if self.reference_high is None:
            observed = self.ctx.opening_option_reference_body(self._selection_day)
            if (observed is None and self._capture_breakout and self._capture_open_price is not None
                    and self._capture_close_price is not None):
                observed = (max(self._capture_open_price, self._capture_close_price),
                            min(self._capture_open_price, self._capture_close_price))
            # Process queued reference ticks before sealing a streamed body.
            if observed is not None and not trade:
                return
        if observed is None and self._range_task is not None:
            if not self._range_task.done():
                return
            observed = self._range_task.result()
            self._range_task = None
        if observed is None or (self.reference_high is not None and observed[1] > self.reference_high):
            if now >= self._range_retry_at and (now < self._entry_deadline or self.ctx.position):
                self._range_retry_at = now + 5 * SECOND
                self._range_task = asyncio.create_task(self._load_breakout_range())
            return
        high, self.reference_low = observed
        if self.reference_high is None:
            self.reference_high = high
        self.ctx.checkpoint_in_background({
            "breakout_high": self.reference_high, "breakout_low": self.reference_low,
            "breakout_body": True,
        })

    def _entry_tick_fresh(self, second: datetime, tick: Tick, now: datetime) -> bool:
        return (now < min(second + SECOND, self._entry_deadline)
                and tick.received_ns is not None and monotonic_ns() < tick.received_ns + MAX_ENTRY_TICK_AGE_NS)

    async def _execute(self, desired: int, reason: str, second: datetime, tick: Tick | None) -> None:
        if desired and self.ctx.position:
            return
        await super()._execute(desired, reason, second, tick)

    def _basket_can_enter(self) -> bool:
        return (not self._legacy_range and self.basket.halt_reason is None
                and self.ctx.auto_option_entry_enabled and self.priced and self._risk_exit_reason is None
                and (not self.points.has_entered or (
                    self._reentry_after is not None and self._reentry_after == self._last_filled_buy()
                )))

    def _last_filled_buy(self) -> str | None:
        return next((key for key in reversed(self.points.fills)
                     if self.points.fills[key].side == Side.BUY and self.points.fills[key].units), None)

    def _rearm_after_stop(self, price: float) -> None:
        if (self._legacy_range
                or self._risk_exit_reason not in (BREAKOUT_STOP_REASON, LEGACY_BREAKOUT_STOP_REASON, LEGACY_BREAKOUT_LOCK_REASON)
                or self.ctx.position or not self.priced or self.ctx.order_pending
                or self.ctx.opening_ema_entry_pending or self.ctx.opening_exit_action_pending
                or self.reference_low is None or self.reference_high is None
                or not self.reference_low < price < self.reference_high):
            return
        # The next filled buy consumes this re-entry, even if the process restarts before another tick.
        self._reentry_after = self._last_filled_buy()
        self._risk_exit_reason = self._exit_reason = self._exit_retry_at = None
        self.ctx.checkpoint_in_background({
            "breakout_reentry_after": self._reentry_after,
            "breakout_exit_reason": None,
            "breakout_stop_hit": False,
        })

    def opening_ema_entry_allowed(self, side: Side, units: int) -> bool:
        return side == Side.BUY and not self.ctx.position and super().opening_ema_entry_allowed(side, units)

    def observe_target(self, price: float, second: datetime) -> None:
        if self._risk_exit_reason:
            self._retry_breakout_exit(second)
            return
        if not (self.ctx.position > 0 or self._entry_transition is not None or self.ctx.opening_ema_entry_pending):
            return

        gain = None
        if self.ctx.position > 0 and self.priced and self.points.units:
            entry = self.points.entered_cost / self.points.units
            gain = round(price - entry, 9)

        stop = self._active_stop()
        if gain is not None and gain >= self.target_points:
            reason = BREAKOUT_TARGET_REASON
        elif stop is not None and price <= stop:
            reason = BREAKOUT_STOP_REASON
        else:
            return
        self._risk_exit_reason = self._exit_reason = reason
        self.ctx.checkpoint_in_background({"breakout_exit_reason": reason})
        self._retry_breakout_exit(second)

    def _active_stop(self) -> float | None:
        return None if self.reference_high is None else round(self.reference_high - BREAKOUT_STOP_POINTS, 9)

    def _retry_breakout_exit(self, second: datetime) -> None:
        reason = self._risk_exit_reason
        if reason is None or not (self.ctx.position > 0 or self.ctx.opening_ema_entry_pending):
            return
        now = utcnow()
        if (not self.ctx.opening_exit_action_pending
                and (self._exit_retry_at is None or now >= self._exit_retry_at)):
            self._exit_retry_at = now + EXIT_RETRY
            self._route(0, reason, second)

    async def on_tick(self, tick: Tick) -> None:
        if tick.symbol != self.ctx.symbol or tick.traded_epoch is None or not isfinite(tick.price) or tick.price <= 0:
            return
        second = datetime.fromtimestamp(tick.traded_epoch, IST)
        if second.date() > self._selection_day and second.time() >= MARKET_OPEN:
            if not await self._waiting_on_legacy_stops(second):
                self._route(0, SESSION_REASON, second)
            return
        if second.date() != self._selection_day or second < self._breakout_start or tick.traded_epoch < self._last_trade_epoch:
            return
        self._last_trade_epoch = tick.traded_epoch
        if self.ctx.dropped_ticks != self._dropped_ticks:
            self._dropped_ticks = self.ctx.dropped_ticks
            if self.reference_high is None:
                self._capture_breakout = False
        if self._breakout_start <= second < self._breakout_from and self._capture_breakout:
            if self._capture_open_price is None:
                self._capture_open_price = tick.price
            self._capture_close_price = tick.price
        self._refresh_breakout_range(second, trade=True)
        if await self._waiting_on_legacy_stops(second):
            return
        if second.time() >= EXIT_AT:
            self.basket.halt(SESSION_REASON)
        if self.basket.halt_reason is not None:
            self._route(0, self.basket.halt_reason, second)
            return
        if self._risk_exit_reason and self._entry_tick_fresh(second, tick, utcnow()):
            self._rearm_after_stop(tick.price)
        self.observe_target(tick.price, second)
        if (self.reference_high is not None and tick.price > self.reference_high
                and self._breakout_from <= second < self._entry_deadline
                and not (self.ctx.position or self.ctx.order_pending)
                and self._entry_tick_fresh(second, tick, utcnow()) and self._basket_can_enter()):
            self._route(1, BREAKOUT_ENTRY_REASON, second, tick)

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if await self._waiting_on_legacy_stops(now):
            return
        if now.date() > self._selection_day and now.time() >= MARKET_OPEN:
            self._route(0, SESSION_REASON, now)
        elif now.date() == self._selection_day:
            self._refresh_breakout_range(now)
            if now.time() >= EXIT_AT:
                self.basket.halt(SESSION_REASON)
                self._route(0, self.basket.halt_reason, now)
            elif self._risk_exit_reason:
                self._retry_breakout_exit(now)
            elif (now >= self._entry_deadline and self.ctx.opening_ema_entry_pending
                    and not self.ctx.opening_exit_action_pending):
                self.ctx.start_opening_exit_action(
                    self.ctx.cancel_symbol_entry, self.ctx.symbol, f"{BREAKOUT_ENTRY_CUTOFF:%H:%M} IST entry cutoff",
                )

    async def on_stop(self) -> None:
        if self._range_task is not None:
            self._range_task.cancel()
            await asyncio.gather(self._range_task, return_exceptions=True)
        await super().on_stop()

    def opening_status(self, now: datetime) -> str:
        if self.basket.halt_reason is not None or now.astimezone(IST).time() >= EXIT_AT:
            return self.basket.halt_reason or "Entry window closed"
        if now >= self._entry_deadline and not self.ctx.position:
            return f"Entry window closed at {BREAKOUT_ENTRY_CUTOFF:%H:%M} IST"
        if self._risk_exit_reason:
            if self._risk_exit_reason in (BREAKOUT_STOP_REASON, LEGACY_BREAKOUT_STOP_REASON, LEGACY_BREAKOUT_LOCK_REASON) and not self.ctx.position:
                return "Waiting for a trade inside the reference body after the stop"
            return self._risk_exit_reason
        if self._legacy_range and not self.ctx.position:
            return "Waiting for the next 09:15:30 IST option selection"
        if self.reference_high is None:
            return f"Waiting for the {BREAKOUT_WINDOW} IST option body"
        return f"Reference high {self.reference_high:.2f} · Stop {self._active_stop():.2f}"
