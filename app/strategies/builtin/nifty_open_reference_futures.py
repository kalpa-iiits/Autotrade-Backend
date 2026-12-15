"""The fixed one-point opening-reference strategy, evaluated on the selected contract's ticks."""

import logging
import re
from datetime import date, datetime, time, timedelta
from math import isfinite
from time import monotonic_ns
from zoneinfo import ZoneInfo

from app.core.db import utcnow
from app.orders.schemas import Product
from app.strategies.base import MARKET_OPEN, OptionEntryLimits, Strategy, Tick
from app.strategies.instruments import OPTION_SYMBOL

IST = ZoneInfo("Asia/Kolkata")
OPEN_CAPTURE_END = time(9, 15, 5)
ENTRY_CUTOFF = time(9, 19)
SQUARE_OFF = time(15, 29, 55)
ENTRY_GAP = 50
STOP = 100
TARGET_POINTS = 100
MAX_ENTRY_TICK_AGE_NS = 250_000_000
MAX_OPTION_BOOK_AGE_MS = 250.0
EXIT_RETRY = timedelta(milliseconds=250)
BROKER_STOP_BUFFER = 9.0
FUTURE = re.compile(r"[A-Z0-9&-]+\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)FUT")
PRODUCT = Product.DELIVERY  # FYERS MARGIN / Kite NRML keeps the late exit under strategy control.


class NiftyOpenReferenceFutures(Strategy):
    # Retain the identifier used by existing futures deployments.
    name = "nifty_open_reference_futures"
    target_points = TARGET_POINTS
    reference_shift_points: int | None = None
    description = (
        "Buy a selected futures or options contract above its 09:15 open "
        f"with a one-point stop and a {TARGET_POINTS}-point target."
    )
    tags = ("Futures", "Options", "Live ticks", "1-point stop")
    timeframes = ("1m",)
    default_timeframe = "1m"
    capital_sizing = False
    default_instrument_lot = True
    allow_recovery_with_invalid_size = False
    primary_symbol_only = True
    track_primary_entry_fill = True
    reconcile_closed_contract_history = False
    keep_running_on_reconciliation_error = True
    trade_during_reconciliation = True
    low_latency_order_submission = True
    cancel_unfilled_option_entries = True
    resume_pending_option_entries = False
    broker_dispatch_target_ms = 2.0
    clock_interval = 0.05
    backtest_unavailable = (
        "This tick strategy needs 5-second data for the selected contract and both intrabar price paths. "
        "The regular candle tester cannot reproduce the calibrated fills."
    )
    backtest_note = backtest_unavailable

    @classmethod
    def uses_instrument_lot(cls, symbol: str) -> bool:
        exchange, _, code = symbol.rpartition(":")
        return exchange in ("", "NSE", "NFO") and bool(
            FUTURE.fullmatch(code) or OPTION_SYMBOL.search(code)
        )

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if not cls.uses_instrument_lot(symbol):
            raise ValueError("Select a listed equity or index futures or option contract")

    @classmethod
    def rules(cls, params) -> list[dict]:
        opening_rules = [
            "Select a listed equity or index futures or option contract and start before 09:15 IST.",
            "The selected contract's first eligible trade in the opening five seconds sets the reference.",
        ]
        if cls.reference_shift_points is not None:
            opening_rules.append(
                f"Once per option leg per session, if the premium falls {cls.reference_shift_points} "
                "points from its day open, reset its reference to the first traded price at or below that level."
            )
        return [
            {"kind": "filter", "title": "Opening reference", "conditions": opening_rules},
            {"kind": "entry_long", "title": "Long", "conditions": ["Enter at or above the reference plus 0.50 points."]},
            {"kind": "exit", "title": "Stops, target and re-entry", "conditions": [
                f"Stop 1.00 point or take profit {cls.target_points} points from the actual entry fill.",
                "After an option stop above the opening reference, re-enter at or above the previous fill. "
                "A touch of the opening reference restores the opening breakout.",
                "After a target or a futures stop above the opening reference, wait for a reference touch.",
                "Stop new entries at 09:19 IST. Exit a remaining position from 15:29:55 IST.",
            ]},
        ]

    async def on_start(self) -> None:
        self.check_symbol(self.ctx.symbol)
        if (self.ctx.positions.keys() | self.ctx.pending_order_symbols) - {self.ctx.symbol}:
            raise ValueError("Reconcile positions and orders on the previously selected contract before starting")
        quantity = self.ctx.quantity
        if not self.ctx.lot_size or not quantity or quantity % self.ctx.lot_size:
            if not self.allow_recovery_with_invalid_size or not (self.ctx.position or self.ctx.order_pending):
                raise ValueError("Configure a whole-lot quantity within the selected contract's order limits")
            self.ctx.log("Entry quantity is invalid for the selected contract", level=logging.WARNING)
        self._is_option = OPTION_SYMBOL.search(self.ctx.symbol) is not None
        self._require_trade_epoch = self.ctx.broker_name == "fyers"
        if self._is_option and self._require_trade_epoch:
            self.best_option_quote_age_ms = MAX_OPTION_BOOK_AGE_MS
            self.low_latency_option_pricing = True
        now = utcnow().astimezone(IST)
        self._day: date = now.date()
        self._reference: int | None = None
        self._opening_epoch = 0
        self._entry_deadline = now
        self._wait_for_reference = False
        self._exit_reason: str | None = None
        self._exit_retry_at: datetime | None = None
        self._broker_stop_retry_at: datetime | None = None
        self._entry_cancel_retry_at: datetime | None = None
        self._cancel_recovered_entries = self.ctx.order_pending and not (
            self._broker_stop_enabled and self.ctx.broker_stop_pending
            and not getattr(self.ctx, "opening_entry_order_pending", False)
        )
        self._latest_tick: Tick | None = None
        self._last_trade_epoch = 0
        self._dropped_ticks = self.ctx.dropped_ticks
        self._reset_day(now, allow_open=now.time() < MARKET_OPEN)
        recovery = self.ctx.recoverable_strategy_state
        if self.ctx.order_pending and recovery and recovery.get("signal_option") == self.ctx.symbol:
            origin = recovery.get("option_reversal_from")
            if type(origin) is int and self.ctx.position * origin > 0:
                # An order from the old two-sided strategy may still be completing a stop.
                self._exit_reason = self._exit_reason or "1-point stop"
        if not self._capture_open:
            self.ctx.log("Started after the open; managing existing exposure and waiting for the next opening session")

    def _reset_day(self, now: datetime, *, allow_open: bool) -> None:
        self._day = now.date()
        self._opening_epoch = int(datetime.combine(self._day, MARKET_OPEN, IST).timestamp())
        self._entry_deadline = datetime.combine(self._day, ENTRY_CUTOFF, IST)
        self._capture_open = allow_open
        self._day_open: int | None = None
        self._reference = None
        self._stop_reentry: int | None = None
        self._wait_for_reference = False
        self._latest_tick = None
        self._last_trade_epoch = 0
        self._exit_reason = "Close a position carried past the previous session" if self._carried else None
        self._exit_retry_at = None
        self._broker_stop_retry_at = None
        self._waiting_for_stop_cancel = False
        self._overlap_exit_reason: str | None = None
        self._reentry_signal_tick: Tick | None = None
        self._reentry_attempt_tick: Tick | None = None
        self._entry_cancel_retry_at = None

    @property
    def _carried(self) -> bool:
        at = self.ctx.entry_fill_at
        return at is not None and at.astimezone(IST).date() < self._day

    def _opening_trade(self, tick: Tick, now: datetime) -> bool:
        if not self._capture_open or now.time() >= OPEN_CAPTURE_END:
            return False
        if tick.received_ns is not None and monotonic_ns() - tick.received_ns > MAX_ENTRY_TICK_AGE_NS:
            return False
        if tick.traded_epoch is None:
            return not self._require_trade_epoch
        return (
            self._opening_epoch <= tick.traded_epoch < self._opening_epoch + 5
        )

    def _update_reference(self, tick: Tick, now: datetime, price: int) -> None:
        if self._reference is None:
            if self._opening_trade(tick, now):
                self._day_open = self._reference = price
            return
        if (
            self._is_option and self.reference_shift_points is not None
            and self._reference == self._day_open
            and price <= self._reference - self.reference_shift_points * 100
            and (not self._require_trade_epoch or tick.traded_epoch is not None)
            and (tick.received_ns is None or monotonic_ns() - tick.received_ns <= MAX_ENTRY_TICK_AGE_NS)
        ):
            self._reference = price

    async def on_tick(self, tick: Tick) -> None:
        if tick.symbol != self.ctx.symbol or not isfinite(tick.price) or tick.price <= 0:
            return
        now = tick.at.astimezone(IST)
        if now.date() < self._day:
            return
        if now.date() > self._day:
            self._reset_day(now, allow_open=True)
        if now.time() < MARKET_OPEN:
            return
        if tick.traded_epoch is not None:
            if tick.traded_epoch < max(self._opening_epoch, self._last_trade_epoch):
                if now.time() >= SQUARE_OFF:
                    await self.on_clock(now)
                return
            self._last_trade_epoch = tick.traded_epoch
        price = round(tick.price * 100)
        self._consume_broker_stop_fill()
        self._update_reference(tick, now, price)
        if self.ctx.dropped_ticks != self._dropped_ticks:
            self._dropped_ticks = self.ctx.dropped_ticks
            self._capture_open = False
            self._reference = None
            self._stop_reentry = None
            self.ctx.log("Opening-reference entries paused after dropped ticks", level=logging.WARNING)
        self._latest_tick = tick
        if self._reference is not None and price <= self._reference:
            self._wait_for_reference = False
            self._stop_reentry = None
        if now.time() >= SQUARE_OFF or self.ctx.position and self._carried:
            await self._square_off(now)
            return
        if self._cancel_recovered_entries or now >= self._entry_deadline:
            await self._cancel_entries_if_needed(now)
        if self._broker_stop_enabled and getattr(self.ctx, "opening_reentry", None) is not None:
            self._manage_opening_reentry(now, tick=tick)
            return
        position = self.ctx.position
        if (
            self._broker_stop_enabled and position > 0 and self._exit_reason == "1-point stop"
            and (self.ctx.broker_stop_pending or self._waiting_for_stop_cancel)
            and (basis := self.ctx.symbol_entry_fill(self.ctx.symbol)) is not None
            and price - round(basis[0] * 100) >= self.target_points * 100
        ):
            # A rebound can hit the target while the triggered stop is still working.
            # Upgrade the latched exit while preserving the outstanding cancellation.
            self._latch_target()
        if self._exit_reason is not None:
            if self._broker_stop_enabled:
                self._reentry_signal_tick = tick if self._entry_trigger(now, tick) else None
                if self._reentry_signal_tick is not None:
                    self.ctx.capture_reentry_trigger(tick)
                    if await self._submit_opening_reentry(now):
                        return
            await self._finish_exit(now, tick)
        elif position:
            self._stop_reentry = None
            fill = self.ctx.symbol_entry_fill(self.ctx.symbol)
            side = 1 if position > 0 else -1
            if fill is None:
                if not self.ctx.order_pending:
                    await self._flatten(now, "Entry fill price unavailable")
                return
            entry_price = round(fill[0] * 100)
            move = side * (price - entry_price)
            if move <= -STOP or (self._broker_stop_enabled and self.ctx.broker_stop_triggered):
                self._set_stop_reentry(entry_price, price, long=side > 0)
                self._exit_reason = "1-point stop"
                await self._finish_exit(now, tick)
            elif move >= self.target_points * 100:
                self._latch_target()
                await self._finish_exit(now, tick)
            else:
                self._arm_broker_stop(now)
        elif now < self._entry_deadline:
            await self._enter(now, tick)

    def _entry_trigger(self, now: datetime, tick: Tick) -> bool:
        if (
            self._reference is None or self._wait_for_reference
            or round(tick.price * 100) < max(self._reference + ENTRY_GAP, self._stop_reentry or 0)
            or now >= self._entry_deadline
            or self._require_trade_epoch and tick.traded_epoch is None
        ):
            return False
        return tick.received_ns is None or monotonic_ns() - tick.received_ns <= MAX_ENTRY_TICK_AGE_NS

    async def _enter(self, now: datetime, tick: Tick, *, after_flat: bool = False,
                     reentry_exit_order_ids: tuple[str, ...] = ()) -> None:
        if (
            not self._entry_trigger(now, tick)
            or (not reentry_exit_order_ids and (self.ctx.position or self.ctx.order_pending))
            or self._broker_stop_enabled and self.ctx.broker_stop_action_pending
            or not self.ctx.entry_orders_available
        ):
            return
        quantity = self.ctx.quantity
        if not self.ctx.lot_size or not quantity or quantity % self.ctx.lot_size:
            return
        reason = "09:15 premium breakout" if self._is_option else "09:15 reference breakout"
        if not (self._broker_stop_enabled and (after_flat or reentry_exit_order_ids)
                and self.ctx.use_reentry_trigger(tick)):
            self.ctx.start_execution_trace("entry", flat_ns=monotonic_ns() if after_flat else None)
        if self._is_option and self.best_option_quote_age_ms is not None:
            limits = OptionEntryLimits(
                max_quote_age_ms=self.best_option_quote_age_ms,
                max_spread_pct=None, submit_before=self._entry_deadline, stream_only=True,
                dispatch_before_ns=(
                    tick.received_ns + MAX_ENTRY_TICK_AGE_NS
                    if self._broker_stop_enabled and tick.received_ns is not None else None
                ),
            )
            if reentry_exit_order_ids:
                self.ctx.start_broker_stop_action(
                    self.ctx.buy, quantity, reason, product=PRODUCT, option_entry_limits=limits,
                    reentry_exit_order_ids=reentry_exit_order_ids,
                )
            else:
                await self.ctx.buy(quantity, reason, product=PRODUCT, option_entry_limits=limits)
        else:
            await self.ctx.buy(
                quantity, reason, product=PRODUCT, submit_before=self._entry_deadline,
            )

    @property
    def _broker_stop_enabled(self) -> bool:
        return self._is_option and getattr(self.ctx, "broker_stop_enabled", False)

    @property
    def opening_fallback_exit_latched(self) -> bool:
        return (self._exit_reason is not None or self._overlap_exit_reason is not None
                or self.ctx.opening_reentry is not None)

    def _set_stop_reentry(self, entry_price: int, price: int, *, long: bool = True) -> None:
        above_reference = self._reference is not None and price > self._reference
        self._stop_reentry = entry_price if above_reference and self._is_option and long else None
        self._wait_for_reference = above_reference and self._stop_reentry is None

    def _consume_broker_stop_fill(self) -> bool:
        if not self._broker_stop_enabled or not (fill := self.ctx.take_broker_stop_fill()):
            return False
        if self._exit_reason is None:
            self._set_stop_reentry(round(fill[0] * 100), round(fill[1] * 100))
            self._exit_reason = "1-point stop"
        return True

    def _latch_target(self) -> None:
        self._wait_for_reference = True
        self._stop_reentry = None
        self._exit_reason = f"{self.target_points}-point target"
        self._exit_retry_at = None

    async def _submit_opening_reentry(self, now: datetime) -> bool:
        tick = self._reentry_signal_tick
        if (
            self._exit_reason != "1-point stop" or tick is None or tick is self._reentry_attempt_tick
            or not self._entry_trigger(now, tick) or self.ctx.broker_stop_action_pending
            or not (exit_ids := getattr(self.ctx, "working_reentry_exits", ()))
        ):
            return False
        self._reentry_attempt_tick = tick
        await self._enter(now, tick, reentry_exit_order_ids=exit_ids)
        return self.ctx.broker_stop_action_pending

    def _manage_opening_reentry(self, now: datetime, *, tick: Tick | None = None) -> None:
        overlap = self.ctx.opening_reentry
        if self._overlap_exit_reason is None and overlap.new_stop_triggered:
            self._overlap_exit_reason = "Re-entry 1-point stop"
            self._exit_retry_at = None
        if self._overlap_exit_reason is None and tick is not None and overlap.entry_price is not None:
            if tick.received_ns is not None and overlap.entry_received_ns is not None:
                after_entry = tick.received_ns >= overlap.entry_received_ns
            else:
                after_entry = overlap.entry_at is not None and tick.at >= overlap.entry_at
            move = round(tick.price * 100) - round(overlap.entry_price * 100) if after_entry else 0
            if move <= -STOP:
                self._overlap_exit_reason = "Re-entry 1-point stop"
                self._exit_retry_at = None
            elif move >= self.target_points * 100:
                self._overlap_exit_reason = f"Re-entry {self.target_points}-point target"
                self._exit_retry_at = None
        if self.ctx.broker_stop_action_pending:
            return
        if self._overlap_exit_reason is not None:
            self._exit_opening_reentry(now)
            return
        if self.ctx.complete_opening_reentry():
            self._exit_reason = None
            self._exit_retry_at = None
            self._waiting_for_stop_cancel = False
            self._broker_stop_retry_at = None
            self._arm_broker_stop(now)
            return
        if overlap.entry_price is not None and self._arm_broker_stop(
            now, quantity=self.ctx.opening_reentry_unprotected_new_quantity, basis=overlap.entry_price,
        ):
            return
        if self._exit_retry_at is not None and now < self._exit_retry_at:
            return
        self._exit_retry_at = now + EXIT_RETRY
        if (old_quantity := min(self.ctx.opening_reentry_old_quantity,
                                self.ctx.opening_unreserved_sell_quantity)):
            self.ctx.start_execution_trace("exit")
            self.ctx.start_broker_stop_action(
                self.ctx.close_unprotected_opening_position, old_quantity, "1-point stop", product=PRODUCT,
            )
        elif self.ctx.opening_reentry_old_broker_stop_pending:
            if self.ctx.opening_exit_replacement_blocked:
                return
            self.ctx.start_broker_stop_action(
                self.ctx.release_broker_stop, "1-point stop", bid_below_limit=True,
                order_ids=overlap.exit_order_ids,
            )

    def _exit_opening_reentry(self, now: datetime) -> None:
        reason = self._overlap_exit_reason
        if not (self.ctx.position or self.ctx.order_pending):
            self.ctx.clear_flat_opening_reentry()
            self._overlap_exit_reason = None
            self._exit_reason = None
            self._exit_retry_at = None
            self._wait_for_reference = True
            self._stop_reentry = None
            return
        if self._exit_retry_at is not None and now < self._exit_retry_at:
            return
        self._exit_retry_at = now + EXIT_RETRY
        if self.ctx.order_pending:
            if self.ctx.opening_entry_order_pending:
                self.ctx.start_broker_stop_action(self.ctx.cancel_symbol_entry, self.ctx.symbol, reason)
                return
            if self.ctx.broker_stop_pending and self.ctx.opening_exit_replacement_blocked:
                return
            self.ctx.start_broker_stop_action(self.ctx.cancel_opening_reentry_orders, reason)
        else:
            self.ctx.start_execution_trace("exit")
            self.ctx.start_broker_stop_action(
                self.ctx.close_position, self.ctx.symbol, self.ctx.position, reason,
                product=PRODUCT, buffered=True,
            )

    async def _square_off(self, now: datetime) -> None:
        reason = ("Close a position carried past the previous session" if self._carried
                  else "15:29:55 IST square-off")
        if self._broker_stop_enabled and getattr(self.ctx, "opening_reentry", None) is not None:
            if self._overlap_exit_reason != reason:
                self._overlap_exit_reason = reason
                self._exit_retry_at = None
            self._manage_opening_reentry(now)
        else:
            await self._flatten(now, reason)

    def _arm_broker_stop(self, now: datetime, *, quantity: int | None = None,
                         basis: float | None = None) -> bool:
        if not self._broker_stop_enabled or self.ctx.position <= 0:
            return False
        if self.ctx.broker_stop_action_pending or getattr(self.ctx, "opening_exit_replacement_blocked", False):
            return False
        if self._broker_stop_retry_at is not None and now < self._broker_stop_retry_at:
            return False
        available = getattr(self.ctx, "opening_unreserved_sell_quantity",
                            0 if self.ctx.order_pending else self.ctx.position)
        quantity = available if quantity is None else min(quantity, available)
        fill = self.ctx.symbol_entry_fill(self.ctx.symbol) if basis is None else None
        if quantity <= 0 or basis is None and fill is None:
            return False
        if basis is None:
            basis = fill[0]
        self._broker_stop_retry_at = now + EXIT_RETRY
        trigger = (round(basis * 100) - STOP) / 100
        self.ctx.start_broker_stop_action(
            self.ctx.arm_broker_stop, quantity, trigger, BROKER_STOP_BUFFER, product=PRODUCT,
        )
        return True

    async def _flatten(self, now: datetime, reason: str) -> None:
        self._exit_reason = reason
        if self._broker_stop_enabled:
            if self.ctx.broker_stop_action_pending:
                return
            if self._waiting_for_stop_cancel and not self.ctx.broker_stop_pending:
                self._waiting_for_stop_cancel = False
                self._exit_retry_at = None
        if self._exit_retry_at is not None and now < self._exit_retry_at:
            return
        if self._broker_stop_enabled and getattr(self.ctx, "opening_entry_order_pending", False):
            self._exit_retry_at = now + EXIT_RETRY
            if (reason == "1-point stop" and not self.ctx.opening_exit_replacement_blocked
                    and (unprotected := self.ctx.opening_unreserved_sell_quantity)):
                self.ctx.start_execution_trace("exit")
                self.ctx.start_broker_stop_action(
                    self.ctx.close_unprotected_opening_position, unprotected, reason, product=PRODUCT,
                )
            else:
                self.ctx.start_broker_stop_action(self.ctx.cancel_symbol_entry, self.ctx.symbol, reason)
            return
        if self._broker_stop_enabled and self.ctx.broker_stop_pending:
            if getattr(self.ctx, "opening_exit_replacement_blocked", False):
                return
            self._waiting_for_stop_cancel = True
            self._exit_retry_at = now + EXIT_RETRY
            self.ctx.start_broker_stop_action(
                self.ctx.release_broker_stop,
                reason, bid_below_limit=reason == "1-point stop",
            )
            return
        if self.ctx.order_pending:
            self._exit_retry_at = now + EXIT_RETRY
            if self._broker_stop_enabled:
                self.ctx.start_broker_stop_action(self.ctx.cancel_symbol_entry, self.ctx.symbol, reason)
                return
            await self.ctx.cancel_symbol_entry(self.ctx.symbol, reason)
        if self.ctx.order_pending or not self.ctx.position:
            return
        if reason == "1-point stop" and self._stop_reentry is not None:
            # A last partial buy can change the actual fill while cancellation settles.
            fill = self.ctx.symbol_entry_fill(self.ctx.symbol)
            if fill is not None:
                self._stop_reentry = round(fill[0] * 100)
        self._exit_retry_at = now + EXIT_RETRY
        self.ctx.start_execution_trace("exit")
        if self._broker_stop_enabled:
            self.ctx.start_broker_stop_action(
                self.ctx.close_position, self.ctx.symbol, self.ctx.position, reason,
                product=PRODUCT, buffered=reason == "1-point stop",
            )
        else:
            await self.ctx.close_position(self.ctx.symbol, self.ctx.position, reason, product=PRODUCT)

    async def _finish_exit(self, now: datetime, tick: Tick | None) -> None:
        if self._exit_reason is not None and (self.ctx.position or self.ctx.order_pending):
            await self._flatten(now, self._exit_reason)
        if not (self.ctx.position or self.ctx.order_pending
                or self._broker_stop_enabled and self.ctx.broker_stop_action_pending):
            self._exit_reason = None
            self._exit_retry_at = None
            self._waiting_for_stop_cancel = False
            if tick is not None:
                await self._enter(now, tick, after_flat=True)

    async def _cancel_entries_if_needed(self, now: datetime) -> None:
        if not self.ctx.order_pending:
            self._cancel_recovered_entries = False
            return
        if not self._cancel_recovered_entries and now < self._entry_deadline:
            return
        if self._broker_stop_enabled and (self.ctx.broker_stop_action_pending
                                          or self.ctx.broker_stop_pending
                                          and not getattr(self.ctx, "opening_entry_order_pending", False)):
            return
        if self._entry_cancel_retry_at is None or now >= self._entry_cancel_retry_at:
            self._entry_cancel_retry_at = now + EXIT_RETRY
            reason = "Cancel entry remaining from restart" if self._cancel_recovered_entries else "09:19 IST entry cutoff"
            if self._broker_stop_enabled:
                self.ctx.start_broker_stop_action(self.ctx.cancel_symbol_entry, self.ctx.symbol, reason)
                return
            await self.ctx.cancel_symbol_entry(self.ctx.symbol, reason)
            if not self.ctx.order_pending:
                self._cancel_recovered_entries = False

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if now.date() > self._day:
            self._reset_day(now, allow_open=True)
        if now.date() != self._day:
            return
        if now.time() < MARKET_OPEN:
            if self._cancel_recovered_entries:
                await self._cancel_entries_if_needed(now)
            return
        if now.time() >= SQUARE_OFF or self.ctx.position and self._carried:
            await self._square_off(now)
            return
        if self._cancel_recovered_entries or now >= self._entry_deadline:
            await self._cancel_entries_if_needed(now)
        if self._broker_stop_enabled and getattr(self.ctx, "opening_reentry", None) is not None:
            self._manage_opening_reentry(now)
            return
        broker_flat = self._consume_broker_stop_fill()
        if broker_flat and self._latest_tick is not None and self._reference is not None:
            if round(self._latest_tick.price * 100) <= self._reference:
                self._wait_for_reference = False
                self._stop_reentry = None
        if self._exit_reason is None and self._broker_stop_enabled and self.ctx.broker_stop_triggered:
            self._exit_reason = "1-point stop"
        if self._exit_reason is not None:
            if self._broker_stop_enabled and await self._submit_opening_reentry(now):
                return
            await self._finish_exit(now, self._latest_tick)
        else:
            self._arm_broker_stop(now)


class NiftyPreopenOptionReference(NiftyOpenReferenceFutures):
    """Opening Reference on a single option bound by the shared 09:14 selector."""

    name = "nifty_preopen_option_reference"
    reference_shift_points = 30
    description = "Trade this option's own 09:15 premium after the 09:14 NIFTY strike selection."
    required_execution_broker = "fyers"
    allow_recovery_with_invalid_size = True

    async def on_start(self) -> None:
        state = self.ctx.strategy_state
        self._selection_day = date.fromisoformat(state["selection_day"])
        self._reported_missed = False
        if state["contract"] != self.ctx.symbol:
            raise ValueError("The selected option does not match this instance")
        await super().on_start()
        saved_reference = state.get("opening_reference")
        if self._day == self._selection_day and type(saved_reference) is int and saved_reference > 0:
            self._reference = saved_reference
            self._day_open = state.get("day_open", saved_reference)
            # After a restart, require a reference touch before risking another entry if a
            # previous order may have consumed this breakout. A checkpoint for the same order
            # count can supply the reclaim level of a stop whose position is already closed.
            self._wait_for_reference = self.ctx.orders_today > 0
            reclaim = state.get("stop_reentry")
            if (type(reclaim) is int and reclaim > saved_reference
                    and state.get("stop_reentry_order_count") == self.ctx.orders_today
                    and not (self.ctx.position or self.ctx.order_pending)):
                self._stop_reentry = reclaim
                self._wait_for_reference = False

    def _reset_day(self, now: datetime, *, allow_open: bool) -> None:
        super()._reset_day(now, allow_open=allow_open and now.date() == self._selection_day)

    async def on_tick(self, tick: Tick) -> None:
        previous = self._reference, self._stop_reentry
        await super().on_tick(tick)
        if (self._reference, self._stop_reentry) != previous and self._day == self._selection_day:
            self.ctx.checkpoint_in_background(self.ctx.strategy_state | {
                "day_open": self._day_open,
                "opening_reference": self._reference,
                "stop_reentry": self._stop_reentry,
                "stop_reentry_order_count": self.ctx.orders_today if self._stop_reentry is not None else None,
            })

    async def on_clock(self, now: datetime) -> None:
        await super().on_clock(now)
        local = now.astimezone(IST)
        if (not self._reported_missed and self._reference is None and local.date() == self._selection_day
                and local.time() >= OPEN_CAPTURE_END):
            self._reported_missed = True
            self.ctx.checkpoint_in_background(self.ctx.strategy_state | {"opening_reference": None})

    async def _enter(self, now: datetime, tick: Tick, *, after_flat: bool = False,
                     reentry_exit_order_ids: tuple[str, ...] = ()) -> None:
        if now.date() == self._selection_day and self.ctx.auto_option_entry_enabled:
            await super()._enter(now, tick, after_flat=after_flat, reentry_exit_order_ids=reentry_exit_order_ids)

    def opening_status(self, now: datetime) -> str:
        now = now.astimezone(IST)
        if now.date() != self._selection_day:
            return "Waiting for 09:14 selection"
        if self._reference is not None:
            return "Opening reference captured"
        if now.time() >= OPEN_CAPTURE_END:
            return "Opening reference missed"
        return "Waiting for option opening trade"
