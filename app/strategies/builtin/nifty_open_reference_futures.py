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
FUTURE = re.compile(r"[A-Z0-9&-]+\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)FUT")
PRODUCT = Product.DELIVERY  # FYERS MARGIN / Kite NRML keeps the late exit under strategy control.


class NiftyOpenReferenceFutures(Strategy):
    # Retain the identifier used by existing futures deployments.
    name = "nifty_open_reference_futures"
    description = (
        "Trade a selected futures or options contract around its 09:15 open "
        f"with a one-point stop and a {TARGET_POINTS}-point target."
    )
    tags = ("Futures", "Options", "Live ticks", "1-point stop")
    timeframes = ("1m",)
    default_timeframe = "1m"
    capital_sizing = False
    default_instrument_lot = True
    primary_symbol_only = True
    track_primary_entry_fill = True
    reconcile_closed_contract_history = False
    keep_running_on_reconciliation_error = True
    trade_during_reconciliation = True
    low_latency_order_submission = True
    cancel_unfilled_option_entries = True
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
        return [
            {"kind": "filter", "title": "Opening reference", "conditions": [
                "Select a listed equity or index futures or option contract and start before 09:15 IST.",
                "The selected contract's first eligible trade in the opening five seconds sets the reference.",
            ]},
            {"kind": "entry_long", "title": "Long", "conditions": ["Enter at or above the open plus 0.50 points."]},
            {"kind": "entry_short", "title": "Short", "conditions": ["Enter at or below the open minus 0.50 points."]},
            {"kind": "exit", "title": "Stops, target and re-entry", "conditions": [
                f"Stop 1.00 point or take profit {TARGET_POINTS} points from the actual entry fill.",
                "After a target or a stop on the same side of the reference, wait for a reference touch.",
                "An eligible stop reversal sends one order for the current position plus the new position size.",
                "Stop new entries at 09:19 IST. Exit a remaining position from 15:29:55 IST.",
            ]},
        ]

    async def on_start(self) -> None:
        self.check_symbol(self.ctx.symbol)
        if (self.ctx.positions.keys() | self.ctx.pending_order_symbols) - {self.ctx.symbol}:
            raise ValueError("Reconcile positions and orders on the previously selected contract before starting")
        quantity = self.ctx.quantity
        if not self.ctx.lot_size or not quantity or quantity % self.ctx.lot_size:
            raise ValueError("Configure a whole lot using the selected contract's broker lot size")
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
        self._wait_side = 0
        self._exit_reason: str | None = None
        self._exit_retry_at: datetime | None = None
        self._entry_cancel_retry_at: datetime | None = None
        self._reversal_from = 0
        self._latest_tick: Tick | None = None
        self._last_trade_epoch = 0
        self._dropped_ticks = self.ctx.dropped_ticks
        self._reset_day(now, allow_open=now.time() < MARKET_OPEN)
        recovery = self.ctx.recoverable_strategy_state
        if self.ctx.order_pending and recovery and recovery.get("signal_option") == self.ctx.symbol:
            origin = recovery.get("option_reversal_from")
            if type(origin) is int and self.ctx.position * origin >= 0:
                self._reversal_from = origin
        if not self._capture_open:
            self.ctx.log("Started after the open; managing existing exposure and waiting for the next opening session")

    def _reset_day(self, now: datetime, *, allow_open: bool) -> None:
        self._day = now.date()
        self._opening_epoch = int(datetime.combine(self._day, MARKET_OPEN, IST).timestamp())
        self._entry_deadline = datetime.combine(self._day, ENTRY_CUTOFF, IST)
        self._capture_open = allow_open
        self._reference = None
        self._wait_side = 0
        self._latest_tick = None
        self._last_trade_epoch = 0
        self._exit_reason = "Close a position carried past the previous session" if self._carried else None
        self._exit_retry_at = None
        self._entry_cancel_retry_at = None
        self._reversal_from = 0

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

    def _trigger(self, price: int) -> int:
        if self._reference is None:
            return 0
        movement = price - self._reference
        return 1 if movement >= ENTRY_GAP else -1 if movement <= -ENTRY_GAP else 0

    def _rearm(self, price: int) -> None:
        if self._wait_side and self._reference is not None:
            if self._wait_side * (price - self._reference) <= 0:
                self._wait_side = 0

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
        if self._reference is None and self._opening_trade(tick, now):
            self._reference = price
        if self.ctx.dropped_ticks != self._dropped_ticks:
            self._dropped_ticks = self.ctx.dropped_ticks
            self._capture_open = False
            self._reference = None
            self.ctx.log("Opening-reference entries paused after dropped ticks", level=logging.WARNING)
        self._latest_tick = tick
        self._rearm(price)
        if now.time() >= SQUARE_OFF or self.ctx.position and self._carried:
            await self._flatten(now, "15:29:55 IST square-off" if not self._carried
                                else "Close a position carried past the previous session")
            return
        if now >= self._entry_deadline:
            await self._cancel_expired_entry(now)
        if self._reversal_from and await self._settle_reversal(now):
            return
        position = self.ctx.position
        if self._exit_reason is not None:
            await self._finish_exit(now, tick)
        elif position:
            fill = self.ctx.symbol_entry_fill(self.ctx.symbol)
            side = 1 if position > 0 else -1
            if fill is None:
                if not self.ctx.order_pending:
                    await self._flatten(now, "Entry fill price unavailable")
                return
            move = side * (price - round(fill[0] * 100))
            if move <= -STOP:
                self._wait_side = side if self._reference is not None and side * (price - self._reference) > 0 else 0
                if self._trigger(price) == -side:
                    if await self._reverse(now, tick, position):
                        return
                    # A failed reversal gate still allows the stop, without pursuing a second order.
                    self._wait_side = -side
                self._exit_reason = "1-point stop"
                await self._finish_exit(now, tick)
            elif move >= TARGET_POINTS * 100:
                self._wait_side = side
                self._exit_reason = f"{TARGET_POINTS}-point target"
                await self._finish_exit(now, tick)
        elif now < self._entry_deadline:
            await self._enter(now, tick)

    def _entry_quantity(self, now: datetime, tick: Tick) -> int:
        if (self._reference is None or now >= self._entry_deadline or self.ctx.order_pending
                or not self.ctx.entry_orders_available):
            return 0
        if self._require_trade_epoch and tick.traded_epoch is None:
            return 0
        if tick.received_ns is not None and monotonic_ns() - tick.received_ns > MAX_ENTRY_TICK_AGE_NS:
            return 0
        quantity = self.ctx.quantity
        return quantity if quantity and quantity % self.ctx.lot_size == 0 else 0

    async def _enter(self, now: datetime, tick: Tick, *, after_flat: bool = False) -> None:
        if self.ctx.position:
            return
        side = self._trigger(round(tick.price * 100))
        if not side or side == self._wait_side:
            return
        quantity = self._entry_quantity(now, tick)
        if not quantity:
            return
        reason = "09:15 premium breakout" if self._is_option else "09:15 reference breakout"
        await self._submit_entry(side, quantity, reason, after_flat=after_flat)

    async def _reverse(self, now: datetime, tick: Tick, position: int) -> bool:
        quantity = self._entry_quantity(now, tick)
        if not quantity:
            return False
        self._reversal_from = position
        await self._submit_entry(-1 if position > 0 else 1, abs(position) + quantity, "1-point stop; net reversal")
        await self._settle_reversal(now)
        return True

    def submission_recovery_state(self) -> dict | None:
        if self._reversal_from:
            # The runner uses this origin to separate the closing and opening quantities.
            return {"signal_option": self.ctx.symbol, "option_reversal_from": self._reversal_from}
        return None

    async def _settle_reversal(self, now: datetime) -> bool:
        origin = self._reversal_from
        if self.ctx.position * origin < 0:
            self._reversal_from = 0
            return False
        if self.ctx.order_pending:
            return True
        self._reversal_from = 0
        self._wait_side = -1 if origin > 0 else 1
        if self.ctx.position:
            await self._flatten(now, "1-point stop; reversal did not complete")
        return True

    async def _submit_entry(self, side: int, quantity: int, reason: str, *, after_flat: bool = False) -> None:
        self.ctx.start_execution_trace("entry", flat_ns=monotonic_ns() if after_flat else None)
        order = self.ctx.buy if side > 0 else self.ctx.sell
        if self._is_option and self.best_option_quote_age_ms is not None:
            await order(
                quantity, reason, product=PRODUCT,
                option_entry_limits=OptionEntryLimits(
                    max_quote_age_ms=self.best_option_quote_age_ms,
                    max_spread_pct=None, submit_before=self._entry_deadline, stream_only=True,
                ),
            )
        else:
            await order(
                quantity, reason, product=PRODUCT, submit_before=self._entry_deadline,
            )

    async def _flatten(self, now: datetime, reason: str) -> None:
        self._exit_reason = reason
        if self._exit_retry_at is not None and now < self._exit_retry_at:
            return
        if self.ctx.order_pending:
            self._exit_retry_at = now + EXIT_RETRY
            await self.ctx.cancel_symbol_entry(self.ctx.symbol, reason)
        if self.ctx.order_pending or not self.ctx.position:
            return
        self._exit_retry_at = now + EXIT_RETRY
        self.ctx.start_execution_trace("exit")
        await self.ctx.close_position(self.ctx.symbol, self.ctx.position, reason, product=PRODUCT)

    async def _finish_exit(self, now: datetime, tick: Tick | None) -> None:
        if self._exit_reason is not None and (self.ctx.position or self.ctx.order_pending):
            await self._flatten(now, self._exit_reason)
        if not self.ctx.position and not self.ctx.order_pending:
            self._exit_reason = None
            self._exit_retry_at = None
            if tick is not None:
                await self._enter(now, tick, after_flat=True)

    async def _cancel_expired_entry(self, now: datetime) -> None:
        if not self.ctx.order_pending:
            return
        if self._entry_cancel_retry_at is None or now >= self._entry_cancel_retry_at:
            self._entry_cancel_retry_at = now + EXIT_RETRY
            await self.ctx.cancel_symbol_entry(self.ctx.symbol, "09:19 IST entry cutoff")

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if now.date() > self._day:
            self._reset_day(now, allow_open=True)
        if now.date() != self._day or now.time() < MARKET_OPEN:
            return
        if now.time() >= SQUARE_OFF or self.ctx.position and self._carried:
            await self._flatten(now, "15:29:55 IST square-off" if not self._carried
                                else "Close a position carried past the previous session")
            return
        if now >= self._entry_deadline:
            await self._cancel_expired_entry(now)
        if self._reversal_from and await self._settle_reversal(now):
            return
        if self._exit_reason is not None:
            await self._finish_exit(now, self._latest_tick)
