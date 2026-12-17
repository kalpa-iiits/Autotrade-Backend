"""The fixed one-point opening-reference strategy, evaluated on the selected contract's ticks."""

import asyncio
import logging
import re
from datetime import date, datetime, time, timedelta
from math import isfinite
from time import monotonic_ns
from zoneinfo import ZoneInfo

from app.core.db import utcnow
from app.orders.schemas import Product
from app.strategies.base import OPENING_EXECUTION_BROKERS, MARKET_OPEN, OptionEntryLimits, Strategy, Tick
from app.strategies.instruments import ARROW_FUTURE, OPTION_SYMBOL

IST = ZoneInfo("Asia/Kolkata")
REFERENCE_TIME = time(9, 20)
EMA_PERIOD = 100
EMA_WARMUP_DAYS = 7
EMA_RETRY = timedelta(seconds=5)
MINUTE = timedelta(minutes=1)
ENTRY_CUTOFF = time(15, 0)
SQUARE_OFF = time(15, 29, 55)
ENTRY_GAP = 50
TARGET_POINTS = 100
MAX_ENTRY_TICK_AGE_NS = 250_000_000
MAX_OPTION_BOOK_AGE_MS = 250.0
EXIT_RETRY = timedelta(milliseconds=250)
FUTURE = re.compile(r"[A-Z0-9&-]+\d{2}(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)FUT")
PRODUCT = Product.DELIVERY  # FYERS MARGIN / Kite NRML keeps the late exit under strategy control.


class NiftyOpenReferenceFutures(Strategy):
    # Retain the identifier used by existing futures deployments.
    name = "nifty_open_reference_futures"
    target_points = TARGET_POINTS
    ema_seed_period = EMA_PERIOD
    square_off_time = SQUARE_OFF
    description = (
        f"Buy a selected futures or options contract above its 1-minute EMA({EMA_PERIOD}) "
        f"with a {TARGET_POINTS}-point target."
    )
    tags = ("Futures", "Options", "Live ticks")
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
            FUTURE.fullmatch(code) or ARROW_FUTURE.fullmatch(symbol) or OPTION_SYMBOL.search(symbol)
        )

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if not cls.uses_instrument_lot(symbol):
            raise ValueError("Select a listed equity or index futures or option contract")

    @classmethod
    def rules(cls, params) -> list[dict]:
        return [
            {"kind": "filter", "title": "Opening reference", "conditions": [
                f"Select a listed equity or index futures or option contract and start before {REFERENCE_TIME:%H:%M} IST.",
                f"From {REFERENCE_TIME:%H:%M} IST, use EMA({EMA_PERIOD}) of completed one-minute closes on the selected contract.",
                "Pause new entries while the latest completed candle or sufficient history is unavailable.",
            ]},
            {"kind": "entry_long", "title": "Long", "conditions": ["Enter at or above the reference plus 0.50 points."]},
            {"kind": "exit", "title": "Target and re-entry", "conditions": [
                f"Take profit {cls.target_points} points from the actual entry fill.",
                "After a target, wait for an EMA touch before entering again.",
                f"Stop new entries at {ENTRY_CUTOFF:%H:%M} IST. Exit a remaining position from {cls.square_off_time} IST.",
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
        self._require_trade_epoch = self.ctx.broker_name in OPENING_EXECUTION_BROKERS
        if self._is_option and self._require_trade_epoch:
            self.best_option_quote_age_ms = MAX_OPTION_BOOK_AGE_MS
            self.low_latency_option_pricing = True
        now = utcnow().astimezone(IST)
        self._day: date = now.date()
        self._reference: float | None = None
        self._entry_deadline = now
        self._wait_for_reference = False
        self._exit_reason: str | None = None
        self._exit_retry_at: datetime | None = None
        self._entry_cancel_retry_at: datetime | None = None
        self._legacy_cancel_retry_at: datetime | None = None
        self._cancel_recovered_entries = self.ctx.order_pending
        self._last_trade_epoch = 0
        self._dropped_ticks = self.ctx.dropped_ticks
        self._ema_task: asyncio.Task[tuple[datetime, float] | None] | None = None
        self._reset_day(now, allow_open=now.time() < REFERENCE_TIME)

    def _reset_day(self, now: datetime, *, allow_open: bool) -> None:
        if self._ema_task is not None:
            self._ema_task.cancel()
            self._ema_task = None
        self._day = now.date()
        self._market_open_epoch = int(datetime.combine(self._day, MARKET_OPEN, IST).timestamp())
        self._reference_start = datetime.combine(self._day, REFERENCE_TIME, IST)
        self._entry_deadline = datetime.combine(self._day, ENTRY_CUTOFF, IST)
        self._capture_open = allow_open
        self._ema: float | None = None
        self._ema_minute: datetime | None = None
        self._ema_close_epoch = 0
        self._ema_valid_until = self._reference_start
        self._ema_retry_at = self._reference_start
        self._reference = None
        self._wait_for_reference = False
        self._last_trade_epoch = 0
        self._exit_reason = "Close a position carried past the previous session" if self._carried else None
        self._exit_retry_at = None
        self._entry_cancel_retry_at = None

    @property
    def _carried(self) -> bool:
        at = self.ctx.entry_fill_at
        return at is not None and at.astimezone(IST).date() < self._day

    async def _load_ema(self, minute: datetime, after: datetime | None,
                        ema: float | None) -> tuple[datetime, float] | None:
        try:
            async with asyncio.timeout(5):
                candles = await self.ctx.history("1", days=EMA_WARMUP_DAYS if ema is None else 0)
        except Exception as error:
            self.ctx.log(f"One-minute EMA history unavailable: {error}", level=logging.WARNING)
            return None
        closes = {
            candle.start: candle.close for candle in candles
            if candle.start <= minute and (after is None or candle.start > after)
            and isfinite(candle.close) and candle.close > 0
        }
        if minute not in closes:
            return None
        prices = [closes[start] for start in sorted(closes)]
        if ema is None:
            if len(prices) < self.ema_seed_period:
                return None
            ema = sum(prices[:self.ema_seed_period]) / self.ema_seed_period
            prices = prices[self.ema_seed_period:]
        for close in prices:
            ema += (close - ema) * (2 / (EMA_PERIOD + 1))
        return minute, ema

    def _set_ema(self, minute: datetime, ema: float) -> None:
        self._ema_minute = minute
        self._ema = ema
        self._reference = round(ema * 100, 8)
        self._ema_close_epoch = int((minute + MINUTE).timestamp())
        self._ema_valid_until = minute + 2 * MINUTE

    def _refresh_reference(self, now: datetime) -> None:
        if not self._capture_open or not self._ema_valid_until <= now < self._entry_deadline:
            return
        if self._ema_task is not None:
            if not self._ema_task.done():
                return
            result = self._ema_task.result()
            self._ema_task = None
            if result is not None:
                self._set_ema(*result)
                if now < self._ema_valid_until:
                    return
        if now >= self._ema_retry_at:
            minute = now.replace(second=0, microsecond=0) - MINUTE
            self._ema_retry_at = now + EMA_RETRY
            self._ema_task = asyncio.create_task(self._load_ema(minute, self._ema_minute, self._ema))

    async def on_stop(self) -> None:
        if self._ema_task is not None:
            self._ema_task.cancel()
            await asyncio.gather(self._ema_task, return_exceptions=True)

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
            if tick.traded_epoch < max(self._market_open_epoch, self._last_trade_epoch):
                if now.time() >= self.square_off_time:
                    await self.on_clock(now)
                return
            self._last_trade_epoch = tick.traded_epoch
        price = round(tick.price * 100)
        if self.ctx.dropped_ticks != self._dropped_ticks:
            self._dropped_ticks = self.ctx.dropped_ticks
            if now >= self._reference_start:
                self._capture_open = False
                self._reference = None
                self.ctx.log("Opening-reference entries paused after dropped ticks", level=logging.WARNING)
        self._refresh_reference(now)
        if (self._reference is not None and self._ema_valid_until - MINUTE <= now < self._ema_valid_until
                and price <= self._reference):
            self._wait_for_reference = False
        if not await self._maintain_orders(now):
            return
        if position := self.ctx.position:
            fill = self.ctx.symbol_entry_fill(self.ctx.symbol)
            if fill is None or getattr(self.ctx, "opening_reentry", None) is not None:
                return
            side = 1 if position > 0 else -1
            move = side * (price - round(fill[0] * 100))
            if move >= self.target_points * 100:
                self._wait_for_reference = True
                await self._flatten(now, f"{self.target_points}-point target")
        elif now < self._entry_deadline:
            await self._enter(now, tick)

    def _entry_trigger(self, now: datetime, tick: Tick) -> bool:
        if (
            self._reference is None or self._wait_for_reference
            or round(tick.price * 100) < self._reference + ENTRY_GAP
            or not self._ema_valid_until - MINUTE <= now < min(self._ema_valid_until, self._entry_deadline)
            or tick.at < self._ema_valid_until - MINUTE
            or (tick.traded_epoch is None and self._require_trade_epoch)
            or (tick.traded_epoch is not None and tick.traded_epoch < self._ema_close_epoch)
        ):
            return False
        return tick.received_ns is None or monotonic_ns() - tick.received_ns <= MAX_ENTRY_TICK_AGE_NS

    async def _enter(self, now: datetime, tick: Tick) -> None:
        if (
            not self._entry_trigger(now, tick)
            or self.ctx.position or self.ctx.order_pending
            or getattr(self.ctx, "opening_entry_action_pending", False)
            or getattr(self.ctx, "opening_exit_action_pending", False)
            or not self.ctx.entry_orders_available
        ):
            return
        quantity = self.ctx.quantity
        if not self.ctx.lot_size or not quantity or quantity % self.ctx.lot_size:
            return
        reason = f"1-minute EMA({EMA_PERIOD}) breakout"
        self.ctx.start_execution_trace("entry")
        if self._is_option and self.best_option_quote_age_ms is not None:
            start_entry = getattr(self.ctx, "start_opening_entry_action", None) if self._async_option_orders else None
            limits = OptionEntryLimits(
                max_quote_age_ms=self.best_option_quote_age_ms,
                max_spread_pct=None, submit_before=self._entry_deadline, stream_only=True,
                dispatch_before_ns=(
                    tick.received_ns + MAX_ENTRY_TICK_AGE_NS
                    if self._async_option_orders and tick.received_ns is not None else None
                ),
            )
            if start_entry is not None:
                start_entry(self.ctx.buy, quantity, reason, product=PRODUCT, option_entry_limits=limits)
            else:
                await self.ctx.buy(quantity, reason, product=PRODUCT, option_entry_limits=limits)
        else:
            await self.ctx.buy(quantity, reason, product=PRODUCT, submit_before=self._entry_deadline)

    @property
    def _async_option_orders(self) -> bool:
        return self._is_option and getattr(self.ctx, "async_opening_option_orders", False)

    @property
    def opening_fallback_exit_reason(self) -> str | None:
        return self._exit_reason

    async def _exit_action(self, action, *args) -> None:
        if self._async_option_orders:
            self.ctx.start_opening_exit_action(action, *args)
        else:
            await action(*args)

    async def _close_position(self, quantity: int, reason: str) -> None:
        checkpoint = (
            asyncio.create_task(self.ctx.persist_opening_exit_intent(reason)) if self._async_option_orders else None
        )
        try:
            await self.ctx.close_position(self.ctx.symbol, quantity, reason, product=PRODUCT)
        finally:
            if checkpoint is not None:
                await checkpoint

    async def _flatten(self, now: datetime, reason: str) -> None:
        self._exit_reason = reason
        if getattr(self.ctx, "opening_exit_action_pending", False):
            return
        if getattr(self.ctx, "opening_entry_action_pending", False) and not self.ctx.order_pending:
            return
        if self._exit_retry_at is not None and now < self._exit_retry_at:
            return
        self._exit_retry_at = now + EXIT_RETRY
        if self.ctx.order_pending:
            if self._async_option_orders and not self.ctx.opening_entry_order_pending:
                return
            await self._exit_action(self.ctx.cancel_symbol_entry, self.ctx.symbol, reason)
            if self.ctx.order_pending or self._async_option_orders:
                return
        if self.ctx.position:
            self.ctx.start_execution_trace("exit")
            await self._exit_action(self._close_position, self.ctx.position, reason)

    async def _waiting_on_legacy_stops(self, now: datetime) -> bool:
        if not getattr(self.ctx, "legacy_opening_stop_pending", False):
            return False
        if (not self.ctx.opening_exit_action_pending
                and (self._legacy_cancel_retry_at is None or now >= self._legacy_cancel_retry_at)):
            self._legacy_cancel_retry_at = now + EXIT_RETRY
            await self._exit_action(self.ctx.cancel_legacy_opening_stops)
        return True

    async def _maintain_orders(self, now: datetime) -> bool:
        if await self._waiting_on_legacy_stops(now):
            return False
        if getattr(self.ctx, "opening_reentry", None) is not None:
            if not self.ctx.complete_opening_reentry():
                self.ctx.clear_flat_opening_reentry()
        if now.time() < MARKET_OPEN:
            if self._cancel_recovered_entries:
                await self._cancel_entries_if_needed(now)
            return False
        if now.time() >= self.square_off_time or self.ctx.position and self._carried:
            if self.ctx.position or self.ctx.order_pending:
                reason = ("Close a position carried past the previous session" if self._carried
                          else f"{self.square_off_time} IST square-off")
                await self._flatten(now, reason)
            return False
        if self._exit_reason is not None:
            if self.ctx.position or self.ctx.order_pending or getattr(self.ctx, "opening_exit_action_pending", False):
                await self._flatten(now, self._exit_reason)
                return False
            self._exit_reason = None
            self._exit_retry_at = None
        if self._cancel_recovered_entries or now >= self._entry_deadline:
            await self._cancel_entries_if_needed(now)
        return True

    async def _cancel_entries_if_needed(self, now: datetime) -> None:
        if not self.ctx.order_pending:
            self._cancel_recovered_entries = False
            return
        if getattr(self.ctx, "opening_exit_action_pending", False):
            return
        if self._entry_cancel_retry_at is None or now >= self._entry_cancel_retry_at:
            self._entry_cancel_retry_at = now + EXIT_RETRY
            reason = (
                "Cancel entry remaining from restart" if self._cancel_recovered_entries
                else f"{ENTRY_CUTOFF:%H:%M} IST entry cutoff"
            )
            await self._exit_action(self.ctx.cancel_symbol_entry, self.ctx.symbol, reason)

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if now.date() > self._day:
            self._reset_day(now, allow_open=True)
        if now.date() == self._day:
            self._refresh_reference(now)
            await self._maintain_orders(now)


class NiftyPreopenOptionReference(NiftyOpenReferenceFutures):
    """Opening Reference on a single option bound by the shared 09:14 selector."""

    name = "nifty_preopen_option_reference"
    square_off_time = time(15, 29, 30)
    description = f"Trade this option's own 1-minute EMA({EMA_PERIOD}) after the 09:14 NIFTY strike selection."
    required_execution_brokers = OPENING_EXECUTION_BROKERS
    allow_recovery_with_invalid_size = True

    async def on_start(self) -> None:
        state = self.ctx.strategy_state
        self._selection_day = date.fromisoformat(state["selection_day"])
        if state["contract"] != self.ctx.symbol:
            raise ValueError("The selected option does not match this instance")
        await super().on_start()
        ema = state.get("reference_ema")
        epoch = state.get("reference_ema_minute")
        if (self._day == self._selection_day and type(epoch) is int and epoch % 60 == 0
                and (self._reference_start - MINUTE).timestamp() <= epoch < self._entry_deadline.timestamp()
                and epoch + 60 <= utcnow().timestamp()
                and type(ema) in (int, float) and isfinite(ema) and ema > 0):
            self._set_ema(datetime.fromtimestamp(epoch, IST), ema)
            self._capture_open = True
            self._wait_for_reference = self.ctx.orders_today > 0
        if self.ctx.position and (intent := getattr(self.ctx, "opening_exit_intent", None)):
            reason = intent.get("reason")
            if reason in (
                f"{self.target_points}-point target",
                f"Re-entry {self.target_points}-point target",
                f"{self.square_off_time} IST square-off",
                "Close a position carried past the previous session",
            ):
                self._exit_reason = reason

    def _reset_day(self, now: datetime, *, allow_open: bool) -> None:
        super()._reset_day(now, allow_open=allow_open and now.date() == self._selection_day)

    def _checkpoint_reference(self, previous: tuple) -> None:
        if (self._reference, self._ema_minute) != previous and self._day == self._selection_day:
            self.ctx.checkpoint_in_background(self.ctx.strategy_state | {
                "opening_reference": self._reference,
                "reference_ema": self._ema if self._reference is not None else None,
                "reference_ema_minute": int(self._ema_minute.timestamp()) if self._reference is not None else None,
            })

    async def on_tick(self, tick: Tick) -> None:
        previous = self._reference, self._ema_minute
        await super().on_tick(tick)
        self._checkpoint_reference(previous)

    async def on_clock(self, now: datetime) -> None:
        previous = self._reference, self._ema_minute
        await super().on_clock(now)
        self._checkpoint_reference(previous)

    async def _enter(self, now: datetime, tick: Tick) -> None:
        if now.date() == self._selection_day and self.ctx.auto_option_entry_enabled:
            await super()._enter(now, tick)

    def opening_status(self, now: datetime) -> str:
        now = now.astimezone(IST)
        if now.date() != self._selection_day:
            return "Waiting for 09:14 selection"
        if now >= self._entry_deadline:
            return "Entry window closed"
        if self._reference is not None and now < self._ema_valid_until:
            return f"EMA({EMA_PERIOD}) reference ready"
        return f"Waiting for 1-minute EMA({EMA_PERIOD})"
