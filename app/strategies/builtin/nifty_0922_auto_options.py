"""Pin weekly ITM contracts, then run the buy-only 09:22 premium rules on each chart."""

from __future__ import annotations

import asyncio
from datetime import date, datetime
from math import isfinite

from app.brokers.base import OrderError
from app.strategies.base import Tick
from app.strategies.builtin.nifty_second_candle_breakout_options import HISTORY_RETRY, IST, TRADING_CUTOFF
from app.strategies.builtin.nifty_second_candle_itm_options import (
    Nifty0922RangeBreakoutOptions,
    select_itm_contract,
)
from app.strategies.instruments import NIFTY_OPTION_SYMBOL


INDEX_SYMBOLS = frozenset({"NSE:NIFTY50-INDEX", "NSE:NIFTY 50"})


class _OptionChartContext:
    """Route a premium engine's history, orders, and checkpoint to one contract."""

    def __init__(self, owner: Nifty0922AutoOptionBreakout, symbol: str, lot: int) -> None:
        self.owner = owner
        self.broker_ctx = owner.ctx
        self.symbol = symbol
        self.lot_size = lot

    def __getattr__(self, name):
        return getattr(self.broker_ctx, name)

    @property
    def position(self) -> int:
        return self.broker_ctx.symbol_position(self.symbol)

    @property
    def order_pending(self) -> bool:
        return self.broker_ctx.symbol_order_pending(self.symbol)

    @property
    def entry_order_pending(self) -> bool:
        return self.order_pending and self.broker_ctx.entry_order_pending

    @property
    def entry_orders_available(self) -> bool:
        return (
            self.broker_ctx.entry_orders_available
            and not self.broker_ctx.positions
            and not self.broker_ctx.order_pending
        )

    @property
    def quantity(self) -> int:
        return self.broker_ctx.option_quantity(self.lot_size) if self.lot_size else 0

    @property
    def strategy_state(self) -> dict:
        return self.owner._leg_checkpoints.get(self.symbol, {})

    @property
    def recoverable_strategy_state(self) -> dict | None:
        state = self.broker_ctx.recoverable_strategy_state
        return state if state and state.get("held_symbol") == self.symbol else None

    async def history(self, resolution, days):
        return await self.broker_ctx.history(resolution, days, symbol=self.symbol)

    async def buy(self, quantity, **kwargs):
        # The runner asks the outer strategy for the immutable intent before sending the order.
        self.owner._submitting_symbol = self.symbol
        try:
            await self.broker_ctx.buy(quantity, symbol=self.symbol, **kwargs)
        finally:
            self.owner._submitting_symbol = None

    async def cancel_pending_entry(self, reason: str) -> None:
        await self.broker_ctx.cancel_symbol_entry(self.symbol, reason)

    async def save_strategy_state(self, state: dict) -> None:
        self.owner._leg_checkpoints[self.symbol] = state
        await self.owner._save_selection()


class Nifty0922AutoOptionBreakout(Nifty0922RangeBreakoutOptions):
    description = (
        "Auto-select a weekly call and put at least 200 points ITM. Buy the first qualifying break "
        "above an option's own 09:22 premium high, with one position at a time. All risk levels use premium."
    )
    tags = (*Nifty0922RangeBreakoutOptions.tags, "Auto-select", "200+ ITM")
    independent_option_legs = True  # Receive ticks for contracts subscribed by this instance.
    primary_symbol_only = False  # The runner tracks the one active option's fills and pending entry.
    reconcile_external_nifty_longs = True
    backtest_note = "Select a CE or PE to replay its own premium chart. Live mode can auto-select both contracts."

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if symbol not in INDEX_SYMBOLS:
            super().check_symbol(symbol)

    @classmethod
    def check_backtest_symbol(cls, symbol: str) -> None:
        super().check_symbol(symbol)

    @classmethod
    def reconciles_all_options(cls, symbol: str) -> bool:
        return symbol in INDEX_SYMBOLS

    @classmethod
    def _entry_rules(cls, p) -> list[dict]:
        return [
            {"kind": "filter", "title": "Automatic contract selection", "conditions": [
                "From 09:22 IST, pin one call and one put on the nearest listed expiry within seven days",
                "Both strikes must be at least 200 points ITM, preferring strikes divisible by 100",
                "Use NIFTY spot to measure moneyness when selecting the strikes",
                "Release both option streams after 15:10 once the position and all pending orders are cleared",
            ]},
            *super()._entry_rules(p),
        ]

    async def on_start(self) -> None:
        self._auto = self.ctx.symbol in INDEX_SYMBOLS
        if not self._auto:
            await super().on_start()
            return
        if not hasattr(self.ctx, "option_contracts"):
            raise ValueError("Select a NIFTY CE or PE to backtest its own premium chart")
        self._legs: dict[str, Nifty0922RangeBreakoutOptions] = {}
        self._charts_subscribed = False
        self._selection_day: date | None = None
        self._lots: dict[str, int] = {}
        self._leg_checkpoints: dict[str, dict] = {}
        self._submitting_symbol: str | None = None
        self._retry_selection_at: datetime | None = None
        self._selection_lock = asyncio.Lock()
        saved = self.ctx.strategy_state
        if "auto_option_selection_day" in saved:
            selected_day = saved["auto_option_selection_day"]
            self._selection_day = date.fromisoformat(selected_day) if selected_day else None
            self._lots = dict(saved["lots"])
            self._leg_checkpoints = dict(saved["charts"])
        owned = set(self.ctx.positions) | self.ctx.pending_order_symbols
        now = datetime.now(IST)
        if owned or self.ctx.order_pending or (
            self._selection_day == now.date() and now.time() < TRADING_CUTOFF
        ):
            # An unexpected owned leg can still use the existing containment and reduce-only exits.
            self._lots.update({symbol: 0 for symbol in owned - self._lots.keys()})
            try:
                await self._start_charts()
            except OrderError as exc:
                self.ctx.log(f"09:22 option subscriptions pending: {exc}")

    async def _start_charts(self) -> None:
        if await self.ctx.preselect_option_symbols(set(self._lots)):
            self._charts_subscribed = bool(self._lots)
        elif not (self.ctx.positions or self.ctx.order_pending):
            raise OrderError("Could not subscribe to the 09:22 option charts")
        for symbol, lot in self._lots.items():
            if symbol not in self._legs:
                chart = Nifty0922RangeBreakoutOptions(
                    self.params, _OptionChartContext(self, symbol, lot), self.bar_seconds,
                )
                await chart.on_start()
                self._legs[symbol] = chart

    async def _save_selection(self) -> None:
        async with self._selection_lock:
            await self.ctx.save_strategy_state({
                "auto_option_selection_day": self._selection_day.isoformat() if self._selection_day else None,
                "lots": dict(self._lots),
                "charts": dict(self._leg_checkpoints),
            })

    async def _pin_charts(self, now: datetime) -> None:
        async with asyncio.timeout(5):
            spot = await self.ctx.quote(self.ctx.symbol)
            if spot is None or not isfinite(spot) or spot <= 0:
                raise OrderError("NIFTY snapshot unavailable for strike selection")
            chain = await self.ctx.option_contracts()
        expiry = min((c.expiry for c in chain if c.expiry >= now.date()), default=None)
        if expiry is None or (expiry - now.date()).days > 7:
            raise OrderError("No weekly NIFTY expiry available")
        eligible = [
            c for c in chain if c.expiry == expiry and c.lot > 0
            and c.symbol not in self.ctx.external_long_options
        ]
        call = select_itm_contract(eligible, "CE", spot)
        put = select_itm_contract(eligible, "PE", spot)
        if call is None or put is None:
            raise OrderError("No eligible 200+ ITM call and put on the nearest expiry")
        self._lots = {call.symbol: call.lot, put.symbol: put.lot}
        self._selection_day = now.date()
        try:
            await self._save_selection()
        except Exception:
            self._selection_day = None
            raise
        self.ctx.log("Pinned 09:22 option charts: " + ", ".join(self._lots))
        await self._start_charts()

    async def on_clock(self, now: datetime) -> None:
        if not self._auto:
            await super().on_clock(now)
            return
        now = now.astimezone(IST)
        for chart in self._legs.values():
            await chart.on_clock(now)
        if now.time() >= TRADING_CUTOFF:
            if self._charts_subscribed and not (self.ctx.positions or self.ctx.order_pending):
                if await self.ctx.preselect_option_symbols(set()):
                    self._charts_subscribed = False
            return
        if (
            now.weekday() >= 5 or now.time() < self.reference_minute
            or self.ctx.positions or self.ctx.order_pending
            or (self._retry_selection_at is not None and now < self._retry_selection_at)
        ):
            return
        try:
            if self._selection_day == now.date():
                if len(self._legs) < len(self._lots):
                    await self._start_charts()
                return
            await self._stop_charts()
            self._leg_checkpoints.clear()
            await self._pin_charts(now)
        except (OrderError, TimeoutError) as exc:
            self._retry_selection_at = now + HISTORY_RETRY
            self.ctx.log(f"09:22 contract selection pending: {exc}")

    async def on_tick(self, tick: Tick) -> None:
        if not self._auto:
            await super().on_tick(tick)
        elif chart := self._legs.get(tick.symbol):
            if self._selection_day == tick.at.astimezone(IST).date():
                await chart.on_tick(tick)
            elif chart.ctx.position or chart.ctx.order_pending:
                await chart.on_clock(tick.at)

    def submission_recovery_state(self) -> dict | None:
        if not self._auto:
            return super().submission_recovery_state()
        if chart := self._legs.get(self._submitting_symbol):
            return chart.submission_recovery_state()
        raise RuntimeError("No selected option chart for the 09:22 order")

    async def _stop_charts(self) -> None:
        for chart in self._legs.values():
            await chart.on_stop()
        self._legs.clear()

    async def on_stop(self) -> None:
        if self._auto:
            await self._stop_charts()
        else:
            await super().on_stop()
