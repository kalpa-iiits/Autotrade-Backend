"""A protected option position whose only entry signal is an explicit Buy."""
from collections import deque
from datetime import date, datetime, time
from math import isfinite
from time import monotonic, monotonic_ns
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from app.brokers import OrderError
from app.core.db import utcnow
from app.orders.schemas import Product
from app.strategies.base import MARKET_OPEN, OPENING_EXECUTION_BROKERS, OptionEntryLimits, Strategy, Tick
from app.strategies.instruments import OPTION_SYMBOL

KEY = "manual-trading"
IST = ZoneInfo("Asia/Kolkata")
SQUARE_OFF = time(15, 20)
MAX_BOOK_AGE_MS = 1_000
MAX_UNITS = 1_800


class ManualRisk(BaseModel):
    lots: int = Field(gt=0, le=MAX_UNITS, strict=True)
    stop_loss_points: float = Field(ge=0.01, allow_inf_nan=False)
    take_profit_points: float = Field(ge=0.01, allow_inf_nan=False)


class PreparedOption(ManualRisk):
    side: Literal["PE", "CE"]
    quantity: int = Field(gt=0, le=MAX_UNITS)
    expiry: date
    revision: str


class ManualTrading(Strategy):
    name = "manual_trading"
    description = "Manual option buys with automatic premium stop-loss and take-profit exits."
    timeframes = ("1m",)
    default_timeframe = "1m"
    required_execution_brokers = (*OPENING_EXECUTION_BROKERS, "zerodha")
    capital_sizing = False
    primary_symbol_only = True
    track_primary_entry_fill = True
    best_option_quote_age_ms = MAX_BOOK_AGE_MS
    broker_dispatch_target_ms = 1.0
    inline_arrow_dispatch = True
    cancel_unfilled_option_entries = True
    clock_interval = 0.5

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if not OPTION_SYMBOL.search(symbol):
            raise ValueError("Choose a listed CE or PE option")

    async def on_start(self) -> None:
        self.prepared = PreparedOption.model_validate(self.ctx.strategy_state.get("manual_preparation"))
        self.buying = False
        self.buy_requests: deque[str] = deque(maxlen=128)
        self.configuring = False
        saved = self.ctx.strategy_state.get("manual_exit") or {}
        self.exit_reason = saved.get("reason") if saved.get("entry") == self.ctx.entry_order_id else None
        self.next_exit_attempt = 0.0

    def submission_recovery_state(self) -> dict:
        return {"manual_revision": self.prepared.revision}

    @property
    def busy(self) -> bool:
        return self.buying or bool(self.ctx.position or self.ctx.order_pending)

    async def trigger_buy(self, revision: str, request_id: str, received_ns: int) -> dict:
        if self.configuring or revision != self.prepared.revision:
            raise OrderError("Contract settings changed. Load the prepared settings and try again")
        if request_id in self.buy_requests:
            raise OrderError("This Buy request was already processed")
        if self.busy:
            raise OrderError("This contract already has a position or an order in progress")
        now = utcnow().astimezone(IST)
        if now.weekday() >= 5 or now.date() > self.prepared.expiry or not MARKET_OPEN <= now.time() < SQUARE_OFF:
            raise OrderError("Manual option buys are available on trading days from 09:15 to 15:20 IST")
        if not self.ctx.has_fresh_stream_bbo(MAX_BOOK_AGE_MS):
            raise OrderError("Waiting for a fresh two-sided bid and ask")
        self.buy_requests.append(request_id)
        self.buying = True
        self.exit_reason = None
        self.next_exit_attempt = 0
        try:
            async with self.ctx.manual_buy_scope(self.prepared.side):
                self.ctx.start_execution_trace(received_ns=received_ns)
                signal = await self.ctx.buy(
                    self.prepared.quantity, "Manual option buy", product=Product.INTRADAY,
                    option_entry_limits=OptionEntryLimits(
                        max_quote_age_ms=MAX_BOOK_AGE_MS, max_spread_pct=None,
                        submit_before=datetime.combine(now.date(), SQUARE_OFF, tzinfo=IST),
                        stream_only=True, dispatch_before_ns=monotonic_ns() + 1_000_000_000,
                    ),
                )
        finally:
            self.buying = False
        if signal is None:
            raise OrderError("No order was submitted")
        timings = signal.timings or {}
        sdk_start_ns = timings.get("submission_signal_to_arrow_sdk_start_ns")
        return {
            "outcome": signal.outcome, "order_id": signal.order_id, "message": signal.message,
            "dispatch_ms": timings.get("signal_to_broker_dispatch_ms"),
            "broker_reply_ms": timings.get("decision_to_broker_response_received_ms"),
            "sdk_start_ms": round(sdk_start_ns / 1_000_000, 3) if sdk_start_ns is not None else None,
        }

    async def on_tick(self, tick: Tick) -> None:
        # Do not use a queued trade timestamped before this position's opening fill.
        opened = self.ctx.entry_fill_at
        price = None
        if opened is not None and tick.at >= opened and (
            tick.traded_epoch is None or tick.traded_epoch >= int(opened.timestamp())
        ):
            price = tick.price
        await self._manage(utcnow(), price)

    async def on_clock(self, now: datetime) -> None:
        await self._manage(now)

    async def _manage(self, now: datetime, price: float | None = None) -> None:
        if not self.busy:
            self.exit_reason = None
            return
        now = now.astimezone(IST)
        if now.weekday() >= 5 or not MARKET_OPEN <= now.time() < time(15, 30):
            return
        if self.exit_reason is None:
            basis = self.ctx.symbol_entry_fill(self.ctx.symbol)
            if now.time() >= SQUARE_OFF:
                self.exit_reason = "Manual trading intraday square-off"
            elif basis is not None and self.ctx.position > 0 and price is not None and isfinite(price) and price > 0:
                move = round(price - basis[0], 8)
                if move <= -self.prepared.stop_loss_points:
                    self.exit_reason = "Manual trading stop-loss"
                elif move >= self.prepared.take_profit_points:
                    self.exit_reason = "Manual trading take-profit"
            if self.exit_reason and self.ctx.entry_order_id:
                self.ctx.checkpoint_in_background({
                    "manual_exit": {"entry": self.ctx.entry_order_id, "reason": self.exit_reason},
                }, publish=False)
        if self.exit_reason is None or self.buying or monotonic() < self.next_exit_attempt:
            return
        self.next_exit_attempt = monotonic() + 1
        if self.ctx.entry_order_pending:
            await self.ctx.cancel_pending_entry(self.exit_reason)
        if self.ctx.position > 0 and not self.ctx.order_pending:
            await self.ctx.close_position(self.ctx.symbol, self.ctx.position, self.exit_reason, buffered=True)
