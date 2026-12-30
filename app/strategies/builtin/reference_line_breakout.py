from datetime import datetime, timedelta
from math import isfinite

from pydantic import BaseModel, Field

from app.strategies.backtest import BacktestContext
from app.strategies.base import Strategy, Tick, before_market_open
from app.strategies.deployment import ReferencePrice
from app.strategies.instruments import ARROW_FUTURE, OPTION_SYMBOL

REFERENCE_LINE_BREAKOUT_KEY = "reference-line-breakout"
STOP_POINTS = 0.5
STOP_REASON = f"{STOP_POINTS}-point stop-loss"
TARGET_POINTS = 80
TARGET_REASON = f"{TARGET_POINTS}-point take-profit"
EXIT_RETRY = timedelta(seconds=5)


class ReferenceLineBreakout(Strategy):
    name = "reference_line_breakout"
    description = "Buys the selected instrument when its live price crosses above your reference line from below."
    tags = ("Long only", "Price breakout")
    timeframes = ("5s", "1m")
    default_timeframe = "1m"
    default_instrument_lot = True
    primary_symbol_only = True
    track_primary_entry_fill = True
    inline_arrow_dispatch = True
    backtest_native_five_second = True
    backtest_note = "Historical candle prices approximate the order of live ticks within each candle."

    class Params(BaseModel):
        reference_price: ReferencePrice | None = Field(
            None, title="Reference price", description="The horizontal price level for the selected instrument."
        )

    @classmethod
    def uses_instrument_lot(cls, symbol: str) -> bool:
        return bool(
            OPTION_SYMBOL.search(symbol) or symbol.endswith("FUT") or ARROW_FUTURE.fullmatch(symbol)
        )

    @classmethod
    def rules(cls, params: Params) -> list[dict]:
        level = "the reference line" if params.reference_price is None else f"{params.reference_price:g}"
        return [
            {"kind": "entry_long", "title": "Buy", "conditions": [
                f"While flat, observe a price below {level}, then buy on the first tick strictly above it.",
                "Each new entry requires a fresh crossing.",
            ]},
            {"kind": "exit", "title": "Stop-loss", "conditions": [
                f"Close the long when the price reaches {STOP_POINTS} points below the average entry fill or lower.",
            ]},
            {"kind": "exit", "title": "Take profit", "conditions": [
                f"Close the long when the price reaches {TARGET_POINTS} points above the average entry fill or higher.",
            ]},
        ]

    async def on_start(self) -> None:
        level = self.params.reference_price
        if level is None:
            raise ValueError("Set a reference price for the selected instrument")
        self._reference_price = level
        self._below_line = False
        self._last_tick: datetime | None = None
        self._exit_retry_at: datetime | None = None
        self._exit_reason: str | None = None
        self._backtest = isinstance(self.ctx, BacktestContext)

    async def on_tick(self, tick: Tick) -> None:
        if tick.symbol != self.ctx.symbol or not isfinite(tick.price) or tick.price <= 0:
            return
        if before_market_open(tick.at) or (self._last_tick is not None and tick.at < self._last_tick):
            return
        self._last_tick = tick.at
        position = self.ctx.position
        pending = self.ctx.order_pending
        if position or pending:
            self._below_line = False
            if position > 0 and self._exit_reason is None:
                if self._backtest:
                    entry = self.ctx.average_entry_price
                else:
                    fill = self.ctx.symbol_entry_fill(self.ctx.symbol)
                    entry = fill[0] if fill else None
                if entry is not None:
                    move = round(tick.price - entry, 9)
                    if move <= -STOP_POINTS:
                        self._exit_reason = STOP_REASON
                    elif move >= TARGET_POINTS:
                        self._exit_reason = TARGET_REASON
            if self._exit_reason:
                if not self._backtest:
                    await self.on_clock(tick.at)
                elif not pending:
                    await self.ctx.exit(reason=self._exit_reason)
            return

        self._exit_reason = None
        self._exit_retry_at = None
        level = self._reference_price
        if tick.price < level:
            self._below_line = True
        elif tick.price > level and self._below_line:
            self._below_line = False
            await self.ctx.buy(reason=f"Price crossed above reference {level:g}")

    async def on_clock(self, now: datetime) -> None:
        reason = self._exit_reason
        if reason is None or before_market_open(now):
            return
        if not (self.ctx.position or self.ctx.order_pending):
            self._exit_reason = None
            self._exit_retry_at = None
            return
        if self._exit_retry_at is not None and now < self._exit_retry_at:
            return
        self._exit_retry_at = now + EXIT_RETRY
        if self.ctx.order_pending:
            await self.ctx.cancel_symbol_entry(self.ctx.symbol, reason)
        if self.ctx.position > 0 and not self.ctx.order_pending:
            await self.ctx.close_position(self.ctx.symbol, self.ctx.position, reason, product=None)
