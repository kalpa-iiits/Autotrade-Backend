"""One-minute NIFTY spot replay for the opening-close reversal's two OHLC paths."""

from collections.abc import Iterable, Iterator
from datetime import datetime, time, timedelta
from itertools import groupby
from typing import TYPE_CHECKING, Literal
from zoneinfo import ZoneInfo

from app.brokers.base import Candle
from app.strategies.base import MARKET_OPEN

if TYPE_CHECKING:
    from app.strategies.backtest import BacktestContext


IST = ZoneInfo("Asia/Kolkata")
REFERENCE_READY = time(9, 20)
SESSION_CLOSE = time(15, 30)
TAKE_PROFIT_POINTS = 50.0
ONE_MINUTE = timedelta(minutes=1)
SPOT_TICK = 0.05
ReplayPath = Literal["high_first", "low_first"]


def opening_close_cross_prices(reference: float) -> tuple[float, float]:
    return round(reference - SPOT_TICK, 2), round(reference + SPOT_TICK, 2)


def opening_close_take_profit(entry_spot: float, side: int) -> float:
    return round(entry_spot + side * TAKE_PROFIT_POINTS, 2)


def complete_session_candles(candles: Iterable[Candle]) -> Iterator[Candle]:
    """Replay complete regular sessions so an unobserved minute cannot hide a crossing."""
    for day, candles_for_day in groupby(candles, lambda candle: candle.start.astimezone(IST).date()):
        opened = datetime.combine(day, MARKET_OPEN, IST)
        closed = datetime.combine(day, SESSION_CLOSE, IST)
        session = [candle for candle in candles_for_day if opened <= candle.start < closed]
        if len(session) != (closed - opened) // ONE_MINUTE:
            continue
        if all(candle.start == opened + minute * ONE_MINUTE for minute, candle in enumerate(session)):
            yield from session


class OpeningCloseReversalReplay:
    def __init__(self, ctx: "BacktestContext", replay_path: ReplayPath = "high_first") -> None:
        if replay_path not in ("high_first", "low_first"):
            raise ValueError(f"Unknown opening-close replay path: {replay_path}")
        self.ctx = ctx
        self._high_first = replay_path == "high_first"
        self._next_opening_minute: datetime | None = None
        self._session_close: datetime | None = None
        self._cross_prices: tuple[float, float] | None = None
        self._side = 0
        self._take_profit: float | None = None

    async def on_backtest_candle(self, candle: Candle) -> None:
        at = candle.start.astimezone(IST)
        if not MARKET_OPEN <= at.time() < SESSION_CLOSE:
            return
        if self._session_close is None or self._session_close.date() != at.date():
            self._next_opening_minute = datetime.combine(at.date(), MARKET_OPEN, IST)
            self._session_close = datetime.combine(at.date(), SESSION_CLOSE, IST)
            self._cross_prices = None
            self._side = 0
            self._take_profit = None

        if at.time() < REFERENCE_READY:
            if at == self._next_opening_minute:
                self._next_opening_minute += ONE_MINUTE
                if self._next_opening_minute.time() == REFERENCE_READY:
                    self._cross_prices = opening_close_cross_prices(candle.close)
            return
        if self._cross_prices is None:
            return

        sell_at, buy_at = self._cross_prices
        self.ctx.mark(candle.open, at)
        if self._at_target(candle.open):
            await self._exit(candle.open, at, "TRADE_TP")
        if candle.open >= buy_at:
            await self._cross(1, candle.open, at)
        elif candle.open <= sell_at:
            await self._cross(-1, candle.open, at)

        extremes = (candle.high, candle.low) if self._high_first else (candle.low, candle.high)
        previous = candle.open
        for price in (*extremes, candle.close):
            if previous < buy_at <= price:
                await self._cross(1, buy_at, at)
            elif price <= sell_at < previous:
                await self._cross(-1, sell_at, at)
            if self._take_profit is not None and self._at_target(price):
                await self._exit(self._take_profit, at, "TRADE_TP")
            self.ctx.mark(price, at)
            previous = price

        if at + ONE_MINUTE == self._session_close and self.ctx.position:
            await self._exit(candle.close, self._session_close, "EOD")

    def _at_target(self, price: float) -> bool:
        if self._take_profit is None:
            return False
        return price >= self._take_profit if self._side > 0 else price <= self._take_profit

    async def _cross(self, side: int, price: float, at: datetime) -> None:
        # The last crossed side stays armed even after the take-profit flattens the position.
        if side == self._side:
            return
        if self.ctx.position:
            await self._exit(price, at, "REVERSE")
        self._side = side
        if side > 0:
            await self.ctx.buy_at(price, at, "Opening-close cross above")
        else:
            await self.ctx.sell_at(price, at, "Opening-close cross below")
        if self.ctx.position:
            self._take_profit = opening_close_take_profit(price, side)

    async def _exit(self, price: float, at: datetime, reason: str) -> None:
        self.ctx.mark(price, at)
        await self.ctx.exit_at(price, at, reason)
        self._take_profit = None
