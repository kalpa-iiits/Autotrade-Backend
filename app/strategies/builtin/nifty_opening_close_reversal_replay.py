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
REFERENCE_CANDLE_START = time(9, 16)
REFERENCE_READY = time(9, 17)
SESSION_CLOSE = time(15, 30)
TRAILING_STOP_STAGES = ((20, 0), (80, 50))
ONE_MINUTE = timedelta(minutes=1)
SPOT_TICK = 0.05
ReplayPath = Literal["high_first", "low_first"]


def opening_close_cross_prices(reference: float) -> tuple[float, float]:
    return round(reference - SPOT_TICK, 2), round(reference + SPOT_TICK, 2)


def opening_close_trailing_stop(
    entry_spot: float, side: int, price: float, stop: float | None,
    *, stages: tuple[tuple[int, int], ...] = TRAILING_STOP_STAGES,
) -> float | None:
    """Advance the stop to the highest reached stage, keeping any tighter stop."""
    for trigger_points, locked_points in reversed(stages):
        trigger = round(entry_spot + side * trigger_points, 2)
        if side * (price - trigger) >= 0:
            candidate = round(entry_spot + side * locked_points, 2)
            if stop is None or side * (candidate - stop) > 0:
                return candidate
            break
    return stop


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
    def __init__(
        self, ctx: "BacktestContext", replay_path: ReplayPath = "high_first",
        *, trailing_stop_stages: tuple[tuple[int, int], ...] = TRAILING_STOP_STAGES,
        reference_ready: time = REFERENCE_READY,
    ) -> None:
        if replay_path not in ("high_first", "low_first"):
            raise ValueError(f"Unknown opening-close replay path: {replay_path}")
        self.ctx = ctx
        self._high_first = replay_path == "high_first"
        self._trailing_stop_stages = trailing_stop_stages
        self._reference_ready = reference_ready
        self._next_opening_minute: datetime | None = None
        self._session_close: datetime | None = None
        self._cross_prices: tuple[float, float] | None = None
        self._side = 0
        self._entry_spot: float | None = None
        self._stop: float | None = None

    async def on_backtest_candle(self, candle: Candle) -> None:
        at = candle.start.astimezone(IST)
        if not MARKET_OPEN <= at.time() < SESSION_CLOSE:
            return
        if self._session_close is None or self._session_close.date() != at.date():
            self._next_opening_minute = datetime.combine(at.date(), MARKET_OPEN, IST)
            self._session_close = datetime.combine(at.date(), SESSION_CLOSE, IST)
            self._cross_prices = None
            self._side = 0
            self._entry_spot = None
            self._stop = None

        if at.time() < self._reference_ready:
            if at == self._next_opening_minute:
                self._next_opening_minute += ONE_MINUTE
                if self._next_opening_minute.time() == self._reference_ready:
                    self._cross_prices = opening_close_cross_prices(candle.close)
            return
        if self._cross_prices is None:
            return

        sell_at, buy_at = self._cross_prices
        self.ctx.mark(candle.open, at)
        if self._triggered_stop(candle.open) is not None:
            await self._exit(candle.open, at, "TRADE_SL")
        if candle.open >= buy_at:
            await self._cross(1, candle.open, at)
        elif candle.open <= sell_at:
            await self._cross(-1, candle.open, at)
        self._advance_stop(candle.open)

        extremes = (candle.high, candle.low) if self._high_first else (candle.low, candle.high)
        previous = candle.open
        for price in (*extremes, candle.close):
            # Along either path, a profit stop is reached before the opposite reference cross.
            if (stop := self._triggered_stop(price)) is not None:
                await self._exit(stop, at, "TRADE_SL")
            if previous < buy_at <= price:
                await self._cross(1, buy_at, at)
            elif price <= sell_at < previous:
                await self._cross(-1, sell_at, at)
            self._advance_stop(price)
            self.ctx.mark(price, at)
            previous = price

        if at + ONE_MINUTE == self._session_close and self.ctx.position:
            await self._exit(candle.close, self._session_close, "EOD", observed=True)

    def _triggered_stop(self, price: float) -> float | None:
        stop = self._stop
        if stop is not None and self._side * (price - stop) <= 0:
            return stop
        return None

    def _advance_stop(self, price: float) -> None:
        if self._entry_spot is not None:
            self._stop = opening_close_trailing_stop(
                self._entry_spot, self._side, price, self._stop, stages=self._trailing_stop_stages,
            )

    async def _cross(self, side: int, price: float, at: datetime) -> None:
        # Preserve the last crossed side after a stop exit so a same-side print cannot reenter.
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
            self._entry_spot = price

    async def _exit(self, price: float, at: datetime, reason: str, *, observed: bool = False) -> None:
        self.ctx.mark(price, at)
        await self.ctx.exit_at(price, at, reason, observed=observed)
        self._entry_spot = None
        self._stop = None
