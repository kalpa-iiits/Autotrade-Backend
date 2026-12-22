"""Previous candle body breakout with a net stop-and-reverse order."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from pydantic import Field

from app.brokers.base import Candle
from app.orders.schemas import Product, Side
from app.strategies.base import MARKET_OPEN, Bar, Strategy, Tick

if TYPE_CHECKING:
    from app.strategies.backtest import BacktestContext
    from app.strategies.runner import StrategyContext

IST = ZoneInfo("Asia/Kolkata")
ENTRY_START = time(9, 16)
SQUARE_OFF = time(15)
SESSION_END = time(15, 30)
TARGET_POINTS = 200
TARGET_REASON = "TP +200"
SQUARE_OFF_REASON = "15:00 IST square-off"


@dataclass(frozen=True)
class Body:
    high: int
    low: int
    closed_at: datetime

    def trigger(self, direction: int) -> int:
        return self.high + 1 if direction > 0 else self.low - 1

    def stop(self, position: int) -> int:
        return self.low if position > 0 else self.high


class PreviousBodyBreakout(Strategy):
    name = "previous_body_breakout"
    description = "Break the previous confirmed candle body in either direction and reverse at the opposite body edge."
    tags = ("Intraday", "Breakout", "Reversal")
    default_timeframe = "1m"
    # NSE minute charts are anchored to the continuous session open (03:45 UTC).
    bar_offset_seconds = 3 * 3600 + 45 * 60
    capital_sizing = False
    default_instrument_lot = True
    primary_symbol_only = True
    track_primary_entry_fill = True
    manages_limit_orders = True
    low_latency_order_submission = True
    inline_arrow_dispatch = True
    advance_after_terminal_order = True
    clock_interval = 1.0
    backtest_uses_execution_candles = False
    backtest_note = (
        "Replay uses the chart candle's assumed price path. Live orders use the selected instrument's "
        "tick feed and actual broker fills. Entry triggers and reversal stops are monitored by Autotrade."
    )

    class Params(Strategy.Params):
        max_chase_points: float = Field(1.0, ge=0, allow_inf_nan=False, title="Maximum entry chase (points)")

    @classmethod
    def uses_instrument_lot(cls, symbol: str) -> bool:
        return True

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if symbol.upper().endswith("-INDEX") or symbol.upper() == "NSE:NIFTY 50":
            raise ValueError("Select a tradable instrument for direct execution.")

    @classmethod
    def check_backtest_symbol(cls, symbol: str) -> None:
        # Index candles are valid for replay.
        pass

    @classmethod
    def rules(cls, params: Params) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Long breakout", "conditions": [
                f"Buy one tick above the previous candle body's high with a {params.max_chase_points:g}-point chase cap.",
            ]},
            {"kind": "entry_short", "title": "Short breakout", "conditions": [
                f"Sell one tick below the previous candle body's low with a {params.max_chase_points:g}-point chase cap.",
            ]},
            {"kind": "exit", "title": "Reversal stop and target", "conditions": [
                "A long reverses at the previous body low. A short reverses at the previous body high.",
                "The stop updates on each confirmed candle. The target is 200 points from the entry fill.",
                "After a target, wait for the next confirmed candle to arm another breakout.",
            ]},
            {"kind": "risk", "title": "Trading window", "conditions": [
                "Use confirmed candle closes from 09:16 IST.",
                "Cancel orders and square off on the first candle close at or after 15:00 IST.",
            ]},
        ]

    @classmethod
    def backtest_assumptions(cls, params: Params) -> tuple[str, ...]:
        return (
            "The default size is one unit. Reversals close and open the opposite position in one simulated order.",
            "The open visits the nearer extreme first, then the other extreme, then the close.",
            "Opening gaps use the opening quote. Between candle prices, stop and limit touches use their order prices.",
            "Replay excludes order-book depth, partial fills, slippage, commission and taxes.",
        )

    def __init__(self, params: Params, ctx: StrategyContext | BacktestContext, bar_seconds: int = 60) -> None:
        super().__init__(params, ctx, bar_seconds)
        self._tick_size = Decimal(str(ctx.tick_size or 0.05))
        self._target_ticks = max(1, self._ticks(TARGET_POINTS))
        self._chase_ticks = int(Decimal(str(params.max_chase_points)) / self._tick_size)
        self._interval = timedelta(seconds=bar_seconds)
        self._body: Body | None = None
        self._last_close: datetime | None = None
        self._armed = False
        self._activated: set[int] = set()
        self._entry_deadline: datetime | None = None

    def _ticks(self, price: float) -> int:
        return int((Decimal(str(price)) / self._tick_size).to_integral_value(rounding=ROUND_HALF_UP))

    def _price(self, ticks: int) -> float:
        return float(ticks * self._tick_size)

    def _set_body(self, bar: Bar | Candle, close_at: datetime) -> None:
        self._body = Body(self._ticks(max(bar.open, bar.close)), self._ticks(min(bar.open, bar.close)), close_at)
        self._armed = not self.ctx.position
        self._activated.clear()

    def _entry_limit(self, direction: int) -> int:
        return self._body.trigger(direction) + direction * self._chase_ticks

    def _entry_reason(self, direction: int) -> str:
        side = "Buy" if direction > 0 else "Short"
        return f"{side} | Initial SL @ {self._price(self._body.stop(direction)):g}"

    def _reverse_reason(self, position: int) -> str:
        side = "short" if position > 0 else "long"
        return f"Reverse {side} | SL @ {self._price(self._body.stop(position)):g}"

    def _target(self, position: int, basis: float) -> int:
        return self._ticks(basis) + (self._target_ticks if position > 0 else -self._target_ticks)

    def _session_cutoff(self, at: datetime) -> datetime:
        local = at.astimezone(IST)
        opening = datetime.combine(local.date(), MARKET_OPEN, IST)
        cutoff = datetime.combine(local.date(), SQUARE_OFF, IST)
        bars, remainder = divmod(cutoff - opening, self._interval)
        return opening + (bars + bool(remainder)) * self._interval

    def _same_session(self, at: datetime) -> bool:
        return self._body is not None and self._body.closed_at.astimezone(IST).date() == at.astimezone(IST).date()

    # Live strategy. The broker owns the submitted limit and Autotrade serializes
    # its cancellation against a reversal or time exit.
    async def on_start(self) -> None:
        state = getattr(self.ctx, "strategy_state", None)
        if state is None:  # historical replay begins empty
            return
        if self.ctx.order_pending:
            await self.ctx.cancel_managed_limits("Restart cleared previous body orders")
            if self.ctx.order_pending:
                self._entry_deadline = datetime.min.replace(tzinfo=IST)
        if self.ctx.position:
            recovered = self.ctx.recoverable_strategy_state or {}
            for candidate in (state.get("body"), recovered.get("body")):
                if candidate is None:
                    continue
                closed_at = datetime.fromisoformat(candidate["closed_at"])
                if self._body is None or closed_at > self._body.closed_at:
                    self._body = Body(candidate["high"], candidate["low"], closed_at)

    def submission_recovery_state(self) -> dict | None:
        if self._body is None:
            return None
        body = self._body
        return {"body": {"high": body.high, "low": body.low, "closed_at": body.closed_at.isoformat()}}

    def _close_live_bar(self, bar: Bar) -> None:
        close_at = bar.start + self._interval
        self._last_close = close_at
        if ENTRY_START <= close_at.astimezone(IST).time() < SQUARE_OFF:
            self._set_body(bar, close_at)
            if self.ctx.position and (state := self.submission_recovery_state()) is not None:
                self.ctx.checkpoint_in_background(state, publish=False)

    async def _manage_live_orders(self, now: datetime, tick: Tick | None = None) -> None:
        position = self.ctx.position
        if now >= self._session_cutoff(now):
            self._armed = False
            if self.ctx.order_pending:
                await self.ctx.cancel_managed_limits(SQUARE_OFF_REASON)
            if self.ctx.position and not self.ctx.order_pending:
                await self.ctx.run_arrow_order_action(
                    self.ctx.close_position(self.ctx.symbol, self.ctx.position, SQUARE_OFF_REASON),
                )
            return

        if self._entry_deadline is not None:
            if self.ctx.order_pending and now >= self._entry_deadline:
                await self.ctx.cancel_managed_limits("Previous candle entry expired")
            if not self.ctx.order_pending:
                self._entry_deadline = None
            position = self.ctx.position

        if position:
            self._armed = False
            if not self._same_session(now):
                if self.ctx.order_pending:
                    await self.ctx.cancel_managed_limits("Clear orders without a current session body")
                if self.ctx.position and not self.ctx.order_pending:
                    await self.ctx.run_arrow_order_action(
                        self.ctx.close_position(self.ctx.symbol, self.ctx.position, "No current session body"),
                    )
                return
            if tick is not None:
                price = self._ticks(tick.price)
                stop = self._body.stop(position)
                if (position > 0 and price <= stop) or (position < 0 and price >= stop):
                    if self.ctx.order_pending:
                        await self.ctx.cancel_managed_limits("Cancel limit before stop reversal")
                    if not self.ctx.order_pending and self.ctx.position == position:
                        reverse = self.ctx.sell if position > 0 else self.ctx.buy
                        await self.ctx.run_arrow_order_action(reverse(
                            abs(position) + self.ctx.quantity, self._reverse_reason(position),
                            product=Product.INTRADAY, submit_before=self._session_cutoff(now),
                        ))
                        remaining = self.ctx.position
                        if not self.ctx.order_pending and remaining * position > 0:
                            await self.ctx.run_arrow_order_action(self.ctx.close_position(
                                self.ctx.symbol, remaining, "Stop reversal could not open",
                            ))
                    return
            basis = self.ctx.symbol_entry_fill(self.ctx.symbol)
            if basis and not self.ctx.order_pending:
                target = self._target(position, basis[0])
                if target > 0:
                    await self.ctx.run_arrow_order_action(self.ctx.place_limit(
                        Side.SELL if position > 0 else Side.BUY, abs(position), self._price(target),
                        TARGET_REASON, reduce_only=True, submit_before=self._session_cutoff(now),
                    ))
            return

        if tick is None or self.ctx.order_pending or not self._armed or not self._same_session(now):
            return
        deadline = self._body.closed_at + self._interval
        if now >= deadline:
            return
        price = self._ticks(tick.price)
        direction = 1 if price >= self._body.trigger(1) else -1 if price <= self._body.trigger(-1) else 0
        if direction and (limit := self._entry_limit(direction)) > 0:
            await self.ctx.run_arrow_order_action(self.ctx.place_limit(
                Side.BUY if direction > 0 else Side.SELL, self.ctx.quantity, self._price(limit),
                self._entry_reason(direction), submit_before=deadline,
            ))
            if self.ctx.order_pending:
                self._entry_deadline = deadline
            if self.ctx.position:
                self._armed = False

    async def on_tick(self, tick: Tick) -> None:
        if not MARKET_OPEN <= tick.at.astimezone(IST).time() < SESSION_END:
            return
        if self._last_close is not None and tick.at < self._last_close:
            return
        if bar := self._bars.add(tick):
            self._close_live_bar(bar)
        await self._manage_live_orders(tick.at, tick)

    async def on_clock(self, now: datetime) -> None:
        if not MARKET_OPEN <= now.astimezone(IST).time() < SESSION_END:
            return
        if bar := self._bars.close_due(now):
            self._close_live_bar(bar)
        await self._manage_live_orders(now)

    def _replay_price(self, price: int, at: datetime) -> None:
        ctx = self.ctx
        ctx.mark(self._price(price), at)
        position = ctx.position
        if position:
            stop = self._body.stop(position)
            target = self._target(position, ctx.average_entry_price)
            if (position > 0 and price <= stop) or (position < 0 and price >= stop):
                delta = -position - (ctx.quantity if position > 0 else -ctx.quantity)
                ctx.fill_at(delta, self._price(price), at, self._reverse_reason(position))
            elif (position > 0 and price >= target) or (position < 0 and price <= target):
                ctx.fill_at(-position, self._price(price), at, TARGET_REASON)
        elif self._armed:
            if price >= self._body.trigger(1):
                self._activated.add(1)
            if price <= self._body.trigger(-1):
                self._activated.add(-1)
            for direction in (1, -1):
                limit = self._entry_limit(direction)
                if direction in self._activated and direction * (price - limit) <= 0:
                    ctx.fill_at(direction * ctx.quantity, self._price(price), at, self._entry_reason(direction))
                    if ctx.position:
                        self._armed = False
                        self._activated.clear()
                    break

    def _replay_levels(self) -> tuple[int, ...]:
        position = self.ctx.position
        if position:
            return self._body.stop(position), self._target(position, self.ctx.average_entry_price)
        if self._armed:
            return self._body.trigger(1), self._body.trigger(-1), self._entry_limit(1), self._entry_limit(-1)
        return ()

    def _replay_segment(self, start: int, end: int, start_at: datetime, end_at: datetime) -> None:
        if start == end:
            return
        rising = end > start
        cursor = start
        while cursor != end:
            levels = self._replay_levels()
            if rising:
                cursor = min((p for p in levels if cursor < p < end), default=end)
            else:
                cursor = max((p for p in levels if end < p < cursor), default=end)
            at = start_at + (end_at - start_at) * ((cursor - start) / (end - start))
            self._replay_price(cursor, at)

    async def on_backtest_candle(self, candle: Candle) -> None:
        end = candle.start + self._interval
        if self.ctx.position and not self._same_session(candle.start):
            self.ctx.mark(candle.open, candle.start)
            self.ctx.fill_at(-self.ctx.position, candle.open, candle.start, "No current session body")
        if self._same_session(candle.start):
            opening, high, low, close = map(self._ticks, (candle.open, candle.high, candle.low, candle.close))
            first, second = (high, low) if high - opening < opening - low else (low, high)
            prices = (opening, first, second, close)
            span = self._interval - timedelta(microseconds=1)
            times = [candle.start + span * (index / 3) for index in range(4)]
            self._replay_price(opening, times[0])
            for index in range(3):
                self._replay_segment(prices[index], prices[index + 1], times[index], times[index + 1])
        if ENTRY_START <= end.astimezone(IST).time() < SQUARE_OFF:
            self._set_body(candle, end)
        elif end.astimezone(IST).time() >= SQUARE_OFF:
            self._body = None
            self._armed = False
            if self.ctx.position:
                self.ctx.mark(candle.close, end)
                self.ctx.fill_at(-self.ctx.position, candle.close, end, SQUARE_OFF_REASON)
