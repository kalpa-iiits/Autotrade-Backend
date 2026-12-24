"""Previous candle body breakout with a net stop-and-reverse order."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from math import isfinite
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from pydantic import Field

from app.brokers import OrderError
from app.brokers.base import Candle
from app.orders.schemas import Product, Side
from app.core.db import utcnow
from app.strategies.base import MARKET_OPEN, OPENING_EXECUTION_BROKERS, Bar, Strategy, Tick
from app.strategies.instruments import NIFTY_OPTION_SYMBOL, OPTION_SYMBOL

if TYPE_CHECKING:
    from app.strategies.backtest import BacktestContext
    from app.strategies.runner import StrategyContext

IST = ZoneInfo("Asia/Kolkata")
ENTRY_START = time(9, 16)
SQUARE_OFF = time(15)
SESSION_END = time(15, 30)
TARGET_POINTS = 200
TARGET_REASON = "TP +200"
BODY_STOP_REASON = "Previous candle body stop"
SQUARE_OFF_REASON = "15:00 IST square-off"
PREVIOUS_BODY_SINGLE_OPTION_KEY = "previous-body-breakout-single-option"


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
    buy_only = False
    close_only_exits = False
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
        entries = [
            {"kind": "entry_long", "title": "Long breakout", "conditions": [
                f"Buy one tick above the previous candle body's high with a {params.max_chase_points:g}-point chase cap.",
            ]},
        ]
        if cls.close_only_exits:
            entries[0]["conditions"].append("Allow at most one entry per candle.")
            exit_rule = {"kind": "exit", "title": "Candle-close stop and target", "conditions": [
                "Sell if the candle closes at or below the previous candle's body low.",
                "Sell if the candle closes at least 200 points above the entry fill.",
            ]}
        elif cls.buy_only:
            exit_rule = {"kind": "exit", "title": "Body stop and target", "conditions": [
                "Sell the open long at the previous body low. The stop updates on each confirmed candle.",
                "The target is 200 points above the entry fill.",
                "After an exit, the option can re-enter in the same candle on a fresh break above the body high.",
            ]}
        else:
            entries.append({"kind": "entry_short", "title": "Short breakout", "conditions": [
                f"Sell one tick below the previous candle body's low with a {params.max_chase_points:g}-point chase cap.",
            ]})
            exit_rule = {"kind": "exit", "title": "Reversal stop and target", "conditions": [
                "A long reverses at the previous body low. A short reverses at the previous body high.",
                "The stop updates on each confirmed candle. The target is 200 points from the entry fill.",
                "After a target, wait for the next confirmed candle to arm another breakout.",
            ]}
        return [
            *entries,
            exit_rule,
            {"kind": "risk", "title": "Trading window", "conditions": [
                "Use confirmed candle closes from 09:16 IST.",
                "Cancel orders and square off on the first candle close at or after 15:00 IST.",
            ]},
        ]

    @classmethod
    def backtest_assumptions(cls, params: Params) -> tuple[str, ...]:
        sizing = "The default size is one unit."
        if cls.buy_only:
            sizing += " Replay uses buy-only entries on the selected instrument."
        else:
            sizing += " Reversals close and open the opposite position in one simulated order."
        fills = (
            "Opening gaps use the opening quote. Stops and targets fill at the candle close."
            if cls.close_only_exits else
            "Opening gaps use the opening quote. Between candle prices, stop and limit touches use their order prices."
        )
        return (
            sizing,
            "The open visits the nearer extreme first, then the other extreme, then the close.",
            fills,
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
        self._entry_attempted_at: datetime | None = None
        self._candle_exit_reason: str | None = None
        self._candle_exit_retry_at: datetime | None = None

    def _ticks(self, price: float) -> int:
        return int((Decimal(str(price)) / self._tick_size).to_integral_value(rounding=ROUND_HALF_UP))

    def _price(self, ticks: int) -> float:
        return float(ticks * self._tick_size)

    def _set_body(self, opened: float, closed: float, close_at: datetime) -> None:
        self._body = Body(self._ticks(max(opened, closed)), self._ticks(min(opened, closed)), close_at)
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

    def _body_close_exit(self, close: float, basis: float | None) -> str | None:
        price = self._ticks(close)
        if price <= self._body.low:
            return BODY_STOP_REASON
        if basis is not None and price >= self._target(1, basis):
            return TARGET_REASON
        return None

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
            if (self.close_only_exits and self.ctx.position and self._same_session(bar.start)
                    and self._candle_exit_reason is None):
                entry_at = self.ctx.entry_fill_at
                if entry_at is None or entry_at < close_at:
                    basis = self.ctx.symbol_entry_fill(self.ctx.symbol)
                    self._candle_exit_reason = self._body_close_exit(bar.close, basis[0] if basis else None)
            self._set_body(bar.open, bar.close, close_at)
            if (self.ctx.position and self._candle_exit_reason is None
                    and (state := self.submission_recovery_state()) is not None):
                self.ctx.checkpoint_in_background(state, publish=False)

    async def _close_after_cancelling_limits(self, reason: str, cancel_reason: str) -> None:
        trace_stop = self.buy_only and reason == BODY_STOP_REASON and self.ctx.broker_name == "arrow"
        if trace_stop:
            self.ctx.start_execution_trace("exit")
        try:
            if self.ctx.order_pending:
                await self.ctx.cancel_managed_limits(cancel_reason)
            if self.ctx.position and not self.ctx.order_pending:
                await self.ctx.close_position(self.ctx.symbol, self.ctx.position, reason)
        finally:
            if trace_stop:
                self.ctx.discard_execution_trace("exit")

    async def _route_live_exit(self, reason: str, cancel_reason: str) -> None:
        if self.buy_only and self.ctx.broker_name == "arrow":
            # The regular clock handles retries, including a still-open square-off order.
            self.ctx.start_opening_exit_action(
                self._close_after_cancelling_limits, reason, cancel_reason, wake_on_finish=False,
            )
        else:
            await self.ctx.run_arrow_order_action(self._close_after_cancelling_limits(reason, cancel_reason))

    async def _manage_live_orders(self, now: datetime, tick: Tick | None = None) -> None:
        position = self.ctx.position
        if now >= self._session_cutoff(now):
            self._armed = False
            if position or self.ctx.order_pending:
                await self._route_live_exit(SQUARE_OFF_REASON, SQUARE_OFF_REASON)
            return

        if self._candle_exit_reason is not None:
            if position:
                if not self.ctx.opening_exit_action_pending and (
                    self._candle_exit_retry_at is None or now >= self._candle_exit_retry_at
                ):
                    self._candle_exit_retry_at = now + timedelta(seconds=self.clock_interval)
                    await self._route_live_exit(self._candle_exit_reason, "Cancel limit before candle-close exit")
                return
            self._candle_exit_reason = None
            self._candle_exit_retry_at = None

        if self.buy_only and self.ctx.opening_exit_action_pending:
            if tick is not None and self._same_session(now) and self._ticks(tick.price) >= self._body.trigger(1):
                self._armed = False
            return

        if self._entry_deadline is not None:
            if self.ctx.order_pending and now >= self._entry_deadline:
                await self.ctx.cancel_managed_limits("Previous candle entry expired")
            if not self.ctx.order_pending:
                self._entry_deadline = None
            position = self.ctx.position

        if position:
            if not self.buy_only:
                self._armed = False
            if not self._same_session(now):
                await self._route_live_exit("No current session body", "Clear orders without a current session body")
                return
            if self.close_only_exits:
                return
            if tick is not None:
                price = self._ticks(tick.price)
                stop = self._body.stop(position)
                if self.buy_only and price >= self._body.trigger(1):
                    self._armed = False
                if (position > 0 and price <= stop) or (position < 0 and price >= stop):
                    if self.buy_only:
                        self._armed = position > 0
                        await self._route_live_exit(BODY_STOP_REASON, "Cancel limit before body stop")
                        return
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

        if tick is None or self.ctx.order_pending or not self._same_session(now):
            return
        deadline = self._body.closed_at + self._interval
        if now >= deadline:
            return
        price = self._ticks(tick.price)
        if self.close_only_exits:
            if self._entry_attempted_at == self._body.closed_at:
                return
        else:
            # A target can leave the premium above the trigger. Rearm on a pullback first.
            if self.buy_only and price < self._body.trigger(1):
                self._armed = True
            if not self._armed:
                return
        direction = 0
        if price >= self._body.trigger(1):
            direction = 1
        elif not self.buy_only and price <= self._body.trigger(-1):
            direction = -1
        if direction and (limit := self._entry_limit(direction)) > 0:
            if self.close_only_exits:
                self._entry_attempted_at = self._body.closed_at
            await self.ctx.run_arrow_order_action(self.ctx.place_limit(
                Side.BUY if direction > 0 else Side.SELL, self.ctx.quantity, self._price(limit),
                self._entry_reason(direction), submit_before=deadline,
            ))
            if self.ctx.order_pending:
                self._entry_deadline = deadline
            if self.ctx.position or (self.buy_only and self.ctx.order_pending):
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
            if self.close_only_exits:
                return
            stop = self._body.stop(position)
            target = self._target(position, ctx.average_entry_price)
            if (position > 0 and price <= stop) or (position < 0 and price >= stop):
                if self.buy_only:
                    ctx.fill_at(-position, self._price(price), at, BODY_STOP_REASON)
                    self._armed = position > 0
                else:
                    delta = -position - (ctx.quantity if position > 0 else -ctx.quantity)
                    ctx.fill_at(delta, self._price(price), at, self._reverse_reason(position))
            elif (position > 0 and price >= target) or (position < 0 and price <= target):
                ctx.fill_at(-position, self._price(price), at, TARGET_REASON)
        else:
            if self.close_only_exits and self._entry_attempted_at == self._body.closed_at:
                return
            if self.buy_only and price < self._body.trigger(1):
                self._armed = True
            if not self._armed:
                return
            if price >= self._body.trigger(1):
                self._activated.add(1)
            if not self.buy_only and price <= self._body.trigger(-1):
                self._activated.add(-1)
            for direction in (1, -1):
                limit = self._entry_limit(direction)
                if direction in self._activated and direction * (price - limit) <= 0:
                    if self.close_only_exits:
                        self._entry_attempted_at = self._body.closed_at
                    ctx.fill_at(direction * ctx.quantity, self._price(price), at, self._entry_reason(direction))
                    if ctx.position:
                        self._armed = False
                        self._activated.clear()
                    break

    def _replay_levels(self) -> tuple[int, ...]:
        position = self.ctx.position
        if position:
            if self.close_only_exits:
                return ()
            return self._body.stop(position), self._target(position, self.ctx.average_entry_price)
        if self._armed:
            if self.buy_only:
                return self._body.trigger(1), self._entry_limit(1)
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
            if self.close_only_exits and self.ctx.position:
                if reason := self._body_close_exit(candle.close, self.ctx.average_entry_price):
                    self.ctx.mark(candle.close, end)
                    self.ctx.fill_at(-self.ctx.position, candle.close, end, reason)
            self._set_body(candle.open, candle.close, end)
        elif end.astimezone(IST).time() >= SQUARE_OFF:
            self._body = None
            self._armed = False
            if self.ctx.position:
                self.ctx.mark(candle.close, end)
                self.ctx.fill_at(-self.ctx.position, candle.close, end, SQUARE_OFF_REASON)


class PreviousBodyBreakoutLongOnly(PreviousBodyBreakout):
    name = "previous_body_breakout_long_only"
    buy_only = True
    backtest_note = (
        "Buy-only replay of the selected instrument. Choose a CE or PE to test its premium candles. "
        "Automatic 09:15 contract selection applies to live trading."
    )


class PreviousBodyBreakoutSingleOption(PreviousBodyBreakoutLongOnly):
    """Run the buy-only breakout on the selected option's premium candles."""

    name = "previous_body_breakout_single_option"
    description = "Buy breakouts on one selected NSE call or put using its own premium candles."
    tags = ("NSE Options", "Intraday", "Long only")
    close_only_exits = True
    backtest_note = "Intrabar buys on the selected option. Stops and targets are checked at the candle close."

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if not symbol.startswith(("NSE:", "NFO:")) or not OPTION_SYMBOL.search(symbol):
            raise ValueError("Select a listed NSE call or put option.")

    @classmethod
    def check_backtest_symbol(cls, symbol: str) -> None:
        cls.check_symbol(symbol)

    async def on_start(self) -> None:
        await super().on_start()
        if getattr(self.ctx, "strategy_state", None) is None:
            return  # Candle replay initializes the body from historical data.
        now = utcnow().astimezone(IST)
        self._opening_start = datetime.combine(now.date(), MARKET_OPEN, IST)
        self._opening_end = self._opening_start + self._interval
        elapsed = max(now - self._opening_start, timedelta())
        bars, partial = divmod(elapsed, self._interval)
        self._first_complete_live_bar = self._opening_start + (bars + bool(partial)) * self._interval
        # A restart after an earlier trade cannot re-arm the opening body.
        self._opening_history_retry_at = (
            self._opening_end if not self.ctx.position and not self.ctx.orders_today
            else self._opening_end + self._interval
        )

    def _close_live_bar(self, bar: Bar) -> None:
        # Subscription and startup can miss the first ticks of the session.
        if bar.start >= self._first_complete_live_bar and bar.start != self._opening_start:
            super()._close_live_bar(bar)

    async def _load_opening_body(self, now: datetime) -> None:
        if self._body is not None or not self._opening_history_retry_at <= now < self._opening_end + self._interval:
            return
        self._opening_history_retry_at = now + timedelta(seconds=1)
        try:
            async with asyncio.timeout(1):
                history = await self.ctx.history("1", days=0)
        except (OrderError, TimeoutError):
            return
        # Some feeds repeat candles. Require a single consistent OHLC for each minute.
        minutes: dict[datetime, set[tuple[float, float]]] = {}
        for bar in history:
            if self._opening_start <= bar.start < self._opening_end:
                minutes.setdefault(bar.start, set()).add((bar.open, bar.close))
        expected = [self._opening_start + timedelta(minutes=i) for i in range(self.bar_seconds // 60)]
        if not all(len(minutes.get(start, ())) == 1 for start in expected):
            return
        opening, _ = next(iter(minutes[expected[0]]))
        _, close = next(iter(minutes[expected[-1]]))
        if all(isfinite(price) and price > 0 for price in (opening, close)):
            self._set_body(opening, close, self._opening_end)

    async def on_tick(self, tick: Tick) -> None:
        await self._load_opening_body(tick.at)
        await super().on_tick(tick)

    async def on_clock(self, now: datetime) -> None:
        await self._load_opening_body(now)
        await super().on_clock(now)


class PreviousBodyBreakoutOptionLeg(PreviousBodyBreakoutSingleOption):
    """Run the breakout on one of the option premiums chosen at the NIFTY open."""

    name = "previous_body_breakout_option_leg"
    description = "Buy breakouts on the nearest-expiry NIFTY CE and PE selected 200 points ITM at 09:15 IST."
    tags = ("NIFTY Options", "Intraday", "Long only")
    required_execution_brokers = OPENING_EXECUTION_BROKERS
    close_only_exits = False
    backtest_note = PreviousBodyBreakoutLongOnly.backtest_note

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if not NIFTY_OPTION_SYMBOL.fullmatch(symbol):
            raise ValueError("The market-open selector must bind a listed NIFTY option.")

    @classmethod
    def check_backtest_symbol(cls, symbol: str) -> None:
        PreviousBodyBreakoutLongOnly.check_backtest_symbol(symbol)

    @classmethod
    def rules(cls, params: PreviousBodyBreakout.Params) -> list[dict]:
        return [
            {"kind": "filter", "title": "09:15 IST option selection", "conditions": [
                "Round the 09:15 NIFTY 50 opening price to the nearest 100 points, rounding halfway values up.",
                "Select the nearest-expiry CE at ATM minus 200 and PE at ATM plus 200.",
                "Each leg reads its own option candles and evaluates buy signals independently.",
            ]},
            *super().rules(params),
        ]
