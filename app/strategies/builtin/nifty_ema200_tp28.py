"""Close-confirmed NIFTY 50 EMA strategy with long and short paper execution."""

import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import isfinite

from app.brokers.base import Broker, Candle, OrderError
from app.core.db import utcnow
from app.orders.schemas import Order, Side
from app.strategies.backtest import IST, BacktestError, Run, Simulation
from app.strategies.base import MARKET_OPEN, Bar, Strategy, Tick
from app.strategies.deployment import Deployment, EmaLength, TakeProfitPoints
from app.strategies.nifty_option_replay import unique_candles
from app.strategies.nifty_spot_seconds import archived_instrument_sessions, fyers_history_symbol
from app.strategies.opening_option_pairs import NIFTY_SPOT

BAR_LENGTH = timedelta(seconds=5)
TRADE_START = time(9, 16)
SESSION_END = time(15, 30)
WARMUP_DAYS = timedelta(days=10)
EMA_PERIOD = 200
TAKE_PROFIT = 28
DAILY_GOAL = 100
MAX_TRADES_PER_DAY = 50
GOAL_EXIT = "Daily running profit reached +100 points intrabar"
SESSION_EXIT = "Regular session close"
HALT_DAY = "ema200_tp28_halt_day"
PROFIT_EXIT_ASSUMPTION = (
    "Intrabar profit exits use the five-second high for longs and low for shorts. "
    "Fills use the first applicable target level, or the recorded open if it gaps past a target. "
    "Touches after the open are timestamped at the candle close because the exact tick time is unavailable."
)


def entry_reason(side: int, ema_length: int) -> str:
    direction = "above" if side > 0 else "below"
    return f"Five-second close crossed {direction} EMA {ema_length}"


def ema_exit_reason(position: int, ema_length: int) -> str:
    direction = "below" if position > 0 else "above"
    return f"Five-second close {direction} EMA {ema_length}"


ENTRY_REASONS = {side: entry_reason(side, EMA_PERIOD) for side in (1, -1)}
EMA_EXIT = ema_exit_reason(1, EMA_PERIOD)
SHORT_EMA_EXIT = ema_exit_reason(-1, EMA_PERIOD)


def target_exit_reason(points: float) -> str:
    return f"Position reached +{points:g} points intrabar"


TARGET_EXIT = target_exit_reason(TAKE_PROFIT)


def profit_exit(position: int, entry: float | None, realized: float, price: float, take_profit: float) -> str | None:
    if not position or entry is None:
        return None
    direction = 1 if position > 0 else -1
    move = round(direction * (price - entry), 8)
    if round(realized + move, 8) >= DAILY_GOAL:
        return GOAL_EXIT
    if move >= take_profit:
        return target_exit_reason(take_profit)
    return None


@dataclass
class Session:
    day: date
    ema: float
    previous_close: float
    position: int = 0
    entry: float | None = None
    realized: float = 0.0
    halted: bool = False
    take_profit: float = TAKE_PROFIT
    entries: int = 0
    ema_length: int = EMA_PERIOD

    def observe_close(self, close: float) -> int:
        previous_ema = self.ema
        self.ema += 2 / (self.ema_length + 1) * (close - self.ema)
        previous_close, self.previous_close = self.previous_close, close
        if previous_close <= previous_ema and close > self.ema:
            return 1
        if previous_close >= previous_ema and close < self.ema:
            return -1
        return 0

    def fill(self, side: int, price: float) -> None:
        if not self.position:
            self.position, self.entry = side, price
            self.entries += 1
        elif self.position == -side and self.entry is not None:
            self.realized = round(self.realized + self.position * (price - self.entry), 8)
            self.position, self.entry = 0, None
        else:
            raise ValueError("Expected one NIFTY paper position at a time")

    @property
    def can_enter(self) -> bool:
        return not self.halted and self.entries < MAX_TRADES_PER_DAY and self.realized < DAILY_GOAL

    def decision(self, close: float, crossover: int, *, final_bar: bool) -> tuple[str | None, int]:
        if self.halted or (not self.position and self.realized >= DAILY_GOAL):
            self.halted = True
            return (GOAL_EXIT if self.position else None), 0
        if final_bar:
            return (SESSION_EXIT if self.position else None), 0
        if self.position:
            if self.position * (close - self.ema) < 0:
                return ema_exit_reason(self.position, self.ema_length), crossover
            return None, 0
        return None, crossover

    def replay_profit_exit(self, candle: Candle) -> tuple[str, float, datetime] | None:
        if not self.position or self.entry is None:
            return None
        if reason := profit_exit(self.position, self.entry, self.realized, candle.open, self.take_profit):
            return reason, candle.open, candle.start
        remaining = round(DAILY_GOAL - self.realized, 8)
        target = round(self.entry + self.position * min(self.take_profit, remaining), 8)
        favorable = candle.high if self.position > 0 else candle.low
        if self.position * (favorable - target) >= 0:
            reason = GOAL_EXIT if remaining <= self.take_profit else target_exit_reason(self.take_profit)
            return reason, target, candle.start + BAR_LENGTH
        return None


@dataclass(frozen=True)
class EntrySignal:
    side: int
    closed_at: datetime

    @property
    def deadline(self) -> datetime:
        return self.closed_at + BAR_LENGTH


def _regular(at: datetime) -> bool:
    return MARKET_OPEN <= at.astimezone(IST).time() < SESSION_END


def _candles_by_day(candles: list[Candle]) -> dict[date, list[Candle]]:
    dated: dict[date, dict[datetime, Candle]] = {}
    for candle in sorted(candles, key=lambda item: item.start):
        if _regular(candle.start):
            dated.setdefault(candle.start.astimezone(IST).date(), {})[candle.start] = candle
    return {day: list(bars.values()) for day, bars in dated.items()}


def _new_session(day: date, previous: list[Candle], take_profit: float, ema_length: int) -> Session:
    if len(previous) < ema_length:
        raise OrderError(f"At least {ema_length} five-second bars from the previous session are required.")
    session = Session(day, previous[0].close, previous[0].close, take_profit=take_profit, ema_length=ema_length)
    for candle in previous[1:]:
        session.observe_close(candle.close)
    return session


class NiftyEma200Tp28(Strategy):
    class Params(Strategy.Params):
        take_profit_points: TakeProfitPoints = TAKE_PROFIT
        ema_length: EmaLength = EMA_PERIOD

    name = "nifty_ema200_tp28"
    description = "Trade both directions on confirmed NIFTY 50 five-second EMA crossovers."
    tags = ("Intraday", "Crossover", "Paper")
    timeframes = ("5s",)
    default_timeframe = "5s"
    clock_interval = 0.25
    paper_only = True
    advance_after_terminal_order = True
    primary_symbol_only = True
    capital_sizing = False
    backtest_option_symbol = NIFTY_SPOT
    backtest_option_note = (
        "Selects the nearest-expiry CE and PE 200 points ITM at 09:16 IST. "
        "Each option uses its own completed five-second premium candles."
    )
    backtest_without_broker = True
    backtest_fixed_size_only = True
    backtest_note = "EMA signals use five-second closes. Profit exits use intrabar price touches."

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if symbol != NIFTY_SPOT:
            raise ValueError("This strategy uses NSE:NIFTY50-INDEX on a paper account.")

    @classmethod
    def check_backtest_symbol(cls, symbol: str) -> None:
        fyers_history_symbol(symbol)

    @classmethod
    def fixed_quantity_for_timeframe(cls, timeframe: str) -> int:
        return 1

    @classmethod
    def fixed_backtest_quantity_for_timeframe(cls, timeframe: str) -> None:
        return None

    @classmethod
    def rules(cls, params: "NiftyEma200Tp28.Params") -> list[dict]:
        return [
            {"kind": "entry_long", "title": f"Cross above EMA {params.ema_length}",
             "conditions": ["Starting at 09:16 IST, a completed five-second candle closes above EMA 200 after closing at or below it."]},
            {"kind": "entry_short", "title": f"Cross below EMA {params.ema_length}",
             "conditions": ["Starting at 09:16 IST, a completed five-second candle closes below EMA 200 after closing at or above it."]},
            {"kind": "exit", "title": "Profit and EMA exits",
             "conditions": [f"Take profit intrabar at +{params.take_profit_points:g} points. Close on an EMA signal only after a five-second close.",
                            "On an opposite crossover, close the current position first, then enter in the new direction.",
                            "After a take-profit, wait for a fresh crossover. Flatten at the final session close."]},
            {"kind": "risk", "title": "Daily limits",
             "conditions": ["Stop for the session and flatten as soon as realized plus open P&L reaches +100 points.",
                            f"Open at most {MAX_TRADES_PER_DAY} trades per day. A reversal counts as a new entry.",
                            f"Use the previous regular session's five-second candles to warm up EMA {params.ema_length}."]},
        ]

    async def on_start(self) -> None:
        now = utcnow().astimezone(IST)
        self._session: Session | None = None
        self._last_tick: datetime | None = None
        self._processed: datetime | None = None
        self._capture_from = datetime.fromtimestamp(
            (int(now.timestamp()) // self.bar_seconds + 1) * self.bar_seconds, IST,
        )
        self._seen_fills: set[str] = set()
        self._carry = False
        self._exit_pending: str | None = None
        self._entry_pending: EntrySignal | None = None
        self._last_exit_at: datetime | None = None
        self._square_off_at: datetime | None = None
        await self._load_session(now)

    async def _load_session(self, before: datetime) -> None:
        day = before.astimezone(IST).date()
        self._entry_pending = self._exit_pending = None
        history = _candles_by_day(await self.ctx.five_second_history(day - WARMUP_DAYS, day))
        previous = max((d for d in history if d < day), default=None)
        session = _new_session(day, history.get(previous, []), self.params.take_profit_points, self.params.ema_length)
        for candle in history.get(day, []):
            if candle.start + BAR_LENGTH <= before:
                session.observe_close(candle.close)
                self._processed = candle.start
        self._seen_fills.clear()
        for order_id, symbol, side, quantity, price in await self.ctx.session_order_fills(day):
            if symbol != self.ctx.symbol:
                continue
            if quantity != 1 or price is None or not isfinite(price):
                raise OrderError("NIFTY paper fill history could not be reconciled")
            session.fill(1 if side == Side.BUY else -1, price)
            self._seen_fills.add(order_id)
        self._carry = self.ctx.position != session.position
        session.halted = self.ctx.strategy_state.get(HALT_DAY) == day.isoformat()
        self._session = session

    def on_session_order_fill(self, order: Order) -> None:
        session = self._session
        if (session is None or order.symbol != self.ctx.symbol or order.id in self._seen_fills
                or order.created_at.astimezone(IST).date() != session.day
                or order.filled_quantity != 1 or order.filled_price is None):
            return
        self._seen_fills.add(order.id)
        if not self._carry:
            if not session.position:
                self._last_exit_at = None
            session.fill(1 if order.side == Side.BUY else -1, float(order.filled_price))
            if not session.position:
                self._exit_pending = None

    async def on_tick(self, tick: Tick) -> None:
        if (tick.symbol != self.ctx.symbol or tick.at < self._capture_from or not _regular(tick.at)
                or not isfinite(tick.price) or tick.price <= 0
                or (self._last_tick is not None and tick.at < self._last_tick)):
            return
        self._last_tick = tick.at
        await super().on_tick(tick)
        if self.ctx.order_pending:
            return
        session = self._session
        if session.day != tick.at.astimezone(IST).date():
            return
        if self._carry or session.position != self.ctx.position:
            if self.ctx.position and self._exit_pending:
                await self._submit_exit(tick.at)
            return
        if self.ctx.position:
            if self._exit_pending is None and tick.at.astimezone(IST).time() >= TRADE_START:
                self._exit_pending = profit_exit(session.position, session.entry, session.realized, tick.price,
                                                 session.take_profit)
                if self._exit_pending == GOAL_EXIT:
                    await self._halt()
            if self._exit_pending:
                await self._submit_exit(tick.at)
        if self.ctx.position or self.ctx.order_pending or session.position:
            return
        self._exit_pending = None
        signal, self._entry_pending = self._entry_pending, None
        if session.realized >= DAILY_GOAL:
            await self._halt()
        if signal and signal.closed_at <= tick.at < signal.deadline and session.can_enter:
            submit = self.ctx.buy if signal.side > 0 else self.ctx.sell
            await submit(reason=entry_reason(signal.side, session.ema_length), submit_before=signal.deadline)

    async def _submit_exit(self, at: datetime) -> None:
        boundary = at.replace(second=at.second // 5 * 5, microsecond=0)
        if self._last_exit_at != boundary:
            self._last_exit_at = boundary
            await self.ctx.exit(reason=self._exit_pending)

    async def on_clock(self, now: datetime) -> None:
        if bar := self._bars.close_due(now):
            await self.on_bar(bar)
        local = now.astimezone(IST)
        end = datetime.combine(local.date(), SESSION_END, IST)
        if not end <= local < end + 3 * BAR_LENGTH or not self.ctx.position or self.ctx.order_pending:
            return
        boundary = end + ((local - end) // BAR_LENGTH) * BAR_LENGTH
        if self._square_off_at != boundary:
            self._square_off_at = boundary
            await self.ctx.exit(reason=self._exit_pending or SESSION_EXIT)

    async def on_bar(self, bar: Bar) -> None:
        if not _regular(bar.start) or (self._processed is not None and bar.start <= self._processed):
            return
        day = bar.start.astimezone(IST).date()
        if self._session is None or day != self._session.day:
            await self._load_session(bar.start)
        session = self._session
        self._processed = bar.start
        crossover = session.observe_close(bar.close)
        closed_at = bar.start + BAR_LENGTH
        if closed_at.astimezone(IST).time() < TRADE_START:
            return
        if self.ctx.order_pending:
            return
        if self._carry or session.position != self.ctx.position:
            if self.ctx.position:
                self._carry = True
                self._exit_pending = "Flatten unmatched NIFTY paper position at the five-second close"
                await self._halt()
            return
        if self._exit_pending:
            return
        final = closed_at.astimezone(IST).time() >= SESSION_END
        if final:
            self._square_off_at = closed_at
        reason, side = session.decision(bar.close, crossover, final_bar=final)
        if session.halted:
            await self._halt()
        self._exit_pending = reason
        self._entry_pending = EntrySignal(side, closed_at) if side else None
        if final and reason:
            await self.ctx.exit(reason=reason)

    async def _halt(self) -> None:
        session = self._session
        session.halted = True
        self._entry_pending = None
        day = session.day.isoformat()
        if self.ctx.strategy_state.get(HALT_DAY) != day:
            await self.ctx.save_strategy_state(self.ctx.strategy_state | {HALT_DAY: day})

    @staticmethod
    async def replay_backtest_spot(
        broker: Broker | None, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
        capital: float, size_pct: float, fixed_quantity: int,
    ) -> Run:
        dep.check_timeframe(timeframe)
        now = datetime.now(IST)
        sessions, sources = await _load_seconds(broker, symbol, start, end, now)
        candles = [c for bars in sessions.values() for c in bars]
        return await asyncio.to_thread(
            _replay, dep, symbol, start, end, capital, size_pct, fixed_quantity, candles, now, sources,
        )

    @staticmethod
    async def replay_backtest_weekly_options(
        broker: Broker | None, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
        capital: float, size_pct: float, expiry: date | None, lots: int,
    ) -> Run:
        from app.strategies.nifty_ema200_options import replay_ema200_options

        dep.check_timeframe(timeframe)
        return await replay_ema200_options(broker, dep, symbol, start, end, capital, size_pct, expiry, lots)


async def _load_seconds(
    broker: Broker | None, symbol: str, start: date, end: date, now: datetime,
) -> tuple[dict[date, list[Candle]], dict[date, str]]:
    history_symbol = fyers_history_symbol(symbol)
    first = start - WARMUP_DAYS
    try:
        sessions, sources = await asyncio.to_thread(archived_instrument_sessions, history_symbol, first, end)
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read saved history for {symbol}: {exc}") from exc
    recent = max(first, now.date() - timedelta(days=29))
    if broker is not None and recent <= end:
        try:
            async with asyncio.timeout(15):
                seconds = await broker.get_backtest_execution_history(history_symbol, recent, end)
        except (OrderError, OSError, TimeoutError) as exc:
            if not any(start <= day <= end for day in sessions):
                raise BacktestError(f"Could not load five-second FYERS history for {symbol}: {exc}") from exc
            seconds = []
        for day, bars in _candles_by_day(unique_candles(seconds)).items():
            saved_count = len(sessions.get(day, ()))
            if len(bars) > saved_count or (len(bars) == saved_count and sources.get(day) == "saved Breeze"):
                sessions[day], sources[day] = bars, "connected FYERS"
    return sessions, sources


def _replay(
    dep: Deployment, symbol: str, start: date, end: date, capital: float, size_pct: float, fixed_quantity: int,
    candles: list[Candle], now: datetime, sources: dict[date, str],
) -> Run:
    history = _candles_by_day([c for c in candles if c.start + BAR_LENGTH <= now])
    dates = list(history)
    requested = [day for day in dates if start <= day <= end]
    if not requested:
        raise BacktestError(f"No five-second history for {symbol} in this range. Choose dates in the archive or connect FYERS.")
    previous = dict(zip(dates[1:], dates))
    ema_length = dep.params.ema_length
    ready = [day for day in requested if day in previous and len(history[previous[day]]) >= ema_length]
    if not ready:
        raise BacktestError(f"No session for {symbol} has the {ema_length} previous-session five-second candles required by EMA {ema_length}.")
    sim = Simulation(dep, symbol, "5s", [], capital, size_pct, fixed_quantity=fixed_quantity, enforce_order_cap=False)
    closes = []
    count = 0
    take_profit = dep.params.take_profit_points
    for day in ready:
        bars = history[day]
        session = _new_session(day, history[previous[day]], take_profit, ema_length)
        reason, entry = None, None
        exit_on_close = False
        for candle in bars:
            if reason and session.position:
                sim.request_at(-sim.position, candle.open, candle.start, reason)
                session.fill(-session.position, candle.open)
            if entry and candle.start == entry.closed_at and session.can_enter:
                sim.request_at(entry.side * fixed_quantity, candle.open, candle.start, entry_reason(entry.side, ema_length))
                if sim.position:
                    session.fill(entry.side, candle.open)
            if profit := session.replay_profit_exit(candle):
                profit_reason, price, at = profit
                sim.mark(price, at)
                sim.request_at(-sim.position, price, at, profit_reason)
                session.fill(-session.position, price)
                session.halted = profit_reason == GOAL_EXIT or session.realized >= DAILY_GOAL
            closed_at = candle.start + BAR_LENGTH
            sim.mark(candle.close, closed_at)
            crossover = session.observe_close(candle.close)
            if closed_at.astimezone(IST).time() < TRADE_START:
                continue
            exit_on_close = closed_at.astimezone(IST).time() >= SESSION_END
            reason, side = session.decision(candle.close, crossover, final_bar=exit_on_close)
            entry = EntrySignal(side, closed_at) if side else None
        last = bars[-1]
        if sim.position:
            at = last.start + BAR_LENGTH
            sim.request_at(-sim.position, last.close, at, reason if exit_on_close and reason else SESSION_EXIT)
        closes.append((last.start + BAR_LENGTH, last.close))
        count += len(bars)
    return Run(
        dep.key, symbol, "5s", capital, size_pct, start, end, count, history[ready[0]][0].start,
        closes[-1][0], sim.blocked, sim.trades, closes, fixed_quantity,
        assumptions=(
            f"Source coverage: {', '.join(f'{n} {source}' for source, n in Counter(sources[day] for day in ready).items())} "
            f"sessions from {ready[0]} to {ready[-1]}. Dates without candles are skipped.",
            *((f"Skipped {len(requested) - len(ready)} sessions with insufficient previous-session warmup.",)
              if len(ready) < len(requested) else ()),
            "EMA entries, EMA exits and reversals are evaluated after a completed five-second candle.",
            PROFIT_EXIT_ASSUMPTION,
            f"Candles before 09:16 IST update EMA {ema_length}. Only crossovers confirmed at or after 09:16 can open a trade.",
            "Entries use the following five-second open when available. EMA exits use the next observed open or the last close of the session.",
            f"At most {MAX_TRADES_PER_DAY} entries per IST session. The final trade uses the normal exit rules.",
            f"{fixed_quantity} units per trade. The +{take_profit:g} trade target and +100 daily goal use the instrument’s price points per unit.",
            "Historical fills omit spreads, slippage and costs.",
        ),
        take_profit_points=take_profit,
        ema_length=ema_length,
    )
