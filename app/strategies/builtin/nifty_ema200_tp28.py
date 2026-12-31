"""Close-confirmed NIFTY 50 EMA strategy with long-only paper execution."""

import asyncio
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import isfinite

from app.brokers.base import Broker, Candle, OrderError
from app.core.db import utcnow
from app.orders.schemas import Order, Side
from app.strategies.backtest import IST, BacktestCoverageError, BacktestError, Run, Simulation, _aggregate
from app.strategies.base import MARKET_OPEN, TIMEFRAMES, Bar, Strategy, Tick
from app.strategies.deployment import DailyProfitPoints, DailyTradeCap, Deployment, EmaLength, TakeProfitPoints
from app.strategies.nifty_spot_seconds import fyers_history_symbol, has_volume, load_instrument_seconds
from app.strategies.opening_option_pairs import NIFTY_SPOT

BAR_LENGTH = timedelta(seconds=5)
EMA_TIMEFRAMES = ("5s", "10s", "30s", "1m", "5m")
BAR_LABELS = {
    5: "Five-second", 10: "Ten-second", 30: "Thirty-second", 60: "One-minute", 300: "Five-minute",
    600: "Ten-minute", 900: "Fifteen-minute", 1800: "Thirty-minute", 3600: "One-hour",
}
TRADE_START = time(9, 16)
SESSION_END = time(15, 30)
WARMUP_DAYS = timedelta(days=10)
EMA_PERIOD = 200
TAKE_PROFIT = 28
DAILY_GOAL = 100
MAX_TRADES_PER_DAY = 50
SESSION_EXIT = "Regular session close"
HALT_DAY = "ema200_tp28_halt_day"
PROFIT_FILL_ASSUMPTION = (
    "Fills use the first applicable target level, or the recorded open if it gaps past a target. "
    "Touches after the open are timestamped at the candle close because the exact tick time is unavailable."
)
PROFIT_EXIT_ASSUMPTION = (
    "Intrabar profit exits use the five-second high for longs and low for shorts. " + PROFIT_FILL_ASSUMPTION
)
LONG_PROFIT_EXIT_ASSUMPTION = "Intrabar profit exits use the five-second high. " + PROFIT_FILL_ASSUMPTION
VWAP_ASSUMPTION = (
    "Session VWAP resets at 09:15 IST and uses each completed signal candle's typical price "
    "(the average of high, low and close) weighted by volume."
)


def entry_reason(side: int, ema_length: int, seconds: int = 5, *, vwap: bool = False) -> str:
    direction = "above" if side > 0 else "below"
    reference = "VWAP" if vwap else f"EMA {ema_length}"
    return f"{BAR_LABELS[seconds]} close crossed {direction} {reference}"


def reference_exit_reason(position: int, ema_length: int, seconds: int = 5, *, vwap: bool = False) -> str:
    direction = "below" if position > 0 else "above"
    reference = "VWAP" if vwap else f"EMA {ema_length}"
    return f"{BAR_LABELS[seconds]} close {direction} {reference}"


ENTRY_REASONS = {side: entry_reason(side, EMA_PERIOD) for side in (1, -1)}
EMA_EXIT = reference_exit_reason(1, EMA_PERIOD)
SHORT_EMA_EXIT = reference_exit_reason(-1, EMA_PERIOD)


def target_exit_reason(points: float) -> str:
    return f"Position reached +{points:g} points intrabar"


TARGET_EXIT = target_exit_reason(TAKE_PROFIT)


@dataclass(frozen=True)
class DailyLimits:
    profit_points: float = DAILY_GOAL
    trade_cap: int = MAX_TRADES_PER_DAY

    def goal_reached(self, points: float) -> bool:
        return self.profit_points > 0 and round(points, 8) >= self.profit_points

    def allows_entry(self, entries: int) -> bool:
        return self.trade_cap == 0 or entries < self.trade_cap

    @property
    def goal_exit(self) -> str:
        if self.profit_points == 0:
            return "Close the position after the daily profit stop"
        return f"Daily running profit reached +{self.profit_points:g} points intrabar"

    def goal_rule(self, paired: bool = False) -> str:
        if self.profit_points == 0:
            return "The daily profit target is off."
        scope = " across CE and PE" if paired else ""
        return f"Flatten and stop for the day when realized plus open profit{scope} reaches +{self.profit_points:g} points."

    def cap_rule(self, paired: bool = False, *, long_only: bool = False) -> str:
        if self.trade_cap == 0:
            return "The daily entry cap is off."
        scope = " across CE and PE" if paired else ""
        reversal = "" if long_only else "A reversal counts as a new entry. "
        return (f"Open at most {self.trade_cap} trades per IST session{scope}. "
                f"{reversal}The final trade uses the normal exit rules.")


GOAL_EXIT = DailyLimits().goal_exit


def profit_exit(position: int, entry: float | None, realized: float, price: float, take_profit: float,
                limits: DailyLimits) -> str | None:
    if not position or entry is None:
        return None
    direction = 1 if position > 0 else -1
    move = round(direction * (price - entry), 8)
    if limits.goal_reached(realized + move):
        return limits.goal_exit
    if move >= take_profit:
        return target_exit_reason(take_profit)
    return None


@dataclass
class SessionVwap:
    price_volume: float = 0.0
    volume: float = 0.0

    @property
    def value(self) -> float | None:
        return self.price_volume / self.volume if self.volume else None

    def update(self, candle: Candle) -> None:
        if isfinite(candle.volume) and candle.volume > 0:
            typical_price = (candle.high + candle.low + candle.close) / 3
            self.price_volume += typical_price * candle.volume
            self.volume += candle.volume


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
    limits: DailyLimits = DailyLimits()
    bar_seconds: int = 5
    vwap: SessionVwap | None = None

    def observe_close(self, close: float) -> int:
        previous_ema = self.ema
        self.ema += 2 / (self.ema_length + 1) * (close - self.ema)
        return self._crossover(close, previous_ema, self.ema)

    def observe_candle(self, candle: Candle) -> int:
        if self.vwap is None:
            return self.observe_close(candle.close)
        previous_vwap = self.vwap.value
        self.vwap.update(candle)
        return self._crossover(candle.close, previous_vwap, self.vwap.value)

    def _crossover(self, close: float, previous: float | None, current: float | None) -> int:
        previous_close, self.previous_close = self.previous_close, close
        if previous is None or current is None:
            return 0
        if previous_close <= previous and close > current:
            return 1
        if previous_close >= previous and close < current:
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
        return not self.halted and self.limits.allows_entry(self.entries) and not self.limits.goal_reached(self.realized)

    def decision(self, close: float, crossover: int, *, final_bar: bool, long_only: bool = False) -> tuple[str | None, int]:
        if self.halted or (not self.position and self.limits.goal_reached(self.realized)):
            self.halted = True
            return (self.limits.goal_exit if self.position else None), 0
        if final_bar:
            return (SESSION_EXIT if self.position else None), 0
        if long_only and crossover < 0:
            crossover = 0
        if self.position:
            reference = self.ema if self.vwap is None else self.vwap.value
            if reference is not None and self.position * (close - reference) < 0:
                return reference_exit_reason(self.position, self.ema_length, self.bar_seconds,
                                             vwap=self.vwap is not None), crossover
            return None, 0
        return None, crossover

    def replay_profit_exit(self, candle: Candle) -> tuple[str, float, datetime] | None:
        if not self.position or self.entry is None:
            return None
        if reason := profit_exit(self.position, self.entry, self.realized, candle.open, self.take_profit, self.limits):
            return reason, candle.open, candle.start
        remaining = round(self.limits.profit_points - self.realized, 8)
        goal_first = self.limits.profit_points > 0 and remaining <= self.take_profit
        target = round(self.entry + self.position * (remaining if goal_first else self.take_profit), 8)
        favorable = candle.high if self.position > 0 else candle.low
        if self.position * (favorable - target) >= 0:
            reason = self.limits.goal_exit if goal_first else target_exit_reason(self.take_profit)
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


def signal_bars(
    history: dict[date, list[Candle]], seconds: int, before: datetime, *, source_seconds: int = 5,
) -> dict[date, list[Candle]]:
    """Build completed candles, anchoring the longer tester intervals at the session open."""
    length = timedelta(seconds=seconds)
    signals = {}
    for day, bars in history.items():
        offset = int(datetime.combine(day, MARKET_OPEN, IST).timestamp()) % seconds if seconds > 300 else 0
        cutoff = min(before, datetime.combine(day, SESSION_END, IST))
        signals[day] = [
            bar for bar in _aggregate(bars, seconds, offset, source_seconds=source_seconds)
            if bar.start + length <= cutoff
        ]
    return signals


def warmup_bars(history: dict[date, list[Candle]], day: date, ema_length: int, seconds: int) -> list[Candle]:
    """Use the previous session for 5s and add earlier sessions as needed for longer intervals."""
    sessions = []
    count = 0
    for prior in sorted((prior for prior, bars in history.items() if prior < day and bars), reverse=True):
        bars = history[prior]
        sessions.append(bars)
        count += len(bars)
        if seconds == 5 or count >= ema_length:
            break
    return [bar for bars in reversed(sessions) for bar in bars]


def warmup_lookback(ema_length: int, seconds: int) -> timedelta:
    if seconds == 5:
        return WARMUP_DAYS
    bars_per_session = 375 * 60 // seconds
    sessions = (ema_length + bars_per_session - 1) // bars_per_session
    return max(WARMUP_DAYS, timedelta(days=2 * sessions + 4))


async def minute_warmup_signals(
    broker: Broker | None, symbol: str, signals: dict[date, list[Candle]], first: date,
    now: datetime, ema_length: int, seconds: int,
) -> dict[date, list[Candle]]:
    """Supply older EMA warmup candles without using minute data for simulated fills."""
    if broker is None or seconds <= 300 or len(warmup_bars(signals, first, ema_length, seconds)) >= ema_length:
        return {}
    try:
        async with asyncio.timeout(15):
            minutes = await broker.get_contract_history(
                fyers_history_symbol(symbol), "1", first - warmup_lookback(ema_length, seconds),
                first - timedelta(days=1),
            )
    except (OrderError, OSError, TimeoutError):
        return {}
    older = {day: bars for day, bars in _candles_by_day(minutes).items() if day < first and not signals.get(day)}
    return signal_bars(older, seconds, now, source_seconds=60)


def capture_start(now: datetime, seconds: int) -> datetime:
    # Keep the next full bar for 5s. Longer EMA intervals only need the live closing price.
    if seconds == 5:
        return datetime.fromtimestamp((int(now.timestamp()) // 5 + 1) * 5, now.tzinfo)
    return now


def _new_session(day: date, previous: list[Candle], params: "NiftyEma200Tp28.Params", seconds: int = 5) -> Session:
    ema_length = params.ema_length
    if len(previous) < ema_length:
        raise OrderError(f"At least {ema_length} {BAR_LABELS[seconds].lower()} bars from prior sessions are required.")
    session = Session(day, previous[0].close, previous[0].close, take_profit=params.take_profit_points,
                      ema_length=ema_length, limits=params.daily_limits, bar_seconds=seconds)
    for candle in previous[1:]:
        session.observe_close(candle.close)
    return session


def replay_session(day: date, previous: list[Candle], dep: Deployment, seconds: int) -> Session:
    if dep.backtest_reference == "vwap":
        return Session(day, 0, 0, take_profit=dep.params.take_profit_points, limits=dep.params.daily_limits,
                       bar_seconds=seconds, vwap=SessionVwap())
    return _new_session(day, previous, dep.params, seconds)


class NiftyEma200Tp28(Strategy):
    class Params(Strategy.Params):
        take_profit_points: TakeProfitPoints = TAKE_PROFIT
        ema_length: EmaLength = EMA_PERIOD
        daily_profit_points: DailyProfitPoints = DAILY_GOAL
        daily_trade_cap: DailyTradeCap = MAX_TRADES_PER_DAY

        @property
        def daily_limits(self) -> DailyLimits:
            return DailyLimits(self.daily_profit_points, self.daily_trade_cap)

    name = "nifty_ema200_tp28"
    description = "Open long positions on confirmed NIFTY 50 EMA crossovers."
    long_only = True
    tags = ("Intraday", "Crossover", "Paper")
    timeframes = EMA_TIMEFRAMES
    default_timeframe = "5s"
    clock_interval = 0.25
    paper_only = True
    advance_after_terminal_order = True
    primary_symbol_only = True
    capital_sizing = False
    backtest_option_symbol = NIFTY_SPOT
    backtest_option_note = (
        "Selects the nearest-expiry CE and PE 200 points ITM at 09:16 IST. "
        "Each option uses its own completed premium candles at the selected timeframe."
    )
    backtest_without_broker = True
    backtest_fixed_size_only = True
    backtest_note = "EMA and VWAP signals use completed candle closes. Profit exits use five-second price ranges."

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
             "conditions": [f"Starting at 09:16 IST, a completed candle closes above EMA {params.ema_length} after closing at or below it."]},
            {"kind": "exit", "title": "Profit and EMA exits",
             "conditions": [f"Take profit intrabar at +{params.take_profit_points:g} points. Exit a long when a completed candle closes below EMA {params.ema_length}.",
                            "After a take-profit, wait for a fresh crossover. Flatten at the final session close."]},
            {"kind": "risk", "title": "Daily limits",
             "conditions": [params.daily_limits.goal_rule(), params.daily_limits.cap_rule(long_only=True),
                            f"Use completed candles from prior regular sessions to warm up EMA {params.ema_length}."]},
        ]

    async def on_start(self) -> None:
        now = utcnow().astimezone(IST)
        self._session: Session | None = None
        self._last_tick: datetime | None = None
        self._processed: datetime | None = None
        self._capture_from = capture_start(now, self.bar_seconds)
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
        lookback = warmup_lookback(self.params.ema_length, self.bar_seconds)
        history = signal_bars(_candles_by_day(await self.ctx.five_second_history(day - lookback, day)),
                              self.bar_seconds, before)
        session = _new_session(day, warmup_bars(history, day, self.params.ema_length, self.bar_seconds),
                               self.params, self.bar_seconds)
        for candle in history.get(day, []):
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
        if (tick.symbol != self.ctx.symbol or not _regular(tick.at)
                or not isfinite(tick.price) or tick.price <= 0
                or (self._last_tick is not None and tick.at < self._last_tick)):
            return
        self._last_tick = tick.at
        if tick.at >= self._capture_from:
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
                                                 session.take_profit, session.limits)
                if self._exit_pending == session.limits.goal_exit:
                    await self._halt()
            if self._exit_pending:
                await self._submit_exit(tick.at)
        if self.ctx.position or self.ctx.order_pending or session.position:
            return
        self._exit_pending = None
        signal, self._entry_pending = self._entry_pending, None
        if session.limits.goal_reached(session.realized):
            await self._halt()
        if signal and signal.side > 0 and signal.closed_at <= tick.at < signal.deadline and session.can_enter:
            await self.ctx.buy(reason=entry_reason(1, session.ema_length, self.bar_seconds), submit_before=signal.deadline)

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
        closed_at = bar.start + timedelta(seconds=bar.seconds)
        if closed_at.astimezone(IST).time() < TRADE_START:
            return
        if self.ctx.order_pending:
            return
        if self._carry or session.position != self.ctx.position:
            if self.ctx.position:
                self._carry = True
                self._exit_pending = "Flatten unmatched NIFTY paper position at the candle close"
                await self._halt()
            return
        if self._exit_pending:
            return
        final = closed_at.astimezone(IST).time() >= SESSION_END
        if final:
            self._square_off_at = closed_at
        reason, side = session.decision(bar.close, crossover, final_bar=final, long_only=True)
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
        dep.check_backtest_timeframe(timeframe)
        now = datetime.now(IST)
        seconds = TIMEFRAMES[timeframe]
        vwap = dep.backtest_reference == "vwap"
        lookback = timedelta(0) if vwap else warmup_lookback(dep.params.ema_length, seconds)
        sessions, sources = await _load_seconds(broker, symbol, start, end, now, lookback=lookback, prefer_volume=vwap)
        older = {}
        if not vwap and seconds > 300 and (first := min((day for day in sessions if day >= start), default=None)):
            older = await minute_warmup_signals(broker, symbol, signal_bars(sessions, seconds, now), first,
                                                now, dep.params.ema_length, seconds)
        candles = [c for bars in sessions.values() for c in bars]
        return await asyncio.to_thread(
            _replay, dep, symbol, start, end, capital, size_pct, fixed_quantity, candles, now, sources,
            timeframe=timeframe, older_signals=older,
        )

    @staticmethod
    async def replay_backtest_weekly_options(
        broker: Broker | None, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
        capital: float, size_pct: float, expiry: date | None, lots: int,
    ) -> Run:
        from app.strategies.nifty_ema200_options import replay_ema200_options

        dep.check_backtest_timeframe(timeframe)
        return await replay_ema200_options(broker, dep, symbol, start, end, capital, size_pct, expiry, lots, timeframe=timeframe)


async def _load_seconds(
    broker: Broker | None, symbol: str, start: date, end: date, now: datetime,
    *, lookback: timedelta = WARMUP_DAYS, prefer_volume: bool = False,
) -> tuple[dict[date, list[Candle]], dict[date, str]]:
    return await load_instrument_seconds(broker, symbol, start, end, now, lookback=lookback, prefer_volume=prefer_volume)


def _replay(
    dep: Deployment, symbol: str, start: date, end: date, capital: float, size_pct: float, fixed_quantity: int,
    candles: list[Candle], now: datetime, sources: dict[date, str], *, timeframe: str = "5s",
    older_signals: dict[date, list[Candle]] | None = None,
) -> Run:
    seconds = TIMEFRAMES[timeframe]
    signal_length = timedelta(seconds=seconds)
    history = _candles_by_day([c for c in candles if c.start + BAR_LENGTH <= now])
    requested = [day for day in history if start <= day <= end]
    if not requested:
        raise BacktestError(f"No five-second history for {symbol} in this range. Choose dates in the archive or connect FYERS.")
    ema_length = dep.params.ema_length
    long_only = dep.strategy.long_only
    vwap = dep.backtest_reference == "vwap"
    reference = "VWAP" if vwap else f"EMA {ema_length}"
    signals = signal_bars(history, seconds, now)
    warmup_history = signals | (older_signals or {})
    warmups = {} if vwap else {day: warmup_bars(warmup_history, day, ema_length, seconds) for day in requested}
    ready = [day for day in requested if signals[day] and
             (has_volume(signals[day]) if vwap else len(warmups[day]) >= ema_length)]
    requirement = "recorded volume for VWAP" if vwap else f"the {ema_length} prior candles required by {reference}"
    if not ready:
        raise BacktestCoverageError(
            f"No session for {symbol} has completed {timeframe} candles and {requirement}."
        )
    sim = Simulation(dep, symbol, timeframe, [], capital, size_pct, fixed_quantity=fixed_quantity, enforce_order_cap=False)
    closes = []
    count = 0
    take_profit = dep.params.take_profit_points
    limits = dep.params.daily_limits
    for day in ready:
        bars = history[day]
        session = replay_session(day, warmups.get(day, []), dep, seconds)
        reason, entry = None, None
        exit_on_close = False
        opens = {bar.start: bar for bar in bars}
        price_closes = {bar.start + BAR_LENGTH: bar for bar in bars}
        signal_closes = {bar.start + signal_length: bar for bar in signals[day]}
        for at in sorted(opens.keys() | price_closes.keys() | signal_closes.keys()):
            if candle := price_closes.get(at):
                if reason is None and (profit := session.replay_profit_exit(candle)):
                    profit_reason, price, filled_at = profit
                    sim.mark(price, filled_at)
                    sim.request_at(-sim.position, price, filled_at, profit_reason)
                    session.fill(-session.position, price)
                    session.halted = profit_reason == limits.goal_exit or limits.goal_reached(session.realized)
                sim.mark(candle.close, at)
            if signal := signal_closes.get(at):
                crossover = session.observe_candle(signal)
                if at.astimezone(IST).time() >= TRADE_START and reason is None:
                    exit_on_close = at.astimezone(IST).time() >= SESSION_END
                    reason, side = session.decision(signal.close, crossover, final_bar=exit_on_close, long_only=long_only)
                    entry = EntrySignal(side, at) if side else None
            if candle := opens.get(at):
                if reason and session.position:
                    sim.request_at(-sim.position, candle.open, at, reason)
                    session.fill(-session.position, candle.open)
                    reason = None
                if entry and entry.closed_at <= at < entry.deadline and session.can_enter:
                    sim.request_at(entry.side * fixed_quantity, candle.open, at,
                                   entry_reason(entry.side, ema_length, seconds, vwap=vwap))
                    if sim.position:
                        session.fill(entry.side, candle.open)
                    entry = None
        last = bars[-1]
        if sim.position:
            at = last.start + BAR_LENGTH
            sim.request_at(-sim.position, last.close, at, reason if exit_on_close and reason else SESSION_EXIT)
        closes.append((last.start + BAR_LENGTH, last.close))
        count += len(bars)
    return Run(
        dep.key, symbol, timeframe, capital, size_pct, start, end, count, history[ready[0]][0].start,
        closes[-1][0], sim.blocked, sim.trades, closes, fixed_quantity,
        assumptions=(
            f"Source coverage: {', '.join(f'{n} {source}' for source, n in Counter(sources[day] for day in ready).items())} "
            f"sessions from {ready[0]} to {ready[-1]}. Dates without candles are skipped.",
            *((f"Skipped {len(requested) - len(ready)} sessions. This replay requires completed {timeframe} candles and {requirement}.",)
              if len(ready) < len(requested) else ()),
            f"{reference} entries and exits are evaluated after a completed {timeframe} candle.",
            *((VWAP_ASSUMPTION,) if vwap else ()),
            LONG_PROFIT_EXIT_ASSUMPTION if long_only else PROFIT_EXIT_ASSUMPTION,
            f"Candles before 09:16 IST update {reference}. Crossovers confirmed at or after 09:16 can open a trade.",
            "Entries use the following five-second open when available. Reference-line exits use the next observed open or the last close of the session.",
            limits.cap_rule(long_only=long_only),
            limits.goal_rule(),
            f"{fixed_quantity} units per trade. TP {take_profit:g} and the daily target use the instrument’s price points per unit.",
            "Historical fills omit spreads, slippage and costs.",
        ),
        take_profit_points=take_profit,
        ema_length=None if vwap else ema_length,
        daily_profit_points=limits.profit_points,
        daily_trade_cap=limits.trade_cap,
        backtest_reference=dep.backtest_reference,
    )
