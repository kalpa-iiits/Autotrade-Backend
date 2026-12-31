"""Backtests (the strategy tester): run a deployment's strategy over past candles from the broker,
the way the runner runs it in signal mode, and report how it would have done. Strategy ports may
provide a candle replay hook when their source platform has materially different bar semantics.

Signals replay historical bars or synthetic ticks. All strategies share market execution from
the next usable five-second open, with a minute-price fallback. Candle-based ports can keep
their own bar grouping and explicitly specify prices observed at an open or resting limits.

A test covers a date range (up to MAX_RANGE_DAYS) and starting capital. Trades are sized from
the capital like TradingView's "% of equity" order size unless the deployment specifies a fixed
backtest quantity. The deployment's order cap applies unless the strategy replay opts out.
"""

import asyncio
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from itertools import chain, pairwise
from zoneinfo import ZoneInfo

from app.brokers import Broker, OrderError
from app.brokers.base import Candle, OptionContract
from app.strategies.backtest_execution import BacktestExecution, adverse_price
from app.strategies.base import TIMEFRAMES, Bar, Tick
from app.strategies.deployment import BacktestReference, Deployment

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_DAYS = 365  # range when none is given: the last year
MAX_RANGE_DAYS = 730
DEFAULT_CAPITAL = 500_000.0
DEFAULT_SIZE_PCT = 100.0
DEPLOYMENT_SIZE = -1  # fixed_quantity default: the deployment's backtest_fixed_quantity (None = % sizing)
CHUNK_DAYS = 55  # 1-minute history per broker request (Kite allows 60, Fyers 100)
ASSUMPTIONS = [
    "Signals replay the strategy's rules from historical candles at its selected timeframe",
    "Entries use the chosen fixed quantity, or the order size % of equity",
    "A position still open at the end is closed on the last available observation",
]
EXECUTION_ASSUMPTIONS = [
    "Market fills use the next usable five-second open or the minute reference price where detail is unavailable.",
    "Market fills include one adverse tick when the broker supplies a tick size. Resting limits retain their modeled limit price.",
    "Historical data omits order-book depth, partial fills, commission and taxes.",
]


class BacktestError(ValueError):
    """The backtest could not run (no history, bad range, the strategy raised, ...)."""


class BacktestCoverageError(BacktestError):
    """The selected timeframe lacks enough recorded candles to run."""


def effective_fixed_quantity(dep: Deployment, timeframe: str, quantity: int | None) -> int | None:
    locked = dep.strategy.fixed_backtest_quantity_for_timeframe(timeframe)
    if locked is not None:
        return locked
    if quantity == DEPLOYMENT_SIZE:
        quantity = dep.backtest_fixed_quantity
    if quantity is None and dep.strategy.backtest_fixed_size_only:
        raise BacktestError("This strategy requires a fixed number of units per trade")
    return quantity


@dataclass
class SimTrade:
    direction: str  # LONG / SHORT
    quantity: int
    entry_at: datetime
    entry_price: float
    entry_reason: str | None
    exit_at: datetime | None = None
    exit_price: float | None = None
    exit_reason: str | None = None
    high: float = 0.0  # best and worst prices while it was open
    low: float = 0.0
    option: OptionContract | None = None
    commission: float = 0.0
    spot_entry_price: float | None = None
    atm_strike: float | None = None

    def __post_init__(self) -> None:
        self.high = self.high or self.entry_price
        self.low = self.low or self.entry_price

    @property
    def long(self) -> bool:
        return self.direction == "LONG"

    @property
    def gross_pnl(self) -> float:
        return (1 if self.long else -1) * (self.exit_price - self.entry_price) * self.quantity

    @property
    def pnl(self) -> float:
        return self.gross_pnl - self.commission

    @property
    def run_up(self) -> float:
        """Most it was ever in profit (maximum favorable excursion)."""
        return max(0.0, ((self.high - self.entry_price) if self.long else (self.entry_price - self.low)) * self.quantity)

    @property
    def drawdown(self) -> float:
        """Most it was ever in loss (maximum adverse excursion), as a positive amount."""
        return max(0.0, ((self.entry_price - self.low) if self.long else (self.high - self.entry_price)) * self.quantity)


class BacktestContext:
    """The StrategyContext a strategy sees during a backtest: same calls, simulated."""

    def __init__(self, sim: "Simulation") -> None:
        self._sim = sim

    @property
    def symbol(self) -> str:
        return self._sim.symbol

    @property
    def position(self) -> int:
        if self._sim._pending_at is not None and self._sim._pending_signal_at == self._sim.now:
            # Orders returned during one strategy callback have historically been
            # synchronous, so a cover and a new entry can share the execution quote.
            pending = sum(
                (self.quantity if delta > 0 else -self.quantity) if size_at_fill else delta
                for delta, _, size_at_fill in self._sim._pending_market
            )
            return self._sim.position + pending
        return self._sim.position

    @property
    def last_price(self) -> float | None:
        return self._sim.last_price

    @property
    def timeframe(self) -> str:
        return self._sim.timeframe

    @property
    def quantity(self) -> int:
        return self._sim.quantity

    @property
    def average_entry_price(self) -> float | None:
        return self._sim._open.entry_price if self._sim._open else None

    @property
    def order_pending(self) -> bool:
        return self._sim._pending_at is not None

    @property
    def tick_size(self) -> float | None:
        """The instrument's minimum price step, or None if the broker doesn't say."""
        return self._sim.tick_size

    def execution_candles(self, minute: Candle) -> tuple[Candle, ...]:
        return self._sim.execution.by_minute.get(minute.start.replace(second=0, microsecond=0), ())

    async def buy(self, quantity: int | None = None, reason: str | None = None) -> None:
        self._sim.request_market(quantity or 1, reason, size_at_fill=not quantity)

    async def sell(self, quantity: int | None = None, reason: str | None = None) -> None:
        self._sim.request_market(-(quantity or 1), reason, size_at_fill=not quantity)

    async def exit(self, reason: str | None = None) -> None:
        if self.position:
            self._sim.request_market(-self.position, reason)

    # Historical order intents. An observed price has already been selected by the caller.
    async def buy_at(self, price: float, at: datetime, reason: str | None = None,
                     quantity: int | None = None, *, observed: bool = False, limit: bool = False,
                     strict: bool = False) -> None:
        self._sim.request_replay(
            quantity or 1, price, at, reason, observed=observed, limit=limit, strict=strict,
            size_at_fill=not quantity,
        )

    async def sell_at(self, price: float, at: datetime, reason: str | None = None,
                      quantity: int | None = None, *, observed: bool = False, limit: bool = False,
                      strict: bool = False) -> None:
        self._sim.request_replay(
            -(quantity or 1), price, at, reason, observed=observed, limit=limit, strict=strict,
            size_at_fill=not quantity,
        )

    async def exit_at(self, price: float, at: datetime, reason: str | None = None, *,
                      observed: bool = False, limit: bool = False, strict: bool = False) -> None:
        if self.position:
            self._sim.request_replay(-self.position, price, at, reason, observed=observed, limit=limit,
                                     strict=strict)

    def fill_at(self, delta: int, price: float, at: datetime, reason: str) -> None:
        """Apply a fill already resolved by a strategy-specific broker emulator."""
        self._sim.request_at(delta, price, at, reason)

    def mark(self, price: float, at: datetime) -> None:
        self._sim.mark(price, at)

    async def history(self, resolution: str = "D", days: int = 30) -> list:
        """Daily candles before the simulated day (never the day itself: its high and low
        are still in the future)."""
        if resolution != "D":
            raise OrderError("Backtests provide daily history only")
        today = self._sim.now.astimezone(IST).date()
        since = today - timedelta(days=days)
        return [c for c in self._sim.daily if since <= c.start.astimezone(IST).date() < today]

    def log(self, message: str) -> None:
        pass


@dataclass
class Simulation:
    deployment: Deployment
    symbol: str
    timeframe: str
    daily: list[Candle]
    capital: float = DEFAULT_CAPITAL
    size_pct: float = DEFAULT_SIZE_PCT
    tick_size: float | None = None
    fixed_quantity: int | None = DEPLOYMENT_SIZE  # units per entry; None sizes from `size_pct` of equity
    enforce_order_cap: bool = field(default=True, kw_only=True)
    position: int = 0
    last_price: float | None = None
    now: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    trades: list[SimTrade] = field(default_factory=list)
    blocked: int = 0
    _open: SimTrade | None = None
    _orders_day: date | None = None
    _orders_count: int = 0
    execution: BacktestExecution = field(default_factory=lambda: BacktestExecution([], ()), init=False)
    _replay_window: tuple[Candle, datetime] | None = None
    _last_replay_fill: tuple[tuple[datetime, float, bool, bool, bool], datetime, float] | None = None
    _last_execution_at: datetime | None = None
    _pending_market: list[tuple[int, str | None, bool]] = field(default_factory=list)
    _pending_at: datetime | None = None
    _pending_price: float = 0.0
    _pending_signal_at: datetime | None = None

    def __post_init__(self) -> None:
        self.max_orders_per_day = self.deployment.settings()["max_orders_per_day"]
        self.realized = 0.0
        self.fixed_quantity = effective_fixed_quantity(self.deployment, self.timeframe, self.fixed_quantity)

    @property
    def quantity(self) -> int:
        """The fixed quantity, or units `size_pct` of the current equity buys at the last price
        (what buy() and sell() use)."""
        if self.fixed_quantity is not None:
            return self.fixed_quantity
        if not self.last_price:
            return 0
        return max(0, int((self.capital + self.realized) * self.size_pct / 100 // self.last_price))

    # ---------- orders ----------

    def request(self, delta: int, reason: str | None) -> None:
        """Buy (delta > 0) or sell (< 0) at the last price. Exits always go through; new
        exposure needs the equity to pay for it and must stay within orders per day."""
        if self.last_price is None:
            return
        if delta == 0:  # buy() / sell() when the equity can't pay for a single unit
            self.blocked += 1
            return
        new = self.position + delta
        reduces_only = abs(new) < abs(self.position) and new * self.position >= 0
        day = self.now.astimezone(IST).date()
        if day != self._orders_day:
            self._orders_day, self._orders_count = day, 0
        if not reduces_only and (abs(new) > max(self.quantity, abs(self.position))
                                 or (self.enforce_order_cap and self._orders_count >= self.max_orders_per_day)):
            self.blocked += 1
            return
        self._orders_count += 1
        self._fill(delta, self.last_price, reason)

    def request_at(self, delta: int, price: float, at: datetime, reason: str | None, *,
                   size_at_fill: bool = False) -> None:
        """Apply a risk-checked order at an already resolved execution price and time."""
        old_now, old_price = self.now, self.last_price
        self.now, self.last_price = at, price
        try:
            if size_at_fill:
                delta = self.quantity if delta > 0 else -self.quantity
            self.request(delta, reason)
        finally:
            self.now, self.last_price = old_now, old_price

    def request_market(self, delta: int, reason: str | None, *, size_at_fill: bool = False) -> None:
        if self.last_price is None:
            return
        if self._pending_at is not None:
            # A strategy can submit both legs of a reversal on one tick. Later ticks
            # must not repeatedly submit the same transition while it is in flight.
            if self.now == self._pending_signal_at:
                self._pending_market.append((delta, reason, size_at_fill))
            return
        minute = self.now.replace(second=0, microsecond=0)
        quote = self.execution.next_open(self.now) if minute in self.execution.by_minute else None
        if quote is None:
            self.request_at(delta, adverse_price(self.last_price, delta > 0, self.tick_size),
                            self.now, reason, size_at_fill=size_at_fill)
            return
        self._pending_at, self._pending_price = quote.start, quote.open
        self._pending_signal_at = self.now
        self._pending_market.append((delta, reason, size_at_fill))

    def request_replay(self, delta: int, price: float, at: datetime, reason: str | None, *,
                       observed: bool, limit: bool, strict: bool = False, size_at_fill: bool = False) -> None:
        buying = delta > 0
        key = (at, price, buying, limit, strict)
        if self._last_execution_at is not None:
            at = max(at, self._last_execution_at)
        if self._replay_window is not None and not observed:
            candle, end = self._replay_window
            last = self._last_replay_fill
            if last is not None and last[0] == key:
                _, at, price = last
            else:
                if limit:
                    quote = self.execution.first_touch(price, at, end, rising=not buying)
                elif not strict and at == candle.start and price == candle.open:
                    samples = self.execution.by_minute.get(at.replace(second=0, microsecond=0), ())
                    quote = samples[0] if samples else None
                elif at < end:
                    touch = self.execution.first_touch(price, at, end, rising=buying, strict=strict)
                    quote = self.execution.next_open(touch.start) if touch else None
                else:
                    quote = self.execution.next_open(at, include_at=True)
                if quote is not None:
                    at = quote.start
                    if not limit:
                        price = quote.open
                self._last_replay_fill = (key, at, price)
        fill = price if limit else adverse_price(price, buying, self.tick_size)
        self.request_at(delta, fill, at, reason, size_at_fill=size_at_fill)

    def _apply_pending_market(self, at: datetime) -> None:
        if self._pending_at is None or self._pending_at > at:
            return
        fill_at, price = self._pending_at, self._pending_price
        pending, self._pending_market = self._pending_market, []
        self._pending_at = None
        for delta, reason, size_at_fill in pending:
            self.request_at(delta, adverse_price(price, delta > 0, self.tick_size),
                            fill_at, reason, size_at_fill=size_at_fill)

    def mark(self, price: float, at: datetime) -> None:
        self.now, self.last_price = at, price
        if self._open:
            self._open.high = max(self._open.high, price)
            self._open.low = min(self._open.low, price)

    def _fill(self, delta: int, price: float, reason: str | None) -> None:
        self._last_execution_at = self.now
        pos = self.position
        if pos and (pos > 0) != (delta > 0):  # closes some or all of the open trade
            closing = min(abs(delta), abs(pos))
            t = self._open
            if closing < t.quantity:
                self.trades.append(SimTrade(t.direction, closing, t.entry_at, t.entry_price, t.entry_reason,
                                            self.now, price, reason, t.high, t.low))
                t.quantity -= closing
            else:
                t.exit_at, t.exit_price, t.exit_reason = self.now, price, reason
                self.trades.append(t)
                self._open = None
            self.trades[-1].commission = 2 * closing * self.deployment.strategy.backtest_commission_per_unit
            self.realized += self.trades[-1].pnl
        self.position += delta
        if self.position and self._open is None:
            self._open = SimTrade("LONG" if self.position > 0 else "SHORT", abs(self.position),
                                  self.now, price, reason)
        elif self.position and abs(self.position) > self._open.quantity:  # added to it
            t, added = self._open, abs(self.position) - self._open.quantity
            t.entry_price = (t.entry_price * t.quantity + price * added) / abs(self.position)
            t.quantity = abs(self.position)

    # ---------- replay ----------

    async def run(
        self, candles: list[Candle], execution_candles: tuple[Candle, ...] = (),
        *, warmup: tuple[Candle, ...] = (), end_reason: str = "end of backtest", source_seconds: int = 60,
    ) -> None:
        minutes = _aggregate(candles, 60, source_seconds=source_seconds)
        self.execution = BacktestExecution(minutes, execution_candles)
        dep = self.deployment
        strategy = dep.strategy(dep.params, BacktestContext(self), TIMEFRAMES[self.timeframe])
        try:
            await strategy.on_start()
            for candle in warmup:
                await strategy.on_bar(Bar(
                    self.symbol, candle.start, TIMEFRAMES[self.timeframe],
                    candle.open, candle.high, candle.low, candle.close, 1,
                ))
            candle_replay = getattr(strategy, "on_backtest_candle", None)
            if candle_replay is not None:
                prepare_candles = getattr(strategy, "backtest_candles", None)
                bars = (prepare_candles(candles) if prepare_candles is not None
                        else _aggregate(candles, TIMEFRAMES[self.timeframe], strategy.bar_offset_seconds,
                                        source_seconds=source_seconds))
                for c, next_candle in pairwise(chain(bars, (None,))):
                    end = c.start + timedelta(seconds=TIMEFRAMES[self.timeframe])
                    if next_candle is not None:
                        end = min(end, next_candle.start)
                    self._replay_window = c, end
                    self._last_replay_fill = None
                    self.now, self.last_price = c.start, c.open
                    await candle_replay(c)
                self._replay_window = None
            else:
                for c in candles:
                    for at, price in _ticks(c, source_seconds):
                        self._apply_pending_market(at)
                        self.mark(price, at)
                        await strategy.on_tick(Tick(self.symbol, price, at))
            await strategy.on_stop()
        except Exception as e:
            raise BacktestError(f"{dep.strategy.name} raised {type(e).__name__}: {e}") from e
        if self.position:
            last_candle = candles[-1]
            close_at = last_candle.start + timedelta(seconds=source_seconds - 1)
            if self.now < close_at:
                self.mark(last_candle.close, close_at)
            at = max(self.now, self._last_execution_at or self.now)
            price = adverse_price(self.last_price, self.position < 0, self.tick_size)
            self.request_at(-self.position, price, at, end_reason)


def _ticks(c: Candle, seconds: int = 60) -> list[tuple[datetime, float]]:
    """A historical candle as four ticks inside its interval: a green candle most likely made its
    low before its high, a red one the other way round."""
    first, second = (c.low, c.high) if c.close >= c.open else (c.high, c.low)
    s = c.start
    return [(s, c.open), (s + timedelta(seconds=seconds // 3), first),
            (s + timedelta(seconds=seconds * 2 // 3), second),
            (s + timedelta(seconds=seconds - 1), c.close)]


def _aggregate(candles: list[Candle], seconds: int, offset_seconds: int = 0, *, source_seconds: int = 60) -> list[Candle]:
    """Aggregate chronological source candles into strategy candles aligned to the given offset."""
    if seconds == source_seconds:
        return candles
    out: list[Candle] = []
    bucket: int | None = None
    current: Candle | None = None
    for c in candles:
        next_bucket = (int(c.start.timestamp()) - offset_seconds) // seconds
        if next_bucket != bucket:
            if current is not None:
                out.append(current)
            bucket = next_bucket
            start = datetime.fromtimestamp(next_bucket * seconds + offset_seconds, tz=c.start.tzinfo)
            current = Candle(start, c.open, c.high, c.low, c.close, c.volume)
        else:
            current = Candle(current.start, current.open, max(current.high, c.high),
                             min(current.low, c.low), c.close, current.volume + c.volume)
    if current is not None:
        out.append(current)
    return out


# ---------- report ----------


def _r(v: float | None) -> float | None:
    return round(v, 2) if v is not None else None


def summarize(
    trades: list[SimTrade], capital: float = DEFAULT_CAPITAL, *, realized_drawdown: bool = False,
    gross_only: bool = False,
) -> dict:
    """Performance of these trades, percentages against `capital`."""
    pnls = [t.gross_pnl if gross_only else t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    cum = peak = drawdown = drawdown_pct = run_up = 0.0
    trough = 0.0
    streak = worst_streak = 0
    drawdown_cum = drawdown_year = 0
    for trade, p in zip(trades, pnls):
        if realized_drawdown:
            year = trade.exit_at.astimezone(IST).year
            if year != drawdown_year:
                drawdown_cum = peak = 0.0
                drawdown_year = year
        else:
            # TradingView adds the open trade's adverse excursion to closed-equity drawdown.
            intrabar_drawdown = peak - drawdown_cum + trade.drawdown
            drawdown = max(drawdown, intrabar_drawdown)
            drawdown_pct = max(drawdown_pct, intrabar_drawdown / (capital + peak) * 100)
        cum += p
        drawdown_cum += p
        peak = max(peak, drawdown_cum)
        drawdown = max(drawdown, peak - drawdown_cum)
        drawdown_pct = max(drawdown_pct, (peak - drawdown_cum) / (capital + peak) * 100)
        trough = min(trough, cum)
        run_up = max(run_up, cum - trough)
        streak = streak + 1 if p < 0 else 0
        worst_streak = max(worst_streak, streak)
    gross_profit, gross_loss = sum(wins), -sum(losses)
    holds = [(t.exit_at - t.entry_at).total_seconds() / 60 for t in trades]
    days = {t.entry_at.astimezone(IST).date() for t in trades}
    total = sum(pnls)
    return {
        "trades": len(trades), "wins": len(wins), "losses": len(losses),
        "win_rate": _r(len(wins) / len(trades) * 100) if trades else None,
        # Historical API names. Fees are zero for commission-free strategies.
        "net_pnl": _r(total), "net_pnl_pct": _r(total / capital * 100),
        "gross_profit": _r(gross_profit), "gross_loss": _r(gross_loss),
        "profit_factor": _r(gross_profit / gross_loss) if gross_loss else None,
        "avg_trade": _r(total / len(pnls)) if pnls else None,
        "avg_win": _r(gross_profit / len(wins)) if wins else None,
        "avg_loss": _r(-gross_loss / len(losses)) if losses else None,
        "ratio_avg_win_loss": _r((gross_profit / len(wins)) / (gross_loss / len(losses))) if wins and gross_loss else None,
        "best": _r(max(pnls)) if pnls else None, "worst": _r(min(pnls)) if pnls else None,
        "max_drawdown": _r(drawdown), "max_drawdown_pct": _r(drawdown_pct),
        "max_run_up": _r(run_up), "max_run_up_pct": _r(run_up / capital * 100),
        "avg_hold_minutes": _r(sum(holds) / len(holds)) if holds else None,
        "max_consecutive_losses": worst_streak, "trading_days": len(days),
    }


def trade_rows(trades: list[SimTrade], *, gross_only: bool = False) -> list[dict]:
    cum, rows = 0.0, []
    for n, t in enumerate(trades, 1):
        pnl = t.gross_pnl if gross_only else t.pnl
        cum += pnl
        notional = t.entry_price * t.quantity
        rows.append({
            "number": n, "direction": t.direction, "quantity": t.quantity,
            "entry_at": t.entry_at.isoformat(), "entry_price": round(t.entry_price, 4),
            "exit_at": t.exit_at.isoformat(), "exit_price": round(t.exit_price, 4),
            "notional": _r(notional), "pnl": _r(pnl), "return_pct": _r(pnl / notional * 100) if notional else None,
            "commission": _r(t.commission),
            "run_up": _r(t.run_up), "drawdown": _r(t.drawdown), "cum_pnl": _r(cum),
            "entry_reason": t.entry_reason, "exit_reason": t.exit_reason,
        })
        if t.option:
            rows[-1]["option"] = {
                "symbol": t.option.symbol, "kind": t.option.kind, "strike": t.option.strike,
                "expiry": t.option.expiry.isoformat(), "lot": t.option.lot,
            }
            if t.atm_strike is not None:
                rows[-1]["option"]["atm_strike"] = t.atm_strike
            if t.spot_entry_price is not None:
                rows[-1]["option"]["spot_entry_price"] = t.spot_entry_price
    return rows


@dataclass
class Run:
    """One simulation over a range, with its capital and order size."""
    deployment_key: str
    symbol: str
    timeframe: str
    capital: float
    size_pct: float
    start: date
    end: date
    candles: int
    data_from: datetime
    data_to: datetime
    blocked: int
    trades: list[SimTrade]
    closes: list[tuple[datetime, float]]  # last price of each day, for buy & hold
    fixed_quantity: int | None = None
    assumptions: tuple[str, ...] | None = None
    realized_drawdown: bool = False
    option_expiry: date | None = None
    option_lots: int | None = None
    commission_per_unit: float = 0.0
    show_gross: bool = False
    take_profit_points: float | None = None
    ema_length: int | None = None
    daily_profit_points: float | None = None
    daily_trade_cap: int | None = None
    backtest_reference: BacktestReference | None = None
    reference_price: float | None = None

    def report(self, *, gross_only: bool = False) -> dict:
        capital = self.capital
        longs = [t for t in self.trades if t.long]
        shorts = [t for t in self.trades if not t.long]
        first = self.closes[0][1] if self.closes else None
        units = capital / first if first else 0
        return {
            "deployment_key": self.deployment_key, "symbol": self.symbol, "timeframe": self.timeframe,
            "capital": capital, "size_pct": self.size_pct,
            "fixed_quantity": self.fixed_quantity,
            **({"take_profit_points": self.take_profit_points} if self.take_profit_points is not None else {}),
            **({"ema_length": self.ema_length} if self.ema_length is not None else {}),
            **({"daily_profit_points": self.daily_profit_points} if self.daily_profit_points is not None else {}),
            **({"daily_trade_cap": self.daily_trade_cap} if self.daily_trade_cap is not None else {}),
            **({"backtest_reference": self.backtest_reference} if self.backtest_reference is not None else {}),
            **({"reference_price": self.reference_price} if self.reference_price is not None else {}),
            "option_expiry": self.option_expiry.isoformat() if self.option_expiry else None,
            "option_lots": self.option_lots,
            "commission_per_unit": self.commission_per_unit,
            "pnl_basis": "gross" if gross_only or not self.commission_per_unit else "net",
            "start": self.start.isoformat(), "end": self.end.isoformat(),
            "data_from": self.data_from.isoformat(), "data_to": self.data_to.isoformat(),
            "candles": self.candles, "blocked_signals": self.blocked,
            "assumptions": list(self.assumptions) if self.assumptions is not None else ASSUMPTIONS + EXECUTION_ASSUMPTIONS,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": {
                name: summarize(trades, capital, realized_drawdown=self.realized_drawdown, gross_only=gross_only)
                for name, trades in (("all", self.trades), ("long", longs), ("short", shorts))
            },
            "trades": trade_rows(self.trades, gross_only=gross_only),
            # What buying `capital` worth at the first close and holding would have made.
            "buy_hold": [{"t": at.isoformat(), "close": c, "pnl": _r((c - first) * units)} for at, c in self.closes],
        }


# ---------- running, with caches ----------


async def fetch_minutes(broker: Broker, symbol: str, first: date, last: date) -> tuple[list[Candle], bool]:
    """1-minute candles from `first` to `last`, in chunks the brokers accept, newest first.
    Also returns whether the broker ran out of history before `first`."""
    chunks: list[list[Candle]] = []
    end = last
    exhausted = False
    while end >= first:
        start = max(first, end - timedelta(days=CHUNK_DAYS - 1))
        try:
            got = await broker.get_contract_history(symbol, "1", start, end)
        except OrderError:
            if not chunks:
                raise
            exhausted = True
            break  # older history isn't available
        if not got and chunks:
            exhausted = True
            break
        chunks.append(got)
        end = start - timedelta(days=1)
    return [c for chunk in reversed(chunks) for c in sorted(chunk, key=lambda c: c.start)], exhausted


async def fetch_execution_candles(broker: Broker, symbol: str, start: date, end: date) -> tuple[Candle, ...]:
    try:
        return tuple(await broker.get_backtest_execution_history(symbol, start, end))
    except OrderError:
        # The broker or account may only have minute history.
        return ()


def _premium_candle(quotes: dict[datetime, Candle], symbol: str, minute: datetime) -> Candle:
    if minute not in quotes:
        raise BacktestError(
            f"Missing premium candle for {symbol} at {minute:%Y-%m-%d %H:%M} IST. "
            "Choose a date range covered by the selected expiry."
        )
    return quotes[minute]


async def replay_option_shorts(
    broker: Broker, dep: Deployment, run: Run, expiry: date, lots: int,
) -> Run:
    """Price spot-triggered trades on the selected expiry's option candles."""
    select = getattr(dep.strategy, "select_backtest_short_option", None)
    if select is None:
        raise BacktestError("This strategy does not support an options replay")
    chain = [c for c in await broker.get_option_contracts(run.symbol) if c.expiry == expiry]
    if not chain:
        raise BacktestError(f"The broker does not list {run.symbol} options expiring on {expiry}")

    selected: list[tuple[SimTrade, OptionContract]] = []
    windows: dict[str, tuple[date, date]] = {}
    for trade in run.trades:
        contract = select(chain, trade.direction, trade.entry_price)
        if contract is None:
            raise BacktestError(f"No eligible option for the spot signal at {trade.entry_at:%Y-%m-%d %H:%M}")
        first = trade.entry_at.astimezone(IST).date()
        last = trade.exit_at.astimezone(IST).date()
        if first != last:
            raise BacktestError(f"Missing intraday spot exit for the signal on {first}")
        current = windows.get(contract.symbol)
        windows[contract.symbol] = (min(first, current[0]), max(last, current[1])) if current else (first, last)
        selected.append((trade, contract))

    histories = {}
    for symbol, (first, last) in windows.items():
        try:
            candles, _ = await fetch_minutes(broker, symbol, first, last)
        except OrderError as e:
            raise BacktestError(f"Could not load premium history for {symbol} from {first} to {last}: {e}") from e
        by_minute = {c.start: c for c in candles}
        detail = BacktestExecution(candles, await fetch_execution_candles(broker, symbol, first, last))
        histories[symbol] = by_minute, sorted(by_minute), detail, await broker.get_tick_size(symbol)

    priced: list[SimTrade] = []
    for trade, contract in selected:
        entry = trade.entry_at.astimezone(IST).replace(second=0, microsecond=0)
        exit_signal = trade.exit_at.astimezone(IST)
        exit = exit_signal.replace(second=0, microsecond=0)
        quotes, stamps, detail, tick_size = histories[contract.symbol]
        # The timed 15:10 exit falls back to the completed 15:09 candle.
        timed_exit = exit.time() == time(15, 10)
        if timed_exit:
            exit -= timedelta(minutes=1)
        entry_open = detail.next_open(trade.entry_at)
        exit_open = detail.next_open(trade.exit_at, include_at=timed_exit)
        raw_entry = entry_open.open if entry_open else _premium_candle(quotes, contract.symbol, entry).close
        raw_exit = exit_open.open if exit_open else _premium_candle(quotes, contract.symbol, exit).close
        entry_at = entry_open.start if entry_open else entry + timedelta(seconds=59)
        exit_at = exit_open.start if exit_open else exit + timedelta(seconds=59)
        entry_price = adverse_price(raw_entry, False, tick_size)
        exit_price = adverse_price(raw_exit, True, tick_size)
        if exit_at < entry_at:
            raise BacktestError(f"Premium quote history gives an exit before entry for {contract.symbol}")
        held = [quotes[at] for at in stamps[bisect_right(stamps, entry):bisect_left(stamps, exit)]]
        priced.append(SimTrade(
            "SHORT", lots * contract.lot, entry_at, entry_price, trade.entry_reason,
            exit_at, exit_price, trade.exit_reason,
            max([entry_price, exit_price] + [c.high for c in held]),
            min([entry_price, exit_price] + [c.low for c in held]),
            option=contract,
        ))
    return replace(
        run, trades=priced, closes=[], fixed_quantity=None, option_expiry=expiry, option_lots=lots,
        commission_per_unit=0.0,
        assumptions=(
            "Entries and exits follow the NIFTY spot replay",
            "Each bullish signal shorts a put and each bearish signal shorts a call on the selected expiry, "
            "at least 200 points ITM, preferring strikes divisible by 100",
            "Option fills use the contract's next five-second open with one adverse tick when available.",
            "When seconds history is unavailable, option fills use the signal minute close "
            "or the 15:09 close for the 15:10 exit.",
            "Premium P&L excludes hedges, margin, commission and taxes.",
        ),
    )


@dataclass
class History:
    """The 1-minute and daily candles fetched for a symbol today; grows backwards on demand."""
    minutes: list[Candle]
    daily: list[Candle]
    since: date  # minutes are complete from here
    exhausted: bool = False
    tick_size: float | None = None


class Backtester:
    """Runs backtests off the event loop (they are CPU-bound and the loop runs live strategies),
    one at a time, and remembers results for the rest of the IST day."""

    def __init__(self, max_results: int = 64, max_histories: int = 3) -> None:
        self._results: OrderedDict[tuple, Run] = OrderedDict()
        self._histories: OrderedDict[tuple, History] = OrderedDict()
        self._execution_histories: OrderedDict[tuple, tuple[Candle, ...]] = OrderedDict()
        self._inflight: dict[tuple, asyncio.Future] = {}
        self._lock = asyncio.Lock()
        self.max_results, self.max_histories = max_results, max_histories

    @staticmethod
    def check_range(start: date | None, end: date | None) -> tuple[date, date]:
        today = datetime.now(IST).date()
        end = min(end or today, today)
        start = start or end - timedelta(days=DEFAULT_DAYS)
        if start > end:
            raise BacktestError("The start date is after the end date")
        if (end - start).days > MAX_RANGE_DAYS:
            raise BacktestError(f"Pick a range of at most {MAX_RANGE_DAYS} days")
        return start, end

    async def run(self, account_id: int, broker: Broker | None, dep: Deployment, symbol: str, timeframe: str,
                  start: date, end: date, capital: float = DEFAULT_CAPITAL, size_pct: float = DEFAULT_SIZE_PCT,
                  fixed_quantity: int | None = DEPLOYMENT_SIZE, *,
                  option_expiry: date | None = None, option_lots: int | None = None) -> Run:
        """`fixed_quantity` units per entry, or None to size from `size_pct` of equity
        (default: the deployment's backtest_fixed_quantity)."""
        if dep.strategy.backtest_unavailable:
            raise BacktestError(dep.strategy.backtest_unavailable)
        today = datetime.now(IST).date()
        fixed_quantity = effective_fixed_quantity(dep, timeframe, fixed_quantity)
        replay_options = (getattr(dep.strategy, "replay_backtest_options", None)
                          or getattr(dep.strategy, "replay_backtest_option_pair", None))
        weekly_replay = getattr(dep.strategy, "replay_backtest_weekly_options", None)
        spot_replay = getattr(dep.strategy, "replay_backtest_spot", None)
        five_second = dep.strategy.backtest_native_five_second and timeframe == "5s"
        use_weekly = weekly_replay is not None and (option_lots is not None or option_expiry is not None)
        archived_replay = dep.strategy.backtest_without_broker and (
            use_weekly or (spot_replay is not None and option_expiry is None)
        )
        if broker is None and not (archived_replay or five_second):
            raise BacktestError("A connected broker is required for this backtest.")
        lots = option_lots or 1
        if option_expiry is not None:
            if not use_weekly and replay_options is None and getattr(dep.strategy, "select_backtest_short_option", None) is None:
                raise BacktestError("This strategy does not support an options replay")
            if start > option_expiry:
                raise BacktestError("The start date is after the option expiry")
            end = min(end, option_expiry)
            # Replay signals in single units. Actual option sizing is in whole lots.
            fixed_quantity = 1
        key = (account_id, dep.key, repr(dep.settings()), dep.backtest_reference,
               symbol, timeframe, start, end, capital, size_pct, fixed_quantity, today, option_expiry, option_lots)
        if key in self._results:
            self._results.move_to_end(key)
            return self._results[key]
        if key in self._inflight:
            return await asyncio.shield(self._inflight[key])
        future = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        try:
            async with self._lock:
                if use_weekly:
                    result = await weekly_replay(
                        broker, dep, symbol, timeframe, start, end, capital, size_pct, option_expiry, lots,
                    )
                elif option_expiry is None and spot_replay is not None:
                    result = await spot_replay(
                        broker, dep, symbol, timeframe, start, end, capital, size_pct, fixed_quantity,
                    )
                elif five_second:
                    result = await _run_five_second(broker, dep, symbol, start, end, capital, size_pct, fixed_quantity)
                else:
                    history = await self._history(account_id, broker, symbol, today, start)
                    if option_expiry is not None and replay_options is not None:
                        result = await replay_options(
                            broker, dep, symbol, timeframe, history, start, end, capital, size_pct, option_expiry, lots,
                        )
                    else:
                        execution_key = (account_id, symbol, start, end, today)
                        execution_candles = await self._execution_history(broker, dep, execution_key)
                        result = await asyncio.to_thread(
                            _run_sync, dep, symbol, timeframe, history, start, end, capital, size_pct,
                            fixed_quantity, execution_candles,
                        )
                        if option_expiry is not None:
                            result = await replay_option_shorts(broker, dep, result, option_expiry, lots)
            self._results[key] = result
            while len(self._results) > self.max_results:
                self._results.popitem(last=False)
            future.set_result(result)
            return result
        except BaseException as e:
            future.set_exception(e)
            future.exception()  # retrieved: no "never retrieved" warning when nobody else waits
            raise
        finally:
            del self._inflight[key]

    async def _execution_history(
        self, broker: Broker, dep: Deployment, key: tuple[int, str, date, date, date],
    ) -> tuple[Candle, ...]:
        if not dep.strategy.backtest_uses_execution_candles:
            return ()
        if key in self._execution_histories:
            self._execution_histories.move_to_end(key)
            return self._execution_histories[key]
        _, symbol, start, end, _ = key
        candles = await fetch_execution_candles(broker, symbol, start, end)
        self._execution_histories[key] = candles
        while len(self._execution_histories) > self.max_histories:
            self._execution_histories.popitem(last=False)
        return candles

    async def _history(self, account_id: int, broker: Broker, symbol: str, today: date, start: date) -> History:
        key = (account_id, symbol, today)
        h = self._histories.get(key)
        if h is None:
            minutes, exhausted = await fetch_minutes(broker, symbol, start, today)
            if not minutes:
                raise BacktestError(f"The broker has no 1-minute history for {symbol}")
            daily = await broker.get_contract_history(symbol, "D", today - timedelta(days=MAX_RANGE_DAYS + 60), today)
            h = self._histories[key] = History(minutes, daily, start, exhausted, await broker.get_tick_size(symbol))
            while len(self._histories) > self.max_histories:
                self._histories.popitem(last=False)
        elif start < h.since and not h.exhausted:
            older, h.exhausted = await fetch_minutes(broker, symbol, start, h.since - timedelta(days=1))
            first = h.minutes[0].start if h.minutes else None
            h.minutes = [c for c in older if first is None or c.start < first] + h.minutes
            h.since = start
        self._histories.move_to_end(key)
        return h


def completed_minutes(candles: list[Candle], start: date, end: date) -> list[Candle]:
    current_minute = datetime.now(IST).replace(second=0, microsecond=0)
    return [c for c in candles if start <= c.start.astimezone(IST).date() <= end and c.start < current_minute]


async def _run_five_second(
    broker: Broker | None, dep: Deployment, symbol: str, start: date, end: date,
    capital: float, size_pct: float, fixed_quantity: int | None,
) -> Run:
    from app.strategies.nifty_spot_seconds import load_instrument_seconds

    now = datetime.now(IST)
    sessions, sources = await load_instrument_seconds(broker, symbol, start, end, now)
    candles = [
        candle for day in sorted(sessions) if start <= day <= end
        for candle in sessions[day] if candle.start + timedelta(seconds=5) <= now
    ]
    if not candles:
        raise BacktestCoverageError(
            f"No five-second history for {symbol} in this range. Choose dates in the archive or connect FYERS."
        )
    sim = Simulation(dep, symbol, "5s", [], capital, size_pct, fixed_quantity=fixed_quantity)
    await asyncio.to_thread(asyncio.run, sim.run(candles, tuple(candles), source_seconds=5))
    closes = {c.start.astimezone(IST).date(): (c.start, c.close) for c in candles}
    used_sources = ", ".join(sorted({sources[day] for day in closes}))
    return Run(
        dep.key, symbol, "5s", capital, size_pct, start, end, len(candles), candles[0].start,
        candles[-1].start, sim.blocked, sim.trades, list(closes.values()), sim.fixed_quantity,
        assumptions=(
            f"Replayed five-second prices from {used_sources} across {len(closes)} recorded sessions. "
            "Dates without candles are skipped.",
            "Each candle's open, high, low and close approximate the sequence of prices within five seconds.",
            "Market orders use the next usable five-second open when available, or the observed signal price.",
            "Market fills omit spread and trading costs.",
            *ASSUMPTIONS[1:],
        ),
        reference_price=dep.editable_parameters.get("reference_price"),
    )


def _run_sync(dep: Deployment, symbol: str, timeframe: str, history: History, start: date, end: date,
              capital: float, size_pct: float, fixed_quantity: int | None = DEPLOYMENT_SIZE,
              execution_candles: tuple[Candle, ...] = ()) -> Run:
    candles = completed_minutes(history.minutes, start, end)
    if not candles:
        raise BacktestError(f"No 1-minute history for {symbol} between {start} and {end}")
    sim = Simulation(dep, symbol, timeframe, history.daily, capital, size_pct, history.tick_size, fixed_quantity)
    asyncio.run(sim.run(candles, execution_candles))
    closes: dict[date, tuple[datetime, float]] = {}
    for c in candles:
        closes[c.start.astimezone(IST).date()] = (c.start, c.close)
    assumptions = dep.strategy.backtest_assumptions(dep.params) or tuple(ASSUMPTIONS)
    if dep.strategy.backtest_uses_execution_candles:
        assumptions += (
            *EXECUTION_ASSUMPTIONS,
            f"Five-second history covers {len(sim.execution.by_minute):,} of {len(candles):,} loaded minutes.",
        )
    return Run(dep.key, symbol, timeframe, capital, size_pct, start, end, len(candles), candles[0].start,
               candles[-1].start, sim.blocked, sim.trades, list(closes.values()),
               sim.fixed_quantity,
               assumptions, dep.strategy.backtest_realized_drawdown,
               commission_per_unit=dep.strategy.backtest_commission_per_unit,
               show_gross=dep.strategy.backtest_show_gross,
               reference_price=dep.editable_parameters.get("reference_price"))
