"""NIFTY spot and ITM option backtests, with simulated spot paper execution."""

from bisect import bisect_left
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from itertools import groupby
from math import isfinite
from zoneinfo import ZoneInfo

from app.brokers import Broker, OrderError
from app.brokers.base import Candle, OptionContract
from app.core.db import utcnow
from app.orders.schemas import Product, Side
from app.strategies.backtest import BacktestContext, BacktestError, History, Run, SimTrade, completed_minutes, fetch_minutes
from app.strategies.base import MARKET_OPEN, Bar, BarBuilder, Strategy, Tick
from app.strategies.deployment import Deployment

IST = ZoneInfo("Asia/Kolkata")
NIFTY_SPOT = "NSE:NIFTY50-INDEX"
MINUTE = timedelta(minutes=1)
SESSION_CLOSE = time(15, 30)
SESSION_MINUTES = 375
# Price arithmetic is in hundredths of a point.
DAILY_LOSS = 7500
ROUND_TRIP_COST = 50
ITM_STRIKE_OFFSET = 200
ENTRY_START = time(9, 25)
STOP = 300
TARGET = 4000
ENTRY_REASON = "Green 1-minute NIFTY candle with the green 5-minute filter"
LOSS_REASON = "75-point daily net loss cutoff"
STOP_REASON = "3-point stop"
TARGET_REASON = "40-point target"
CLOSE_REASON = "15:30 IST session close"


def cents(price: float) -> int:
    return round(price * 100)


class SessionSignals:
    def __init__(self, day: date) -> None:
        self.open_at = datetime.combine(day, MARKET_OPEN, IST)
        self.minutes: dict[int, tuple[int, int]] = {}
        self.five_minute_bodies: dict[int, int] = {}

    def index(self, start: datetime) -> int:
        return (start - self.open_at) // MINUTE

    def add(self, start: datetime, opening: float, close: float) -> None:
        i = self.index(start)
        self.minutes[i] = cents(opening), cents(close)
        if i % 5 == 4 and all(k in self.minutes for k in range(i - 4, i + 1)):
            self.five_minute_bodies[i + 1] = self.minutes[i - 4][0] - self.minutes[i][1]

    def qualifies(self, start: datetime, *, green: bool = False) -> bool:
        return self.qualifying_body(start, green=green) > 0

    def qualifying_body(self, start: datetime, *, green: bool) -> int:
        i = self.index(start)
        previous = self.minutes.get(i - 1)
        if not 0 < i < SESSION_MINUTES or previous is None:
            return 0
        opening, close = previous
        color = -1 if green else 1
        body = (opening - close) * color
        if body <= 0:
            return 0
        latest = i // 5 * 5
        qualifies = i < 10 or any(self.five_minute_bodies.get(end, 0) * color > 0 for end in (latest, latest - 5))
        return body if qualifies else 0


@dataclass
class OptionHistory:
    candles: dict[datetime, Candle]
    signals: dict[date, SessionSignals]
    tick: int


def _long_backtest_exit(candle: Candle, entry: int, tick: int, realized: int) -> tuple[int, str, datetime] | None:
    at = candle.start.astimezone(IST)
    end = at + MINUTE
    intraminute = end - timedelta(microseconds=1)
    opening, high, low, close = map(cents, (candle.open, candle.high, candle.low, candle.close))
    stop, target = entry - STOP, entry + TARGET
    if opening <= stop:
        return max(tick, opening - tick), STOP_REASON, at
    if opening >= target:
        return target, TARGET_REASON, at
    if low <= stop:
        return max(tick, stop - tick), STOP_REASON, intraminute
    if high >= target:
        return target, TARGET_REASON, intraminute
    if realized + close - entry - ROUND_TRIP_COST <= -DAILY_LOSS:
        return max(tick, close - tick), LOSS_REASON, end
    if end.time() == SESSION_CLOSE:
        return max(tick, close - tick), CLOSE_REASON, end
    return None


def _replay_option_session(
    bars: list[Candle], picks: list[tuple[tuple[OptionContract, OptionContract], float]],
    histories: dict[str, OptionHistory], lots: int,
) -> tuple[list[SimTrade], int]:
    trades: list[SimTrade] = []
    position: SimTrade | None = None
    realized = missing = 0
    for spot, (contracts, atm) in zip(bars, picks, strict=True):
        at = spot.start.astimezone(IST)
        end = at + MINUTE
        if position is None:
            selected = None
            best_body = 0
            for contract in contracts:
                history = histories[contract.symbol]
                candle = history.candles.get(at)
                if candle is None or at - MINUTE not in history.candles:
                    missing += 1
                    continue
                body = history.signals[at.date()].qualifying_body(at, green=True)
                if body > best_body:
                    selected = contract, history, candle
                    best_body = body
            if selected is None:
                continue
            contract, history, candle = selected
            entry = cents(candle.open) + history.tick
            position = SimTrade(
                "LONG", lots * contract.lot, at, entry / 100,
                f"Green 1-minute {contract.kind} candle with the green 5-minute filter",
                commission=lots * contract.lot * ROUND_TRIP_COST / 100, option=contract,
                spot_entry_price=spot.open, atm_strike=atm,
            )
        else:
            # Keep using the entered contract even when spot moves to a new ATM strike.
            history = histories[position.option.symbol]
            candle = history.candles.get(at)
            if candle is None:
                raise BacktestError(f"Missing held premium candle for {position.option.symbol} at {at:%Y-%m-%d %H:%M} IST")

        entry = cents(position.entry_price)
        exit_fill = _long_backtest_exit(candle, entry, history.tick, realized)
        if exit_fill is None or exit_fill[2] == end:
            position.high = max(position.high, cents(candle.high) / 100)
            position.low = min(position.low, cents(candle.low) / 100)
        if exit_fill is None:
            continue
        price, reason, exit_at = exit_fill
        opening = cents(candle.open)
        position.high = max(position.high, opening / 100, price / 100)
        position.low = min(position.low, opening / 100, price / 100)
        position.exit_at, position.exit_price, position.exit_reason = exit_at, price / 100, reason
        trades.append(position)
        position = None
        realized += price - entry - ROUND_TRIP_COST
        if realized <= -DAILY_LOSS:
            break
    return trades, missing


class NiftyRedCandleShort(Strategy):
    name = "nifty_red_candle_short"
    description = "Buy NIFTY spot from 09:25 IST on green one-minute signals with confirmation from a completed five-minute candle."
    tags = ("NIFTY", "Long only", "Paper")
    timeframes = ("1m",)
    default_timeframe = "1m"
    paper_only = True
    capital_sizing = False
    primary_symbol_only = True
    low_latency_order_submission = False
    backtest_symbol = NIFTY_SPOT
    backtest_uses_execution_candles = False
    backtest_commission_per_unit = ROUND_TRIP_COST / 200
    backtest_fixed_size_only = True
    backtest_show_gross = True
    backtest_note = "Spot tester buys NIFTY on green chart signals from 09:25 IST with a 3-point stop, 40-point target and −75 daily net loss cutoff."
    backtest_option_note = f"Buy NIFTY calls or puts {ITM_STRIKE_OFFSET} strike points ITM on option-chart signals from 09:25 IST."

    @classmethod
    def fixed_quantity_for_timeframe(cls, timeframe: str) -> int:
        return 1

    @classmethod
    def fixed_backtest_quantity_for_timeframe(cls, timeframe: str) -> int | None:
        return None

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if symbol != NIFTY_SPOT:
            raise ValueError(f"Use {NIFTY_SPOT} for this paper strategy")

    @classmethod
    def check_backtest_symbol(cls, symbol: str) -> None:
        if symbol not in (NIFTY_SPOT, "NSE:NIFTY 50"):
            raise ValueError("This strategy tests NIFTY 50 spot")

    @classmethod
    def rules(cls, params) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Long entry", "conditions": [
                "Buy at the next one-minute open after a green one-minute candle, while flat.",
                "At least one of the two most recent completed five-minute candles must be green.",
                "Entries run from 09:25 through 15:29 IST, with at most one open position.",
            ]},
            {"kind": "exit", "title": "Trade exits", "conditions": [
                "The stop is 3 points below entry and the target is 40 points above entry.",
                "Paper orders use simulated tick prices. Close any remaining position at 15:30 IST.",
            ]},
            {"kind": "risk", "title": "Daily loss cutoff", "conditions": [
                "At each one-minute close, stop for the session at −75 points of realized plus open P&L.",
                "The calculation charges 0.50 points per completed or open trade. There is no daily profit cutoff.",
            ]},
        ]

    @classmethod
    def backtest_assumptions(cls, params) -> tuple[str, ...]:
        return (
            "From 09:25 IST, buy NIFTY spot at the next minute open after a green one-minute candle if at least one of the last two completed five-minute spot candles is green.",
            "Hold at most one position. The spot stop is 3 points below entry and the target is 40 points above entry. Close any open position at 15:30 IST.",
            "If both levels are touched within a minute and neither was crossed at the open, the stop fills first.",
            "Market fills include one adverse tick where available. Targets fill at their limit.",
            "At the one-minute close, flatten and halt at −75 net points per unit. Fees are 0.50 points per unit per round trip.",
        )

    def __init__(self, params, ctx, bar_seconds: int = 60) -> None:
        super().__init__(params, ctx, bar_seconds)
        self.signals: SessionSignals | None = None
        self.realized = 0
        self.entry: int | None = None
        self.halted = False
        self._exit_reason: str | None = None
        self._paper_day: date | None = None
        self._capture_from: datetime | None = None
        self._last_tick_minute: datetime | None = None
        self._last_completed: datetime | None = None
        self._dropped_ticks = 0

    def _new_session(self, day: date) -> None:
        self.signals = SessionSignals(day)
        self.realized = 0
        self.entry = None
        self.halted = False
        self._exit_reason = None

    def _net_at(self, price: int) -> int:
        return self.realized + (price - self.entry - ROUND_TRIP_COST if self.entry is not None else 0)

    def _record_exit(self, price: int) -> None:
        assert self.entry is not None
        self.realized += price - self.entry - ROUND_TRIP_COST
        self.entry = None

    @staticmethod
    def backtest_candles(candles: list[Candle]):
        complete_sessions = 0
        for day, group in groupby(candles, key=lambda c: c.start.astimezone(IST).date()):
            opening = datetime.combine(day, MARKET_OPEN, IST)
            rows = [c for c in group if opening <= c.start < opening + SESSION_MINUTES * MINUTE]
            if len(rows) == SESSION_MINUTES and all(c.start == opening + i * MINUTE for i, c in enumerate(rows)):
                complete_sessions += 1
                yield from rows
        if not complete_sessions:
            raise BacktestError("No complete NIFTY one-minute trading sessions in the selected range")

    @classmethod
    async def replay_backtest_options(
        cls, broker: Broker, dep: Deployment, symbol: str, timeframe: str, history: History,
        start: date, end: date, capital: float, size_pct: float, expiry: date, lots: int,
    ) -> Run:
        minutes = list(cls.backtest_candles(completed_minutes(history.minutes, start, end)))
        chain = [c for c in await broker.get_option_contracts(symbol) if c.expiry == expiry]
        calls = {c.strike: c for c in chain if c.kind == "CE"}
        puts = {c.strike: c for c in chain if c.kind == "PE"}
        strikes = sorted(calls.keys() & puts.keys())
        if not strikes:
            raise BacktestError(f"The broker does not list matching {symbol} call and put strikes expiring on {expiry}")
        sessions = []
        windows: dict[str, tuple[date, date]] = {}
        for day, group in groupby(minutes, key=lambda c: c.start.astimezone(IST).date()):
            bars = [bar for bar in group if bar.start.astimezone(IST).time() >= ENTRY_START]
            picks = []
            for spot in bars:
                i = bisect_left(strikes, spot.open)
                neighbors = strikes[max(0, i - 1):i + 1]
                atm = min(neighbors, key=lambda strike: (abs(strike - spot.open), -strike))
                put = puts.get(atm + ITM_STRIKE_OFFSET)
                call = calls.get(atm - ITM_STRIKE_OFFSET)
                if put is None or call is None:
                    raise BacktestError(f"Missing {ITM_STRIKE_OFFSET}-point ITM call or put for {spot.start:%Y-%m-%d %H:%M} IST")
                # Keep the put first so an equal candle body goes to the put.
                candidates = put, call
                picks.append((candidates, atm))
                for contract in candidates:
                    first, _ = windows.get(contract.symbol, (day, day))
                    windows[contract.symbol] = first, day
            sessions.append((bars, picks))

        histories = {}
        for contract_symbol, (first, last) in windows.items():
            try:
                premiums, _ = await fetch_minutes(broker, contract_symbol, first, last)
                tick = cents(await broker.get_tick_size(contract_symbol) or 0)
            except OrderError as exc:
                raise BacktestError(f"Could not load premium history for {contract_symbol}: {exc}") from exc
            candles = {}
            signals = {}
            for day, group in groupby(premiums, key=lambda c: c.start.astimezone(IST).date()):
                signal = signals[day] = SessionSignals(day)
                for candle in group:
                    at = candle.start.astimezone(IST)
                    if not MARKET_OPEN <= at.time() < SESSION_CLOSE:
                        continue
                    candles[at] = candle
                    signal.add(at, candle.open, candle.close)
            histories[contract_symbol] = OptionHistory(candles, signals, tick)
        if not any(h.candles for h in histories.values()):
            raise BacktestError(f"No one-minute option premium history for expiry {expiry} in the selected range")

        trades: list[SimTrade] = []
        missing = 0
        for bars, picks in sessions:
            filled, skipped = _replay_option_session(bars, picks, histories, lots)
            trades.extend(filled)
            missing += skipped
        assumptions = (
            f"NIFTY spot selects the call {ITM_STRIKE_OFFSET} strike points below ATM and the put {ITM_STRIKE_OFFSET} above ATM",
            "From 09:25 IST, buy after a green one-minute candle if at least one of the last two completed five-minute candles on the same option chart is green",
            "When both qualify, buy the option with the larger green candle body. An exact tie goes to the put",
            "Buy at the next minute open and hold the same strike until exit, with one open position at a time",
            "The stop is 3 premium points below entry, the target is 40 points above entry and the daily net loss cutoff is −75 points",
            "At the minute close, the cutoff uses realized plus open P&L with 0.50 premium points per trade in modeled fees",
            "If both levels are touched inside a minute, the stop fills first. Market fills include one adverse tick where available",
        )
        if missing:
            assumptions += (f"Skipped {missing:,} contract entry checks with missing current or previous option candles",)
        return Run(
            dep.key, symbol, timeframe, capital, size_pct, start, end, len(minutes), minutes[0].start, minutes[-1].start,
            0, trades, [], assumptions=assumptions, option_expiry=expiry, option_lots=lots,
            commission_per_unit=cls.backtest_commission_per_unit, show_gross=cls.backtest_show_gross,
        )

    async def on_backtest_candle(self, candle: Candle) -> None:
        start = candle.start.astimezone(IST)
        if start.time() == MARKET_OPEN:
            self._new_session(start.date())
        assert self.signals is not None
        tick = cents(self.ctx.tick_size or 0)
        if (not self.halted and self.entry is None and start.time() >= ENTRY_START
                and self.signals.qualifies(start, green=True)):
            entry = cents(candle.open) + tick
            self.ctx.fill_at(self.ctx.quantity, entry / 100, start, ENTRY_REASON)
            if self.ctx.position > 0:
                self.entry = entry
        end = start + MINUTE
        if self.entry is not None:
            self.ctx.mark(candle.open, start)
            exit_fill = _long_backtest_exit(candle, self.entry, tick, self.realized)
            if exit_fill is None or exit_fill[2] == end:
                self.ctx.mark(candle.high, start)
                self.ctx.mark(candle.low, start)
            if exit_fill is not None:
                price, reason, at = exit_fill
                self.ctx.mark(price / 100, at)
                self.ctx.fill_at(-self.ctx.position, price / 100, at, reason)
                self._record_exit(price)
                self.halted = self.realized <= -DAILY_LOSS
        self.ctx.mark(candle.close, end)
        self.signals.add(start, candle.open, candle.close)

    async def on_start(self) -> None:
        if isinstance(self.ctx, BacktestContext):
            return
        if self.ctx.broker_name != "paper":
            raise ValueError("This strategy requires a paper account")
        self.check_symbol(self.ctx.symbol)
        self._dropped_ticks = self.ctx.dropped_ticks
        await self._start_paper_session(utcnow().astimezone(IST))

    async def _start_paper_session(self, now: datetime) -> None:
        self._paper_day = now.date()
        self._new_session(now.date())
        self._bars = BarBuilder(60)
        self._last_tick_minute = self._last_completed = None
        # Wait for the next full bar if the worker starts in the middle of a minute.
        self._capture_from = now.replace(second=0, microsecond=0)
        if now > self._capture_from:
            self._capture_from += MINUTE
        fills, broker_quantity = await self.ctx.paper_session_fills(now.date(), entry_side=Side.BUY)
        for fill in fills:
            if fill.quantity != 1:
                raise ValueError("Paper fill history does not match the one-unit strategy")
            if fill.side == Side.BUY.value and self.entry is None:
                self.entry = cents(float(fill.price))
            elif fill.side == Side.SELL.value and self.entry is not None:
                self._record_exit(cents(float(fill.price)))
            else:
                raise ValueError("Paper fill history does not alternate long entries and exits")
        expected_quantity = 1 if self.entry is not None else 0
        if broker_quantity != expected_quantity or self.ctx.position != expected_quantity:
            raise ValueError("Reconcile the paper NIFTY position with the strategy fills before starting")
        self.halted = self.ctx.strategy_state.get("loss_cutoff_day") == now.date().isoformat()
        if self.entry is not None:
            fill_at = self.ctx.entry_fill_at
            if fill_at is None or fill_at.astimezone(IST).date() < now.date() or now.time() >= SESSION_CLOSE:
                self._exit_reason = CLOSE_REASON
            elif self.halted:
                self._exit_reason = LOSS_REASON

    def _sync_paper_fill(self) -> None:
        position = self.ctx.position
        if position == (1 if self.entry is not None else 0):
            return
        price = self.ctx.last_fill_price
        if position not in (0, 1) or price is None:
            raise ValueError("Cannot determine the strategy’s paper fill price or position")
        if position == 1:
            self.entry = cents(price)
        else:
            self._record_exit(cents(price))

    async def _exit_paper(self) -> None:
        if self._exit_reason is None or self.ctx.order_pending:
            return
        if self.ctx.position > 0:
            await self.ctx.exit(self._exit_reason, product=Product.INTRADAY)
            self._sync_paper_fill()
        if self.ctx.position == 0:
            self._exit_reason = None

    async def _complete_bar(self, bar: Bar) -> None:
        assert self.signals is not None and self._capture_from is not None and self._paper_day is not None
        self._last_completed = bar.start
        if not self.halted and self._net_at(cents(bar.close)) <= -DAILY_LOSS:
            self.halted = True
            await self.ctx.save_strategy_state({"loss_cutoff_day": self._paper_day.isoformat()})
            if self.entry is not None:
                self._exit_reason = LOSS_REASON
        if bar.start >= self._capture_from:
            self.signals.add(bar.start, bar.open, bar.close)

    async def _advance_paper_clock(self, now: datetime) -> bool:
        assert self._paper_day is not None
        if now.date() < self._paper_day:
            return False
        if now.date() > self._paper_day:
            await self._start_paper_session(now)
        self._sync_paper_fill()
        if self.ctx.dropped_ticks != self._dropped_ticks:
            self._dropped_ticks = self.ctx.dropped_ticks
            self._bars = BarBuilder(60)
            self.signals = SessionSignals(now.date())
            self._capture_from = now.replace(second=0, microsecond=0) + MINUTE
        if bar := self._bars.close_due(now):
            await self._complete_bar(bar)
        if self.entry is not None and now.time() >= SESSION_CLOSE:
            self._exit_reason = self._exit_reason or CLOSE_REASON
        await self._exit_paper()
        return now.weekday() < 5 and MARKET_OPEN <= now.time() < SESSION_CLOSE

    async def on_clock(self, now: datetime) -> None:
        await self._advance_paper_clock(now.astimezone(IST))

    async def on_tick(self, tick: Tick) -> None:
        if tick.symbol != self.ctx.symbol or not isfinite(tick.price) or tick.price <= 0:
            return
        now = tick.at.astimezone(IST)
        had_exposure = bool(self.ctx.position or self.ctx.order_pending)
        if not await self._advance_paper_clock(now):
            return
        start = now.replace(second=0, microsecond=0)
        if self._last_tick_minute is not None and start < self._last_tick_minute:
            return
        if self._last_completed is not None and start <= self._last_completed:
            return
        first_tick = start != self._last_tick_minute
        self._last_tick_minute = start
        self._bars.add(tick)
        if self.entry is not None:
            price = cents(tick.price)
            if price <= self.entry - STOP:
                self._exit_reason = self._exit_reason or STOP_REASON
            elif price >= self.entry + TARGET:
                self._exit_reason = self._exit_reason or TARGET_REASON
            await self._exit_paper()
        elif (first_tick and not had_exposure and not self.ctx.order_pending and not self.halted
              and start.time() >= ENTRY_START and self.ctx.entry_orders_available and self.signals is not None
              and self.signals.qualifies(start, green=True)):
            await self.ctx.buy(1, ENTRY_REASON, product=Product.INTRADAY, submit_before=start + MINUTE)
            self._sync_paper_fill()
