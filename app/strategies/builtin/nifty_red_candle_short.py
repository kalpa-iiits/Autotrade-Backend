"""NIFTY spot and ITM option backtests, with simulated spot paper execution."""

from datetime import date, datetime, time, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

from app.core.db import utcnow
from app.orders.schemas import Product, Side
from app.strategies.backtest import BacktestContext
from app.strategies.base import MARKET_OPEN, Bar, BarBuilder, Strategy, Tick
from app.strategies.builtin.nifty_premium_trailing_replay import OPTION_NOTE, SPOT_NOTE, replay_spot, replay_weekly_options

IST = ZoneInfo("Asia/Kolkata")
NIFTY_SPOT = "NSE:NIFTY50-INDEX"
MINUTE = timedelta(minutes=1)
SESSION_CLOSE = time(15, 30)
SESSION_MINUTES = 375
# Price arithmetic is in hundredths of a point.
DAILY_LOSS = 7500
ROUND_TRIP_COST = 50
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
    backtest_fixed_size_only = True
    backtest_show_gross = True
    backtest_note = SPOT_NOTE
    replay_backtest_spot = staticmethod(replay_spot)
    backtest_option_note = OPTION_NOTE
    replay_backtest_weekly_options = staticmethod(replay_weekly_options)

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
                "Paper fills use Zerodha's last traded price. Close any remaining position at 15:30 IST.",
            ]},
            {"kind": "risk", "title": "Daily loss cutoff", "conditions": [
                "At each one-minute close, stop for the session at −75 points of realized plus open P&L.",
                "The calculation charges 0.50 points per completed or open trade. There is no daily profit cutoff.",
            ]},
        ]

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
