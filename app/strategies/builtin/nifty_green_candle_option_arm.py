"""Live buy-only NIFTY option arm. One worker owns both candidate legs."""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from math import isfinite
from zoneinfo import ZoneInfo

from app.brokers import OrderError
from app.brokers.base import OptionContract
from app.core.db import utcnow
from app.orders.schemas import Order, OrderStatus, Product, Side
from app.strategies.base import MARKET_OPEN, Bar, BarBuilder, OptionEntryLimits, Strategy, Tick

OPTIONS_ARM_KEY = "nifty-green-candle-option-arm"
EXECUTION_BROKERS = ("fyers", "arrow")
IST = ZoneInfo("Asia/Kolkata")
ENTRY_START, LIVE_EXIT = time(9, 20), time(15, 20)
MINUTE = timedelta(minutes=1)
SUBMISSION_WINDOW = timedelta(seconds=5)
MAX_HOLD = timedelta(minutes=30)
ITM_STRIKE_OFFSET = 200
MIN_PREMIUM, MAX_PREMIUM = 75, 600
MIN_RED_BODY = 4
WARMUP = 6 * MINUTE
INITIAL_STOP, TRAIL_ACTIVATION, TRAIL_DISTANCE = 10, 40, 10
DAILY_TRADE_LIMIT, DAILY_LOSS, MONTHLY_PROFIT = 35, 100, 1000
STOP_REASON = "Option premium stop"
ARROW_BOOK_AGE_MS = 1_000
MAX_SPREAD_POINTS = 3
MAX_UNITS = 1800
NIFTY_SYMBOLS = ("NSE:NIFTY50-INDEX", "NSE:NIFTY 50")

Fill = tuple[str, Side, int, float | None]


def red_body_pct(opening: float, close: float) -> float:
    body = round(opening - close, 8)
    return body / opening if body >= MIN_RED_BODY and 20 < close < 1500 else 0


@dataclass
class PositionBasis:
    realized: float = 0
    closed_trades: int = 0
    symbol: str | None = None
    bought: int = 0
    remaining: int = 0
    buy_value: float = 0
    sell_value: float = 0


def _position_basis(fills: list[Fill]) -> PositionBasis | None:
    basis = PositionBasis()
    for symbol, side, qty, price in fills:
        if price is None or not isfinite(price) or price <= 0:
            return None
        if basis.symbol is not None and symbol != basis.symbol:
            return None
        if side == Side.BUY:
            basis.symbol = symbol
            basis.bought += qty
            basis.remaining += qty
            basis.buy_value += qty * price
        elif 0 < qty <= basis.remaining:
            basis.remaining -= qty
            basis.sell_value += qty * price
            if basis.remaining == 0:
                gross_points = (basis.sell_value - basis.buy_value) / basis.bought
                basis = PositionBasis(realized=round(basis.realized + gross_points, 8),
                                      closed_trades=basis.closed_trades + 1)
        else:
            return None
    return basis


@dataclass
class Chart:
    capture_from: datetime
    bars: BarBuilder = field(default_factory=lambda: BarBuilder(5))
    completed: list[Bar] = field(default_factory=list)
    last_trade_epoch: int = 0
    volume: int = 0

    def complete(self, bar: Bar | None) -> None:
        if bar is not None and bar.start >= self.capture_from:
            self.completed.append(bar)
            del self.completed[:-12]

    def red_body_pct(self, minute: datetime) -> float:
        if len(self.completed) != 12 or any(
            bar.start != minute - MINUTE + index * SUBMISSION_WINDOW
            for index, bar in enumerate(self.completed)
        ):
            return 0
        return red_body_pct(self.completed[0].open, self.completed[-1].close)


class NiftyGreenCandleOptionArm(Strategy):
    name = "nifty_green_candle_option_arm"
    description = "Buy an ITM NIFTY call or put after a red premium candle and manage the trade with a trailing stop."
    tags = ("NIFTY Options", "Long only")
    timeframes = ("1m",)
    default_timeframe = "1m"
    required_execution_brokers = EXECUTION_BROKERS
    capital_sizing = False
    independent_option_legs = True
    reconcile_option_positions = True
    low_latency_order_submission = False
    low_latency_submission_brokers = ("arrow",)
    inline_arrow_dispatch = True
    cancel_unfilled_option_entries = True
    resume_pending_option_entries = False
    clock_interval = 1.0

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if symbol not in NIFTY_SYMBOLS:
            raise ValueError("Use NIFTY 50 as the option arm reference")

    @classmethod
    def rules(cls, params) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Buy CE or PE", "conditions": [
                "Fix the nearest weekly expiry's call 200 points below ATM and put 200 points above ATM using the first session's NIFTY open.",
                "After the first six session minutes, use a completed one-minute red premium candle with a body of at least 4 points, a close strictly between 20 and 1,500, and trades in all twelve 5-second bars.",
                "Buy on the first observed trade of the next minute's opening 5-second bar if its premium is 75–600 points inclusive. The 09:20–15:20 IST window and six-minute warm-up make 09:22 the earliest entry.",
                "Hold one position across both legs. If both signal, choose the larger percentage body. A tie goes to CE.",
            ]},
            {"kind": "exit", "title": "Premium exits", "conditions": [
                "Start 10 points below the entry fill. At +40 points, trail 10 points below the highest premium using completed 5-second bars. The stop only moves up.",
                "There is no fixed target. Exit on the stop, at the 30-minute holding limit, or at 15:20 IST, whichever comes first. Intraday orders only.",
            ]},
            {"kind": "risk", "title": "Trade limits", "conditions": [
                "Pause new entries after 35 trades or −100 realized premium points for the day, or +1,000 realized premium points for the month across both legs.",
                "Cutoffs use gross premium points per trade. Monthly trade count is unlimited.",
            ]},
        ]

    def __init__(self, params, ctx, bar_seconds: int = 60) -> None:
        super().__init__(params, ctx, bar_seconds)
        self.arrow = ctx.broker_name == "arrow"
        if self.arrow:
            self.best_option_quote_age_ms = ARROW_BOOK_AGE_MS
            self.broker_dispatch_target_ms = 1.0
        self.day: date | None = None
        self.contracts: tuple[OptionContract, OptionContract] | None = None
        self.last_selection_attempt: datetime | None = None
        self.charts: dict[str, Chart] = {}
        self.fills: dict[str, Fill] = {}
        self.basis: PositionBasis | None = PositionBasis()
        self.basis_dirty = False
        self.prior_month_points: float | None = None
        self.watched: set[str] = set()
        self.last_closed_minute: datetime | None = None
        self.decision: tuple[OptionContract, datetime] | None = None
        self.position_key: str | None = None
        self.peak: float = 0
        self.stop: float = 0
        self.peak_bars = BarBuilder(5)
        self.exit_reason: str | None = None
        self.last_exit_attempt: datetime | None = None
        self.dropped_ticks = 0
        self.halted = False

    async def on_start(self) -> None:
        now = utcnow().astimezone(IST)
        await self._new_day(now.date())
        if self.ctx.positions or self.ctx.order_pending:
            await self._watch(now, set())
        if self.arrow:
            self.ctx.start_crossover_dispatcher(include_entries=True)

    async def _new_day(self, day: date) -> None:
        self.contracts = None
        self.last_selection_attempt = None
        self.charts.clear()
        self.last_closed_minute = None
        self.decision = None
        self.position_key = None
        self.peak = 0
        self.stop = 0
        self.peak_bars = BarBuilder(5)
        self.last_exit_attempt = None
        self.halted = self.ctx.strategy_state.get("option_arm_halt_day") == day.isoformat()
        self.fills = {order_id: (symbol, side, qty, price)
                      for order_id, symbol, side, qty, price in await self.ctx.session_order_fills(day)}
        month_start = day.replace(day=1)
        previous = await self.ctx.session_order_fills(month_start, before=day) if month_start < day else []
        prior_basis = _position_basis([(symbol, side, qty, price) for _, symbol, side, qty, price in previous])
        self.prior_month_points = prior_basis.realized if prior_basis is not None and not prior_basis.remaining else None
        self.basis_dirty = True
        self.day = day
        self.dropped_ticks = self.ctx.dropped_ticks
        self.exit_reason = None
        basis = self._current_basis()
        if self.ctx.positions and (basis is None or self.ctx.positions != {basis.symbol: basis.remaining}):
            self.exit_reason = "Recover and flatten the existing option position"
            await self._halt()
        elif self.ctx.entry_order_pending:
            await self.ctx.cancel_pending_entry("Cancel entry carried over from a previous arm session")

    def on_session_order_fill(self, order: Order) -> None:
        if self.day != order.created_at.astimezone(IST).date():
            return
        qty = order.filled_quantity or (order.quantity if order.status == OrderStatus.FILLED else 0)
        if qty <= 0:
            return
        previous = self.fills.get(order.id)
        if previous is not None and (qty < previous[2] or qty == previous[2] and order.filled_price is None):
            return
        self.fills[order.id] = order.symbol, order.side, qty, order.filled_price
        self.basis_dirty = True

    def _current_basis(self) -> PositionBasis | None:
        if self.basis_dirty:
            self.basis = _position_basis(list(self.fills.values()))
            self.basis_dirty = False
        return self.basis

    async def _halt(self) -> None:
        if self.halted:
            return
        self.halted = True
        self.decision = None
        await self.ctx.save_strategy_state({**self.ctx.strategy_state, "option_arm_halt_day": self.day.isoformat()})

    async def _watch(self, now: datetime, desired: set[str]) -> bool:
        desired = desired | self.ctx.positions.keys() | self.ctx.pending_order_symbols
        if self.ctx.held_symbol:
            desired.add(self.ctx.held_symbol)
        if desired != self.watched:
            if not await self.ctx.preselect_option_symbols(desired):
                return False
            self.watched = desired
        open_minute = now.replace(second=0, microsecond=0)
        capture_from = open_minute if now == open_minute else open_minute + MINUTE
        for symbol in desired:
            if symbol not in self.charts:
                self.charts[symbol] = Chart(capture_from)
        self.charts = {symbol: chart for symbol, chart in self.charts.items() if symbol in desired}
        return True

    async def _select_contracts(self, now: datetime) -> None:
        minute = now.replace(second=0, microsecond=0)
        if self.contracts is not None or self.last_selection_attempt == minute:
            return
        self.last_selection_attempt = minute
        try:
            chain = await self.ctx.option_contracts()
        except OrderError as exc:
            self.ctx.log(f"Waiting for the NIFTY option chain: {exc}")
            return
        expiries = sorted({c.expiry for c in chain})
        upcoming = [expiry for expiry in expiries if expiry >= now.date()]
        if not upcoming:
            return
        expiry = upcoming[0]
        puts = {c.strike: c for c in chain if c.kind == "PE" and c.expiry == expiry}
        calls = {c.strike: c for c in chain if c.kind == "CE" and c.expiry == expiry}
        selection = self.ctx.strategy_state.get("option_arm_week", {})
        if selection.get("expiry") == expiry.isoformat():
            atm = selection["atm"]
        else:
            strikes = puts.keys() & calls.keys()
            if not strikes:
                return
            # Some brokers omit expired contracts. Infer the prior scheduled weekly
            # expiry from the next listed week when the current expiry is shifted.
            prior = expiry - timedelta(days=7)
            if len(upcoming) > 1 and 5 <= (upcoming[1] - expiry).days <= 9:
                prior = upcoming[1] - timedelta(days=14)
            if selection.get("expiry"):
                expiries.append(date.fromisoformat(selection["expiry"]))
            previous = max((day for day in expiries if 4 <= (expiry - day).days <= 10), default=prior)
            try:
                days = (now.date() - previous).days
                history = await self.ctx.history("1", days=days)
            except OrderError as exc:
                self.ctx.log(f"Waiting for the expiry week's NIFTY open: {exc}")
                return
            first = next((bar for bar in history
                          if previous < bar.start.astimezone(IST).date() <= now.date()
                          and bar.start.astimezone(IST).time() == MARKET_OPEN
                          and isfinite(bar.open) and bar.open > 0), None)
            if first is None:
                return
            atm = min(strikes, key=lambda strike: (abs(strike - first.open), -strike))
        call = calls.get(atm - ITM_STRIKE_OFFSET)
        put = puts.get(atm + ITM_STRIKE_OFFSET)
        if call is None or put is None:
            return
        await self.ctx.save_strategy_state({
            **self.ctx.strategy_state, "option_arm_week": {"expiry": expiry.isoformat(), "atm": atm},
        })
        self.contracts = call, put

    def _can_enter(self) -> bool:
        basis = self._current_basis()
        return (not self.halted and not self.exit_reason and not self.ctx.positions and not self.ctx.order_pending
                and self.ctx.entry_orders_available and basis is not None and not basis.remaining
                and basis.closed_trades < DAILY_TRADE_LIMIT and basis.realized > -DAILY_LOSS
                and self.prior_month_points is not None
                and round(self.prior_month_points + basis.realized, 8) < MONTHLY_PROFIT)

    def _arm_entry(self, minute: datetime, now: datetime) -> None:
        self.decision = None
        market_open = datetime.combine(minute.date(), MARKET_OPEN, IST)
        if (self.contracts is None or not ENTRY_START <= minute.time() < LIVE_EXIT
                or minute - MINUTE < market_open + WARMUP or not self._can_enter()):
            return
        cutoff = minute + SUBMISSION_WINDOW
        if now >= cutoff:
            return
        selected, best = None, 0
        for contract in self.contracts:
            chart = self.charts.get(contract.symbol)
            body = chart.red_body_pct(minute) if chart else 0
            if body > best:
                selected, best = contract, body
        if selected is not None:
            self.decision = (selected, cutoff)

    async def _enter(self, tick: Tick, now: datetime) -> None:
        if self.decision is None:
            return
        contract, cutoff = self.decision
        if now >= cutoff:
            self.decision = None
            return
        if tick.symbol != contract.symbol or now < cutoff - SUBMISSION_WINDOW:
            return
        self.decision = None
        if not MIN_PREMIUM <= tick.price <= MAX_PREMIUM or self._order_action_pending() or not self._can_enter():
            return
        units = self.ctx.strategy_state.get("option_arm_units", {}).get(contract.kind.lower()) or contract.lot
        if not isinstance(units, int) or units <= 0 or units % contract.lot or units > MAX_UNITS:
            self.ctx.log(f"Invalid quantity for {contract.symbol}; rearm with a whole number of current lots")
            return
        if self.arrow:
            self.ctx.start_execution_trace("entry")
            self.ctx.start_opening_entry_action(self._buy, contract, units, cutoff, self.dropped_ticks)
        else:
            await self._buy(contract, units, cutoff, self.dropped_ticks)

    def _order_action_pending(self) -> bool:
        return self.arrow and (self.ctx.opening_entry_action_pending or self.ctx.opening_exit_action_pending)

    async def _buy(self, contract: OptionContract, units: int, cutoff: datetime, dropped_ticks: int) -> None:
        if not self._can_enter() or dropped_ticks != self.ctx.dropped_ticks:
            if self.arrow:
                self.ctx.discard_execution_trace("entry")
            return
        await self.ctx.buy(
            units, f"Red 1-minute {contract.kind} premium candle",
            symbol=contract.symbol, product=Product.INTRADAY, submit_before=cutoff,
            option_price_guard=MAX_PREMIUM,
            option_entry_limits=OptionEntryLimits(max_quote_age_ms=ARROW_BOOK_AGE_MS if self.arrow else 1500,
                                                 max_spread_pct=0, max_spread_points=MAX_SPREAD_POINTS,
                                                 submit_before=cutoff, stream_only=self.arrow),
        )

    async def _flatten(self, now: datetime) -> None:
        if self.exit_reason is None or self._order_action_pending():
            return
        if self.last_exit_attempt and now < self.last_exit_attempt + timedelta(seconds=1):
            return
        self.last_exit_attempt = now
        if self.arrow:
            self.ctx.start_opening_exit_action(self._send_exit)
        else:
            await self._send_exit()

    async def _send_exit(self) -> None:
        reason = self.exit_reason
        if reason is None:
            return
        if self.ctx.entry_order_pending:
            await self.ctx.cancel_pending_entry(reason)
        if self.ctx.order_pending:
            return
        for symbol, qty in list(self.ctx.positions.items()):
            if qty > 0:
                if self.arrow:
                    self.ctx.start_execution_trace("exit")
                await self.ctx.close_position(symbol, qty, reason, product=Product.INTRADAY)
        if not self.ctx.positions:
            self.exit_reason = None

    async def _advance(self, now: datetime) -> bool:
        if self.day is not None and now.date() < self.day:
            return False
        if self.day != now.date():
            await self._new_day(now.date())
        if self.ctx.dropped_ticks != self.dropped_ticks:
            self.dropped_ticks = self.ctx.dropped_ticks
            self.charts.clear()
            self.decision = None
            await self._watch(now, self.watched)
        for chart in self.charts.values():
            chart.complete(chart.bars.close_due(now))
        basis = self._current_basis()
        if self.ctx.positions:
            self._advance_position(now, basis)
        minute = now.replace(second=0, microsecond=0)
        if self.last_closed_minute is None or minute > self.last_closed_minute:
            self.last_closed_minute = minute
            self._arm_entry(minute, now)
        if now.time() >= LIVE_EXIT and (self.ctx.positions or self.ctx.entry_order_pending):
            self.exit_reason = "15:20 IST option arm square-off"
        await self._flatten(now)
        return MARKET_OPEN <= now.time() < LIVE_EXIT

    def _advance_position(self, now: datetime, basis: PositionBasis | None) -> None:
        opened = self.ctx.entry_fill_at
        key = self.ctx.entry_order_id
        if opened is None or key is None or basis is None or not basis.remaining:
            self.exit_reason = self.exit_reason or "Recover and flatten the existing option position"
            return
        if self.position_key != key:
            self.position_key = key
            saved = self.ctx.strategy_state.get("option_arm_trail", {})
            self.stop = saved["stop"] if saved.get("position") == key else 0
            self.peak = saved["peak"] if saved.get("position") == key else 0
            self.peak_bars = BarBuilder(5)
        if now >= opened + MAX_HOLD:
            self.exit_reason = self.exit_reason or "30-minute option holding limit"
        entry = basis.buy_value / basis.bought
        self.stop = max(self.stop, round(entry - INITIAL_STOP, 8))
        if bar := self.peak_bars.close_due(now):
            self.peak = max(self.peak, bar.high)
            trail = round(self.peak - TRAIL_DISTANCE, 8)
            if self.peak >= round(entry + TRAIL_ACTIVATION, 8) and trail > self.stop:
                self.stop = trail
                self.ctx.checkpoint_in_background({
                    "option_arm_trail": {"position": key, "peak": self.peak, "stop": self.stop},
                }, publish=False)

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if not await self._advance(now):
            return
        await self._select_contracts(now)
        if self.contracts is not None:
            await self._watch(now, {contract.symbol for contract in self.contracts})

    async def on_tick(self, tick: Tick) -> None:
        if not isfinite(tick.price) or tick.price <= 0:
            return
        now = tick.at.astimezone(IST)
        if not await self._advance(now):
            return
        chart = self.charts.get(tick.symbol)
        if chart is None or tick.traded_epoch is None:
            return
        trade_at = datetime.fromtimestamp(tick.traded_epoch, IST)
        if (tick.traded_epoch < chart.last_trade_epoch or trade_at > now
                or int(trade_at.timestamp()) // 5 != int(now.timestamp()) // 5):
            return
        if not self.arrow:
            if tick.traded_volume is None or tick.traded_volume <= chart.volume:
                return
            chart.volume = tick.traded_volume
        chart.last_trade_epoch = tick.traded_epoch
        trade = Tick(tick.symbol, tick.price, trade_at)
        chart.complete(chart.bars.add(trade))
        if self.ctx.symbol_position(tick.symbol) > 0:
            opened = self.ctx.entry_fill_at
            if tick.price <= self.stop:
                self.exit_reason = self.exit_reason or STOP_REASON
            elif opened is not None and tick.at >= opened and tick.traded_epoch >= int(opened.timestamp()):
                self.peak_bars.add(trade)
            await self._flatten(now)
        await self._enter(trade, now)
