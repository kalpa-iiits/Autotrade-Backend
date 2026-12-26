"""Live buy-only NIFTY option arm. One worker owns both candidate legs."""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from math import isfinite

from app.brokers import OrderError
from app.brokers.base import OptionContract
from app.core.db import utcnow
from app.orders.schemas import Order, OrderStatus, Product, Side
from app.strategies.base import MARKET_OPEN, Bar, BarBuilder, OptionEntryLimits, Strategy, Tick
from app.strategies.builtin.nifty_red_candle_short import (
    DAILY_LOSS, ENTRY_START, IST, ITM_STRIKE_OFFSET, LOSS_REASON, MINUTE,
    ROUND_TRIP_COST, STOP, STOP_REASON, TARGET, TARGET_REASON, SessionSignals,
)

OPTIONS_ARM_KEY = "nifty-green-candle-option-arm"
EXECUTION_BROKERS = ("fyers", "arrow")
LIVE_EXIT = time(15, 19)
SUBMISSION_WINDOW = timedelta(seconds=5)
ARROW_BOOK_AGE_MS = 1_000
WARM_STRIKE_RADIUS = 150
MAX_UNITS = 1800
NIFTY_SYMBOLS = ("NSE:NIFTY50-INDEX", "NSE:NIFTY 50")

Fill = tuple[str, Side, int, float | None]


@dataclass
class PositionBasis:
    realized: float = 0
    symbol: str | None = None
    bought: int = 0
    remaining: int = 0
    buy_value: float = 0
    sell_value: float = 0

    def mark(self, price: float) -> float:
        return self.realized + (self.sell_value + self.remaining * price - self.buy_value) / self.bought - ROUND_TRIP_COST / 100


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
                basis = PositionBasis(realized=basis.mark(0))
        else:
            return None
    return basis


@dataclass
class Chart:
    signals: SessionSignals
    capture_from: datetime
    bars: BarBuilder = field(default_factory=lambda: BarBuilder(60))
    last_tick: datetime | None = None

    def complete(self, bar: Bar | None) -> None:
        if bar is not None and bar.start >= self.capture_from:
            self.signals.add(bar.start, bar.open, bar.close)


class NiftyGreenCandleOptionArm(Strategy):
    name = "nifty_green_candle_option_arm"
    description = "Buy one ITM NIFTY call or put on its own green candle signal."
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
                "Use the nearest listed expiry and the call 200 strike points below ATM or the put 200 above ATM.",
                "From 09:25 IST, buy on a green one-minute option candle if either of the two most recent completed five-minute candles is green.",
                "Hold one position. If both qualify, choose the larger green one-minute body. A tie goes to PE.",
            ]},
            {"kind": "exit", "title": "Premium exits", "conditions": [
                "The app checks a 3-point stop and 40-point target from the actual entry fill.",
                "Flatten at 15:19 IST. Orders use the intraday product.",
            ]},
            {"kind": "risk", "title": "Daily loss cutoff", "conditions": [
                "At a minute close, flatten and halt at −75 net premium points across both legs.",
                "The cutoff includes 0.50 modeled points per round trip. The lot size is normalized out of the cutoff.",
            ]},
        ]

    def __init__(self, params, ctx, bar_seconds: int = 60) -> None:
        super().__init__(params, ctx, bar_seconds)
        self.arrow = ctx.broker_name == "arrow"
        if self.arrow:
            self.best_option_quote_age_ms = ARROW_BOOK_AGE_MS
            self.broker_dispatch_target_ms = 1.0
        self.day: date | None = None
        self.chain: list[OptionContract] = []
        self.charts: dict[str, Chart] = {}
        self.fills: dict[str, Fill] = {}
        self.basis: PositionBasis | None = PositionBasis()
        self.basis_dirty = False
        self.watched: set[str] = set()
        self.desired_watch: set[str] = set()
        self.last_spot_minute: datetime | None = None
        self.last_closed_minute: datetime | None = None
        self.decision: tuple[OptionContract, datetime] | None = None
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
        self.chain.clear()
        self.charts.clear()
        self.last_spot_minute = None
        self.last_closed_minute = None
        self.desired_watch.clear()
        self.decision = None
        self.last_exit_attempt = None
        self.halted = self.ctx.strategy_state.get("option_arm_halt_day") == day.isoformat()
        self.fills = {order_id: (symbol, side, qty, price)
                      for order_id, symbol, side, qty, price in await self.ctx.session_order_fills(day)}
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
                self.charts[symbol] = Chart(SessionSignals(now.date()), capture_from)
        self.charts = {symbol: chart for symbol, chart in self.charts.items() if symbol in desired}
        return True

    async def _spot_boundary(self, now: datetime, spot: float) -> None:
        minute = now.replace(second=0, microsecond=0)
        if self.last_spot_minute is not None and minute <= self.last_spot_minute:
            return
        self.last_spot_minute = minute
        self.decision = None
        if not self.chain:
            try:
                chain = await self.ctx.option_contracts()
            except OrderError as exc:
                self.ctx.log(f"Waiting for the NIFTY option chain: {exc}")
                return
            # Use the same nearest unexpired series as the weekly tester.
            expiry = min((c.expiry for c in chain if c.expiry >= now.date()), default=None)
            self.chain = [c for c in chain if c.expiry == expiry]
        puts = {c.strike: c for c in self.chain if c.kind == "PE"}
        calls = {c.strike: c for c in self.chain if c.kind == "CE"}
        strikes = puts.keys() & calls.keys()
        if not strikes:
            return
        atm = min(strikes, key=lambda strike: (abs(strike - spot), -strike))
        call_strike, put_strike = atm - ITM_STRIKE_OFFSET, atm + ITM_STRIKE_OFFSET
        desired = {c.symbol for c in self.chain
                   if abs(c.strike - (call_strike if c.kind == "CE" else put_strike)) <= WARM_STRIKE_RADIUS}
        self.desired_watch = desired
        # Warm a new band from the clock when possible. A live Arrow entry only uses
        # contracts whose subscriptions and completed candles already exist.
        if (not self.arrow or not self.watched) and not await self._watch(now, desired):
            return
        if now.time() < ENTRY_START or self.halted or self.ctx.positions or self.ctx.order_pending:
            return
        cutoff = minute + SUBMISSION_WINDOW
        if now >= cutoff:
            return
        selected, best = None, 0
        for contract in (puts.get(put_strike), calls.get(call_strike)):
            if contract is None:
                continue
            chart = self.charts.get(contract.symbol)
            if chart is None:
                continue
            chart.complete(chart.bars.close_due(now))
            body = chart.signals.qualifying_body(minute, green=True)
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
        basis = self._current_basis()
        if (self.halted or self.exit_reason or self.ctx.positions or self.ctx.order_pending
                or self._order_action_pending() or not self.ctx.entry_orders_available or basis is None or basis.remaining):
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
        if (self.halted or self.exit_reason or self.ctx.positions or self.ctx.order_pending
                or dropped_ticks != self.ctx.dropped_ticks):
            if self.arrow:
                self.ctx.discard_execution_trace("entry")
            return
        await self.ctx.buy(
            units, f"Green 1-minute {contract.kind} candle with the green 5-minute filter",
            symbol=contract.symbol, product=Product.INTRADAY, submit_before=cutoff,
            option_entry_limits=OptionEntryLimits(max_quote_age_ms=ARROW_BOOK_AGE_MS if self.arrow else 1500,
                                                 max_spread_pct=0, max_spread_points=STOP / 100,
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
            self.last_spot_minute = None
            self.decision = None
            await self._watch(now, self.watched)
        basis = self._current_basis()
        if basis is not None and basis.remaining == 0 and basis.realized <= -DAILY_LOSS / 100:
            await self._halt()
        minute = now.replace(second=0, microsecond=0)
        if self.last_closed_minute is None or minute > self.last_closed_minute:
            self.last_closed_minute = minute
            for symbol, chart in self.charts.items():
                bar = chart.bars.close_due(now)
                chart.complete(bar)
                if (bar is not None and not self.halted and basis is not None and basis.remaining > 0
                        and basis.symbol == symbol and basis.mark(bar.close) <= -DAILY_LOSS / 100):
                    self.exit_reason = LOSS_REASON
                    await self._halt()
        if now.time() >= LIVE_EXIT and (self.ctx.positions or self.ctx.entry_order_pending):
            self.exit_reason = self.exit_reason or "15:19 IST option arm square-off"
        await self._flatten(now)
        return now.weekday() < 5 and MARKET_OPEN <= now.time() < LIVE_EXIT

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if await self._advance(now) and self.arrow and self.desired_watch:
            await self._watch(now, self.desired_watch)

    async def on_tick(self, tick: Tick) -> None:
        if not isfinite(tick.price) or tick.price <= 0:
            return
        now = tick.at.astimezone(IST)
        if not await self._advance(now):
            return
        if tick.symbol == self.ctx.symbol:
            await self._spot_boundary(now, tick.price)
            return
        chart = self.charts.get(tick.symbol)
        if chart is not None and (chart.last_tick is None or now >= chart.last_tick):
            chart.last_tick = now
            chart.complete(chart.bars.add(tick))
        basis = self._current_basis()
        if basis is not None and basis.symbol == tick.symbol and self.ctx.symbol_position(tick.symbol) > 0:
            entry = basis.buy_value / basis.bought
            if tick.price <= entry - STOP / 100:
                self.exit_reason = self.exit_reason or STOP_REASON
            elif tick.price >= entry + TARGET / 100:
                self.exit_reason = self.exit_reason or TARGET_REASON
            await self._flatten(now)
        await self._enter(tick, now)
