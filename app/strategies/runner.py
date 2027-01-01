"""Runs strategy instances: feeds them ticks, checks every trade they ask for, places orders.

Each instance runs on one broker account (its owner's): it sees only that account's ticks and
order updates, and its orders go to that account's broker, with that account's rate limit.

Every running instance places real orders on its account's broker (no dry-run mode: use a
paper account to try a strategy). Safety rules, applied to every buy/sell before it's sent:
  - the broker must be connected
  - one open order at a time per instance, or per symbol for independent option legs
  - max order quantity, max absolute position, max orders per day (IST) — except for orders
    that only shrink the position (exits are never blocked by limits)
  - live orders also pause while the trade ledger has updates it couldn't save
  - options use protected limit orders: ask-based entries and spread-aware bid-based exits,
    with LTP only when depth is unavailable. Both refresh immediately; protective exits chase
    every 0.25 seconds until filled, while entries retain their time and price safeguards
A strategy that raises an exception is stopped with status "error".

Each running instance has its own tick queue and worker task, so a strategy that is slow
(placing an order, loading history) only delays itself: the broker feed, other strategies and
clients keep going. If an instance falls `strategy_queue_size` ticks behind, its oldest ticks
are dropped (counted in /health). Order updates are applied straight away. A terminal update
for the pending order also wakes the worker, so multi-leg strategies can advance immediately.
Every `strategy_clock_interval` seconds an idle instance also gets a clock event (on_clock)
through the same queue, so timed rules run even when no ticks arrive.
"""

import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, KeysView, Set
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from math import isfinite
from time import monotonic, monotonic_ns, thread_time_ns
from typing import TYPE_CHECKING
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import case, func, literal, or_, select, update
from sqlalchemy.exc import SQLAlchemyError

from app.brokers import OrderError
from app.brokers.base import Depth, OptionContract, OptionGreeks
from app.brokers.paper import PaperBroker
from app.core import db
from app.core.broker_service import BrokerService
from app.core.config import Settings
from app.core.db import utcnow
from app.core.market import in_market_hours, seconds_until_market_hours
from app.orders.models import OrderRecord
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Product, Side, moves_backwards
from app.strategies.backtest import Backtester
from app.strategies.base import ENTRY_LEDGER_PAUSED, TIMEFRAMES, OptionEntryLimits, Strategy, Tick
from app.strategies.broker_exit_reconciliation import EXIT_RECONCILIATION_SOURCE, attribute_broker_exits
from app.strategies.builtin.manual_trading import KEY as MANUAL_TRADING_KEY
from app.strategies.builtin.nifty_reference_breakout_launcher import NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY
from app.strategies.builtin.reference_line_breakout import REFERENCE_LINE_BREAKOUT_KEY
from app.strategies.deployment import Deployment
from app.strategies.instruments import ARROW_FUTURE, NIFTY_OPTION_SYMBOL, OPTION_SYMBOL, listed_option_side
from app.strategies.models import StrategyInstance, StrategySignal
from app.strategies.opening_option_pairs import (
    BROKER_STOP_REASON, OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY, PAIR_BY_LEG, RETIRED_AUTO_LEGS, SIDES,
    OpeningOptionPairs,
)
from app.strategies.opening_reference_hedges import HEDGE_KEY, NIFTY_FUTURE
from app.trades.models import Fill, Position as TradePosition

if TYPE_CHECKING:
    from app.accounts.registry import AccountRegistry

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
TERMINAL = {OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED}
OPEN_REFERENCE_DEPLOYMENTS = {OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY, *SIDES}
OPTION_TICK = Decimal("0.05")
# An option-chain response was just observed by CloudTrader and already contains executable
# bid/ask fields. Reusing that very recent book avoids a redundant depth REST round trip on
# entry. A separately streamed LTP is kept even tighter and is used only with the existing
# wider LTP protection buffer.
OPTION_CHAIN_BOOK_MAX_AGE = 2.0
OPTION_STREAM_PRICE_MAX_AGE = 1.0
MAX_REPRICE_TELEMETRY = 64
REENTRY_TRIGGER_TARGET_NS = 2_000_000
SHUTDOWN_ORDER_TIMEOUT = 10.0
SUBMISSION_STRATEGY_STATE = "submission_strategy_state"


def option_limit_price(
    price: float, side: Side, buffer_pct: float, *, tick: Decimal = OPTION_TICK,
) -> float:
    """A limit price `buffer_pct` % through `price` (above it to buy, below it to sell), on the
    instrument's tick, rounded away from the price so it remains marketable."""
    step = Decimal(str(buffer_pct)) / 100
    raw = Decimal(str(price)) * (1 + step if side == Side.BUY else 1 - step)
    ticks = (raw / tick).to_integral_value(ROUND_CEILING if side == Side.BUY else ROUND_FLOOR)
    return float(max(ticks, 1) * tick)


def option_guard_price(price: float, side: Side, *, tick: Decimal = OPTION_TICK) -> float:
    """Round a worst acceptable option-entry price inward to the exchange tick.

    A buy ceiling rounds down so it is never exceeded; a sell floor rounds up so the order
    never accepts less than the strategy validated.
    """
    raw = Decimal(str(price)) / tick
    rounding = ROUND_FLOOR if side == Side.BUY else ROUND_CEILING
    return float(max(raw.to_integral_value(rounding), 1) * tick)


def _option_tick_kwargs(inst: "RunningInstance", symbol: str) -> dict[str, Decimal]:
    size = inst.tick_size
    if (
        symbol == inst.symbol and size is not None and isfinite(size)
        and size > 0 and size != float(OPTION_TICK)
    ):
        return {"tick": Decimal(str(size))}
    return {}


def option_exit_buffer_pct(
    depth: Depth,
    base_pct: float,
    spread_multiplier: float,
    max_pct: float,
) -> float:
    """Protected exit buffer widened for the current spread, with a configured cap.

    A missing or crossed opposite side cannot describe a trustworthy spread, so it retains the
    base protection. ``max_pct`` never narrows a larger explicitly configured base.
    """
    base = max(float(base_pct), 0.0)
    cap = max(float(max_pct), base)
    bid, ask = float(depth.bid or 0), float(depth.ask or 0)
    if bid <= 0 or ask <= 0 or ask < bid:
        return base
    midpoint = (bid + ask) / 2
    if midpoint <= 0:
        return base
    spread_pct = (ask - bid) / midpoint * 100
    return min(max(base, spread_pct * max(float(spread_multiplier), 0.0)), cap)


@dataclass
class Clock:
    """A clock event in an instance's tick queue (see StrategyRunner._clock)."""
    at: datetime


@dataclass
class ExecutionTrace:
    """Monotonic execution stages, serialized only after broker submission."""
    origin_ns: int
    values: dict
    origin_label: str = "tick"
    decision_ns: int | None = None

    def mark(self, stage: str, *, at_ns: int | None = None, at: datetime | None = None) -> None:
        observed_ns = at_ns if at_ns is not None else monotonic_ns()
        observed_at = at or utcnow()
        self.values[f"{stage}_at"] = observed_at.isoformat()
        self.values[f"{self.origin_label}_to_{stage}_ms"] = round(
            (observed_ns - self.origin_ns) / 1_000_000, 3,
        )

    def annotate_pricing(self, priced: "OptionPrice", *, initial: bool = False) -> None:
        prefix = "initial_" if initial else ""
        self.values[f"{prefix}limit_price"] = priced.limit_price
        self.values[f"{prefix}price_source"] = priced.source
        self.values[f"{prefix}buffer_pct"] = round(priced.buffer_pct, 4)
        if priced.bid is not None:
            self.values[f"{prefix}bid"] = priced.bid
        if priced.ask is not None:
            self.values[f"{prefix}ask"] = priced.ask
        if priced.age_ms is not None:
            self.values[f"{prefix}bbo_age_ms"] = round(priced.age_ms, 3)
        if priced.bid_quantity is not None:
            self.values[f"{prefix}bid_quantity"] = priced.bid_quantity
        if priced.ask_quantity is not None:
            self.values[f"{prefix}ask_quantity"] = priced.ask_quantity

    def add_reprice(self, event: dict) -> None:
        self.values["reprice_count"] = int(self.values.get("reprice_count", 0)) + 1
        rows = self.values.setdefault("reprices", [])
        if len(rows) < MAX_REPRICE_TELEMETRY:
            rows.append(event)

    def snapshot(self) -> dict:
        return dict(self.values)


@dataclass(frozen=True)
class OptionPrice:
    limit_price: float
    basis: str
    source: str
    buffer_pct: float
    bid: float | None = None
    ask: float | None = None
    age_ms: float | None = None
    bid_quantity: int | None = None
    ask_quantity: int | None = None


@dataclass
class PendingSubmission:
    instance_id: int
    instance: "RunningInstance"
    symbol: str
    side: Side
    quantity: int
    order_type: OrderType
    limit_price: float | None
    closing: bool
    option_price_guard: float | None
    trace: ExecutionTrace | None
    request: PlaceOrder
    signal: StrategySignal
    order_id: str | None = None
    latest_order: Order | None = None
    submission_unknown: bool = False
    rest_error: str | None = None
    stopped: bool = False
    intent_persisted: asyncio.Future[None] | None = None
    intent_persistence_task: asyncio.Task | None = None
    prior_durability: asyncio.Future[None] | None = None
    durability_complete: asyncio.Future[None] | None = None
    durability_key: tuple[int, str] | None = None
    early_ack: asyncio.Future[Order] | None = None


@dataclass
class RecoverableStrategyState:
    """Immutable strategy checkpoint bound to one exact risk-increasing submission."""

    state: dict
    client_order_id: str
    symbol: str
    side: Side
    order_id: str | None = None


@dataclass
class OpeningOptionReentry:
    exit_order_ids: tuple[str, ...]
    client_order_id: str
    entry_order_id: str | None = None
    entry_price: float | None = None
    entry_at: datetime | None = None
    entry_received_ns: int | None = None
    new_stop_triggered: bool = False

    @property
    def exit_order_id(self) -> str:
        return self.exit_order_ids[0]


def _recovery_has_live_exposure(
    positions: dict[str, int], recovery: RecoverableStrategyState,
) -> bool:
    """Whether this non-closing submission still contributes signed exposure."""
    quantity = positions.get(recovery.symbol, 0)
    return quantity > 0 if recovery.side == Side.BUY else quantity < 0


def _stopped_entry_residual(
    signal: StrategySignal, side: Side, actual: int, account_baseline: int, maximum: int,
    *, total_filled: int | None = None,
) -> int:
    """Contain only exposure opened by the order, including an order that crosses zero."""
    snapshot = (signal.timings or {}).get(SUBMISSION_STRATEGY_STATE)
    if isinstance(snapshot, dict) and snapshot.get("signal_option") == signal.symbol:
        origin = snapshot.get("option_reversal_from")
        if type(origin) is int and (origin < 0 if side == Side.BUY else origin > 0):
            # The opposite-side portion closed the strategy's original position.
            account_baseline -= origin
            filled = maximum if total_filled is None else total_filled
            maximum = min(maximum, max(filled - abs(origin), 0))
    delta = actual - account_baseline
    return min(maximum, max(delta if side == Side.BUY else -delta, 0))


class StrategyError(ValueError):
    """A request about strategy instances that can't be done (bad params, not stopped, ...)."""


class BrokerUnavailable(StrategyError):
    """The broker couldn't be checked right now (not connected, a failed call, the ledger
    behind). Unlike a real mismatch this clears up on its own, so the instance is retried."""


class PeriodicSnapshotUnavailable(BrokerUnavailable):
    """A periodic broker snapshot failed while the account was connected."""


class BrokerStateMismatch(StrategyError):
    """The broker snapshot and the strategy ledger disagree."""


class OpeningPositionMismatch(BrokerStateMismatch):
    def __init__(
        self, symbol: str, expected: int, actual: int | None, open_sell_ids: set[str],
        ledger_fills: dict[str, int], orders: list[Order],
    ) -> None:
        super().__init__(f"Broker MARGIN position for {symbol}: strategy ledger {expected}, broker {actual}")
        self.symbol = symbol
        self.actual = actual
        self.open_sell_ids = open_sell_ids if actual is not None and actual < expected else set()
        self.ledger_fills = ledger_fills
        self.owned_order_states = self.order_states(orders)
        self.margin_buy_fills = self.coverage_buy_fills(orders)

    def order_states(self, orders: list[Order]) -> dict[str, tuple[OrderStatus, int]]:
        return {order.id: (order.status, self.filled(order)) for order in orders
                if order.id in self.ledger_fills}

    def coverage_buy_fills(self, orders: list[Order]) -> dict[str, int]:
        return {order.id: filled for order in orders if order.symbol == self.symbol
                and order.side == Side.BUY and order.product in (None, Product.DELIVERY)
                and (filled := self.filled(order)) > 0}

    @staticmethod
    def filled(order: Order) -> int:
        return order.filled_quantity or (order.quantity if order.status == OrderStatus.FILLED else 0)


class ReconciliationDeferred(BrokerUnavailable):
    """Keep the deployment armed while startup reconciliation is retried."""


class BrokerExitPending(BrokerUnavailable):
    """The broker reports flat; wait for evidence that attributes the closing fills."""

    def __init__(self, message: str, quantities: dict[str, int]) -> None:
        super().__init__(message)
        self.quantities = quantities


# An instance stopped by a temporary broker problem keeps status "error" with this note on its
# last_error, is retried with backoff (and right after its account reconnects), and is resumed
# on the next server start too. Stopping it by hand ends the retries.
RETRY_NOTE = " (retrying automatically)"
RECONCILIATION_HOLD_PREFIX = "Reconciliation hold: "
RECONCILIATION_ENTRY_PAUSED = "Broker reconciliation is pending; new entries are paused"
RECONCILIATION_HOLD_RETRY_INTERVAL = 10.0
RETRY_FIRST_DELAY = 30.0
RETRY_MAX_DELAY = 300.0
LEGACY_RECONCILIATION_ERRORS = (
    "StrategyError: Broker state mismatch",
    "Could not resume: Broker state mismatch",
)


def _retryable(exc: BaseException) -> bool:
    # Startup retries transient failures and explicitly deferred reconciliation holds.
    return isinstance(exc, BrokerUnavailable) or not isinstance(exc, StrategyError)


def _with_retry_note(message: str) -> str:
    return message[: 1024 - len(RETRY_NOTE)] + RETRY_NOTE


def _today_ist() -> date:
    return datetime.now(IST).date()


def _start_of_today_utc() -> datetime:
    return datetime.combine(_today_ist(), time.min, tzinfo=IST).astimezone(ZoneInfo("UTC"))


def signal_dict(s: StrategySignal) -> dict:
    return {
        "id": s.id, "instance_id": s.instance_id, "at": s.at.isoformat(), "symbol": s.symbol,
        "side": s.side, "quantity": s.quantity, "price": s.price, "reason": s.reason,
        "outcome": s.outcome, "message": s.message, "order_id": s.order_id,
        "timings": dict(s.timings or {}),
    }


def sized_quantity(
    config: StrategyInstance, price: float | None, lot: int = 1, *, default_to_lot: bool = False,
) -> int:
    """Units per trade under the instance's sizing: its fixed quantity (default: the code's),
    or as many whole lots as `capital_per_trade` pays for at `price`. Never above the code's
    max_order_qty / max_position. 0 when capital sizing has no price yet or can't pay for a lot."""
    if config.opening_option_lots is not None:
        units = config.opening_option_lots * lot
        return units if 0 < units <= min(config.max_order_qty, config.max_position) else 0
    if config.size_mode == "capital":
        if not config.capital_per_trade or not price or price <= 0:
            return 0
        units = int(Decimal(config.capital_per_trade) / Decimal(str(price)))
        units -= units % max(lot, 1)
    else:
        units = config.fixed_quantity or (lot if default_to_lot else config.quantity)
    return max(0, min(units, config.max_order_qty, config.max_position))


class StrategyContext:
    """What a running strategy can see and do."""

    def __init__(
        self, runner: "StrategyRunner", inst: "RunningInstance", *, manual_start: bool = False,
        broker_exit_reconciled: bool = False,
    ) -> None:
        self._runner = runner
        self._inst = inst
        self.manual_start = manual_start
        self.broker_exit_reconciled = broker_exit_reconciled
        self._opening_actions: dict[str, asyncio.Future[None]] = {}
        self._crossover_actions: asyncio.Queue[
            tuple[Callable[[], Awaitable[None]], asyncio.Future[None]]
        ] = asyncio.Queue(maxsize=1)
        self._crossover_dispatcher: asyncio.Task[None] | None = None
        self._queue_arrow_entries = False
        self._crossover_decision: tuple[int, datetime] | None = None

    @property
    def symbol(self) -> str:
        return self._inst.symbol

    @property
    def broker_name(self) -> str | None:
        service = self._runner.service(self._inst.account_id)
        return service.name if service is not None else None

    @property
    def reconciliation_error(self) -> str | None:
        return self._inst.reconciliation_error

    @property
    def position(self) -> int:
        """This instance's net quantity: >0 long, <0 short (virtual in signal mode)."""
        return self._inst.position

    @property
    def positions(self) -> dict[str, int]:
        """Filled quantity by symbol, including auxiliary hedge legs."""
        return dict(self._inst.positions)

    def symbol_position(self, symbol: str) -> int:
        return self._inst.positions.get(symbol, 0)

    def symbol_entry_fill(self, symbol: str) -> tuple[float, int] | None:
        """Average entry fill and local receipt time, retained through partial exits."""
        return self._inst.symbol_entry_fills.get(symbol)

    def symbol_order_pending(self, symbol: str) -> bool:
        return bool(
            self._runner._pending_orders_for(self._inst, symbol)
            or self._runner._unknown_submissions_for(self._inst, symbol)
        )

    @property
    def pending_order_symbols(self) -> set[str]:
        return {
            symbol for order_id in self._inst.pending_order_ids
            if (symbol := self._runner._order_symbols.get((self._inst.account_id, order_id)))
        }

    async def cancel_symbol_entry(self, symbol: str, reason: str) -> None:
        for order_id in self._runner._pending_orders_for(self._inst, symbol):
            key = (self._inst.account_id, order_id)
            if self._runner._order_closing.get(key) is False:
                await self._runner._cancel_unfilled(self._inst, order_id, reason)

    @property
    def external_long_options(self) -> KeysView[str]:
        return self._runner._external_nifty_longs.get(self._inst.id, {}).keys()

    @property
    def last_price(self) -> float | None:
        return self._inst.last_price

    @property
    def dropped_ticks(self) -> int:
        return self._inst.dropped_ticks

    @property
    def flat_confirmed_ns(self) -> int | None:
        return self._inst.flat_confirmed_ns

    @property
    def timeframe(self) -> str:
        return self._inst.config.timeframe

    @property
    def quantity(self) -> int:
        """The instance's trade size at the last price (see sized_quantity)."""
        inst = self._inst
        return sized_quantity(
            inst.config, inst.last_price, inst.lot_size,
            default_to_lot=bool(inst.strategy and inst.strategy.default_instrument_lot),
        )

    @property
    def lot_size(self) -> int:
        return self._inst.lot_size

    @property
    def max_order_quantity(self) -> int:
        return self._inst.config.max_order_qty

    def option_quantity(self, lot: int) -> int:
        """Use one current exchange lot by default, or the configured whole-lot quantity."""
        config = self._inst.config
        quantity = config.fixed_quantity or lot
        return quantity if quantity % lot == 0 and quantity <= min(
            config.max_order_qty, config.max_position,
        ) else 0

    @property
    def tick_size(self) -> float | None:
        """The instrument's minimum price step, or None when the broker does not provide it."""
        return self._inst.tick_size

    @property
    def last_fill_price(self) -> float | None:
        """Broker-reported average price of the most recently filled order."""
        return self._inst.last_fill_price

    @property
    def entry_fill_at(self) -> datetime | None:
        """Timestamp of the first fill that created the current strategy position."""
        return self._inst.entry_fill_at

    @property
    def entry_order_id(self) -> str | None:
        """Broker order ID that opened the current strategy position."""
        return self._inst.entry_order_id

    @property
    def order_pending(self) -> bool:
        """Whether an order is open or its broker submission outcome is still unknown."""
        return bool(
            self._inst.pending_order_ids or self._inst.unknown_submission_ids
        )

    @property
    def entry_order_pending(self) -> bool:
        """Whether the exact entry order is still live, including before its first fill."""
        recovery = self._inst.recoverable_strategy_state
        recovery_order_id = recovery.order_id if recovery is not None else None
        return bool(
            (
                self._inst.entry_order_id
                and self._inst.entry_order_id in self._inst.pending_order_ids
            )
            or (
                recovery_order_id
                and recovery_order_id in self._inst.pending_order_ids
            )
        )

    @property
    def entry_orders_available(self) -> bool:
        """Whether another risk-increasing order may be opened today.

        Option adapters use this before fetching contracts, Greeks, depth or quotes. The
        runner remains the final authority in ``_check``; this early signal prevents a
        strategy retry from spending broker quota after its daily order cap is exhausted.
        Position-reducing exits deliberately do not consult this property.
        """
        return (
            not self._inst.reconciliation_hold
            and self._inst.orders_today < self._inst.config.max_orders_per_day
        )

    async def cancel_pending_entry(self, reason: str) -> None:
        """Cancel this instance's open entry order after its strategy invalidates the signal.

        A terminal update may race this request; `_cancel_unfilled` safely treats that as done.
        Strategies call this only while their own entry transition is pending.
        """
        recovery = self._inst.recoverable_strategy_state
        known_entry_order_id = self._inst.entry_order_id or (
            recovery.order_id if recovery is not None else None
        )
        if recovery is not None and recovery.order_id is not None:
            order_ids = (
                [recovery.order_id]
                if recovery.order_id in self._inst.pending_order_ids
                else []
            )
        elif known_entry_order_id is not None:
            order_ids = (
                [known_entry_order_id]
                if known_entry_order_id in self._inst.pending_order_ids
                else []
            )
        else:
            # Legacy strategies/orders have no immutable entry identity. Preserve their
            # historical one-order-per-instance behavior.
            order_ids = list(self._inst.pending_order_ids)
        for order_id in order_ids:
            await self._runner._cancel_unfilled(self._inst, order_id, reason)

    async def cancel_pending_close(self, reason: str) -> None:
        """Cancel an identified protective close before attempting a replacement."""
        async with self._inst.lock:
            for order_id in tuple(self._inst.pending_order_ids):
                if self._runner._order_closing.get((self._inst.account_id, order_id)) is True:
                    await self._runner._cancel_unfilled(self._inst, order_id, reason)

    @property
    def strategy_state(self) -> dict:
        """Last durable strategy checkpoint loaded when this instance started."""
        return dict(self._inst.strategy_state)

    @property
    def recoverable_strategy_state(self) -> dict | None:
        """Pre-send state for the exact filled or still-pending entry order."""
        recovery = self._inst.recoverable_strategy_state
        if (
            recovery is None
            or not (
                (
                    recovery.order_id is not None
                    and (
                        recovery.order_id == self._inst.entry_order_id
                        or recovery.order_id in self._inst.pending_order_ids
                    )
                )
                or recovery.client_order_id in self._inst.unknown_submission_ids
                or _recovery_has_live_exposure(self._inst.positions, recovery)
            )
        ):
            return None
        return deepcopy(recovery.state)

    async def save_strategy_state(self, state: dict) -> None:
        """Persist a decision-state checkpoint. This is for transitions, not market ticks."""
        await self._runner.save_strategy_state(self._inst, state)

    @property
    def orders_today(self) -> int:
        return self._inst.orders_today

    def checkpoint_in_background(self, state: dict, *, publish: bool = True) -> None:
        patch = {key: value for key, value in state.items() if key != "opening_exit_intent"}
        self._runner.checkpoint_in_background(self._inst, patch, merge=True, publish=publish)

    @property
    def auto_option_entry_enabled(self) -> bool:
        return self._runner.opening_options.entry_enabled(self._inst.config)

    async def sync_execution(self) -> bool:
        """Replay missed broker fills and verify the strategy's execution state."""
        return await self._runner.sync_execution(self._inst)

    @property
    def trade_ledger_ready(self) -> bool:
        service = self._runner.service(self._inst.account_id)
        return bool(service and service.connected and service.records_reliable())

    def start_execution_trace(self, phase: str = "entry", *, flat_ns: int | None = None,
                              received_ns: int | None = None) -> None:
        """Mark a live entry/exit decision without performing I/O on the hot path."""
        self._runner.start_execution_trace(
            self._inst, phase=phase, flat_ns=flat_ns,
            decision=self._crossover_decision if received_ns is None else (received_ns, utcnow()),
            decision_only=received_ns is not None,
        )

    def capture_reentry_trigger(self, tick: Tick) -> None:
        """Timestamp a reclaim while leaving the outstanding exit trace alone."""
        decision_ns = monotonic_ns()
        trace = ExecutionTrace(
            tick.received_ns if tick.received_ns is not None else decision_ns,
            {"phase": "entry", "tick_received_at": tick.at.isoformat(),
             "tick_to_tick_received_ms": 0.0, "reentry": True},
            decision_ns=decision_ns,
        )
        trace.mark("trigger_detected", at_ns=decision_ns)
        if tick.received_ns is not None:
            elapsed_ns = decision_ns - tick.received_ns
            if elapsed_ns >= 0:
                self._inst.reentry_triggers_measured += 1
                late = elapsed_ns >= REENTRY_TRIGGER_TARGET_NS
                self._inst.reentry_triggers_at_or_over_2ms += int(late)
                trace.values["reentry_trigger_target_ms"] = REENTRY_TRIGGER_TARGET_NS / 1_000_000
                trace.values["reentry_trigger_target_met"] = not late
        self._inst.reentry_trigger = (tick, trace)

    def use_reentry_trigger(self, tick: Tick) -> bool:
        pending = self._inst.reentry_trigger
        self._inst.reentry_trigger = None
        if pending is None or pending[0] is not tick:
            return False
        self._inst.execution_trace = pending[1]
        return True

    def discard_execution_trace(self, phase: str | None = None) -> bool:
        """Drop an unsubmitted trace, optionally only when it belongs to ``phase``."""
        return self._runner.discard_execution_trace(self._inst, phase=phase)

    @property
    def held_symbol(self) -> str | None:
        """The auxiliary instrument held or still being bought by this instance.

        Keep it visible during a zero-fill pending entry: option adapters need the selected
        CE/PE symbol to interpret a later fill and to close it safely after a restart.
        """
        return self._inst.held_symbol if self._inst.position or self._inst.pending_order_ids else None

    def manual_buy_scope(self, side: str) -> AbstractAsyncContextManager[None]:
        return self._runner.manual_buy_scope(self._inst, side)

    async def buy(self, quantity: int | None = None, reason: str | None = None,
                  symbol: str | None = None,
                  product: Product | None = None,
                  option_price_guard: float | None = None, *,
                  option_entry_limits: OptionEntryLimits | None = None,
                  submit_before: datetime | None = None,
                  reentry_exit_order_ids: tuple[str, ...] = ()) -> StrategySignal | None:
        """Buy `symbol` (default: the instance's own symbol, whose ticks it receives)."""
        return await self._runner.request(
            self._inst, Side.BUY, quantity or self._sized(reason), reason, symbol, product,
            option_price_guard, option_entry_limits=option_entry_limits, submit_before=submit_before,
            reentry_exit_order_ids=reentry_exit_order_ids,
        )

    async def submit_paper_tick(self, side: Side, reason: str, *, target_ms: float) -> None:
        """Submit a primary-symbol order in response to a price tick on a paper account."""
        decision_ns = monotonic_ns()
        decision_cpu_ns = thread_time_ns()
        quantity = self._sized(reason) if side == Side.BUY else self.position
        await self._runner.request_paper_tick(
            self._inst, side, quantity, reason, decision_ns, decision_cpu_ns, target_ms,
        )

    async def sell(self, quantity: int | None = None, reason: str | None = None,
                   symbol: str | None = None,
                   product: Product | None = None,
                   option_price_guard: float | None = None, *,
                   option_entry_limits: OptionEntryLimits | None = None,
                   submit_before: datetime | None = None) -> StrategySignal | None:
        return await self._runner.request(
            self._inst, Side.SELL, quantity or self._sized(reason), reason, symbol, product,
            option_price_guard, option_entry_limits=option_entry_limits, submit_before=submit_before,
        )

    async def place_limit(
        self, side: Side, quantity: int, limit: float, reason: str, *,
        reduce_only: bool = False, submit_before: datetime | None = None,
    ) -> None:
        if not self._inst.strategy.manages_limit_orders:
            raise ValueError("Strategy must manage its own limit orders")
        if not isfinite(limit) or limit <= 0:
            raise ValueError("Limit price must be positive and finite")
        await self._runner.request(
            self._inst, side, quantity, reason, self.symbol, Product.INTRADAY,
            fixed_limit=limit, reduce_only=reduce_only, submit_before=submit_before,
        )

    async def cancel_managed_limits(self, reason: str) -> None:
        """Cancel the instance's limit orders and apply any fills racing cancellation."""
        inst = self._inst
        async with inst.lock:
            limit_ids = set()
            uncached_ids = set()
            for order_id in inst.pending_order_ids:
                order = self._runner._recent_orders.get((inst.account_id, order_id))
                if order is None:
                    uncached_ids.add(order_id)
                elif order.order_type == OrderType.LIMIT:
                    limit_ids.add(order_id)
            if uncached_ids:
                async with db.session() as session:
                    limit_ids.update(await session.scalars(select(OrderRecord.id).where(
                        OrderRecord.account_id == inst.account_id, OrderRecord.id.in_(uncached_ids),
                        OrderRecord.order_type == OrderType.LIMIT.value,
                    )))
            for order_id in limit_ids:
                await self._runner._cancel_unfilled(inst, order_id, reason)

    async def close_position(
        self, symbol: str, quantity: int, reason: str, *, product: Product | None = Product.INTRADAY,
        buffered: bool = False, submit_before: datetime | None = None,
    ) -> None:
        """Close a signed strategy position, rechecking that the order reduces exposure."""
        side = Side.SELL if quantity > 0 else Side.BUY
        intent = self.opening_exit_intent if side == Side.SELL and symbol == self.symbol else None
        fallback = self._opening_exit_fallback() if intent and intent.get("reason") == reason else {}
        await self._runner.request(
            self._inst, side, abs(quantity), reason, symbol, product, reduce_only=True,
            buffered_exit=buffered, **fallback, **({"submit_before": submit_before} if submit_before else {}),
        )

    async def close_unprotected_opening_position(self, quantity: int, reason: str, *, product: Product) -> None:
        """Close only owned units that have no other live sell reserved against them."""
        await self._runner.request(
            self._inst, Side.SELL, quantity, reason, self.symbol, product,
            reduce_only=True, buffered_exit=True, opening_protection=True,
            **self._opening_exit_fallback(),
        )

    async def close_released_opening_position(
        self, quantity: int, reason: str, *, overlap: bool, product: Product,
    ) -> None:
        intent = self.opening_exit_intent
        if intent is None:
            return
        cohort = intent.get("entry_order_id"), intent.get("reentry_client_order_id")

        def release_still_valid() -> bool:
            current = self.opening_exit_intent
            return (current is not None
                    and cohort == (current.get("entry_order_id"), current.get("reentry_client_order_id"))
                    and 0 < quantity <= self.opening_released_exit_quantity(overlap=overlap))

        if release_still_valid():
            await self._runner.request(
                self._inst, Side.SELL, quantity, reason, self.symbol, product,
                reduce_only=True, buffered_exit=True, opening_protection=True,
                opening_exit_release_check=release_still_valid, **self._opening_exit_fallback(),
            )

    @property
    def async_opening_option_orders(self) -> bool:
        return self._inst.config.deployment_key in SIDES and self.broker_name == "fyers"

    @property
    def legacy_opening_stop_pending(self) -> bool:
        return bool(self._inst.broker_stop_limits or self._inst.legacy_opening_stop_exit_ids)

    async def cancel_legacy_opening_stops(self) -> None:
        inst = self._inst
        for order_id in tuple(inst.broker_stop_limits.keys() | inst.legacy_opening_stop_exit_ids):
            await self._runner._cancel_unfilled(inst, order_id, "Opening-reference stop removed")

    @property
    def opening_exit_replacement_blocked(self) -> bool:
        return self._runner._opening_order_reconciliation_block(self._inst) is not None

    @property
    def broker_stop_pending(self) -> bool:
        return bool(self._inst.broker_stop_limits)

    @property
    def working_reentry_exits(self) -> tuple[str, ...]:
        inst = self._inst
        if inst.opening_reentry is not None or inst.unknown_submission_ids:
            return ()
        pending = tuple(sorted(inst.pending_order_ids))
        return pending if all(self._runner._is_opening_reentry_exit(inst, order_id)
                              for order_id in pending) else ()

    @property
    def opening_reentry(self) -> OpeningOptionReentry | None:
        return self._inst.opening_reentry

    @property
    def opening_exit_intent(self) -> dict | None:
        """Use a saved exit decision only for the exact primary or overlapping entry."""
        inst = self._inst
        intent = inst.strategy_state.get("opening_exit_intent")
        if not isinstance(intent, dict) or intent.get("symbol") != self.symbol:
            return None
        client_id = intent.get("reentry_client_order_id")
        if client_id is not None and inst.opening_reentry is not None:
            return intent if client_id == inst.opening_reentry.client_order_id else None
        return intent if inst.entry_order_id and intent.get("entry_order_id") == inst.entry_order_id else None

    def _opening_exit_fallback(self) -> dict:
        intent = self.opening_exit_intent
        if intent and (limit := intent.get("fallback_limit")) is not None:
            if type(limit) in (int, float) and isfinite(limit) and limit > 0:
                return {"opening_exit_fallback_limit": limit}
        return {}

    async def persist_opening_exit_intent(self, reason: str, *, overlap: bool = False,
                                          fallback_limit: float | None = None,
                                          replacement_order_id: str | None = None) -> bool:
        """Record a decision before releasing the native stop that covers it."""
        inst = self._inst
        reentry = inst.opening_reentry if overlap else None
        entry_id = reentry.entry_order_id if reentry is not None else inst.entry_order_id
        if not entry_id and reentry is None:
            return False
        current = self.opening_exit_intent
        client_id = reentry.client_order_id if reentry is not None else None
        replacements = {}
        if current and current.get("reason") == reason and current.get("reentry_client_order_id") == client_id:
            if current.get("entry_order_id") in (None, entry_id):
                if fallback_limit is None:
                    fallback_limit = current.get("fallback_limit")
                replacements.update(current.get("stop_replacements") or {})
        if replacement_order_id and (remaining := inst.opening_pending_sell_remaining.get(replacement_order_id, 0)):
            replacements[replacement_order_id] = remaining + inst.filled.get(replacement_order_id, 0)
        intent = {"symbol": self.symbol, "entry_order_id": entry_id, "reentry_client_order_id": client_id,
                  "reason": reason, "fallback_limit": fallback_limit, "stop_replacements": replacements}
        if current == intent:
            return True
        committed = await asyncio.shield(self._runner.checkpoint_in_background(
            inst, {"opening_exit_intent": intent}, merge=True, publish=False,
        ))
        if not committed:
            return False
        return self.opening_exit_intent == intent

    def complete_opening_reentry(self) -> bool:
        """Adopt the new buy's basis once the old exposure and order risk are gone."""
        inst = self._inst
        overlap = inst.opening_reentry
        if (overlap is None or overlap.entry_order_id is None or inst.unknown_submission_ids
                or inst.pending_order_ids.intersection(overlap.exit_order_ids)
                or inst.pending_order_ids - inst.broker_stop_limits.keys()):
            return False
        bought = inst.filled.get(overlap.entry_order_id, 0)
        if inst.position != bought or bought and overlap.entry_price is None:
            return False
        if bought:
            inst.symbol_entry_fills[inst.symbol] = (overlap.entry_price, monotonic_ns())
            inst.entry_order_id = overlap.entry_order_id
            inst.entry_fill_at = overlap.entry_at
        inst.opening_reentry = None
        return True

    def clear_flat_opening_reentry(self) -> bool:
        overlap = self._inst.opening_reentry
        if (overlap is None or overlap.entry_order_id is None
                or self.position or self.order_pending or self.opening_entry_action_pending):
            return False
        self._inst.opening_reentry = None
        return True

    async def cancel_opening_reentry_orders(self, reason: str) -> None:
        """Clear the old orders before an exit of the combined position."""
        inst = self._inst
        overlap = inst.opening_reentry
        if overlap is None:
            return
        for order_id in self._runner._pending_orders_for(inst, self.symbol):
            closing = self._runner._order_closing.get((inst.account_id, order_id))
            if closing is False:
                await self._runner._cancel_unfilled(inst, order_id, reason)
            elif closing is True and (order_id in inst.broker_stop_limits
                                      or order_id in overlap.exit_order_ids):
                if self.opening_exit_replacement_blocked or not await self._prepare_opening_exit_replacement(
                    reason, overlap=True, replacement_order_id=order_id,
                ):
                    return
                if not await self._runner._cancel_unfilled(inst, order_id, reason, require_opening_exit_clear=True):
                    return

    @property
    def opening_reentry_old_quantity(self) -> int:
        overlap = self._inst.opening_reentry
        if overlap is None:
            return 0
        return max(self.position - self._inst.filled.get(overlap.entry_order_id, 0), 0)

    @property
    def opening_reentry_old_broker_stop_pending(self) -> bool:
        inst = self._inst
        return any(order_id in inst.broker_stop_limits for order_id in inst.opening_reentry.exit_order_ids)

    @property
    def opening_reentry_unprotected_new_quantity(self) -> int:
        inst = self._inst
        overlap = inst.opening_reentry
        ordered = sum(inst.opening_pending_sell_remaining.get(order_id, 0)
                      for order_id in inst.broker_stop_limits if order_id not in overlap.exit_order_ids)
        return max(inst.filled.get(overlap.entry_order_id, 0) - ordered, 0)

    @property
    def opening_unreserved_sell_quantity(self) -> int:
        return self._runner._opening_unreserved_sell_quantity(self._inst)

    def opening_released_exit_quantity(self, *, overlap: bool) -> int:
        """Only replace units released by a terminal order in the same exit cohort."""
        intent = self.opening_exit_intent
        if not intent or overlap != bool(intent.get("reentry_client_order_id")) or not self._opening_exit_fallback():
            return 0
        inst = self._inst
        released = sum(
            max(quantity - inst.filled.get(order_id, 0), 0)
            for order_id, quantity in (intent.get("stop_replacements") or {}).items()
            if order_id not in inst.pending_order_ids and order_id not in inst.opening_pending_sell_remaining
            and order_id not in inst.broker_stop_limits
        )
        if not overlap and inst.opening_reentry is not None:
            released = min(released, self.opening_reentry_old_quantity)
        return min(released, self.opening_unreserved_sell_quantity)

    @property
    def opening_entry_order_pending(self) -> bool:
        return bool(self._inst.opening_pending_buy_ids)

    @property
    def opening_ema_entry_pending(self) -> bool:
        return any(self._runner._order_closing.get((self._inst.account_id, order_id)) is False
                   for order_id in self._inst.pending_order_ids)

    @property
    def opening_entry_action(self) -> asyncio.Future[None] | None:
        return self._opening_actions.get("entry")

    @property
    def opening_entry_action_pending(self) -> bool:
        return self.opening_entry_action is not None

    @property
    def opening_exit_action(self) -> asyncio.Future[None] | None:
        return self._opening_actions.get("exit")

    @property
    def opening_exit_action_pending(self) -> bool:
        return self.opening_exit_action is not None

    def start_opening_exit_action(
        self, action: Callable[..., Awaitable[object]], *args, wake_on_finish: bool = True,
    ) -> None:
        self._start_opening_action("exit", action, *args, wake_on_finish=wake_on_finish)

    def _start_eager_order_action(
        self, action: Coroutine[None, None, object], *, name: str,
    ) -> asyncio.Task:
        return asyncio.Task(
            action, loop=asyncio.get_running_loop(), name=f"{name}-{self._inst.id}", eager_start=True,
        )

    async def run_arrow_order_action(self, action: Coroutine[None, None, object]) -> None:
        """Start inline until the first await while keeping the caller's order sequence."""
        if self.broker_name == "arrow" and hasattr(asyncio, "eager_task_factory"):
            await self._start_eager_order_action(action, name="arrow-order")
        else:
            await action

    def start_crossover_dispatcher(self, *, include_entries: bool = False) -> None:
        self._queue_arrow_entries = include_entries
        if self._crossover_dispatcher is not None:
            return
        # One lane per instance. Crossover uses a separate instance per leg, while the
        # Green-Candle Arm shares one lane across both candidates.
        self._crossover_dispatcher = asyncio.create_task(
            self._dispatch_crossover_actions(), name=f"crossover-arm-{self._inst.id}",
        )

    async def _dispatch_crossover_actions(self) -> None:
        while True:
            action, done = await self._crossover_actions.get()
            try:
                await action()
            except asyncio.CancelledError:
                done.cancel()
                raise
            else:
                if not done.done():
                    done.set_result(None)
            finally:
                self._crossover_actions.task_done()

    def start_opening_entry_action(
        self, action: Callable[..., Awaitable[object]], *args, **kwargs,
    ) -> None:
        """Let exact fills and protective work run while a BUY's acknowledgement is pending."""
        self._start_opening_action("entry", action, *args, **kwargs)

    def _start_opening_action(
        self, name: str, action: Callable[..., Awaitable[object]], *args, wake_on_finish: bool = True, **kwargs,
    ) -> None:
        if name in self._opening_actions:
            return
        inst = self._inst

        async def run_action() -> None:
            try:
                await action(*args, **kwargs)
            except Exception:
                log.exception("Strategy %s: opening %s action failed", inst.id, name)
            finally:
                if name == "exit":
                    self._crossover_decision = None
                self._opening_actions.pop(name, None)
                if wake_on_finish and self._runner.running.get(inst.id) is inst and inst.ticks.empty():
                    inst.enqueue(Clock(utcnow()))

        if self._crossover_dispatcher is not None and (name == "exit" or self._queue_arrow_entries):
            if name == "exit":
                self._crossover_decision = (monotonic_ns(), utcnow())
            loop = asyncio.get_running_loop()
            done = loop.create_future()
            self._opening_actions[name] = done
            if self._runner.settings.crossover_eager_actions and hasattr(asyncio, "eager_task_factory"):
                # Reserve the action slot before entering the coroutine. If it finishes
                # synchronously, run_action has already cleared the reservation.
                task = self._start_eager_order_action(run_action(), name="crossover-arm")
                if not task.done():
                    self._opening_actions[name] = task
            else:
                self._crossover_actions.put_nowait((run_action, done))
        else:
            self._opening_actions[name] = asyncio.create_task(run_action())

    async def stop_opening_entry_action(self) -> None:
        dispatcher, self._crossover_dispatcher = self._crossover_dispatcher, None
        if dispatcher is not None:
            dispatcher.cancel()
        tasks = tuple(self._opening_actions.values())
        for task in tasks:
            task.cancel()
        if dispatcher is not None:
            await asyncio.gather(dispatcher, return_exceptions=True)
        await asyncio.gather(*tasks, return_exceptions=True)
        while not self._crossover_actions.empty():
            self._crossover_actions.get_nowait()
            self._crossover_actions.task_done()
        self._opening_actions.clear()
        self._crossover_decision = None

    @property
    def broker_stop_triggered(self) -> bool:
        return bool(self._inst.broker_stop_triggered_ids)

    def take_broker_stop_fill(self) -> tuple[float, float] | None:
        fill = self._inst.broker_stop_fill
        self._inst.broker_stop_fill = None
        return fill

    async def _fresh_opening_exit_depth(self) -> Depth | None:
        max_age = self._runner.settings.option_exit_stream_bbo_max_age

        def usable(depth: Depth | None) -> bool:
            return (depth is not None and isfinite(depth.bid) and depth.bid > 0
                    and (depth.age_ms is None or 0 <= depth.age_ms <= max_age * 1000))

        depth = await self._runner._stream_depth(self._inst.account_id, self.symbol, max_age=max_age)
        if usable(depth):
            return depth
        try:
            async with asyncio.timeout(max_age):
                depth = await self._runner._depth(self._inst.account_id, self.symbol, stream_max_age=max_age)
        except TimeoutError:
            return None
        return depth if usable(depth) else None

    async def _prepare_opening_exit_replacement(self, reason: str, *, overlap: bool = False,
                                               below_limit: float | None = None,
                                               replacement_order_id: str | None = None) -> Depth | None:
        depth = await self._fresh_opening_exit_depth()
        if depth is None or below_limit is not None and depth.bid >= below_limit:
            return None
        tick = _option_tick_kwargs(self._inst, self.symbol).get("tick", OPTION_TICK)
        limit = option_limit_price(
            depth.bid, Side.SELL, self._runner.settings.opening_option_exit_limit_buffer_pct, tick=tick,
        )
        quote_observed = monotonic() - (depth.age_ms or 0) / 1000
        if not await self.persist_opening_exit_intent(
            reason, overlap=overlap, fallback_limit=limit, replacement_order_id=replacement_order_id,
        ):
            return None
        if monotonic() - quote_observed > self._runner.settings.option_exit_stream_bbo_max_age:
            depth = await self._fresh_opening_exit_depth()
            if depth is None or depth.bid < limit or below_limit is not None and depth.bid >= below_limit:
                return None
        return depth

    async def release_broker_stop(self, reason: str, *, bid_below_limit: bool,
                                  order_ids: tuple[str, ...] | None = None) -> bool:
        """Wait for the stop's terminal state before giving a different sell ownership."""
        if order_ids is None and self._inst.opening_reentry is not None:
            order_ids = self._inst.opening_reentry.exit_order_ids
        limits = {key: limit for key, limit in self._inst.broker_stop_limits.items()
                  if order_ids is None or key in order_ids}
        if not limits:
            return True
        if self.opening_exit_replacement_blocked:
            return False
        released = False
        for key in limits:
            prepared = await self._prepare_opening_exit_replacement(
                reason, below_limit=limits[key] if bid_below_limit else None, replacement_order_id=key,
            )
            if prepared is None:
                continue
            if not await self._runner._cancel_unfilled(self._inst, key, reason, require_opening_exit_clear=True):
                return False
            released = True
        return released

    async def basket(self, legs: list[dict], reason: str | None = None) -> list[StrategySignal]:
        """Place related strategy legs in one broker request when that broker supports it."""
        return await self._runner.request_basket(self._inst, legs, reason)

    @property
    def crash_safe_basket_available(self) -> bool:
        """Whether basket placement has the same per-leg ownership guarantees as single orders."""
        service = self._runner.service(self._inst.account_id)
        # Paper fills are atomic inside this process. Live baskets stay disabled until their
        # broker API exposes independently reconcilable client ids for every leg.
        return bool(service is not None and service.name == "paper")

    async def option_contracts(self) -> list[OptionContract]:
        """Options listed on the instance's symbol, from its broker."""
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")
        return await service.require().get_option_contracts(self.symbol)

    async def launch_reference_breakouts(
        self, pairs: dict[int, tuple[OptionContract, OptionContract]], *, opening_day: date | None = None,
    ) -> None:
        await self._runner.launch_reference_breakouts(self._inst, pairs, opening_day=opening_day)

    async def listed_nifty_option(self, symbol: str) -> OptionContract | None:
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")
        catalogue = await service.require().get_option_catalogue()
        return next((contract for contract in catalogue.get("NIFTY", ()) if contract.symbol == symbol), None)

    async def option_session_opens(self, symbols: list[str]) -> dict[str, float]:
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")
        return await service.require().get_session_opens(symbols)

    async def filled_entry_counts(self, reason: str, day: date) -> dict[str, int]:
        """Count distinct entry orders with any fill, including partial fills."""
        start = datetime.combine(day, time.min, IST)
        async with db.session() as s:
            rows = await s.execute(
                select(OrderRecord.symbol, func.count(OrderRecord.id.distinct()))
                .join(StrategySignal, (StrategySignal.order_id == OrderRecord.id)
                      & (OrderRecord.account_id == self._inst.account_id))
                .where(
                    StrategySignal.instance_id == self._inst.id,
                    StrategySignal.reason == reason,
                    OrderRecord.filled_quantity > 0,
                    OrderRecord.created_at >= start,
                    OrderRecord.created_at < start + timedelta(days=1),
                )
                .group_by(OrderRecord.symbol)
            )
            return dict(rows.all())

    async def paper_session_fills(self, day: date, *, entry_side: Side = Side.SELL) -> tuple[list[Fill], int]:
        """Recover this strategy's fills and the current simulated position for its symbol."""
        service = self._runner.service(self._inst.account_id)
        if service is None or service.name != "paper":
            raise OrderError("This strategy requires a paper account")
        start = datetime.combine(day, time.min, IST)
        orders = select(StrategySignal.order_id).where(
            StrategySignal.instance_id == self._inst.id, StrategySignal.outcome == "placed",
        )
        query = select(Fill).where(
            Fill.account_id == self._inst.account_id, Fill.symbol == self.symbol,
            Fill.order_id.in_(orders),
        )
        async with db.session() as session:
            prior = await session.scalar(query.where(Fill.filled_at < start)
                                         .order_by(Fill.filled_at.desc(), Fill.id.desc()).limit(1))
            current = list(await session.scalars(
                query.where(Fill.filled_at >= start, Fill.filled_at < start + timedelta(days=1))
                .order_by(Fill.filled_at, Fill.id)
            ))
        positions = await service.require().get_positions()
        quantity = sum(p.quantity for p in positions if p.symbol == self.symbol)
        return ([prior] if prior is not None and prior.side == entry_side.value else []) + current, quantity

    async def session_order_fills(self, day: date) -> list[tuple[str, str, Side, int, float | None]]:
        """Recover cumulative fills for orders owned by this strategy in the IST session."""
        start = datetime.combine(day, time.min, IST)
        end = start + timedelta(days=1)
        owned = select(StrategySignal.order_id).where(StrategySignal.instance_id == self._inst.id)
        async with db.session() as session:
            rows = (await session.execute(
                select(OrderRecord.id, OrderRecord.symbol, OrderRecord.side,
                       OrderRecord.filled_quantity, OrderRecord.filled_price)
                .where(OrderRecord.account_id == self._inst.account_id, OrderRecord.id.in_(owned),
                       OrderRecord.created_at >= start, OrderRecord.created_at < end,
                       OrderRecord.filled_quantity > 0)
                .order_by(OrderRecord.created_at, OrderRecord.id)
            )).all()
        return [(order_id, symbol, Side(side), quantity, float(price) if price is not None else None)
                for order_id, symbol, side, quantity, price in rows]

    async def broker_position_quantity(self, symbol: str, product: Product) -> int:
        """Read the exact broker product position before submitting a closing order."""
        service = self._runner.service(self._inst.account_id)
        broker = service.broker if service is not None else None
        if broker is None or not (lookup := getattr(broker, "get_position_quantity", None)):
            raise OrderError("The connected broker does not provide exact product positions")
        return await lookup(symbol, product)

    async def verified_closing_product(self, symbol: str) -> Product:
        """Recover the broker product for an exclusively owned open position."""
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")
        broker = service.require()
        try:
            async with asyncio.timeout(4):
                snapshot = await asyncio.gather(broker.get_positions(), broker.get_orders())
                return await self._runner._confirm_held_close(self._inst, service, snapshot, symbol, None)
        except (BrokerStateMismatch, BrokerUnavailable, TimeoutError) as exc:
            raise OrderError(f"Could not verify the closing product for {symbol}: {exc}") from exc

    async def wait_for_arrow_close_record(self, symbol: str, deadline_ns: int) -> bool:
        """Let the terminal close reach the ledger before sending an Arrow reversal."""
        service = self._runner.service(self._inst.account_id)
        if service is None or service.broker is None:
            return False
        remaining = (deadline_ns - monotonic_ns()) / 1e9
        if remaining <= 0:
            return False
        try:
            async with asyncio.timeout(remaining):
                await service.broker._drain_order_updates()
                tail = self._runner._intent_persistence_tails.get((self._inst.account_id, symbol))
                if tail is not None:
                    await asyncio.shield(tail)
        except TimeoutError:
            return False
        return service.records_reliable()

    async def option_greeks(self, expiry: date):
        """Live option Greeks for the instance's underlying and selected expiry."""
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")
        rows = await service.require().get_option_greeks(self.symbol, expiry)
        if self._inst.strategy and self._inst.strategy.low_latency_option_pricing:
            self._runner._remember_option_books(self._inst.account_id, rows)
        return rows

    async def warm_option_greeks(
        self, expiry: date, daily_limit: int, request_started=None,
    ):
        """Background-only Greeks with a durable permit before every physical API request.

        The ordinary ``option_greeks`` method deliberately has no permit callback, so a real
        trigger bypasses warm-up quota persistence and remains on the broker hot path.
        """
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")

        async def permit() -> None:
            await service.reserve_option_chain_request(daily_limit)
            if request_started is not None:
                request_started()

        rows = await service.require().get_option_greeks(
            self.symbol, expiry, request_permit=permit,
        )
        if self._inst.strategy and self._inst.strategy.low_latency_option_pricing:
            self._runner._remember_option_books(self._inst.account_id, rows)
        return rows

    async def preselect_option_symbols(self, symbols: set[str]) -> bool:
        """Keep likely entry options subscribed so their live BBO is ready at the trigger."""
        return await self._runner.set_preselected_option_symbols(self._inst, symbols)

    def option_chain_warm_available(self, daily_limit: int) -> bool:
        """Whether this account has not yet observed its durable warm quota as exhausted."""
        service = self._runner.service(self._inst.account_id)
        return bool(service and service.option_chain_warm_available(daily_limit))

    async def quote(self, symbol: str) -> float | None:
        """Last traded price for an auxiliary instrument such as the held option."""
        return await self._runner._quote(self._inst.account_id, symbol)

    def opening_reference_hedge_targets(self) -> dict[str, int]:
        return self._runner.opening_reference_hedge_targets(self._inst.account_id)

    def opening_option_reference_body(self, day: date) -> tuple[float, float] | None:
        return self._runner.opening_options.reference_body(self._inst.account_id, self.symbol, day)

    def live_ema_basket(self, day: date):
        from app.strategies.builtin.nifty_opening_ema_auto import LiveEmaBasket

        key = (self._inst.account_id, PAIR_BY_LEG[self._inst.config.deployment_key], day)
        baskets = self._runner.opening_options.ema_baskets
        if key not in baskets:
            baskets[key] = LiveEmaBasket()
        return baskets[key]

    async def opening_ema_fills(self, day: date) -> dict:
        from app.strategies.builtin.nifty_opening_ema_auto import FillSummary

        start = datetime.combine(day, time.min, IST)
        async with db.session() as session:
            rows = (await session.execute(
                select(OrderRecord.id, OrderRecord.side, OrderRecord.filled_quantity,
                       OrderRecord.filled_price, StrategySignal.reason)
                .join(StrategySignal, StrategySignal.order_id == OrderRecord.id)
                .where(StrategySignal.instance_id == self._inst.id, StrategySignal.outcome == "placed",
                       OrderRecord.account_id == self._inst.account_id, OrderRecord.symbol == self.symbol,
                       StrategySignal.at >= start, StrategySignal.at < start + timedelta(days=1))
                .order_by(StrategySignal.at, StrategySignal.id)
            )).all()
            fills = (await session.execute(
                select(Fill.order_id, Fill.quantity, Fill.price)
                .where(Fill.account_id == self._inst.account_id, Fill.order_id.in_([row[0] for row in rows]))
                .order_by(Fill.filled_at, func.length(Fill.id), Fill.id)
            )).all() if rows else []
        parts: dict[str, list[tuple[int, float]]] = {}
        for order_id, units, price in fills:
            parts.setdefault(order_id, []).append((units, float(price)))
        return {
            order_id: FillSummary(
                Side(side), units or 0, float(price) if price is not None else None, reason,
                tuple(parts.get(order_id, ())) if sum(qty for qty, _ in parts.get(order_id, ())) == units else (),
            )
            for order_id, side, units, price, reason in rows
        }

    def opening_hedge_spot(self, now: datetime) -> float | None:
        service = self._runner.service(self._inst.account_id)
        if service is None or not service.connected or service.broker is None:
            return None
        snapshot = service.broker.stream_index_snapshot(self.symbol)
        if snapshot is None:
            return None
        spot, traded_epoch = snapshot
        return spot if 0 <= now.timestamp() - traded_epoch <= 15 else None

    async def opening_hedge_broker_book(self) -> tuple[dict[str, int], set[str]]:
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")
        broker = service.require()
        async with asyncio.timeout(5):
            positions, orders = await asyncio.gather(broker.get_positions(), broker.get_orders())
        delivery: dict[str, int] = {}
        for position in positions:
            if position.product == Product.DELIVERY:
                delivery[position.symbol] = delivery.get(position.symbol, 0) + position.quantity
        open_symbols = {
            order.symbol for order in orders
            if order.status not in TERMINAL and order.product in (None, Product.DELIVERY)
        }
        return delivery, open_symbols

    async def executable_quote(self, symbol: str, side: str):
        """Fresh executable option price, timestamped when the broker response is observed."""
        depth = await self._runner._depth(self._inst.account_id, symbol)
        price = (depth.bid if side == "SELL" else depth.ask) if depth is not None else None
        if not price or price <= 0:
            return None
        # Avoid a runner-level import cycle during module discovery.
        from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import QuoteSnapshot
        return QuoteSnapshot(
            float(price), utcnow(), "depth", bid=float(depth.bid), ask=float(depth.ask),
        )

    async def stream_executable_quote(self, symbol: str, side: str,
                                      max_age_seconds: float):
        """Fresh WebSocket BBO only; never fall back to REST on a latency-sensitive trigger."""
        depth = await self._runner._stream_depth(
            self._inst.account_id, symbol, max_age=max_age_seconds,
        )
        price = (depth.bid if side == "SELL" else depth.ask) if depth is not None else None
        if not price or price <= 0:
            return None
        from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import QuoteSnapshot
        return QuoteSnapshot(
            float(price), utcnow(), depth.source or "stream",
            bid=float(depth.bid), ask=float(depth.ask),
        )

    def has_fresh_stream_bbo(self, max_age_ms: float) -> bool:
        service = self._runner.service(self._inst.account_id)
        if service is None or not service.connected or service.broker is None:
            return False
        depth = service.broker.stream_depth_snapshot(self.symbol, max_age=max_age_ms / 1_000)
        return bool(depth and depth.source == "stream" and self._runner._fresh_option_bbo(depth, max_age_ms))

    async def latest_option_fill(self, symbol: str, after: datetime) -> float | None:
        """Most recent completed sell fill for this instance's option audit trail."""
        async with db.session() as s:
            value = await s.scalar(
                select(OrderRecord.filled_price)
                .join(
                    StrategySignal,
                    (StrategySignal.order_id == OrderRecord.id)
                    & (OrderRecord.account_id == self._inst.account_id),
                )
                .where(
                    StrategySignal.instance_id == self._inst.id,
                    OrderRecord.symbol == symbol,
                    OrderRecord.side == Side.SELL.value,
                    OrderRecord.status == OrderStatus.FILLED.value,
                    OrderRecord.updated_at >= after,
                )
                .order_by(OrderRecord.updated_at.desc())
                .limit(1)
            )
        return float(value) if value is not None else None

    def _sized(self, reason: str | None) -> int:
        quantity = self.quantity
        cfg = self._inst.config
        if quantity == 0 and cfg.size_mode == "capital":
            self.log(f"skipped ({reason or 'entry'}): ₹{cfg.capital_per_trade} per trade doesn't buy one lot "
                     f"of {self.symbol} at {self._inst.last_price}")
        return quantity

    async def exit(self, reason: str | None = None, product: Product | None = None) -> None:
        """Flatten the position."""
        if self.position > 0:
            await self.sell(self.position, reason, product=product)
        elif self.position < 0:
            await self.buy(-self.position, reason, product=product)

    async def history(self, resolution: str = "D", days: int = 30, *,
                      symbol: str | None = None) -> list:
        """Candles for this symbol over the last `days` calendar days (oldest first), from the
        broker. Raises OrderError if the broker isn't connected or has no history."""
        today = datetime.now(IST).date()
        service = self._runner.service(self._inst.account_id)
        if service is None:
            raise OrderError("Broker account not available")
        broker = service.require()
        return await broker.get_history(symbol or self.symbol, resolution, today - timedelta(days=days), today)

    async def five_second_history(self, start: date, end: date, *, symbol: str | None = None) -> list:
        from app.strategies.nifty_spot_seconds import fyers_history_symbol

        broker = self._runner.accounts.five_second_history_broker(self._inst.account_id)
        return await broker.get_backtest_execution_history(fyers_history_symbol(symbol or self.symbol), start, end)

    def log(self, message: str, *, level: int = logging.INFO) -> None:
        log.log(level, "[strategy %s %s] %s", self._inst.id, self._inst.config.label, message)


class RunningInstance:
    def __init__(self, config: StrategyInstance, queue_size: int = 1000) -> None:
        self.config = config
        self.id = config.id
        self.account_id = config.account_id
        self.symbol = config.symbol
        self.strategy: Strategy | None = None
        self.position = 0
        self.positions: dict[str, int] = {}
        self.symbol_entry_fills: dict[str, tuple[float, int]] = {}
        self.pending_primary_fill_averages: dict[str, float] = {}
        self.execution_revision = 0
        self.reconciliation_error: str | None = None
        self.reconciliation_hold = False
        self.opening_position_error: str | None = None
        self.opening_position_needs_audit = False
        self.published_reconciliation_error: str | None = None
        self.last_price: float | None = None
        self.lot_size = 1  # the instrument's trading lot, for capital sizing
        self.tick_size: float | None = None
        self.last_fill_price: float | None = None
        self.entry_fill_at: datetime | None = None
        self.entry_order_id: str | None = None
        self.recoverable_strategy_state: RecoverableStrategyState | None = None
        self.held_symbol: str | None = None  # another instrument it bought (an option), if any
        # Likely CE/PE entries selected by a warm option-chain snapshot. These are watched before
        # entry so the broker's streamed bid/ask is already available on a boundary touch.
        self.preselected_option_symbols: set[str] = set()
        self.current_tick_received_ns: int | None = None
        self.current_tick_received_at: datetime | None = None
        self.flat_confirmed_ns: int | None = None
        self.execution_trace: ExecutionTrace | None = None
        self.reentry_trigger: tuple[Tick, ExecutionTrace] | None = None
        self.reentry_triggers_measured = 0
        self.reentry_triggers_at_or_over_2ms = 0
        self.execution_traces_by_order: dict[str, ExecutionTrace] = {}
        self.strategy_state: dict = dict(config.strategy_state or {})
        self.pending_order_ids: set[str] = set()
        self.broker_stop_limits: dict[str, float] = {}
        self.broker_stop_triggered_ids: set[str] = set()
        self.legacy_opening_stop_exit_ids: set[str] = set()
        self.opening_pending_buy_ids: set[str] = set()
        self.opening_pending_sell_remaining: dict[str, int] = {}
        self.broker_stop_fill: tuple[float, float] | None = None
        self.opening_reentry: OpeningOptionReentry | None = None
        # A transport failure after sending is not a rejection. Block another strategy request
        # until the same client id is found/retried, so an exit can never be duplicated.
        self.unknown_submission_ids: set[str] = set()
        self.filled: dict[str, int] = {}  # order id -> filled qty already counted
        self._orders_day = _today_ist()
        self._orders_count = 0
        self.lock = asyncio.Lock()
        self.ticks: asyncio.Queue[Tick | Clock] = asyncio.Queue(queue_size)
        self.worker: asyncio.Task | None = None
        self.clock: asyncio.Task | None = None
        self.dropped_ticks = 0

    @property
    def pending_order_id(self) -> str | None:
        """Compatibility view for code and tests that expect at most one pending order."""
        return next(iter(self.pending_order_ids), None)

    @pending_order_id.setter
    def pending_order_id(self, value: str | None) -> None:
        self.pending_order_ids = {value} if value is not None else set()

    def enqueue(self, tick: Tick | Clock) -> None:
        if self.ticks.full():
            # Behind: the oldest tick matters least.
            self.ticks.get_nowait()
            self.ticks.task_done()
            self.dropped_ticks += 1
            if self.dropped_ticks % 100 == 1:
                log.warning("Strategy %s is falling behind; %d ticks dropped", self.id, self.dropped_ticks)
        self.ticks.put_nowait(tick)

    @property
    def orders_today(self) -> int:
        """Orders counted against max_orders_per_day. Starts again at 0 each IST day, also
        for an instance that keeps running past midnight."""
        return self._orders_count if self._orders_day == _today_ist() else 0

    @orders_today.setter
    def orders_today(self, value: int) -> None:
        self._orders_day, self._orders_count = _today_ist(), value


class StrategyRunner:
    def __init__(self, accounts: "AccountRegistry", settings: Settings):
        self.accounts = accounts
        self.settings = settings
        self.running: dict[int, RunningInstance] = {}
        # Taken out of `running` but status not yet saved: drain() must still wait for these.
        self._stopping: dict[int, RunningInstance] = {}
        self.deployments: dict[str, Deployment] = {}
        self.opening_options = OpeningOptionPairs(self)
        self.backtester = Backtester()  # the strategy pages' performance reports
        # (account id, order id) -> instance that placed it. Order ids are only unique per account.
        self._order_owner: dict[tuple[int, str], int] = {}
        # Retain the exact instance while an order is live. A manual stop removes it from
        # ``running``, but its already-submitted protective exit must still be chased/applied.
        self._order_instances: dict[tuple[int, str], RunningInstance] = {}
        self._order_closing: dict[tuple[int, str], bool] = {}
        self._stop_fill_baseline: dict[tuple[int, str], int] = {}
        self._containment_tasks: dict[tuple[int, str], asyncio.Task] = {}
        self._containment_task_symbols: dict[tuple[int, str], tuple[int, str]] = {}
        # Exactly one path may flatten a stopped entry fill: either its retained live callback or
        # restart recovery. Claims are process-lifetime tombstones because a very late duplicate
        # terminal callback must not create a second close after the first one completed.
        self._containment_claims: dict[tuple[int, str], str] = {}
        # Order updates can arrive before place_order returns (and we learn the id).
        self._recent_orders: OrderedDict[tuple[int, str], Order] = OrderedDict()
        # A generated client id is known just before the REST request. It lets an earlier order
        # WebSocket OPEN/FILL bind the broker id to its strategy without waiting for REST.
        self._pending_submissions: OrderedDict[
            tuple[int, str], PendingSubmission
        ] = OrderedDict()
        self._chases: set[asyncio.Task] = set()  # repricing of unfilled option orders
        self._chase_by_order: dict[tuple[int, str], asyncio.Task] = {}
        self._recovery_chase_by_order: dict[tuple[int, str], asyncio.Task] = {}
        self._stopped_entry_cancel_orders: dict[tuple[int, str], Order] = {}
        self._reconcile_task: asyncio.Task | None = None
        self._start_locks: dict[int, asyncio.Lock] = {}  # a retry and a manual start never overlap
        # Recovery and unrelated strategies take exclusive submission access per account/symbol.
        self._symbol_submission_locks: dict[tuple[int, str], asyncio.Lock] = {}
        self._manual_buy_locks: dict[tuple[int, str], asyncio.Lock] = {}
        self._opening_submissions: dict[tuple[int, str], set[asyncio.Future[None]]] = {}
        self._order_symbols: dict[tuple[int, str], str] = {}
        self._preloaded_opening_orders: set[tuple[int, str]] = set()
        self._recovery_submission_symbols: set[tuple[int, str]] = set()
        self._active_recovery_symbols: set[tuple[int, str]] = set()
        self._active_recovery_locks: list[asyncio.Lock] = []
        self._durable_unknown_symbols: set[tuple[int, str]] = set()
        self._durable_unknown_client_ids: dict[tuple[int, str], set[str | None]] = {}
        self._manual_reconciliation_symbols: set[tuple[int, str]] = set()
        self._opening_reconciliation_wakeup = asyncio.Event()
        self._external_nifty_longs: dict[int, dict[str, int]] = {}
        # A recovery pass and a finishing live request may refresh this derived gate at the same
        # time. Serializing the DB snapshot plus replacement prevents an older blocked snapshot
        # from being assigned after the live request has committed its final outcome.
        self._durable_unknown_refresh_lock = asyncio.Lock()
        self._retries: dict[int, tuple[float, float]] = {}  # instance id -> (next try, delay)
        self._held_start_retries: set[int] = set()
        self._retry_wake = asyncio.Event()
        self._retry_task: asyncio.Task | None = None
        self._retry_forced = False  # retry_now: try even outside market hours
        # Fresh option-chain bid/ask and streamed prices are local execution hints. They never
        # replace the order chaser's fresh depth checks and expire quickly.
        self._option_books: dict[tuple[int, str], tuple[float, float, float]] = {}
        self._stream_prices: dict[tuple[int, str], tuple[float, float]] = {}
        self._subscription_tasks: set[asyncio.Task] = set()
        self._strategy_checkpoints: dict[int, asyncio.Task] = {}
        self._execution_timing_tasks: set[asyncio.Task] = set()
        self._execution_timing_by_order: dict[tuple[int, str], asyncio.Task] = {}
        self._submission_reconcile_tasks: set[asyncio.Task] = set()
        self._opening_ack_rechecks: dict[int, asyncio.Task[None]] = {}
        # Latency-first strategies never wait on PostgreSQL before dispatch or before handling
        # the broker result. These tasks durably insert/finalize their signal in the background.
        self._submission_persistence_tasks: set[asyncio.Task] = set()
        self._signal_record_tasks: set[asyncio.Task] = set()
        self._opening_signal_records: dict[tuple[int, str], set[asyncio.Task[None]]] = {}
        self._intent_persistence_by_signal: dict[int, asyncio.Future[None]] = {}
        self._durability_by_signal: dict[int, asyncio.Future[None]] = {}
        # Serialized strategies take baselines in submission order. Opening option legs
        # instead rebase across all unlinked intents so peer orders can remain open.
        self._intent_persistence_tails: dict[
            tuple[int, str], asyncio.Future[None]
        ] = {}
        self._unbound_submission_ids: dict[
            tuple[int, str], OrderedDict[str, RunningInstance | None]
        ] = {}
        self._durability_proof_by_order: dict[
            tuple[int, str], asyncio.Task
        ] = {}
        self._stopped_recovery_lock = asyncio.Lock()
        self._stopped_recovery_retry_needed = False
        self._stopped_recovery_retry_task: asyncio.Task | None = None
        self._shutting_down = False
        self._quiesced = False

    def service(self, account_id: int) -> BrokerService | None:
        runtime = self.accounts.get(account_id)
        return runtime.service if runtime is not None else None

    def start_execution_trace(
        self, inst: RunningInstance, phase: str = "entry", *, flat_ns: int | None = None,
        decision: tuple[int, datetime] | None = None, decision_only: bool = False,
    ) -> None:
        decision_ns, decided_at = decision if decision is not None else (monotonic_ns(), utcnow())
        if phase == "exit" or decision_only:
            origin_ns, origin_label = decision_ns, "decision"
            values = {
                "phase": phase,
                "decision_at": decided_at.isoformat(),
                "decision_to_decision_ms": 0.0,
            }
        elif flat_ns is not None:
            origin_ns, origin_label = flat_ns, "flat"
            values = {"phase": "entry"}
        else:
            origin_ns = inst.current_tick_received_ns or decision_ns
            received_at = inst.current_tick_received_at or decided_at
            origin_label = "tick"
            values = {
                "phase": "entry",
                "tick_received_at": received_at.isoformat(),
                "tick_to_tick_received_ms": 0.0,
            }
        trace = ExecutionTrace(origin_ns, values, origin_label=origin_label, decision_ns=decision_ns)
        trace.mark("trigger_detected" if phase != "exit" else "exit_detected", at_ns=decision_ns, at=decided_at)
        inst.execution_trace = trace

    @staticmethod
    def discard_execution_trace(
        inst: RunningInstance, phase: str | None = None,
    ) -> bool:
        """Discard only a trace that has not already been attached to a submitted order."""
        trace = inst.execution_trace
        if trace is None or (phase is not None and trace.values.get("phase") != phase):
            return False
        if any(bound is trace for bound in inst.execution_traces_by_order.values()):
            return False
        inst.execution_trace = None
        return True

    @staticmethod
    def _mark_execution_stage(
        inst: RunningInstance, stage: str, *, at_ns: int | None = None,
        at: datetime | None = None,
    ) -> None:
        if inst.execution_trace is not None:
            inst.execution_trace.mark(stage, at_ns=at_ns, at=at)

    def _persist_fill_timing(
        self, inst: RunningInstance, order_id: str, *, wait_for_ledger: bool = False,
    ) -> None:
        trace = inst.execution_traces_by_order.get(order_id)
        if trace is None:
            return
        key = (inst.account_id, order_id)
        existing = self._execution_timing_by_order.get(key)
        if existing is not None and not existing.done():
            return

        async def persist() -> None:
            if wait_for_ledger:
                service = self.service(inst.account_id)
                if service is not None and service.broker is not None:
                    # Reversal eligibility depends on the durable trade, not on timing telemetry.
                    await service.broker._drain_order_updates()
                # Give the strategy worker the dispatch window before starting a separate
                # telemetry write. Fill and order persistence have already finished above.
                await asyncio.sleep((inst.strategy.broker_dispatch_target_ms or 0) / 1_000)
            # The socket fill can beat insertion of the strategy signal. Retry briefly without
            # blocking the broker callback or strategy worker.
            # FYERS can send a fill well before its synchronous REST acknowledgement. The
            # strategy signal is inserted only after that call returns, so keep retrying long
            # enough for the signal row to exist without blocking the order callback.
            for attempt in range(120):
                try:
                    async with db.session() as s, s.begin():
                        updated = await s.scalar(
                            update(StrategySignal)
                            .where(
                                StrategySignal.instance_id == inst.id,
                                StrategySignal.order_id == order_id,
                            )
                            .values(timings=trace.snapshot())
                            .returning(StrategySignal.id)
                        )
                except Exception:
                    if attempt in {0, 19, 59, 119}:
                        log.warning(
                            "Strategy %s: retrying timing persistence for order %s",
                            inst.id,
                            order_id,
                            exc_info=True,
                        )
                    await asyncio.sleep(0.05)
                    continue
                if updated is not None:
                    inst.execution_traces_by_order.pop(order_id, None)
                    return
                await asyncio.sleep(0.05)

        task = asyncio.create_task(persist(), name=f"execution-timing-{inst.id}-{order_id}")
        self._execution_timing_tasks.add(task)
        self._execution_timing_by_order[key] = task

        def finished(done: asyncio.Task) -> None:
            self._execution_timing_tasks.discard(done)
            if self._execution_timing_by_order.get(key) is done:
                self._execution_timing_by_order.pop(key, None)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Strategy %s: timing persistence failed for order %s",
                        inst.id,
                        order_id,
                    )

        task.add_done_callback(finished)

    def _finalize_unknown_submission(
        self, inst: RunningInstance, pending: PendingSubmission, order: Order,
    ) -> None:
        """Resolve a placement whose REST acknowledgement was lost from a later socket event.

        The original signal may already have been inserted as ``blocked`` by the time this runs,
        so mutate it for the in-flight insert and also retry a direct update.  No second placement
        is sent: the broker's client id/socket event is the authority.
        """
        pending.submission_unknown = False
        pending.order_id, pending.latest_order = order.id, order
        inst.unknown_submission_ids.discard(pending.request.client_order_id)
        service = self.service(inst.account_id)
        if service is not None and pending.request.client_order_id:
            service.confirm_client_order_id(pending.request.client_order_id)

        signal = pending.signal
        signal.order_id = order.id
        inst.orders_today += 1
        if order.status == OrderStatus.REJECTED:
            signal.outcome, signal.message = "rejected", order.reason
        else:
            signal.outcome = "placed"
            note = "REST acknowledgement lost; confirmed by broker socket"
            signal.message = f"{signal.message}; {note}"[:512] if signal.message else note
            if (
                self.running.get(inst.id) is inst
                and signal.symbol != inst.symbol
                and order.side == Side.BUY
            ):
                inst.held_symbol = signal.symbol
                if inst.strategy and inst.strategy.low_latency_option_pricing:
                    self._subscribe_option(inst, signal.symbol)
        if pending.trace is not None:
            pending.trace.mark(
                "submission_reconciled", at_ns=order.broker_update_ns, at=order.updated_at,
            )
            signal.timings = dict(signal.timings or {}) | pending.trace.snapshot()

        async def persist() -> None:
            # A dispatch-first intent is inserted independently from broker handling. Serialize
            # this final update behind that insert instead of racing the same signal identity.
            if pending.intent_persisted is not None:
                try:
                    await pending.intent_persisted
                except asyncio.CancelledError:
                    return
            self._intent_persistence_by_signal.pop(id(signal), None)
            # The socket can resolve the submission just before the intent row is committed.
            # Keep retrying: giving up would leave the per-symbol durability tail permanently
            # closed and could prevent every later same-symbol intent from being recorded.
            attempt = 0
            while True:
                try:
                    updated = None
                    if signal.id is not None:
                        async with db.session() as s, s.begin():
                            updated = await s.scalar(
                                update(StrategySignal)
                                .where(StrategySignal.id == signal.id)
                                .values(
                                    outcome=signal.outcome,
                                    message=signal.message,
                                    order_id=signal.order_id,
                                    timings=signal.timings,
                                )
                                .returning(StrategySignal.id)
                            )
                except Exception:
                    attempt += 1
                    if attempt in {1, 20, 60} or attempt % 120 == 0:
                        log.warning(
                            "Strategy %s: retrying late submission reconciliation for order %s",
                            inst.id,
                            order.id,
                            exc_info=True,
                        )
                    await asyncio.sleep(min(0.05 * 2 ** min(attempt - 1, 6), 5.0))
                    continue
                if updated is not None:
                    self._durability_by_signal.pop(id(signal), None)
                    if pending.durability_key is not None:
                        self._register_submission_durability_proof(
                            account_id=inst.account_id,
                            order_id=order.id,
                            client_order_id=str(
                                pending.request.client_order_id
                                or order.client_order_id
                                or ""
                            ),
                            durability_key=pending.durability_key,
                            durability_complete=pending.durability_complete,
                            instance_id=inst.id,
                        )
                    await self.accounts.publish(
                        inst.account_id,
                        {"type": "strategy_signal", "signal": signal_dict(signal)},
                    )
                    await self._refresh_durable_unknown_symbols()
                    return
                attempt += 1
                await asyncio.sleep(min(0.05 * 2 ** min(attempt - 1, 6), 5.0))

        task = asyncio.create_task(
            persist(), name=f"submission-reconcile-{inst.id}-{order.id}",
        )
        self._submission_reconcile_tasks.add(task)

        def reconciled(done: asyncio.Task) -> None:
            self._submission_reconcile_tasks.discard(done)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Strategy %s: late submission reconciliation failed for order %s",
                        inst.id,
                        order.id,
                    )

        task.add_done_callback(reconciled)

    def _recheck_opening_acknowledgement(self, service: BrokerService, *, unpriced_fill: bool = False) -> None:
        account_id = service.account_id
        if account_id in self._opening_ack_rechecks:
            return

        async def reconcile() -> None:
            try:
                if unpriced_fill:
                    # Give the exact known BUY one prompt price lookup before the strategy's
                    # bounded unpriced-risk fallback. A slow or missing book cannot block ticks.
                    try:
                        async with asyncio.timeout(0.15):
                            await service.resync(recovery_priority=True)
                    except TimeoutError:
                        pass
                for delay in (0.25, 0.5, 1.0, 2.0):
                    await asyncio.sleep(delay)
                    if not any(
                        account == account_id and pending.submission_unknown
                        and self._opening_leg(pending.instance, pending.symbol)
                        for (account, _), pending in self._pending_submissions.items()
                    ):
                        return
                    try:
                        async with asyncio.timeout(3.0):
                            await service.resync(recovery_priority=True)
                    except TimeoutError:
                        log.warning("Opening-reference orderbook recheck timed out on account %s", account_id)
                    except Exception:
                        log.exception("Opening-reference orderbook recheck failed on account %s", account_id)
            finally:
                self._opening_ack_rechecks.pop(account_id, None)

        task = asyncio.create_task(reconcile(), name=f"opening-ack-recheck-{account_id}")
        self._opening_ack_rechecks[account_id] = task
        self._submission_reconcile_tasks.add(task)
        task.add_done_callback(self._submission_reconcile_tasks.discard)

    def _register_submission_durability_proof(
        self,
        *,
        account_id: int,
        order_id: str,
        client_order_id: str,
        durability_key: tuple[int, str],
        durability_complete: asyncio.Future[None] | None,
        instance_id: int,
    ) -> None:
        """Release a dispatch-first baseline tail only after TradeLedger is complete.

        StrategyRunner is the broker's immediate listener, while TradeLedger intentionally runs
        on the deferred listener chain. A socket fill can therefore link the StrategySignal
        before ``orders``/``fills`` commit. Keeping the client id in the unbound set until this
        proof succeeds makes a later same-symbol intent subtract that fill exactly once.
        """
        if durability_complete is None or durability_complete.done():
            return
        if not order_id or not client_order_id:
            log.error(
                "Strategy %s: cannot prove dispatch-first durability without order/client id",
                instance_id,
            )
            return
        proof_key = (account_id, order_id)
        existing = self._durability_proof_by_order.get(proof_key)
        if existing is not None and not existing.done():
            return

        terminal_values = {status.value for status in TERMINAL}

        async def prove() -> None:
            attempt = 0
            while True:
                attempt += 1
                try:
                    async with db.session() as s:
                        recorded = (await s.execute(
                            select(
                                OrderRecord.client_order_id,
                                OrderRecord.status,
                                OrderRecord.filled_quantity,
                            ).where(
                                OrderRecord.account_id == account_id,
                                OrderRecord.id == order_id,
                            )
                        )).one_or_none()
                        durable = False
                        if (
                            recorded is not None
                            and str(recorded.client_order_id or "") == client_order_id
                            and recorded.status in terminal_values
                        ):
                            expected_fills = int(recorded.filled_quantity or 0)
                            recorded_fills = 0
                            if expected_fills:
                                recorded_fills = int(await s.scalar(
                                    select(func.coalesce(func.sum(Fill.quantity), 0)).where(
                                        Fill.account_id == account_id,
                                        Fill.order_id == order_id,
                                    )
                                ) or 0)
                            durable = recorded_fills >= expected_fills
                    if durable:
                        unbound = self._unbound_submission_ids.get(durability_key)
                        if unbound is not None:
                            unbound.pop(client_order_id, None)
                            if not unbound:
                                self._unbound_submission_ids.pop(durability_key, None)
                        if not durability_complete.done():
                            durability_complete.set_result(None)
                        if (
                            self._intent_persistence_tails.get(durability_key)
                            is durability_complete
                        ):
                            self._intent_persistence_tails.pop(durability_key, None)
                        return
                except asyncio.CancelledError:
                    if not durability_complete.done():
                        durability_complete.cancel()
                    raise
                except Exception:
                    if attempt in {1, 20, 60} or attempt % 120 == 0:
                        log.warning(
                            "Strategy %s: waiting for durable ledger proof for order %s "
                            "(attempt %d)",
                            instance_id,
                            order_id,
                            attempt,
                            exc_info=True,
                        )
                await asyncio.sleep(min(0.01 * 2 ** min(attempt - 1, 8), 1.0))

        task = asyncio.create_task(
            prove(), name=f"submission-durability-{instance_id}-{order_id}",
        )
        self._durability_proof_by_order[proof_key] = task
        self._submission_reconcile_tasks.add(task)

        def proved(done: asyncio.Task) -> None:
            self._submission_reconcile_tasks.discard(done)
            if self._durability_proof_by_order.get(proof_key) is done:
                self._durability_proof_by_order.pop(proof_key, None)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Strategy %s: ledger durability proof failed for order %s",
                        instance_id,
                        order_id,
                    )

        task.add_done_callback(proved)

    # ---------- lifecycle ----------

    def symbols(self, account_id: int) -> set[str]:
        """Symbols this account's running or already-submitted orders still need streamed."""
        instances = {
            inst.id: inst for inst in self.running.values() if inst.account_id == account_id
        }
        instances.update({
            inst.id: inst for (account, _), inst in self._order_instances.items()
            if account == account_id and inst.pending_order_ids
        })
        submissions = [
            pending
            for (account, _), pending in self._pending_submissions.items()
            if account == account_id
        ]
        instances.update({pending.instance.id: pending.instance for pending in submissions})
        symbols = {
            inst.symbol for inst in instances.values()
        }
        symbols.update(self.opening_options.watches.get(account_id, ()))
        symbols.update(
            pending.request.symbol
            for pending in submissions
            if pending.instance.strategy is not None
            and pending.instance.strategy.low_latency_option_pricing
        )
        symbols.update(
            inst.held_symbol
            for inst in instances.values()
            if inst.held_symbol
            and (inst.position or inst.pending_order_ids)
            and inst.strategy is not None
            and inst.strategy.low_latency_option_pricing
        )
        for inst in instances.values():
            symbols.update(inst.preselected_option_symbols)
        return symbols

    async def sync(self, deployments: list[Deployment]) -> None:
        """At startup: make strategy_instances match the deployments declared in code. Code
        defines what can run; users add instances of it on their own accounts in the app, so
        nothing is created here."""
        keys = [d.key for d in deployments]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate deployment keys in deployments.py: {keys}")
        self.deployments = {d.key: d for d in deployments}
        async with db.session() as s, s.begin():
            rows = list(await s.scalars(select(StrategyInstance)))
            by_key: dict[str, list[StrategyInstance]] = {}
            for row in rows:
                by_key.setdefault(row.deployment_key, []).append(row)

            for dep in deployments:
                defaults = dep.settings()
                editable = dep.editable_parameters
                for row in by_key.get(dep.key, []):
                    if dep.key in RETIRED_AUTO_LEGS:
                        # A running legacy leg must still resume to manage its own exposure.
                        row.auto_armed = False
                        row.label = defaults["label"]
                        continue
                    current_params = row.params or {}
                    wanted = defaults
                    if editable:
                        current_params = editable | current_params
                        params = dep.params_with_overrides(current_params)
                        wanted = defaults | {"params": params.model_dump(mode="json")}
                    # These labels are display names and do not affect execution.
                    changed = any(
                        (current_params if k == "params" else getattr(row, k)) != v for k, v in wanted.items()
                        if k != "label" or (dep.key not in SIDES and not editable)
                    )
                    for k, v in wanted.items():
                        setattr(row, k, v)
                    if changed and row.auto_armed:
                        row.auto_armed = False
                        row.last_error = "Settings changed in code; arm it again"
                    if row.status == "removed":
                        row.status, row.last_error = "stopped", None
                    elif changed and row.status in ("running", "error"):
                        # Never resume with different settings (e.g. switched to live) unattended.
                        row.status = "stopped"
                        row.last_error = "Settings changed in code; start it again"
                    elif (
                        row.status == "error" and dep.strategy.keep_running_on_reconciliation_error
                        and (row.last_error or "").startswith(LEGACY_RECONCILIATION_ERRORS)
                        and not row.last_error.endswith(RETRY_NOTE)
                    ):
                        # Older persisted broker mismatches must not enter stopped-order containment.
                        row.last_error = _with_retry_note(row.last_error)

            for row in rows:
                if row.deployment_key not in self.deployments and row.status not in ("removed", "archived"):
                    row.status, row.last_error = "removed", "No longer in deployments.py"

    async def resume(self) -> None:
        """At startup: restart instances that were running when the server stopped."""
        # Populate the cross-instance open-order gate before the first worker/subscription is
        # launched. Otherwise instance A could trade on a tick while instance B's persisted open
        # order has not yet reached its sequential start/load step.
        await self._preload_resuming_open_orders()
        # A user may have stopped a strategy while a broker acknowledgement was unknown, or the
        # process may have died while submitting the resulting containment. Those instances are
        # intentionally not restarted as strategies, but their durable client ids still need to
        # be reconciled and any accepted risk-increasing fill must be flattened automatically.
        await self._recover_stopped_unknown_submissions()
        async with db.session() as s:
            rows = await s.execute(
                select(StrategyInstance.id, StrategyInstance.status, StrategyInstance.last_error)
                .where(StrategyInstance.status.in_(("running", "error")))
            )
            ids = [i for i, status, error in rows
                   if status == "running" or (error or "").endswith(RETRY_NOTE)]
        for instance_id in ids:
            try:
                await self.start(instance_id)
            except Exception as e:
                await self._start_failed(instance_id, e)

    async def _preload_resuming_open_orders(self) -> None:
        terminal_values = {status.value for status in TERMINAL}
        async with db.session() as s:
            rows = (await s.execute(
                select(
                    StrategyInstance.account_id,
                    StrategyInstance.id,
                    StrategyInstance.status,
                    StrategyInstance.last_error,
                    StrategyInstance.deployment_key,
                    StrategyInstance.symbol,
                    StrategySignal.order_id,
                    StrategySignal.symbol,
                )
                .join(StrategySignal, StrategySignal.instance_id == StrategyInstance.id)
                .join(
                    OrderRecord,
                    (OrderRecord.account_id == StrategyInstance.account_id)
                    & (OrderRecord.id == StrategySignal.order_id),
                )
                .where(~OrderRecord.status.in_(terminal_values))
            )).all()
        for account_id, instance_id, status, error, deployment, primary_symbol, order_id, symbol in rows:
            if status == "running" or (
                status == "error" and (error or "").endswith(RETRY_NOTE)
            ):
                key = (account_id, order_id)
                self._order_owner[key] = instance_id
                self._order_symbols[key] = symbol
                if deployment in SIDES and symbol == primary_symbol:
                    self._preloaded_opening_orders.add(key)

    async def _recover_stopped_unknown_submissions(self) -> None:
        try:
            async with self._stopped_recovery_lock:
                self._active_recovery_symbols = set()
                self._active_recovery_locks = []
                self._stopped_recovery_retry_needed = False
                unresolved_symbols = None
                try:
                    await self._recover_stopped_unknown_submissions_locked()
                except Exception:
                    self._stopped_recovery_retry_needed = True
                    raise
                else:
                    unresolved_symbols = self._active_recovery_symbols.copy()
                finally:
                    try:
                        await self._refresh_durable_unknown_symbols()
                    except Exception:
                        self._stopped_recovery_retry_needed = True
                        unresolved_symbols = None
                        raise
                    finally:
                        for lock in reversed(self._active_recovery_locks):
                            lock.release()
                        self._active_recovery_locks.clear()
                        # A successful pass identifies the remaining blockers one symbol at a
                        # time. Keep every reservation if the pass or durable refresh failed.
                        if unresolved_symbols is not None:
                            self._recovery_submission_symbols.intersection_update(unresolved_symbols)
                        self._active_recovery_symbols.clear()
        finally:
            if self._stopped_recovery_retry_needed:
                self._schedule_stopped_recovery_retry()

    def _schedule_stopped_recovery_retry(self) -> None:
        """Poll durable stopped-order ownership after transient broker uncertainty."""
        current = self._stopped_recovery_retry_task
        if self._shutting_down or (current is not None and not current.done()):
            return

        async def retry() -> None:
            delay = 0.25
            while not self._shutting_down:
                await asyncio.sleep(delay)
                try:
                    await self._recover_stopped_unknown_submissions()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # A transient DB/orderbook failure must not kill the only owner of this
                    # durable safety retry. Keep polling with bounded backoff until shutdown.
                    self._stopped_recovery_retry_needed = True
                    log.exception("Stopped-order recovery retry failed; continuing")
                if not self._stopped_recovery_retry_needed:
                    return
                delay = min(delay * 2, 2.0)

        task = asyncio.create_task(retry(), name="stopped-order-recovery-retry")
        self._stopped_recovery_retry_task = task

        def finished(done: asyncio.Task) -> None:
            if self._stopped_recovery_retry_task is done:
                self._stopped_recovery_retry_task = None
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception("Stopped-order recovery retry failed")

        task.add_done_callback(finished)

    async def _refresh_durable_unknown_symbols(self) -> None:
        """Refresh account/symbol gates for every unresolved durable broker tag."""
        async with self._durable_unknown_refresh_lock:
            self._durable_unknown_symbols = await self._load_durable_unknown_symbols()

    async def _load_durable_unknown_symbols(self) -> set[tuple[int, str]]:
        async with db.session() as s:
            rows = (await s.execute(
                select(
                    StrategyInstance.account_id,
                    StrategySignal.symbol,
                    StrategySignal.timings,
                )
                .join(StrategyInstance, StrategyInstance.id == StrategySignal.instance_id)
                .where(StrategySignal.outcome == "blocked")
            )).all()
        self._manual_reconciliation_symbols = {
            (account_id, symbol)
            for account_id, symbol, timings in rows
            if (timings or {}).get("recovery_manual_required")
        }
        unresolved: dict[tuple[int, str], set[str | None]] = {}
        for account_id, symbol, timings in rows:
            details = timings or {}
            key = (account_id, symbol)
            if details.get("stopped_open_recovery_at") or details.get("recovery_manual_required"):
                unresolved.setdefault(key, set()).add(None)
            elif client_id := details.get("unknown_client_order_id"):
                unresolved.setdefault(key, set()).add(client_id if isinstance(client_id, str) else None)
        self._durable_unknown_client_ids = unresolved
        return set(unresolved)

    async def _adjusted_recovery_baseline(
        self,
        account_id: int,
        signal: StrategySignal,
        current: Order,
        account_baseline: int,
    ) -> int | None:
        """Apply later, now-terminal strategy fills to one atomic pre-send baseline snapshot."""
        timings = signal.timings or {}
        marker = timings.get("submission_strategy_signed_fills_before")
        if isinstance(marker, bool) or not isinstance(marker, (int, float)):
            return account_baseline  # pre-upgrade rows stay on the conservative legacy path
        parent_client_id = str(timings.get("unknown_client_order_id") or "")
        try:
            async with db.session() as s:
                rows = (await s.execute(
                    select(
                        Fill.id,
                        Fill.side,
                        Fill.quantity,
                        Fill.order_id,
                        StrategySignal.timings,
                    )
                    .select_from(Fill)
                    .join(StrategySignal, StrategySignal.order_id == Fill.order_id)
                    .join(
                        StrategyInstance,
                        StrategyInstance.id == StrategySignal.instance_id,
                    )
                    .where(
                        Fill.account_id == account_id,
                        StrategyInstance.account_id == account_id,
                        Fill.symbol == current.symbol,
                    )
                )).all()
        except Exception:
            log.exception(
                "Could not compose terminal strategy fills for stopped signal %s", signal.id,
            )
            return None
        included: dict[str, tuple[str, int]] = {}
        excluded: set[str] = set()
        for fill_id, side, quantity, order_id, owner_timings in rows:
            related_containment = str(
                (owner_timings or {}).get("containment_for_client_order_id") or ""
            ) == parent_client_id
            if order_id == current.id or related_containment:
                excluded.add(fill_id)
                included.pop(fill_id, None)
            elif fill_id not in excluded:
                included[fill_id] = (side, quantity)
        signed_now = sum(
            quantity if side == Side.BUY.value else -quantity
            for side, quantity in included.values()
        )
        return account_baseline + signed_now - int(marker)

    async def _recover_stopped_unknown_submissions_locked(self) -> None:
        """Reconcile durable broker tags owned by stopped strategies without resuming trading."""
        terminal_values = {status.value for status in TERMINAL}
        retry_symbols: set[tuple[int, str]] = set()

        def retry(key: tuple[int, str]) -> None:
            self._stopped_recovery_retry_needed = True
            retry_symbols.add(key)

        async with db.session() as s:
            rows = (await s.execute(
                select(StrategySignal, StrategyInstance, OrderRecord.status, OrderRecord.filled_quantity)
                .join(StrategyInstance, StrategyInstance.id == StrategySignal.instance_id)
                .outerjoin(
                    OrderRecord,
                    (OrderRecord.account_id == StrategyInstance.account_id)
                    & (OrderRecord.id == StrategySignal.order_id),
                )
                .where(
                    StrategyInstance.deployment_key != HEDGE_KEY,
                    or_(
                        StrategyInstance.status.in_(("stopped", "archived", "removed")),
                        (
                            (StrategyInstance.status == "error")
                            & ~func.coalesce(StrategyInstance.last_error, "").endswith(RETRY_NOTE)
                        ),
                    ),
                )
                .order_by(StrategySignal.id)
            )).all()
        containment_rows = [
            (signal, config, recorded_status, recorded_fill)
            for signal, config, recorded_status, recorded_fill in rows
            if (signal.timings or {}).get("containment_for_client_order_id")
        ]
        containment_parents = {
            str(signal.timings["containment_for_client_order_id"]) for signal, _, _, _ in containment_rows
        }
        containment_state: dict[str, str] = {}
        unsettled_children: set[tuple[int, str]] = set()
        for signal, config, recorded_status, recorded_fill in containment_rows:
            parent = str(signal.timings["containment_for_client_order_id"])
            broker_identity = signal.order_id or signal.timings.get("unknown_client_order_id")
            if signal.outcome == "placed" or (
                signal.outcome == "blocked" and (broker_identity or signal.timings.get("recovery_manual_required"))
            ):
                # An acknowledged or possibly sent child must be settled before a replacement.
                containment_state[parent] = "unknown"
            else:
                # A blocked request with no broker identity never got to dispatch. An actual
                # unresolved child, if any, still takes precedence over this no-send attempt.
                containment_state.setdefault(parent, "rejected")
            known_no_send = not signal.order_id and (
                signal.outcome == "rejected" or signal.outcome == "blocked" and not broker_identity
            ) and not signal.timings.get("recovery_manual_required")
            if not known_no_send and not self._stopped_recovery_terminal_matches(
                config.account_id, signal, recorded_status, recorded_fill,
            ):
                unsettled_children.add((config.id, parent))
        settled_parents = {
            (config.id, client_id)
            for signal, config, recorded_status, recorded_fill in rows
            if not (signal.timings or {}).get("containment_for_client_order_id")
            and (client_id := str((signal.timings or {}).get("unknown_client_order_id") or "")) in containment_parents
            and (config.id, client_id) not in unsettled_children
            and self._stopped_recovery_terminal_matches(config.account_id, signal, recorded_status, recorded_fill)
        }
        pending = []
        for signal, config, recorded_status, _ in rows:
            timings = signal.timings or {}
            client_id = str(timings.get("unknown_client_order_id") or "")
            if (config.id, str(timings.get("containment_for_client_order_id") or client_id)) in settled_parents:
                continue
            known_open = bool(
                signal.outcome in {"placed", "blocked"}
                and signal.order_id
                and recorded_status not in terminal_values
            )
            if not client_id and not known_open and not (
                signal.order_id and timings.get("containment_for_client_order_id")
            ):
                continue
            if (
                signal.outcome == "blocked"
                or timings.get("containment_for_client_order_id")
                or client_id in containment_parents
                or known_open
                or timings.get("stopped_opening_exit_monitor")
            ):
                pending.append((signal, config, client_id, known_open))
        # Resolve existing containment actions before their parent entry. A rejected child may be
        # replaced; an unknown child must keep the parent blocked so it can never be duplicated.
        pending.sort(key=lambda item: not bool(
            (item[0].timings or {}).get("containment_for_client_order_id")
        ))
        live_containment_symbols = set(self._containment_task_symbols.values())
        if any(
            (config.account_id, signal.symbol) in live_containment_symbols
            for signal, config, _, _ in pending
        ):
            for signal, config, _, _ in pending:
                key = (config.account_id, signal.symbol)
                if key in live_containment_symbols:
                    retry(key)
            pending = [
                item for item in pending
                if (item[1].account_id, item[0].symbol) not in live_containment_symbols
            ]
        by_account: dict[
            int, list[tuple[StrategySignal, StrategyInstance, str, bool]]
        ] = {}
        for item in pending:
            by_account.setdefault(item[1].account_id, []).append(item)
        self._active_recovery_symbols = {
            (config.account_id, signal.symbol)
            for signal, config, _, _ in pending
        }
        self._recovery_submission_symbols.update(self._active_recovery_symbols)
        for key in sorted(self._active_recovery_symbols):
            lock = self._symbol_submission_locks.setdefault(key, asyncio.Lock())
            await lock.acquire()
            self._active_recovery_locks.append(lock)
            await self._drain_opening_submissions(key)

        # Now no same-symbol strategy request can cross this recovery snapshot. A request that
        # was already inside its lock has completed before acquisition, so its open order is
        # visible in this fresh DB snapshot and can make recovery defer safely.
        async with db.session() as s:
            open_rows = (await s.execute(
                select(
                    StrategySignal,
                    StrategyInstance,
                )
                .join(StrategyInstance, StrategyInstance.id == StrategySignal.instance_id)
                .join(
                    OrderRecord,
                    (OrderRecord.account_id == StrategyInstance.account_id)
                    & (OrderRecord.id == StrategySignal.order_id),
                )
                .where(~OrderRecord.status.in_(terminal_values))
            )).all()
            blocked_rows = (await s.execute(
                select(
                    StrategySignal.id,
                    StrategyInstance.account_id,
                    StrategySignal.symbol,
                    StrategySignal.timings,
                )
                .join(StrategyInstance, StrategyInstance.id == StrategySignal.instance_id)
                .where(StrategySignal.outcome == "blocked")
            )).all()
        open_strategy_orders: dict[
            tuple[int, str], list[tuple[StrategySignal, StrategyInstance]]
        ] = {}
        for signal, config in open_rows:
            if signal.order_id:
                open_strategy_orders.setdefault((config.account_id, signal.symbol), []).append(
                    (signal, config),
                )
        blocked_strategy_intents: dict[
            tuple[int, str], list[tuple[int, str, str]]
        ] = {}
        for signal_id, account_id, symbol, timings in blocked_rows:
            client_id = str((timings or {}).get("unknown_client_order_id") or "")
            if not client_id and (timings or {}).get("recovery_manual_required"):
                client_id = f"manual-reconciliation:{signal_id}"
            if not client_id:
                continue
            parent_id = str(
                (timings or {}).get("containment_for_client_order_id") or ""
            )
            blocked_strategy_intents.setdefault((account_id, symbol), []).append(
                (signal_id, client_id, parent_id),
            )
        # A fresh DB-open signal may still say ``placed`` rather than ``blocked``. It is just as
        # much an independent recovery root as a lost acknowledgement, and omitting it here would
        # let the first recovery pass auto-contain one root while another order remains live.
        for signal, config, client_id, known_open in pending:
            key = (config.account_id, signal.symbol)
            existing_ids = {
                signal_id for signal_id, _, _ in blocked_strategy_intents.get(key, [])
            }
            if signal.id in existing_ids:
                continue
            parent_id = str(
                (signal.timings or {}).get("containment_for_client_order_id") or ""
            )
            intent_id = client_id or (
                f"order:{signal.order_id}" if known_open and signal.order_id else ""
            )
            if intent_id:
                blocked_strategy_intents.setdefault(key, []).append(
                    (signal.id, intent_id, parent_id),
                )
        resolved_recovery_signal_ids: set[int] = set()
        new_recovery_open_symbols: set[tuple[int, str]] = set()
        for account_id, items in by_account.items():
            service = self.service(account_id)
            if service is None or not service.connected:
                for signal, config, _, _ in items:
                    retry((config.account_id, signal.symbol))
                log.error(
                    "Stopped strategies have unresolved order submissions on disconnected "
                    "account %s: %s",
                    account_id,
                    [client_id for _, _, client_id, _ in items],
                )
                continue
            broker = service.require()
            try:
                orders = await service.recovery_orderbook()
            except Exception:
                for signal, config, _, _ in items:
                    retry((config.account_id, signal.symbol))
                log.exception(
                    "Could not reconcile stopped-strategy submissions on account %s", account_id,
                )
                continue
            by_client_id = {
                order.client_order_id: order for order in orders if order.client_order_id
            }
            by_order_id = {order.id: order for order in orders if order.id}
            known_closes = {
                signal.id: order
                for signal, config, _, _ in items
                if (order := by_order_id.get(signal.order_id)) is not None
                and order.side == Side.SELL and self._is_known_opening_order(config, signal, order)
                and (order.status not in TERMINAL or order.status == OrderStatus.FILLED)
            }
            # A set of separately identified exits can keep its existing protection. If even
            # one root is ambiguous, preserve the manual reconciliation gate for all roots.
            account_keys = {(config.account_id, signal.symbol) for signal, config, _, _ in items}
            multi_root_symbols = {
                key for key in account_keys
                if (intents := blocked_strategy_intents.get(key, []))
                and any(signal_id not in known_closes for signal_id, _, _ in intents)
                and len({parent_id or client_id for _, client_id, parent_id in intents}) > 1
            }
            if multi_root_symbols:
                async with db.session() as s, s.begin():
                    for key in multi_root_symbols:
                        for signal_id, _, _ in blocked_strategy_intents[key]:
                            row = await s.get(StrategySignal, signal_id)
                            if row is not None:
                                row.message = "Multiple ambiguous same-symbol submissions require manual reconciliation"
                                row.timings = dict(row.timings or {}) | {"recovery_manual_required": True}
            for signal, config, client_id, known_open in items:
                recovery_key = (config.account_id, signal.symbol)
                manual_multi_root = recovery_key in multi_root_symbols
                if recovery_key in new_recovery_open_symbols and not manual_multi_root:
                    retry(recovery_key)
                    continue
                containment_parent_id = str(
                    (signal.timings or {}).get("containment_for_client_order_id") or ""
                )
                related_ids = {value for value in (client_id, containment_parent_id) if value}
                other_blocked = [
                    other_client_id
                    for other_signal_id, other_client_id, other_parent_id
                    in blocked_strategy_intents.get(recovery_key, [])
                    if other_signal_id < signal.id
                    and other_signal_id not in resolved_recovery_signal_ids
                    and other_signal_id not in known_closes
                    and other_client_id not in related_ids
                    and other_parent_id not in related_ids
                ]
                other_pending = [
                    pending.request.client_order_id
                    for (pending_account, _), pending in self._pending_submissions.items()
                    if pending_account == config.account_id
                    and pending.symbol == signal.symbol
                    and pending.submission_unknown
                    and pending.signal.id != signal.id
                ]
                if not manual_multi_root and (other_blocked or other_pending):
                    retry(recovery_key)
                    log.warning(
                        "Deferring stopped recovery %s behind unresolved same-symbol intents %s",
                        client_id or signal.order_id,
                        sorted(set(other_blocked + other_pending)),
                    )
                    continue
                if not manual_multi_root and (order := known_closes.get(signal.id)) is not None:
                    owned_orders = open_strategy_orders.get(recovery_key, [])
                    verified_peer_ids = {
                        item.order_id for item, owner in owned_orders
                        if (peer := by_order_id.get(item.order_id)) is not None
                        and self._is_known_opening_order(owner, item, peer)
                        and (peer.side == Side.SELL or owner.id != config.id and peer.product == Product.DELIVERY)
                    }
                    open_orders = [
                        peer for peer in orders
                        if peer.symbol == signal.symbol and peer.status not in TERMINAL
                        and not (order.product == Product.DELIVERY and peer.product == Product.INTRADAY)
                    ]
                    if order.status == OrderStatus.FILLED or (
                        all(peer.id == order.id or peer.id in verified_peer_ids for peer in open_orders)
                        and await self._stopped_opening_sells_covered(broker, order, open_orders)
                    ):
                        await self._monitor_known_opening_sell(config, signal, order)
                        resolved_recovery_signal_ids.add(signal.id)
                    else:
                        # Keep existing protection untouched while waiting for reliable proof
                        # instead of repricing a sell whose remaining quantity may be unsafe.
                        retry(recovery_key)
                    continue
                if known_open and not manual_multi_root:
                    # Turn an accepted-but-live order owned by a stopped strategy into the same
                    # durable recovery state used for lost acknowledgements. Do this before the
                    # broker lookup: absence from one snapshot is not proof of terminal state.
                    async with db.session() as s, s.begin():
                        row = await s.get(StrategySignal, signal.id)
                        if row is not None and row.order_id == signal.order_id:
                            row.outcome = "blocked"
                            row.message = (
                                "Stopped strategy has an accepted open order; recovery pending"
                            )
                            row.timings = dict(row.timings or {}) | {
                                "stopped_open_recovery_at": utcnow().isoformat(),
                            }
                    signal.outcome = "blocked"
                    signal.message = (
                        "Stopped strategy has an accepted open order; recovery pending"
                    )
                order = by_client_id.get(client_id)
                if order is None and signal.order_id:
                    order = by_order_id.get(signal.order_id)
                if order is None:
                    retry(recovery_key)
                    # Absence from one snapshot is not proof that FYERS never accepted the
                    # queued action. Keep the durable blocker and never manufacture a retry id.
                    log.error(
                        "Stopped strategy %s still has unknown broker submission %s",
                        config.id,
                        client_id,
                    )
                    continue
                timings = dict(signal.timings or {})
                closing_marker = timings.get("submission_closing")
                containment_parent = str(
                    timings.get("containment_for_client_order_id") or ""
                )
                containment_claim_key: tuple[int, str] | None = None
                containment_claim_owner: str | None = None
                if not containment_parent and closing_marker is not True:
                    # Claim the original risk-increasing order before cancellation, baseline I/O,
                    # or the zero-residual decision. A delayed terminal socket can otherwise start
                    # an in-memory close after recovery has proved that no close is required.
                    containment_claim_key = (config.account_id, order.id)
                    containment_claim_owner = self._containment_claims.setdefault(
                        containment_claim_key, "recovery",
                    )
                if manual_multi_root:
                    # Multiple independent roots cannot be attributed safely, but known live
                    # entries must still be stopped at the broker. Existing protective exits stay
                    # alive and are repriced; no compensating/replacement order is ever created in
                    # this branch. The durable manual gate remains until an operator reconciles it.
                    current = order
                    if (
                        containment_claim_key is not None
                        and containment_claim_owner == "live"
                    ):
                        # Manual mode never manufactures a compensating trade. Recovery owns the
                        # tombstone so a delayed retained callback cannot do so either.
                        self._containment_claims[containment_claim_key] = "recovery"
                        containment_claim_owner = "recovery"
                    if current.status not in TERMINAL:
                        if closing_marker is True:
                            self._start_stopped_recovery_chase(
                                config.account_id, signal.id, current,
                            )
                            retry(recovery_key)
                            new_recovery_open_symbols.add(recovery_key)
                        else:
                            cancel_key = (config.account_id, current.id)
                            if cancel_key not in self._stopped_entry_cancel_orders:
                                try:
                                    current = await service.cancel_order(
                                        current.id, priority=True,
                                    )
                                except Exception:
                                    try:
                                        await service.resync()
                                        current = next(
                                            (candidate for candidate in await broker.get_orders()
                                             if candidate.id == current.id),
                                            current,
                                        )
                                    except Exception:
                                        log.exception(
                                            "Could not refresh ambiguous stopped order %s",
                                            current.id,
                                        )
                            if current.status not in TERMINAL:
                                self._start_stopped_entry_cancel(
                                    config.account_id, signal.id, current,
                                )
                                retry(recovery_key)
                                new_recovery_open_symbols.add(recovery_key)
                    if current.status in TERMINAL:
                        self._stopped_entry_cancel_orders.pop(
                            (config.account_id, current.id), None,
                        )
                    async with db.session() as s, s.begin():
                        row = await s.get(StrategySignal, signal.id)
                        if row is not None:
                            row.order_id = current.id
                            row.outcome = "blocked"
                            row.message = (
                                "Multiple ambiguous same-symbol submissions require manual "
                                "reconciliation"
                            )
                            row.timings = dict(row.timings or {}) | {
                                "recovery_manual_required": True,
                                "restart_reconciled_at": utcnow().isoformat(),
                                "recovery_broker_status": current.status.value,
                                "recovery_filled_quantity": current.filled_quantity,
                            }
                    signal.order_id = current.id
                    signal.outcome = "blocked"
                    continue
                other_open_ids = [
                    other.order_id
                    for other, _ in open_strategy_orders.get(
                        (config.account_id, signal.symbol),
                        [],
                    )
                    if other.order_id != order.id
                    and str(
                        (other.timings or {}).get("containment_for_client_order_id") or ""
                    ) != client_id
                ]
                verified_peers = []
                if (not containment_parent and closing_marker is False and config.deployment_key in SIDES
                        and order.product == Product.DELIVERY and order.side == Side.BUY
                        and order.symbol == config.symbol == signal.symbol and order.quantity == signal.quantity
                        and signal.side == Side.BUY.value and client_id and order.client_order_id == client_id):
                    # The stopped leg owns this entry. Independently identified peer orders can
                    # stay live if the eventual close leaves the existing sells fully backed.
                    for peer_signal, peer_owner in open_strategy_orders.get(recovery_key, []):
                        if (peer_signal.order_id in other_open_ids and peer_owner.id != config.id
                                and (peer := by_order_id.get(peer_signal.order_id)) is not None
                                and peer.product == Product.DELIVERY and peer.status not in TERMINAL
                                and self._is_known_opening_order(peer_owner, peer_signal, peer)):
                            verified_peers.append(peer)
                    confirmed_ids = {peer.id for peer in verified_peers}
                    other_open_ids = [order_id for order_id in other_open_ids if order_id not in confirmed_ids]
                    other_open_ids.extend(
                        peer.id for peer in orders
                        if peer.id != order.id and peer.symbol == order.symbol and peer.status not in TERMINAL
                        and peer.id not in confirmed_ids
                        and peer.id not in other_open_ids
                    )
                if other_open_ids:
                    retry(recovery_key)
                    log.warning(
                        "Deferring stopped recovery %s while same-symbol orders remain open: %s",
                        client_id or signal.order_id,
                        sorted(other_open_ids),
                    )
                    try:
                        await service.resync(recovery_priority=True)
                    except Exception:
                        log.exception(
                            "Could not durably resync same-symbol blockers for recovery %s",
                            client_id or signal.order_id,
                        )
                    continue
                baseline_marker = timings.get("submission_account_position_before")
                legacy_unclassified = bool(
                    known_open
                    and (
                        not client_id
                        or not isinstance(closing_marker, bool)
                        or isinstance(baseline_marker, bool)
                        or not isinstance(baseline_marker, (int, float))
                    )
                )
                if legacy_unclassified:
                    # Orders accepted by a pre-outbox release have no trustworthy baseline or
                    # entry/exit classification. Stop any remaining exchange quantity, but never
                    # manufacture a compensating trade from a guess. Keep the row blocked for
                    # explicit/manual reconciliation of any fill that already occurred.
                    if containment_claim_key is not None:
                        self._containment_claims[containment_claim_key] = "recovery"
                        containment_claim_owner = "recovery"
                    current = order
                    if current.status not in TERMINAL:
                        try:
                            current = await service.cancel_order(current.id, priority=True)
                        except Exception:
                            try:
                                await service.resync()
                                current = next(
                                    (candidate for candidate in await broker.get_orders()
                                     if candidate.id == current.id),
                                    current,
                                )
                            except Exception:
                                retry(recovery_key)
                    if current.status not in TERMINAL:
                        self._start_stopped_entry_cancel(
                            config.account_id, signal.id, current,
                        )
                        retry(recovery_key)
                        new_recovery_open_symbols.add(recovery_key)
                    async with db.session() as s, s.begin():
                        row = await s.get(StrategySignal, signal.id)
                        if row is not None:
                            row.order_id = current.id
                            row.outcome = "blocked"
                            row.message = (
                                "Legacy stopped open order cancelled/monitored; manual "
                                "position reconciliation required"
                            )
                            row.timings = dict(row.timings or {}) | {
                                "recovery_manual_required": True,
                                "restart_reconciled_at": utcnow().isoformat(),
                            }
                    continue
                if not isinstance(closing_marker, bool):
                    # Older rows did not record whether the unknown side increased or reduced
                    # risk. Guessing could turn a protective exit into a new position, so retain
                    # the blocker for explicit/manual reconciliation instead of auto-trading.
                    log.error(
                        "Stopped strategy %s unknown submission %s lacks side classification",
                        config.id,
                        client_id,
                    )
                    if containment_claim_key is not None:
                        self._containment_claims[containment_claim_key] = "recovery"
                    retry(recovery_key)
                    continue
                closing = closing_marker
                current = order
                if current.status in TERMINAL:
                    self._stopped_entry_cancel_orders.pop(
                        (config.account_id, current.id), None,
                    )
                if closing and containment_parent:
                    child_filled = current.filled_quantity or (
                        current.quantity if current.status == OrderStatus.FILLED else 0
                    )
                    full_close = bool(
                        current.status != OrderStatus.REJECTED
                        and current.status in TERMINAL
                        and child_filled >= signal.quantity
                    )
                    child_state = (
                        "unknown" if current.status not in TERMINAL
                        else "placed" if full_close else "rejected"
                    )
                    async with db.session() as s, s.begin():
                        row = await s.get(StrategySignal, signal.id)
                        if row is not None:
                            row.order_id = current.id
                            row.outcome = "blocked" if child_state == "unknown" else child_state
                            row.message = (
                                "Recovery containment accepted; monitoring until fully filled"
                                if child_state == "unknown"
                                else "Recovery containment fully filled"
                                if child_state == "placed"
                                else "Recovery containment terminal before fully filled"
                            )
                            row.timings = dict(row.timings or {}) | {
                                "restart_reconciled_at": utcnow().isoformat(),
                            }
                            if current.status in TERMINAL:
                                row.timings["stopped_recovery_terminal"] = self._stopped_terminal_evidence(current)
                    signal.order_id = current.id
                    signal.outcome = "blocked" if child_state == "unknown" else child_state
                    containment_state[containment_parent] = child_state
                    if child_state == "unknown":
                        retry(recovery_key)
                        new_recovery_open_symbols.add(recovery_key)
                        self._start_stopped_recovery_chase(
                            config.account_id,
                            signal.id,
                            current,
                        )
                    else:
                        resolved_recovery_signal_ids.add(signal.id)
                    continue
                if isinstance(baseline_marker, bool) or not isinstance(
                    baseline_marker, (int, float),
                ):
                    log.error(
                        "Stopped strategy %s unknown submission %s lacks account-position "
                        "baseline; refusing automatic recovery",
                        config.id,
                        client_id,
                    )
                    retry(recovery_key)
                    continue
                account_baseline = await self._adjusted_recovery_baseline(
                    config.account_id, signal, current, int(baseline_marker),
                )
                if account_baseline is None:
                    retry(recovery_key)
                    continue
                recovered_closing_replacement = False
                if closing:
                    closing_filled = current.filled_quantity or (
                        current.quantity if current.status == OrderStatus.FILLED else 0
                    )
                    if current.status not in TERMINAL:
                        async with db.session() as s, s.begin():
                            row = await s.get(StrategySignal, signal.id)
                            if row is not None:
                                row.order_id = current.id
                                row.outcome = "blocked"
                                row.message = (
                                    "Recovered protective order accepted; monitoring until "
                                    "fully filled"
                                )
                        signal.order_id = current.id
                        signal.outcome = "blocked"
                        retry(recovery_key)
                        new_recovery_open_symbols.add(recovery_key)
                        self._start_stopped_recovery_chase(
                            config.account_id, signal.id, current,
                        )
                        continue
                    if (
                        current.status == OrderStatus.REJECTED
                        or closing_filled < signal.quantity
                    ):
                        try:
                            actual = await self._stopped_recovery_position_quantity(broker, config, current)
                        except Exception:
                            retry(recovery_key)
                            log.exception(
                                "Could not verify residual protective exposure for strategy %s",
                                config.id,
                            )
                            continue
                        target = account_baseline + (
                            signal.quantity if current.side == Side.BUY else -signal.quantity
                        )
                        exposed = (
                            target - actual if current.side == Side.BUY else actual - target
                        )
                        residual = min(
                            max(signal.quantity - closing_filled, 0), max(exposed, 0),
                        )
                        if residual > 0:
                            state = containment_state.get(client_id)
                            if state == "unknown":
                                retry(recovery_key)
                                continue
                            if state != "placed":
                                state = await self._place_stopped_recovery_containment(
                                    config,
                                    signal,
                                    current,
                                    residual,
                                    service,
                                    side_override=current.side,
                                    reason=(
                                        "Retry stopped protective exit recovered after restart"
                                    ),
                                )
                                containment_state[client_id] = state
                            if state != "placed":
                                if state == "unknown":
                                    new_recovery_open_symbols.add(recovery_key)
                                retry(recovery_key)
                                continue
                        # Either a replacement now owns the residual, or broker/manual activity
                        # already removed it. The original protective intent is safely resolved.
                        recovered_closing_replacement = True
                if not closing and current.status not in TERMINAL:
                    try:
                        current = await service.cancel_order(current.id, priority=True)
                    except Exception:
                        # Cancellation may have lost a race with a fill. Pull broker truth once;
                        # if it is still open, leave the durable blocker for the next recovery.
                        await service.resync()
                        try:
                            refreshed = await broker.get_orders()
                        except Exception:
                            retry(recovery_key)
                            log.exception(
                                "Could not refresh stopped unknown order %s", current.id,
                            )
                            continue
                        current = next(
                            (candidate for candidate in refreshed if candidate.id == current.id),
                            current,
                        )
                    if current.status not in TERMINAL:
                        log.error(
                            "Stopped strategy %s order %s remains open after recovery cancel",
                            config.id,
                            current.id,
                        )
                        self._start_stopped_entry_cancel(
                            config.account_id, signal.id, current,
                        )
                        retry(recovery_key)
                        new_recovery_open_symbols.add(recovery_key)
                        continue

                filled = current.filled_quantity or (
                    current.quantity if current.status == OrderStatus.FILLED else 0
                )
                containment_quantity = 0
                check_containment_dispatch = None
                if not closing and filled > 0:
                    try:
                        cached_fills = {order_id: OpeningPositionMismatch.filled(peer)
                                        for (account, order_id), peer in self._recent_orders.items()
                                        if account == config.account_id and peer.symbol == current.symbol} if verified_peers else {}
                        actual = await self._stopped_recovery_position_quantity(broker, config, current)
                        if verified_peers:
                            position_sampled_at = monotonic()
                            expected_open = {peer.id: (peer.status, peer.filled_quantity) for peer in verified_peers}
                            latest = await service.recovery_orderbook()
                            latest_open = {peer.id: (peer.status, peer.filled_quantity) for peer in latest
                                           if peer.symbol == current.symbol and peer.status not in TERMINAL}
                            def other_fills(order_book: list[Order]) -> dict[str, int]:
                                return {peer.id: fills for peer in order_book
                                        if peer.symbol == current.symbol and peer.id != current.id
                                        and (fills := OpeningPositionMismatch.filled(peer))}

                            if (service.broker is not broker or latest_open != expected_open
                                    or other_fills(latest) != other_fills(orders)
                                    or broker.order_updates_pending or not service.records_reliable()):
                                retry(recovery_key)
                                continue
                            last_fills = {peer.id: OpeningPositionMismatch.filled(peer) for peer in latest
                                          if peer.symbol == current.symbol}

                            def check_containment_dispatch(_: int) -> None:
                                if monotonic() - position_sampled_at > 1.0 or any(
                                    OpeningPositionMismatch.filled(peer) > max(last_fills.get(order_id, 0),
                                                                               cached_fills.get(order_id, 0))
                                    for (account, order_id), peer in self._recent_orders.items()
                                    if account == config.account_id and peer.symbol == current.symbol
                                ):
                                    raise OrderError("Stopped-entry coverage changed before containment dispatch")
                    except Exception:
                        retry(recovery_key)
                        log.exception(
                            "Could not verify exposure for stopped strategy %s order %s",
                            config.id,
                            current.id,
                        )
                        continue
                    containment_quantity = _stopped_entry_residual(
                        signal, current.side, actual, account_baseline, filled,
                    )
                    if verified_peers and containment_quantity + sum(
                        peer.quantity - peer.filled_quantity for peer in verified_peers if peer.side == Side.SELL
                    ) > actual:
                        retry(recovery_key)
                        continue
                if (
                    not closing
                    and containment_quantity > 0
                ):
                    if containment_claim_key is not None and containment_claim_owner == "live":
                        live_task = self._containment_tasks.get(containment_claim_key)
                        if live_task is not None and not live_task.done():
                            # It is waiting behind this recovery pass's symbol lock and is the sole
                            # allowed close owner. Retain the reservation until it submits/records.
                            retry(recovery_key)
                            new_recovery_open_symbols.add(recovery_key)
                            continue
                        # A rejected/finished live helper left exposure and no fresh open/unknown
                        # blocker survived the checks above. Recovery may now replace that close.
                        self._containment_claims[containment_claim_key] = "recovery"
                        containment_claim_owner = "recovery"
                    state = containment_state.get(client_id)
                    if state == "unknown":
                        retry(recovery_key)
                        continue  # an unresolved child owns this close; never duplicate it
                    if state != "placed":
                        state = await self._place_stopped_recovery_containment(
                            config, signal, current, containment_quantity, service,
                            on_dispatch=check_containment_dispatch,
                        )
                        containment_state[client_id] = state
                    if state != "placed":
                        if state == "unknown":
                            new_recovery_open_symbols.add(recovery_key)
                        retry(recovery_key)
                        # Unknown remains durable and rejected/failed can be retried on a later
                        # recovery pass. Keep the parent entry blocked until protection exists.
                        continue
                elif containment_claim_key is not None and containment_claim_owner == "live":
                    # Broker truth is already back at the durable baseline. Take the tombstone so
                    # the delayed live helper exits without reversing a manual/broker square-off.
                    self._containment_claims[containment_claim_key] = "recovery"
                    containment_claim_owner = "recovery"

                async with db.session() as s, s.begin():
                    row = await s.get(StrategySignal, signal.id)
                    if row is None or (
                        row.order_id is not None and row.order_id != current.id
                    ):
                        continue
                    row.order_id = current.id
                    if current.status == OrderStatus.REJECTED and not recovered_closing_replacement:
                        row.outcome = "rejected"
                        row.message = current.reason or "Recovered broker rejection after restart"
                    else:
                        row.outcome = "placed"
                        note = "Recovered stopped-strategy broker order by client id"
                        row.message = f"{row.message}; {note}"[:512] if row.message else note
                    row.timings = dict(row.timings or {}) | {
                        "restart_reconciled_at": utcnow().isoformat(),
                        "stopped_recovery_terminal": self._stopped_terminal_evidence(current),
                    }
                    row.timings.pop("stopped_opening_exit_monitor", None)
                signal.order_id = current.id
                signal.outcome = (
                    "rejected"
                    if current.status == OrderStatus.REJECTED and not recovered_closing_replacement
                    else "placed"
                )
                if containment_parent:
                    containment_state[containment_parent] = (
                        "rejected" if current.status == OrderStatus.REJECTED else "placed"
                    )
                resolved_recovery_signal_ids.add(signal.id)

        self._active_recovery_symbols = retry_symbols

    @staticmethod
    def _stopped_terminal_evidence(order: Order) -> dict[str, str | int]:
        return {"status": order.status.value, "filled": OpeningPositionMismatch.filled(order)}

    def _stopped_recovery_terminal_matches(
        self, account_id: int, signal: StrategySignal, status: str | None, filled: int | None,
    ) -> bool:
        if signal.outcome not in {"placed", "rejected"} or not signal.order_id or status not in {
            value.value for value in TERMINAL
        }:
            return False
        evidence = (signal.timings or {}).get("stopped_recovery_terminal")
        if evidence != {"status": status, "filled": filled or 0}:
            return False
        cached = self._recent_orders.get((account_id, signal.order_id))
        return cached is None or self._stopped_terminal_evidence(cached) == evidence

    @staticmethod
    def _is_known_opening_order(config: StrategyInstance, signal: StrategySignal, order: Order) -> bool:
        timings = signal.timings or {}
        return (
            config.deployment_key in SIDES
            and config.symbol == signal.symbol == order.symbol
            and signal.order_id == order.id
            and signal.side == order.side.value
            and signal.quantity == order.quantity
            and timings.get("submission_closing") is (order.side == Side.SELL)
            and not timings.get("containment_for_client_order_id")
            and not timings.get("recovery_manual_required")
            and bool(order.client_order_id)
            and order.client_order_id == timings.get("unknown_client_order_id")
        )

    async def _monitor_known_opening_sell(
        self, config: StrategyInstance, signal: StrategySignal, order: Order,
    ) -> None:
        """Keep the stopped leg's proven exit linked to its original broker order."""
        live = order.status not in TERMINAL
        async with db.session() as s, s.begin():
            row = await s.get(StrategySignal, signal.id)
            if row is None or row.order_id != order.id:
                raise BrokerStateMismatch("Stopped opening exit lost its durable order association")
            row.outcome = "placed"
            timings = dict(row.timings or {})
            if live:
                timings["stopped_opening_exit_monitor"] = True
            else:
                timings.pop("stopped_opening_exit_monitor", None)
                timings["restart_reconciled_at"] = utcnow().isoformat()
            row.timings = timings
            row.message = ("Monitoring the stopped leg's confirmed protective sell" if live
                           else "Stopped leg's confirmed protective sell filled")
        if live:
            self._start_stopped_recovery_chase(config.account_id, signal.id, order, instance_id=config.id)

    @staticmethod
    async def _stopped_opening_sells_covered(broker, order: Order, open_orders: list[Order]) -> bool:
        if any(peer.product != order.product for peer in open_orders):
            return False
        try:
            if get_quantity := getattr(broker, "get_position_quantity", None):
                if order.product is None:
                    return False
                quantity = await get_quantity(order.symbol, order.product)
            else:
                positions = await broker.get_positions()
                quantity = sum(position.quantity for position in positions if position.symbol == order.symbol)
        except Exception:
            log.warning("Could not confirm coverage of stopped opening exits on %s", order.symbol, exc_info=True)
            return False
        return quantity >= sum(peer.quantity - peer.filled_quantity for peer in open_orders if peer.side == Side.SELL)

    @staticmethod
    async def _stopped_recovery_position_quantity(broker, config: StrategyInstance, order: Order) -> int:
        positions = [position for position in await broker.get_positions() if position.symbol == order.symbol]
        if config.deployment_key in SIDES and (
            hasattr(broker, "get_position_quantity") or any(position.product is not None for position in positions)
        ):
            positions = [position for position in positions if position.quantity]
            # These historical recovery baselines aggregate the symbol across products. They
            # cannot prove a MARGIN residual if a separate product contributes to that net.
            if (order.product != Product.DELIVERY or len(positions) > 1
                    or any(position.product != Product.DELIVERY for position in positions)):
                raise BrokerStateMismatch(f"Stopped opening recovery cannot verify a single MARGIN position for {order.symbol}")
        return positions[0].quantity if positions else 0

    async def _place_stopped_recovery_containment(
        self,
        config: StrategyInstance,
        original_signal: StrategySignal,
        original_order: Order,
        quantity: int,
        service: BrokerService,
        *,
        side_override: Side | None = None,
        reason: str = "Contain stopped entry fill recovered after restart",
        on_dispatch: Callable[[int], None] | None = None,
    ) -> str:
        """Flatten a stopped strategy's fill without starting the strategy itself."""
        # Claim this exact late entry before any pricing/send await. If its terminal socket event
        # reaches the retained RunningInstance concurrently, the in-memory containment path sees
        # this claim and does not submit a second opposite order for the same fill.
        claim_key = (config.account_id, original_order.id)
        owner = self._containment_claims.setdefault(claim_key, "recovery")
        if owner == "live":
            # The retained callback already owns the exact fill. Recovery must not create a
            # second child while that close is in flight or its durable result is being recorded.
            return "live"
        side = side_override or (
            Side.SELL if original_order.side == Side.BUY else Side.BUY
        )
        order_type, limit_price = OrderType.MARKET, None
        message = "Recovered stopped entry fill"
        if OPTION_SYMBOL.search(original_order.symbol):
            priced = await self._option_price(
                config.account_id,
                original_order.symbol,
                side,
                self.settings.option_exit_limit_buffer_pct,
                use_cache=True,
                prefer_depth=True,
                closing=True,
            )
            if priced is None:
                log.error(
                    "Could not price containment for stopped strategy %s fill %s",
                    config.id,
                    original_order.id,
                )
                return "failed"
            order_type, limit_price = OrderType.LIMIT, priced.limit_price
            message = f"Limit {limit_price:.2f} ({priced.basis})"

        original_client_id = str(
            (original_signal.timings or {}).get("unknown_client_order_id") or ""
        )
        recovery_timings = {"containment_for_client_order_id": original_client_id}
        for marker in (
            "submission_account_position_before",
            "submission_strategy_signed_fills_before",
        ):
            if marker in (original_signal.timings or {}):
                recovery_timings[marker] = original_signal.timings[marker]
        signal = StrategySignal(
            instance_id=config.id,
            symbol=original_order.symbol,
            side=side.value,
            quantity=quantity,
            price=None,
            reason=reason,
            broker=service.name,
            timings=recovery_timings,
            message=message,
        )

        async def remember(prepared: PlaceOrder) -> None:
            if prepared.client_order_id:
                await self._persist_submission_intent(
                    signal,
                    prepared.client_order_id,
                    None,
                    closing=True,
                    account_id=config.account_id,
                )
                if self._containment_claims.get(claim_key) != "recovery":
                    raise OrderError(
                        "In-memory late-fill containment already owns this order",
                    )

        try:
            # The serialized stopped-recovery pass owns this account/symbol lock for its full
            # snapshot/reconciliation window, including this physical containment send.
            order = await service.place_order(
                PlaceOrder(
                    action="place_order",
                    symbol=original_order.symbol,
                    side=side,
                    quantity=quantity,
                    order_type=order_type,
                    limit_price=limit_price,
                    product=original_order.product,
                ),
                priority=True,
                on_prepared=remember,
                on_dispatch=on_dispatch,
            )
        except OrderError as exc:
            signal.outcome, signal.message = "rejected", str(exc)
            if signal.id is not None:
                await self._record(signal, config.account_id)
            log.error(
                "Stopped strategy %s containment was rejected: %s", config.id, exc,
            )
            return "rejected"
        except Exception:
            # If on_prepared committed the client id, this unknown containment now owns the
            # retry/reconciliation path and the original entry may be linked safely.
            if signal.id is not None:
                log.exception(
                    "Stopped strategy %s containment outcome is unknown; durable id retained",
                    config.id,
                )
                return "unknown"
            log.exception("Stopped strategy %s containment was not sent", config.id)
            return "failed"

        signal.order_id = order.id
        if order.status == OrderStatus.REJECTED:
            signal.outcome, signal.message = "rejected", order.reason
            await self._record(signal, config.account_id)
            return "rejected"
        filled = order.filled_quantity or (
            order.quantity if order.status == OrderStatus.FILLED else 0
        )
        if order.status in TERMINAL and filled < quantity:
            signal.outcome = "rejected"
            signal.message = "Recovery containment became terminal before fully filled"
            signal.timings = dict(signal.timings or {}) | {"stopped_recovery_terminal": self._stopped_terminal_evidence(order)}
            await self._record(signal, config.account_id)
            return "rejected"
        if order.status not in TERMINAL:
            signal.outcome = "blocked"
            signal.message = "Recovery containment accepted; monitoring until fully filled"
        else:
            signal.outcome = "placed"
            signal.timings = dict(signal.timings or {}) | {"stopped_recovery_terminal": self._stopped_terminal_evidence(order)}
        await self._record(signal, config.account_id)
        if order.status not in TERMINAL:
            self._start_stopped_recovery_chase(config.account_id, signal.id, order)
            return "unknown"
        return "placed"

    def _start_stopped_recovery_chase(
        self, account_id: int, signal_id: int, order: Order, *, instance_id: int | None = None,
    ) -> None:
        """Keep a restart-recovery close marketable until it becomes terminal.

        The durable signal retains its client/order id, so a restart reconciles the same close.
        """
        key = (account_id, order.id)
        previous = self._recovery_chase_by_order.get(key)
        if previous is not None and not previous.done():
            return

        async def chase() -> None:
            limit = float(order.limit_price or 0)
            delay = self.settings.option_exit_reprice_interval
            while not self._shutting_down:
                await asyncio.sleep(delay)
                if instance_id is not None and instance_id in self.running:
                    return  # the resumed strategy owns this order again
                service = self.service(account_id)
                if service is None or not service.connected:
                    delay = min(max(delay * 2, 0.25), 2.0)
                    continue
                broker = service.require()
                try:
                    rows = await broker.get_orders()
                except Exception:
                    delay = min(max(delay * 2, 0.25), 2.0)
                    continue
                current = next((item for item in rows if item.id == order.id), None)
                if current is None:
                    delay = min(max(delay * 2, 0.25), 2.0)
                    continue
                if current.status in TERMINAL:
                    await self._recover_stopped_unknown_submissions()
                    return
                if current.order_type != OrderType.LIMIT or not OPTION_SYMBOL.search(current.symbol):
                    delay = min(max(delay, 0.25), 2.0)
                    continue
                priced = await self._option_price(
                    account_id,
                    current.symbol,
                    current.side,
                    self.settings.option_exit_limit_buffer_pct,
                    use_cache=True,
                    prefer_depth=True,
                    closing=True,
                )
                if priced is None:
                    delay = min(max(delay * 2, 0.25), 2.0)
                    continue
                target = priced.limit_price
                sign = 1 if current.side == Side.BUY else -1
                if limit and sign * (target - limit) <= 0:
                    delay = self.settings.option_exit_reprice_interval
                    continue
                if instance_id is not None and instance_id in self.running:
                    return
                try:
                    changed = await service.modify_order(
                        current.id, target, priority=True,
                    )
                except Exception:
                    await service.resync()
                    delay = min(max(delay * 2, 0.25), 2.0)
                    continue
                limit = target
                delay = self.settings.option_exit_reprice_interval
                if changed.status in TERMINAL:
                    await self._recover_stopped_unknown_submissions()
                    return

        task = asyncio.create_task(
            chase(), name=f"stopped-recovery-chase-{signal_id}-{order.id}",
        )
        self._chases.add(task)
        self._recovery_chase_by_order[key] = task

        def finished(done: asyncio.Task) -> None:
            self._chases.discard(done)
            if self._recovery_chase_by_order.get(key) is done:
                self._recovery_chase_by_order.pop(key, None)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Stopped recovery chase failed for order %s", order.id,
                    )

        task.add_done_callback(finished)

    def _start_stopped_entry_cancel(
        self, account_id: int, signal_id: int, order: Order,
    ) -> None:
        """Retry cancellation of a stopped strategy's accepted entry until broker-terminal."""
        key = (account_id, order.id)
        previous = self._recovery_chase_by_order.get(key)
        if previous is not None and not previous.done():
            return
        self._stopped_entry_cancel_orders[key] = order

        async def cancel_until_terminal() -> None:
            delay = 0.25
            while not self._shutting_down:
                await asyncio.sleep(delay)
                service = self.service(account_id)
                if service is None or not service.connected:
                    delay = min(delay * 2, 2.0)
                    continue
                current = None
                try:
                    current = await service.cancel_order(order.id, priority=True)
                except Exception:
                    try:
                        await service.resync()
                        current = next(
                            (item for item in await service.require().get_orders()
                             if item.id == order.id),
                            None,
                        )
                    except Exception:
                        current = None
                if current is not None and current.status in TERMINAL:
                    await self._recover_stopped_unknown_submissions()
                    return
                delay = min(delay * 2, 2.0)

        task = asyncio.create_task(
            cancel_until_terminal(),
            name=f"stopped-entry-cancel-{signal_id}-{order.id}",
        )
        self._chases.add(task)
        self._recovery_chase_by_order[key] = task

        def finished(done: asyncio.Task) -> None:
            self._chases.discard(done)
            if self._recovery_chase_by_order.get(key) is done:
                self._recovery_chase_by_order.pop(key, None)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Stopped entry cancellation failed for order %s", order.id,
                    )

        task.add_done_callback(finished)

    def instance_start_lock(self, instance_id: int) -> asyncio.Lock:
        return self._start_locks.setdefault(instance_id, asyncio.Lock())

    async def start(self, instance_id: int, *, manual_start: bool = False) -> None:
        async with self.instance_start_lock(instance_id):
            try:
                await self._start(instance_id, manual_start=manual_start)
            except ReconciliationDeferred as exc:
                await self._start_failed(instance_id, exc)
                return
            self._clear_retry(instance_id)

    async def launch_reference_breakouts(
        self, launcher: RunningInstance, pairs: dict[int, tuple[OptionContract, OptionContract]],
        *, opening_day: date | None = None,
    ) -> None:
        """Create and start an independent same-account breakout for each contract on each launch."""
        dep = self.deployments.get(REFERENCE_LINE_BREAKOUT_KEY)
        service = self.service(launcher.account_id)
        if dep is None or service is None:
            raise OrderError("Reference Line Breakout or the broker account is unavailable")
        symbols = {contract.symbol for pair in pairs.values() for contract in pair}
        prices = {symbol: price for symbol, price in (await service.require().get_quotes(sorted(symbols))).items()
                  if isfinite(price) and price > 0}
        opening_key = f"opening-{launcher.id}-{opening_day.isoformat()}" if opening_day else None

        async with self.instance_start_lock(launcher.id):
            if self.running.get(launcher.id) is not launcher or self._shutting_down:
                return
            children: list[StrategyInstance] = []
            async with db.session() as session, session.begin():
                if opening_key is not None and await session.scalar(
                    select(StrategyInstance.id).where(
                        StrategyInstance.account_id == launcher.account_id,
                        StrategyInstance.deployment_key == dep.key,
                        StrategyInstance.launch_key == opening_key,
                    ).limit(1)
                ) is not None:
                    # A restart can happen after the children are committed but before the
                    # launcher saves its daily checkpoint.
                    return
                for level, pair in pairs.items():
                    if any(contract.symbol not in prices for contract in pair):
                        log.warning("Strategy %s: missing option CMP for NIFTY level %s", launcher.id, level)
                        continue
                    launch_key = opening_key or uuid4().hex
                    for contract in pair:
                        symbol = contract.symbol
                        params = dep.params_with_overrides({"reference_price": prices[symbol]})
                        # Persist the start intent with the row so a process restart can
                        # resume it through the normal strategy reconciliation path.
                        child = StrategyInstance(
                            account_id=launcher.account_id, deployment_key=dep.key, symbol=symbol,
                            launch_key=launch_key, status="running",
                            timeframe=dep.timeframe, **(dep.settings() | {"params": params.model_dump(mode="json")}),
                        )
                        session.add(child)
                        children.append(child)
            for child in children:
                try:
                    await self.start(child.id)
                except (OrderError, StrategyError, ValueError) as exc:
                    await self._set_status(child.id, "error", str(exc)[:1024])

    async def _recover_durable_unknown_submissions(
        self, config: StrategyInstance, service: BrokerService,
    ) -> None:
        """Recover client-id ownership left by a crash, or refuse an unsafe restart.

        A transport failure is saved as a blocked signal with its generated client id in timing
        metadata. Absence from one orderbook snapshot is not proof FYERS never accepted it, so an
        unresolved id remains an explicit manual/retry-start blocker rather than being resent.
        """
        async with db.session() as s:
            rows = list(await s.scalars(
                select(StrategySignal)
                .where(
                    StrategySignal.instance_id == config.id,
                    StrategySignal.outcome == "blocked",
                    StrategySignal.order_id.is_(None),
                )
                .order_by(StrategySignal.id.desc())
            ))
        unresolved = [
            (row, str((row.timings or {}).get("unknown_client_order_id") or ""))
            for row in rows
        ]
        unresolved = [(row, client_id) for row, client_id in unresolved if client_id]
        if not unresolved:
            return
        if not service.connected:
            raise BrokerUnavailable(
                "A previous order submission is unresolved and the broker is disconnected"
            )
        try:
            orders = await service.require().get_orders()
        except Exception as exc:
            raise BrokerUnavailable(
                f"Could not reconcile previous unknown order submissions: {exc}"
            ) from exc
        by_client_id = {order.client_order_id: order for order in orders if order.client_order_id}
        missing = [client_id for _, client_id in unresolved if client_id not in by_client_id]
        if missing:
            raise BrokerStateMismatch(
                "Previous order submission outcome is still unknown; refusing to resend "
                f"client ids {sorted(missing)}"
            )
        async with db.session() as s, s.begin():
            for previous, client_id in unresolved:
                row = await s.get(StrategySignal, previous.id)
                if row is None or row.outcome != "blocked" or row.order_id is not None:
                    continue
                order = by_client_id[client_id]
                row.order_id = order.id
                if order.status == OrderStatus.REJECTED:
                    row.outcome = "rejected"
                    row.message = order.reason or "Recovered broker rejection after restart"
                else:
                    row.outcome = "placed"
                    note = "Recovered broker order by client id after restart"
                    row.message = f"{row.message}; {note}"[:512] if row.message else note
                row.timings = dict(row.timings or {}) | {
                    "restart_reconciled_at": utcnow().isoformat(),
                }
        await self._refresh_durable_unknown_symbols()

    async def _start(self, instance_id: int, *, manual_start: bool = False) -> None:
        if instance_id in self.running:
            return
        if instance_id in self._stopping:
            raise StrategyError("Strategy is still stopping; wait for it to finish")
        async with db.session() as s:
            config = await s.get(StrategyInstance, instance_id)
        if config is None:
            raise StrategyError(f"No strategy instance {instance_id}")
        if config.status == "archived":
            raise StrategyError("This instance is archived; add it again to use it")
        dep = self.deployments.get(config.deployment_key)
        if dep is None:
            raise StrategyError(f"{config.deployment_key!r} is not in deployments.py")
        try:
            dep.check_timeframe(config.timeframe)
            dep.strategy.check_symbol(config.symbol)
        except ValueError as e:
            raise StrategyError(str(e)) from e
        held = (config.last_error or "").startswith(RECONCILIATION_HOLD_PREFIX)
        service = self.service(config.account_id)
        if service is None:
            if held:
                raise ReconciliationDeferred(f"{RECONCILIATION_HOLD_PREFIX}Broker account is unavailable")
            if dep.strategy.keep_running_on_reconciliation_error:
                raise ReconciliationDeferred("Broker account is unavailable for reconciliation")
            raise StrategyError("Its broker account is not available (deleted?)")
        if dep.strategy.paper_only and service.name != "paper":
            raise StrategyError("This strategy requires a paper account")
        brokers = dep.strategy.required_execution_brokers
        if brokers and service.name not in brokers:
            names = " or ".join(broker.upper() for broker in brokers)
            raise StrategyError(f"This strategy requires a live {names} account")
        keep_active = dep.strategy.keep_running_on_reconciliation_error
        try:
            await self._reconcile_startup(config, service, attribute_exits=not keep_active)
        except Exception as exc:
            if held and (isinstance(exc, BrokerStateMismatch) or _retryable(exc)):
                raise ReconciliationDeferred(f"{RECONCILIATION_HOLD_PREFIX}{exc}") from exc
            if keep_active:
                raise ReconciliationDeferred(str(exc)) from exc
            raise

        inst = RunningInstance(config, self.settings.strategy_queue_size)
        if service.broker is not None:
            inst.tick_size = await service.broker.get_tick_size(config.symbol)
            if config.size_mode == "capital":
                inst.lot_size = await service.broker.get_lot_size(config.symbol) or 1
            elif dep.strategy.uses_instrument_lot(config.symbol):
                broker_lot = await service.broker.get_lot_size(config.symbol)
                derivative = OPTION_SYMBOL.search(config.symbol) or config.symbol.endswith("FUT") or ARROW_FUTURE.fullmatch(config.symbol)
                inst.lot_size = broker_lot or (0 if derivative else 1)
        (inst.position, inst.positions, inst.filled, inst.pending_order_ids,
         inst.last_fill_price, inst.entry_fill_at, inst.entry_order_id,
         auxiliary_recovery_order_ids) = await self._load_position(
            config, primary_symbol_only=dep.strategy.primary_symbol_only,
        )
        if dep.strategy.track_primary_entry_fill:
            await self._restore_primary_entry_fill(inst)
        if config.deployment_key in OPEN_REFERENCE_DEPLOYMENTS and inst.pending_order_ids:
            for order_id, limit, order_type, filled, timings, reason in await self._legacy_opening_stop_orders(config):
                if order_id not in inst.pending_order_ids:
                    continue
                self._order_closing[(inst.account_id, order_id)] = True
                if reason != BROKER_STOP_REASON:
                    inst.legacy_opening_stop_exit_ids.add(order_id)
                    continue
                inst.broker_stop_limits[order_id] = float(
                    limit or (timings or {}).get("broker_stop_limit_price") or 0
                )
                if order_type == OrderType.LIMIT.value or filled:
                    inst.broker_stop_triggered_ids.add(order_id)
        if config.deployment_key in SIDES and (inst.position or inst.pending_order_ids):
            await self._restore_opening_reentry(inst)
        inst.orders_today = await self._orders_today(instance_id)
        if inst.position or inst.pending_order_ids:
            inst.held_symbol = await self._held_symbol(config)
        recovery_order_ids = {
            order_id
            for order_id in [inst.entry_order_id, *sorted(inst.pending_order_ids)]
            if order_id is not None
        }
        auxiliary_positions = (
            {
                symbol: quantity for symbol, quantity in inst.positions.items()
                if symbol != inst.symbol and quantity
            }
            if dep.strategy.primary_symbol_only else {}
        )
        inst.recoverable_strategy_state = await self._load_latest_recoverable_strategy_state(
            config,
            recovery_order_ids,
            auxiliary_recovery_order_ids,
            auxiliary_positions,
        )
        broker_exit_reconciled = (
            service.name != "paper" and not inst.positions and not inst.pending_order_ids
            and await self._latest_fill_was_reconciled_exit(instance_id)
        )
        context = StrategyContext(
            self, inst, manual_start=manual_start, broker_exit_reconciled=broker_exit_reconciled,
        )
        params = dep.params_with_overrides(config.params or {})
        inst.strategy = dep.strategy(params, context, TIMEFRAMES[config.timeframe])
        try:
            await inst.strategy.on_start()
        except StrategyError:
            raise
        except Exception as exc:
            raise StrategyError(f"Strategy could not initialize safely: {exc}") from exc
        if inst.strategy.fast_reversal_ledger:
            runtime = self.accounts.get(config.account_id)
            if runtime is not None:
                await runtime.ledger.prepare_fast_flat_reversal()
        self.running[instance_id] = inst
        if service.name == "arrow" and PAIR_BY_LEG.get(config.deployment_key) == OPEN_REFERENCE_TP50_KEY:
            context.start_crossover_dispatcher()
        for order_id in inst.pending_order_ids:
            key = (config.account_id, order_id)
            self._order_instances[key] = inst
            self._preloaded_opening_orders.discard(key)
        inst.worker = asyncio.create_task(self._work(inst))
        inst.clock = asyncio.create_task(self._clock(inst))
        # A broker callback can arrive while on_start() is cancelling a recovered entry, before
        # the instance is registered above. Replay that cached update now so a racing fill is
        # visible to the strategy and its containment clock before any chaser is resumed.
        self._apply_recent_pending_updates(inst)
        if self.settings.strategy_reconcile_interval > 0 and self._reconcile_task is None:
            self._reconcile_task = asyncio.create_task(self._reconciliation_loop())
        await self._set_status(instance_id, "running", None)
        await self._resume_pending_option_chase(inst)

        if service.connected:
            try:
                watched = [config.symbol]
                if (
                    inst.held_symbol
                    and inst.strategy is not None
                    and inst.strategy.low_latency_option_pricing
                ):
                    watched.append(inst.held_symbol)
                await service.broker.subscribe(watched)
            except Exception as e:
                # Stays running; the broker re-subscribes watched symbols when it (re)connects.
                log.warning("Strategy %s: could not subscribe %s: %s", instance_id, watched, e)

    async def _legacy_opening_stop_orders(self, config: StrategyInstance) -> list:
        async with db.session() as session:
            return list((await session.execute(
                select(OrderRecord.id, OrderRecord.limit_price, OrderRecord.order_type,
                       OrderRecord.filled_quantity, StrategySignal.timings, StrategySignal.reason)
                .join(StrategySignal, StrategySignal.order_id == OrderRecord.id)
                .where(OrderRecord.account_id == config.account_id, OrderRecord.symbol == config.symbol,
                       OrderRecord.status.not_in([status.value for status in TERMINAL]),
                       StrategySignal.instance_id == config.id, StrategySignal.outcome == "placed",
                       StrategySignal.reason.in_((BROKER_STOP_REASON, "1-point stop", "Re-entry 1-point stop")))
            )).all())

    async def _reconcile_startup(
        self, config: StrategyInstance, service: BrokerService, *, attribute_exits: bool,
    ) -> None:
        unresolved = [
            client_id for (_, client_id), pending in self._pending_submissions.items()
            if pending.instance_id == config.id
        ]
        if unresolved:
            raise BrokerStateMismatch(
                "Cannot restart while a previous order submission is still being reconciled "
                f"(client ids {sorted(unresolved)})"
            )
        await self._recover_durable_unknown_submissions(config, service)
        if service.name == "paper":
            return
        if not service.connected:
            raise BrokerUnavailable(f"Broker not connected: {service.not_connected_reason}")
        await service.resync()
        if service.last_resync_error:
            raise BrokerUnavailable(f"Broker order reconciliation failed: {service.last_resync_error}")
        if not service.records_reliable():
            raise BrokerUnavailable("Trade ledger has unsaved broker updates")
        if config.deployment_key in OPEN_REFERENCE_DEPLOYMENTS:
            stops = await self._legacy_opening_stop_orders(config)
            for order_id in dict.fromkeys(row[0] for row in stops):
                try:
                    await service.cancel_order(order_id)
                except Exception as error:
                    log.info("Strategy %s: legacy stop %s remains pending cancellation: %s", config.id, order_id, error)
        try:
            external_longs = await self._reconcile_broker_state(config, service)
        except OpeningPositionMismatch as mismatch:
            await self._cancel_uncovered_opening_sells(service, mismatch)
            raise
        except BrokerExitPending as mismatch:
            if not attribute_exits:
                raise
            async with AsyncExitStack() as locks:
                for symbol in sorted(mismatch.quantities):
                    await locks.enter_async_context(self._submission_scope((config.account_id, symbol)))
                external_longs = await self._reconcile_broker_state(
                    config, service, exit_recovery_symbols=mismatch.quantities.keys(),
                )
        self._external_nifty_longs[config.id] = external_longs

    async def stop(self, instance_id: int, status: str = "stopped", error: str | None = None) -> None:
        if status == "stopped":
            async with self.instance_start_lock(instance_id):
                await self._stop(instance_id, status, error)
                self._clear_retry(instance_id)
        else:
            await self._stop(instance_id, status, error)

    async def _stop(self, instance_id: int, status: str, error: str | None) -> None:
        inst = self.running.pop(instance_id, None)
        if inst is not None:
            self._stopping[instance_id] = inst
            for order_id in inst.pending_order_ids:
                self._stop_fill_baseline.setdefault(
                    (inst.account_id, order_id), inst.filled.get(order_id, 0),
                )
            for pending in self._pending_submissions.values():
                if pending.instance is inst:
                    pending.stopped = True
        try:
            if inst is not None:
                await self._end_worker(inst)
                if checkpoint := self._strategy_checkpoints.get(instance_id):
                    await asyncio.shield(checkpoint)
                if status == "stopped":
                    inst.reconciliation_error = None
                    inst.reconciliation_hold = False
                if inst.strategy is not None:
                    try:
                        await inst.strategy.on_stop()
                    except Exception:
                        log.exception("Strategy %s on_stop failed", instance_id)
            await self._set_status(instance_id, status, error)
        finally:
            if inst is not None and self._stopping.get(instance_id) is inst:
                del self._stopping[instance_id]
        service = self.service(inst.account_id) if inst is not None else None
        if service is not None and service.connected:
            candidates = {inst.symbol}
            if inst.held_symbol:
                candidates.add(inst.held_symbol)
            candidates.update(inst.preselected_option_symbols)
            unwatched = sorted(candidates - service.watched_symbols())
            try:
                if unwatched:
                    await service.broker.unsubscribe(unwatched)
                    for symbol in unwatched:
                        self._forget_option_price(inst.account_id, symbol)
            except Exception:
                pass

    async def stop_all(self, account_ids: set[int] | None = None) -> list[int]:
        """Kill switch: stop every running instance (of these accounts only, if given)."""
        launchers = [i for i, inst in self.running.items()
                     if inst.config.deployment_key == NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY
                     and (account_ids is None or inst.account_id in account_ids)]
        for instance_id in launchers:
            await self.stop(instance_id)
        ids = [i for i, inst in self.running.items() if account_ids is None or inst.account_id in account_ids]
        if self._retries:
            async with db.session() as s:
                waiting = list(await s.scalars(
                    select(StrategyInstance.id).where(
                        StrategyInstance.id.in_(self._retries),
                        StrategyInstance.deployment_key.in_(self.reconciliation_active_keys)
                        | StrategyInstance.last_error.startswith(RECONCILIATION_HOLD_PREFIX),
                        *([StrategyInstance.account_id.in_(account_ids)] if account_ids is not None else []),
                    )
                ))
            ids.extend(i for i in waiting if i not in ids and (i in self.running or i in self._retries))
        for instance_id in ids:
            await self.stop(instance_id)
        return launchers + ids

    @property
    def reconciliation_active_keys(self) -> set[str]:
        return {
            key for key, dep in self.deployments.items()
            if dep.strategy.keep_running_on_reconciliation_error
        }

    def opening_reference_hedge_targets(self, account_id: int) -> dict[str, int]:
        if account_id in self.opening_options.paused_accounts:
            return {}
        totals = {"CE": 0, "PE": 0} | self.opening_options.hedge_armed_units.get(account_id, {})
        for inst in self.running.values():
            if inst.account_id != account_id or inst.config.deployment_key not in OPEN_REFERENCE_DEPLOYMENTS:
                continue
            if inst.config.deployment_key in SIDES and not self.opening_options.entry_enabled(inst.config):
                continue
            if NIFTY_OPTION_SYMBOL.fullmatch(inst.symbol):
                sides = (inst.symbol[-2:],)
            elif NIFTY_FUTURE.fullmatch(inst.symbol):
                sides = ("CE", "PE")
            else:
                continue
            quantity = inst.strategy.ctx.quantity
            if inst.lot_size and quantity > 0 and quantity % inst.lot_size == 0:
                for side in sides:
                    totals[side] += quantity
        if not any(totals.values()):
            return {}
        return {side: quantity or max(totals.values()) for side, quantity in totals.items()}

    def strategy_active(self, row: StrategyInstance) -> bool:
        return row.id in self.running or row.status == "running" or (
            row.status == "error"
            and (row.last_error or "").endswith(RETRY_NOTE)
            and (row.deployment_key in self.reconciliation_active_keys
                 or (row.last_error or "").startswith(RECONCILIATION_HOLD_PREFIX))
        )

    async def quiesce(self) -> None:
        """Stop strategy producers while retaining attribution for final broker callbacks."""
        if self._quiesced:
            return
        self._quiesced = True
        self._shutting_down = True
        if self._reconcile_task is not None:
            self._reconcile_task.cancel()
            self._reconcile_task = None
        if self._retry_task is not None:
            # Waiting instances keep their retry note, so the next start resumes them too.
            self._retry_task.cancel()
            self._retry_task = None
        if self._stopped_recovery_retry_task is not None:
            self._stopped_recovery_retry_task.cancel()
            await asyncio.gather(
                self._stopped_recovery_retry_task, return_exceptions=True,
            )
            self._stopped_recovery_retry_task = None
        # The background poller may have been waiting for an id_fyers order to appear. Give every
        # durable stopped intent a final bounded reconciliation window while broker REST/socket
        # access is still live, so a newly visible entry joins the cancellation drain below.
        durable_recovery_deadline = asyncio.get_running_loop().time() + 5
        while True:
            try:
                async with asyncio.timeout_at(durable_recovery_deadline):
                    await self._recover_stopped_unknown_submissions()
            except TimeoutError:
                self._stopped_recovery_retry_needed = True
                log.error("Timed out reconciling durable stopped orders before shutdown")
                break
            except Exception:
                self._stopped_recovery_retry_needed = True
                log.exception("Final stopped-order recovery pass failed during shutdown")
            if not self._stopped_recovery_retry_needed:
                break
            remaining = durable_recovery_deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                log.error("Timed out reconciling durable stopped orders before shutdown")
                break
            await asyncio.sleep(min(0.1, remaining))
        # Finish/cancel workers before snapshotting chasers. A placement or its early socket OPEN
        # can start one while _end_worker waits for the request lock.
        for inst in self.running.values():
            await self._end_worker(inst)
            if inst.strategy is not None:
                try:
                    await inst.strategy.on_stop()
                except Exception:
                    log.exception("Strategy %s on_stop failed", inst.id)
        chase_tasks = list(self._chases)
        for task in chase_tasks:
            task.cancel()
        if chase_tasks:
            await asyncio.gather(*chase_tasks, return_exceptions=True)
        # Unknown HTTP outcomes have no broker order id yet, so the cancellation loop below
        # cannot see them. Reconcile their durable client ids while sockets/REST are still live;
        # a discovered entry becomes an owned order that can then be cancelled or contained.
        unknown_deadline = asyncio.get_running_loop().time() + SHUTDOWN_ORDER_TIMEOUT
        while True:
            unknowns = [
                pending for pending in self._pending_submissions.values()
                if pending.submission_unknown
            ]
            if not unknowns:
                break
            remaining = unknown_deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                log.error(
                    "Timed out reconciling unknown order submissions before broker shutdown: %s",
                    sorted(
                        pending.request.client_order_id for pending in unknowns
                        if pending.request.client_order_id
                    ),
                )
                break
            accounts = {pending.instance.account_id for pending in unknowns}
            connected_services = [
                service
                for account_id in accounts
                if (service := self.service(account_id)) is not None and service.connected
            ]
            if not connected_services:
                log.error(
                    "Cannot reconcile unknown submissions during shutdown: brokers disconnected",
                )
                break
            try:
                async with asyncio.timeout_at(unknown_deadline):
                    await asyncio.gather(*(service.resync(recovery_priority=True) for service in connected_services))
            except TimeoutError:
                continue  # The next pass logs the unresolved client IDs at the deadline.
            await asyncio.sleep(min(0.1, max(unknown_deadline - asyncio.get_running_loop().time(), 0)))
        # Close the race in which a manually stopped strategy still has a risk-increasing entry
        # at the exchange when broker sockets are torn down. Cancel every such order while the
        # service is connected and attribution is intact. If a fill wins the cancel race, the
        # normal stopped-entry path starts containment below before account shutdown proceeds.
        entry_cancel_deadline = asyncio.get_running_loop().time() + SHUTDOWN_ORDER_TIMEOUT
        while True:
            entries = [
                (key, inst)
                for key, inst in list(self._order_instances.items())
                if self._order_closing.get(key) is False
                and key[1] in inst.pending_order_ids
            ]
            if not entries:
                break
            remaining = entry_cancel_deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                log.error(
                    "Timed out cancelling risk-increasing orders before broker shutdown: %s",
                    sorted(key for key, _ in entries),
                )
                break
            for key, inst in entries:
                # Preserve any quantity already filled before shutdown. Only the extra fill
                # that beats this cancellation is flattened by stopped-entry containment.
                self._stop_fill_baseline.setdefault(key, inst.filled.get(key[1], 0))
            try:
                async with asyncio.timeout_at(entry_cancel_deadline):
                    await asyncio.gather(*(
                        self._cancel_unfilled(inst, key[1], "server shutdown before entry became terminal")
                        for key, inst in entries
                    ))
                    accounts = {key[0] for key, _ in entries}
                    await asyncio.gather(*(
                        service.resync(recovery_priority=True)
                        for account_id in accounts
                        if (service := self.service(account_id)) is not None and service.connected
                    ))
            except TimeoutError:
                continue
            await asyncio.sleep(min(0.1, max(entry_cancel_deadline - asyncio.get_running_loop().time(), 0)))
        # Startup recovery can own stopped entry orders without a RunningInstance, so they are
        # not visible in the ordinary loop above. Retry their cancellation explicitly before the
        # account sockets are closed; if a fill wins, run the durable containment state machine.
        recovered_cancel_deadline = asyncio.get_running_loop().time() + SHUTDOWN_ORDER_TIMEOUT
        while self._stopped_entry_cancel_orders:
            remaining = recovered_cancel_deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                log.error(
                    "Timed out cancelling recovered stopped entries before broker shutdown: %s",
                    sorted(self._stopped_entry_cancel_orders),
                )
                break
            try:
                async with asyncio.timeout_at(recovered_cancel_deadline):
                    for key, known in list(self._stopped_entry_cancel_orders.items()):
                        service = self.service(key[0])
                        if service is None or not service.connected:
                            continue
                        current = known
                        if current.status not in TERMINAL:
                            try:
                                current = await service.cancel_order(key[1], priority=True)
                            except Exception:
                                try:
                                    current = next((item for item in await service.recovery_orderbook()
                                                    if item.id == key[1]), current)
                                except Exception:
                                    continue
                        if current.status in TERMINAL:
                            await self._recover_stopped_unknown_submissions()
                            self._stopped_entry_cancel_orders.pop(key, None)
            except TimeoutError:
                continue
            if self._stopped_entry_cancel_orders:
                await asyncio.sleep(min(0.1, max(recovered_cancel_deadline - asyncio.get_running_loop().time(), 0)))
        # A containment task may be inside BrokerService's shielded placement. Cancelling its
        # caller would not cancel the physical send and would discard the code that attaches the
        # result. Give active emergency closes a bounded window to finish while broker sockets
        # are still alive; unresolved intent is already durable and is recovered on restart.
        deadline = asyncio.get_running_loop().time() + 5
        while True:
            containment_tasks = {
                task for task in self._containment_tasks.values() if not task.done()
            }
            if not containment_tasks:
                break
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            await asyncio.wait(containment_tasks, timeout=remaining)

    async def shutdown(self) -> None:
        """Finalize shutdown; statuses stay "running" so they resume on the next start."""
        await self.quiesce()

        task_sets = (
            self._subscription_tasks,
            self._execution_timing_tasks,
            self._submission_reconcile_tasks,
            self._submission_persistence_tasks,
            self._signal_record_tasks,
        )
        deadline = asyncio.get_running_loop().time() + 5
        while True:
            for tasks in task_sets:
                tasks.difference_update({task for task in tasks if task.done()})
            pending = set().union(*task_sets, set(self._containment_tasks.values()))
            pending.update(t for t in self._strategy_checkpoints.values() if not t.done())
            if not pending:
                break
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            await asyncio.wait(pending, timeout=remaining)
        pending = set().union(*task_sets, set(self._containment_tasks.values()))
        pending.update(t for t in self._strategy_checkpoints.values() if not t.done())
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        for tasks in task_sets:
            tasks.clear()
        self.running.clear()
        self._order_instances.clear()
        self._order_symbols.clear()
        self._preloaded_opening_orders.clear()
        self._order_closing.clear()
        self._stop_fill_baseline.clear()
        self._containment_tasks.clear()
        self._containment_task_symbols.clear()
        self._containment_claims.clear()
        self._recovery_chase_by_order.clear()
        self._stopped_entry_cancel_orders.clear()
        self._recovery_submission_symbols.clear()
        self._active_recovery_symbols.clear()
        self._active_recovery_locks.clear()
        self._manual_reconciliation_symbols.clear()
        self._external_nifty_longs.clear()
        self._pending_submissions.clear()
        self._intent_persistence_by_signal.clear()
        self._durability_by_signal.clear()
        self._intent_persistence_tails.clear()
        self._unbound_submission_ids.clear()
        self._durability_proof_by_order.clear()

    async def _reconciliation_loop(self) -> None:
        """Periodically prove that every real-broker strategy still matches broker truth."""
        interval = self.settings.strategy_reconcile_interval
        deadline = monotonic() + interval
        hold_deadline: float | None = None
        while True:
            now = monotonic()
            if not any(inst.reconciliation_hold for inst in self.running.values()):
                hold_deadline = None
            elif hold_deadline is None:
                hold_deadline = now + RECONCILIATION_HOLD_RETRY_INTERVAL
            next_deadline = min(deadline, hold_deadline) if hold_deadline is not None else deadline
            try:
                await asyncio.wait_for(self._opening_reconciliation_wakeup.wait(),
                                       max(0.0, next_deadline - now))
            except TimeoutError:
                pass
            urgent = self._opening_reconciliation_wakeup.is_set()
            self._opening_reconciliation_wakeup.clear()
            if urgent and any(inst.opening_position_needs_audit for inst in self.running.values()):
                # Let the external update settle and limit repeated account reads during a lag.
                await asyncio.sleep(1.0)
            now = monotonic()
            periodic = now >= deadline
            if periodic:
                deadline = now + interval
            full_audit = periodic and in_market_hours()
            hold_due = hold_deadline is not None and now >= hold_deadline
            if hold_deadline is not None and (hold_due or full_audit):
                hold_deadline = now + RECONCILIATION_HOLD_RETRY_INTERVAL
            try:
                if full_audit:
                    await self._reconcile_running()
                else:
                    affected = {inst.account_id for inst in self.running.values()
                                if (urgent or periodic) and inst.opening_position_needs_audit}
                    if affected:
                        await self._reconcile_running(account_ids=affected)
                    if hold_due:
                        held_accounts = {inst.account_id for inst in self.running.values()
                                         if inst.reconciliation_hold} - affected
                        if held_accounts:
                            await self._reconcile_running(account_ids=held_accounts, held_only=True)
            except Exception:
                # Per-account failures are handled below. Keep an unexpected bug from silently
                # killing all future safety checks.
                log.exception("Periodic strategy reconciliation failed")
            if any(inst.opening_position_needs_audit for inst in self.running.values()):
                self._opening_reconciliation_wakeup.set()

    async def _reconcile_running(
        self, *, account_ids: set[int] | None = None, held_only: bool = False,
    ) -> None:
        by_account: dict[int, list[RunningInstance]] = {}
        for inst in list(self.running.values()):
            if account_ids is not None and inst.account_id not in account_ids:
                continue
            service = self.service(inst.account_id)
            if service is not None and service.name != "paper":
                by_account.setdefault(inst.account_id, []).append(inst)

        for account_id, instances in by_account.items():
            targets = [inst for inst in instances if not held_only or inst.reconciliation_hold]
            if not targets:
                continue
            service = self.service(account_id)
            failure: str | None = None
            retry = False
            snapshot_unavailable = False
            acquired: list[asyncio.Lock] = []
            reconciled: dict[int, dict[str, int]] = {}
            instance_failures: dict[int, StrategyError] = {}
            errors: dict[int, str | None] = {}
            opening_shortfalls: dict[str, OpeningPositionMismatch] = {}
            live_audit = {
                inst: inst.execution_revision for inst in instances
                if not inst.reconciliation_hold and (
                    inst.strategy.trade_during_reconciliation
                    or inst.strategy.reconcile_external_nifty_longs
                    or inst.strategy.independent_option_legs
                )
            }
            locked_audit: dict[RunningInstance, int] = {}
            try:
                # A low-latency instance can dispatch during a broker audit. If it does,
                # discard the overlapping snapshot and compare again on the next audit.
                for inst in sorted(instances, key=lambda item: item.id):
                    if inst not in live_audit:
                        await inst.lock.acquire()
                        acquired.append(inst.lock)
                if any(inst.lock.locked() for inst in live_audit):
                    continue
                if service is None or not service.connected:
                    reason = service.not_connected_reason if service else "account unavailable"
                    raise BrokerUnavailable(f"Periodic broker reconciliation unavailable: {reason}")
                await service.resync()
                if not service.records_reliable():
                    raise BrokerUnavailable("Trade ledger has unsaved broker updates")
                if service.last_resync_error:
                    raise PeriodicSnapshotUnavailable(
                        f"Periodic order reconciliation failed: {service.last_resync_error}"
                    )
                broker = service.require()
                # Broker order callbacks can advance positions even while request locks are held.
                locked_audit = {inst: inst.execution_revision for inst in instances if inst not in live_audit}
                try:
                    snapshot = await asyncio.gather(broker.get_positions(), broker.get_orders())
                except Exception as exc:
                    raise PeriodicSnapshotUnavailable(f"Could not read broker positions/orders: {exc}") from exc
                for inst in targets:
                    if self.running.get(inst.id) is inst:
                        try:
                            reconciled[inst.id] = await self._reconcile_broker_state(
                                inst.config, service, snapshot, running=inst,
                            )
                        except StrategyError as exc:
                            instance_failures[inst.id] = exc
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
                retry = _retryable(exc)
                snapshot_unavailable = (
                    isinstance(exc, PeriodicSnapshotUnavailable)
                    and service is not None and service.connected and service.records_reliable()
                )
            finally:
                audit_overlapped = any(
                    inst.lock.locked() or inst.execution_revision != revision
                    for inst, revision in live_audit.items()
                ) or any(
                    inst.execution_revision != revision for inst, revision in locked_audit.items()
                )
                if not audit_overlapped:
                    for inst in targets:
                        if self.running.get(inst.id) is not inst:
                            continue
                        instance_failure = instance_failures.get(inst.id)
                        error = failure or (
                            f"{type(instance_failure).__name__}: {instance_failure}"
                            if instance_failure is not None else None
                        )
                        errors[inst.id] = error
                        if isinstance(instance_failure, OpeningPositionMismatch):
                            inst.opening_position_error = str(instance_failure)
                            inst.opening_position_needs_audit = False
                            if instance_failure.open_sell_ids:
                                opening_shortfalls[instance_failure.symbol] = instance_failure
                        elif self._opening_leg(inst, inst.symbol) and isinstance(
                            instance_failure, (BrokerStateMismatch, BrokerExitPending),
                        ):
                            inst.opening_position_error = str(instance_failure)
                            inst.opening_position_needs_audit = False
                        elif error is None and inst.id in reconciled:
                            inst.opening_position_error = None
                            inst.opening_position_needs_audit = False
                        # Set or clear the hold before another request can acquire the order lock.
                        if isinstance(instance_failure, (BrokerStateMismatch, BrokerExitPending)):
                            if not inst.reconciliation_hold:
                                self._opening_reconciliation_wakeup.set()
                            inst.reconciliation_hold = True
                            inst.reconciliation_error = f"{RECONCILIATION_HOLD_PREFIX}{instance_failure}"
                        elif error is None and inst.id in reconciled:
                            inst.reconciliation_hold = False
                            inst.reconciliation_error = None
                        elif (error is not None and not inst.reconciliation_hold
                              and inst.strategy.keep_running_on_reconciliation_error):
                            inst.reconciliation_error = error
                for lock in reversed(acquired):
                    lock.release()

            if audit_overlapped:
                continue
            if failure is None:
                self._external_nifty_longs.update(reconciled)
            for shortfall in opening_shortfalls.values():
                await self._cancel_uncovered_opening_sells(service, shortfall)
            for inst in targets:
                instance_failure = instance_failures.get(inst.id)
                error = errors.get(inst.id)
                if (inst.reconciliation_hold or inst.published_reconciliation_error
                        or inst.strategy.keep_running_on_reconciliation_error):
                    await self._publish_reconciliation_status(inst)
                    if (isinstance(instance_failure, BrokerExitPending)
                            and not inst.strategy.keep_running_on_reconciliation_error):
                        await self._recover_running_broker_exit(inst, service, instance_failure)
                    continue
                if error is None or self.running.get(inst.id) is not inst:
                    continue
                if snapshot_unavailable and inst.strategy.trade_without_periodic_snapshot:
                    log.warning("Strategy %s: periodic audit deferred; trading continues (%s)", inst.id, error)
                    continue
                async with self._start_locks.setdefault(inst.id, asyncio.Lock()):
                    if self.running.get(inst.id) is not inst:
                        continue
                    await self.stop(inst.id, "error", _with_retry_note(error) if retry else error)
                    if retry:
                        self._schedule_retry(inst.id)

    async def _recover_running_broker_exit(
        self, inst: RunningInstance, service: BrokerService, pending: BrokerExitPending,
    ) -> None:
        if not pending.quantities:
            return
        async with AsyncExitStack() as locks:
            for symbol in sorted(pending.quantities):
                await locks.enter_async_context(self._submission_scope((inst.account_id, symbol)))
            await locks.enter_async_context(inst.lock)
            if self.running.get(inst.id) is not inst or not inst.reconciliation_hold:
                return
            try:
                external_longs = await self._reconcile_broker_state(
                    inst.config, service, running=inst, exit_recovery_symbols=pending.quantities.keys(),
                )
            except StrategyError:
                # Keep the hold until the synchronized ledger has unambiguous evidence.
                return
            self._external_nifty_longs[inst.id] = external_longs
            inst.reconciliation_hold = False
            inst.reconciliation_error = None
        await self._publish_reconciliation_status(inst)

    @staticmethod
    def _opening_margin_quantity(positions: list, symbol: str) -> int | None:
        contract_positions = [p for p in positions if p.symbol == symbol and p.quantity]
        if any(p.product is None for p in contract_positions):
            return None
        return sum(p.quantity for p in contract_positions if p.product == Product.DELIVERY)

    async def _cancel_uncovered_opening_sells(self, service: BrokerService, mismatch: OpeningPositionMismatch) -> None:
        if not mismatch.open_sell_ids or mismatch.actual is None:
            return

        def request_reaudit() -> None:
            for inst in self.running.values():
                if inst.account_id == service.account_id and self._opening_leg(inst, mismatch.symbol):
                    inst.opening_position_needs_audit = True
                    self._opening_reconciliation_wakeup.set()

        def cached_coverage_buys() -> dict[str, int]:
            return mismatch.coverage_buy_fills([
                order for (account_id, _), order in self._recent_orders.items() if account_id == service.account_id
            ])

        cached_buys_before = cached_coverage_buys()
        # The positions feed may be first to reflect one leg's sell. Check the owned order book
        # on both sides of the position response before using the apparent shortage.
        await asyncio.sleep(0.5)
        try:
            async with asyncio.timeout(3.0):
                broker = service.require()
                first_book = await service.recovery_orderbook()
                before = mismatch.order_states(first_book)
                coverage_before = mismatch.coverage_buy_fills(first_book)
                positions = await broker.get_positions()
                position_sampled_at = monotonic()
                orders = await service.recovery_orderbook()
                if service.broker is not broker:
                    raise BrokerUnavailable("Broker changed while confirming the MARGIN position")
        except Exception:
            log.warning("Could not confirm MARGIN shortfall for %s", mismatch.symbol, exc_info=True)
            request_reaudit()
            return

        if (before != mismatch.owned_order_states or mismatch.order_states(orders) != before
                or coverage_before != mismatch.margin_buy_fills or mismatch.coverage_buy_fills(orders) != coverage_before
                or any(filled != mismatch.ledger_fills[order_id] for order_id, (_, filled) in before.items())
                or self._opening_margin_quantity(positions, mismatch.symbol) != mismatch.actual):
            request_reaudit()
            return
        pending_sells = sum(order.quantity - mismatch.filled(order) for order in orders
                            if order.id in mismatch.open_sell_ids and order.status not in TERMINAL)
        if pending_sells <= mismatch.actual:
            # Even if the old owner quantities disagree, the remaining protective sells fit.
            return

        def before_cancel() -> None:
            if monotonic() - position_sampled_at > 1.0:
                raise BrokerStateMismatch("MARGIN position confirmation expired before cancellation")
            if any(filled > max(cached_buys_before.get(order_id, 0), coverage_before.get(order_id, 0))
                   for order_id, filled in cached_coverage_buys().items()):
                raise BrokerStateMismatch("A buy may have restored MARGIN coverage while cancellation waited")
            for order_id, ledger_filled in mismatch.ledger_fills.items():
                cached = self._recent_orders.get((service.account_id, order_id))
                if cached is not None and mismatch.filled(cached) > ledger_filled:
                    raise BrokerStateMismatch("An owned opening order filled while cancellation waited")

        for order_id in sorted(mismatch.open_sell_ids):
            try:
                before_cancel()
                cached = self._recent_orders.get((service.account_id, order_id))
                if cached is not None and cached.status in TERMINAL:
                    continue
                log.warning("Cancelling opening-reference sell %s after verified MARGIN shortfall", order_id)
                order = await service.cancel_order(
                    order_id, priority=True, on_dispatch=before_cancel, wait_for_order_record=False,
                )
                await self.on_order(service.account_id, order)
            except BrokerStateMismatch:
                request_reaudit()
                return
            except Exception:
                log.exception("Unable to cancel opening-reference sell %s after position reconciliation", order_id)

    async def _publish_reconciliation_status(self, inst: RunningInstance) -> None:
        async with self._start_locks.setdefault(inst.id, asyncio.Lock()):
            error = inst.reconciliation_error
            if self.running.get(inst.id) is not inst or error == inst.published_reconciliation_error:
                return
            await self._set_status(
                inst.id, "error" if error else "running", _with_retry_note(error) if error else None,
            )
            inst.published_reconciliation_error = error
            if error is None:
                inst.enqueue(Clock(utcnow()))

    # ---------- retrying instances stopped by a temporary broker problem ----------

    async def _start_failed(self, instance_id: int, exc: Exception) -> None:
        message = str(exc)
        reconciliation_hold = message.startswith(RECONCILIATION_HOLD_PREFIX)
        if not reconciliation_hold:
            message = f"Could not resume: {message}"
        if _retryable(exc):
            log.warning("Strategy %s: %s; will retry", instance_id, message)
            await self._set_status(instance_id, "error", _with_retry_note(message))
            self._schedule_retry(instance_id, reconciliation_hold=reconciliation_hold)
        else:
            self._clear_retry(instance_id)
            await self._set_status(instance_id, "error", message)

    def _clear_retry(self, instance_id: int) -> None:
        self._retries.pop(instance_id, None)
        self._held_start_retries.discard(instance_id)

    def _schedule_retry(self, instance_id: int, *, reconciliation_hold: bool = False) -> None:
        loop = asyncio.get_running_loop()
        previous = self._retries.get(instance_id)
        if reconciliation_hold:
            self._held_start_retries.add(instance_id)
            delay = RECONCILIATION_HOLD_RETRY_INTERVAL
        else:
            if instance_id in self._held_start_retries:
                self._held_start_retries.discard(instance_id)
                previous = None
            delay = RETRY_FIRST_DELAY if previous is None else min(previous[1] * 2, RETRY_MAX_DELAY)
        self._retries[instance_id] = (loop.time() + delay, delay)
        if self._retry_task is None or self._retry_task.done():
            self._retry_task = asyncio.create_task(self._retry_loop(), name="strategy-resume-retry")
        self._retry_wake.set()

    def retry_now(self) -> None:
        """An account (re)connected: try every waiting instance now instead of at its next slot."""
        if not self._retries:
            return
        now = asyncio.get_running_loop().time()
        self._retries = {i: (now, delay) for i, (_, delay) in self._retries.items()}
        self._retry_forced = True  # e.g. the 08:45 login: resume before the market opens
        self._retry_wake.set()

    async def _retry_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            self._retry_wake.clear()
            now = loop.time()
            due = [i for i, (at, _) in self._retries.items() if at <= now]
            if due and not self._retry_forced and not in_market_hours():
                deferred = [i for i in due if i not in self._held_start_retries]
                if deferred:
                    later = now + seconds_until_market_hours()
                    for instance_id in deferred:
                        self._retries[instance_id] = (later, self._retries[instance_id][1])
                    due = [i for i in due if i in self._held_start_retries]
            self._retry_forced = False
            for instance_id in due:
                try:
                    await self._retry_one(instance_id)
                except Exception:
                    log.exception("Strategy %s: resume retry failed", instance_id)
            if due:
                continue
            next_at = min((at for at, _ in self._retries.values()), default=None)
            timeout = None if next_at is None else max(0.0, next_at - loop.time())
            try:
                await asyncio.wait_for(self._retry_wake.wait(), timeout)
            except asyncio.TimeoutError:
                pass

    async def _retry_one(self, instance_id: int) -> None:
        async with self._start_locks.setdefault(instance_id, asyncio.Lock()):
            if instance_id in self.running:
                self._clear_retry(instance_id)
                return
            async with db.session() as s:
                row = await s.get(StrategyInstance, instance_id)
            if row is None or row.status != "error" or not (row.last_error or "").endswith(RETRY_NOTE):
                self._clear_retry(instance_id)  # stopped, started or changed since: leave it
                return
            try:
                await self._start(instance_id)
            except Exception as e:
                await self._start_failed(instance_id, e)  # backs off, or stops retrying for good
            else:
                self._clear_retry(instance_id)
                log.warning("Strategy %s resumed after broker reconciliation: %s",
                            instance_id, row.last_error)

    async def _work(self, inst: RunningInstance) -> None:
        """The instance's worker: hands it its ticks one at a time, in order."""
        while True:
            tick = await inst.ticks.get()
            try:
                if isinstance(tick, Clock):
                    await inst.strategy.on_clock(tick.at)
                else:
                    inst.last_price = tick.price
                    inst.current_tick_received_ns = tick.received_ns
                    inst.current_tick_received_at = tick.at
                    await inst.strategy.on_tick(tick)
            except Exception as e:
                log.exception("Strategy %s failed on tick", inst.id)
                try:
                    # Keep the queue item unfinished until the error state is persisted so
                    # drain() cannot return while the instance still appears to be running.
                    await self.stop(inst.id, "error", f"{type(e).__name__}: {e}")
                finally:
                    inst.ticks.task_done()
                return
            inst.ticks.task_done()

    async def _clock(self, inst: RunningInstance) -> None:
        """Queues a clock event every `strategy_clock_interval` seconds while the instance has
        no ticks waiting (queued ticks wake it anyway), whether or not the feed is sending."""
        interval = (
            inst.strategy.clock_interval
            if inst.strategy is not None and inst.strategy.clock_interval is not None
            else self.settings.strategy_clock_interval
        )
        while True:
            await asyncio.sleep(interval)
            if inst.ticks.empty():
                inst.enqueue(Clock(utcnow()))

    async def _end_worker(self, inst: RunningInstance) -> None:
        clock, inst.clock = inst.clock, None
        if clock is not None:
            clock.cancel()
        if stop_entry := getattr(getattr(inst.strategy, "ctx", None), "stop_opening_entry_action", None):
            await stop_entry()
        worker, inst.worker = inst.worker, None
        if worker is not None and worker is not asyncio.current_task():
            if self._shutting_down:
                worker.cancel()
            else:
                # Wait for a regular in-worker submission to bind its broker result.
                async with inst.lock:
                    worker.cancel()
            try:
                await worker
            except asyncio.CancelledError:
                pass
        while not inst.ticks.empty():  # unblock anyone waiting in drain()
            inst.ticks.get_nowait()
            inst.ticks.task_done()

    async def drain(self) -> None:
        """Wait until every running instance has handled the ticks queued so far."""
        for inst in list(self.running.values()):
            if inst.worker is not None and not inst.worker.done():
                await inst.ticks.join()
        # A worker stopping itself after an error keeps its current tick unfinished until the
        # error status is saved, so joining here waits for that. (An outside stop() has already
        # emptied the queue, so this returns at once.)
        for inst in list(self._stopping.values()):
            await inst.ticks.join()
        # Tests/admin drains normally expect freshly emitted signals to be queryable. Keep this
        # bounded: a database outage must not stall strategy protection or operational drains.
        background = {
            task for task in (
                self._submission_persistence_tasks | self._signal_record_tasks
                | set(self._strategy_checkpoints.values())
            )
            if not task.done()
        }
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 1.0
        if background:
            await asyncio.wait(background, timeout=1.0)
        # Final signal persistence can start a separate proof of the terminal
        # order and its fills. A drain includes those proofs but never waits for
        # a live order to become terminal.
        proofs = {
            task for key, task in self._durability_proof_by_order.items()
            if not task.done()
            and (order := self._recent_orders.get(key)) is not None
            and order.status in TERMINAL
        }
        remaining = deadline - loop.time()
        if proofs and remaining > 0:
            await asyncio.wait(proofs, timeout=remaining)

    def health(self) -> dict:
        return {
            "running": len(self.running),
            "dropped_ticks": sum(i.dropped_ticks for i in self.running.values()),
            "queued_ticks": sum(i.ticks.qsize() for i in self.running.values()),
            "reentry_triggers_measured": sum(i.reentry_triggers_measured for i in self.running.values()),
            "reentry_triggers_at_or_over_2ms": sum(
                i.reentry_triggers_at_or_over_2ms for i in self.running.values()
            ),
            "pending_submission_persistence": sum(
                not task.done() for task in self._submission_persistence_tasks
            ),
            "pending_signal_records": sum(
                not task.done() for task in self._signal_record_tasks
            ),
        }

    # ---------- broker events ----------

    async def on_tick(
        self, account_id: int, symbol: str, price: float, *, at: datetime | None = None,
        received_ns: int | None = None, traded_epoch: int | None = None, traded_volume: int | None = None,
    ) -> None:
        if received_ns is None:
            received_ns = monotonic_ns()
        self._stream_prices[(account_id, symbol)] = (received_ns / 1_000_000_000, float(price))
        if traded_epoch is not None:
            self.opening_options.observe_reference_trade(account_id, symbol, price, traded_epoch)
        tick = None
        for inst in list(self.running.values()):
            if inst.account_id != account_id or (
                inst.symbol != symbol and not (
                    inst.strategy and inst.strategy.independent_option_legs
                    and symbol in inst.preselected_option_symbols
                )
            ):
                continue
            tick = tick or Tick(
                symbol=symbol, price=price, at=at or utcnow(),
                received_ns=received_ns, traded_epoch=traded_epoch, traded_volume=traded_volume,
            )
            inst.enqueue(tick)

    async def on_order(self, account_id: int, order: Order) -> None:
        key = (account_id, order.id)
        previous = self._recent_orders.get(key)
        if previous is not None and moves_backwards(
            previous.status, previous.filled_quantity, order.status, order.filled_quantity,
        ):
            if not order.client_order_id or previous.client_order_id:
                return
            order = previous.model_copy(update={"client_order_id": order.client_order_id})
        early_ack: asyncio.Future[Order] | None = None
        self._recent_orders[key] = order
        self._recent_orders.move_to_end(key)
        while len(self._recent_orders) > 500:
            self._recent_orders.popitem(last=False)
        owner = self._order_owner.get(key)
        late_unknown: tuple[RunningInstance, PendingSubmission, tuple[int, str]] | None = None
        if order.client_order_id:
            submission_key = (account_id, order.client_order_id)
            pending = self._pending_submissions.get(submission_key)
            if pending is not None:
                matches = (
                    order.symbol == pending.symbol
                    and order.side == pending.side
                    and (not order.quantity or order.quantity == pending.quantity)
                    and (order.product is None or pending.request.product is None or order.product == pending.request.product)
                    and (
                        order.order_type == pending.order_type
                        or (
                            pending.signal.reason == BROKER_STOP_REASON
                            and order.order_type == OrderType.LIMIT
                        )
                    )
                )
                inst = (
                    self.running.get(pending.instance_id)
                    or self._stopping.get(pending.instance_id)
                    or pending.instance
                )
                if not matches:
                    log.error(
                        "Ignoring mismatched early order update %s for client id %s",
                        order.id,
                        order.client_order_id,
                    )
                elif inst is not None:
                    pending.order_id, pending.latest_order = order.id, order
                    recovery = inst.recoverable_strategy_state
                    if (
                        recovery is not None
                        and recovery.client_order_id == order.client_order_id
                        and recovery.symbol == order.symbol
                        and recovery.side == order.side
                    ):
                        recovery.order_id = order.id
                    inst.unknown_submission_ids.discard(order.client_order_id)
                    service = self.service(account_id)
                    if service is not None:
                        service.confirm_client_order_id(order.client_order_id)
                    if owner is None:
                        self._order_owner[key] = owner = inst.id
                        self._order_instances[key] = inst
                        self._order_symbols[key] = order.symbol
                        self._order_closing[key] = pending.closing
                        if pending.signal.reason == BROKER_STOP_REASON:
                            inst.broker_stop_limits[order.id] = pending.limit_price
                        if pending.stopped:
                            self._stop_fill_baseline.setdefault(key, 0)
                        inst.pending_order_ids.add(order.id)
                        if pending.trace is not None:
                            inst.execution_traces_by_order[order.id] = pending.trace
                        if (
                            order.status not in TERMINAL
                            and pending.order_type == OrderType.LIMIT
                        ):
                            self._start_chase(
                                inst,
                                order.id,
                                pending.symbol,
                                pending.side,
                                pending.limit_price,
                                pending.closing,
                                pending.option_price_guard,
                            )
                    if pending.submission_unknown:
                        late_unknown = (inst, pending, submission_key)
                    if (owner == inst.id and order.status != OrderStatus.REJECTED and (
                        pending.side == Side.SELL or order.filled_quantity > 0 or order.status == OrderStatus.FILLED
                    )):
                        early_ack = pending.early_ack
        if owner is not None:
            owned_inst = (
                self.running.get(owner)
                or self._stopping.get(owner)
                or self._order_instances.get(key)
            )
            if owned_inst is not None:
                self._apply_order(owned_inst, order)
                if (self.running.get(owner) is owned_inst and self._opening_leg(owned_inst, order.symbol)
                        and order.side == Side.BUY and order.filled_price is None
                        and (order.filled_quantity > 0 or order.status == OrderStatus.FILLED)
                        and (service := self.service(account_id)) is not None):
                    self._recheck_opening_acknowledgement(service, unpriced_fill=True)
            elif order.status in TERMINAL:
                # A preloaded startup order can become terminal before its sequential owner has
                # built a RunningInstance. Clear the global gate from the authoritative update;
                # _load_position will then observe the same terminal ledger state.
                self._order_symbols.pop(key, None)
                self._order_closing.pop(key, None)
                self._preloaded_opening_orders.discard(key)
        if late_unknown is not None:
            inst, pending, submission_key = late_unknown
            self._finalize_unknown_submission(inst, pending, order)
            self._pending_submissions.pop(submission_key, None)
        if early_ack is not None and not early_ack.done():
            early_ack.set_result(order)
        if (owner is None and order.side == Side.SELL and order.product in (None, Product.DELIVERY)
                and order.filled_quantity > (previous.filled_quantity if previous is not None else 0)):
            for inst in self.running.values():
                if inst.account_id == account_id and self._opening_leg(inst, order.symbol) and inst.position > 0:
                    inst.execution_revision += 1
                    inst.opening_position_error = f"Verifying MARGIN position after an external sell in {order.symbol}"
                    inst.opening_position_needs_audit = True
                    self._opening_reconciliation_wakeup.set()

    def _apply_recent_pending_updates(self, inst: RunningInstance) -> None:
        """Replay callbacks cached before a starting instance entered ``running``."""
        for order_id in list(inst.pending_order_ids):
            update = self._recent_orders.get((inst.account_id, order_id))
            if update is not None:
                self._apply_order(inst, update)

    @staticmethod
    def _track_primary_fill(
        inst: RunningInstance, order: Order, before: int, after: int, previous_filled: int, filled: int,
    ) -> None:
        crossed = before * after < 0
        if not after or crossed:
            inst.symbol_entry_fills.pop(order.symbol, None)
        if order.filled_price is None:
            return
        average = float(order.filled_price)
        prior_average = inst.pending_primary_fill_averages.get(order.id)
        if order.status not in TERMINAL:
            inst.pending_primary_fill_averages[order.id] = average
        if not after or (not crossed and abs(after) <= abs(before)):
            return
        # Cumulative broker averages include the portion that flattened the old side.
        # Isolate the newly reported fill block, then attribute its excess to the new side.
        block = average
        if previous_filled and prior_average is not None:
            block = (average * filled - prior_average * previous_filled) / (filled - previous_filled)
        old_basis = inst.symbol_entry_fills.get(order.symbol)
        if before and not crossed and old_basis is not None:
            retained = abs(before)
            basis = (old_basis[0] * retained + block * (abs(after) - retained)) / abs(after)
        else:
            basis = block
        inst.symbol_entry_fills[order.symbol] = (basis, order.broker_update_ns or monotonic_ns())

    def _apply_order(self, inst: RunningInstance, order: Order) -> None:
        inst.execution_revision += 1
        trace = inst.execution_traces_by_order.get(order.id)
        if trace is not None:
            if order.fyers_id:
                trace.values["fyers_id"] = order.fyers_id
            if order.exchange_order_id:
                trace.values.setdefault("exchange_order_id", order.exchange_order_id)
            if order.broker_event_at is not None:
                event_at = order.broker_event_at.isoformat()
                trace.values.setdefault("broker_order_event_at", event_at)
                if order.status == OrderStatus.OPEN:
                    trace.values.setdefault("broker_open_at", event_at)
        if (
            trace is not None
            and order.status == OrderStatus.OPEN
            and "open_received_at" not in trace.values
        ):
            trace.mark("open_received", at_ns=order.broker_update_ns, at=order.updated_at)
        terminal_inside_chase = False
        if order.status in TERMINAL:
            chase = self._chase_by_order.pop((inst.account_id, order.id), None)
            terminal_inside_chase = chase is not None and chase is asyncio.current_task()
            # When _chase itself learns that modify_order filled the order, it applies that
            # terminal result synchronously.  Do not cancel the currently executing task.
            if chase is not None and not terminal_inside_chase and not chase.done():
                chase.cancel()
        pending_finished = order.status in TERMINAL and order.id in inst.pending_order_ids
        symbol_position = inst.positions.get(order.symbol, 0)
        filled = order.filled_quantity or (order.quantity if order.status == OrderStatus.FILLED else 0)
        previous_filled = inst.filled.get(order.id, 0)
        new = filled - previous_filled
        overlap = inst.opening_reentry
        opening = self._opening_leg(inst, order.symbol)
        basis_recovered = False
        if opening:
            if order.status in TERMINAL:
                inst.opening_pending_buy_ids.discard(order.id)
                inst.opening_pending_sell_remaining.pop(order.id, None)
            elif order.id in inst.pending_order_ids:
                if order.side == Side.BUY:
                    inst.opening_pending_buy_ids.add(order.id)
                elif order.quantity > 0:
                    inst.opening_pending_sell_remaining[order.id] = max(order.quantity - filled, 0)
            if (order.id in inst.broker_stop_limits
                    and (order.order_type == OrderType.LIMIT or filled > 0)):
                inst.broker_stop_triggered_ids.add(order.id)
                if overlap is not None and order.id not in overlap.exit_order_ids:
                    overlap.new_stop_triggered = True
        if overlap is not None and order.side == Side.BUY and (
            order.id == overlap.entry_order_id or order.client_order_id == overlap.client_order_id
        ):
            overlap.entry_order_id = order.id
            if filled > 0 and new >= 0:
                overlap.entry_at = overlap.entry_at or order.updated_at
                overlap.entry_received_ns = overlap.entry_received_ns or order.broker_update_ns or monotonic_ns()
                if order.filled_price is not None:
                    basis_recovered = overlap.entry_price is None and new == 0
                    overlap.entry_price = order.filled_price
            if order.status in TERMINAL and not filled:
                inst.opening_reentry = None
        elif (opening and new == 0 and filled > 0 and order.side == Side.BUY
              and order.filled_price is not None and symbol_position > 0
              and inst.entry_order_id == order.id and order.symbol not in inst.symbol_entry_fills):
            # A later order-book update may add only the price. The filled quantity is already
            # owned and must not be applied again or attributed to the peer on the same strike.
            inst.symbol_entry_fills[order.symbol] = (float(order.filled_price), order.broker_update_ns or monotonic_ns())
            inst.last_fill_price = float(order.filled_price)
            basis_recovered = True
        if new > 0:
            if order.id in inst.broker_stop_limits and new == symbol_position and order.filled_price:
                entry = inst.symbol_entry_fills.get(order.symbol)
                if entry is not None:
                    inst.broker_stop_fill = (entry[0], order.filled_price)
            if (
                inst.strategy is not None and inst.strategy.fast_reversal_ledger
                and inst.strategy.expects_reversal_after_close()
                and self._order_closing.get((inst.account_id, order.id)) is True
                and order.status == OrderStatus.FILLED and order.side == Side.SELL
                and order.product == Product.INTRADAY and order.filled_price is not None
                and new == filled == order.quantity == symbol_position == inst.position
                and len(inst.positions) == 1
            ):
                order.fast_flat_reversal = True
            if trace is not None and "fill_received_at" not in trace.values:
                trace.mark(
                    "fill_received", at_ns=order.broker_update_ns, at=order.updated_at,
                )
            previous_primary = inst.position
            inst.filled[order.id] = filled
            delta = new if order.side == Side.BUY else -new
            updated = symbol_position + delta
            if updated:
                inst.positions[order.symbol] = updated
            else:
                inst.positions.pop(order.symbol, None)
            if inst.strategy is not None and inst.strategy.track_primary_entry_fill and order.symbol == inst.symbol:
                self._track_primary_fill(inst, order, symbol_position, updated, previous_filled, filled)
            elif inst.strategy is not None and inst.strategy.independent_option_legs:
                if not updated:
                    inst.symbol_entry_fills.pop(order.symbol, None)
                elif abs(updated) > abs(symbol_position) and order.filled_price is not None:
                    inst.symbol_entry_fills[order.symbol] = (
                        float(order.filled_price), order.broker_update_ns or monotonic_ns(),
                    )
            tracks_primary = not inst.strategy or not inst.strategy.primary_symbol_only
            if tracks_primary or order.symbol == inst.symbol:
                inst.position += delta
                if inst.position == 0:
                    inst.entry_fill_at = None
                    inst.entry_order_id = None
                    recovery = inst.recoverable_strategy_state
                    if (
                        recovery is None or recovery.order_id != order.id
                        or order.status in TERMINAL
                    ):
                        inst.recoverable_strategy_state = None
                elif previous_primary == 0 or previous_primary * inst.position < 0:
                    inst.entry_fill_at = order.updated_at
                    inst.entry_order_id = order.id
            if order.filled_price is not None and (tracks_primary or order.symbol == inst.symbol):
                inst.last_fill_price = float(order.filled_price)
        if filled and (observe := getattr(inst.strategy, "on_opening_ema_order", None)) is not None:
            pending = self._pending_submissions.get((inst.account_id, order.client_order_id))
            observe(order, pending.signal.reason if pending is not None else None)
        if filled and (observe_fill := getattr(inst.strategy, "on_session_order_fill", None)) is not None:
            observe_fill(order)
        if (new > 0 or basis_recovered) and inst.worker is not None and not inst.worker.done():
            # A partial fill or its later pricing can make more units eligible for protection.
            inst.enqueue(Clock(utcnow()))
        if pending_finished:
            inst.pending_order_ids.discard(order.id)
            # Keep strategy callbacks single-threaded: enqueue the wake-up instead of calling
            # the strategy concurrently from the broker's order-update callback.
            if (
                new <= 0 and not basis_recovered
                and (
                    not inst.pending_order_ids
                    or (inst.strategy is not None and inst.strategy.independent_option_legs)
                )
                and inst.worker is not None
                and not inst.worker.done()
            ):
                inst.enqueue(Clock(utcnow()))
        if (
            not inst.position and not inst.pending_order_ids and (new > 0 or pending_finished)
            and inst.strategy is not None and inst.strategy.best_option_quote_age_ms is not None
        ):
            inst.flat_confirmed_ns = monotonic_ns()
        if order.status in TERMINAL:
            inst.broker_stop_limits.pop(order.id, None)
            inst.broker_stop_triggered_ids.discard(order.id)
            inst.legacy_opening_stop_exit_ids.discard(order.id)
            inst.pending_primary_fill_averages.pop(order.id, None)
            unbound = self._unbound_submission_ids.get((inst.account_id, order.symbol))
            if unbound is not None and order.client_order_id in unbound:
                unbound[order.client_order_id] = inst
            if (
                (self._quiesced or self.running.get(inst.id) is not inst)
                and self._order_closing.get((inst.account_id, order.id)) is False
                and inst.filled.get(order.id, 0)
                > self._stop_fill_baseline.get((inst.account_id, order.id), 0)
            ):
                self._start_stopped_entry_containment(inst, order)
            self._order_instances.pop((inst.account_id, order.id), None)
            self._order_symbols.pop((inst.account_id, order.id), None)
            self._order_closing.pop((inst.account_id, order.id), None)
            recovery = inst.recoverable_strategy_state
            if (
                recovery is not None
                and recovery.order_id not in inst.pending_order_ids
                and recovery.client_order_id not in inst.unknown_submission_ids
                and not _recovery_has_live_exposure(inst.positions, recovery)
            ):
                if recovery.order_id == inst.entry_order_id:
                    inst.entry_order_id = None
                inst.recoverable_strategy_state = None
        if trace is not None and order.status in TERMINAL:
            if "terminal_received_at" not in trace.values:
                trace.mark(
                    "terminal_received", at_ns=order.broker_update_ns, at=order.updated_at,
                )
            # A modify may synchronously emit its terminal update before returning to _chase.
            # Let _chase attach response/reprice telemetry and re-apply the result first.
            if not terminal_inside_chase:
                self._persist_fill_timing(inst, order.id, wait_for_ledger=order.fast_flat_reversal)
        if (
            inst.strategy is not None
            and inst.strategy.low_latency_option_pricing
            and inst.held_symbol == order.symbol
            and not inst.positions.get(order.symbol)
            and not inst.pending_order_ids
            and not (
                (inst.strategy.fast_reversal_ledger or inst.strategy.independent_option_legs)
                and order.symbol in inst.preselected_option_symbols
            )
        ):
            self._unsubscribe_option(inst, order.symbol)

    def _start_chase(self, inst: RunningInstance, *args) -> None:
        """Start exactly one repricer for an order and bind it to terminal broker updates."""
        if self._shutting_down or (inst.strategy and inst.strategy.manages_limit_orders):
            return
        key = (inst.account_id, args[0])
        previous = self._chase_by_order.get(key)
        if previous is not None and not previous.done():
            return
        self._chase_by_order.pop(key, None)
        task = asyncio.create_task(self._chase(inst, *args))
        self._chases.add(task)
        self._chase_by_order[key] = task

        def finished(done: asyncio.Task) -> None:
            self._chases.discard(done)
            if self._chase_by_order.get(key) is done:
                self._chase_by_order.pop(key, None)

        task.add_done_callback(finished)

    async def _stopped_live_containment_quantity(
        self,
        inst: RunningInstance,
        order: Order,
        signal: StrategySignal | None,
        maximum: int,
    ) -> int | None:
        """Return residual stopped-entry exposure proven by fresh broker account truth.

        A manual square-off can race a delayed original fill socket. Instance-local fills alone
        would then send another opposite order and reverse the account, so this emergency path
        uses the same durable pre-send baseline composition as restart recovery.
        """
        if signal is None:
            async with db.session() as s:
                signal = await s.scalar(
                    select(StrategySignal)
                    .where(
                        StrategySignal.instance_id == inst.id,
                        StrategySignal.order_id == order.id,
                    )
                    .order_by(StrategySignal.id.desc())
                )
        marker = (signal.timings or {}).get(
            "submission_account_position_before"
        ) if signal is not None else None
        if (
            signal is None
            or isinstance(marker, bool)
            or not isinstance(marker, (int, float))
        ):
            log.error(
                "Strategy %s: stopped fill %s lacks a durable account baseline; refusing "
                "automatic live containment",
                inst.id,
                order.id,
            )
            return None
        account_baseline = await self._adjusted_recovery_baseline(
            inst.account_id, signal, order, int(marker),
        )
        if account_baseline is None:
            return None
        service = self.service(inst.account_id)
        if service is None or not service.connected:
            return None
        try:
            actual = await self._stopped_recovery_position_quantity(service.require(), inst.config, order)
        except Exception:
            log.exception(
                "Strategy %s: could not verify stopped fill %s account exposure",
                inst.id,
                order.id,
            )
            return None
        return _stopped_entry_residual(
            signal, order.side, actual, account_baseline, maximum,
            total_filled=inst.filled.get(order.id, 0),
        )

    def _start_stopped_entry_containment(self, inst: RunningInstance, order: Order) -> None:
        """Undo fills that arrived only after a risk-increasing entry's strategy was stopped."""
        if inst.config.deployment_key == HEDGE_KEY:
            # A filled overnight hedge is retained for its expiry-day exit even if the buy
            # races the cancellation of its unfilled remainder.
            return
        key = (inst.account_id, order.id)
        # Claim synchronously, with no await between the check and assignment. Recovery uses the
        # same key, so whichever path observes the original order first is the sole close owner.
        if key in self._containment_claims:
            return
        self._containment_claims[key] = "live"
        previous = self._containment_tasks.get(key)
        if previous is not None and not previous.done():
            return
        baseline = self._stop_fill_baseline.get(key, 0)
        pending = (
            self._pending_submissions.get((inst.account_id, order.client_order_id))
            if order.client_order_id else None
        )
        original_signal = pending.signal if pending is not None else None

        async def contain() -> None:
            delay = 0.25
            contained_quantity = 0
            verified_residual: int | None = None
            verified_residual_since: float | None = None
            while True:
                if self._containment_claims.get(key) != "live":
                    return
                late_fill = max(
                    inst.filled.get(order.id, 0) - baseline - contained_quantity,
                    0,
                )
                if late_fill <= 0:
                    return
                # Wait for the entry remainder/cancel to become terminal. Sending the opposite
                # leg before that could over-close if another partial fill races the cancel.
                if order.id in inst.pending_order_ids:
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 2.0)
                    continue
                verified = await self._stopped_live_containment_quantity(
                    inst, order, original_signal, late_fill,
                )
                if self._containment_claims.get(key) != "live":
                    return
                if verified is None:
                    verified_residual = None
                    verified_residual_since = None
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 2.0)
                    continue
                now = monotonic()
                if verified != verified_residual:
                    verified_residual = verified
                    verified_residual_since = now
                # Orders and Positions are separate FYERS streams. Either can lead: a transient
                # zero can hide the new entry, while a transient positive can hide a manual
                # square-off. Require the same residual for a full second in both directions.
                if (
                    verified_residual_since is None
                    or now - verified_residual_since < 1.0
                ):
                    await asyncio.sleep(0.25)
                    continue
                if verified <= 0:
                    return
                late_fill = verified
                side = Side.SELL if order.side == Side.BUY else Side.BUY
                try:
                    result = await self.request(
                        inst,
                        side,
                        late_fill,
                        "Contain entry fill received after strategy stop",
                        symbol=order.symbol,
                        product=order.product,
                        force_closing=True,
                        containment_parent_order_id=order.id,
                        containment_parent_client_order_id=order.client_order_id,
                    )
                except Exception:
                    log.exception(
                        "Strategy %s: failed to contain late entry fill on %s",
                        inst.id,
                        order.symbol,
                    )
                    result = None
                unknown_child_id = str(
                    ((result.timings or {}).get("unknown_client_order_id") or "")
                    if result is not None else ""
                )
                if (
                    result is not None
                    and result.outcome == "blocked"
                    and unknown_child_id
                ):
                    # A lost REST acknowledgement is not failure. Keep this exact lineage helper
                    # alive until its matching socket update mutates the same signal to
                    # placed/rejected; a terminal partial can then be replaced below.
                    while (
                        unknown_child_id in inst.unknown_submission_ids
                        and self._containment_claims.get(key) == "live"
                    ):
                        await asyncio.sleep(delay)
                    if self._containment_claims.get(key) != "live":
                        return
                if result is not None and result.outcome == "placed":
                    if not result.order_id:
                        return  # accepted without a bindable id: durable recovery must own it
                    # request() returns once the broker accepts an OPEN limit. Keep this lineage
                    # owner alive through the terminal update so a partial cancel/rejection can be
                    # replaced with exactly the remaining close quantity.
                    while (
                        result.order_id in inst.pending_order_ids
                        and self._containment_claims.get(key) == "live"
                    ):
                        await asyncio.sleep(delay)
                    if self._containment_claims.get(key) != "live":
                        return
                    child_filled = inst.filled.get(result.order_id, 0)
                    contained_quantity += min(child_filled, late_fill)
                    if child_filled >= late_fill:
                        return
                    verified_residual = None
                    verified_residual_since = None
                    log.error(
                        "Strategy %s: late-fill containment %s closed %s/%s; retrying residual",
                        inst.id,
                        result.order_id,
                        child_filled,
                        late_fill,
                    )
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 2.0)
                    continue
                if result is not None and result.outcome == "blocked":
                    # Hand off a durable no-send child to stopped recovery. It can verify
                    # coverage alongside the remaining peer orders without guessing ownership.
                    if not unknown_child_id:
                        self._stopped_recovery_retry_needed = True
                        self._schedule_stopped_recovery_retry()
                    return
                if self._containment_claims.get(key) != "live":
                    return
                log.error(
                    "Strategy %s: late entry fill containment was not placed; retrying",
                    inst.id,
                )
                await asyncio.sleep(delay)
                delay = min(delay * 2, 2.0)

        task = asyncio.create_task(
            contain(), name=f"entry-containment-{inst.id}-{order.id}",
        )
        self._containment_tasks[key] = task
        self._containment_task_symbols[key] = (inst.account_id, order.symbol)

        def finished(done: asyncio.Task) -> None:
            if self._containment_tasks.get(key) is done:
                self._containment_tasks.pop(key, None)
                self._containment_task_symbols.pop(key, None)
                self._stop_fill_baseline.pop(key, None)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Strategy %s: late entry containment task failed", inst.id,
                    )

        task.add_done_callback(finished)

    # ---------- trade requests ----------

    @staticmethod
    def _opening_leg(inst: RunningInstance | None, symbol: str) -> bool:
        return inst is not None and inst.symbol == symbol and inst.config.deployment_key in SIDES

    def _opening_order_reconciliation_block(self, inst: RunningInstance) -> str | None:
        key = (inst.account_id, inst.symbol)
        if key in self._recovery_submission_symbols:
            return f"Stopped-order recovery owns {inst.symbol} on this account"
        if key in self._manual_reconciliation_symbols:
            return f"Manual reconciliation is required for {inst.symbol} on this account"
        return inst.opening_position_error

    async def _drain_opening_submissions(self, key: tuple[int, str]) -> None:
        if active := self._opening_submissions.get(key):
            await asyncio.wait(tuple(active))

    @asynccontextmanager
    async def _submission_scope(
        self, key: tuple[int, str], *, opening: bool = False,
    ) -> AsyncIterator[None]:
        """Opening legs share admission. Recovery and other strategies take it exclusively."""
        lock = self._symbol_submission_locks.setdefault(key, asyncio.Lock())
        async with lock:
            if not opening:
                await self._drain_opening_submissions(key)
                yield
                return
            done = asyncio.get_running_loop().create_future()
            active = self._opening_submissions.setdefault(key, set())
            active.add(done)
        try:
            yield
        finally:
            active.remove(done)
            if not active:
                self._opening_submissions.pop(key, None)
            done.set_result(None)

    def _pending_orders_for(self, inst: RunningInstance, symbol: str) -> set[str]:
        return {
            order_id for order_id in inst.pending_order_ids
            if self._order_symbols.get((inst.account_id, order_id)) in (None, symbol)
        }

    def _opening_unreserved_sell_quantity(self, inst: RunningInstance) -> int:
        """Leave every existing sell reserved until the owned broker order is terminal."""
        remaining = inst.opening_pending_sell_remaining
        if (inst.unknown_submission_ids
                or inst.pending_order_ids - inst.opening_pending_buy_ids - remaining.keys()):
            return 0
        return max(inst.position - sum(remaining.values()), 0)

    def _unknown_submissions_for(self, inst: RunningInstance, symbol: str) -> set[str]:
        matches = set()
        for client_id in inst.unknown_submission_ids:
            pending = self._pending_submissions.get((inst.account_id, client_id))
            if pending is None or pending.symbol == symbol:
                matches.add(client_id)
        return matches

    def _is_opening_reentry_exit(self, inst: RunningInstance, order_id: str) -> bool:
        key = (inst.account_id, order_id)
        latest = self._recent_orders.get(key)
        return (
            inst.config.deployment_key in SIDES
            and inst.position > 0
            and order_id in inst.pending_order_ids
            and (latest is None or latest.status not in TERMINAL)
            and self._order_instances.get(key) is inst
            and self._order_symbols.get(key) == inst.symbol
            and self._order_closing.get(key) is True
        )

    def _opening_reentry_exits_match(self, inst: RunningInstance, exit_ids: tuple[str, ...]) -> bool:
        """Allow recorded exits to settle while preserving their exact cohort ownership."""
        active = inst.pending_order_ids
        return (not inst.unknown_submission_ids and not active.difference(exit_ids)
                and (not inst.position or bool(active))
                and all(self._is_opening_reentry_exit(inst, order_id) for order_id in active))

    def _check_manual_option_side(self, inst: RunningInstance, side: str) -> None:
        """Check tracked exposure and submissions, including other strikes on this side."""
        account_id = inst.account_id

        for instances in (self.running, self._stopping):
            for peer in instances.values():
                if peer.account_id == account_id and any(
                    quantity and listed_option_side(symbol) == side for symbol, quantity in peer.positions.items()
                ):
                    raise OrderError(f"A {side} position is already open on this account")
        if any(account == account_id and listed_option_side(symbol) == side
               for (account, _), symbol in self._order_symbols.items()) or any(
            account == account_id and pending.instance is not inst and listed_option_side(pending.symbol) == side
            for (account, _), pending in self._pending_submissions.items()
        ):
            raise OrderError(f"A {side} order is already in progress on this account")
        if any(account == account_id and listed_option_side(symbol) == side
               for account, symbol in self._durable_unknown_symbols):
            raise OrderError(f"A {side} submission is still being reconciled on this account")

    @asynccontextmanager
    async def manual_buy_scope(self, inst: RunningInstance, side: str) -> AsyncIterator[None]:
        """Serialize manual buys per account and option side until the broker outcome is bound."""
        lock = self._manual_buy_locks.setdefault((inst.account_id, side), asyncio.Lock())
        if lock.locked():
            raise OrderError(f"A {side} buy is already in progress on this account")
        async with lock:
            self._check_manual_option_side(inst, side)
            service = self.service(inst.account_id)
            if service is None:
                raise OrderError("Broker account not available")
            broker = service.require()
            try:
                async with asyncio.timeout(5):
                    # Read orders first so a resting order that fills during verification is
                    # covered by either the order snapshot or the subsequent position snapshot.
                    orders = await broker.get_orders()
                    positions = await broker.get_positions()
            except Exception as exc:
                raise OrderError(f"Could not verify {side} positions and orders at the broker") from exc
            if service.broker is not broker:
                raise OrderError("Broker connection changed during position verification")
            if any(p.quantity and listed_option_side(p.symbol) == side for p in positions):
                raise OrderError(f"A {side} position is already open on this account")
            if any(o.status not in TERMINAL and listed_option_side(o.symbol) == side
                   for o in orders):
                raise OrderError(f"A {side} order is already in progress on this account")
            self._check_manual_option_side(inst, side)
            yield

    def _check(
        self,
        inst: RunningInstance,
        side: Side,
        quantity: int,
        symbol: str,
        *,
        product: Product | None = None,
        force_closing: bool = False,
        containment_parent_order_id: str | None = None,
        reentry_exit_order_ids: tuple[str, ...] = (),
        opening_protection: bool = False,
    ) -> str | None:
        """The reason a trade is blocked, or None if it may go ahead."""
        trade_during_reconciliation = inst.strategy is not None and inst.strategy.trade_during_reconciliation
        opening = self._opening_leg(inst, symbol) and not force_closing
        if inst.reconciliation_hold and not self._is_closing_order(inst, symbol, side, quantity):
            return RECONCILIATION_ENTRY_PAUSED
        if inst.reconciliation_error and not inst.reconciliation_hold and not trade_during_reconciliation:
            return "Broker reconciliation is pending; strategy orders are paused"
        cfg = inst.config
        service = self.service(inst.account_id)
        if service is None:
            return "Broker account not available"
        if not service.connected:
            return f"Broker not connected: {service.not_connected_reason}"
        independent = inst.strategy is not None and inst.strategy.independent_option_legs
        pending_orders = self._pending_orders_for(inst, symbol) if independent else inst.pending_order_ids
        if reentry_exit_order_ids:
            if (
                force_closing or side != Side.BUY or symbol != inst.symbol
                or service.name != "fyers" or inst.opening_reentry is not None
                or not self._opening_reentry_exits_match(inst, reentry_exit_order_ids)
            ):
                return "The previous sell is no longer the eligible re-entry exit"
            pending_orders = pending_orders.difference(reentry_exit_order_ids)
        reserved_protection = (
            opening and opening_protection and side == Side.SELL
            and 0 < quantity <= self._opening_unreserved_sell_quantity(inst)
        )
        if pending_orders and not reserved_protection:
            return f"Orders {sorted(pending_orders)} are still open"
        if opening_protection and not reserved_protection:
            return "Available owned quantity no longer covers this protective sell"
        unknown = self._unknown_submissions_for(inst, symbol) if independent else inst.unknown_submission_ids
        if unknown:
            return (
                "Order submission outcome is still being reconciled for client ids "
                f"{sorted(unknown)}"
            )
        claim_key = (
            (inst.account_id, containment_parent_order_id)
            if containment_parent_order_id else None
        )
        try:
            current_task = asyncio.current_task()
        except RuntimeError:  # direct synchronous safety checks in tests/admin code
            current_task = None
        live_containment = bool(
            claim_key is not None
            and self._containment_claims.get(claim_key) == "live"
            and self._containment_tasks.get(claim_key) is current_task
            and self._containment_task_symbols.get(claim_key) == (inst.account_id, symbol)
        )
        if containment_parent_order_id and not live_containment:
            # A queued helper may resume after recovery took its lineage claim and cleared the
            # symbol reservation. The private token is never a generic force-close capability:
            # without exact current-task ownership it must remain blocked independently.
            return f"Stopped-order recovery owns original order {containment_parent_order_id}"
        if (
            (inst.account_id, symbol) in self._recovery_submission_symbols
            and not (force_closing and live_containment)
        ):
            return f"Stopped-order recovery owns {symbol} on this account"
        if (inst.account_id, symbol) in self._manual_reconciliation_symbols:
            return f"Manual reconciliation is required for {symbol} on this account"
        if opening and inst.opening_position_error:
            return inst.opening_position_error

        def is_peer_opening_order(key: tuple[int, str]) -> bool:
            return opening and self._order_owner.get(key) != inst.id and (
                key in self._preloaded_opening_orders
                or self._opening_leg(self._order_instances.get(key), symbol)
            )

        def is_separate_intraday_order(key: tuple[int, str]) -> bool:
            pending = self._recent_orders.get(key)
            return (opening and product == Product.DELIVERY and pending is not None
                    and pending.product == Product.INTRADAY)

        if any(
            account_id == inst.account_id and open_symbol == symbol
            and order_id not in reentry_exit_order_ids
            and not (reserved_protection and order_id in pending_orders)
            and not is_peer_opening_order((account_id, order_id))
            and not is_separate_intraday_order((account_id, order_id))
            for (account_id, order_id), open_symbol in self._order_symbols.items()
        ):
            return f"Another {symbol} strategy order on this account is still open"
        if force_closing:
            # Recovery reservations and known-open orders are checked above. This exact internal
            # compensation may bypass the original durable client-id row while its socket-driven
            # final update is still being committed.
            return None
        closing = self._is_closing_order(inst, symbol, side, quantity)
        if closing:
            return None
        auxiliary = bool(
            inst.strategy and inst.strategy.primary_symbol_only and symbol != inst.symbol
        )
        current_position = inst.positions.get(symbol, 0) if auxiliary else inst.position
        new_position = current_position + (
            quantity if side == Side.BUY else -quantity
        )
        reduces_only = (
            abs(new_position) < abs(current_position)
            and new_position * current_position >= 0
        )
        if reduces_only:
            return None  # persistence/risk limits must never stop a protective exit
        durability_key = (inst.account_id, symbol)
        unbound = self._unbound_submission_ids.get(durability_key, {})

        advance_after_terminal = inst.strategy is not None and inst.strategy.advance_after_terminal_order

        def allowed_owner(owner: RunningInstance | None) -> bool:
            return ((trade_during_reconciliation or advance_after_terminal) and owner is inst
                    or opening and self._opening_leg(owner, symbol))

        durable_unknown = durability_key in self._durable_unknown_symbols
        if durable_unknown and (trade_during_reconciliation or advance_after_terminal):
            # A still-pending DB intent can already have an exact in-memory owner.
            client_ids = self._durable_unknown_client_ids.get(durability_key)
            if client_ids and all(allowed_owner(unbound.get(client_id)) for client_id in client_ids):
                durable_unknown = False
        if (
            durable_unknown
            or any(not allowed_owner(owner) for owner in unbound.values())
            or any(
                account_id == inst.account_id
                and pending.symbol == symbol
                and pending.submission_unknown
                and not (
                    opening and pending.instance is not inst
                    and self.running.get(pending.instance_id) is pending.instance
                    and self._opening_leg(pending.instance, symbol)
                )
                for (account_id, _), pending in self._pending_submissions.items()
            )
        ):
            return (
                f"Another {symbol} submission on this account is still being reconciled"
            )
        if not trade_during_reconciliation and not service.records_reliable():
            return ENTRY_LEDGER_PAUSED
        if quantity > cfg.max_order_qty:
            return f"Quantity {quantity} is above max_order_qty {cfg.max_order_qty}"
        if abs(new_position) > cfg.max_position:
            return f"Position would be {new_position}; max_position is {cfg.max_position}"
        if inst.orders_today >= cfg.max_orders_per_day:
            return f"Reached max_orders_per_day ({cfg.max_orders_per_day})"
        return None

    async def request_paper_tick(
        self, inst: RunningInstance, side: Side, quantity: int, reason: str,
        decision_ns: int, decision_cpu_ns: int, target_ms: float,
    ) -> None:
        """Price and accept a local order before constructing and persisting its signal row."""
        if quantity <= 0:
            return
        account_id, symbol = inst.account_id, inst.symbol
        service = self.service(account_id)
        if service is None or service.name != "paper":
            raise OrderError("Cached placement requires a paper account")
        key = (account_id, symbol)
        closing = side == Side.SELL
        async with self._submission_scope(key), inst.lock:
            blocked = self._check(inst, side, quantity, symbol)
            outcome, message = "blocked", blocked
            dispatched_ns = None
            dispatched_cpu_ns = None
            order = None
            depth = None
            limit = None
            signal_price = inst.last_price
            if blocked is None:
                def before_submit() -> None:
                    nonlocal dispatched_ns, dispatched_cpu_ns
                    if self._shutting_down or self.running.get(inst.id) is not inst:
                        raise OrderError("Strategy stopped before paper dispatch")
                    if inst.reconciliation_hold or inst.reconciliation_error:
                        raise OrderError("Reconciliation changed before paper dispatch")
                    if closing and not self._is_closing_order(inst, symbol, side, quantity):
                        raise OrderError("Position changed before paper dispatch")
                    if not closing and inst.position != 0:
                        raise OrderError("Position changed before paper entry")
                    inst.execution_revision += 1
                    dispatched_cpu_ns = thread_time_ns()
                    dispatched_ns = monotonic_ns()

                try:
                    broker = service.require()
                    if not isinstance(broker, PaperBroker):
                        raise OrderError("Cached placement requires a local simulator")
                    if OPTION_SYMBOL.search(symbol):
                        depth = broker.cached_order_depth(symbol)
                        if depth is None:
                            raise OrderError(f"No current paper quote for {symbol}")
                        mark = depth.bid if closing else depth.ask
                        buffer_pct = (self.settings.option_exit_limit_buffer_pct if closing
                                      else self.settings.option_limit_buffer_pct)
                        limit = option_limit_price(mark, side, buffer_pct, **_option_tick_kwargs(inst, symbol))
                    order = await service.accept_paper_order(
                        broker, PlaceOrder(action="place_order", symbol=symbol, side=side, quantity=quantity,
                                           order_type=OrderType.LIMIT if limit is not None else OrderType.MARKET,
                                           limit_price=limit),
                        priority=closing, on_dispatch=before_submit,
                    )
                    outcome = "rejected" if order.status == OrderStatus.REJECTED else "placed"
                    if outcome == "rejected":
                        message = order.reason
                    elif depth is not None:
                        book_side = "bid" if closing else "ask"
                        message = f"Limit {limit:.2f} (cached {book_side} {mark:g})"
                except OrderError as exc:
                    outcome, message = "rejected", str(exc)

            # Store wall time for display and compute latency on the monotonic clock.
            observed_at = utcnow()
            observed_ns = monotonic_ns()
            decided_at = observed_at - timedelta(microseconds=(observed_ns - decision_ns) / 1_000)
            values = {"phase": "exit" if closing else "entry", "decision_at": decided_at.isoformat()}
            trace = ExecutionTrace(decision_ns, values, origin_label="decision", decision_ns=decision_ns)
            if dispatched_ns is not None:
                elapsed = dispatched_ns - decision_ns
                dispatched_at = observed_at - timedelta(microseconds=(observed_ns - dispatched_ns) / 1_000)
                trace.mark("broker_dispatch", at_ns=dispatched_ns, at=dispatched_at)
                values.update(signal_to_broker_dispatch_ms=round(elapsed / 1_000_000, 3),
                              dispatch_target_ms=target_ms, dispatch_target_met=elapsed < target_ms * 1_000_000)
                if dispatched_cpu_ns is not None:
                    values["dispatch_thread_cpu_ms"] = round((dispatched_cpu_ns - decision_cpu_ns) / 1_000_000, 3)
            if depth is not None:
                values.update(initial_price_source=depth.source, initial_limit_price=limit,
                              initial_bbo_age_ms=depth.age_ms)
            signal = StrategySignal(instance_id=inst.id, at=decided_at, symbol=symbol, side=side.value,
                                    quantity=quantity, price=signal_price, reason=reason, outcome=outcome,
                                    message=message, broker="paper", order_id=order.id if order else None)
            if order is not None:
                inst.orders_today += 1
                owned = (account_id, order.id)
                self._order_owner[owned] = inst.id
                self._order_instances[owned] = inst
                self._order_symbols[owned] = symbol
                self._order_closing[owned] = closing
                if order.status not in TERMINAL:
                    inst.execution_traces_by_order[order.id] = trace
                    inst.pending_order_ids.add(order.id)
                else:
                    trace.mark("terminal_received", at_ns=observed_ns, at=observed_at)
                    if order.filled_quantity:
                        trace.mark("fill_received", at_ns=observed_ns, at=observed_at)
                self._apply_order(inst, order)
            signal.timings = trace.snapshot()
            recorded = self._schedule_signal_record(signal, account_id, None, None, key)
            if order is not None:
                # The simulator already accepted the order. Make its strategy ownership
                # durable before the account ledger can persist the resulting fill.
                await asyncio.shield(recorded)
                await broker.publish_order(order)
                if limit is not None and order.id in inst.pending_order_ids:
                    self._start_chase(inst, order.id, symbol, side, limit, closing)

    async def request(self, inst: RunningInstance, side: Side, quantity: int, reason: str | None,
                      symbol: str | None = None,
                      product: Product | None = None,
                      option_price_guard: float | None = None,
                      force_closing: bool = False,
                      containment_parent_order_id: str | None = None,
                      containment_parent_client_order_id: str | None = None,
                      *, option_entry_limits: OptionEntryLimits | None = None,
                      reduce_only: bool = False,
                      submit_before: datetime | None = None,
                      broker_stop: tuple[float, float] | None = None,
                      fixed_limit: float | None = None,
                      buffered_exit: bool = False,
                      reentry_exit_order_ids: tuple[str, ...] = (),
                      opening_protection: bool = False,
                      opening_exit_fallback_limit: float | None = None,
                      opening_exit_release_check: Callable[[], bool] | None = None,
                      ) -> StrategySignal | None:
        """Place an order on `symbol` (default the configured instrument) and record it.

        Ordinary strategies keep one aggregate position. Multi-leg strategies can mark their
        configured instrument as primary so auxiliary hedge fills are tracked separately.
        """
        if quantity <= 0:
            return None
        symbol = symbol or inst.symbol
        opening = self._opening_leg(inst, symbol) and not force_closing
        async with self._submission_scope(
            (inst.account_id, symbol), opening=opening,
        ):
            async with inst.lock:
                # Opening orders mark the revision at broker dispatch. A stop retry that
                # the local reconciliation gate blocks changes no broker state.
                if not opening and not inst.reconciliation_hold:
                    inst.execution_revision += 1
                preselected = symbol in inst.preselected_option_symbols
                # Do not fetch an option LTP up front: pricing checks executable depth first and
                # requests LTP only as its fallback.
                price = (inst.last_price if symbol == inst.symbol else
                         None if OPTION_SYMBOL.search(symbol) else await self._quote(inst.account_id, symbol))
                lineage_timings = {}
                if containment_parent_order_id:
                    lineage_timings["containment_for_order_id"] = (
                        containment_parent_order_id
                    )
                if containment_parent_client_order_id:
                    lineage_timings["containment_for_client_order_id"] = (
                        containment_parent_client_order_id
                    )
                signal = StrategySignal(
                    instance_id=inst.id, symbol=symbol, side=side.value, quantity=quantity,
                    price=price, reason=(reason or "")[:512] or None,
                    timings=lineage_timings,
                )
                if reduce_only and not self._is_closing_order(inst, symbol, side, quantity):
                    signal.outcome, signal.message = "blocked", "Position changed before recovery close"
                elif opening_exit_release_check is not None and not opening_exit_release_check():
                    signal.outcome, signal.message = "blocked", "Released stop quantity is no longer available"
                elif blocked := self._check(
                    inst,
                    side,
                    quantity,
                    symbol,
                    product=product,
                    force_closing=force_closing,
                    containment_parent_order_id=containment_parent_order_id,
                    reentry_exit_order_ids=reentry_exit_order_ids,
                    opening_protection=opening_protection,
                ):
                    signal.outcome, signal.message = "blocked", blocked
                else:
                    inst.last_fill_price = None
                    closing = force_closing or self._is_closing_order(
                        inst, symbol, side, quantity,
                    )
                    await self._place(
                        inst, side, quantity, signal, product, option_price_guard,
                        force_closing=force_closing, closing=closing,
                        option_entry_limits=option_entry_limits, reduce_only=reduce_only,
                        submit_before=submit_before, broker_stop=broker_stop,
                        fixed_limit=fixed_limit, buffered_exit=buffered_exit,
                        reentry_exit_order_ids=reentry_exit_order_ids,
                        opening_protection=opening_protection,
                        opening_exit_fallback_limit=opening_exit_fallback_limit,
                        opening_exit_release_check=opening_exit_release_check,
                    )
                if symbol != inst.symbol and side == Side.BUY and signal.outcome == "placed":
                    inst.held_symbol = symbol
                    if inst.strategy and inst.strategy.low_latency_option_pricing:
                        if not preselected:
                            self._subscribe_option(inst, symbol)
                if inst.execution_trace is not None:
                    signal.timings = dict(signal.timings or {}) | inst.execution_trace.snapshot()
                intent_persisted = self._intent_persistence_by_signal.pop(
                    id(signal), None,
                )
                durability_complete = self._durability_by_signal.pop(
                    id(signal), None,
                )
                if intent_persisted is not None:
                    # Broker handling and the strategy worker must not wait for PostgreSQL after
                    # a latency-first send. Serialize the final row behind its intent insert in a
                    # background retry task instead.
                    record = self._schedule_signal_record(
                        signal,
                        inst.account_id,
                        intent_persisted,
                        durability_complete,
                        (inst.account_id, signal.symbol),
                    )
                    if opening:
                        self._track_opening_signal_record((inst.account_id, symbol), record)
                elif (inst.strategy is not None and inst.strategy.trade_during_reconciliation
                      and not (containment_parent_order_id and signal.outcome == "blocked")):
                    # A reversal can be rejected before dispatch. Record that decision in the
                    # background so the strategy can immediately send its protective close.
                    self._schedule_signal_record(
                        signal, inst.account_id, None, None, (inst.account_id, signal.symbol),
                    )
                else:
                    await self._record(signal, inst.account_id)
                inst.execution_trace = None
                return signal

    def _track_opening_signal_record(self, key: tuple[int, str], record: asyncio.Task[None]) -> None:
        records = self._opening_signal_records.setdefault(key, set())
        records.add(record)

        def finished(task: asyncio.Task[None]) -> None:
            records.remove(task)
            if not records:
                self._opening_signal_records.pop(key, None)

        record.add_done_callback(finished)

    async def request_basket(
        self, inst: RunningInstance, legs: list[dict], reason: str | None = None,
    ) -> list[StrategySignal]:
        """Validate, price and place related legs through the broker's basket capability."""
        if not legs:
            return []
        service = self.service(inst.account_id)
        if service is not None and service.name != "paper":
            # The legacy broker basket call has no per-leg pre-send outbox and can partially
            # reach the broker before a transport error. Fail closed on live accounts until the
            # broker's native async multi-order acknowledgements can be reconciled per leg.
            signals = [
                StrategySignal(
                    instance_id=inst.id,
                    symbol=str(leg["symbol"]),
                    side=(leg["side"].value if isinstance(leg["side"], Side)
                          else Side(leg["side"]).value),
                    quantity=int(leg["quantity"]),
                    reason=(reason or "")[:512] or None,
                    outcome="blocked",
                    message=(
                        "Live basket disabled: per-leg asynchronous broker ownership is not "
                        "yet crash-safe"
                    ),
                )
                for leg in legs
            ]
            for signal in signals:
                await self._record(signal, inst.account_id)
            return signals
        async with inst.lock:
            prepared: list[tuple[StrategySignal, PlaceOrder, bool, float | None]] = []
            signals: list[StrategySignal] = []
            for leg in legs:
                side = leg["side"] if isinstance(leg["side"], Side) else Side(leg["side"])
                quantity = int(leg["quantity"])
                symbol = str(leg["symbol"])
                signal = StrategySignal(
                    instance_id=inst.id, symbol=symbol, side=side.value, quantity=quantity,
                    price=None, reason=(reason or "")[:512] or None,
                )
                signals.append(signal)
                if quantity <= 0:
                    signal.outcome, signal.message = "blocked", "Quantity must be positive"
                    continue
                if blocked := self._check(inst, side, quantity, symbol):
                    signal.outcome, signal.message = "blocked", blocked
                    continue
                closing = self._is_closing_order(inst, symbol, side, quantity)
                guard = leg.get("option_price_guard")
                order_type, limit_price = OrderType.MARKET, None
                if OPTION_SYMBOL.search(symbol):
                    buffer_pct = (
                        self.settings.option_exit_limit_buffer_pct if closing
                        else self.settings.option_limit_buffer_pct
                    )
                    priced = await self._option_price(
                        inst.account_id, symbol, side, buffer_pct,
                        use_cache=bool(
                            inst.strategy and inst.strategy.low_latency_option_pricing
                        ),
                        prefer_depth=closing,
                        closing=closing,
                    )
                    if priced is None:
                        signal.outcome = "rejected"
                        signal.message = "No executable ask/bid depth or LTP; basket not sent"
                        continue
                    order_type = OrderType.LIMIT
                    limit_price, basis = priced.limit_price, priced.basis
                    if guard is not None and not closing:
                        protected = option_guard_price(guard, side)
                        limit_price = (
                            min(limit_price, protected) if side == Side.BUY
                            else max(limit_price, protected)
                        )
                        basis += f"; protected at {protected:g}"
                    signal.message = f"Limit {limit_price:.2f} ({basis})"
                prepared.append((signal, PlaceOrder(
                    action="place_order", symbol=symbol, side=side, quantity=quantity,
                    order_type=order_type, limit_price=limit_price,
                    product=leg.get("product"),
                ), closing, guard))

            if len(prepared) != len(legs):
                for signal in signals:
                    if not signal.outcome:
                        signal.outcome, signal.message = "blocked", "Another basket leg was invalid"
                for signal in signals:
                    await self._record(signal, inst.account_id)
                return signals

            risk_increasing = 0
            for _, request, _, _ in prepared:
                current = inst.positions.get(request.symbol, 0)
                updated = current + (
                    request.quantity if request.side == Side.BUY else -request.quantity
                )
                reduces_only = (
                    abs(updated) < abs(current) and updated * current >= 0
                )
                risk_increasing += not reduces_only
            if inst.orders_today + risk_increasing > inst.config.max_orders_per_day:
                message = f"Basket would exceed max_orders_per_day ({inst.config.max_orders_per_day})"
                for signal in signals:
                    signal.outcome, signal.message = "blocked", message
                    await self._record(signal, inst.account_id)
                return signals

            try:
                orders = await service.place_orders([request for _, request, _, _ in prepared])
            except Exception as exc:
                for signal in signals:
                    signal.outcome, signal.message = "rejected", f"Broker basket error: {exc}"
                    await self._record(signal, inst.account_id)
                return signals

            for (signal, request, closing, guard), order in zip(prepared, orders, strict=True):
                inst.orders_today += 1
                signal.broker = service.name
                signal.order_id = order.id
                if order.status == OrderStatus.REJECTED:
                    signal.outcome, signal.message = "rejected", order.reason
                else:
                    signal.outcome = "placed"
                    self._order_owner[(inst.account_id, order.id)] = inst.id
                    self._order_instances[(inst.account_id, order.id)] = inst
                    self._order_symbols[(inst.account_id, order.id)] = order.symbol
                    self._order_closing[(inst.account_id, order.id)] = closing
                    if order.status not in TERMINAL:
                        inst.pending_order_ids.add(order.id)
                        if request.order_type == OrderType.LIMIT:
                            self._start_chase(
                                inst, order.id, signal.symbol, request.side,
                                request.limit_price, closing, guard,
                            )
                    self._apply_order(inst, order)
                    if early := self._recent_orders.get((inst.account_id, order.id)):
                        self._apply_order(inst, early)
                await self._record(signal, inst.account_id)
            return signals

    async def _quote(self, account_id: int, symbol: str) -> float | None:
        """Last price of an instrument the instance doesn't stream (e.g. the option it trades)."""
        service = self.service(account_id)
        try:
            return (await service.require().get_quotes([symbol])).get(symbol) if service else None
        except Exception as e:
            log.info("No quote for %s: %s", symbol, e)
            return None

    async def _depth(
        self,
        account_id: int,
        symbol: str,
        *,
        stream_max_age: float | None = None,
    ) -> Depth | None:
        service = self.service(account_id)
        try:
            if service is None:
                return None
            broker = service.require()
            if stream_max_age is None:
                return await broker.get_depth(symbol)
            return await broker.get_depth(symbol, stream_max_age=stream_max_age)
        except Exception as e:
            log.info("No market depth for %s: %s", symbol, e)
            return None

    async def _stream_depth(
        self, account_id: int, symbol: str, *, max_age: float | None = None,
    ) -> Depth | None:
        """Fresh WebSocket BBO only, with no REST fallback on the trigger hot path."""
        service = self.service(account_id)
        try:
            if service is None:
                return None
            broker = service.require()
            if max_age is None:
                return await broker.get_stream_depth(symbol)
            return await broker.get_stream_depth(symbol, max_age=max_age)
        except Exception as e:
            log.info("No streamed market depth for %s: %s", symbol, e)
            return None

    def _remember_option_books(self, account_id: int, rows: list[OptionGreeks]) -> None:
        """Remember executable fields from a freshly returned option-chain snapshot."""
        observed = monotonic()
        for row in rows:
            bid = float(row.bid or 0)
            ask = float(row.ask or 0)
            if bid > 0 or ask > 0:
                self._option_books[(account_id, row.symbol)] = (observed, bid, ask)

    def _cached_option_book_price(
        self, account_id: int, symbol: str, side: Side, buffer_pct: float,
        *, tick: Decimal = OPTION_TICK,
    ) -> OptionPrice | None:
        """Return a very recent broker-observed bid/ask without another REST request."""
        now = monotonic()
        cached = self._option_books.get((account_id, symbol))
        if cached is not None:
            observed, bid, ask = cached
            age = now - observed
            best = ask if side == Side.BUY else bid
            if 0 <= age <= OPTION_CHAIN_BOOK_MAX_AGE and best > 0:
                book_name = "ask" if side == Side.BUY else "bid"
                return OptionPrice(
                    limit_price=option_limit_price(best, side, buffer_pct, tick=tick),
                    basis=f"option-chain {book_name} {best:g}; {age * 1000:.0f}ms old",
                    source="option_chain", buffer_pct=buffer_pct,
                    bid=bid or None, ask=ask or None, age_ms=age * 1000,
                )
        return None

    def _cached_option_stream_price(
        self, account_id: int, symbol: str, side: Side, buffer_pct: float, *, tick: Decimal = OPTION_TICK,
    ) -> OptionPrice | None:
        """Return a very recent streamed LTP only as a missing-book fallback."""
        now = monotonic()
        streamed = self._stream_prices.get((account_id, symbol))
        if streamed is not None:
            observed, last = streamed
            age = now - observed
            if 0 <= age <= OPTION_STREAM_PRICE_MAX_AGE and last > 0:
                return OptionPrice(
                    limit_price=option_limit_price(last, side, buffer_pct, tick=tick),
                    basis=f"stream last {last:g}; {age * 1000:.0f}ms old",
                    source="stream_ltp", buffer_pct=buffer_pct,
                    age_ms=age * 1000,
                )
        return None

    def _subscribe_option(self, inst: RunningInstance, symbol: str) -> None:
        """Warm a held option's streamed price off the order/strategy critical path."""
        if self._shutting_down:
            return
        service = self.service(inst.account_id)
        if service is None or not service.connected or service.broker is None:
            return
        task = asyncio.create_task(service.broker.subscribe([symbol]))
        self._track_subscription_task(task, inst, symbol, "subscribe")

    def _unsubscribe_option(self, inst: RunningInstance, symbol: str) -> None:
        """Release an option stream after its position/order is fully terminal."""
        if self._shutting_down:
            self._forget_option_price(inst.account_id, symbol)
            return
        service = self.service(inst.account_id)
        if service is None or not service.connected or service.broker is None:
            self._forget_option_price(inst.account_id, symbol)
            return

        async def unsubscribe_if_unused() -> None:
            if symbol in service.watched_symbols():
                return
            await service.broker.unsubscribe([symbol])
            self._forget_option_price(inst.account_id, symbol)

        task = asyncio.create_task(unsubscribe_if_unused())
        self._track_subscription_task(task, inst, symbol, "unsubscribe")

    def _forget_option_price(self, account_id: int, symbol: str) -> None:
        self._option_books.pop((account_id, symbol), None)
        self._stream_prices.pop((account_id, symbol), None)

    def _track_subscription_task(
        self, task: asyncio.Task, inst: RunningInstance, symbol: str, action: str,
    ) -> None:
        self._subscription_tasks.add(task)

        def finished(done: asyncio.Task) -> None:
            self._subscription_tasks.discard(done)
            if done.cancelled():
                return
            try:
                done.result()
            except Exception:
                log.warning(
                    "Strategy %s: could not %s held option %s",
                    inst.id, action, symbol, exc_info=True,
                )

        task.add_done_callback(finished)

    async def set_preselected_option_symbols(
        self, inst: RunningInstance, symbols: set[str],
    ) -> bool:
        """Rotate an instance's warm option streams without dropping a held/shared symbol."""
        selected = {str(symbol) for symbol in symbols if symbol and symbol != inst.symbol}
        previous = set(inst.preselected_option_symbols)
        if selected == previous:
            return True
        # Update watcher state first. An unsubscribe below must see the new complete ownership
        # set, including other strategies, ticker clients, and a selected option now being held.
        inst.preselected_option_symbols = selected
        service = self.service(inst.account_id)
        if service is None or not service.connected or service.broker is None:
            return True
        added = sorted(selected - previous)
        try:
            if added:
                await service.broker.subscribe(added)
        except Exception:
            # Keep the previously proven subscription set so the strategy can retry. Treating
            # the desired set as subscribed here would make a transient WebSocket failure
            # permanent for stream-only entry pricing.
            inst.preselected_option_symbols = previous
            log.warning(
                "Strategy %s: could not subscribe preselected options %s",
                inst.id, added, exc_info=True,
            )
            return False
        # A crossing can turn a retiring contract into a held option while subscribe awaits.
        removed = sorted((previous - selected) - service.watched_symbols())
        try:
            if removed:
                await service.broker.unsubscribe(removed)
                for symbol in removed:
                    self._forget_option_price(inst.account_id, symbol)
        except Exception:
            log.warning(
                "Strategy %s: could not unsubscribe replaced options %s",
                inst.id, removed, exc_info=True,
            )
            if not selected:
                # An explicit release must remain retryable until the broker accepts it.
                inst.preselected_option_symbols.update(removed)
                return False
        return True

    async def _option_price(
        self,
        account_id: int,
        symbol: str,
        side: Side,
        buffer_pct: float | None = None,
        use_cache: bool = True,
        prefer_depth: bool = False,
        closing: bool = False,
        *, max_book_age_ms: float | None = None,
        stream_only: bool = False,
        at_best: bool = False,
        fixed_buffer_pct: float | None = None,
        tick: Decimal = OPTION_TICK,
    ) -> OptionPrice | None:
        """Option limit from best ask for a buy or best bid for a sell.

        LTP is queried only when the relevant market depth is unavailable, and is still used
        to build a protected limit order rather than a market order.
        """
        if fixed_buffer_pct is not None:
            buffer_pct = fixed_buffer_pct
        elif buffer_pct is None:
            buffer_pct = self.settings.option_limit_buffer_pct
        max_book_age = None if max_book_age_ms is None else max_book_age_ms / 1_000
        if stream_only:
            streamed_depth = await self._stream_depth(
                account_id, symbol, max_age=max_book_age,
            )
            best = (
                streamed_depth.ask if side == Side.BUY else streamed_depth.bid
            ) if streamed_depth else 0
            if not best or (at_best and (not isfinite(best) or best <= 0)):
                return None
            book_name = "ask" if side == Side.BUY else "bid"
            return OptionPrice(
                limit_price=(option_guard_price(best, side, tick=tick) if at_best else
                             option_limit_price(best, side, buffer_pct, tick=tick)),
                basis=f"stream {book_name} {best:g}",
                source=streamed_depth.source or "stream", buffer_pct=buffer_pct,
                bid=streamed_depth.bid or None, ask=streamed_depth.ask or None,
                age_ms=streamed_depth.age_ms,
                bid_quantity=streamed_depth.bid_quantity,
                ask_quantity=streamed_depth.ask_quantity,
            )
        if use_cache and not prefer_depth:
            streamed_depth = await self._stream_depth(account_id, symbol, max_age=max_book_age)
            best = (streamed_depth.ask if side == Side.BUY else streamed_depth.bid) if streamed_depth else 0
            if best:
                book_name = "ask" if side == Side.BUY else "bid"
                return OptionPrice(
                    limit_price=option_limit_price(best, side, buffer_pct, tick=tick),
                    basis=f"stream {book_name} {best:g}",
                    source=streamed_depth.source or "stream", buffer_pct=buffer_pct,
                    bid=streamed_depth.bid or None, ask=streamed_depth.ask or None,
                    age_ms=streamed_depth.age_ms,
                    bid_quantity=streamed_depth.bid_quantity,
                    ask_quantity=streamed_depth.ask_quantity,
                )
            if cached := self._cached_option_book_price(
                account_id, symbol, side, buffer_pct, tick=tick,
            ):
                if max_book_age_ms is None or cached.age_ms <= max_book_age_ms:
                    return cached
        depth = await self._depth(
            account_id,
            symbol,
            stream_max_age=(
                self.settings.option_exit_stream_bbo_max_age if closing else max_book_age
            ),
        )
        best = (depth.ask if side == Side.BUY else depth.bid) if depth else 0
        if best:
            book_name = "ask" if side == Side.BUY else "bid"
            basis = f"{book_name} {best:g}"
            effective_buffer = (
                option_exit_buffer_pct(
                    depth,
                    buffer_pct,
                    self.settings.option_exit_spread_multiplier,
                    self.settings.option_exit_max_buffer_pct,
                )
                if closing and fixed_buffer_pct is None else buffer_pct
            )
            return OptionPrice(
                limit_price=option_limit_price(best, side, effective_buffer, tick=tick),
                basis=basis,
                source=depth.source or "depth", buffer_pct=effective_buffer,
                bid=depth.bid or None, ask=depth.ask or None, age_ms=depth.age_ms,
                bid_quantity=depth.bid_quantity, ask_quantity=depth.ask_quantity,
            )
        ltp_buffer_pct = self.settings.option_ltp_buffer_pct if fixed_buffer_pct is None else fixed_buffer_pct
        if use_cache:
            if streamed := self._cached_option_stream_price(account_id, symbol, side, ltp_buffer_pct, tick=tick):
                return streamed
        last = await self._quote(account_id, symbol)
        if last:
            return OptionPrice(
                limit_price=option_limit_price(last, side, ltp_buffer_pct, tick=tick),
                basis=f"last {last:g}; no depth",
                source="rest_ltp", buffer_pct=ltp_buffer_pct,
            )
        return None

    @staticmethod
    def _fresh_option_bbo(priced: OptionPrice | Depth, max_age_ms: float) -> bool:
        return (
            priced.age_ms is not None and 0 <= priced.age_ms <= max_age_ms
            and priced.bid is not None and priced.ask is not None
            and isfinite(priced.bid) and isfinite(priced.ask) and 0 < priced.bid <= priced.ask
        )

    @staticmethod
    def _is_closing_order(
        inst: RunningInstance, symbol: str, side: Side, quantity: int,
    ) -> bool:
        """Whether the whole order only reduces (never reverses) the current position."""
        position = inst.positions.get(symbol, 0)
        updated = position + (quantity if side == Side.BUY else -quantity)
        return abs(updated) < abs(position) and updated * position >= 0

    def _release_no_send_submission(
        self,
        inst: RunningInstance,
        pending: PendingSubmission,
        signal: StrategySignal,
        prepared_key: tuple[int, str],
    ) -> None:
        """Remove a submission reservation proven not to have reached the broker."""
        intent = self._intent_persistence_by_signal.pop(id(signal), None)
        if intent is None:
            intent = pending.intent_persisted
        if intent is not None and not intent.done():
            intent.cancel()
        durability = self._durability_by_signal.pop(id(signal), None)
        if durability is None:
            durability = pending.durability_complete
        if durability is not None and not durability.done():
            durability.cancel()
        if (
            pending.durability_key is not None
            and self._intent_persistence_tails.get(pending.durability_key) is durability
        ):
            self._intent_persistence_tails.pop(pending.durability_key, None)
        if pending.durability_key is not None:
            unbound = self._unbound_submission_ids.get(pending.durability_key)
            if unbound is not None:
                unbound.pop(prepared_key[1], None)
                if not unbound:
                    self._unbound_submission_ids.pop(pending.durability_key, None)
        if self._pending_submissions.get(prepared_key) is pending:
            self._pending_submissions.pop(prepared_key, None)
        pending.submission_unknown = False
        inst.unknown_submission_ids.discard(prepared_key[1])
        service = self.service(inst.account_id)
        if service is not None:
            service.confirm_client_order_id(prepared_key[1])
        recovery = inst.recoverable_strategy_state
        if recovery is not None and recovery.client_order_id == prepared_key[1]:
            inst.recoverable_strategy_state = None
        for key in (
            "unknown_client_order_id",
            "submission_intent_at",
            "submission_closing",
            "submission_dispatch_first",
            "submission_baseline_rebased_after_dispatch",
        ):
            (signal.timings or {}).pop(key, None)
            if pending.trace is not None:
                pending.trace.values.pop(key, None)

    def _watch_cancelled_placement_result(
        self,
        result: asyncio.Future[Order],
        inst: RunningInstance,
        signal: StrategySignal,
        prepared_key: tuple[int, str] | None,
        submission_trace: ExecutionTrace | None = None,
    ) -> None:
        """Retain the shielded broker result after its strategy caller is cancelled."""

        async def settle() -> None:
            try:
                order = result.result()
            except asyncio.CancelledError:
                return
            except OrderError as error:
                if prepared_key is None:
                    return
                pending = self._pending_submissions.get(prepared_key)
                if pending is None or pending.signal is not signal:
                    return
                pending.submission_unknown = False
                pending.rest_error = f"{type(error).__name__}: {error}"
                inst.unknown_submission_ids.discard(prepared_key[1])
                service = self.service(inst.account_id)
                if service is not None:
                    service.confirm_client_order_id(prepared_key[1])
                signal.outcome, signal.message = "rejected", str(error)
                if pending.trace is not None:
                    pending.trace.values["rest_ack_error"] = pending.rest_error
                    signal.timings = dict(signal.timings or {}) | pending.trace.snapshot()

                if pending.intent_persistence_task is None and signal.id is None:
                    # Rate/cutoff rejection before physical dispatch: the cold persistence
                    # coroutine was discarded, so no durable row or broker order exists.
                    self._release_no_send_submission(
                        inst, pending, signal, prepared_key,
                    )
                    return

                if self._pending_submissions.get(prepared_key) is pending:
                    self._pending_submissions.pop(prepared_key, None)
                recovery = inst.recoverable_strategy_state
                if recovery is not None and recovery.client_order_id == prepared_key[1]:
                    inst.recoverable_strategy_state = None

                if pending.intent_persisted is not None:
                    intent = self._intent_persistence_by_signal.pop(
                        id(signal), None,
                    )
                    if intent is None:
                        intent = pending.intent_persisted
                    durability = self._durability_by_signal.pop(id(signal), None)
                    if durability is None:
                        durability = pending.durability_complete
                    self._schedule_signal_record(
                        signal,
                        inst.account_id,
                        intent,
                        durability,
                        pending.durability_key or (inst.account_id, signal.symbol),
                    )
                    return

                # Durability-first strategies already inserted their blocked intent before the
                # send. Finalize that row here; caller cancellation must not leave a false gate.
                attempt = 0
                while True:
                    try:
                        await self._record(signal, inst.account_id)
                        return
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        attempt += 1
                        if attempt in {1, 20, 60} or attempt % 120 == 0:
                            log.exception(
                                "Strategy %s: retrying cancelled-placement rejection record",
                                inst.id,
                            )
                        await asyncio.sleep(
                            min(0.05 * 2 ** min(attempt - 1, 6), 5.0)
                        )
            except Exception:
                # Transport/system failures remain genuinely ambiguous. The client id, pending
                # owner and durable blocked intent stay in place for socket/resync recovery.
                if prepared_key is not None and signal.order_id and (
                    self._order_owner.get((inst.account_id, signal.order_id)) == inst.id
                ):
                    if service := self.service(inst.account_id):
                        service.confirm_client_order_id(prepared_key[1])
                return

            if prepared_key is None:
                return
            if (submission_trace is not None and signal.order_id == order.id
                    and order.broker_response_ns is not None
                    and "broker_response_received_at" not in submission_trace.values):
                submission_trace.mark("broker_response_received", at_ns=order.broker_response_ns, at=order.broker_response_at)
                inst.execution_traces_by_order.setdefault(order.id, submission_trace)
                self._persist_fill_timing(inst, order.id)
            latest = self._recent_orders.get((inst.account_id, order.id))
            if latest is not None and moves_backwards(
                latest.status, latest.filled_quantity, order.status, order.filled_quantity,
            ):
                return
            # The retained result may contain a newer fill than the early socket update.
            await self.on_order(inst.account_id, order)

        task = asyncio.create_task(
            settle(),
            name=(
                f"cancelled-placement-result-{inst.id}-"
                f"{prepared_key[1] if prepared_key is not None else 'unknown'}"
            ),
        )
        self._submission_reconcile_tasks.add(task)

        def settled(done: asyncio.Task) -> None:
            self._submission_reconcile_tasks.discard(done)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Strategy %s: cancelled placement result handler failed", inst.id,
                    )

        task.add_done_callback(settled)

    async def _place(self, inst: RunningInstance, side: Side, quantity: int,
                     signal: StrategySignal, product: Product | None = None,
                     option_price_guard: float | None = None,
                     force_closing: bool = False,
                     closing: bool | None = None, *,
                     option_entry_limits: OptionEntryLimits | None = None,
                     reduce_only: bool = False,
                     submit_before: datetime | None = None,
                     broker_stop: tuple[float, float] | None = None,
                     fixed_limit: float | None = None,
                     buffered_exit: bool = False,
                     reentry_exit_order_ids: tuple[str, ...] = (),
                     opening_protection: bool = False,
                     opening_exit_fallback_limit: float | None = None,
                     opening_exit_release_check: Callable[[], bool] | None = None) -> None:
        place_started_ns = monotonic_ns()
        service = self.service(inst.account_id)
        signal.broker = service.name
        order_type, limit_price, trigger_price = OrderType.MARKET, None, None
        opening = self._opening_leg(inst, signal.symbol) and not force_closing
        if closing is None:
            closing = force_closing or self._is_closing_order(
                inst, signal.symbol, side, quantity,
            )
        trade_during_reconciliation = inst.strategy is not None and inst.strategy.trade_during_reconciliation
        basket_entry = getattr(inst.strategy, "opening_ema_entry_allowed", None)
        advance_after_terminal = inst.strategy is not None and inst.strategy.advance_after_terminal_order
        reversal_from = 0
        signed_quantity = quantity if side == Side.BUY else -quantity
        if (
            (trade_during_reconciliation or advance_after_terminal or basket_entry is not None)
            and signal.symbol == inst.symbol
            and inst.position * (inst.position + signed_quantity) < 0
        ):
            reversal_from = inst.position
        if closing and inst.execution_trace is None and broker_stop is None:
            # Strategies with an earlier durable decision start this themselves. This fallback
            # covers clock/retry exits and every other strategy without bespoke instrumentation.
            self.start_execution_trace(inst, phase="exit")
        option = bool(OPTION_SYMBOL.search(signal.symbol))
        limits = option_entry_limits if option and not closing else None
        deadline_ns = limits.dispatch_before_ns if limits is not None else None
        if limits is not None:
            submit_before = limits.submit_before if submit_before is None else min(
                submit_before, limits.submit_before,
            )
        if limits is not None and utcnow() >= limits.submit_before:
            signal.outcome, signal.message = "blocked", "Option entry cutoff reached"
            return
        if deadline_ns is not None and monotonic_ns() >= deadline_ns:
            signal.outcome, signal.message = "blocked", "Option entry dispatch deadline reached"
            return
        best_age_ms = inst.strategy.best_option_quote_age_ms if inst.strategy else None
        dispatch_target_ms = inst.strategy.broker_dispatch_target_ms if inst.strategy else None
        quote_observed_ns = None
        if broker_stop is not None:
            trigger_price, limit_price = broker_stop
            order_type = OrderType.SL
            signal.timings = dict(signal.timings or {}) | {
                "broker_stop_trigger_price": trigger_price,
                "broker_stop_limit_price": limit_price,
            }
            signal.message = f"Stop at {trigger_price:.2f}, limit {limit_price:.2f}"
        elif fixed_limit is not None:
            order_type, limit_price = OrderType.LIMIT, fixed_limit
            signal.message = f"Limit {limit_price:g} (strategy price)"
        elif option and not (inst.strategy and inst.strategy.manages_limit_orders):
            tick_kwargs = _option_tick_kwargs(inst, signal.symbol)
            exit_buffer_pct = (
                self.settings.opening_option_exit_limit_buffer_pct if opening
                else self.settings.option_exit_limit_buffer_pct
            )
            manual_exit_buffer = (
                self.settings.manual_option_exit_limit_buffer_pct
                if closing and inst.config.deployment_key == MANUAL_TRADING_KEY else None
            )
            self._mark_execution_stage(inst, "pricing_started")
            priced = None
            if best_age_ms is not None and not buffered_exit and manual_exit_buffer is None:
                max_age_ms = best_age_ms if limits is None else min(best_age_ms, limits.max_quote_age_ms)
                quote_read_ns = monotonic_ns()
                priced = await self._option_price(
                    inst.account_id, signal.symbol, side, 0,
                    stream_only=True, max_book_age_ms=max_age_ms, at_best=True, **tick_kwargs,
                )
                if priced is not None and self._fresh_option_bbo(priced, max_age_ms):
                    quote_observed_ns = quote_read_ns - int(priced.age_ms * 1_000_000)
                    if deadline_ns is not None:
                        # Include both the age already reported by the adapter and all time
                        # spent since issuing that local read, including rate capacity waits.
                        quote_deadline_ns = quote_observed_ns + int(max_age_ms * 1_000_000)
                        deadline_ns = min(deadline_ns, quote_deadline_ns)
                else:
                    priced = None
            if (opening_exit_fallback_limit is not None and opening and closing and reduce_only
                    and side == Side.SELL and isfinite(opening_exit_fallback_limit) and opening_exit_fallback_limit > 0
                    and (priced is None or priced.bid is None)):
                buffer_pct = exit_buffer_pct
                depth = await self._stream_depth(
                    inst.account_id, signal.symbol, max_age=self.settings.option_exit_stream_bbo_max_age,
                )
                if depth is not None and depth.bid is not None and isfinite(depth.bid) and depth.bid > 0:
                    buffer_pct = option_exit_buffer_pct(
                        depth, buffer_pct, self.settings.option_exit_spread_multiplier,
                        self.settings.option_exit_max_buffer_pct,
                    )
                    priced = OptionPrice(
                        option_limit_price(depth.bid, Side.SELL, buffer_pct, **tick_kwargs),
                        "fresh bid for stop replacement", depth.source or "stream", buffer_pct,
                        bid=depth.bid, ask=depth.ask, age_ms=depth.age_ms,
                    )
                else:
                    priced = OptionPrice(
                        opening_exit_fallback_limit, "last executable bid before stop cancellation",
                        "validated_pre_cancel_bid", buffer_pct,
                    )
            if priced is None and (best_age_ms is None or closing):
                buffer_pct = exit_buffer_pct if closing else self.settings.option_limit_buffer_pct
                priced = await self._option_price(
                    inst.account_id, signal.symbol, side, buffer_pct,
                    use_cache=bool(
                        inst.strategy and inst.strategy.low_latency_option_pricing
                    ),
                    prefer_depth=closing,
                    closing=closing,
                    max_book_age_ms=limits.max_quote_age_ms if limits is not None else None,
                    stream_only=bool(limits is not None and limits.stream_only),
                    fixed_buffer_pct=manual_exit_buffer,
                    **tick_kwargs,
                )
            if priced is not None:
                if limits is not None and not (
                    priced.age_ms is not None and 0 <= priced.age_ms <= limits.max_quote_age_ms
                    and priced.bid is not None and priced.ask is not None
                    and 0 < priced.bid <= priced.ask
                    and (
                        limits.max_spread_pct is None
                        or priced.ask - priced.bid <= max(
                            limits.max_spread_points,
                            (priced.ask + priced.bid) / 2 * limits.max_spread_pct / 100,
                        )
                    )
                ):
                    self._mark_execution_stage(inst, "pricing_failed")
                    signal.outcome, signal.message = "rejected", "Option entry BBO missing, stale or too wide"
                    return
                order_type = OrderType.LIMIT
                limit_price, basis = priced.limit_price, priced.basis
                if option_price_guard is not None and not closing:
                    guard = option_guard_price(option_price_guard, side, **tick_kwargs)
                    limit_price = (min(limit_price, guard) if side == Side.BUY
                                   else max(limit_price, guard))
                    basis += f"; protected at {guard:g}"
                self._mark_execution_stage(inst, "pricing_resolved")
                if inst.execution_trace is not None:
                    inst.execution_trace.annotate_pricing(priced, initial=True)
                    inst.execution_trace.values["initial_limit_price"] = limit_price
                signal.message = f"Limit {limit_price:.2f} ({basis})"
            else:
                self._mark_execution_stage(inst, "pricing_failed")
                signal.outcome = "rejected"
                signal.message = (
                    "No fresh two-sided option BBO; order not sent"
                    if not closing and (best_age_ms is not None or (limits and limits.stream_only)) else
                    "No executable ask/bid depth or LTP; option order not sent"
                )
                return

        close_confirmation: tuple[int, int, Order | None] | None = None

        def latest_symbol_order() -> Order | None:
            return next((order for (account, _), order in reversed(self._recent_orders.items())
                         if account == inst.account_id and order.symbol == signal.symbol), None)

        if inst.reconciliation_hold:
            close_confirmation = inst.execution_revision, monotonic_ns(), latest_symbol_order()
            try:
                broker = service.require()
                snapshot = await asyncio.gather(broker.get_positions(), broker.get_orders())
                product = await self._confirm_held_close(inst, service, snapshot, signal.symbol, product)
            except Exception as exc:
                signal.outcome, signal.message = "blocked", f"Close could not be verified during reconciliation: {exc}"
                return

        prepared_key: tuple[int, str] | None = None
        early_ack = asyncio.get_running_loop().create_future() if opening else None
        dispatch_first = bool(
            inst.strategy is not None
            and (inst.strategy.low_latency_order_submission
                 or service.name in inst.strategy.low_latency_submission_brokers)
            and broker_stop is None
            and not reentry_exit_order_ids
        )
        if reentry_exit_order_ids:
            lineage = {"reentry_exit_order_id": reentry_exit_order_ids[0],
                       "reentry_exit_order_ids": list(reentry_exit_order_ids)}
            signal.timings = dict(signal.timings or {}) | lineage
            if inst.execution_trace is not None:
                inst.execution_trace.values.update(lineage)

        def remember_prepared(prepared: PlaceOrder):
            """Reserve ownership synchronously; return the database work separately.

            BrokerService invokes the synchronous part before any physical send. For an opted-in
            latency-first order it dispatches the broker coroutine before starting the returned
            persistence coroutine, so PostgreSQL cannot add order latency.
            """
            nonlocal prepared_key
            if not prepared.client_order_id:
                return None
            prepared_key = (inst.account_id, prepared.client_order_id)
            prepared_recovery: RecoverableStrategyState | None = None
            try:
                if signal.at is None:
                    signal.at = utcnow()
                if not closing and inst.strategy is not None:
                    state = inst.strategy.submission_recovery_state()
                    if state is not None:
                        if not isinstance(state, dict):
                            raise TypeError("submission recovery state must be a dictionary")
                        snapshot = deepcopy(state)
                        signal.timings = dict(signal.timings or {}) | {
                            SUBMISSION_STRATEGY_STATE: snapshot,
                        }
                        prepared_recovery = RecoverableStrategyState(
                            state=snapshot,
                            client_order_id=prepared.client_order_id,
                            symbol=prepared.symbol,
                            side=prepared.side,
                        )
                        inst.recoverable_strategy_state = prepared_recovery
                if dispatch_first:
                    # These are pure in-memory assignments. Keep the complete recovery identity
                    # on the signal/trace before dispatch so the later final _record can still
                    # make it durable if the dedicated intent insert has a transient failure.
                    latency_timings = dict(signal.timings or {}) | {
                        "unknown_client_order_id": prepared.client_order_id,
                        "submission_intent_at": utcnow().isoformat(),
                        "submission_closing": closing,
                        "submission_dispatch_first": True,
                        "submission_baseline_rebased_after_dispatch": True,
                    }
                    signal.timings = latency_timings
                    if inst.execution_trace is not None:
                        inst.execution_trace.values.update({
                            key: value for key, value in latency_timings.items()
                            if (
                                key.startswith("submission_")
                                or key == "unknown_client_order_id"
                            )
                        })
                pending = PendingSubmission(
                    instance_id=inst.id,
                    instance=inst,
                    symbol=prepared.symbol,
                    side=prepared.side,
                    quantity=prepared.quantity,
                    order_type=prepared.order_type,
                    limit_price=prepared.limit_price,
                    closing=closing,
                    option_price_guard=option_price_guard,
                    trace=inst.execution_trace,
                    request=prepared,
                    signal=signal,
                    early_ack=early_ack,
                )
                self._pending_submissions[prepared_key] = pending
                self._pending_submissions.move_to_end(prepared_key)
                pending.durability_key = (inst.account_id, prepared.symbol)
                if not opening:
                    pending.prior_durability = self._intent_persistence_tails.get(
                        pending.durability_key,
                    )
                if dispatch_first or opening:
                    pending.intent_persisted = (
                        asyncio.get_running_loop().create_future()
                    )
                    pending.durability_complete = (
                        asyncio.get_running_loop().create_future()
                    )
                    if not opening:
                        self._intent_persistence_tails[pending.durability_key] = pending.durability_complete
                    self._unbound_submission_ids.setdefault(
                        pending.durability_key, OrderedDict(),
                    )[prepared.client_order_id] = inst if opening else None
                    self._intent_persistence_by_signal[id(signal)] = (
                        pending.intent_persisted
                    )
                    self._durability_by_signal[id(signal)] = (
                        pending.durability_complete
                    )
            except Exception as exc:
                # Snapshot validation and in-memory reservation always run before dispatch. A
                # failure here is therefore a definite rejection and safe to clean up.
                self._pending_submissions.pop(prepared_key, None)
                if inst.recoverable_strategy_state is prepared_recovery:
                    inst.recoverable_strategy_state = None
                raise OrderError(
                    f"Could not prepare order ownership; order was not sent ({exc})",
                ) from exc

            async def persist_intent() -> None:
                current = asyncio.current_task()
                if dispatch_first and current is not None:
                    pending.intent_persistence_task = current
                    self._submission_persistence_tasks.add(current)
                attempt = 0
                try:
                    if (
                        pending.latest_order is not None and pending.latest_order.fast_flat_reversal
                        and service.broker is not None
                    ):
                        # When the complete closing fill already arrived, let its account
                        # ledger commit take write priority. The exact client-id attribution
                        # above stays bound and the next entry still waits for that commit.
                        await service.broker._drain_order_updates()
                    if pending.prior_durability is not None:
                        try:
                            await asyncio.shield(pending.prior_durability)
                        except asyncio.CancelledError:
                            if current is not None and current.cancelling():
                                raise
                            # A predecessor that definitively never dispatched (cutoff) cancels
                            # its gate. It contributes no fill/baseline and can be skipped.
                            pass
                    while True:
                        try:
                            await self._persist_submission_intent(
                                signal,
                                prepared.client_order_id,
                                pending.trace,
                                closing=closing,
                                account_id=inst.account_id,
                                after_dispatch=dispatch_first,
                                unbound_client_order_ids=tuple(
                                    self._unbound_submission_ids.get(
                                        pending.durability_key, {}
                                    )
                                ),
                            )
                        except asyncio.CancelledError:
                            if opening and not dispatch_first:
                                self._release_no_send_submission(inst, pending, signal, prepared_key)
                            if (
                                pending.intent_persisted is not None
                                and not pending.intent_persisted.done()
                            ):
                                pending.intent_persisted.cancel()
                            raise
                        except Exception as exc:
                            if not dispatch_first:
                                # Durability-first strategies have not dispatched yet, so failure
                                # is a definite no-send and the reservation can be released.
                                if opening:
                                    self._release_no_send_submission(inst, pending, signal, prepared_key)
                                self._pending_submissions.pop(prepared_key, None)
                                if inst.recoverable_strategy_state is prepared_recovery:
                                    inst.recoverable_strategy_state = None
                                raise OrderError(
                                    "Could not durably record order intent; order was not sent "
                                    f"({exc})",
                                ) from exc
                            # The request is already live. Retain ownership and keep retrying in
                            # the background; database health must never stop SL management.
                            attempt += 1
                            pending.rest_error = (
                                "intent persistence failed after dispatch: "
                                f"{type(exc).__name__}: {exc}"
                            )
                            if attempt in {1, 20, 60} or attempt % 120 == 0:
                                log.exception(
                                    "Strategy %s: retrying intent persistence for dispatched "
                                    "order %s (attempt %d)",
                                    inst.id,
                                    prepared.client_order_id,
                                    attempt,
                                )
                            await asyncio.sleep(min(0.05 * 2 ** min(attempt - 1, 6), 5.0))
                            continue
                        if (
                            pending.intent_persisted is not None
                            and not pending.intent_persisted.done()
                        ):
                            pending.intent_persisted.set_result(None)
                        return
                finally:
                    if current is not None:
                        self._submission_persistence_tasks.discard(current)

            return persist_intent()

        self._mark_execution_stage(inst, "submit_started")
        submission_trace = inst.execution_trace
        reconciled_from_socket = False

        def retain_cancelled_result(result: asyncio.Future[Order]) -> None:
            self._watch_cancelled_placement_result(
                result, inst, signal, prepared_key, submission_trace,
            )

        def mark_dispatch(at_ns: int) -> None:
            if inst.reconciliation_hold:
                if not closing:
                    raise OrderError(RECONCILIATION_ENTRY_PAUSED)
                if close_confirmation is None:
                    raise OrderError("Close must be verified during broker reconciliation")
                revision, checked_at, latest_order = close_confirmation
                if (
                    inst.execution_revision != revision or latest_symbol_order() is not latest_order
                    or at_ns - checked_at > 2_000_000_000
                    or not service.records_reliable()
                    or service.require().order_updates_pending
                    or not self._is_closing_order(inst, signal.symbol, side, quantity)
                ):
                    raise OrderError("Close confirmation changed or expired during reconciliation")
            elif inst.reconciliation_error and not trade_during_reconciliation:
                raise OrderError("Broker reconciliation is pending; strategy orders are paused")
            if (not closing and inst.config.deployment_key in SIDES
                    and not self.opening_options.entry_enabled(inst.config)):
                raise OrderError("The auto option leg was disarmed before dispatch")
            if (not closing and (opening or inst.config.deployment_key == MANUAL_TRADING_KEY
                                 or (service.name == "arrow" and inst.strategy is not None
                                            and inst.strategy.inline_arrow_dispatch))
                    and (self._shutting_down or self.running.get(inst.id) is not inst)):
                raise OrderError("The opening strategy stopped before entry dispatch" if opening
                                 else "The option strategy stopped before entry dispatch")
            if not closing and inst.config.deployment_key == MANUAL_TRADING_KEY:
                if (manual_side := listed_option_side(signal.symbol)) is not None:
                    self._check_manual_option_side(inst, manual_side)
            if not closing and basket_entry is not None:
                if not basket_entry(side, quantity):
                    raise OrderError("The EMA basket stopped or its exposure changed before entry dispatch")
            if reversal_from and inst.position != reversal_from:
                raise OrderError("Position changed before reversal dispatch")
            if reduce_only and not self._is_closing_order(inst, signal.symbol, side, quantity):
                raise OrderError("Position changed before recovery close dispatch")
            if opening and (blocked := self._opening_order_reconciliation_block(inst)):
                raise OrderError(blocked)
            if opening_protection and quantity > self._opening_unreserved_sell_quantity(inst):
                raise OrderError("Available owned quantity changed before protective sell dispatch")
            if opening_exit_release_check is not None and not opening_exit_release_check():
                raise OrderError("Released stop quantity changed before protective sell dispatch")
            if opening and side == Side.BUY and not closing:
                if inst.opening_pending_buy_ids or inst.unknown_submission_ids or inst.opening_reentry is not None:
                    raise OrderError("An opening entry is already being tracked")
                if (not reentry_exit_order_ids
                        and (inst.pending_order_ids or inst.position and not (basket_entry is not None and reversal_from))):
                    raise OrderError("Owned exposure changed before opening entry dispatch")
            if reentry_exit_order_ids:
                if (
                    inst.position + quantity > inst.config.max_position
                    or not self._opening_reentry_exits_match(inst, reentry_exit_order_ids)
                ):
                    raise OrderError("Exposure or the previous sell changed before re-entry dispatch")
                if inst.position:
                    inst.opening_reentry = OpeningOptionReentry(reentry_exit_order_ids, prepared_key[1])
            inst.execution_revision += 1
            trace = inst.execution_trace
            if trace is not None:
                trace.mark("broker_dispatch", at_ns=at_ns)
                if dispatch_target_ms is not None:
                    decision_ns = trace.decision_ns if trace.decision_ns is not None else trace.origin_ns
                    trace.values["signal_to_broker_dispatch_ms"] = round((at_ns - decision_ns) / 1_000_000, 3)
                    trace.values["dispatch_target_ms"] = dispatch_target_ms
                    trace.values["dispatch_target_met"] = (
                        at_ns - trace.origin_ns <= int(dispatch_target_ms * 1_000_000)
                    )
                if quote_observed_ns is not None:
                    trace.values["dispatch_bbo_age_ms"] = round((at_ns - quote_observed_ns) / 1_000_000, 3)

        submission_trace = inst.execution_trace
        decision_ns = submission_trace.decision_ns if submission_trace is not None else None

        def mark_arrow_sdk_start(worker: str, started_ns: int) -> None:
            elapsed_ns = started_ns - (decision_ns if decision_ns is not None else place_started_ns)
            timing = {
                "submission_arrow_worker": worker,
                "submission_arrow_sdk_start_ns": started_ns,
                "submission_signal_to_arrow_sdk_start_ns": elapsed_ns,
                "submission_arrow_sdk_timing_origin": "decision" if decision_ns is not None else "placement",
            }
            signal.timings = dict(signal.timings or {}) | timing
            if submission_trace is not None:
                submission_trace.values.update(timing)
            db.order_timing_log.info(
                "arrow_order_sdk_start account_id=%s client_order_id=%s worker=%s started_ns=%s "
                "elapsed_ns=%s origin=%s",
                inst.account_id, prepared_key[1], worker, started_ns, elapsed_ns,
                timing["submission_arrow_sdk_timing_origin"],
            )

        try:
            order = await service.place_order(
                PlaceOrder(
                    action="place_order", symbol=signal.symbol, side=side, quantity=quantity,
                    order_type=order_type, limit_price=limit_price, trigger_price=trigger_price,
                    product=product,
                ),
                priority=closing or bool(reversal_from),
                on_prepared=remember_prepared,
                submit_before=submit_before,
                dispatch_before_ns=deadline_ns,
                on_dispatch=mark_dispatch if (
                    service.name != "paper" or close_confirmation is not None
                    or opening or reduce_only or trade_during_reconciliation or advance_after_terminal
                    or best_age_ms is not None or dispatch_target_ms is not None
                    or (inst.strategy is not None and inst.strategy.keep_running_on_reconciliation_error)
                ) else None,
                dispatch_first=dispatch_first,
                wait_for_order_record=not opening,
                on_cancelled_result=retain_cancelled_result,
                **({"on_arrow_sdk_start": mark_arrow_sdk_start} if dispatch_first and service.name == "arrow" else {}),
                **({"inline_arrow_dispatch": True} if (
                    dispatch_first and service.name == "arrow"
                    and inst.strategy.inline_arrow_dispatch
                ) else {}),
                **({"early_ack": early_ack} if early_ack is not None else {}),
            )
        except asyncio.CancelledError:
            # BrokerService shields the physical placement so cancellation of a worker/request
            # cannot abandon a half-sent order. Preserve ownership for the result that can still
            # arrive after this caller is gone. Latency-first entries may still be committing
            # their signal row, but their client id and stop snapshot are already bound in memory.
            pending = (
                self._pending_submissions.get(prepared_key)
                if prepared_key is not None else None
            )
            if pending is not None and pending.request.client_order_id:
                pending.submission_unknown = True
                pending.rest_error = "CancelledError: placement caller was cancelled in flight"
                inst.unknown_submission_ids.add(pending.request.client_order_id)
                if pending.trace is not None:
                    pending.trace.values["rest_ack_error"] = pending.rest_error
                    pending.trace.values[
                        "unknown_client_order_id"
                    ] = pending.request.client_order_id
                if pending.latest_order is not None:
                    self._finalize_unknown_submission(inst, pending, pending.latest_order)
                    self._pending_submissions.pop(prepared_key, None)
                elif opening:
                    self._recheck_opening_acknowledgement(service)
            raise
        except OrderError as e:
            pending = (
                self._pending_submissions.get(prepared_key)
                if prepared_key is not None else None
            )
            if (
                dispatch_first
                and pending is not None
                and pending.intent_persistence_task is None
            ):
                # Rate/cutoff/pre-dispatch failure: BrokerService deliberately never started the
                # deferred coroutine. Release its completion gate and remove send-only markers.
                self._release_no_send_submission(
                    inst, pending, signal, prepared_key,
                )
            if prepared_key is not None:
                self._pending_submissions.pop(prepared_key, None)
                if (inst.opening_reentry is not None
                        and inst.opening_reentry.client_order_id == prepared_key[1]
                        and inst.opening_reentry.entry_order_id is None):
                    inst.opening_reentry = None
                recovery = inst.recoverable_strategy_state
                if (
                    recovery is not None
                    and recovery.client_order_id == prepared_key[1]
                ):
                    inst.recoverable_strategy_state = None
            self._mark_execution_stage(inst, "submission_failed")
            if inst.execution_trace is not None:
                signal.timings = dict(signal.timings or {}) | inst.execution_trace.snapshot()
            signal.outcome, signal.message = "rejected", str(e)
            return
        except Exception as e:
            pending = (
                self._pending_submissions.get(prepared_key)
                if prepared_key is not None else None
            )
            if pending is not None and pending.latest_order is not None:
                # The broker socket is stronger evidence than a lost HTTP response.  Continue
                # with the accepted order and never submit it a second time.
                order = pending.latest_order
                reconciled_from_socket = True
                pending.rest_error = f"{type(e).__name__}: {e}"
                if prepared_key is not None:
                    service.confirm_client_order_id(prepared_key[1])
                if inst.execution_trace is not None:
                    inst.execution_trace.values["rest_ack_error"] = pending.rest_error
                    inst.execution_trace.mark(
                        "submission_reconciled",
                        at_ns=order.broker_update_ns,
                        at=order.updated_at,
                    )
            else:
                # The request may have reached FYERS.  Classifying this as a rejection would let
                # the strategy send a reversing duplicate, so retain the client id and let only
                # a matching socket/orderbook update resolve it.
                self._mark_execution_stage(inst, "submission_outcome_unknown")
                if pending is not None and pending.request.client_order_id:
                    pending.submission_unknown = True
                    pending.rest_error = f"{type(e).__name__}: {e}"
                    inst.unknown_submission_ids.add(pending.request.client_order_id)
                    if opening:
                        self._recheck_opening_acknowledgement(service)
                    if pending.trace is not None:
                        pending.trace.values["rest_ack_error"] = pending.rest_error
                        pending.trace.values[
                            "unknown_client_order_id"
                        ] = pending.request.client_order_id
                if inst.execution_trace is not None:
                    signal.timings = dict(signal.timings or {}) | inst.execution_trace.snapshot()
                client_note = (
                    f" (client id {pending.request.client_order_id})" if pending is not None else ""
                )
                signal.outcome = "blocked"
                signal.message = (
                    "Broker acknowledgement was lost; submission is being reconciled without "
                    f"resending{client_note}"
                )
                return

        if prepared_key is not None:
            self._pending_submissions.pop(prepared_key, None)
        if early_ack is not None and early_ack.done() and order is early_ack.result() and order.broker_response_ns is None:
            self._mark_execution_stage(inst, "submission_reconciled", at_ns=order.broker_update_ns, at=order.updated_at)
        elif not reconciled_from_socket and (
            order.broker_response_ns is not None or inst.config.deployment_key != MANUAL_TRADING_KEY
        ):
            self._mark_execution_stage(
                inst,
                "broker_response_received",
                at_ns=order.broker_response_ns,
                at=order.broker_response_at,
            )
        recent = self._recent_orders.get((inst.account_id, order.id))
        if recent is not None and moves_backwards(
            recent.status, recent.filled_quantity, order.status, order.filled_quantity,
        ):
            order = recent
        inst.orders_today += 1
        signal.order_id = order.id
        recovery = inst.recoverable_strategy_state
        if (
            recovery is not None
            and recovery.client_order_id == order.client_order_id
            and recovery.symbol == order.symbol
            and recovery.side == order.side
        ):
            recovery.order_id = order.id
        if inst.execution_trace is not None:
            inst.execution_traces_by_order.setdefault(order.id, inst.execution_trace)
            signal.timings = dict(signal.timings or {}) | inst.execution_trace.snapshot()
        if order.status == OrderStatus.REJECTED:
            if inst.opening_reentry is not None and reentry_exit_order_ids:
                inst.opening_reentry = None
            signal.outcome, signal.message = "rejected", order.reason
            if inst.recoverable_strategy_state is recovery:
                inst.recoverable_strategy_state = None
            return
        signal.outcome = "placed"
        self._order_owner[(inst.account_id, order.id)] = inst.id
        self._order_instances[(inst.account_id, order.id)] = inst
        self._order_symbols[(inst.account_id, order.id)] = order.symbol
        self._order_closing[(inst.account_id, order.id)] = closing
        if broker_stop is not None:
            # Keep ownership even when the first acknowledgement contains a fill.
            inst.broker_stop_limits[order.id] = limit_price
        if order.status not in TERMINAL:
            inst.pending_order_ids.add(order.id)
            if order_type == OrderType.LIMIT:
                self._start_chase(
                    inst, order.id, signal.symbol, side, limit_price, closing,
                    option_price_guard,
                )
        # Apply what we know now, plus any update that raced ahead of place_order returning.
        self._apply_order(inst, order)
        if early := self._recent_orders.get((inst.account_id, order.id)):
            self._apply_order(inst, early)

    async def _chase(self, inst: RunningInstance, order_id: str, symbol: str, side: Side,
                     first_limit: float, closing: bool,
                     option_price_guard: float | None = None) -> None:
        """Keep an unfilled option order where it can fill. Entries and protective exits check
        a fresh book immediately and then at their configured short intervals.
        If the best ask (buying) or bid (selling) + buffer has moved past the limit, move the
        limit there. An exit (`closing`) is chased until it fills. An entry is cancelled, and the trade
        skipped, after option_entry_max_reprices checks or rather than go more than
        option_entry_max_chase_pct past `first_limit`. While it's open the instance can't place
        another order. Ends when the order is done or the instance stops."""
        cfg = self.settings
        trade_during_reconciliation = inst.strategy is not None and inst.strategy.trade_during_reconciliation
        opening_close = closing and self._opening_leg(inst, symbol)
        exit_buffer_pct = cfg.opening_option_exit_limit_buffer_pct if opening_close else cfg.option_exit_limit_buffer_pct
        manual_exit_buffer = (
            cfg.manual_option_exit_limit_buffer_pct
            if closing and inst.config.deployment_key == MANUAL_TRADING_KEY else None
        )

        def repricing_paused() -> bool:
            return self.running.get(inst.id) is inst and (
                inst.reconciliation_hold or bool(inst.reconciliation_error and not trade_during_reconciliation)
            )

        def before_modify() -> None:
            if repricing_paused():
                raise OrderError("Order repricing is paused during broker reconciliation")
            if opening_close:
                if order_id not in inst.pending_order_ids:
                    raise OrderError("Exit became terminal before repricing")
                if blocked := self._opening_order_reconciliation_block(inst):
                    raise OrderError(blocked)

        tick_kwargs = _option_tick_kwargs(inst, symbol)
        sign = 1 if side == Side.BUY else -1  # "further" = higher to buy, lower to sell
        cap = first_limit * (1 + sign * cfg.option_entry_max_chase_pct / 100)
        if option_price_guard is not None and not closing:
            guard = option_guard_price(option_price_guard, side, **tick_kwargs)
            cap = min(cap, guard) if side == Side.BUY else max(cap, guard)
        interval = (
            cfg.option_exit_reprice_interval if closing else cfg.option_reprice_interval
        )
        limit, checks = first_limit, 0
        # Let a manual at-ask limit reach the exchange before the first unfilled check.
        next_check_delay = interval if not closing and inst.config.deployment_key == MANUAL_TRADING_KEY else 0.0
        modify_failure_delay = interval
        last_failure_resync = float("-inf")
        while True:
            if next_check_delay:
                await asyncio.sleep(next_check_delay)
            next_check_delay = interval
            if order_id not in inst.pending_order_ids:
                return  # filled, cancelled or rejected
            if opening_close and self._opening_order_reconciliation_block(inst):
                continue
            if self.running.get(inst.id) is not inst and not closing:
                # A late entry acknowledgement after manual stop must not leave a fresh exposure
                # resting unmanaged. Protective exits, however, continue until they get flat.
                if await self._cancel_unfilled(
                    inst, order_id, "strategy stopped before entry order became terminal",
                ):
                    return
                continue
            if repricing_paused():
                continue
            if not closing and inst.strategy and (
                inst.strategy.best_option_quote_age_ms is not None
                or inst.strategy.cancel_unfilled_option_entries
            ):
                # Leave the original price protection intact if the top of book moved.
                reason = ("best-BBO entry did not fill" if inst.strategy.best_option_quote_age_ms is not None
                          else "initial option entry did not fill")
                if await self._cancel_unfilled(inst, order_id, reason):
                    return
                continue
            service = self.service(inst.account_id)
            if service is None or not service.connected:
                continue
            checks += 1
            try:
                buffer_pct = exit_buffer_pct if closing else cfg.option_limit_buffer_pct
                priced = await self._option_price(
                    inst.account_id, symbol, side, buffer_pct=buffer_pct,
                    use_cache=True, prefer_depth=True, closing=closing,
                    fixed_buffer_pct=manual_exit_buffer,
                    **tick_kwargs,
                )
                if repricing_paused():
                    continue
                target = priced.limit_price if priced else None
                if not closing:
                    if target is not None and option_price_guard is not None:
                        target = (min(target, guard) if side == Side.BUY
                                  else max(target, guard))
                    if checks > cfg.option_entry_max_reprices:
                        if await self._cancel_unfilled(
                            inst, order_id, f"entry unfilled after {checks - 1} checks",
                        ):
                            return
                        continue
                    if target is not None and sign * (target - cap) > 0:
                        if await self._cancel_unfilled(
                            inst, order_id, f"entry would chase to {target:.2f}, past {cap:.2f} "
                                            f"({cfg.option_entry_max_chase_pct:g}% from {first_limit:.2f})",
                        ):
                            return
                        continue
                if target is None or sign * (target - limit) <= 0:
                    continue  # still priced to fill (or nothing to price from): give it time
                trace = inst.execution_traces_by_order.get(order_id)
                reprice_started_ns = monotonic_ns()
                reprice_event = {
                    "requested_at": utcnow().isoformat(),
                    "old_limit": limit,
                    "new_limit": target,
                    "source": priced.source,
                    "buffer_pct": round(priced.buffer_pct, 4),
                }
                if priced.bid is not None:
                    reprice_event["bid"] = priced.bid
                if priced.ask is not None:
                    reprice_event["ask"] = priced.ask
                if priced.age_ms is not None:
                    reprice_event["bbo_age_ms"] = round(priced.age_ms, 3)
                try:
                    order = await service.modify_order(
                        order_id, target, priority=closing, wait_for_order_record=not self._opening_leg(inst, symbol),
                        on_dispatch=before_modify,
                    )
                except Exception as e:  # e.g. the broker's limit on modifications per order
                    if trace is not None:
                        reprice_event["response_ms"] = round(
                            (monotonic_ns() - reprice_started_ns) / 1_000_000, 3,
                        )
                        reprice_event["error"] = f"{type(e).__name__}: {e}"
                        trace.add_reprice(reprice_event)
                    # A fill can win the race while the modify request is in flight. Pull the
                    # terminal broker state before taking any further action.
                    # A rejected modify action does not prove the original order is still open:
                    # it may already have filled/cancelled while its socket event was missed.
                    # Reconcile immediately on the first failure, then at most every two seconds
                    # so deterministic rejections cannot double the API hammer.
                    now = monotonic()
                    if repricing_paused():
                        continue
                    if opening_close and self._opening_order_reconciliation_block(inst):
                        continue  # Placement and modification share the same reconciliation hold.
                    if (opening_close or not trade_during_reconciliation) and now - last_failure_resync >= 2.0:
                        if opening_close:
                            try:
                                async with asyncio.timeout(2):
                                    await service.resync(recovery_priority=True)
                            except TimeoutError:
                                pass  # The working order stays covered while its status is unknown.
                        else:
                            await service.resync()
                        last_failure_resync = now
                    authoritative = self._recent_orders.get((inst.account_id, order_id))
                    if authoritative is not None and authoritative.limit_price is not None:
                        # The broker may have applied the modification even though its HTTP reply
                        # was lost. Continue from broker truth so a SELL exit is never moved back
                        # up to the older, less-marketable price on the next check.
                        limit = float(authoritative.limit_price)
                        reprice_event["reconciled_limit"] = limit
                    if order_id not in inst.pending_order_ids:
                        # _apply_order deliberately defers persistence for terminal updates that
                        # arrive inside this chase. Attach the failed reprice first, then persist.
                        self._persist_fill_timing(inst, order_id)
                        return
                    if closing:
                        if (opening_close and isinstance(e, OrderError)
                                and str(e).strip().rstrip(".").casefold() in (
                                    "maximum allowed order modifications exceeded",
                                    "order modification limit reached",
                                    "order modification limit exceeded",
                                    "maximum number of modifications per order exceeded",
                                )
                                and await self._cancel_unmodifiable_opening_exit(inst, order_id, service)):
                            self._persist_fill_timing(inst, order_id)
                            return
                        # Never cancel the only protective exit because one modify timed out or
                        # was rate-limited. It remains live at its previous price. Back off
                        # repeated failures so one permanently rejected modify cannot consume
                        # FYERS' order quota and starve other emergency exits.
                        next_check_delay = modify_failure_delay
                        modify_failure_delay = min(
                            max(modify_failure_delay * 2, interval), 2.0,
                        )
                        log.warning(
                            "Strategy %s: protective exit %s reprice failed; keeping it open "
                            "and retrying in %.2fs",
                            inst.id,
                            order_id,
                            next_check_delay,
                        )
                        continue
                    if await self._cancel_unfilled(
                        inst, order_id, f"could not reprice ({e})",
                    ):
                        return
                    continue
                if trace is not None:
                    reprice_event["response_ms"] = round(
                        (monotonic_ns() - reprice_started_ns) / 1_000_000, 3,
                    )
                    reprice_event["status"] = order.status.value
                    trace.add_reprice(reprice_event)
                log.info("Strategy %s: repriced %s order %s from %.2f to %.2f (%s)", inst.id,
                         "exit" if closing else "entry", order_id, limit, target, priced.basis)
                limit = target
                modify_failure_delay = interval
                self._apply_order(inst, order)  # it may have filled straight away
            except Exception:
                log.exception("Strategy %s: repricing order %s failed; trying again", inst.id, order_id)

    async def _cancel_unmodifiable_opening_exit(
        self, inst: RunningInstance, order_id: str, service: BrokerService,
    ) -> bool:
        """Give the latched exit back to its worker after an exact permanent modify refusal."""
        def can_replace() -> bool:
            return (self.running.get(inst.id) is inst and inst.strategy.opening_fallback_exit_reason is not None
                    and not inst.unknown_submission_ids and not self._opening_order_reconciliation_block(inst)
                    and self._order_instances.get((inst.account_id, order_id)) is inst
                    and order_id in inst.pending_order_ids and inst.position > 0)

        if not can_replace():
            return False
        max_age = self.settings.option_exit_stream_bbo_max_age
        try:
            async with asyncio.timeout(max_age):
                orders = await service.recovery_orderbook()
        except (TimeoutError, ConnectionError, OrderError):
            return False
        current = next((order for order in orders if order.id == order_id), None)
        if current is None or current.symbol != inst.symbol or current.side != Side.SELL:
            return False
        if current.status in TERMINAL:
            await self.on_order(inst.account_id, current)
            return order_id not in inst.pending_order_ids
        if (current.order_type != OrderType.LIMIT or not current.limit_price
                or not 0 < current.quantity - current.filled_quantity <= inst.position):
            return False
        ctx = inst.strategy.ctx
        overlap = inst.opening_reentry
        intent = ctx.opening_exit_intent or {}
        replacing_overlap = overlap is not None and (
            order_id not in overlap.exit_order_ids or intent.get("reentry_client_order_id") == overlap.client_order_id
        )
        reason = inst.strategy.opening_fallback_exit_reason
        if not reason or not await ctx._prepare_opening_exit_replacement(
            reason, overlap=replacing_overlap, below_limit=current.limit_price,
        ) or not can_replace():
            return False
        return await self._cancel_unfilled(inst, order_id, "protective exit reached order modification limit",
                                           require_opening_exit_clear=True)

    async def _cancel_unfilled(self, inst: RunningInstance, order_id: str, why: str, *,
                              require_opening_exit_clear: bool = False) -> bool:
        """Cancel an order the instance gave up on; return whether it is now terminal."""
        if order_id not in inst.pending_order_ids:
            return True

        def before_cancel() -> None:
            if (inst.reconciliation_hold and self.running.get(inst.id) is inst
                    and self._order_closing.get((inst.account_id, order_id)) is True):
                raise OrderError("Protective orders stay in place during broker reconciliation")
            if require_opening_exit_clear and (blocked := self._opening_order_reconciliation_block(inst)):
                raise OrderError(blocked)

        try:
            symbol = self._order_symbols.get((inst.account_id, order_id), inst.symbol)
            order = await self.service(inst.account_id).cancel_order(
                order_id, wait_for_order_record=not self._opening_leg(inst, symbol),
                on_dispatch=before_cancel,
            )
        except Exception as e:  # e.g. it filled just now: its update clears pending_order_id
            update = self._recent_orders.get((inst.account_id, order_id))
            if update is not None:
                self._apply_order(inst, update)
            if order_id not in inst.pending_order_ids:
                log.info(
                    "Strategy %s: order %s became terminal while cancellation was in flight",
                    inst.id,
                    order_id,
                )
                return True
            log.info("Strategy %s: could not cancel order %s (%s): %s", inst.id, order_id, why, e)
            return False
        log.warning("Strategy %s: cancelled order %s: %s", inst.id, order_id, why)
        self._apply_order(inst, order)
        return order_id not in inst.pending_order_ids

    async def _resume_pending_option_chase(self, inst: RunningInstance) -> None:
        """A deployment restart must not leave an open option limit order unmanaged."""
        if not inst.pending_order_ids or inst.strategy.manages_limit_orders:
            return
        async with db.session() as s:
            rows = list(await s.scalars(select(OrderRecord).where(
                OrderRecord.account_id == inst.account_id,
                OrderRecord.id.in_(inst.pending_order_ids),
            )))
        for row in rows:
            if (row.id in inst.broker_stop_limits or row.id in inst.legacy_opening_stop_exit_ids
                    or row.order_type != OrderType.LIMIT.value
                    or not OPTION_SYMBOL.search(row.symbol) or row.limit_price is None):
                continue
            side = Side(row.side)
            remaining = row.quantity - (row.filled_quantity or 0)
            closing = self._is_closing_order(inst, row.symbol, side, remaining)
            self._order_closing[(inst.account_id, row.id)] = closing
            if not closing and not inst.strategy.resume_pending_option_entries:
                log.warning(
                    "Strategy %s: pending option entry %s left to startup containment",
                    inst.id,
                    row.id,
                )
                continue
            self._start_chase(
                inst, row.id, row.symbol, side, float(row.limit_price), closing,
            )
            log.info("Strategy %s: resumed repricing pending option order %s", inst.id, row.id)

    # ---------- persistence ----------

    async def _persist_submission_intent(
        self,
        signal: StrategySignal,
        client_order_id: str,
        trace: ExecutionTrace | None,
        *,
        closing: bool | None = None,
        account_id: int,
        after_dispatch: bool = False,
        unbound_client_order_ids: tuple[str, ...] = (),
    ) -> None:
        """Insert an immutable blocked intent without mutating the live signal outcome.

        A write can race its own fill and other orders on the same symbol. Use one snapshot for
        the account position and strategy fill marker, subtracting only pending fills that the
        marker does not already include.
        """
        intent_timings = dict(signal.timings or {})
        if trace is not None:
            intent_timings.update(trace.snapshot())
        intent_timings["unknown_client_order_id"] = client_order_id
        intent_timings.setdefault("submission_intent_at", utcnow().isoformat())
        if closing is not None:
            intent_timings["submission_closing"] = closing
        if after_dispatch:
            intent_timings["submission_dispatch_first"] = True
            intent_timings["submission_baseline_rebased_after_dispatch"] = True

        signal_at = signal.at or utcnow()
        signal.at = signal_at
        if after_dispatch:
            # A connection can report an ambiguous COMMIT failure even though PostgreSQL made
            # the row durable. Dispatch-first retries are therefore idempotent by the exact
            # generated client id instead of blindly inserting a second ownership root.
            async with db.session() as lookup:
                existing = (await lookup.execute(
                    select(
                        StrategySignal.id,
                        StrategySignal.symbol,
                        StrategySignal.side,
                        StrategySignal.quantity,
                        StrategySignal.timings,
                    )
                    .where(
                        StrategySignal.instance_id == signal.instance_id,
                        StrategySignal.timings[
                            "unknown_client_order_id"
                        ].as_string() == client_order_id,
                    )
                    .order_by(StrategySignal.id.desc())
                    .limit(1)
                )).first()
            if existing is not None:
                existing_id, symbol, side, quantity, existing_timings = existing
                if (
                    symbol != signal.symbol
                    or side != signal.side
                    or quantity != signal.quantity
                ):
                    raise RuntimeError(
                        f"Client order id {client_order_id} is bound to a different signal"
                    )
                durable_timings = {
                    key: value for key, value in (existing_timings or {}).items()
                    if (
                        key.startswith("submission_")
                        or key.startswith("containment_")
                        or key == "unknown_client_order_id"
                    )
                }
                if trace is not None:
                    trace.values.update(durable_timings)
                signal.id = existing_id
                signal.timings = dict(signal.timings or {}) | durable_timings
                return

        async with db.session() as s, s.begin():
            if "submission_account_position_before" not in intent_timings:
                signed_position = (
                    select(case(
                        (TradePosition.direction == "LONG", TradePosition.quantity),
                        else_=-TradePosition.quantity,
                    ))
                    .where(
                        TradePosition.account_id == account_id,
                        TradePosition.symbol == signal.symbol,
                        TradePosition.status == "OPEN",
                    )
                    .scalar_subquery()
                )
                signed_strategy_fills = (
                    select(func.coalesce(func.sum(case(
                        (Fill.side == Side.BUY.value, Fill.quantity),
                        else_=-Fill.quantity,
                    )), 0))
                    .select_from(Fill)
                    .join(StrategySignal, StrategySignal.order_id == Fill.order_id)
                    .join(
                        StrategyInstance,
                        StrategyInstance.id == StrategySignal.instance_id,
                    )
                    .where(
                        Fill.account_id == account_id,
                        StrategyInstance.account_id == account_id,
                        Fill.symbol == signal.symbol,
                    )
                    .scalar_subquery()
                )
                linked = select(StrategySignal.id).join(
                    StrategyInstance, StrategyInstance.id == StrategySignal.instance_id,
                ).where(
                    StrategyInstance.account_id == account_id,
                    StrategySignal.order_id == Fill.order_id,
                ).correlate(Fill).exists()
                rebase = after_dispatch or bool(unbound_client_order_ids)
                while True:
                    # A later same-symbol order can dispatch while the query yields. Repeat if
                    # the unlinked set changed, so every fill visible to the account-position
                    # snapshot is either subtracted here or already linked in the fill marker.
                    active_ids = tuple(self._unbound_submission_ids.get((account_id, signal.symbol), {}))
                    snapshot_ids = active_ids or unbound_client_order_ids or (client_order_id,)
                    this_submission_fills = (
                        select(func.coalesce(func.sum(case(
                            (Fill.side == Side.BUY.value, Fill.quantity),
                            else_=-Fill.quantity,
                        )), 0))
                        .select_from(Fill)
                        .join(
                            OrderRecord,
                            (OrderRecord.account_id == Fill.account_id)
                            & (OrderRecord.id == Fill.order_id),
                        )
                        .where(
                            Fill.account_id == account_id,
                            Fill.symbol == signal.symbol,
                            OrderRecord.client_order_id.in_(snapshot_ids),
                            ~linked,
                        )
                        .scalar_subquery()
                        if rebase else literal(0)
                    )
                    baseline, fill_marker, submission_fills = (await s.execute(select(
                        func.coalesce(signed_position, 0),
                        signed_strategy_fills,
                        this_submission_fills,
                    ))).one()
                    if not rebase or active_ids == tuple(
                        self._unbound_submission_ids.get(
                            (account_id, signal.symbol), {}
                        )
                    ):
                        break
                if rebase:
                    baseline = int(baseline) - int(submission_fills)
                intent_timings["submission_account_position_before"] = int(baseline)
                intent_timings[
                    "submission_strategy_signed_fills_before"
                ] = int(fill_marker)

            durable_timings = {
                key: value for key, value in intent_timings.items()
                if (
                    key.startswith("submission_")
                    or key.startswith("containment_")
                    or key == "unknown_client_order_id"
                )
            }
            if trace is not None:
                # Fill/open timing can be added concurrently. Merge only durable ownership fields
                # into the live trace; never replace its newer execution timestamps.
                trace.values.update(durable_timings)
            intent = StrategySignal(
                instance_id=signal.instance_id,
                at=signal_at,
                symbol=signal.symbol,
                side=signal.side,
                quantity=signal.quantity,
                price=signal.price,
                reason=signal.reason,
                outcome="blocked",
                message="Order submission prepared; broker outcome pending",
                broker=signal.broker,
                timings=intent_timings,
            )
            s.add(intent)
            async with db.observe_order_writes(
                account_id, "intent", enabled=signal.broker == "arrow",
                client_order_id=client_order_id,
            ):
                await s.flush()
            intent_id = intent.id

        # Only identity and merge-only recovery fields cross back to the live object. Outcome,
        # message and order id are owned by the broker path and cannot be clobbered by this task.
        signal.id = intent_id
        signal.timings = dict(signal.timings or {}) | durable_timings

    async def sync_execution(self, inst: RunningInstance) -> bool:
        service = self.service(inst.account_id)
        if service is None or not service.connected:
            return False
        async with inst.lock:
            await service.resync()
            if not service.connected or service.last_resync_error or not service.records_reliable():
                return False
            if inst.unknown_submission_ids:
                return False
            if service.name != "paper":
                try:
                    external_longs = await self._reconcile_broker_state(inst.config, service, running=inst)
                    self._external_nifty_longs[inst.id] = external_longs
                except (StrategyError, SQLAlchemyError) as exc:
                    log.warning("Strategy %s: execution recovery waiting for sync: %s", inst.id, exc)
                    return False
            return (
                service.connected and not inst.unknown_submission_ids and service.records_reliable()
            )

    async def _reconcile_broker_state(
        self, config: StrategyInstance, service: BrokerService,
        snapshot: tuple[list, list] | list | None = None,
        *, running: RunningInstance | None = None,
        exit_recovery_symbols: Set[str] = frozenset(),
        close_symbol: str | None = None,
    ) -> dict[str, int]:
        """Require recorded strategy execution state to match live broker truth.

        Positions are account-level at a broker, so expected quantities include every strategy
        instance on the account, including stopped instances that still own an open position.
        Open-order comparison is scoped to this instance's recorded order ids.
        Opted-in deployments also return the broker's separate external NIFTY longs.
        """
        broker = service.require()
        if snapshot is None:
            try:
                positions, orders = await asyncio.gather(broker.get_positions(), broker.get_orders())
            except Exception as exc:
                raise BrokerUnavailable(f"Could not read broker positions/orders: {exc}") from exc
        else:
            positions, orders = snapshot

        async with db.session() as s:
            rows = (await s.execute(
                select(
                    StrategySignal.instance_id, StrategySignal.symbol, OrderRecord.id,
                    OrderRecord.side, OrderRecord.filled_quantity, OrderRecord.status,
                    StrategyInstance.deployment_key,
                )
                .join(StrategyInstance, StrategyInstance.id == StrategySignal.instance_id)
                .join(OrderRecord, (StrategySignal.order_id == OrderRecord.id)
                      & (OrderRecord.account_id == StrategyInstance.account_id))
                .where(StrategyInstance.account_id == config.account_id,
                       StrategySignal.outcome == "placed")
            )).all()

        expected: dict[str, int] = {}
        all_owned_ids: set[str] = set()
        owned_ids: set[str] = set()
        recorded_open: set[str] = set()
        instance_symbols: set[str] = set()
        instance_history_symbols: set[str] = set()
        positions_by_owner: dict[int, dict[str, int]] = {}
        owned_open_symbols: set[str] = set()
        opening_positions: dict[int, int] = {}
        opening_ledger_fills: dict[str, int] = {}
        opening_sell_ids: set[str] = set()
        terminal = {status.value for status in TERMINAL}
        for owner, symbol, order_id, side, filled, order_status, deployment_key in rows:
            all_owned_ids.add(order_id)
            quantity = filled or 0
            delta = quantity if side == Side.BUY.value else -quantity
            expected[symbol] = expected.get(symbol, 0) + delta
            owner_positions = positions_by_owner.setdefault(owner, {})
            owner_positions[symbol] = owner_positions.get(symbol, 0) + delta
            if deployment_key in SIDES and symbol == config.symbol:
                opening_positions[owner] = opening_positions.get(owner, 0) + delta
                opening_ledger_fills[order_id] = quantity
                if side == Side.SELL.value and order_status not in terminal:
                    opening_sell_ids.add(order_id)
            if order_status not in terminal:
                owned_open_symbols.add(symbol)
            if owner == config.id:
                instance_history_symbols.add(symbol)
                owned_ids.add(order_id)
                if order_status not in terminal:
                    instance_symbols.add(symbol)
                    recorded_open.add(order_id)
        instance_symbols.update(
            symbol for symbol, quantity in positions_by_owner.get(config.id, {}).items() if quantity
        )

        if close_symbol is not None:
            key = (config.account_id, close_symbol)
            owned = positions_by_owner.get(config.id, {}).get(close_symbol, 0)
            if (
                running is None or not owned or running.positions.get(close_symbol) != owned
                or any(owner != config.id and quantities.get(close_symbol)
                       for owner, quantities in positions_by_owner.items())
                or sum(p.quantity for p in positions if p.symbol == close_symbol) != owned
                or close_symbol in owned_open_symbols
                or any(account == config.account_id and symbol == close_symbol
                       for (account, _), symbol in self._order_symbols.items())
                or any(o.symbol == close_symbol and o.status not in TERMINAL for o in orders)
                or any(account == config.account_id and pending.symbol == close_symbol
                       for (account, _), pending in self._pending_submissions.items())
                or any(key in reservations for reservations in (
                    self._durable_unknown_symbols, self._unbound_submission_ids,
                    self._manual_reconciliation_symbols, self._recovery_submission_symbols,
                ))
            ):
                raise BrokerStateMismatch(f"Ownership or open orders for {close_symbol} are unresolved")
            return {}

        # Direct-instrument strategies trade their configured symbol. Option-executing and
        # option-hedged strategies may select contracts dynamically, so reconcile every option
        # on the account: an unrecorded CE/PE may be an order accepted just before a crash. Use
        # the deployment's explicit capability rather than its display/persistence name; names
        # can change while the safety requirement cannot.
        deployment = self.deployments.get(config.deployment_key)
        strategy = deployment.strategy if deployment else Strategy
        options_strategy = strategy.reconciles_all_options(config.symbol)
        # Open orders and unsettled exposure on earlier contracts are already in scope.
        # Include fully settled contracts only when the deployment tracks historical symbols.
        if options_strategy or (
            not strategy.reconcile_option_positions and strategy.reconcile_closed_contract_history
        ):
            instance_symbols.update(instance_history_symbols)
        if options_strategy:
            instance_symbols.update(symbol for symbol in expected if OPTION_SYMBOL.search(symbol))
            instance_symbols.update(
                position.symbol for position in positions if OPTION_SYMBOL.search(position.symbol)
            )
        else:
            instance_symbols.add(config.symbol)
            expected.setdefault(config.symbol, 0)

        actual: dict[str, int] = {}
        for position in positions:
            actual[position.symbol] = actual.get(position.symbol, 0) + position.quantity
        reconcile_opening_margin = (
            config.deployment_key in SIDES and getattr(broker, "reports_position_products", False) is True
        )
        if reconcile_opening_margin:
            if broker.order_updates_pending or self._opening_signal_records.get((config.account_id, config.symbol)):
                raise BrokerUnavailable("Opening-reference order updates are still reaching the ledger")
            # A broker fill can be known to the running leg before the asynchronous ledger
            # write. Reserve against the known fills of active owners and the durable positions
            # of stopped owners. The audit's revision check discards overlapping updates.
            if running is not None:
                for peer in self.running.values():
                    if peer.account_id == config.account_id and self._opening_leg(peer, config.symbol):
                        opening_positions[peer.id] = peer.position
            opening_quantity = sum(opening_positions.values())
            margin = self._opening_margin_quantity(positions, config.symbol)
            if margin != opening_quantity:
                open_sell_ids = {
                    order.id for order in orders
                    if order.id in opening_sell_ids and order.status not in TERMINAL
                    and order.symbol == config.symbol and order.side == Side.SELL
                    and order.product in (None, Product.DELIVERY)
                }
                raise OpeningPositionMismatch(
                    config.symbol, opening_quantity, margin, open_sell_ids, opening_ledger_fills, orders,
                )
            # The opening pair owns the MARGIN bucket. An intraday position in the same
            # contract neither covers its exits nor makes its own MARGIN exposure mismatched.
            actual[config.symbol] = expected.get(config.symbol, 0)
        external_longs: dict[str, int] = {}
        external_orders: set[str] = set()
        if options_strategy and strategy.reconcile_external_nifty_longs:
            claimed_symbols = owned_open_symbols | {
                symbol for owner_positions in positions_by_owner.values()
                for symbol, quantity in owner_positions.items() if quantity
            }
            claimed_symbols.update(
                o.symbol for o in orders if o.id in all_owned_ids and o.status not in TERMINAL
            )
            claimed_symbols.update(
                pending.symbol for (account_id, _), pending in self._pending_submissions.items()
                if account_id == config.account_id
            )
            claimed_symbols.update(
                symbol for (account_id, _), symbol in self._order_symbols.items()
                if account_id == config.account_id
            )

            def can_reconcile_external(symbol: str) -> bool:
                # Brokers and the manual order API can tag manual orders too. Ownership
                # comes from the strategy ledger or a pending strategy submission.
                key = (config.account_id, symbol)
                return bool(
                    NIFTY_OPTION_SYMBOL.fullmatch(symbol)
                    and symbol not in claimed_symbols
                    and key not in self._durable_unknown_symbols
                    and key not in self._unbound_submission_ids
                    and key not in self._manual_reconciliation_symbols
                    and key not in self._recovery_submission_symbols
                )

            external_longs = {
                symbol: quantity for symbol, quantity in actual.items()
                if quantity > 0 and can_reconcile_external(symbol)
            }
            external_open = [
                o for o in orders
                if o.id not in all_owned_ids and o.status not in TERMINAL
                and can_reconcile_external(o.symbol)
            ]
            external_sells: dict[str, int] = {}
            for order in external_open:
                if order.side == Side.SELL:
                    external_sells[order.symbol] = (
                        external_sells.get(order.symbol, 0) + order.quantity - order.filled_quantity
                    )
            external_orders = {
                o.id for o in external_open
                if (
                    o.side == Side.BUY and actual.get(o.symbol, 0) >= 0
                    or o.side == Side.SELL and external_sells[o.symbol] <= external_longs.get(o.symbol, 0)
                )
            }
        position_mismatches = {
            symbol: expected.get(symbol, 0) for symbol in sorted(instance_symbols)
            if symbol not in external_longs and expected.get(symbol, 0) != actual.get(symbol, 0)
        }
        mismatches = [
            f"{symbol}: database {quantity}, broker {actual.get(symbol, 0)}"
            for symbol, quantity in position_mismatches.items()
        ]
        broker_open = {
            order.id for order in orders
            if order.id in owned_ids and order.status not in TERMINAL
        }
        if broker_open != recorded_open:
            mismatches.append(
                f"open orders: database {sorted(recorded_open)}, broker {sorted(broker_open)}"
            )
        if running is not None and (
            running.positions != {
                symbol: qty for symbol, qty in positions_by_owner.get(config.id, {}).items() if qty
            }
            or running.pending_order_ids != recorded_open
        ):
            mismatches.append("running positions or orders differ from the synchronized ledger")
        unmatched_open = sorted(
            order.id for order in orders
            if order.status not in TERMINAL
            and (order.symbol in instance_symbols or
                 (options_strategy and OPTION_SYMBOL.search(order.symbol)))
            and order.id not in all_owned_ids
            and order.id not in external_orders
            # A confirmed INTRADAY order cannot change the opening leg's MARGIN bucket.
            and not (reconcile_opening_margin and order.symbol == config.symbol
                     and order.product == Product.INTRADAY)
        )
        if unmatched_open:
            mismatches.append(f"unmatched broker open orders: {unmatched_open}")
        if mismatches:
            message = "Broker state mismatch (" + "; ".join(mismatches) + ")"
            if len(mismatches) == len(position_mismatches):
                recoverable = self._flat_exit_quantities(
                    config, position_mismatches, {p.symbol for p in positions if p.quantity},
                    positions_by_owner, owned_open_symbols, orders,
                )
                if recoverable is not None:
                    if (
                        recoverable and recoverable.keys() <= exit_recovery_symbols
                        and service.records_reliable() and service.connected
                    ):
                        recovered_orders = await attribute_broker_exits(config, recoverable, orders)
                        if recovered_orders:
                            if running is not None:
                                for order in recovered_orders:
                                    self._apply_order(running, order)
                                running.strategy.ctx.broker_exit_reconciled = True
                            return await self._reconcile_broker_state(
                                config, service, (positions, orders), running=running,
                            )
                    raise BrokerExitPending(message, recoverable)
            raise BrokerStateMismatch(message)
        return external_longs

    async def _confirm_held_close(
        self, inst: RunningInstance, service: BrokerService, snapshot: list,
        symbol: str, product: Product | None,
    ) -> Product:
        positions, _ = snapshot
        matches = [position for position in positions if position.symbol == symbol and position.quantity]
        if (len(matches) != 1 or matches[0].product is None
                or (product is not None and product != matches[0].product)):
            raise BrokerStateMismatch(f"Broker position product for {symbol} could not be verified")
        await self._reconcile_broker_state(inst.config, service, snapshot, running=inst, close_symbol=symbol)
        return matches[0].product

    def _flat_exit_quantities(
        self, config: StrategyInstance, mismatches: dict[str, int], nonflat_symbols: set[str],
        positions_by_owner: dict[int, dict[str, int]], owned_open_symbols: set[str],
        orders: list[Order],
    ) -> dict[str, int] | None:
        open_symbols = owned_open_symbols | {o.symbol for o in orders if o.status not in TERMINAL}
        open_symbols.update(
            pending.symbol for (account_id, _), pending in self._pending_submissions.items()
            if account_id == config.account_id
        )
        reservations = (
            self._durable_unknown_symbols, self._unbound_submission_ids,
            self._manual_reconciliation_symbols, self._recovery_submission_symbols,
        )
        recoverable = {}
        for symbol, quantity in mismatches.items():
            owners = {
                owner: positions[symbol] for owner, positions in positions_by_owner.items()
                if positions.get(symbol)
            }
            if (
                symbol in nonflat_symbols or symbol in open_symbols or len(owners) != 1
                or any((config.account_id, symbol) in reserved for reserved in reservations)
            ):
                return None
            if config.id in owners:
                recoverable[symbol] = quantity
        return recoverable

    async def _latest_fill_was_reconciled_exit(self, instance_id: int) -> bool:
        async with db.session() as s:
            source = await s.scalar(
                select(StrategySignal.timings["source"].as_string())
                .where(StrategySignal.instance_id == instance_id, StrategySignal.outcome == "placed",
                       StrategySignal.at >= _start_of_today_utc())
                .order_by(StrategySignal.id.desc()).limit(1)
            )
        return source == EXIT_RECONCILIATION_SOURCE

    async def save_strategy_state(self, inst: RunningInstance, state: dict) -> None:
        """Atomically replace an instance's durable checkpoint and its in-memory copy."""
        checkpoint = dict(state)
        if checkpoint == inst.strategy_state:
            return
        async with db.session() as s, s.begin():
            updated = await s.scalar(
                update(StrategyInstance)
                .where(StrategyInstance.id == inst.id)
                .values(strategy_state=checkpoint)
                .returning(StrategyInstance.id)
            )
            if updated is None:
                raise StrategyError(f"No strategy instance {inst.id}")
        inst.strategy_state = checkpoint
        inst.config.strategy_state = checkpoint

    def checkpoint_in_background(
        self, inst: RunningInstance, state: dict, *, merge: bool = False, publish: bool = True,
    ) -> asyncio.Task[bool]:
        previous = self._strategy_checkpoints.get(inst.id)

        async def save() -> bool:
            if previous is not None:
                await previous
            try:
                await self.save_strategy_state(inst, inst.strategy_state | state if merge else state)
            except Exception:
                log.exception("Could not save strategy %s checkpoint", inst.id)
                return False
            if publish:
                try:
                    await self.accounts.publish(inst.account_id, {
                        "type": "strategy_opening_reference", "instance_id": inst.id,
                    })
                except Exception:
                    log.exception("Could not publish strategy %s checkpoint", inst.id)
            return True

        task = self._strategy_checkpoints[inst.id] = asyncio.create_task(save())

        def done(completed: asyncio.Task) -> None:
            if self._strategy_checkpoints.get(inst.id) is completed:
                del self._strategy_checkpoints[inst.id]

        task.add_done_callback(done)
        return task

    def _schedule_signal_record(
        self,
        signal: StrategySignal,
        account_id: int,
        intent_persisted: asyncio.Future[None] | None,
        durability_complete: asyncio.Future[None] | None,
        durability_key: tuple[int, str],
    ) -> asyncio.Task[None]:
        """Record a decision without blocking its strategy worker."""

        async def persist() -> None:
            if intent_persisted is not None:
                await intent_persisted
            attempt = 0
            while True:
                try:
                    await self._record(signal, account_id)
                    if intent_persisted is None:
                        return
                    if signal.outcome == "rejected" and signal.order_id is None:
                        # OrderError is a definite broker refusal. In dispatch-first mode its
                        # deferred intent task may already have started, but there is no order or
                        # fill to prove. Release only this no-send tail after the rejection itself
                        # is durable; an ambiguous/blocked no-id outcome remains fail-closed.
                        client_id = str(
                            (signal.timings or {}).get("unknown_client_order_id") or ""
                        )
                        unbound = self._unbound_submission_ids.get(durability_key)
                        if unbound is not None:
                            unbound.pop(client_id, None)
                            if not unbound:
                                self._unbound_submission_ids.pop(durability_key, None)
                        if (
                            durability_complete is not None
                            and not durability_complete.done()
                        ):
                            durability_complete.set_result(None)
                        if (
                            durability_complete is not None
                            and self._intent_persistence_tails.get(durability_key)
                            is durability_complete
                        ):
                            self._intent_persistence_tails.pop(durability_key, None)
                        return
                    if signal.outcome == "blocked" and signal.order_id is None:
                        # A lost acknowledgement has a durable client-id root but is not yet
                        # linked to its broker order/fills. Keep the per-symbol tail closed until
                        # _finalize_unknown_submission supplies that proof.
                        return
                    client_id = str(
                        (signal.timings or {}).get("unknown_client_order_id") or ""
                    )
                    if signal.order_id is not None:
                        self._register_submission_durability_proof(
                            account_id=account_id,
                            order_id=signal.order_id,
                            client_order_id=client_id,
                            durability_key=durability_key,
                            durability_complete=durability_complete,
                            instance_id=signal.instance_id,
                        )
                    return
                except asyncio.CancelledError:
                    if (
                        durability_complete is not None
                        and not durability_complete.done()
                    ):
                        durability_complete.cancel()
                    raise
                except Exception:
                    attempt += 1
                    if attempt in {1, 20, 60} or attempt % 120 == 0:
                        log.exception(
                            "Retrying final signal persistence for dispatched client id %s "
                            "(attempt %d)",
                            (signal.timings or {}).get("unknown_client_order_id"),
                            attempt,
                        )
                    await asyncio.sleep(min(0.05 * 2 ** min(attempt - 1, 6), 5.0))

        task = asyncio.create_task(
            persist(),
            name=(
                f"strategy-signal-{signal.instance_id}-"
                f"{(signal.timings or {}).get('unknown_client_order_id', 'pending')}"
            ),
        )
        self._signal_record_tasks.add(task)

        def finished(done: asyncio.Task) -> None:
            self._signal_record_tasks.discard(done)
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception(
                        "Background strategy signal persistence stopped unexpectedly",
                    )

        task.add_done_callback(finished)
        return task

    async def _record(self, signal: StrategySignal, account_id: int) -> None:
        pre_persisted = signal.id is not None
        client_order_id = (signal.timings or {}).get("unknown_client_order_id")
        async with db.observe_order_writes(
            account_id, "signal", enabled=signal.broker == "arrow" and bool(client_order_id),
            client_order_id=client_order_id, order_id=signal.order_id,
        ), db.session() as s, s.begin():
            if signal.id is None:
                s.add(signal)
            else:
                updated = await s.scalar(
                    update(StrategySignal)
                    .where(StrategySignal.id == signal.id)
                    .values(
                        instance_id=signal.instance_id,
                        at=signal.at,
                        symbol=signal.symbol,
                        side=signal.side,
                        quantity=signal.quantity,
                        price=signal.price,
                        reason=signal.reason,
                        outcome=signal.outcome,
                        message=signal.message,
                        broker=signal.broker,
                        order_id=signal.order_id,
                        timings=signal.timings,
                    )
                    .returning(StrategySignal.id)
                )
                if updated is None:
                    raise RuntimeError(
                        f"Prepared strategy signal {signal.id} disappeared before finalization"
                    )
        if pre_persisted or (signal.timings or {}).get("unknown_client_order_id"):
            await self._refresh_durable_unknown_symbols()
        await self.accounts.publish(account_id, {"type": "strategy_signal", "signal": signal_dict(signal)})

    async def _set_status(self, instance_id: int, status: str, error: str | None) -> None:
        async with db.session() as s, s.begin():
            row = await s.get(StrategyInstance, instance_id)
            if row is None:
                return
            row.status, row.last_error = status, error
            account_id = row.account_id
            active = self.strategy_active(row)
        await self.accounts.publish(account_id, {"type": "strategy_status", "instance_id": instance_id,
                                                 "status": status, "error": error, "active": active})

    async def _held_symbol(self, config: StrategyInstance) -> str | None:
        """After a restart: the other instrument its latest accepted buy was for, if any."""
        async with db.session() as s:
            symbol = await s.scalar(
                select(StrategySignal.symbol)
                .where(StrategySignal.instance_id == config.id, StrategySignal.side == Side.BUY.value,
                       StrategySignal.outcome == "placed")
                .order_by(StrategySignal.id.desc()).limit(1)
            )
        return symbol if symbol and symbol != config.symbol else None

    async def _load_recoverable_strategy_state(
        self, config: StrategyInstance, entry_order_id: str,
    ) -> RecoverableStrategyState | None:
        """Load the immutable pre-send state bound to the order behind this position."""
        async with db.session() as s:
            row = (await s.execute(
                select(
                    StrategySignal.symbol,
                    StrategySignal.side,
                    StrategySignal.timings,
                    OrderRecord.client_order_id,
                    OrderRecord.symbol,
                    OrderRecord.side,
                )
                .join(
                    OrderRecord,
                    (OrderRecord.account_id == config.account_id)
                    & (OrderRecord.id == StrategySignal.order_id),
                )
                .where(
                    StrategySignal.instance_id == config.id,
                    StrategySignal.order_id == entry_order_id,
                )
                .order_by(StrategySignal.id.desc())
                .limit(1)
            )).first()
        if row is None:
            return None
        symbol, side, timings, broker_client_id, broker_symbol, broker_side = row
        timings = timings or {}
        state = timings.get(SUBMISSION_STRATEGY_STATE)
        client_order_id = timings.get("unknown_client_order_id")
        if (
            not isinstance(state, dict)
            or not isinstance(client_order_id, str)
            or not client_order_id
            or client_order_id != broker_client_id
            or symbol != broker_symbol
            or side != broker_side
            or timings.get("submission_closing") is not False
        ):
            return None
        try:
            parsed_side = Side(side)
        except ValueError:
            return None
        return RecoverableStrategyState(
            state=deepcopy(state),
            client_order_id=client_order_id,
            symbol=symbol,
            side=parsed_side,
            order_id=entry_order_id,
        )

    async def _load_latest_recoverable_strategy_state(
        self,
        config: StrategyInstance,
        order_ids: set[str],
        auxiliary_order_ids: set[str],
        auxiliary_positions: dict[str, int],
    ) -> RecoverableStrategyState | None:
        """Load the newest valid entry snapshot still relevant to live exposure.

        ``primary_symbol_only`` strategies keep auxiliary fills out of ``entry_order_id`` so
        they cannot change the configured instrument's signal position. Their exact recovery
        state is nevertheless needed while the auxiliary symbol remains open. Discover those
        candidates from reconciled per-symbol positions, then retain the newest matching
        risk-increasing snapshot.
        """
        candidate_order_ids = order_ids | auxiliary_order_ids
        if not candidate_order_ids:
            return None
        async with db.session() as s:
            candidates = (await s.execute(
                select(
                    StrategySignal.order_id,
                    StrategySignal.symbol,
                    StrategySignal.side,
                )
                .where(
                    StrategySignal.instance_id == config.id,
                    StrategySignal.order_id.is_not(None),
                    StrategySignal.order_id.in_(candidate_order_ids),
                )
                .order_by(StrategySignal.id.desc())
            )).all()
        checked: set[str] = set()
        for order_id, symbol, side in candidates:
            if order_id in checked:
                continue
            checked.add(order_id)
            if order_id in auxiliary_order_ids and order_id not in order_ids:
                quantity = auxiliary_positions.get(symbol, 0)
                if not (
                    (side == Side.BUY.value and quantity > 0)
                    or (side == Side.SELL.value and quantity < 0)
                ):
                    continue
            recovery = await self._load_recoverable_strategy_state(config, order_id)
            if recovery is not None:
                return recovery
        return None

    async def has_unsettled_execution(self, config: StrategyInstance) -> bool:
        """A stopped direct-contract strategy still owns its open orders and positions."""
        live = self.running.get(config.id)
        if live is not None and (any(live.positions.values()) or live.pending_order_ids or live.unknown_submission_ids):
            return True
        if (config.account_id, config.symbol) in self._durable_unknown_symbols:
            return True
        if config.id in self._stopping or any(
            pending.instance_id == config.id for pending in self._pending_submissions.values()
        ):
            return True
        _, positions, _, pending, *_ = await self._load_position(config, register_open_orders=False)
        return bool(positions or pending)

    async def _load_position(
        self, config: StrategyInstance, primary_symbol_only: bool = False, *,
        register_open_orders: bool = True,
    ) -> tuple[
        int,
        dict[str, int],
        dict[str, int],
        set[str],
        float | None,
        datetime | None,
        str | None,
        set[str],
    ]:
        """Rebuild positions, pending orders and latest actual fill after a restart."""
        first_fill_at = (
            select(func.min(Fill.filled_at))
            .where(
                Fill.account_id == OrderRecord.account_id,
                Fill.order_id == OrderRecord.id,
            )
            .correlate(OrderRecord)
            .scalar_subquery()
        )
        # An opening entry can reach the broker before its database row is inserted.
        # Rebuild positions in submission order even if a later stop or buy persisted first.
        order_by = ((StrategySignal.at, StrategySignal.id) if config.deployment_key in SIDES
                    else (StrategySignal.id,))
        async with db.session() as s:
            rows = (await s.execute(
                select(OrderRecord.id, OrderRecord.symbol, OrderRecord.side, OrderRecord.filled_quantity,
                       OrderRecord.status, OrderRecord.filled_price, first_fill_at)
                .join(StrategySignal, (StrategySignal.order_id == OrderRecord.id)
                      & (OrderRecord.account_id == config.account_id))
                .where(StrategySignal.instance_id == config.id, StrategySignal.outcome == "placed")
                .order_by(*order_by)
            )).all()
        position, positions, filled, pending = 0, {}, {}, set()
        auxiliary_entry_order_ids: dict[str, list[str]] = {}
        last_fill, entry_fill_at, entry_order_id = None, None, None
        for order_id, symbol, side, qty, status, fill_price, first_fill in rows:
            filled[order_id] = qty or 0
            delta = (qty or 0) if side == Side.BUY.value else -(qty or 0)
            previous_symbol = positions.get(symbol, 0)
            updated_symbol = previous_symbol + delta
            positions[symbol] = updated_symbol
            if primary_symbol_only and symbol != config.symbol and delta:
                if updated_symbol == 0:
                    auxiliary_entry_order_ids.pop(symbol, None)
                elif previous_symbol == 0 or previous_symbol * updated_symbol < 0:
                    auxiliary_entry_order_ids[symbol] = [order_id]
                elif abs(updated_symbol) > abs(previous_symbol):
                    auxiliary_entry_order_ids.setdefault(symbol, []).append(order_id)
            if not primary_symbol_only or symbol == config.symbol:
                previous = position
                position += delta
                if position == 0:
                    entry_fill_at = None
                    entry_order_id = None
                elif previous == 0 or previous * position < 0:
                    entry_fill_at = first_fill
                    entry_order_id = order_id
            if qty and fill_price is not None and (not primary_symbol_only or symbol == config.symbol):
                last_fill = float(fill_price)
            if status not in {s.value for s in TERMINAL}:
                if register_open_orders:
                    self._order_owner[(config.account_id, order_id)] = config.id
                    self._order_symbols[(config.account_id, order_id)] = symbol
                pending.add(order_id)
        positions = {symbol: quantity for symbol, quantity in positions.items() if quantity}
        return (
            position,
            positions,
            filled,
            pending,
            last_fill,
            entry_fill_at,
            entry_order_id,
            {
                order_id
                for order_ids in auxiliary_entry_order_ids.values()
                for order_id in order_ids
            },
        )

    async def _restore_primary_entry_fill(self, inst: RunningInstance) -> None:
        order_ids = set(inst.pending_order_ids)
        if inst.entry_order_id is not None:
            order_ids.add(inst.entry_order_id)
        if not order_ids:
            return
        async with db.session() as s:
            orders = list(await s.scalars(select(OrderRecord).where(
                OrderRecord.account_id == inst.account_id, OrderRecord.symbol == inst.symbol,
                OrderRecord.id.in_(order_ids),
            )))
            entry = next((order for order in orders if order.id == inst.entry_order_id), None)
            for order in orders:
                if order.id not in inst.pending_order_ids:
                    continue
                remaining = order.quantity - (order.filled_quantity or 0)
                if self._opening_leg(inst, order.symbol):
                    if order.side == Side.BUY.value:
                        inst.opening_pending_buy_ids.add(order.id)
                    elif order.quantity > 0:
                        inst.opening_pending_sell_remaining[order.id] = max(remaining, 0)
                self._order_closing[(inst.account_id, order.id)] = self._is_closing_order(
                    inst, order.symbol, Side(order.side), remaining,
                )
                if order.filled_quantity and order.filled_price is not None:
                    inst.pending_primary_fill_averages[order.id] = float(order.filled_price)
            if entry is None or entry.filled_price is None:
                return
            basis = float(entry.filled_price)
            timings = await s.scalar(
                select(StrategySignal.timings).where(
                    StrategySignal.instance_id == inst.id, StrategySignal.order_id == entry.id,
                    StrategySignal.outcome == "placed",
                ).order_by(StrategySignal.id.desc()).limit(1)
            )
            snapshot = (timings or {}).get(SUBMISSION_STRATEGY_STATE)
            if isinstance(snapshot, dict) and snapshot.get("signal_option") == inst.symbol:
                origin = snapshot.get("option_reversal_from")
                if type(origin) is int and origin:
                    fills = list(await s.scalars(select(Fill).where(
                        Fill.account_id == inst.account_id, Fill.order_id == entry.id,
                    ).order_by(Fill.filled_at, func.length(Fill.id), Fill.id)))
                    if sum(fill.quantity for fill in fills) == entry.filled_quantity:
                        skip = abs(origin)
                        opened = 0
                        cost = 0.0
                        for fill in fills:
                            closed = min(skip, fill.quantity)
                            skip -= closed
                            units = fill.quantity - closed
                            if units and not opened:
                                inst.entry_fill_at = fill.filled_at
                            opened += units
                            cost += units * float(fill.price)
                        if opened:
                            basis = cost / opened
        inst.symbol_entry_fills[inst.symbol] = (basis, monotonic_ns())

    async def _restore_opening_reentry(self, inst: RunningInstance) -> None:
        async with db.session() as s:
            latest = (await s.execute(
                select(OrderRecord, StrategySignal.timings, StrategySignal.at)
                .join(StrategySignal, StrategySignal.order_id == OrderRecord.id)
                .where(
                    OrderRecord.account_id == inst.account_id, OrderRecord.symbol == inst.symbol,
                    OrderRecord.side == Side.BUY.value, StrategySignal.instance_id == inst.id,
                    StrategySignal.outcome == "placed",
                    or_(OrderRecord.filled_quantity > 0, OrderRecord.id.in_(inst.pending_order_ids)),
                ).order_by(StrategySignal.at.desc(), StrategySignal.id.desc()).limit(1)
            )).first()
            if latest is None:
                return
            order, timings, signal_at = latest
            details = timings or {}
            exit_ids = details.get("reentry_exit_order_ids")
            if exit_ids is None:
                exit_ids = [details.get("reentry_exit_order_id")]
            client_id = order.client_order_id or details.get("unknown_client_order_id")
            if (not client_id or not isinstance(exit_ids, list) or not exit_ids
                    or not all(isinstance(exit_id, str) and exit_id for exit_id in exit_ids)):
                return
            exit_ids = tuple(exit_ids)
            entry_at = await s.scalar(select(func.min(Fill.filled_at)).where(
                Fill.account_id == inst.account_id, Fill.order_id == order.id,
            ))
            new_stop_triggered = bool(await s.scalar(
                select(OrderRecord.id).join(
                    StrategySignal, StrategySignal.order_id == OrderRecord.id,
                ).where(
                    OrderRecord.account_id == inst.account_id, OrderRecord.symbol == inst.symbol,
                    StrategySignal.instance_id == inst.id, StrategySignal.reason == BROKER_STOP_REASON,
                    StrategySignal.at >= signal_at, OrderRecord.id.not_in(exit_ids),
                    or_(OrderRecord.filled_quantity > 0,
                        (OrderRecord.order_type == OrderType.LIMIT.value)
                        & OrderRecord.id.in_(inst.pending_order_ids)),
                ).limit(1),
            ))
        basis = float(order.filled_price) if order.filled_price is not None else None
        if (order.id in inst.pending_order_ids or inst.pending_order_ids.intersection(exit_ids)
                or inst.position > order.filled_quantity):
            inst.opening_reentry = OpeningOptionReentry(
                exit_ids, client_id, order.id, basis, entry_at, new_stop_triggered=new_stop_triggered,
            )
        elif inst.position and basis is not None:
            inst.symbol_entry_fills[inst.symbol] = (basis, monotonic_ns())
            inst.entry_order_id, inst.entry_fill_at = order.id, entry_at

    async def _orders_today(self, instance_id: int) -> int:
        async with db.session() as s:
            return await s.scalar(
                select(func.count()).select_from(StrategySignal).where(
                    StrategySignal.instance_id == instance_id,
                    StrategySignal.outcome == "placed",
                    StrategySignal.at >= _start_of_today_utc(),
                    StrategySignal.timings["source"].as_string().is_distinct_from(
                        EXIT_RECONCILIATION_SOURCE,
                    ),
                )
            )
