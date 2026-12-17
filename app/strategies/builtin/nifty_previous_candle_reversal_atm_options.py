"""Previous-candle reversal on NIFTY spot or the selected NIFTY option premium.

The signal is an always-in NIFTY spot state machine on session-aligned candles.
The first candle starts at 09:15 IST and supplies the reference for the initial
LONG at the second candle's open. A fresh late live start enters LONG on its first
tick and waits for a fully observed candle to set the reversal boundary. Every
boundary comes from the immediately preceding completed candle. Live execution maps
LONG to an ATM call and SHORT to an ATM put at the instance's configured quantity.
A reversal closes the held option before opening the opposite option.

If the signal instrument is a listed option, the same reversal thresholds are
calculated from its premium instead. Bullish signals go long, and bearish signals go short.

The live hot path keeps candle state and the option catalogue in memory, pre-subscribes
nearby ATM contracts, and opts into the runner's streamed-BBO pricing and monotonic
execution telemetry. Strategy Tester runs the reversal on the selected instrument's
historical candles with the same 15:15 IST cutoff as live trading.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from app.brokers import OrderError
from app.brokers.base import Candle, OptionContract
from app.orders.schemas import Product
from app.strategies.base import ENTRY_LEDGER_PAUSED, MARKET_OPEN, TIMEFRAMES, OptionEntryLimits, Strategy, Tick
from app.strategies.instruments import NIFTY_OPTION_SYMBOL, option_side


IST = ZoneInfo("Asia/Kolkata")
log = logging.getLogger(__name__)

SQUARE_OFF = time(15, 15)
SQUARE_OFF_REASON = f"End-of-day square-off at {SQUARE_OFF:%H:%M} IST"
OPTION_ORDER_PRODUCT = Product.DELIVERY
PENETRATION_POINTS = 0.25
FIVE_MINUTE_QUANTITY = 65
ONE_MINUTE = timedelta(minutes=1)
OPEN_EDGE = timedelta(seconds=2)
EXIT_RETRY = timedelta(milliseconds=250)
RECOVERY_SYNC_INTERVAL = timedelta(seconds=2)
ATM_PRESELECT_PER_KIND = 3


def _direction(value: int) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


@dataclass(frozen=True)
class _BacktestBar(Candle):
    minutes: tuple[Candle, ...] = ()


def pick_atm_contract(
    contracts: Sequence[OptionContract],
    kind: str,
    spot: float,
    today: date,
) -> OptionContract | None:
    """Pick the nearest-expiry ATM contract; an exact strike tie goes lower."""
    expiries = sorted({
        contract.expiry
        for contract in contracts
        if contract.kind == kind and contract.expiry >= today
    })
    if not expiries:
        return None
    expiry = expiries[0]
    chain = [
        contract
        for contract in contracts
        if contract.kind == kind and contract.expiry == expiry
    ]
    if not chain:
        return None
    return min(chain, key=lambda contract: (
        abs(float(contract.strike) - float(spot)),
        float(contract.strike),
        contract.symbol,
    ))


@dataclass
class _LiveBar:
    start: datetime
    open: float
    high: float
    low: float
    close: float

    @classmethod
    def from_tick(cls, start: datetime, price: float) -> "_LiveBar":
        value = float(price)
        return cls(start, value, value, value, value)

    def add(self, price: float) -> None:
        value = float(price)
        self.high = max(self.high, value)
        self.low = min(self.low, value)
        self.close = value

    def checkpoint(self) -> dict:
        return {
            "start": self.start.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
        }

    @classmethod
    def restore(cls, value) -> "_LiveBar | None":
        if not isinstance(value, dict):
            return None
        try:
            start = datetime.fromisoformat(value["start"])
            prices = tuple(float(value[name]) for name in ("open", "high", "low", "close"))
        except (KeyError, TypeError, ValueError):
            return None
        opened, high, low, close = prices
        if high < max(opened, close) or low > min(opened, close) or high < low:
            return None
        return cls(start, opened, high, low, close)


class ATMOptionLegs:
    """Execute the selected signal contract or the ATM leg in valid exchange lots."""

    def __init__(self, ctx, *, max_quote_age_ms: float, max_spread_pct: float,
                 signal_option: str | None = None, fixed_quantity: int | None = None) -> None:
        self._ctx = ctx
        self.signal_option = signal_option
        self.fixed_quantity = fixed_quantity
        self._signal_contract: OptionContract | None = None
        self.max_quote_age_ms = float(max_quote_age_ms)
        self.max_spread_pct = float(max_spread_pct)
        self.held = ctx.held_symbol
        self.order_product = OPTION_ORDER_PRODUCT
        self.expected_quantity: int | None = None
        self._contracts: tuple[OptionContract, ...] = ()
        self._contracts_day: date | None = None
        self._desired_preselected: set[str] = set()
        self._preselected: set[str] = set()
        self._preselection_task: asyncio.Task[None] | None = None

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def restore_order_product(self, *checkpoints: dict | None) -> None:
        """Use the product previously recorded for the recovered position or pending entry."""
        held = self._refresh_held() or self.signal_option
        for state in checkpoints:
            if not isinstance(state, dict) or (held and state.get("held_symbol") != held):
                continue
            try:
                self.order_product = Product(state.get("option_product", Product.INTRADAY))
            except ValueError:
                continue
            return
        # Existing positions from before this change used the intraday product.
        self.order_product = Product.INTRADAY

    @property
    def position(self) -> int:
        units = int(self._ctx.position)
        held = self._refresh_held()
        return -units if not self.signal_option and units and held and option_side(held) == "PE" else units

    @property
    def actual_units(self) -> int:
        return abs(int(self._ctx.position))

    def _refresh_held(self) -> str | None:
        if self.signal_option and self._ctx.positions.get(self.signal_option):
            self.held = self.signal_option
        if self.held:
            return self.held
        self.held = getattr(self._ctx, "held_symbol", None)
        if self.held:
            return self.held
        positions = getattr(self._ctx, "positions", {})
        primary = getattr(self._ctx, "symbol", None)
        candidates = [
            symbol
            for symbol, quantity in positions.items()
            if quantity > 0 and symbol != primary and option_side(symbol) is not None
        ]
        if len(candidates) == 1:
            self.held = candidates[0]
        return self.held

    async def load_contracts(self, today: date | None = None) -> None:
        today = today or datetime.now(IST).date()
        if self.signal_option:
            contract = await self._ctx.listed_nifty_option(self.signal_option)
            if contract is None or contract.expiry < today:
                raise OrderError(f"{self.signal_option} is not a listed, unexpired NIFTY option")
            self._signal_contract = contract
            return
        rows = tuple(await self._ctx.option_contracts())
        if not rows:
            raise OrderError("broker returned no option contracts")
        self._contracts = rows
        self._contracts_day = today
        held = self._refresh_held()
        if held:
            contract = next((row for row in rows if row.symbol == held), None)
            if contract is not None:
                self.expected_quantity = int(contract.lot)

    def pick(self, direction: int, spot: float, today: date) -> OptionContract | None:
        if self.signal_option:
            contract = self._signal_contract
            return contract if contract is not None and today <= contract.expiry else None
        return pick_atm_contract(
            self._contracts,
            "CE" if direction > 0 else "PE",
            spot,
            today,
        )

    def schedule_preselection(self, spot: float, today: date) -> None:
        """Rotate a small ATM band without awaiting broker I/O in the tick handler."""
        if not self._contracts or not hasattr(self._ctx, "preselect_option_symbols"):
            return
        selected: set[str] = set()
        for kind in ("CE", "PE"):
            expiries = sorted({
                row.expiry
                for row in self._contracts
                if row.kind == kind and row.expiry >= today
            })
            if not expiries:
                continue
            expiry = expiries[0]
            chain = [
                row for row in self._contracts
                if row.kind == kind and row.expiry == expiry
            ]
            nearest = sorted(chain, key=lambda row: (
                abs(float(row.strike) - float(spot)),
                float(row.strike),
                row.symbol,
            ))[:ATM_PRESELECT_PER_KIND]
            selected.update(row.symbol for row in nearest)
        self._desired_preselected = selected
        task = self._preselection_task
        if task is None or task.done():
            self._preselection_task = asyncio.create_task(
                self._sync_preselection(),
                name="nifty-previous-candle-atm-preselection",
            )

    async def _sync_preselection(self) -> None:
        while self._preselected != self._desired_preselected:
            selected = set(self._desired_preselected)
            subscribed = await self._ctx.preselect_option_symbols(selected)
            if subscribed is False:
                await asyncio.sleep(1)
                continue
            self._preselected = selected

    async def open_direction(
        self,
        direction: int,
        spot: float,
        today: date,
        reason: str,
        *,
        position_before: int = 0,
    ):
        if not getattr(self._ctx, "entry_orders_available", True):
            self._ctx.log(f"skipped ({reason}): daily entry-order limit reached")
            return None
        contract = self.pick(direction, spot, today)
        if contract is None:
            selected = self.signal_option or f"ATM {'CE' if direction > 0 else 'PE'}"
            self._ctx.log(f"skipped ({reason}): {selected} is unavailable for entry")
            return None
        if contract.symbol in getattr(self._ctx, "external_long_options", ()):
            self._ctx.log(f"skipped ({reason}): {contract.symbol} has a separate manual long position")
            return None
        lot = int(contract.lot)
        if lot <= 0:
            self._ctx.log(f"skipped ({reason}): invalid live lot size {lot}")
            return None
        quantity = self.fixed_quantity if self.fixed_quantity is not None else self._ctx.quantity
        if quantity < lot or quantity % lot:
            self._ctx.log(
                f"skipped ({reason}): configured quantity {quantity} must be a positive "
                f"multiple of the {lot}-unit exchange lot"
            )
            return None
        if abs(position_before) % lot:
            self._ctx.log(f"skipped ({reason}): existing position is not in whole {lot}-unit exchange lots")
            return None
        self.held = contract.symbol
        self.order_product = OPTION_ORDER_PRODUCT
        self.expected_quantity = quantity
        submit = self._ctx.sell if self.signal_option and direction < 0 else self._ctx.buy
        order_quantity = quantity + abs(position_before)
        result = await submit(
            order_quantity,
            (
                f"{reason}; {'selected' if self.signal_option else 'ATM'} {contract.kind} "
                f"{contract.strike:g} {contract.expiry:%d %b}; {order_quantity} units"
            ),
            symbol=contract.symbol,
            product=self.order_product,
            option_entry_limits=OptionEntryLimits(
                submit_before=datetime.combine(today, SQUARE_OFF, IST),
                max_quote_age_ms=self.max_quote_age_ms,
                max_spread_pct=self.max_spread_pct,
            ),
        )
        if (
            result is not None
            and getattr(result, "outcome", None) == "rejected"
            and not getattr(self._ctx, "order_pending", False)
            and not self._ctx.position
        ):
            self.held = None
            self.expected_quantity = None
        return result

    async def exit(self, reason: str):
        held = self._refresh_held()
        if self.signal_option and held:
            quantity = self._ctx.positions.get(held, 0)
            if quantity:
                await self.close_position(held, quantity, reason)
            return None
        if self._ctx.position and held:
            return await self._ctx.sell(
                abs(int(self._ctx.position)),
                reason,
                symbol=held,
                product=self.order_product,
            )
        if self._ctx.position:
            self._ctx.log(
                f"cannot flatten recovered option position: held contract is unknown; {reason}"
            )
        return None

    async def close_position(self, symbol: str, quantity: int, reason: str) -> None:
        await self._ctx.close_position(symbol, quantity, reason, product=self.order_product)

    def clear_held(self) -> None:
        if not self._ctx.position and not getattr(self._ctx, "order_pending", False):
            self.held = None
            self.expected_quantity = None

    async def stop(self) -> None:
        task, self._preselection_task = self._preselection_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._desired_preselected = set()
        self._preselected = set()
        if hasattr(self._ctx, "preselect_option_symbols"):
            await self._ctx.preselect_option_symbols(set())


class NiftyPreviousCandleReversalATMOptions(Strategy):
    """A 0.25-point previous-candle reversal with spot or option-premium signals."""

    checkpoint_version = 1
    name = "nifty_previous_candle_reversal_atm_options"
    description = (
        "Choose a NIFTY option to calculate reversals on its premium candles and trade that contract. "
        "With NIFTY spot selected, the strategy buys an ATM CE or PE from spot signals. "
        "Both modes use a 0.25-point reversal buffer and session-aligned candles from 09:15 IST."
    )
    tags = ("NIFTY", "Reversal", "Options", "Low latency")
    timeframes = tuple(TIMEFRAMES)
    default_timeframe = "1m"
    capital_sizing = False
    reconcile_option_positions = True
    reconcile_external_nifty_longs = True
    trade_without_periodic_snapshot = True
    resume_pending_option_entries = False
    low_latency_option_pricing = True
    low_latency_order_submission = True
    clock_interval = 0.25

    @classmethod
    def reconciles_all_options(cls, symbol: str) -> bool:
        return cls.reconcile_option_positions and NIFTY_OPTION_SYMBOL.fullmatch(symbol) is None

    backtest_note = (
        f"Select NIFTY spot, a listed option, or a futures contract in the instrument search. "
        f"The reversal uses the selected instrument's candles and exits at the first 1-minute "
        f"open from {SQUARE_OFF:%H:%M} IST, or the last complete candle close if no cutoff "
        "price is available. Reversal levels use the previous completed candle of the selected "
        "timeframe. Where five-second data is available, a reversal fills at the next observed "
        "open. Otherwise the tester models one reversal per minute at the trigger or the "
        "gapped minute open. The model adds one adverse price tick when the broker supplies "
        "a tick size. The five-minute timeframe uses 65 units and allows one reversal per candle."
    )

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        max_quote_age_ms: float = Field(
            250.0, gt=0, description="Oldest option BBO accepted for an entry",
        )
        max_spread_pct: float = Field(
            2.0, gt=0, description="Largest entry bid-ask spread as percent of midpoint",
        )
        max_close_seconds: float = Field(
            5.0, gt=0, description="Maximum time to close the old leg before recovery mode",
        )

    @classmethod
    def backtest_assumptions(cls, params: Params) -> tuple[str, ...]:
        return (
            "Reversal boundaries use the previous completed candle of the selected timeframe.",
            "The five-minute timeframe uses 65 units and allows one reversal per candle.",
            "Five-second crossings fill at the next observed open. Missing five-second data uses the minute trigger or gap open.",
        )

    @classmethod
    def fixed_quantity_for_timeframe(cls, timeframe: str) -> int | None:
        return FIVE_MINUTE_QUANTITY if timeframe == "5m" else None

    @classmethod
    def rules(cls, p: "NiftyPreviousCandleReversalATMOptions.Params") -> list[dict]:
        return [
            {"kind": "filter", "title": "Previous-candle signal", "conditions": [
                "For an on-time start, the first candle starts at 09:15 IST and is reference-only",
                "For an on-time start, enter LONG at the second candle's open (09:16 IST on 1m)",
                "A fresh live start or a manual restart while flat after 09:15 IST buys the initial "
                f"option on the first live tick before {SQUARE_OFF:%H:%M} IST",
                "After a late start, reversals wait for a complete reference candle",
                "LONG boundary = immediately previous candle low - 0.25 points",
                "SHORT boundary = immediately previous candle high + 0.25 points",
                "Equality is a hit; a gap is detected from the first live tick of the candle",
                "Five-minute trading uses 65 units with one reversal per candle",
                "Other timeframes can reverse multiple times against the same completed candle",
            ]},
            {"kind": "entry_long", "title": "Bullish signal buys an option", "conditions": [
                "A bullish premium signal buys the selected option and reverses any short in a single order",
                "Spot signals buy the closest ATM call on the nearest unexpired expiry",
                "Use the configured quantity in whole exchange lots for the selected contract",
            ]},
            {"kind": "entry_short", "title": "Bearish reversal", "conditions": [
                "A bearish premium signal sells the selected option and reverses any long in a single order",
                "On NIFTY spot, close the held option before buying the ATM put",
                f"New entries require BBO age <= {p.max_quote_age_ms:g} ms and spread <= "
                f"{p.max_spread_pct:g}% of midpoint",
            ]},
            {"kind": "risk", "title": "Controlled execution recovery", "conditions": [
                f"If the old leg is still open after {p.max_close_seconds:g} seconds, sync broker "
                "trades, replace stalled closes after cancellation is confirmed, and resume once flat",
                "A missing periodic broker snapshot does not interrupt trading while connected "
                "and the trade ledger is healthy. A confirmed mismatch still stops trading",
                "If the ledger temporarily blocks a reversal before submission, retry the latest "
                "direction after the ledger catches up and the strategy is flat",
                "After a missing, rejected, or partial entry, sync broker trades and close any "
                "remaining strategy positions before taking the next valid signal",
                "The runner supplies protected marketable limits, maximum chase distance, daily "
                "order limits, connectivity gates, and trigger/submit/ack/fill telemetry",
            ]},
            {"kind": "exit", "title": "End-of-day liquidation", "conditions": [
                "Live option orders use the broker's overnight product",
                f"Liquidation starts at {SQUARE_OFF:%H:%M} IST and new entries stop",
                f"Backtests close at the {SQUARE_OFF:%H:%M} candle open",
                "There is no profit target, fixed stop, or daily P&L target in the signal rules",
            ]},
        ]

    async def on_start(self) -> None:
        self._started_at = datetime.now(IST)
        self._bar_duration = timedelta(seconds=self.bar_seconds)
        self._limit_five_minute_reversals = self.bar_seconds == TIMEFRAMES["5m"]
        self._close_timeout = timedelta(seconds=self.params.max_close_seconds)
        self._signal_option: str | None = None
        if hasattr(self.ctx, "option_contracts"):
            symbol = getattr(self.ctx, "symbol", "")
            if symbol and NIFTY_OPTION_SYMBOL.fullmatch(symbol):
                self._signal_option = symbol
            self.ctx = ATMOptionLegs(
                self.ctx,
                max_quote_age_ms=self.params.max_quote_age_ms,
                max_spread_pct=self.params.max_spread_pct,
                signal_option=self._signal_option,
                fixed_quantity=FIVE_MINUTE_QUANTITY if self._limit_five_minute_reversals else None,
            )

        self.day: date | None = None
        self.logical_direction = 0
        self._target_direction = 0
        self._previous_bar: _LiveBar | None = None
        self._current_bar: _LiveBar | None = None
        self._last_tick_at: datetime | None = None
        self._last_reversal_bar: datetime | None = None
        self._late_entry_at: datetime | None = None
        self._pending_action: str | None = None
        self._pending_direction = 0
        self._entry_position_before = 0
        self._transition_started_at: datetime | None = None
        self._last_action_at: datetime | None = None
        self._recovery_reason: str | None = None
        self._last_recovery_sync_at: datetime | None = None
        self._session_started = False
        self._finished = False
        self._halted = False
        self._halt_reason: str | None = None
        self._last_checkpoint: dict | None = None
        self._checkpoint_pending: dict | None = None
        self._checkpoint_task: asyncio.Task | None = None
        self._checkpoint_stopping = False

        self._backtest_day: date | None = None
        self._backtest_previous: Candle | None = None
        self._backtest_direction = 0
        self._backtest_pending_direction = 0
        self._backtest_disabled = False

        if isinstance(self.ctx, ATMOptionLegs):
            actual = _direction(self.ctx.position)
            pending = bool(getattr(self.ctx, "order_pending", False))
            entry_pending = bool(getattr(self.ctx, "entry_order_pending", False))
            recoverable = getattr(self.ctx, "recoverable_strategy_state", None)
            # The exact entry snapshot is newer than the ordinary checkpoint when dispatch won
            # the race with persistence. Use it for a filled entry or its still-open remainder,
            # but never replace an exit checkpoint while a closing order is pending.
            if (
                isinstance(recoverable, dict)
                and (entry_pending or (actual and not pending))
            ):
                restored = self._restore_checkpoint(recoverable)
            else:
                restored = False
            if not restored:
                restored = self._restore_checkpoint()
            actual = _direction(self.ctx.position)
            pending = bool(getattr(self.ctx, "order_pending", False))
            self._last_checkpoint = self._checkpoint() if restored else None
            if (
                restored and not actual and not self.ctx.positions and not pending
                and (getattr(self.ctx, "manual_start", False)
                     or getattr(self.ctx, "broker_exit_reconciled", False))
                and self.day == self._started_at.date()
                and MARKET_OPEN < self._started_at.time() < SQUARE_OFF
            ):
                # A confirmed flat restart starts a new signal sequence from live ticks.
                self._reset_day(self._started_at.date())
                restored = False
            # A restart creates an unknowable live-tick gap. Contain broker exposure instead of
            # pretending the exact always-in signal remained observable while the process was down.
            if actual or self.ctx.positions or pending:
                self.ctx.restore_order_product(recoverable, getattr(self.ctx, "strategy_state", None))
                self._halt(
                    "recovered option exposure/order after a process gap; flattening and "
                    "disabling this session"
                )
                self._target_direction = 0
                if pending:
                    cancel = getattr(self.ctx, "cancel_pending_entry", None)
                    if cancel is not None:
                        await cancel(self._halt_reason or "restart containment")
                await self._drive_execution(datetime.now(IST))
                await self._save_checkpoint()
            elif restored and self._session_started and self.day == datetime.now(IST).date():
                self._halt(
                    "strategy restarted during an active session; exact missed-tick recovery is "
                    "not possible"
                )
                self._target_direction = 0
                await self._save_checkpoint()
            else:
                if (
                    restored and self.day == self._started_at.date()
                    and MARKET_OPEN < self._started_at.time() < SQUARE_OFF
                    and not self._session_started and not self._finished
                    and (not self._halted or self._halt_reason in {
                        "the complete 09:15 reference candle was not observed",
                        "a full minute of NIFTY ticks is missing from the candle",
                        "a complete NIFTY candle was not observed",
                        "the initial entry at the second candle open was missed",
                    })
                ):
                    self._reset_day(self._started_at.date())
                # Contract metadata is needed only for a future clean entry. Recovery already
                # has the exact held symbol; never let this network call delay cancellation or
                # flattening of live broker exposure.
                await self.ctx.load_contracts(datetime.now(IST).date())
        else:
            restored = self._restore_checkpoint()
            self._last_checkpoint = self._checkpoint() if restored else None

    async def on_stop(self) -> None:
        try:
            if isinstance(self.ctx, ATMOptionLegs):
                await self.ctx.stop()
            else:
                await self._backtest_close_without_cutoff()
        finally:
            self._checkpoint_stopping = True
            task, self._checkpoint_task = self._checkpoint_task, None
            if task is not None and not task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
                except asyncio.TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    def _bar_start(self, at: datetime) -> datetime:
        session_start = datetime.combine(at.date(), MARKET_OPEN, IST)
        elapsed = at - session_start
        return at - elapsed % self._bar_duration

    def _checkpoint(self) -> dict:
        return {
            "version": self.checkpoint_version,
            "strategy": self.name,
            "bar_seconds": self.bar_seconds,
            "params": self.params.model_dump(mode="json"),
            "day": self.day.isoformat() if self.day else None,
            "logical_direction": self.logical_direction,
            "target_direction": self._target_direction,
            "previous_bar": self._previous_bar.checkpoint() if self._previous_bar else None,
            "current_bar": self._current_bar.checkpoint() if self._current_bar else None,
            "last_tick_at": self._last_tick_at.isoformat() if self._last_tick_at else None,
            # Keep the checkpoint field name for existing 1m sessions.
            "last_reversal_minute": (
                self._last_reversal_bar.isoformat() if self._last_reversal_bar else None
            ),
            "pending_action": self._pending_action,
            "pending_direction": self._pending_direction,
            "transition_started_at": (
                self._transition_started_at.isoformat() if self._transition_started_at else None
            ),
            "session_started": self._session_started,
            "finished": self._finished,
            "halted": self._halted,
            "halt_reason": self._halt_reason,
            "held_symbol": getattr(self.ctx, "held", None),
            **({"signal_option": self._signal_option} if self._signal_option else {}),
            **({"option_product": self.ctx.order_product.value} if isinstance(self.ctx, ATMOptionLegs) else {}),
        }

    def submission_recovery_state(self) -> dict:
        """Immutable pre-send state for the exact option entry being dispatched."""
        held = getattr(self.ctx, "held", None)
        expected_quantity = getattr(self.ctx, "expected_quantity", None)
        direction = self._pending_direction
        matching_leg = False
        if isinstance(held, str) and option_side(held) is not None:
            matching_leg = (held == self._signal_option if self._signal_option
                            else (-1 if option_side(held) == "PE" else 1) == direction)
        before = self._entry_position_before
        positions_match = (
            bool(self._signal_option and before * direction < 0 and self.ctx.positions == {held: before})
            if before else not self.ctx.positions
        )
        if (
            direction not in (-1, 1)
            or self._pending_action != "entry"
            or self.logical_direction != direction
            or self._target_direction != direction
            or not self._session_started
            or self._finished
            or self._halted
            or self._recovery_reason is not None
            or self.day is None
            or (self._previous_bar is None and (
                direction != 1 or self._late_entry_at is None
                or self._late_entry_at != self._transition_started_at
            ))
            or self._current_bar is None
            or self._last_tick_at is None
            or self._transition_started_at is None
            or self._last_action_at is None
            or self.ctx.position != before
            or not positions_match
            or bool(getattr(self.ctx, "order_pending", False))
            or not isinstance(expected_quantity, int)
            or expected_quantity <= 0
            or not matching_leg
        ):
            raise RuntimeError("Option entry recovery state is incomplete; refusing broker submission")
        state = self._checkpoint()
        if before:
            state["option_reversal_from"] = before
        return state

    def _restore_checkpoint(self, state: dict | None = None) -> bool:
        if state is None:
            state = getattr(self.ctx, "strategy_state", None)
        if not isinstance(state, dict) or not state:
            return False
        expected = {
            "version": self.checkpoint_version,
            "strategy": self.name,
            "bar_seconds": self.bar_seconds,
            "params": self.params.model_dump(mode="json"),
            "signal_option": self._signal_option,
        }
        if any(state.get(key) != value for key, value in expected.items()):
            return False
        try:
            day = date.fromisoformat(state["day"]) if state.get("day") else None
            logical = int(state.get("logical_direction", 0))
            target = int(state.get("target_direction", 0))
            pending_direction = int(state.get("pending_direction", 0))
            if any(value not in (-1, 0, 1) for value in (logical, target, pending_direction)):
                return False
            previous = _LiveBar.restore(state.get("previous_bar"))
            current = _LiveBar.restore(state.get("current_bar"))
            if state.get("previous_bar") is not None and previous is None:
                return False
            if state.get("current_bar") is not None and current is None:
                return False
            pending_action = state.get("pending_action")
            if pending_action not in (None, "entry", "exit"):
                return False
            last_tick_at = (
                datetime.fromisoformat(state["last_tick_at"])
                if state.get("last_tick_at") else None
            )
            last_reversal = (
                datetime.fromisoformat(state["last_reversal_minute"])
                if state.get("last_reversal_minute") else None
            )
            transition = (
                datetime.fromisoformat(state["transition_started_at"])
                if state.get("transition_started_at") else None
            )
            bool_fields = ("session_started", "finished", "halted")
            if any(type(state.get(name, False)) is not bool for name in bool_fields):
                return False
            halt_reason = state.get("halt_reason") or None
            if halt_reason is not None and not isinstance(halt_reason, str):
                return False
            held = state.get("held_symbol")
            if held is not None and not isinstance(held, str):
                return False
            restored_by_runner = self.ctx.held if isinstance(self.ctx, ATMOptionLegs) else None
            if held and restored_by_runner and held != restored_by_runner:
                return False
        except (KeyError, TypeError, ValueError):
            return False

        self.day = day
        self.logical_direction = logical
        self._target_direction = target
        self._previous_bar = previous
        self._current_bar = current
        self._last_tick_at = last_tick_at
        self._last_reversal_bar = last_reversal
        self._pending_action = pending_action
        self._pending_direction = pending_direction
        self._transition_started_at = transition
        self._session_started = state.get("session_started", False)
        self._finished = state.get("finished", False)
        self._halted = state.get("halted", False)
        self._halt_reason = halt_reason
        if isinstance(self.ctx, ATMOptionLegs):
            self.ctx.held = held or restored_by_runner
        return True

    def _queue_checkpoint(self, checkpoint: dict | None = None) -> None:
        """Coalesce checkpoints into a retrying writer which never blocks risk execution."""
        if self._checkpoint_stopping:
            return
        save = getattr(self.ctx, "save_strategy_state", None)
        if save is None:
            return
        checkpoint = checkpoint or self._checkpoint()
        if checkpoint == self._last_checkpoint:
            return
        self._checkpoint_pending = checkpoint
        if self._checkpoint_task is not None and not self._checkpoint_task.done():
            return

        async def writer() -> None:
            attempt = 0
            while not self._checkpoint_stopping and self._checkpoint_pending is not None:
                current = self._checkpoint_pending
                if current == self._last_checkpoint:
                    if self._checkpoint_pending == current:
                        self._checkpoint_pending = None
                    continue
                try:
                    await save(current)
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    attempt += 1
                    if attempt in {1, 20, 60} or attempt % 120 == 0:
                        log.exception(
                            "Retrying NIFTY previous-candle ATM checkpoint (attempt %d)",
                            attempt,
                        )
                        self.ctx.log(
                            f"checkpoint persistence delayed ({type(error).__name__}); "
                            "risk management remains active"
                        )
                    await asyncio.sleep(min(0.05 * 2 ** min(attempt - 1, 6), 5.0))
                    continue
                attempt = 0
                self._last_checkpoint = current
                if self._checkpoint_pending == current:
                    self._checkpoint_pending = None

        task = asyncio.create_task(
            writer(), name="nifty-previous-candle-atm-checkpoint",
        )
        self._checkpoint_task = task

        def finished(done: asyncio.Task) -> None:
            if self._checkpoint_task is done:
                self._checkpoint_task = None
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception("NIFTY previous-candle ATM checkpoint writer stopped")

        task.add_done_callback(finished)

    async def _save_checkpoint(self) -> None:
        save = getattr(self.ctx, "save_strategy_state", None)
        if save is None:
            return
        checkpoint = self._checkpoint()
        if checkpoint == self._last_checkpoint:
            return
        exposure = bool(
            self.ctx.position
            or getattr(self.ctx, "order_pending", False)
            or self._pending_action is not None
            or self._transition_started_at is not None
            or self._recovery_reason is not None
        )
        if exposure or (
            self._checkpoint_task is not None and not self._checkpoint_task.done()
        ):
            self._queue_checkpoint(checkpoint)
            return
        try:
            await save(checkpoint)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.exception("Could not persist NIFTY previous-candle ATM checkpoint; retrying")
            self.ctx.log(
                f"checkpoint persistence delayed ({type(error).__name__}); "
                "risk management remains active"
            )
            self._queue_checkpoint(checkpoint)
            return
        self._last_checkpoint = checkpoint

    def _reset_day(self, day: date) -> None:
        self.day = day
        self.logical_direction = 0
        self._target_direction = 0
        self._previous_bar = None
        self._current_bar = None
        self._last_tick_at = None
        self._last_reversal_bar = None
        self._late_entry_at = None
        self._pending_action = None
        self._pending_direction = 0
        self._entry_position_before = 0
        self._transition_started_at = None
        self._last_action_at = None
        self._recovery_reason = None
        self._last_recovery_sync_at = None
        self._session_started = False
        self._finished = False
        self._halted = False
        self._halt_reason = None
        if isinstance(self.ctx, ATMOptionLegs):
            self.ctx.clear_held()

    def _halt(self, reason: str) -> None:
        if not self._halted:
            self.ctx.log(f"controlled recovery: {reason}")
        self._halted = True
        self._halt_reason = reason
        self._target_direction = 0

    async def on_tick(self, tick: Tick) -> None:
        if self._signal_option and tick.symbol != self._signal_option:
            return
        now = tick.at.astimezone(IST)
        if now.time() < MARKET_OPEN:
            return
        late_start = (
            isinstance(self.ctx, ATMOptionLegs)
            and now.date() == self._started_at.date()
            and MARKET_OPEN < self._started_at.time() < SQUARE_OFF
        )
        if late_start and now < self._started_at:
            return
        if self.day != now.date():
            if isinstance(self.ctx, ATMOptionLegs) and (
                self.ctx.positions or getattr(self.ctx, "order_pending", False)
            ):
                self._halt("overnight option exposure found; flattening")
                self._target_direction = 0
                await self._drive_execution(now)
                await self._save_checkpoint()
                return
            if self._recovery_reason is not None:
                self._target_direction = 0
                await self._drive_execution(now)
                if self._recovery_reason is not None:
                    return
            self._reset_day(now.date())

        if now.time() >= SQUARE_OFF:
            await self._begin_square_off(now)
            return
        if isinstance(self.ctx, ATMOptionLegs):
            self.ctx.schedule_preselection(float(tick.price), now.date())

        # A close can settle between ticks. Apply this tick's signal before opening its replacement.
        reversed_direction = await self._observe_live_tick(tick, now, late_start)
        recovering = self._recovery_reason is not None
        await self._drive_execution(now, trace_started=reversed_direction)
        if reversed_direction or (recovering and self._recovery_reason is None):
            await self._save_checkpoint()
        if reversed_direction:
            await asyncio.sleep(0)

    async def _observe_live_tick(self, tick: Tick, now: datetime, late_start: bool) -> bool:
        if self._halted or self._finished:
            await self._save_checkpoint()
            return False

        bar_start = self._bar_start(now)
        if self._current_bar is None:
            # The first trade in an option minute can print well after the clock boundary.
            opening_window = ONE_MINUTE if self._signal_option else OPEN_EDGE
            if not late_start and (bar_start.time() != MARKET_OPEN or now - bar_start > opening_window):
                self._halt("the complete 09:15 reference candle was not observed")
                await self._drive_execution(now)
                await self._save_checkpoint()
                return False
            self._current_bar = _LiveBar.from_tick(bar_start, tick.price)
            self._last_tick_at = now
            if late_start:
                self._late_entry_at = now
                await self._enter_initial_long(now)
            return False

        last_tick = self._last_tick_at
        if bar_start < self._current_bar.start or (last_tick is not None and now < last_tick):
            return False
        if (
            self._bar_duration > ONE_MINUTE and last_tick is not None
            and now - last_tick > ONE_MINUTE
            and now >= last_tick.replace(second=0, microsecond=0) + 2 * ONE_MINUTE
        ):
            self._halt("a full minute of signal ticks is missing from the candle" if self._signal_option
                       else "a full minute of NIFTY ticks is missing from the candle")
            await self._drive_execution(now)
            await self._save_checkpoint()
            return False

        if bar_start > self._current_bar.start:
            previous_start = self._current_bar.start
            continuous = (
                bar_start - previous_start == self._bar_duration
                and last_tick is not None
                and (
                    self._signal_option is not None or (
                        timedelta(0) <= bar_start - last_tick <= OPEN_EDGE
                        and timedelta(0) <= now - bar_start <= OPEN_EDGE
                    )
                )
            )
            if not continuous:
                self._halt("a complete signal candle was not observed" if self._signal_option
                           else "a complete NIFTY candle was not observed")
                await self._drive_execution(now)
                await self._save_checkpoint()
                return False
            # A candle joined mid-bar cannot supply the next complete reference.
            if self._late_entry_at is None or self._late_entry_at - previous_start <= OPEN_EDGE:
                self._previous_bar = self._current_bar
            self._late_entry_at = None
            self._current_bar = _LiveBar.from_tick(bar_start, tick.price)
            self._last_tick_at = now
            if not self._session_started:
                if previous_start.time() != MARKET_OPEN:
                    self._halt("the initial entry at the second candle open was missed")
                    await self._save_checkpoint()
                    return False
                await self._enter_initial_long(now)
        else:
            self._current_bar.add(tick.price)
            self._last_tick_at = now

        if not self._session_started or self._previous_bar is None:
            return False
        if not self._can_reverse_in_live_bar(bar_start):
            return False

        trigger: float | None = None
        next_direction = 0
        if self.logical_direction > 0:
            trigger = self._previous_bar.low - PENETRATION_POINTS
            if float(tick.price) <= trigger:
                next_direction = -1
        elif self.logical_direction < 0:
            trigger = self._previous_bar.high + PENETRATION_POINTS
            if float(tick.price) >= trigger:
                next_direction = 1
        if not next_direction:
            return False

        self.logical_direction = next_direction
        self._target_direction = next_direction
        self._last_reversal_bar = bar_start
        if self._transition_started_at is None:
            self._transition_started_at = now
        trace = getattr(self.ctx, "start_execution_trace", None)
        if trace is not None:
            trace("exit" if not self._signal_option or self.ctx.position else "entry")
        self.ctx.log(
            f"{self._signal_option or 'NIFTY'} reversal to "
            f"{'LONG' if next_direction > 0 else 'SHORT'} at "
            f"{tick.price:.2f}; previous-candle trigger {trigger:.2f}"
        )
        return True

    def _can_reverse_in_live_bar(self, bar_start: datetime) -> bool:
        if not self._limit_five_minute_reversals or self._last_reversal_bar is None:
            return True
        if self._last_reversal_bar == bar_start or self._transition_started_at is not None:
            return False
        # A reversal submitted near a boundary can fill in the next candle.
        # Count that fill before accepting another reversal in the destination candle.
        entry_at = getattr(self.ctx, "entry_fill_at", None)
        return entry_at is None or self._bar_start(entry_at.astimezone(IST)) != bar_start

    async def _enter_initial_long(self, now: datetime) -> None:
        self.logical_direction = 1
        self._target_direction = 1
        self._session_started = True
        self._transition_started_at = now
        trace = getattr(self.ctx, "start_execution_trace", None)
        if trace is not None:
            trace()
        await self._drive_execution(now, trace_started=True)
        # Let the crash-safe runner prepare the submission before checkpoint I/O.
        await self._save_checkpoint()
        await asyncio.sleep(0)

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if self.day == now.date() and now.time() >= SQUARE_OFF:
            await self._begin_square_off(now)
            return
        if isinstance(self.ctx, ATMOptionLegs):
            await self._drive_execution(now)
        await self._save_checkpoint()

    async def _begin_square_off(self, now: datetime) -> None:
        if not self._finished:
            self._finished = True
            self._target_direction = 0
            self._transition_started_at = now
            self._last_action_at = None
        await self._drive_execution(now)
        await self._save_checkpoint()
        await asyncio.sleep(0)

    def _begin_execution_recovery(self, reason: str, *, skip_entry: bool = False) -> None:
        if self._recovery_reason is None:
            self.ctx.log(f"controlled recovery: {reason}")
            self._recovery_reason = reason
        if skip_entry:
            self._target_direction = 0

    async def _recover_execution(self, now: datetime, reason: str) -> bool:
        blocked_before_submission = (
            reason == ENTRY_LEDGER_PAUSED
            and not (self.ctx.order_pending or self.ctx.position or self.ctx.positions)
        )
        if blocked_before_submission:
            if not self.ctx.trade_ledger_ready:
                return False
        else:
            last_sync = self._last_recovery_sync_at
            if last_sync is not None and now - last_sync < RECOVERY_SYNC_INTERVAL:
                return False
            self._last_recovery_sync_at = now
            if not await self.ctx.sync_execution():
                return False
        if self.ctx.order_pending:
            close_started_at = self._last_action_at or self._transition_started_at
            if close_started_at is not None and now - close_started_at >= self._close_timeout:
                await self.ctx.cancel_pending_close(reason)
            return False

        # The runner reprices any live protective close. After it becomes terminal, submit
        # only the remaining quantity of one owned position at a time.
        positions = self.ctx.positions
        if positions:
            symbol, quantity = next(iter(positions.items()))
            self._last_action_at = now
            await self.ctx.close_position(
                symbol, quantity, SQUARE_OFF_REASON if self._finished else reason,
            )
            return False

        self.ctx.clear_held()
        self._pending_action = None
        self._pending_direction = 0
        self._entry_position_before = 0
        self._last_action_at = None
        self._transition_started_at = now if self._target_direction else None
        self._recovery_reason = None
        self._last_recovery_sync_at = None
        self.ctx.log(
            "execution recovery complete: trade ledger caught up" if blocked_before_submission
            else "execution recovery complete: broker and ledger confirm strategy is flat"
        )
        return True

    async def _drive_execution(
        self, now: datetime, *, trace_started: bool = False,
    ) -> None:
        """Reverse the selected contract in one order, or switch ATM legs after a confirmed close."""
        if not isinstance(self.ctx, ATMOptionLegs):
            return
        now = now.astimezone(IST)
        for _ in range(6):
            if (
                self._pending_action == "exit"
                and self._transition_started_at is not None
                and now - self._transition_started_at >= self._close_timeout
            ):
                self._begin_execution_recovery("old option close timed out; syncing and retrying")
            if self._recovery_reason is not None:
                if not await self._recover_execution(now, self._recovery_reason):
                    return
                trace_started = False

            actual = _direction(self.ctx.position)
            pending = bool(getattr(self.ctx, "order_pending", False))

            if pending:
                if (
                    self._pending_action == "entry"
                    and self._pending_direction != self._target_direction
                ):
                    cancel = getattr(self.ctx, "cancel_pending_entry", None)
                    if cancel is not None:
                        if self._finished:
                            if (
                                self._last_action_at is not None
                                and now - self._last_action_at < EXIT_RETRY
                            ):
                                return
                            self._last_action_at = now
                        await cancel(
                            SQUARE_OFF_REASON if self._finished else
                            "Signal changed before the option entry filled"
                        )
                        if not self.ctx.order_pending:
                            continue
                return

            if self._pending_action == "entry":
                requested = self._pending_direction
                self._pending_action = None
                self._pending_direction = 0
                self._entry_position_before = 0
                if self._finished:
                    self._last_action_at = None
                    continue  # flatten any fills that raced the cutoff cancellation
                expected_quantity = self.ctx.expected_quantity
                if expected_quantity is not None and self._signal_option:
                    expected_quantity *= requested
                if (
                    actual == requested
                    and expected_quantity is not None
                    and self.ctx.positions == {self.ctx.held: expected_quantity}
                ):
                    self._last_action_at = None
                    if actual == self._target_direction:
                        self._transition_started_at = None
                        return
                    self._transition_started_at = now
                    continue
                self._begin_execution_recovery(
                    "Option entry did not fill the requested quantity; syncing and closing residuals",
                    skip_entry=self._target_direction == requested,
                )
                continue

            if self._pending_action == "exit":
                self._pending_action = None
                self._pending_direction = 0
                if not self.ctx.positions:
                    self.ctx.clear_held()
                    self._last_action_at = None
                    if self._target_direction and not self._halted and not self._finished:
                        continue
                    self._transition_started_at = None
                    return
                self._begin_execution_recovery("option close left a residual position")
                continue

            positions = self.ctx.positions
            held = self.ctx.held
            invalid_leg = (held != self._signal_option if self._signal_option
                           else positions.get(held, 0) <= 0)
            if positions and (len(positions) != 1 or held not in positions or invalid_leg):
                self._begin_execution_recovery("unexpected strategy positions; syncing and closing")
                continue

            if actual and actual == self._target_direction:
                if (
                    self.ctx.expected_quantity is not None
                    and self.ctx.actual_units != self.ctx.expected_quantity
                ):
                    self._begin_execution_recovery(
                        "live option quantity differs from the submitted quantity", skip_entry=True,
                    )
                    continue
                self._transition_started_at = None
                return

            reversing = bool(actual and self._signal_option and self._target_direction
                             and not self._halted and not self._finished)
            if actual and not reversing:
                if (
                    self._last_action_at is not None
                    and now - self._last_action_at < EXIT_RETRY
                ):
                    return
                if not trace_started:
                    trace = getattr(self.ctx, "start_execution_trace", None)
                    if trace is not None:
                        trace("exit")
                self._pending_action = "exit"
                self._pending_direction = self._target_direction
                self._last_action_at = now
                await self.ctx.exit(
                    SQUARE_OFF_REASON if self._finished else (
                        self._halt_reason
                        or ("close selected option" if self._signal_option else
                            f"close old ATM leg before {'CE' if self._target_direction > 0 else 'PE'}")
                    )
                )
                trace_started = False
                continue

            if not reversing:
                self.ctx.clear_held()
            if not self._target_direction or self._halted or self._finished:
                self._transition_started_at = None
                return
            if not trace_started:
                trace = getattr(self.ctx, "start_execution_trace", None)
                if trace is not None:
                    trace()
            spot = self.ctx.last_price
            if not spot:
                self._begin_execution_recovery(
                    "no live price was available for option entry", skip_entry=True,
                )
                continue
            self._pending_action = "entry"
            self._pending_direction = self._target_direction
            self._entry_position_before = positions[held] if reversing else 0
            self._last_action_at = now
            result = await self.ctx.open_direction(
                self._target_direction,
                float(spot),
                now.date(),
                "initial LONG" if self.logical_direction > 0 and self._last_reversal_bar is None
                else f"reversal to {'LONG' if self._target_direction > 0 else 'SHORT'}",
                position_before=self._entry_position_before,
            )
            if (
                self._last_reversal_bar is not None
                and not reversing
                and result is not None
                and result.outcome == "blocked"
                and result.message == ENTRY_LEDGER_PAUSED
            ):
                # This guard ran before submission. Keep the signal while the close settles.
                self._begin_execution_recovery(result.message)
                return
            trace_started = False

        self._halt("execution transition exceeded its bounded local state-machine steps")

    def backtest_candles(self, candles: Iterable[Candle]) -> Iterator[Candle]:
        """Group complete minutes on the live session anchor and keep raw cutoff prices."""
        if self._bar_duration == ONE_MINUTE:
            yield from candles
            return

        minutes: list[Candle] = []
        next_minute: datetime | None = None
        for candle in candles:
            minute = candle.start.astimezone(IST).replace(second=0, microsecond=0)
            if minute.time() < MARKET_OPEN:
                continue
            if minute.time() >= SQUARE_OFF:
                yield candle
                continue

            start = self._bar_start(minute)
            if minute == start:
                minutes = [candle]
            elif minutes and minute == next_minute:
                minutes.append(candle)
            else:
                minutes.clear()
                continue

            next_minute = minute + ONE_MINUTE
            if next_minute == start + self._bar_duration:
                yield _BacktestBar(
                    start, minutes[0].open, max(row.high for row in minutes),
                    min(row.low for row in minutes), minutes[-1].close,
                    sum(row.volume for row in minutes), tuple(minutes),
                )
                minutes.clear()

    async def _backtest_close_without_cutoff(self) -> None:
        previous = self._backtest_previous
        if previous is not None and self.ctx.position:
            await self.ctx.exit_at(
                float(previous.close), previous.start + self._bar_duration,
                "End of session at last complete candle close; cutoff quote unavailable",
                observed=True,
            )

    async def _backtest_reverse(self, direction: int, price: float, at: datetime) -> None:
        await self.ctx.exit_at(price, at, "previous-candle reversal", observed=True)
        self._backtest_direction = direction
        if direction > 0:
            await self.ctx.buy_at(price, at, "reversal LONG", observed=True)
        else:
            await self.ctx.sell_at(price, at, "reversal SHORT", observed=True)

    async def on_backtest_candle(self, candle: Candle) -> None:
        """Replay fills from the selected instrument's candles."""
        start = candle.start.astimezone(IST).replace(second=0, microsecond=0)
        if start.date() != self._backtest_day:
            await self._backtest_close_without_cutoff()
            self._backtest_day = start.date()
            self._backtest_previous = None
            self._backtest_direction = 0
            self._backtest_pending_direction = 0
            self._backtest_disabled = False

        if start.time() < MARKET_OPEN:
            return
        if start.time() >= SQUARE_OFF:
            if self.ctx.position:
                execution = self.ctx.execution_candles(candle)
                opening = execution[0] if execution else candle
                price = float(opening.open)
                self.ctx.mark(price, opening.start)
                await self.ctx.exit_at(
                    price, opening.start, SQUARE_OFF_REASON, observed=True,
                )
            self._backtest_direction = 0
            self._backtest_pending_direction = 0
            return
        self.ctx.mark(float(candle.open), start)

        if start.time() == MARKET_OPEN:
            self._backtest_previous = candle
            self.ctx.mark(float(candle.close), start)
            return

        previous = self._backtest_previous
        if (
            previous is None
            or start - previous.start.astimezone(IST).replace(second=0, microsecond=0)
            != self._bar_duration
        ):
            self._backtest_disabled = True
        if self._backtest_disabled:
            self._backtest_pending_direction = 0
            self._backtest_previous = candle
            self.ctx.mark(float(candle.close), start)
            return

        assert previous is not None
        minutes = candle.minutes if isinstance(candle, _BacktestBar) else (candle,)
        if not self._backtest_direction:
            if previous.start.astimezone(IST).time() != MARKET_OPEN:
                self._backtest_disabled = True
                self._backtest_previous = candle
                self.ctx.mark(float(candle.close), start)
                return
            self._backtest_direction = 1
            execution = self.ctx.execution_candles(minutes[0])
            opening = execution[0] if execution else minutes[0]
            await self.ctx.buy_at(
                float(opening.open), opening.start, f"initial LONG at the {start:%H:%M} open",
                observed=True,
            )

        # Keep the selected-timeframe reference fixed throughout this bar while
        # advancing the simulated direction after every observed minute crossing.
        down_trigger = float(previous.low) - PENETRATION_POINTS
        up_trigger = float(previous.high) + PENETRATION_POINTS
        reversal_used = False
        for minute in minutes:
            execution = self.ctx.execution_candles(minute)
            for sample in execution or (minute,):
                at = sample.start.astimezone(IST)
                open_price = float(sample.open)
                self.ctx.mark(open_price, at)
                if self._backtest_pending_direction:
                    await self._backtest_reverse(self._backtest_pending_direction, open_price, at)
                    self._backtest_pending_direction = 0
                    reversal_used = self._limit_five_minute_reversals
                if reversal_used:
                    self.ctx.mark(float(sample.close), at)
                    continue
                if self._backtest_direction > 0 and float(sample.low) <= down_trigger:
                    if execution:
                        self._backtest_pending_direction = -1
                    else:
                        await self._backtest_reverse(-1, min(open_price, down_trigger), at)
                        reversal_used = self._limit_five_minute_reversals
                elif self._backtest_direction < 0 and float(sample.high) >= up_trigger:
                    if execution:
                        self._backtest_pending_direction = 1
                    else:
                        await self._backtest_reverse(1, max(open_price, up_trigger), at)
                        reversal_used = self._limit_five_minute_reversals
                self.ctx.mark(float(sample.close), at)

        self._backtest_previous = candle

