"""NIFTY second-candle range breakout executed with 0.50-delta options.

Signals and protective levels are measured on NIFTY 50 spot. A bullish breakout
buys a call and a bearish breakout buys a put. CloudTrader evaluates the initial
stop, trailing stop, and target only from completed one-minute candles using the
same deterministic path as Strategy Tester. Trail ratchets stay in durable local
state; only an entry or eventual option exit is sent to the broker, with no hosted
stop, target, bracket, GTT, or OCO order.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from app.brokers import OrderError
from app.brokers.base import Candle, OptionContract, OptionGreeks
from app.orders.schemas import Product
from app.strategies.base import Strategy, Tick, before_market_open


IST = ZoneInfo("Asia/Kolkata")
log = logging.getLogger(__name__)
REFERENCE_FROM = time(9, 20)
REFERENCE_UNTIL = time(9, 24)
ENTRIES_FROM = time(9, 25)
FINAL_MINUTE = time(15, 29)
# Submit the live time exit while the option market can still execute/reprice it.
# Strategy Tester retains the PDF's exact 15:29 candle-close assumption.
LIVE_SQUARE_OFF = time(15, 29, 45)
HISTORY_RETRY = timedelta(seconds=5)
EXIT_RETRY = timedelta(seconds=5)
# A first received price is a defensible candle open only at the timestamped minute edge, or
# when it follows a continuously observed prior minute across that edge. Anything later is an
# unknown partial minute and is suppressed rather than mislabelled as a backtest gap.
OPEN_EDGE = timedelta(seconds=2)
# Keep the delta/contract selection warm off the trigger path. Refresh it every 30 seconds and
# allow a small grace period for an in-flight refresh, so a boundary touch can use the previous
# in-memory selection instead of waiting for the broker's option-chain REST response.
OPTION_SNAPSHOT_REFRESH_SECONDS = 30.0
OPTION_SNAPSHOT_FRESH_SECONDS = 35.0
OPTION_METADATA_RETRY_SECONDS = 5.0
# Repeated option-chain polling can exhaust a Standard FYERS daily data quota. Warm only when
# NIFTY is close enough to an armed boundary to trigger soon.
OPTION_SNAPSHOT_WARM_DISTANCE = 10.0
# Reserve most of FYERS Standard's 5,000 daily data requests for history, depth, recovery and
# other features. A real trigger may always refresh once synchronously after this warm budget.
OPTION_SNAPSHOT_WARM_MAX_PER_DAY = 900


def _minute_start(at: datetime) -> datetime:
    return at.astimezone(IST).replace(second=0, microsecond=0)


def _signed_delta_is_valid(row: OptionGreeks, kind: str) -> bool:
    return (kind == "CE" and 0 < row.delta <= 1) or (kind == "PE" and -1 <= row.delta < 0)


def pick_half_delta_contract(
    contracts: Sequence[OptionContract],
    rows: Sequence[OptionGreeks],
    kind: str,
    expiry: date,
    target_abs_delta: float = 0.50,
) -> tuple[OptionGreeks | None, OptionContract | None]:
    """Pick the listed, executable option closest to the requested signed delta."""
    listed = {
        contract.symbol: contract
        for contract in contracts
        if contract.kind == kind and contract.expiry == expiry
    }
    candidates = [
        row
        for row in rows
        if row.kind == kind
        and row.expiry == expiry
        and row.symbol in listed
        and _signed_delta_is_valid(row, kind)
        and (row.ask is None or row.ask > 0)
    ]
    if not candidates:
        return None, None

    def key(row: OptionGreeks) -> tuple[float, float, float, str]:
        spread = (
            (row.ask - row.bid) / row.ask
            if row.ask and row.bid is not None and row.bid > 0
            else float("inf")
        )
        return abs(abs(row.delta) - target_abs_delta), spread, row.strike, row.symbol

    greek = min(candidates, key=key)
    return greek, listed[greek.symbol]


@dataclass(frozen=True)
class _OptionSnapshot:
    contracts: tuple[OptionContract, ...]
    greeks_by_expiry: dict[date, tuple[OptionGreeks, ...]]
    loaded_at: float
    # Foreground refreshes deliberately fetch only the triggered expiry. Preserve the age of
    # every merged row so an older opposite-side result is never made to look fresh.
    loaded_at_by_expiry: dict[date, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.loaded_at_by_expiry:
            object.__setattr__(
                self, "loaded_at_by_expiry",
                {expiry: self.loaded_at for expiry in self.greeks_by_expiry},
            )


class HalfDeltaOptionLegs:
    """Translate signed NIFTY signals into long CE/PE option positions."""

    def __init__(self, ctx, target_abs_delta: float = 0.50) -> None:
        self._ctx = ctx
        self.target_abs_delta = target_abs_delta
        self.held = ctx.held_symbol
        self._contracts: tuple[OptionContract, ...] | None = None
        self._contracts_task: asyncio.Task[tuple[OptionContract, ...]] | None = None
        self._contracts_refresh_started_at: float | None = None
        self._option_snapshot: _OptionSnapshot | None = None
        self._snapshot_task: asyncio.Task[_OptionSnapshot] | None = None
        self._snapshot_background = False
        self._snapshot_target_expiries: set[date] = set()
        self._snapshot_dispatched_expiries: set[date] = set()
        self._snapshot_expiry_tasks: dict[date, asyncio.Task] = {}
        self._snapshot_refresh_started_at: float | None = None
        self._preselected_symbols: set[str] = set()

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def _refresh_held(self) -> str | None:
        """Recover the option symbol if a fill races cancellation or process recovery."""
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
            if quantity > 0 and symbol != primary and symbol.endswith(("CE", "PE"))
        ]
        if len(candidates) == 1:
            self.held = candidates[0]
        return self.held

    def warm_option_snapshot(self) -> None:
        """Start a rate-limited refresh without delaying the spot-tick handler."""
        if (not getattr(self._ctx, "entry_orders_available", True)
                or not hasattr(self._ctx, "option_greeks")):
            return
        loop = asyncio.get_running_loop()
        now = loop.time()
        snapshot = self._option_snapshot
        if snapshot is not None and 0 <= now - snapshot.loaded_at < OPTION_SNAPSHOT_REFRESH_SECONDS:
            return
        self._start_snapshot_refresh(now, background=True)

    def warm_option_contracts(self) -> None:
        """Preload the daily contract master without spending a live option-chain request."""
        if self._contracts is not None:
            return
        task = self._contracts_task
        if task is not None and not task.done():
            return
        now = asyncio.get_running_loop().time()
        if (
            self._contracts_refresh_started_at is not None
            and now - self._contracts_refresh_started_at < OPTION_METADATA_RETRY_SECONDS
        ):
            return
        self._contracts_refresh_started_at = now
        task = asyncio.create_task(
            self._load_option_contracts(), name="nifty-option-contract-metadata",
        )
        task.add_done_callback(self._consume_warmup_result)
        self._contracts_task = task

    async def _load_option_contracts(self) -> tuple[OptionContract, ...]:
        contracts = tuple(await self._ctx.option_contracts())
        self._contracts = contracts
        return contracts

    async def _get_option_contracts(self) -> tuple[OptionContract, ...]:
        if self._contracts is not None:
            return self._contracts
        task = self._contracts_task
        if task is not None and not task.done():
            return await task
        return await self._load_option_contracts()

    def invalidate_option_snapshot(self) -> None:
        """A new session may have a newly listed expiry; refresh its static metadata once."""
        for task in (self._contracts_task, self._snapshot_task):
            if task is not None and not task.done():
                task.cancel()
        self._contracts_task = None
        self._snapshot_task = None
        self._snapshot_background = False
        self._snapshot_target_expiries = set()
        self._snapshot_dispatched_expiries = set()
        self._snapshot_expiry_tasks = {}
        self._contracts = None
        self._contracts_refresh_started_at = None
        self._option_snapshot = None

    def _start_snapshot_refresh(
        self, now: float, *, force: bool = False, background: bool = False,
        required_expiry: date | None = None,
    ) -> asyncio.Task[_OptionSnapshot] | None:
        task = self._snapshot_task
        if task is not None and not task.done():
            return task
        warm_available = getattr(self._ctx, "option_chain_warm_available", None)
        if (
            background
            and warm_available is not None
            and not warm_available(OPTION_SNAPSHOT_WARM_MAX_PER_DAY)
        ):
            return None
        if (not force and self._snapshot_refresh_started_at is not None
                and now - self._snapshot_refresh_started_at < OPTION_SNAPSHOT_REFRESH_SECONDS):
            return None
        self._snapshot_refresh_started_at = now
        target_expiries: set[date] = set()
        dispatched_expiries: set[date] = set()
        expiry_tasks: dict[date, asyncio.Task] = {}
        task = asyncio.create_task(
            self._refresh_option_snapshot(
                background=background,
                required_expiry=required_expiry,
                target_expiries=target_expiries,
                dispatched_expiries=dispatched_expiries,
                expiry_tasks=expiry_tasks,
            ),
            name="nifty-half-delta-option-snapshot",
        )
        task.add_done_callback(self._consume_warmup_result)
        self._snapshot_task = task
        self._snapshot_background = background
        self._snapshot_target_expiries = target_expiries
        self._snapshot_dispatched_expiries = dispatched_expiries
        self._snapshot_expiry_tasks = expiry_tasks
        return task

    @staticmethod
    def _consume_warmup_result(task: asyncio.Task) -> None:
        if not task.cancelled():
            # A warm-up failure must not create an unhandled-task warning. A trigger retries the
            # stale snapshot synchronously and logs a user-facing skip if the broker still fails.
            task.exception()

    async def _refresh_option_snapshot(
        self,
        *,
        background: bool = False,
        required_expiry: date | None = None,
        target_expiries: set[date] | None = None,
        dispatched_expiries: set[date] | None = None,
        expiry_tasks: dict[date, asyncio.Task] | None = None,
    ) -> _OptionSnapshot:
        contracts = await self._get_option_contracts()
        today = datetime.now(IST).date()
        if required_expiry is None:
            expiries = {
                min(
                    contract.expiry
                    for contract in contracts
                    if contract.kind == kind and contract.expiry >= today
                )
                for kind in ("CE", "PE")
                if any(
                    contract.kind == kind and contract.expiry >= today
                    for contract in contracts
                )
            }
        else:
            expiries = {required_expiry}
        if target_expiries is not None:
            target_expiries.update(expiries)
        loop = asyncio.get_running_loop()

        async def load(expiry: date) -> tuple[date, tuple[OptionGreeks, ...], float]:
            warm = getattr(self._ctx, "warm_option_greeks", None) if background else None
            rows = tuple(
                await warm(
                    expiry,
                    OPTION_SNAPSHOT_WARM_MAX_PER_DAY,
                    (
                        (lambda: dispatched_expiries.add(expiry))
                        if dispatched_expiries is not None else None
                    ),
                )
                if warm is not None
                else await self._ctx.option_greeks(expiry)
            )
            observed = loop.time()
            self._merge_option_snapshot(contracts, expiry, rows, observed)
            await self._sync_preselected_option_subscriptions()
            return expiry, rows, observed

        tasks = {
            expiry: asyncio.create_task(load(expiry), name=f"nifty-option-expiry-{expiry}")
            for expiry in sorted(expiries)
        }
        if expiry_tasks is not None:
            expiry_tasks.update(tasks)
        loaded = await asyncio.gather(
            *tasks.values(), return_exceptions=True,
        )
        failures: list[BaseException] = []
        successful: list[tuple[date, tuple[OptionGreeks, ...], float]] = []
        for result in loaded:
            if isinstance(result, BaseException):
                failures.append(result)
            else:
                successful.append(result)
        # CE and PE normally share an expiry, but the contract master can expose different nearest
        # expiries. A failure for one must not discard a usable snapshot for the other side. Keep
        # the former all-failed behavior so a trigger never treats a wholly failed refresh as an
        # empty, fresh option chain.
        if failures and not successful:
            raise failures[0]
        # Every successful expiry is merged as soon as its own network call completes, so a
        # trigger can consume that side without waiting for an unrelated split expiry.
        if self._option_snapshot is None:  # pragma: no cover - success always merges above
            raise RuntimeError("option snapshot refresh produced no result")
        return self._option_snapshot

    def _merge_option_snapshot(
        self,
        contracts: tuple[OptionContract, ...],
        expiry: date,
        rows: tuple[OptionGreeks, ...],
        observed: float,
    ) -> None:
        prior = self._option_snapshot
        if prior is not None and prior.contracts == contracts:
            greeks_by_expiry = dict(prior.greeks_by_expiry)
            loaded_at_by_expiry = dict(prior.loaded_at_by_expiry)
        else:
            greeks_by_expiry = {}
            loaded_at_by_expiry = {}
        greeks_by_expiry[expiry] = rows
        loaded_at_by_expiry[expiry] = observed
        # Preserve each expiry's age when merging; the aggregate timestamp remains the oldest.
        self._option_snapshot = _OptionSnapshot(
            contracts,
            greeks_by_expiry,
            min(loaded_at_by_expiry.values()),
            loaded_at_by_expiry,
        )

    async def _sync_preselected_option_subscriptions(self) -> None:
        snapshot = self._option_snapshot
        if snapshot is None:
            return
        today = datetime.now(IST).date()
        selected: set[str] = set()
        for kind in ("CE", "PE"):
            expiries = sorted({
                contract.expiry
                for contract in snapshot.contracts
                if contract.kind == kind
                and contract.expiry >= today
                and contract.expiry in snapshot.greeks_by_expiry
            })
            if not expiries:
                continue
            expiry = expiries[0]
            _, contract = pick_half_delta_contract(
                snapshot.contracts,
                snapshot.greeks_by_expiry.get(expiry, ()),
                kind,
                expiry,
                self.target_abs_delta,
            )
            if contract is not None:
                selected.add(contract.symbol)
        if selected == self._preselected_symbols:
            return
        self._preselected_symbols = selected
        update = getattr(self._ctx, "preselect_option_symbols", None)
        if update is not None:
            await update(set(selected))

    async def _fresh_option_snapshot(self, required_expiry: date) -> _OptionSnapshot:
        loop = asyncio.get_running_loop()
        now = loop.time()
        snapshot = self._option_snapshot
        if snapshot is not None and required_expiry in snapshot.greeks_by_expiry:
            observed = snapshot.loaded_at_by_expiry.get(required_expiry, snapshot.loaded_at)
            if 0 <= now - observed <= OPTION_SNAPSHOT_FRESH_SECONDS:
                return snapshot

        task = self._snapshot_task
        if task is not None and not task.done():
            if not self._snapshot_background:
                return await task
            expiry_task = self._snapshot_expiry_tasks.get(required_expiry)
            if (
                expiry_task is not None
                and required_expiry in self._snapshot_dispatched_expiries
            ):
                # This expiry's network request has passed its durable permit. Await only that
                # child request, not the full two-expiry warm gather, then use its merged result.
                try:
                    await expiry_task
                except Exception:
                    # The spent warm request failed. Retry the real trigger through the unmetered
                    # foreground path below instead of sacrificing the entry.
                    pass
                else:
                    snapshot = self._option_snapshot
                    if snapshot is not None and required_expiry in snapshot.greeks_by_expiry:
                        observed = snapshot.loaded_at_by_expiry.get(
                            required_expiry, snapshot.loaded_at,
                        )
                        if 0 <= loop.time() - observed <= OPTION_SNAPSHOT_FRESH_SECONDS:
                            if len(self._snapshot_target_expiries) > 1:
                                # The trigger has the only side it needs. Stop unrelated split-
                                # expiry work so it cannot contend with entry pricing/order I/O.
                                task.cancel()
                                self._snapshot_task = None
                                self._snapshot_background = False
                                self._snapshot_target_expiries = set()
                                self._snapshot_dispatched_expiries = set()
                                self._snapshot_expiry_tasks = {}
                            return snapshot
            # A permit-blocked background refresh can delay an otherwise ready trigger. Cancel
            # its asyncio work and fetch only the triggered expiry below. Any
            # already-dispatched thread may finish, and its committed reservation remains spent.
            task.cancel()
            self._snapshot_task = None
            self._snapshot_background = False
            self._snapshot_target_expiries = set()
            self._snapshot_dispatched_expiries = set()
            self._snapshot_expiry_tasks = {}

        # A real trigger bypasses the warm quota and requests only its own expiry.
        task = self._start_snapshot_refresh(
            loop.time(), force=True, required_expiry=required_expiry,
        )
        if task is None:  # pragma: no cover - an active task was already handled above
            raise RuntimeError("option snapshot refresh could not be scheduled")
        return await task

    async def stop_option_snapshot_warmup(self) -> None:
        tasks = (self._contracts_task, self._snapshot_task)
        self._contracts_task = None
        self._snapshot_task = None
        self._snapshot_background = False
        self._snapshot_target_expiries = set()
        self._snapshot_dispatched_expiries = set()
        self._snapshot_expiry_tasks = {}
        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._preselected_symbols = set()
        update = getattr(self._ctx, "preselect_option_symbols", None)
        if update is not None:
            await update(set())

    @property
    def position(self) -> int:
        units = self._ctx.position
        held = self._refresh_held()
        return -units if units and held and held.endswith("PE") else units

    @property
    def last_fill_price(self) -> None:
        """Stops and targets use the NIFTY signal price, never option premium."""
        return None

    async def buy(
        self,
        quantity: int | None = None,
        reason: str | None = None,
        product: Product | None = None,
    ) -> None:
        if self.position < 0:
            await self.exit(reason, product)
        elif self.position == 0:
            await self._open("CE", reason, product)

    async def sell(
        self,
        quantity: int | None = None,
        reason: str | None = None,
        product: Product | None = None,
    ) -> None:
        if self.position > 0:
            await self.exit(reason, product)
        elif self.position == 0:
            await self._open("PE", reason, product)

    async def exit(
        self, reason: str | None = None, product: Product | None = None,
    ) -> None:
        held = self._refresh_held()
        if self._ctx.position and held:
            await self._ctx.sell(
                self._ctx.position,
                reason,
                symbol=held,
                product=product or Product.INTRADAY,
            )
        elif self._ctx.position:
            self._ctx.log(
                f"cannot flatten recovered option position yet: contract symbol unavailable; {reason}"
            )

    async def _open(
        self, kind: str, reason: str | None, product: Product | None = None,
    ) -> None:
        if not getattr(self._ctx, "entry_orders_available", True):
            return
        if not self._ctx.last_price:
            self._ctx.log(f"skipped ({reason}): no NIFTY spot price available")
            return
        today = datetime.now(IST).date()
        if not hasattr(self._ctx, "option_greeks"):
            self._ctx.log(f"skipped ({reason}): broker does not provide live option Greeks")
            return
        try:
            contracts = await self._get_option_contracts()
        except (OrderError, RuntimeError) as error:
            self._ctx.log(f"skipped ({reason}): option contracts unavailable ({error})")
            return
        expiries = sorted({
            contract.expiry
            for contract in contracts
            if contract.kind == kind and contract.expiry >= today
        })
        if not expiries:
            self._ctx.log(f"skipped ({reason}): no unexpired NIFTY {kind} contract")
            return
        expiry = expiries[0]
        try:
            snapshot = await self._fresh_option_snapshot(expiry)
        except (OrderError, RuntimeError) as error:
            self._ctx.log(f"skipped ({reason}): live option snapshot unavailable ({error})")
            return
        rows = snapshot.greeks_by_expiry.get(expiry, ())
        greek, contract = pick_half_delta_contract(
            contracts, rows, kind, expiry, self.target_abs_delta,
        )
        if greek is None or contract is None:
            signed = "+" if kind == "CE" else "-"
            self._ctx.log(
                f"skipped ({reason}): no listed {kind} with usable live Greeks near "
                f"{signed}{self.target_abs_delta:.2f} delta on {expiry:%d %b}"
            )
            return
        quantity = self._ctx.quantity // contract.lot * contract.lot
        if quantity == 0:
            self._ctx.log(
                f"skipped ({reason}): {self._ctx.quantity} units is less than one lot "
                f"of {contract.lot}"
            )
            return
        self.held = contract.symbol
        details = [f"delta {greek.delta:+.3f}"]
        if greek.iv is not None:
            details.append(f"IV {greek.iv:.2f}%")
        if greek.theta is not None:
            details.append(f"theta {greek.theta:.2f}/day")
        await self._ctx.buy(
            quantity,
            (
                f"{reason}; {kind} {contract.strike:g} {contract.expiry:%d %b}; "
                f"{', '.join(details)}; target |delta| {self.target_abs_delta:.2f}"
            ),
            symbol=contract.symbol,
            product=product or Product.INTRADAY,
        )


@dataclass(frozen=True)
class _Breakout:
    direction: int
    entry: float
    fill_mode: str
    remaining_path: tuple[float, ...]


class NiftySecondCandleBreakoutOptions(Strategy):
    checkpoint_version = 8
    name = "nifty_second_candle_breakout_options"
    description = (
        "NIFTY 09:20-09:24 fixed-range breakout with repeated armed touch/cross entries, a "
        "strict close-inside re-arm, an SL17 with +5 activation and a 5-point "
        "candle-driven trail, plus a 200-point safety target, executed with "
        "0.50-delta long options."
    )
    tags = ("NIFTY", "1-minute", "Second candle", "0.50 delta", "In-memory trail")
    timeframes = ("1m",)
    default_timeframe = "1m"
    capital_sizing = False
    reconcile_option_positions = True
    resume_pending_option_entries = False
    low_latency_option_pricing = True
    low_latency_order_submission = True
    clock_interval = 1.0
    backtest_note = (
        "Strategy Tester reproduces the supplied one-minute NIFTY spot rules and reports "
        "NIFTY points x quantity, not historical option-premium P&L. Live stop, trail, and "
        "target decisions use the same completed-candle OHLC path, then sell the held option."
    )

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        stop_points: float = Field(17, gt=0, description="Initial stop in NIFTY spot points")
        trail_activation_points: float = Field(
            5, gt=0, description="Favorable NIFTY points required to activate the trail",
        )
        trail_distance_points: float = Field(
            5, gt=0, description="NIFTY points between the best price and active trail",
        )
        target_points: float = Field(200, gt=0, description="Safety target in NIFTY spot points")
        target_abs_delta: float = Field(
            0.50, gt=0, lt=1, description="Absolute live delta for the CE/PE entry",
        )

    @classmethod
    def rules(cls, p: "NiftySecondCandleBreakoutOptions.Params") -> list[dict]:
        return [
            {"kind": "filter", "title": "Freeze the second candle", "conditions": [
                "Use all five one-minute NIFTY spot candles from 09:20 through 09:24 IST",
                "A missing, duplicate, or out-of-order reference minute disables that session",
                "Freeze their highest high and lowest low for the whole session",
                "Entries are allowed from 09:25 through 15:28; only one position may be open",
                "At 09:25 both BUY and SELL start armed",
                "Thereafter, the immediately completed minute controls both sides for the next minute",
                "Both arm only when Reference Low < close < Reference High; equality/outside disarms both",
                "Wicks do not affect arming, and the close rule is evaluated while a trade is open",
            ]},
            {"kind": "entry_long", "title": "Buy a 0.50-delta call (CE)", "conditions": [
                "While flat and long is armed, NIFTY spot touches or crosses the fixed high",
                f"Buy the nearest-expiry listed CE closest to +{p.target_abs_delta:.2f} delta "
                f"from a live snapshot no more than {OPTION_SNAPSHOT_FRESH_SECONDS:g}s old",
                "Use the shared close-inside armed state set by the immediately completed minute",
            ]},
            {"kind": "entry_short", "title": "Buy a 0.50-delta put (PE)", "conditions": [
                "While flat and short is armed, NIFTY spot touches or crosses the fixed low",
                f"Buy the nearest-expiry listed PE closest to -{p.target_abs_delta:.2f} delta "
                f"from a live snapshot no more than {OPTION_SNAPSHOT_FRESH_SECONDS:g}s old",
                "Use the shared close-inside armed state set by the immediately completed minute",
            ]},
            {"kind": "risk", "title": "Candle-driven in-memory SL and trail", "conditions": [
                f"Initial NIFTY stop is {p.stop_points:g} points from the logical breakout entry",
                f"After {p.trail_activation_points:g} favorable points, move the stop to at "
                f"least breakeven and trail {p.trail_distance_points:g} points behind the "
                "best price",
                "The stop only tightens; each ratchet stays in durable memory and sends no "
                "broker order",
                f"NIFTY target is {p.target_points:g} points from the logical breakout entry",
                "Evaluate SL/trail/TP only on completed one-minute OHLC paths, never spot ticks",
                "CloudTrader sends only the eventual option exit; no broker bracket/GTT/OCO",
                "No partial exit, daily P&L cap, or strategy trade-count cap",
            ]},
            {"kind": "exit", "title": "Exit and re-entry", "conditions": [
                "Bull/flat path is Open-Low-High-Close; bear path is Open-High-Low-Close",
                "Adverse stop gaps fill at open; favorable target gaps are capped at target",
                "Favorable gaps ratchet immediately; on an older position, any whole-bar reach "
                "of the post-open stop exits there before TP or later intrabar ratchets",
                "If that post-open stop is unreachable but TP is reachable, exit at TP before "
                "traversing the remaining OHLC path",
                "The trail may activate, ratchet, and stop within one completed minute",
                "No re-entry in the minute in which a position exits",
                "No new entry during 15:29; Strategy Tester exits at its close",
                "Live CloudTrader submits the time exit at 15:29:45 so it remains executable",
            ]},
        ]

    async def on_start(self) -> None:
        if hasattr(self.ctx, "option_contracts"):
            self.ctx = HalfDeltaOptionLegs(self.ctx, self.params.target_abs_delta)
        self.day: date | None = None
        self.reference_high: float | None = None
        self.reference_low: float | None = None
        self.long_armed = True
        self.short_armed = True
        self._last_completed_minute: datetime | None = None
        self._history_retry_at: datetime | None = None
        self._direction = 0
        self.entry_price: float | None = None
        self.stop: float | None = None
        self.target: float | None = None
        self.best_price: float | None = None
        self.trail_active = False
        self._entry_pending_direction = 0
        self._entry_minute: datetime | None = None
        self._entry_filled_minute: datetime | None = None
        self._last_exit_minute: datetime | None = None
        self._exit_sent_at: datetime | None = None
        self._exit_reason: str | None = None
        self._cancel_only = False
        self._observed_minute: datetime | None = None
        self._skip_entry_minute: datetime | None = None
        self._last_tick_at: datetime | None = None
        self._minute_prices: list[float] = []
        self._minute_scan_index = 0
        self._last_checkpoint: dict | None = None
        self._checkpoint_pending: dict | None = None
        self._checkpoint_task: asyncio.Task | None = None
        self._checkpoint_stopping = False
        self._reference_rows: list[Candle] = []
        self._reference_checked = False
        self._reference_invalid = False

        restored = self._restore_checkpoint()
        self._last_checkpoint = self._checkpoint() if restored else None
        actual = 1 if self.ctx.position > 0 else -1 if self.ctx.position < 0 else 0
        pending_order = bool(getattr(self.ctx, "order_pending", False))
        if actual and (not restored or self._risk_state_incompatible(actual)):
            restored = await self._try_recover_entry_risk_state(
                actual, datetime.now(IST),
            )
            actual = 1 if self.ctx.position > 0 else -1 if self.ctx.position < 0 else 0
            pending_order = bool(getattr(self.ctx, "order_pending", False))
        if restored and self._cancel_only:
            self._exit_sent_at = None
            await self._request_exit(
                datetime.now(IST),
                self._exit_reason or "resume cancel-only option containment",
            )
            return
        if pending_order:
            if not restored:
                await self._contain_uncheckpointed_pending()
                return
            if self._entry_pending_direction:
                await self._contain_pending_entry(
                    self._exit_reason
                    or "pending option entry recovered after restart; cancel and flatten"
                )
                return
            elif self._exit_reason is None:
                await self._contain_uncheckpointed_pending()
                return
        if actual:
            if not restored:
                await self._contain_uncheckpointed_position(
                    "option position recovered without compatible cloud risk state; flattening"
                )
                return
            if self._risk_state_incompatible(actual):
                await self._contain_uncheckpointed_position(
                    "recovered option position has incompatible cloud risk state after "
                    "recovery; flattening"
                )
                return
            if self._exit_reason is not None:
                self._exit_sent_at = None
                await self._request_exit(datetime.now(IST), self._exit_reason)
                return
        elif restored and not pending_order:
            self._clear_trade()

    async def on_stop(self) -> None:
        if isinstance(self.ctx, HalfDeltaOptionLegs):
            await self.ctx.stop_option_snapshot_warmup()
        self._checkpoint_stopping = True
        task, self._checkpoint_task = self._checkpoint_task, None
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
            except asyncio.TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def _contain_uncheckpointed_pending(self) -> None:
        """Keep an orphaned broker order managed while cancelling/flattening it.

        Raising from ``on_start`` would prevent the runner from resuming the option chaser and
        order callbacks. Reconstruct only the contract direction, persist a cancel-only state,
        and stay alive until every possible fill is flat.
        """
        await self._contain_pending_entry(
            "unsafe pending option order recovered without checkpoint; cancel and flatten"
        )

    async def _contain_pending_entry(self, reason: str) -> None:
        held = self.ctx._refresh_held() if isinstance(self.ctx, HalfDeltaOptionLegs) else None
        now = datetime.now(IST)
        if held and held.endswith(("CE", "PE")):
            self._direction = -1 if held.endswith("PE") else 1
            self._entry_pending_direction = self._direction
        self._entry_minute = self._entry_minute or _minute_start(now)
        self._cancel_only = True
        self._exit_reason = reason
        self._exit_sent_at = None
        self._last_exit_minute = self._last_exit_minute or _minute_start(now)
        await self._save_checkpoint()
        await self._request_exit(now, self._exit_reason)

    async def _contain_uncheckpointed_position(self, reason: str) -> None:
        held = self.ctx._refresh_held() if isinstance(self.ctx, HalfDeltaOptionLegs) else None
        if not held or not held.endswith(("CE", "PE")):
            raise RuntimeError(
                "broker option position exists but its contract symbol cannot be recovered safely"
            )
        now = datetime.now(IST)
        self._direction = -1 if held.endswith("PE") else 1
        filled_at = getattr(self.ctx, "entry_fill_at", None) or now
        self._entry_minute = self._entry_minute or _minute_start(filled_at)
        self._entry_filled_minute = self._entry_filled_minute or _minute_start(filled_at)
        self._entry_pending_direction = 0
        self._cancel_only = False
        self._exit_reason = reason
        self._exit_sent_at = None
        self._last_exit_minute = self._last_exit_minute or _minute_start(now)
        await self._save_checkpoint()
        await self._request_exit(now, reason)

    # ---------- durable state ----------

    def _checkpoint(self) -> dict:
        return {
            "version": self.checkpoint_version,
            "strategy": self.name,
            "bar_seconds": self.bar_seconds,
            "params": self.params.model_dump(mode="json"),
            "day": self.day.isoformat() if self.day else None,
            "reference_high": self.reference_high,
            "reference_low": self.reference_low,
            "reference_invalid": self._reference_invalid,
            "long_armed": self.long_armed,
            "short_armed": self.short_armed,
            "last_completed_minute": (
                self._last_completed_minute.isoformat() if self._last_completed_minute else None
            ),
            "direction": self._direction,
            "entry_price": self.entry_price,
            "stop": self.stop,
            "target": self.target,
            "best_price": self.best_price,
            "trail_active": self.trail_active,
            "entry_pending_direction": self._entry_pending_direction,
            "entry_minute": self._entry_minute.isoformat() if self._entry_minute else None,
            "entry_filled_minute": (
                self._entry_filled_minute.isoformat() if self._entry_filled_minute else None
            ),
            "last_exit_minute": (
                self._last_exit_minute.isoformat() if self._last_exit_minute else None
            ),
            "exit_sent_at": self._exit_sent_at.isoformat() if self._exit_sent_at else None,
            "exit_reason": self._exit_reason,
            "cancel_only": self._cancel_only,
            "held_symbol": getattr(self.ctx, "held", None),
        }

    def submission_recovery_state(self) -> dict:
        """Immutable pre-send state used to recover protection for this exact entry."""
        risk = (self.entry_price, self.stop, self.target, self.best_price)
        held = getattr(self.ctx, "held", None)
        if (
            self._direction not in (-1, 1)
            or self._entry_pending_direction != self._direction
            or any(value is None for value in risk)
            or self._entry_minute is None
            or self._last_completed_minute is None
            or self.day is None
            or self.reference_high is None
            or self.reference_low is None
            or self._exit_reason is not None
            or self._cancel_only
            or not isinstance(held, str)
            or not held.endswith(("CE", "PE"))
            or (-1 if held.endswith("PE") else 1) != self._direction
        ):
            raise RuntimeError("entry risk state is incomplete; refusing broker submission")
        return self._checkpoint()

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
        }
        if any(state.get(key) != value for key, value in expected.items()):
            return False
        try:
            direction = int(state.get("direction", 0))
            pending = int(state.get("entry_pending_direction", 0))
            if direction not in (-1, 0, 1) or pending not in (-1, 0, 1):
                return False
            restored_day = date.fromisoformat(state["day"]) if state.get("day") else None
            reference_high = self._optional_float(state.get("reference_high"))
            reference_low = self._optional_float(state.get("reference_low"))
            if (reference_high is None) != (reference_low is None):
                return False
            if reference_high is not None and reference_high <= reference_low:
                return False
            reference_invalid = state.get("reference_invalid", False)
            if type(reference_invalid) is not bool:
                return False
            if reference_invalid and reference_high is not None:
                return False
            long_armed = state.get("long_armed")
            short_armed = state.get("short_armed")
            if (
                type(long_armed) is not bool
                or type(short_armed) is not bool
                or long_armed != short_armed
            ):
                return False
            last_completed_minute = self._optional_datetime(
                state.get("last_completed_minute")
            )
            entry_price = self._optional_float(state.get("entry_price"))
            stop = self._optional_float(state.get("stop"))
            target = self._optional_float(state.get("target"))
            best_price = self._optional_float(state.get("best_price"))
            trail_active = state.get("trail_active")
            if type(trail_active) is not bool:
                return False
            entry_minute = self._optional_datetime(state.get("entry_minute"))
            entry_filled_minute = self._optional_datetime(
                state.get("entry_filled_minute")
            )
            last_exit_minute = self._optional_datetime(state.get("last_exit_minute"))
            exit_sent_at = self._optional_datetime(state.get("exit_sent_at"))
            exit_reason = state.get("exit_reason") or None
            cancel_only = bool(state.get("cancel_only", False))
            risk_values = (entry_price, stop, target, best_price)
            has_risk = all(value is not None for value in risk_values)
            if any(value is not None for value in risk_values) and not has_risk:
                return False
            if has_risk:
                assert entry_price is not None
                assert stop is not None
                assert target is not None
                assert best_price is not None
                if not direction:
                    return False
                favorable = direction * (best_price - entry_price)
                if favorable < 0:
                    return False
                should_be_active = favorable >= self.params.trail_activation_points
                if trail_active != should_be_active:
                    return False
                initial_stop = entry_price - direction * self.params.stop_points
                expected_stop = initial_stop
                if trail_active:
                    candidate = best_price - direction * self.params.trail_distance_points
                    candidate = (
                        max(entry_price, candidate)
                        if direction > 0 else min(entry_price, candidate)
                    )
                    expected_stop = (
                        max(initial_stop, candidate)
                        if direction > 0 else min(initial_stop, candidate)
                    )
                expected_target = entry_price + direction * self.params.target_points
                if abs(stop - expected_stop) > 1e-8 or abs(target - expected_target) > 1e-8:
                    return False
            elif trail_active:
                return False
            elif direction and not (cancel_only or exit_reason):
                # Direction-only state is valid solely while containing an unsafe recovered order
                # or position. A normal logical trade must always carry the complete trail state.
                return False
            held = state.get("held_symbol")
            if held is not None and not isinstance(held, str):
                return False
            restored_held = None
            if isinstance(self.ctx, HalfDeltaOptionLegs):
                restored_by_runner = self.ctx.held
                if held and restored_by_runner and held != restored_by_runner:
                    return False
                restored_held = held or restored_by_runner
        except (KeyError, TypeError, ValueError):
            return False

        # Apply only after every field and the runner-restored option symbol have validated.
        # An incompatible checkpoint must leave the freshly initialized strategy untouched.
        self.day = restored_day
        self.reference_high = reference_high
        self.reference_low = reference_low
        self._reference_invalid = reference_invalid
        self.long_armed = long_armed
        self.short_armed = short_armed
        self._last_completed_minute = last_completed_minute
        self._direction = direction
        self.entry_price = entry_price
        self.stop = stop
        self.target = target
        self.best_price = best_price
        self.trail_active = trail_active
        self._entry_pending_direction = pending
        self._entry_minute = entry_minute
        self._entry_filled_minute = entry_filled_minute
        self._last_exit_minute = last_exit_minute
        self._exit_sent_at = exit_sent_at
        self._exit_reason = exit_reason
        self._cancel_only = cancel_only
        if isinstance(self.ctx, HalfDeltaOptionLegs):
            self.ctx.held = restored_held
        return True

    @staticmethod
    def _optional_float(value) -> float | None:
        return float(value) if value is not None else None

    @staticmethod
    def _optional_datetime(value) -> datetime | None:
        return datetime.fromisoformat(value) if value else None

    def _risk_state_incompatible(self, actual: int) -> bool:
        if self._exit_reason is not None or self._cancel_only:
            return False  # an existing protective/containment exit owns the position now
        incomplete = any(
            value is None
            for value in (self.entry_price, self.stop, self.target, self.best_price)
        )
        return self._direction != actual or (
            incomplete and self._exit_reason is None
        )

    async def _recover_entry_risk_state(self, actual: int, now: datetime) -> bool:
        """Restore and catch up the exact pre-send checkpoint for a late entry fill."""
        if self._exit_reason is not None or self._cancel_only:
            return False
        state = getattr(self.ctx, "recoverable_strategy_state", None)
        if not isinstance(state, dict):
            return False
        entry_order_pending = bool(
            getattr(
                self.ctx,
                "entry_order_pending",
                getattr(self.ctx, "order_pending", False),
            )
        )
        try:
            direction = int(state.get("direction", 0))
            pending = int(state.get("entry_pending_direction", 0))
            restored_day = date.fromisoformat(state["day"])
            entry_minute = self._optional_datetime(state.get("entry_minute"))
            last_completed = self._optional_datetime(
                state.get("last_completed_minute")
            )
        except (KeyError, TypeError, ValueError):
            return False
        current_minute = _minute_start(now)
        if (
            actual not in (-1, 1)
            or direction != actual
            or pending != actual
            or restored_day != now.date()
            or entry_minute is None
            or entry_minute.utcoffset() is None
            or entry_minute.date() != restored_day
            or entry_minute > current_minute
            or last_completed is None
            or last_completed.utcoffset() is None
            or last_completed.date() != restored_day
            or last_completed >= entry_minute
            or last_completed >= current_minute
            or state.get("reference_high") is None
            or state.get("reference_low") is None
            or state.get("exit_reason")
            or bool(state.get("cancel_only", False))
        ):
            return False
        if not self._restore_checkpoint(state):
            return False
        filled_at = getattr(self.ctx, "entry_fill_at", None) or now
        self._entry_filled_minute = _minute_start(filled_at)
        if not entry_order_pending:
            # Capture this before replay: a stop found below may submit an OPEN protective exit,
            # and that new pending order must never be mistaken for the original entry remainder.
            self._entry_pending_direction = 0
        self._history_retry_at = None
        await self._save_checkpoint()
        if not await self._sync_completed_minutes(now):
            self.ctx.log(
                "could not prove completed NIFTY history after restoring entry risk state"
            )
            return False
        self.ctx.log(
            f"restored entry risk state at {now:%H:%M:%S}; current stop {self.stop:.2f}"
        )
        return True

    async def _try_recover_entry_risk_state(self, actual: int, now: datetime) -> bool:
        """Turn every non-cancellation recovery failure into fail-closed containment."""
        try:
            return await self._recover_entry_risk_state(actual, now)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.exception("Entry risk-state recovery failed")
            self.ctx.log(
                f"entry risk-state recovery failed ({type(error).__name__}); flattening"
            )
            return False

    def _queue_checkpoint(self, checkpoint: dict | None = None) -> None:
        """Coalesce the newest checkpoint into a non-blocking, retrying writer."""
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
                            "Retrying NIFTY second-candle checkpoint (attempt %d)",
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

        task = asyncio.create_task(writer(), name="nifty-second-candle-checkpoint")
        self._checkpoint_task = task

        def finished(done: asyncio.Task) -> None:
            if self._checkpoint_task is done:
                self._checkpoint_task = None
            if not done.cancelled():
                try:
                    done.result()
                except Exception:
                    log.exception("NIFTY second-candle checkpoint writer stopped")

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
            or self._entry_pending_direction
            or self._cancel_only
            or self._exit_reason is not None
            or getattr(self.ctx, "order_pending", False)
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
            log.exception("Could not persist NIFTY second-candle checkpoint; retrying")
            self.ctx.log(
                f"checkpoint persistence delayed ({type(error).__name__}); "
                "risk management remains active"
            )
            self._queue_checkpoint(checkpoint)
            return
        self._last_checkpoint = checkpoint

    def _new_day(self, day: date) -> None:
        self.day = day
        self.reference_high = None
        self.reference_low = None
        self.long_armed = True
        self.short_armed = True
        self._last_completed_minute = None
        self._history_retry_at = None
        self._reference_rows = []
        self._reference_checked = False
        self._reference_invalid = False
        self._last_exit_minute = None
        self._observed_minute = None
        self._skip_entry_minute = None
        self._last_tick_at = None
        self._minute_prices = []
        self._minute_scan_index = 0
        if isinstance(self.ctx, HalfDeltaOptionLegs):
            self.ctx.invalidate_option_snapshot()
        self._clear_trade()

    def _clear_trade(self) -> None:
        self._direction = 0
        self.entry_price = None
        self.stop = None
        self.target = None
        self.best_price = None
        self.trail_active = False
        self._entry_pending_direction = 0
        self._entry_minute = None
        self._entry_filled_minute = None
        self._exit_sent_at = None
        self._exit_reason = None
        self._cancel_only = False
        if isinstance(self.ctx, HalfDeltaOptionLegs):
            self.ctx.held = None

    # ---------- live events ----------

    def _warm_option_snapshot(self, now: datetime) -> None:
        if (
            isinstance(self.ctx, HalfDeltaOptionLegs)
            and REFERENCE_FROM <= now.time() < FINAL_MINUTE
        ):
            self.ctx.warm_option_contracts()
        price = self._minute_prices[-1] if self._minute_prices else self.ctx.last_price
        close_to_armed_boundary = bool(
            price is not None
            and self.reference_high is not None
            and self.reference_low is not None
            and (
                (self.long_armed and max(0.0, self.reference_high - price)
                 <= OPTION_SNAPSHOT_WARM_DISTANCE)
                or (self.short_armed and max(0.0, price - self.reference_low)
                    <= OPTION_SNAPSHOT_WARM_DISTANCE)
            )
        )
        if (
            isinstance(self.ctx, HalfDeltaOptionLegs)
            and close_to_armed_boundary
            and not self.ctx.position
            and not self._entry_pending_direction
            and not self._cancel_only
            and not getattr(self.ctx, "order_pending", False)
            and ENTRIES_FROM <= now.time() < FINAL_MINUTE
        ):
            self.ctx.warm_option_snapshot()

    async def on_tick(self, tick: Tick) -> None:
        now = tick.at.astimezone(IST)
        if now.weekday() >= 5 or before_market_open(tick.at):
            return
        await self._roll_session(now)
        self._observe(now, tick.price)
        await self._reconcile_transitions(now)
        self._warm_option_snapshot(now)
        if self.ctx.position or self._entry_pending_direction or self._cancel_only:
            # Reconcile older completed candles before the new tick. After a reconnect, an
            # earlier stop must not lose to a target first seen in the current minute.
            if self.reference_high is not None and self.reference_low is not None:
                await self._sync_completed_minutes(now)
                await self._reconcile_transitions(now)
            if self.ctx.position or self._entry_pending_direction or self._cancel_only:
                await self._manage_live_price(tick.price, now)
                await self._reconcile_transitions(now)
                return
        if getattr(self.ctx, "order_pending", False):
            return
        if not await self._ensure_reference(now):
            return
        self._warm_option_snapshot(now)
        history_current = await self._sync_completed_minutes(now)
        await self._reconcile_transitions(now)
        if self.ctx.position:
            await self._manage_live_price(tick.price, now)
            return
        if not history_current or self._entry_pending_direction:
            return
        if not (ENTRIES_FROM <= now.time() < FINAL_MINUTE):
            return
        minute = _minute_start(now)
        if self._last_exit_minute == minute or self._skip_entry_minute == minute:
            return
        await self._maybe_enter(now)
        await self._reconcile_transitions(now)
        if self.ctx.position:
            await self._manage_live_price(tick.price, now)

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if now.weekday() >= 5 or now.time() < time(9, 15):
            return
        await self._roll_session(now)
        await self._reconcile_transitions(now)
        self._warm_option_snapshot(now)
        if (self.ctx.position or self._entry_pending_direction or self._cancel_only) and self.day != now.date():
            await self._request_exit(now, "overnight position found; flattening")
            return
        history_current = False
        if now.time() >= ENTRIES_FROM and await self._ensure_reference(now):
            self._warm_option_snapshot(now)
            history_current = await self._sync_completed_minutes(now)
        minute = _minute_start(now)
        if (
            history_current
            and not self.ctx.position
            and not self._entry_pending_direction
            and not self._cancel_only
            and not getattr(self.ctx, "order_pending", False)
            and ENTRIES_FROM <= now.time() < FINAL_MINUTE
            and self._observed_minute == minute
            and self._last_exit_minute != minute
            and self._skip_entry_minute != minute
        ):
            # A reference/history request may have gated the tick that crossed. The observed
            # minute path is retained, so the clock can apply that same tester trigger once the
            # required completed candles become available even if no new tick arrives.
            await self._maybe_enter(now)
            await self._reconcile_transitions(now)
        if (self.ctx.position or self._entry_pending_direction or self._cancel_only) and now.time() >= LIVE_SQUARE_OFF:
            await self._request_exit(now, "live end-of-day exit at 15:29:45")
        await self._retry_exit(now)
        await self._reconcile_transitions(now)

    async def _roll_session(self, now: datetime) -> None:
        if self.day == now.date():
            return
        if self.ctx.position or self._entry_pending_direction or self._cancel_only:
            await self._request_exit(now, "overnight position found after session change")
            if (self.ctx.position or self._entry_pending_direction or self._cancel_only
                    or getattr(self.ctx, "order_pending", False)):
                return
        self._new_day(now.date())
        await self._save_checkpoint()

    def _observe(self, now: datetime, price: float) -> None:
        minute = _minute_start(now)
        if minute != self._observed_minute:
            previous = self._observed_minute
            continuous_edge = (
                previous is not None
                and minute - previous == timedelta(minutes=1)
                and self._last_tick_at is not None
                and timedelta(0) <= minute - self._last_tick_at <= OPEN_EDGE
                and timedelta(0) <= now - minute <= OPEN_EDGE
            )
            timestamped_open = now.second == 0
            if not (timestamped_open or continuous_edge):
                # Starting/reconnecting part-way through a minute cannot establish its open or
                # which boundary crossed first. Do not manufacture a gap from a delayed tick.
                self._skip_entry_minute = minute
            else:
                self._skip_entry_minute = None
            self._minute_prices = [float(price)]
            self._minute_scan_index = 0
        else:
            self._minute_prices.append(float(price))
        self._observed_minute = minute
        self._last_tick_at = now

    async def _ensure_reference(self, now: datetime) -> bool:
        if self.reference_high is not None and self.reference_low is not None:
            return True
        if self._reference_invalid:
            return False
        if now.time() < ENTRIES_FROM:
            return False
        if self._history_retry_at is not None and now < self._history_retry_at:
            return False
        try:
            candles = await self.ctx.history("1", days=1)
        except OrderError as error:
            self._history_retry_at = now + HISTORY_RETRY
            self.ctx.log(f"second-candle history unavailable ({error}); retrying")
            return False
        expected = [
            datetime.combine(now.date(), REFERENCE_FROM, tzinfo=IST) + timedelta(minutes=index)
            for index in range(5)
        ]
        expected_set = set(expected)
        rows = [
            candle
            for candle in candles
            if candle.start.astimezone(IST).replace(second=0, microsecond=0) in expected_set
        ]
        starts = [
            candle.start.astimezone(IST).replace(second=0, microsecond=0)
            for candle in rows
        ]
        missing = [minute for minute in expected if minute not in starts]
        duplicates = sorted({minute for minute in starts if starts.count(minute) > 1})
        out_of_order = not missing and not duplicates and starts != expected
        if missing or duplicates or out_of_order:
            details: list[str] = []
            if missing:
                details.append(
                    "missing " + ", ".join(minute.strftime("%H:%M") for minute in missing)
                )
            if duplicates:
                details.append(
                    "duplicate "
                    + ", ".join(minute.strftime("%H:%M") for minute in duplicates)
                )
            if out_of_order:
                details.append("out of order")
            self._reference_invalid = True
            self._history_retry_at = None
            self.ctx.log(
                "session disabled: unusable 09:20-09:24 reference ("
                + "; ".join(details)
                + ")"
            )
            await self._save_checkpoint()
            return False
        high = max(float(row.high) for row in rows)
        low = min(float(row.low) for row in rows)
        if high <= low:
            self._reference_invalid = True
            self._history_retry_at = None
            self.ctx.log("session disabled: invalid second-candle range; high is not above low")
            await self._save_checkpoint()
            return False
        self.reference_high, self.reference_low = high, low
        self.long_armed = self.short_armed = True
        self._last_completed_minute = expected[-1]
        self._history_retry_at = None
        self.ctx.log(f"froze 09:20-09:24 NIFTY range: {low:.2f}-{high:.2f}")
        await self._save_checkpoint()
        return True

    async def _sync_completed_minutes(self, now: datetime) -> bool:
        if self.reference_high is None or self.reference_low is None:
            return False
        current = _minute_start(now)
        target = min(
            current - timedelta(minutes=1),
            datetime.combine(now.date(), FINAL_MINUTE, tzinfo=IST),
        )
        reference_end = datetime.combine(now.date(), REFERENCE_UNTIL, tzinfo=IST)
        if target <= reference_end:
            return True
        last = self._last_completed_minute or reference_end
        if last >= target:
            return True
        if self._history_retry_at is not None and now < self._history_retry_at:
            return False
        try:
            candles = await self.ctx.history("1", days=1)
        except OrderError as error:
            self._history_retry_at = now + HISTORY_RETRY
            self.ctx.log(f"completed minute history unavailable ({error}); retrying")
            return False
        by_start = {
            candle.start.astimezone(IST).replace(second=0, microsecond=0): candle
            for candle in candles
            if candle.start.astimezone(IST).date() == now.date()
        }
        starts: list[datetime] = []
        cursor = last + timedelta(minutes=1)
        while cursor <= target:
            starts.append(cursor)
            cursor += timedelta(minutes=1)
        missing = next((start for start in starts if start not in by_start), None)
        if missing is not None:
            self._history_retry_at = now + HISTORY_RETRY
            self.ctx.log(f"completed NIFTY minute {missing:%H:%M} not published yet; retrying")
            return False

        for start in starts:
            candle = by_start[start]
            logical_trade = bool(
                self._direction
                and (self.ctx.position or self._entry_pending_direction)
                and self._entry_minute is not None
                and self._exit_reason is None
            )
            outcome: tuple[float, str] | None = None
            if logical_trade and start == self._entry_minute:
                # The deterministic path separates prices before the breakout from prices after
                # it, so recovery can enforce an entry-minute TP/SL without treating a pre-entry
                # extreme as a hit.
                breakout = self._first_breakout(
                    self._path(candle),
                    self.reference_high,
                    self.reference_low,
                    self._direction > 0,
                    self._direction < 0,
                )
                if breakout is not None and breakout.direction == self._direction:
                    outcome = self._entry_path_exit(breakout.remaining_path)
            elif logical_trade and start > self._entry_minute:
                outcome = self._older_position_exit(candle)
            if outcome is not None:
                price, reason = outcome
                await self._request_exit(
                    now,
                    f"{reason} {price:.2f} detected from completed {start:%H:%M} NIFTY minute",
                    event_minute=start,
                )
            self._set_armed_from_close(candle.close)
            self._last_completed_minute = start
            if start.time() == FINAL_MINUTE and self.ctx.position:
                await self._request_exit(
                    now, "end of day after 15:29 close", event_minute=start,
                )
        self._history_retry_at = None
        await self._save_checkpoint()
        return True

    async def _maybe_enter(self, now: datetime) -> None:
        breakout = self._next_live_breakout()
        if breakout is None:
            return
        direction = breakout.direction
        mark_trace = getattr(self.ctx, "start_execution_trace", None)
        if mark_trace is not None:
            mark_trace()
        # One fill cancels both entry sides for the rest of this minute. The immediately
        # completed candle close will set their shared state again for the next minute.
        self.long_armed = self.short_armed = False
        self._install_trade(direction, breakout.entry, _minute_start(now))
        self._entry_pending_direction = direction
        reason = (
            f"{'long' if direction > 0 else 'short'} fresh cross; {breakout.fill_mode} entry "
            f"{breakout.entry:.2f}; in-memory stop {self.stop:.2f}; "
            f"safety target {self.target:.2f}"
        )
        if direction > 0:
            await self.ctx.buy(reason=reason, product=Product.INTRADAY)
        else:
            await self.ctx.sell(reason=reason, product=Product.INTRADAY)
        # The broker request is deliberately sent before this durable checkpoint. Reconciliation
        # can recover an accepted option order after a crash; keeping database I/O out of the
        # trigger-to-submit path is more important for this latency-sensitive strategy.
        await self._save_checkpoint()
        await asyncio.sleep(0)  # start the post-dispatch writer without waiting for its I/O
        # The buffered live ticks establish the armed touch/cross only. Risk is deliberately not
        # evaluated here: once this minute is complete, ``_sync_completed_minutes`` replays its
        # deterministic OHLC path exactly as Strategy Tester does.

    def _next_live_breakout(self) -> _Breakout | None:
        """Evaluate only prices appended since the previous live trigger check."""
        if (not self._minute_prices
                or self.reference_high is None or self.reference_low is None):
            return None

        prices = self._minute_prices
        high, low = self.reference_high, self.reference_low
        checked = min(self._minute_scan_index, len(prices))

        if checked == 0:
            opened = prices[0]
            if self.long_armed and opened >= high:
                self._minute_scan_index = len(prices)
                return _Breakout(
                    1, opened, "gap" if opened > high else "boundary", tuple(prices),
                )
            if self.short_armed and opened <= low:
                self._minute_scan_index = len(prices)
                return _Breakout(
                    -1, opened, "gap" if opened < low else "boundary", tuple(prices),
                )
            checked = 1

        for end_index in range(max(1, checked), len(prices)):
            start, end = prices[end_index - 1], prices[end_index]
            if end > start and self.long_armed and start < high <= end:
                self._minute_scan_index = len(prices)
                return _Breakout(
                    1, high, "boundary", (high,) + tuple(prices[end_index:]),
                )
            if end < start and self.short_armed and end <= low < start:
                self._minute_scan_index = len(prices)
                return _Breakout(
                    -1, low, "boundary", (low,) + tuple(prices[end_index:]),
                )

        self._minute_scan_index = len(prices)
        return None

    def _install_trade(self, direction: int, entry: float, minute: datetime) -> None:
        self._direction = direction
        self.entry_price = entry
        self.stop = entry - direction * self.params.stop_points
        self.target = entry + direction * self.params.target_points
        self.best_price = entry
        self.trail_active = False
        self._entry_minute = minute
        self._entry_filled_minute = None
        self._exit_sent_at = None
        self._exit_reason = None

    def _set_armed_from_close(self, close: float) -> None:
        """Set both entry sides for the next minute from one strict close-inside test."""
        if self.reference_high is None or self.reference_low is None:
            return
        armed = self.reference_low < float(close) < self.reference_high
        self.long_armed = self.short_armed = armed

    async def _manage_live_price(self, _price: float, now: datetime) -> None:
        """Handle time/retry duties without making tick-level risk decisions.

        The tick price is intentionally unused for protection. Completed broker candles are the sole
        live input to the shared stop/trail/target path engine, keeping live state transitions
        identical to Strategy Tester's one-minute assumptions.
        """
        if now.time() >= LIVE_SQUARE_OFF:
            await self._request_exit(now, "live end-of-day exit at 15:29:45")
            return
        if self._exit_reason is not None:
            await self._retry_exit(now)

    async def _request_exit(
        self, now: datetime, reason: str, event_minute: datetime | None = None,
    ) -> None:
        if not self.ctx.position and not self._entry_pending_direction and not self._cancel_only:
            return
        # Latch in memory before broker work. For this latency-first strategy the cancel/exit is
        # dispatched before checkpoint I/O; the runner independently persists the exact client-id
        # intent, while the coalescing checkpoint writer follows in the background.
        latched_now = False
        if self._exit_reason is None:
            self._exit_reason = reason
            self._last_exit_minute = event_minute or _minute_start(now)
            latched_now = True
            mark_trace = getattr(self.ctx, "start_execution_trace", None)
            if mark_trace is not None:
                mark_trace("exit")
        if getattr(self.ctx, "order_pending", False):
            if self._entry_pending_direction or self._cancel_only:
                if self._exit_sent_at is not None and now - self._exit_sent_at < EXIT_RETRY:
                    return
                self._exit_sent_at = now
                cancel = getattr(self.ctx, "cancel_pending_entry", None)
                if cancel is not None:
                    try:
                        await cancel(self._exit_reason)
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        self.ctx.log(
                            f"entry cancellation failed ({type(error).__name__}); retrying"
                        )
                await self._save_checkpoint()
                await asyncio.sleep(0)
            elif latched_now:
                # An exit is already live; only record the newly latched reason.
                await self._save_checkpoint()
            if getattr(self.ctx, "order_pending", False):
                return
            # Cancellation completed. Flatten a partial fill immediately instead of sharing
            # the cancellation attempt's retry cooldown.
            self._exit_sent_at = None
            if self.ctx.position and self._entry_filled_minute is None:
                filled_at = getattr(self.ctx, "entry_fill_at", None)
                self._entry_filled_minute = _minute_start(filled_at or now)
            self._entry_pending_direction = 0
            self._cancel_only = False
            await self._save_checkpoint()
        if not self.ctx.position:
            self._clear_trade()
            await self._save_checkpoint()
            discard_trace = getattr(self.ctx, "discard_execution_trace", None)
            if discard_trace is not None:
                discard_trace("exit")
            return
        if self._exit_sent_at is not None and now - self._exit_sent_at < EXIT_RETRY:
            if latched_now:
                await self._save_checkpoint()
            return
        self._exit_sent_at = now
        await self.ctx.exit(self._exit_reason, product=Product.INTRADAY)
        await self._save_checkpoint()
        await asyncio.sleep(0)  # broker is already live; start checkpoint I/O afterward

    async def _retry_exit(self, now: datetime) -> None:
        if (not self.ctx.position and not self._entry_pending_direction
                and not self._cancel_only) or self._exit_reason is None:
            return
        if (getattr(self.ctx, "order_pending", False)
                and not self._entry_pending_direction and not self._cancel_only):
            return
        if self._entry_pending_direction or self._cancel_only:
            await self._request_exit(now, self._exit_reason)
            return
        if self._exit_sent_at is None or now - self._exit_sent_at >= EXIT_RETRY:
            await self._request_exit(now, self._exit_reason)

    async def _reconcile_transitions(self, now: datetime) -> None:
        actual = 1 if self.ctx.position > 0 else -1 if self.ctx.position < 0 else 0
        if actual and self._risk_state_incompatible(actual):
            if not await self._try_recover_entry_risk_state(actual, now):
                await self._contain_uncheckpointed_position(
                    "live option position appeared without compatible cloud risk state; flattening"
                )
                return
            actual = 1 if self.ctx.position > 0 else -1 if self.ctx.position < 0 else 0
        if self._entry_pending_direction:
            if actual == self._entry_pending_direction:
                changed = False
                if self._entry_filled_minute is None:
                    filled_at = getattr(self.ctx, "entry_fill_at", None)
                    self._entry_filled_minute = _minute_start(filled_at or now)
                    changed = True
                if not getattr(self.ctx, "order_pending", False):
                    self._entry_pending_direction = 0
                    if self._exit_reason is not None:
                        self._exit_sent_at = None
                    changed = True
                if changed:
                    await self._save_checkpoint()
            elif actual and actual != self._entry_pending_direction:
                raise RuntimeError(
                    f"option fill direction {actual} differs from pending signal "
                    f"{self._entry_pending_direction}"
                )
            elif not getattr(self.ctx, "order_pending", False):
                self._clear_trade()
                await self._save_checkpoint()
        if self._exit_reason is not None and not actual and not getattr(self.ctx, "order_pending", False):
            self._clear_trade()
            await self._save_checkpoint()
        elif self._exit_reason is not None:
            await self._retry_exit(now)

    # ---------- exact one-minute Strategy Tester replay ----------

    @staticmethod
    def _path(candle: Candle) -> tuple[float, ...]:
        if candle.close >= candle.open:
            return float(candle.open), float(candle.low), float(candle.high), float(candle.close)
        return float(candle.open), float(candle.high), float(candle.low), float(candle.close)

    @staticmethod
    def _first_breakout(
        path: tuple[float, ...], high: float, low: float, long_armed: bool, short_armed: bool,
    ) -> _Breakout | None:
        opened = path[0]
        if long_armed and opened >= high:
            return _Breakout(1, opened, "gap" if opened > high else "boundary", path)
        if short_armed and opened <= low:
            return _Breakout(-1, opened, "gap" if opened < low else "boundary", path)
        for index, (start, end) in enumerate(zip(path, path[1:])):
            if end > start and long_armed and start < high <= end:
                return _Breakout(1, high, "boundary", (high,) + path[index + 1 :])
            if end < start and short_armed and end <= low < start:
                return _Breakout(-1, low, "boundary", (low,) + path[index + 1 :])
        return None

    def _stop_reason(self) -> str:
        return "trailing SL" if self.trail_active else "initial SL"

    def _ratchet_stop(self, price: float) -> None:
        """Advance the favorable extreme and tighten the in-memory stop, never loosen it."""
        if (
            not self._direction
            or self.entry_price is None
            or self.stop is None
            or self.best_price is None
        ):
            raise RuntimeError("open option position has incomplete trailing-stop state")
        price = float(price)
        old_stop = self.stop
        was_active = self.trail_active
        if self._direction > 0:
            self.best_price = max(self.best_price, price)
            if (
                not self.trail_active
                and self.best_price - self.entry_price >= self.params.trail_activation_points
            ):
                self.trail_active = True
            if self.trail_active:
                candidate = max(
                    self.entry_price,
                    self.best_price - self.params.trail_distance_points,
                )
                self.stop = max(self.stop, candidate)
        else:
            self.best_price = min(self.best_price, price)
            if (
                not self.trail_active
                and self.entry_price - self.best_price >= self.params.trail_activation_points
            ):
                self.trail_active = True
            if self.trail_active:
                candidate = min(
                    self.entry_price,
                    self.best_price + self.params.trail_distance_points,
                )
                self.stop = min(self.stop, candidate)
        if self.stop != old_stop:
            reason = "activation" if not was_active and self.trail_active else "ratchet"
            log_stop_change = getattr(self.ctx, "log", None)
            if log_stop_change is not None:
                log_stop_change(
                    f"in-memory stop change: old={old_stop:.2f}; new={self.stop:.2f}; "
                    f"best={self.best_price:.2f}; "
                    f"activation={self.params.trail_activation_points:g}; "
                    f"trail_active={str(self.trail_active).lower()}; reason={reason}"
                )

    def _trade_path_exit(
        self, path: tuple[float, ...], *, older_position: bool,
    ) -> tuple[float, str] | None:
        """Apply one deterministic OHLC path to the current trade and trailing state.

        Entry-bar paths begin at the logical fill and contain only the remaining assumed path.
        Older bars additionally apply the audited opening-gap rules, ratchet a favorable open,
        then test the resulting resting stop against the whole bar before TP. Only when neither
        resting level is reachable does the remaining OHLC path dynamically ratchet the stop.
        """
        if not path:
            return None
        if (
            not self._direction
            or self.entry_price is None
            or self.stop is None
            or self.target is None
            or self.best_price is None
        ):
            raise RuntimeError("open option position has incomplete stop/trail/target state")
        points = tuple(float(price) for price in path)

        if older_position:
            opened = points[0]
            pre_open_stop = self.stop
            if self._direction > 0:
                if opened <= pre_open_stop:
                    return opened, self._stop_reason()
                if opened >= self.target:
                    return self.target, "TP"
            else:
                if opened >= pre_open_stop:
                    return opened, self._stop_reason()
                if opened <= self.target:
                    return self.target, "TP"

            # A favorable opening gap ratchets first. The resulting current stop has priority
            # whenever it is reachable anywhere in the whole older bar. If it is not reachable,
            # an available target is next; only then may the path tighten the stop dynamically.
            self._ratchet_stop(opened)
            if self._direction > 0:
                resting_stop_hit = min(points) <= self.stop
                target_hit = max(points) >= self.target
            else:
                resting_stop_hit = max(points) >= self.stop
                target_hit = min(points) <= self.target
            if resting_stop_hit:
                return self.stop, self._stop_reason()
            if target_hit:
                return self.target, "TP"

        start = points[0]
        for end in points[1:]:
            if self._direction > 0:
                if end < start and end <= self.stop <= start:
                    return self.stop, self._stop_reason()
                if end > start:
                    if start <= self.target <= end:
                        return self.target, "TP"
                    self._ratchet_stop(end)
            else:
                if end > start and start <= self.stop <= end:
                    return self.stop, self._stop_reason()
                if end < start:
                    if end <= self.target <= start:
                        return self.target, "TP"
                    self._ratchet_stop(end)
            start = end
        return None

    def _entry_path_exit(self, remaining: tuple[float, ...]) -> tuple[float, str] | None:
        return self._trade_path_exit(remaining, older_position=False)

    def _older_position_exit(self, candle: Candle) -> tuple[float, str] | None:
        return self._trade_path_exit(self._path(candle), older_position=True)

    async def on_backtest_candle(self, candle: Candle) -> None:
        """Replay the PDF's deterministic one-minute OHLC ordering exactly."""
        start = candle.start.astimezone(IST).replace(second=0, microsecond=0)
        if start.date() != self.day:
            self._new_day(start.date())
        self.ctx.mark(float(candle.open), start)

        if REFERENCE_FROM <= start.time() <= REFERENCE_UNTIL:
            self._reference_rows.append(candle)
            self.ctx.mark(float(candle.close), start)
            return
        if not self._reference_checked and start.time() > REFERENCE_UNTIL:
            self._reference_checked = True
            expected = [
                datetime.combine(start.date(), REFERENCE_FROM, tzinfo=IST)
                + timedelta(minutes=index)
                for index in range(5)
            ]
            row_starts = [
                row.start.astimezone(IST).replace(second=0, microsecond=0)
                for row in self._reference_rows
            ]
            missing = [minute for minute in expected if minute not in row_starts]
            duplicates = sorted(
                {minute for minute in row_starts if row_starts.count(minute) > 1}
            )
            out_of_order = not missing and not duplicates and row_starts != expected
            if missing or duplicates or out_of_order:
                details = []
                if missing:
                    details.append(
                        "missing " + ", ".join(minute.strftime("%H:%M") for minute in missing)
                    )
                if duplicates:
                    details.append(
                        "duplicate "
                        + ", ".join(minute.strftime("%H:%M") for minute in sorted(duplicates))
                    )
                if out_of_order:
                    details.append("out of order")
                self._reference_invalid = True
                log.warning(
                    "Skipping %s %s backtest session: unusable 09:20-09:24 reference (%s)",
                    start.date().isoformat(), self.ctx.symbol, "; ".join(details),
                )
            else:
                rows = self._reference_rows
                reference_high = max(float(row.high) for row in rows)
                reference_low = min(float(row.low) for row in rows)
                if reference_high <= reference_low:
                    self._reference_invalid = True
                    log.warning(
                        "Skipping %s %s backtest session: invalid second-candle range; "
                        "high is not above low",
                        start.date().isoformat(), self.ctx.symbol,
                    )
                else:
                    self.reference_high = reference_high
                    self.reference_low = reference_low
                    self.long_armed = self.short_armed = True
                    self._last_completed_minute = expected[-1]
        if self.reference_high is None or self.reference_low is None:
            self.ctx.mark(float(candle.close), start)
            return
        if start.time() < ENTRIES_FROM or start.time() > FINAL_MINUTE:
            self.ctx.mark(float(candle.close), start)
            return

        exited = False
        if self.ctx.position:
            outcome = self._older_position_exit(candle)
            if outcome is not None:
                await self.ctx.exit_at(outcome[0], start, outcome[1])
                self._last_exit_minute = start
                self._clear_trade()
                exited = True

        if start.time() == FINAL_MINUTE:
            if self.ctx.position:
                await self.ctx.exit_at(float(candle.close), start, "EOD after 15:29 close")
                self._last_exit_minute = start
                self._clear_trade()
            self.ctx.mark(float(candle.close), start)
            self._set_armed_from_close(candle.close)
            self._last_completed_minute = start
            return

        if not self.ctx.position and not exited:
            breakout = self._first_breakout(
                self._path(candle),
                self.reference_high,
                self.reference_low,
                self.long_armed,
                self.short_armed,
            )
            if breakout is not None:
                self._install_trade(breakout.direction, breakout.entry, start)
                reason = (
                    f"{'long' if breakout.direction > 0 else 'short'} {breakout.fill_mode} "
                    f"entry {breakout.entry:.2f}; stop {self.stop:.2f}; target {self.target:.2f}"
                )
                if breakout.direction > 0:
                    await self.ctx.buy_at(breakout.entry, start, reason)
                else:
                    await self.ctx.sell_at(breakout.entry, start, reason)
                self.long_armed = self.short_armed = False
                if self.ctx.position:
                    outcome = self._entry_path_exit(breakout.remaining_path)
                    if outcome is not None:
                        await self.ctx.exit_at(outcome[0], start, outcome[1])
                        self._last_exit_minute = start
                        self._clear_trade()

        for price in self._path(candle)[1:]:
            self.ctx.mark(price, start)
        self._set_armed_from_close(candle.close)
        self._last_completed_minute = start
