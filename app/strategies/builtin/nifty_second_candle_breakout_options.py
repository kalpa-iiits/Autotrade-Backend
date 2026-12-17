"""NIFTY second-candle range breakout executed with 0.50-delta options.

Signals and protective levels are measured on NIFTY 50 spot. A bullish breakout
buys a call and a bearish breakout buys a put. CloudTrader evaluates the initial
stop, profit locks, and target on live NIFTY spot ticks. Completed candles drive
the entry reference and provide an OHLC fallback for unobserved minutes. Stop changes stay
in the strategy checkpoint. The broker receives the option entry and exit orders.
"""

from __future__ import annotations

import asyncio
import logging
from math import isfinite
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from app.brokers import OrderError
from app.brokers.base import Candle, OptionContract, OptionGreeks
from app.orders.schemas import Product
from app.strategies.instruments import option_side
from app.strategies.base import OptionEntryLimits, Strategy, Tick, before_market_open


IST = ZoneInfo("Asia/Kolkata")
log = logging.getLogger(__name__)
STOP_LOCK_TRIGGER = 80
STOP_LOCK_POINTS = 50
SECOND_LOCK_TRIGGER = 190
SECOND_LOCK_POINTS = 120
PREVIOUS_CHECKPOINT_VERSION = 9
ORIGINAL_SECOND_LOCK_CHECKPOINT_VERSION = 10
TRADING_CUTOFF = time(15, 10)
LAST_TRADING_MINUTE = time(15, 9)
TIME_EXIT_REASON = "end-of-day exit at 15:10 IST"
HISTORY_RETRY = timedelta(seconds=5)
EXIT_RETRY = timedelta(seconds=5)
# Keep the delta/contract selection warm off the trigger path. Refresh it every 30 seconds and
# allow a small grace period for an in-flight refresh, so a boundary touch can use the previous
# in-memory selection instead of waiting for the broker's option-chain REST response.
OPTION_SNAPSHOT_REFRESH_SECONDS = 30.0
OPTION_SNAPSHOT_FRESH_SECONDS = 35.0
OPTION_METADATA_RETRY_SECONDS = 5.0
# Leave room in the broker's daily allowance for other features. With one expiry,
# refreshing every 30 seconds for the entire session uses fewer than 750 calls.
OPTION_SNAPSHOT_WARM_MAX_PER_DAY = 900
OPTION_BBO_MAX_AGE_SECONDS = 1.0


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
    # CE and PE may have different expiries. A partial refresh keeps the original age
    # of any rows it could not replace.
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
        self._prepared_options: dict[str, tuple[OptionGreeks, OptionContract]] = {}
        self._verified_bbo_symbols: set[str] = set()
        self._snapshot_refresh_started_at: float | None = None
        self._preselected_symbols: set[str] = set()

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    @property
    def option_warmup_started(self) -> bool:
        return self._snapshot_refresh_started_at is not None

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
            if quantity > 0 and symbol != primary and option_side(symbol) is not None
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
        if self._snapshot_task is not None and not self._snapshot_task.done():
            return
        if (self._snapshot_refresh_started_at is not None
                and now - self._snapshot_refresh_started_at < OPTION_SNAPSHOT_REFRESH_SECONDS):
            return
        warm_available = getattr(self._ctx, "option_chain_warm_available", None)
        if warm_available is not None and not warm_available(OPTION_SNAPSHOT_WARM_MAX_PER_DAY):
            return
        self.warm_option_contracts()
        self._snapshot_refresh_started_at = now
        self._snapshot_task = asyncio.create_task(
            self._refresh_option_snapshot(), name="nifty-half-delta-option-snapshot",
        )
        self._snapshot_task.add_done_callback(self._consume_warmup_result)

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
        self._contracts = None
        self._contracts_refresh_started_at = None
        self._snapshot_refresh_started_at = None
        self._option_snapshot = None
        self._prepared_options.clear()
        self._verified_bbo_symbols.clear()

    @staticmethod
    def _consume_warmup_result(task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()

    async def _refresh_option_snapshot(self) -> _OptionSnapshot | None:
        contracts = await self._get_option_contracts()
        today = datetime.now(IST).date()
        nearest: dict[str, date] = {}
        for contract in contracts:
            if contract.expiry >= today and contract.kind in ("CE", "PE"):
                expiry = nearest.get(contract.kind, contract.expiry)
                nearest[contract.kind] = min(expiry, contract.expiry)
        if not nearest:
            return None

        warm = getattr(self._ctx, "warm_option_greeks", None)
        loop = asyncio.get_running_loop()

        async def load(expiry: date) -> tuple[date, tuple[OptionGreeks, ...], float]:
            rows = await (
                warm(expiry, OPTION_SNAPSHOT_WARM_MAX_PER_DAY)
                if warm is not None else self._ctx.option_greeks(expiry)
            )
            return expiry, tuple(rows), loop.time()

        loaded = await asyncio.gather(
            *(load(expiry) for expiry in sorted(set(nearest.values()))), return_exceptions=True,
        )
        successful = [result for result in loaded if not isinstance(result, BaseException)]
        if not successful:
            raise loaded[0]

        prior = self._option_snapshot
        rows_by_expiry = dict(prior.greeks_by_expiry) if prior is not None else {}
        times_by_expiry = dict(prior.loaded_at_by_expiry) if prior is not None else {}
        for expiry, rows, observed in successful:
            rows_by_expiry[expiry] = rows
            times_by_expiry[expiry] = observed

        # Build the selections before the trigger can use them, then request both legs together.
        prepared: dict[str, tuple[OptionGreeks, OptionContract]] = {}
        for kind, expiry in nearest.items():
            greek, contract = pick_half_delta_contract(
                contracts, rows_by_expiry.get(expiry, ()), kind, expiry, self.target_abs_delta,
            )
            if greek is not None and contract is not None:
                prepared[kind] = greek, contract
        selected = {contract.symbol for _, contract in prepared.values()}
        previous = self._preselected_symbols
        update = getattr(self._ctx, "preselect_option_symbols", None)
        if update is not None and selected - previous:
            if await update(selected | previous) is False:
                return None
        snapshot = _OptionSnapshot(
            contracts, rows_by_expiry, min(times_by_expiry.values()), times_by_expiry,
        )
        self._option_snapshot = snapshot
        self._prepared_options = prepared
        self._preselected_symbols = selected
        # Keep the old pair subscribed until new selection is available to the trigger.
        if update is not None and previous - selected:
            await update(selected)
        await self._observe_preselected_bbo(prepared)
        return snapshot

    async def _observe_preselected_bbo(
        self, prepared: dict[str, tuple[OptionGreeks, OptionContract]],
    ) -> None:
        """Report the first fresh two-sided WebSocket books for a prepared pair."""
        stream_quote = getattr(self._ctx, "stream_executable_quote", None)
        if stream_quote is None or not {"CE", "PE"} <= prepared.keys():
            return
        symbols = {contract.symbol for _, contract in prepared.values()}
        if symbols == self._verified_bbo_symbols:
            return
        for _ in range(15):
            books = []
            for kind in ("CE", "PE"):
                symbol = prepared[kind][1].symbol
                quote = await stream_quote(symbol, "BUY", OPTION_BBO_MAX_AGE_SECONDS)
                if quote is not None and quote.bid and quote.ask and 0 < quote.bid <= quote.ask:
                    books.append(f"{kind} {symbol} bid {quote.bid:g} ask {quote.ask:g}")
            if len(books) == 2:
                self._verified_bbo_symbols = symbols
                self._ctx.log("Broker WebSocket BBO ready | " + " | ".join(books))
                return
            await asyncio.sleep(0.2)

    async def stop_option_snapshot_warmup(self) -> None:
        tasks = self._contracts_task, self._snapshot_task
        self.invalidate_option_snapshot()
        await asyncio.gather(*(task for task in tasks if task is not None), return_exceptions=True)
        self._preselected_symbols.clear()
        update = getattr(self._ctx, "preselect_option_symbols", None)
        if update is not None:
            await update(set())

    @property
    def position(self) -> int:
        units = self._ctx.position
        held = self._refresh_held()
        return -units if units and held and option_side(held) == "PE" else units

    def signal_direction(self, symbol: str) -> int:
        return -1 if option_side(symbol) == "PE" else 1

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
        now = datetime.now(IST)
        if not hasattr(self._ctx, "option_greeks"):
            self._ctx.log(f"skipped ({reason}): broker does not provide live option Greeks")
            return
        option = self._prepared_options.get(kind)
        snapshot = self._option_snapshot
        if option is None or snapshot is None:
            self._ctx.log(f"skipped ({reason}): live option snapshot unavailable for {kind}")
            return
        greek, contract = option
        observed = snapshot.loaded_at_by_expiry.get(contract.expiry, snapshot.loaded_at)
        if (
            contract.expiry < now.date()
            or not 0 <= asyncio.get_running_loop().time() - observed <= OPTION_SNAPSHOT_FRESH_SECONDS
        ):
            self._ctx.log(f"skipped ({reason}): live option snapshot unavailable for {kind}")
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
            option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=OPTION_BBO_MAX_AGE_SECONDS * 1000,
                max_spread_pct=None,
                submit_before=datetime.combine(now.date(), TRADING_CUTOFF, tzinfo=IST),
                stream_only=True,
            ),
        )


@dataclass(frozen=True)
class _Breakout:
    direction: int
    entry: float
    fill_mode: str
    remaining_path: tuple[float, ...]


@dataclass(frozen=True)
class _PathExit:
    price: float
    reason: str
    remaining_path: tuple[float, ...]


class NiftySecondCandleBreakoutOptions(Strategy):
    checkpoint_version = ORIGINAL_SECOND_LOCK_CHECKPOINT_VERSION
    legacy_checkpoint_versions = (PREVIOUS_CHECKPOINT_VERSION,)
    second_lock_trigger = SECOND_LOCK_TRIGGER
    second_lock_points = SECOND_LOCK_POINTS
    allow_short_entries = True
    signal_price = "spot"
    reference_data_rule = "A missing, duplicate, or invalid reference candle disables that session"
    name = "nifty_second_candle_breakout_options"
    reference_minute = time(9, 16)
    entries_from = time(9, 17)
    description = (
        "NIFTY 09:16 one-minute range breakout with intraminute re-entry on a fresh breakout, "
        "SL5, a +50 stop at +80, a +120 stop at +190, and TP440, executed with "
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
        "NIFTY points x quantity, not historical option-premium P&L. Live protection "
        "uses spot ticks; the tester approximates them with a one-minute OHLC path."
    )

    class SpotParams(BaseModel):
        model_config = ConfigDict(extra="forbid")
        stop_points: float = Field(5, gt=0, description="Initial stop in NIFTY spot points")
        target_points: float = Field(440, gt=0, description="Safety target in NIFTY spot points")

    class Params(SpotParams):
        target_abs_delta: float = Field(
            0.50, gt=0, lt=1, description="Absolute live delta for the CE/PE entry",
        )

    @classmethod
    def _entry_rules(cls, p: "NiftySecondCandleBreakoutOptions.Params") -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Buy a 0.50-delta call (CE)", "conditions": [
                "While flat, buy when the latest NIFTY spot tick is above the fixed high",
                f"Buy the nearest-expiry listed CE closest to +{p.target_abs_delta:.2f} delta "
                f"from a live snapshot no more than {OPTION_SNAPSHOT_FRESH_SECONDS:g}s old",
            ]},
            {"kind": "entry_short", "title": "Buy a 0.50-delta put (PE)", "conditions": [
                "While flat, buy when the latest NIFTY spot tick is below the fixed low",
                f"Buy the nearest-expiry listed PE closest to -{p.target_abs_delta:.2f} delta "
                f"from a live snapshot no more than {OPTION_SNAPSHOT_FRESH_SECONDS:g}s old",
            ]},
        ]

    @classmethod
    def rules(cls, p: "NiftySecondCandleBreakoutOptions.SpotParams") -> list[dict]:
        return [
            {"kind": "filter", "title": "Freeze the reference candle", "conditions": [
                f"Use the completed {cls.reference_minute:%H:%M} IST one-minute NIFTY {cls.signal_price} candle",
                cls.reference_data_rule,
                "Freeze its high and low for the whole session",
                f"Entries are allowed from {cls.entries_from:%H:%M} through 15:09; only one breakout leg may be open",
            ]},
            *cls._entry_rules(p),
            {"kind": "risk", "title": "Live in-memory stop and profit locks", "conditions": [
                f"Initial NIFTY stop is {p.stop_points:g} points from the logical breakout entry",
                f"After {STOP_LOCK_TRIGGER} favorable NIFTY {cls.signal_price} points from entry, "
                f"move the stop to lock {STOP_LOCK_POINTS} points",
                f"After {cls.second_lock_trigger} favorable NIFTY {cls.signal_price} points from entry, "
                f"move the stop to lock {cls.second_lock_points} points",
                "The stop stays at the final lock for the remainder of the trade",
                "The stop only tightens; each ratchet is checkpointed and sends no "
                "broker order",
                f"NIFTY target is {p.target_points:g} points from the logical breakout entry",
                f"Evaluate the stop, profit locks, and target on live NIFTY {cls.signal_price} ticks",
                "CloudTrader sends only the eventual option exit; no broker bracket/GTT/OCO",
                "No partial exit, daily P&L cap, or strategy trade-count cap",
            ]},
            {"kind": "exit", "title": "Exit and re-entry", "conditions": [
                "Tester and gap recovery use Open-Low-High-Close for bull/flat candles "
                "and Open-High-Low-Close for bear candles",
                "Adverse stop gaps fill at open; favorable target gaps are capped at target",
                "Favorable gaps ratchet immediately; on an older position, any whole-bar reach "
                "of the post-open stop exits there before TP or later intrabar ratchets",
                "If that post-open stop is unreachable but TP is reachable, exit at TP before "
                "traversing the remaining OHLC path",
                "A profit-lock stop can activate and exit within the current minute",
                f"After an exit, wait for a {cls.signal_price} price strictly inside the range before re-entering on a fresh breakout",
                "The return inside and fresh breakout may occur in the exit minute",
                "At 15:10 IST, stop entering, cancel pending entries, and close the open breakout leg",
                "Strategy Tester uses the 15:09 candle close for the 15:10 exit",
            ]},
        ]

    def _option_legs(self) -> HalfDeltaOptionLegs:
        return HalfDeltaOptionLegs(self.ctx, self.params.target_abs_delta)

    async def on_start(self) -> None:
        if hasattr(self.ctx, "option_contracts"):
            self.ctx = self._option_legs()
        self.day: date | None = None
        self.reference_high: float | None = None
        self.reference_low: float | None = None
        self._last_completed_minute: datetime | None = None
        self._live_risk_minutes: set[datetime] = set()
        self._history_retry_at: datetime | None = None
        self._direction = 0
        self.entry_price: float | None = None
        self.stop: float | None = None
        self.target: float | None = None
        self.best_price: float | None = None
        self.trail_active = False
        self._entry_pending_direction = 0
        self._entry_minute: datetime | None = None
        self._entry_on_tick = False
        self._entry_filled_minute: datetime | None = None
        self._last_exit_minute: datetime | None = None
        self._awaiting_inside = False
        self._exit_sent_at: datetime | None = None
        self._exit_reason: str | None = None
        self._cancel_only = False
        self._observed_minute: datetime | None = None
        self._last_tick_at: datetime | None = None
        self._observed_price: float | None = None
        self._entry_attempted = False
        self._last_checkpoint: dict | None = None
        self._checkpoint_pending: dict | None = None
        self._checkpoint_task: asyncio.Task | None = None
        self._checkpoint_stopping = False
        self._reference_rows: list[Candle] = []
        self._reference_checked = False
        self._reference_invalid = False

        stored_checkpoint = getattr(self.ctx, "strategy_state", None)
        restored = self._restore_checkpoint(stored_checkpoint)
        self._last_checkpoint = stored_checkpoint if restored else None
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
        if restored and stored_checkpoint and stored_checkpoint.get("version") in self.legacy_checkpoint_versions:
            self._queue_checkpoint()
        now = datetime.now(IST)
        if self.day == now.date() and self.entries_from <= now.time() < TRADING_CUTOFF and (
            self.reference_high is not None and self.reference_low is not None
        ) and isinstance(self.ctx, HalfDeltaOptionLegs):
            # A recovered range can prepare both legs even if its last candle disarmed it.
            self.ctx.warm_option_snapshot()
        elif self.day == now.date():
            self._warm_option_snapshot(now)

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
        held = self.ctx._refresh_held() if isinstance(self.ctx, HalfDeltaOptionLegs) else self._recovery_symbol()
        now = datetime.now(IST)
        if held and option_side(held) is not None:
            self._direction = self._recovery_direction(held)
            self._entry_pending_direction = self._direction
        self._entry_minute = self._entry_minute or _minute_start(now)
        self._cancel_only = True
        self._exit_reason = reason
        self._exit_sent_at = None
        self._last_exit_minute = self._last_exit_minute or _minute_start(now)
        await self._save_checkpoint()
        await self._request_exit(now, self._exit_reason)

    async def _contain_uncheckpointed_position(self, reason: str) -> None:
        held = self.ctx._refresh_held() if isinstance(self.ctx, HalfDeltaOptionLegs) else self._recovery_symbol()
        if not held or option_side(held) is None:
            raise RuntimeError(
                "broker option position exists but its contract symbol cannot be recovered safely"
            )
        now = datetime.now(IST)
        self._direction = self._recovery_direction(held)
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
            "last_completed_minute": (
                self._last_completed_minute.isoformat() if self._last_completed_minute else None
            ),
            "live_risk_minutes": [minute.isoformat() for minute in sorted(self._live_risk_minutes)],
            "direction": self._direction,
            "entry_price": self.entry_price,
            "stop": self.stop,
            "target": self.target,
            "best_price": self.best_price,
            "trail_active": self.trail_active,
            "entry_pending_direction": self._entry_pending_direction,
            "entry_minute": self._entry_minute.isoformat() if self._entry_minute else None,
            "entry_on_tick": self._entry_on_tick,
            "entry_filled_minute": (
                self._entry_filled_minute.isoformat() if self._entry_filled_minute else None
            ),
            "last_exit_minute": (
                self._last_exit_minute.isoformat() if self._last_exit_minute else None
            ),
            "awaiting_inside": self._awaiting_inside,
            "exit_sent_at": self._exit_sent_at.isoformat() if self._exit_sent_at else None,
            "exit_reason": self._exit_reason,
            "cancel_only": self._cancel_only,
            "held_symbol": self._recovery_symbol(),
        }

    def _recovery_symbol(self) -> str | None:
        return getattr(self.ctx, "held", None)

    def _recovery_direction(self, symbol: str) -> int:
        return self.ctx.signal_direction(symbol)

    def submission_recovery_state(self) -> dict | None:
        """Immutable pre-send state used to recover protection for this exact entry."""
        risk = (self.entry_price, self.stop, self.target, self.best_price)
        held = self._recovery_symbol()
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
            or option_side(held) is None
            or self._recovery_direction(held) != self._direction
        ):
            raise RuntimeError("entry risk state is incomplete; refusing broker submission")
        return self._checkpoint()

    def _restore_checkpoint(self, state: dict | None = None) -> bool:
        if state is None:
            state = getattr(self.ctx, "strategy_state", None)
        if not isinstance(state, dict) or not state:
            return False
        version = state.get("version")
        if version not in (self.checkpoint_version, *self.legacy_checkpoint_versions):
            return False
        expected = {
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
            entry_on_tick = state.get("entry_on_tick", False)
            if type(entry_on_tick) is not bool:
                return False
            last_completed_minute = self._optional_datetime(
                state.get("last_completed_minute")
            )
            live_risk_minutes = {
                datetime.fromisoformat(value) for value in state.get("live_risk_minutes", [])
            }
            if any(minute.utcoffset() is None or minute.date() != restored_day
                   for minute in live_risk_minutes):
                return False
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
            awaiting_inside = state.get("awaiting_inside", last_exit_minute is not None)
            if type(awaiting_inside) is not bool:
                return False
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
                expected_stop, should_be_active = self._stop_for_best(direction, entry_price, best_price)
                # An open trade may already have a breakeven stop from the previous version.
                if trail_active and 20 <= favorable < STOP_LOCK_TRIGGER and abs(stop - entry_price) <= 1e-8:
                    expected_stop, should_be_active = entry_price, True
                if trail_active != should_be_active:
                    return False
                stored_stop = expected_stop
                if version == PREVIOUS_CHECKPOINT_VERSION and favorable >= SECOND_LOCK_TRIGGER:
                    stored_stop = entry_price + direction * STOP_LOCK_POINTS
                expected_target = entry_price + direction * self.params.target_points
                if abs(stop - stored_stop) > 1e-8 or abs(target - expected_target) > 1e-8:
                    return False
                # Use the saved best price to tighten under the new rules without loosening a stop.
                if direction * (expected_stop - stored_stop) > 0:
                    stop = expected_stop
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
        self._last_completed_minute = last_completed_minute
        self._live_risk_minutes = live_risk_minutes
        self._direction = direction
        self.entry_price = entry_price
        self.stop = stop
        self.target = target
        self.best_price = best_price
        self.trail_active = trail_active
        self._entry_pending_direction = pending
        self._entry_minute = entry_minute
        self._entry_on_tick = entry_on_tick
        self._entry_filled_minute = entry_filled_minute
        self._last_exit_minute = last_exit_minute
        self._awaiting_inside = awaiting_inside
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
        self._last_completed_minute = None
        self._history_retry_at = None
        self._reference_rows = []
        self._reference_checked = False
        self._reference_invalid = False
        self._last_exit_minute = None
        self._awaiting_inside = False
        self._observed_minute = None
        self._last_tick_at = None
        self._observed_price = None
        self._entry_attempted = False
        if isinstance(self.ctx, HalfDeltaOptionLegs):
            self.ctx.invalidate_option_snapshot()
        self._clear_trade()

    def _clear_trade(self) -> None:
        self._live_risk_minutes = set()
        self._direction = 0
        self.entry_price = None
        self.stop = None
        self.target = None
        self.best_price = None
        self.trail_active = False
        self._entry_pending_direction = 0
        self._entry_minute = None
        self._entry_on_tick = False
        self._entry_filled_minute = None
        self._exit_sent_at = None
        self._exit_reason = None
        self._cancel_only = False
        if isinstance(self.ctx, HalfDeltaOptionLegs):
            self.ctx.held = None

    # ---------- live events ----------

    def _warm_option_snapshot(self, now: datetime) -> None:
        if not isinstance(self.ctx, HalfDeltaOptionLegs):
            return
        indian_time = now.time()
        if self.reference_minute <= indian_time < TRADING_CUTOFF:
            self.ctx.warm_option_contracts()
        if self.reference_minute <= indian_time < TRADING_CUTOFF and not self._cancel_only and (
            indian_time < self.entries_from or self.reference_high is not None or self.ctx.option_warmup_started
        ):
            self.ctx.warm_option_snapshot()

    async def on_tick(self, tick: Tick) -> None:
        now = tick.at.astimezone(IST)
        if now.weekday() >= 5 or before_market_open(tick.at) or not (isfinite(tick.price) and tick.price > 0):
            return
        if self._last_tick_at is not None and now < self._last_tick_at:
            return
        await self._roll_session(now)
        self._observe(now, tick.price)
        await self._reconcile_transitions(now)
        if now.time() >= TRADING_CUTOFF:
            await self._request_exit(now, TIME_EXIT_REASON)
            await self._reconcile_transitions(now)
            return
        self._warm_option_snapshot(now)
        if self.ctx.position or self._entry_pending_direction or self._cancel_only:
            minute = _minute_start(now)
            previous = minute - timedelta(minutes=1)
            if (
                minute not in self._live_risk_minutes
                and previous not in self._live_risk_minutes
                and self._last_completed_minute is not None
                and self._last_completed_minute < previous
                and self.reference_high is not None
                and self.reference_low is not None
            ):
                # On reconnect, apply wholly unobserved older bars before this tick.
                await self._sync_completed_minutes(now)
                await self._reconcile_transitions(now)
            if self.ctx.position or self._entry_pending_direction or self._cancel_only:
                await self._manage_live_price(tick.price, now)
                await self._reconcile_transitions(now)
                if (self.ctx.position or self._entry_pending_direction) and self.reference_high is not None:
                    await self._sync_completed_minutes(now)
                    await self._reconcile_transitions(now)
        if not (self.ctx.position or self._entry_pending_direction or self._cancel_only
                or getattr(self.ctx, "order_pending", False)) and await self._ensure_reference(now):
            self._warm_option_snapshot(now)
            await self._maybe_enter(now)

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
        if now.time() >= TRADING_CUTOFF:
            await self._request_exit(now, TIME_EXIT_REASON)
        elif now.time() >= self.entries_from and await self._ensure_reference(now):
            if self.ctx.position or self._entry_pending_direction:
                await self._sync_completed_minutes(now)
                await self._reconcile_transitions(now)
            self._warm_option_snapshot(now)
            await self._maybe_enter(now)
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
        self._observed_minute = _minute_start(now)
        self._last_tick_at = now
        self._observed_price = float(price)
        self._entry_attempted = False

    def _reference_range(self, rows: list[Candle]) -> tuple[float, float]:
        if not rows:
            raise ValueError(f"missing {self.reference_minute:%H:%M} candle")
        if len(rows) != 1:
            raise ValueError(f"duplicate {self.reference_minute:%H:%M} candle")
        high, low = float(rows[0].high), float(rows[0].low)
        if not isfinite(high) or not isfinite(low) or high <= low:
            raise ValueError("invalid range; high must be above low")
        return high, low

    async def _ensure_reference(self, now: datetime) -> bool:
        if self.reference_high is not None and self.reference_low is not None:
            return True
        if self._reference_invalid:
            return False
        if now.time() < self.entries_from:
            return False
        if self._history_retry_at is not None and now < self._history_retry_at:
            return False
        try:
            candles = await self.ctx.history("1", days=1)
        except OrderError as error:
            self._history_retry_at = now + HISTORY_RETRY
            self.ctx.log(f"second-candle history unavailable ({error}); retrying")
            return False
        reference_at = datetime.combine(now.date(), self.reference_minute, tzinfo=IST)
        rows = [candle for candle in candles if _minute_start(candle.start) == reference_at]
        try:
            self.reference_high, self.reference_low = self._reference_range(rows)
        except ValueError as error:
            self._reference_invalid = True
            self._history_retry_at = None
            self.ctx.log(f"session disabled: unusable {self.reference_minute:%H:%M} reference ({error})")
            await self._save_checkpoint()
            return False
        self._last_completed_minute = reference_at
        self._history_retry_at = None
        self.ctx.log(f"froze {self.reference_minute:%H:%M} NIFTY range: {self.reference_low:.2f}-{self.reference_high:.2f}")
        await self._save_checkpoint()
        return True

    async def _sync_completed_minutes(self, now: datetime) -> bool:
        if self.reference_high is None or self.reference_low is None:
            return False
        current = _minute_start(now)
        target = min(
            current - timedelta(minutes=1),
            datetime.combine(now.date(), LAST_TRADING_MINUTE, tzinfo=IST),
        )
        reference_end = datetime.combine(now.date(), self.reference_minute, tzinfo=IST)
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
            self.ctx.log(f"completed {self._tick_source} minute {missing:%H:%M} not published yet; retrying")
            return False

        for start in starts:
            candle = by_start[start]
            logical_trade = bool(
                self._direction
                and (self.ctx.position or self._entry_pending_direction)
                and self._entry_minute is not None
                and self._exit_reason is None
                and start not in self._live_risk_minutes
            )
            outcome: _PathExit | None = None
            if logical_trade and start == self._entry_minute and self._entry_on_tick:
                # A re-entry can occur after either extreme. OHLC alone cannot safely
                # reconstruct any unobserved part of this entry minute after a restart.
                await self._request_exit(
                    now, f"cannot recover intraminute entry from completed {start:%H:%M} {self._tick_source} minute",
                    event_minute=start,
                )
            elif logical_trade and start == self._entry_minute:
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
                    outcome = self._trade_path_exit(breakout.remaining_path, older_position=False)
            elif logical_trade and start > self._entry_minute:
                outcome = self._trade_path_exit(self._path(candle), older_position=True)
            if outcome is not None:
                await self._request_exit(
                    now,
                    f"{outcome.reason} {outcome.price:.2f} detected from completed {start:%H:%M} {self._tick_source} minute",
                    event_minute=start,
                )
            self._last_completed_minute = start
            self._live_risk_minutes.discard(start)
        self._history_retry_at = None
        await self._save_checkpoint()
        return True

    async def _maybe_enter(self, now: datetime) -> None:
        minute = _minute_start(now)
        price = self._observed_price
        if (
            not self.entries_from <= now.time() < TRADING_CUTOFF
            or self._observed_minute != minute or self._last_tick_at is None or self._last_tick_at > now
            or self._entry_attempted or price is None
            or self.reference_high is None or self.reference_low is None
            or self.ctx.position or self._entry_pending_direction or self._cancel_only
            or getattr(self.ctx, "order_pending", False)
        ):
            return
        direction = self._outside_side(price, self.reference_high, self.reference_low)
        if self._awaiting_inside:
            if self.reference_low < price < self.reference_high:
                self._awaiting_inside = False
                await self._save_checkpoint()
            return
        if not direction:
            return

        self._entry_attempted = True
        mark_trace = getattr(self.ctx, "start_execution_trace", None)
        if mark_trace is not None:
            mark_trace()
        # When flat, historical closes cannot change entry eligibility. Advance the
        # recovery cursor without waiting for history before submitting a live signal.
        previous = minute - timedelta(minutes=1)
        if self._last_completed_minute is None or self._last_completed_minute < previous:
            self._last_completed_minute = previous
        self._install_trade(direction, price, minute)
        self._entry_on_tick = True
        self._entry_pending_direction = direction
        reason = (
            f"{'long' if direction > 0 else 'short'} outside range; {self.signal_price} tick entry "
            f"{price:.2f}; in-memory stop {self.stop:.2f}; safety target {self.target:.2f}"
        )
        await self._submit_entry(direction, reason, now)
        if self.ctx.position or getattr(self.ctx, "order_pending", False):
            self._live_risk_minutes.add(minute)
        # Submit first. The runner separately persists the immutable order snapshot.
        await self._save_checkpoint()
        await asyncio.sleep(0)
        await self._reconcile_transitions(now)

    async def _submit_entry(self, direction: int, reason: str, now: datetime) -> None:
        if direction > 0:
            await self.ctx.buy(reason=reason, product=Product.INTRADAY)
        else:
            await self.ctx.sell(reason=reason, product=Product.INTRADAY)

    async def _submit_exit(self, reason: str) -> None:
        await self.ctx.exit(reason, product=Product.INTRADAY)

    @classmethod
    def _outside_side(cls, price: float, high: float, low: float) -> int:
        return int(price > high) - int(cls.allow_short_entries and price < low)

    @property
    def _tick_source(self) -> str:
        return "NIFTY" if self.signal_price == "spot" else self.signal_price

    @property
    def entry_armed(self) -> bool:
        return self.reference_high is not None and self.reference_low is not None and not self._awaiting_inside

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

    async def _manage_live_price(self, price: float, now: datetime) -> None:
        if self._exit_reason is not None:
            await self._retry_exit(now)
            return
        if not self._direction or self.stop is None or self.target is None:
            return
        if self._direction * (price - self.stop) <= 0:
            await self._request_exit(
                now, f"{self._stop_reason()} {self.stop:.2f} hit on live {self._tick_source} tick {price:.2f}",
            )
            return
        if self._direction * (price - self.target) >= 0:
            await self._request_exit(now, f"TP {self.target:.2f} hit on live {self._tick_source} tick {price:.2f}")
            return
        minute = _minute_start(now)
        new_minute = minute not in self._live_risk_minutes
        self._live_risk_minutes.add(minute)
        before = self.best_price
        self._ratchet_stop(price)
        if new_minute or before != self.best_price:
            await self._save_checkpoint()

    async def _request_exit(
        self, now: datetime, reason: str, event_minute: datetime | None = None,
    ) -> None:
        if not self.ctx.position and not self._entry_pending_direction and not self._cancel_only:
            return
        self._awaiting_inside = True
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
        await self._submit_exit(self._exit_reason)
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

    @classmethod
    def _first_outside_breakout(cls, path: tuple[float, ...], high: float, low: float) -> _Breakout | None:
        opened = path[0]
        direction = cls._outside_side(opened, high, low)
        if direction:
            return _Breakout(direction, opened, "outside", path)
        for index, (start, end) in enumerate(zip(path, path[1:]), start=1):
            if start <= high < end:
                return _Breakout(1, high, "boundary", (high,) + path[index:])
            if cls.allow_short_entries and end < low <= start:
                return _Breakout(-1, low, "boundary", (low,) + path[index:])
        return None

    @staticmethod
    def _path_after_inside(path: tuple[float, ...], high: float, low: float) -> tuple[float, ...]:
        if low < path[0] < high:
            return path
        for index, (start, end) in enumerate(zip(path, path[1:]), start=1):
            if low < end < high:
                return path[index:]
            if min(start, end) < high and max(start, end) > low:
                # The modeled segment crosses the interior before reaching the other edge.
                return ((low + high) / 2,) + path[index:]
        return ()

    @staticmethod
    def _path_after_level(path: tuple[float, ...], level: float, direction: int) -> tuple[float, ...]:
        for index, (start, end) in enumerate(zip(path, path[1:]), start=1):
            if (
                direction * (end - start) > 0
                and direction * (level - start) >= 0
                and direction * (end - level) >= 0
            ):
                return (level,) + path[index:]
        raise RuntimeError("resting level was reachable but missing from the OHLC path")

    def _stop_reason(self) -> str:
        return "trailing SL" if self.trail_active else "initial SL"

    def _stop_for_best(self, direction: int, entry: float, best: float) -> tuple[float, bool]:
        favorable = direction * (best - entry)
        if favorable >= self.second_lock_trigger:
            return entry + direction * self.second_lock_points, True
        if favorable >= STOP_LOCK_TRIGGER:
            return entry + direction * STOP_LOCK_POINTS, True
        return entry - direction * self.params.stop_points, False

    def _ratchet_stop(self, price: float) -> None:
        """Tighten the stop when the best price reaches a profit-lock trigger."""
        if not self._direction or self.entry_price is None or self.stop is None or self.best_price is None:
            raise RuntimeError("open option position has incomplete trailing-stop state")
        if self._direction * (price - self.best_price) <= 0:
            return
        old_stop = self.stop
        was_active = self.trail_active
        self.best_price = float(price)
        candidate, active = self._stop_for_best(self._direction, self.entry_price, self.best_price)
        if self._direction * (candidate - old_stop) > 0:
            self.stop, self.trail_active = candidate, active
        if self.stop != old_stop:
            reason = "ratchet" if was_active else "activation"
            log_stop_change = getattr(self.ctx, "log", None)
            if log_stop_change is not None:
                log_stop_change(
                    f"in-memory stop change: old={old_stop:.2f}; new={self.stop:.2f}; "
                    f"best={self.best_price:.2f}; "
                    f"trail_active={str(self.trail_active).lower()}; reason={reason}"
                )

    def _trade_path_exit(
        self, path: tuple[float, ...], *, older_position: bool,
    ) -> _PathExit | None:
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
                    return _PathExit(opened, self._stop_reason(), points)
                if opened >= self.target:
                    return _PathExit(self.target, "TP", points)
            else:
                if opened >= pre_open_stop:
                    return _PathExit(opened, self._stop_reason(), points)
                if opened <= self.target:
                    return _PathExit(self.target, "TP", points)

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
                remaining = self._path_after_level(points, self.stop, -self._direction)
                return _PathExit(self.stop, self._stop_reason(), remaining)
            if target_hit:
                remaining = self._path_after_level(points, self.target, self._direction)
                return _PathExit(self.target, "TP", remaining)

        start = points[0]
        for index, end in enumerate(points[1:], start=1):
            if self._direction > 0:
                if end < start and end <= self.stop <= start:
                    return _PathExit(self.stop, self._stop_reason(), (self.stop,) + points[index:])
                if end > start:
                    if start <= self.target <= end:
                        return _PathExit(self.target, "TP", (self.target,) + points[index:])
                    self._ratchet_stop(end)
            else:
                if end > start and start <= self.stop <= end:
                    return _PathExit(self.stop, self._stop_reason(), (self.stop,) + points[index:])
                if end < start:
                    if end <= self.target <= start:
                        return _PathExit(self.target, "TP", (self.target,) + points[index:])
                    self._ratchet_stop(end)
            start = end
        return None

    async def on_backtest_candle(self, candle: Candle) -> None:
        """Replay the strategy over a deterministic one-minute OHLC path."""
        start = candle.start.astimezone(IST).replace(second=0, microsecond=0)
        if start.date() != self.day:
            self._new_day(start.date())
        self.ctx.mark(float(candle.open), start)

        if start.time() == self.reference_minute:
            self._reference_rows.append(candle)
            self.ctx.mark(float(candle.close), start)
            return
        if not self._reference_checked and start.time() >= self.entries_from:
            self._reference_checked = True
            try:
                self.reference_high, self.reference_low = self._reference_range(self._reference_rows)
            except ValueError as error:
                self._reference_invalid = True
                log.warning(
                    "Skipping %s %s backtest session: unusable %s reference (%s)",
                    start.date().isoformat(), self.ctx.symbol, self.reference_minute.strftime("%H:%M"), error,
                )
            else:
                self._last_completed_minute = datetime.combine(start.date(), self.reference_minute, tzinfo=IST)
        if self.reference_high is None or self.reference_low is None:
            self.ctx.mark(float(candle.close), start)
            return
        if start.time() >= TRADING_CUTOFF:
            # If the final pre-cutoff bar is missing, flatten at the first available open.
            if self.ctx.position:
                await self._exit_backtest_at_cutoff(float(candle.open), start)
            self.ctx.mark(float(candle.close), start)
            return
        if start.time() < self.entries_from:
            self.ctx.mark(float(candle.close), start)
            return

        path = self._path(candle)
        older_position = bool(self.ctx.position)
        while path:
            if self.ctx.position:
                outcome = self._trade_path_exit(path, older_position=older_position)
                if outcome is None:
                    for price in path:
                        self.ctx.mark(price, start)
                    break
                traversed = len(path) - len(outcome.remaining_path) + 1
                for price in path[:traversed]:
                    self.ctx.mark(price, start)
                self.ctx.mark(outcome.price, start)
                await self.ctx.exit_at(outcome.price, start, outcome.reason, limit=outcome.reason == "TP")
                self._last_exit_minute = start
                self._awaiting_inside = True
                self._clear_trade()
                path = outcome.remaining_path
                older_position = False
                continue
            if self._awaiting_inside:
                path = self._path_after_inside(path, self.reference_high, self.reference_low)
                if not path:
                    break
                self._awaiting_inside = False
            breakout = self._first_outside_breakout(path, self.reference_high, self.reference_low)
            if breakout is None:
                break
            self._install_trade(breakout.direction, breakout.entry, start)
            reason = (
                f"{'long' if breakout.direction > 0 else 'short'} {breakout.fill_mode} "
                f"entry {breakout.entry:.2f}; stop {self.stop:.2f}; target {self.target:.2f}"
            )
            if breakout.direction > 0:
                await self.ctx.buy_at(breakout.entry, start, reason)
            else:
                await self.ctx.sell_at(breakout.entry, start, reason)
            if not self.ctx.position:
                self._clear_trade()
                break
            path = breakout.remaining_path

        if start.time() == LAST_TRADING_MINUTE and self.ctx.position:
            await self._exit_backtest_at_cutoff(float(candle.close), start + timedelta(minutes=1))
        self.ctx.mark(float(candle.close), start)
        self._last_completed_minute = start

    async def _exit_backtest_at_cutoff(self, price: float, at: datetime) -> None:
        await self.ctx.exit_at(price, at, TIME_EXIT_REASON, observed=True)
        self._last_exit_minute = at
        self._clear_trade()
