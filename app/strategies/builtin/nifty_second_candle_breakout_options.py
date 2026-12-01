"""NIFTY second-candle range breakout executed with 0.50-delta options.

Signals and protective levels are measured on NIFTY 50 spot. A bullish breakout
buys a call and a bearish breakout buys a put. CloudTrader watches the spot feed
for the fixed stop and target and sells the option it opened; no broker-side
stop, target, bracket, GTT, or OCO order is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from app.brokers import OrderError
from app.brokers.base import Candle, OptionContract, OptionGreeks
from app.orders.schemas import Product
from app.strategies.base import Strategy, Tick, before_market_open


IST = ZoneInfo("Asia/Kolkata")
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


def _minute_start(at: datetime) -> datetime:
    return at.astimezone(IST).replace(second=0, microsecond=0)


def _signed_delta_is_valid(row: OptionGreeks, kind: str) -> bool:
    return (kind == "CE" and 0 < row.delta <= 1) or (kind == "PE" and -1 <= row.delta < 0)


def pick_half_delta_contract(
    contracts: list[OptionContract],
    rows: list[OptionGreeks],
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


class HalfDeltaOptionLegs:
    """Translate signed NIFTY signals into long CE/PE option positions."""

    def __init__(self, ctx, target_abs_delta: float = 0.50) -> None:
        self._ctx = ctx
        self.target_abs_delta = target_abs_delta
        self.held = ctx.held_symbol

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
        try:
            contracts = await self._ctx.option_contracts()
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
        if not hasattr(self._ctx, "option_greeks"):
            self._ctx.log(f"skipped ({reason}): broker does not provide live option Greeks")
            return
        try:
            rows = await self._ctx.option_greeks(expiry)
        except (OrderError, RuntimeError) as error:
            self._ctx.log(f"skipped ({reason}): live option Greeks unavailable ({error})")
            return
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
    checkpoint_version = 4
    name = "nifty_second_candle_breakout_options"
    description = (
        "NIFTY 09:20-09:24 fixed-range breakout with repeated fresh crosses, a "
        "5-point stop and 20-point target, executed with 0.50-delta long options."
    )
    tags = ("NIFTY", "1-minute", "Second candle", "0.50 delta", "Cloud TP/SL")
    timeframes = ("1m",)
    default_timeframe = "1m"
    capital_sizing = False
    reconcile_option_positions = True
    resume_pending_option_entries = False
    backtest_note = (
        "Strategy Tester reproduces the supplied one-minute NIFTY spot rules and reports "
        "NIFTY points x quantity, not historical option-premium P&L. Live TP/SL decisions "
        "are made in CloudTrader from NIFTY spot ticks and sell the held option."
    )

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        stop_points: float = Field(5, gt=0, description="Fixed stop in NIFTY spot points")
        target_points: float = Field(20, gt=0, description="Fixed target in NIFTY spot points")
        target_abs_delta: float = Field(
            0.50, gt=0, lt=1, description="Absolute live delta for the CE/PE entry",
        )

    @classmethod
    def rules(cls, p: "NiftySecondCandleBreakoutOptions.Params") -> list[dict]:
        return [
            {"kind": "filter", "title": "Freeze the second candle", "conditions": [
                "Use all five one-minute NIFTY spot candles from 09:20 through 09:24 IST",
                "Freeze their highest high and lowest low for the whole session",
                "Entries are allowed from 09:25 through 15:28; only one position may be open",
            ]},
            {"kind": "entry_long", "title": "Buy a 0.50-delta call (CE)", "conditions": [
                "While flat and long is armed, NIFTY spot touches or crosses the fixed high",
                f"Buy the nearest-expiry listed CE closest to +{p.target_abs_delta:.2f} live delta",
                "Re-arm only after a completed minute high is strictly below the fixed high",
            ]},
            {"kind": "entry_short", "title": "Buy a 0.50-delta put (PE)", "conditions": [
                "While flat and short is armed, NIFTY spot touches or crosses the fixed low",
                f"Buy the nearest-expiry listed PE closest to -{p.target_abs_delta:.2f} live delta",
                "Re-arm only after a completed minute low is strictly above the fixed low",
            ]},
            {"kind": "risk", "title": "CloudTrader fixed TP/SL", "conditions": [
                f"NIFTY stop is {p.stop_points:g} points from the logical breakout entry",
                f"NIFTY target is {p.target_points:g} points from the logical breakout entry",
                "CloudTrader monitors NIFTY spot and sells the option; no broker bracket/GTT/OCO",
                "No trailing stop, partial exit, daily P&L cap, or strategy trade-count cap",
            ]},
            {"kind": "exit", "title": "Exit and re-entry", "conditions": [
                "A stop/target closes the whole option; an older ambiguous minute is stop-first",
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
        self._last_checkpoint: dict | None = None
        self._reference_rows: list[Candle] = []

        restored = self._restore_checkpoint()
        self._last_checkpoint = self._checkpoint() if restored else None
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
            unsafe = self._direction != actual or (
                (self.stop is None or self.target is None) and self._exit_reason is None
            )
            if unsafe:
                await self._contain_uncheckpointed_position(
                    "recovered option position has incompatible cloud risk state; flattening"
                )
                return
            if self._exit_reason is not None:
                self._exit_sent_at = None
                await self._request_exit(datetime.now(IST), self._exit_reason)
                return
        elif restored and not pending_order:
            self._clear_trade()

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
            "long_armed": self.long_armed,
            "short_armed": self.short_armed,
            "last_completed_minute": (
                self._last_completed_minute.isoformat() if self._last_completed_minute else None
            ),
            "direction": self._direction,
            "entry_price": self.entry_price,
            "stop": self.stop,
            "target": self.target,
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

    def _restore_checkpoint(self) -> bool:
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
            self.day = date.fromisoformat(state["day"]) if state.get("day") else None
            self.reference_high = self._optional_float(state.get("reference_high"))
            self.reference_low = self._optional_float(state.get("reference_low"))
            if (self.reference_high is None) != (self.reference_low is None):
                return False
            if self.reference_high is not None and self.reference_high <= self.reference_low:
                return False
            self.long_armed = bool(state.get("long_armed", True))
            self.short_armed = bool(state.get("short_armed", True))
            self._last_completed_minute = self._optional_datetime(
                state.get("last_completed_minute")
            )
            self._direction = direction
            self.entry_price = self._optional_float(state.get("entry_price"))
            self.stop = self._optional_float(state.get("stop"))
            self.target = self._optional_float(state.get("target"))
            self._entry_pending_direction = pending
            self._entry_minute = self._optional_datetime(state.get("entry_minute"))
            self._entry_filled_minute = self._optional_datetime(
                state.get("entry_filled_minute")
            )
            self._last_exit_minute = self._optional_datetime(state.get("last_exit_minute"))
            self._exit_sent_at = self._optional_datetime(state.get("exit_sent_at"))
            self._exit_reason = state.get("exit_reason") or None
            self._cancel_only = bool(state.get("cancel_only", False))
            held = state.get("held_symbol")
            if held is not None and not isinstance(held, str):
                return False
            if isinstance(self.ctx, HalfDeltaOptionLegs):
                restored_by_runner = self.ctx.held
                if held and restored_by_runner and held != restored_by_runner:
                    return False
                self.ctx.held = held or restored_by_runner
        except (KeyError, TypeError, ValueError):
            return False
        return True

    @staticmethod
    def _optional_float(value) -> float | None:
        return float(value) if value is not None else None

    @staticmethod
    def _optional_datetime(value) -> datetime | None:
        return datetime.fromisoformat(value) if value else None

    async def _save_checkpoint(self) -> None:
        save = getattr(self.ctx, "save_strategy_state", None)
        if save is None:
            return
        checkpoint = self._checkpoint()
        if checkpoint == self._last_checkpoint:
            return
        await save(checkpoint)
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
        self._last_exit_minute = None
        self._observed_minute = None
        self._skip_entry_minute = None
        self._last_tick_at = None
        self._minute_prices = []
        self._clear_trade()

    def _clear_trade(self) -> None:
        self._direction = 0
        self.entry_price = None
        self.stop = None
        self.target = None
        self._entry_pending_direction = 0
        self._entry_minute = None
        self._entry_filled_minute = None
        self._exit_sent_at = None
        self._exit_reason = None
        self._cancel_only = False
        if isinstance(self.ctx, HalfDeltaOptionLegs):
            self.ctx.held = None

    # ---------- live events ----------

    async def on_tick(self, tick: Tick) -> None:
        now = tick.at.astimezone(IST)
        if now.weekday() >= 5 or before_market_open(tick.at):
            return
        await self._roll_session(now)
        self._observe(now, tick.price)
        await self._reconcile_transitions(now)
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
        if (self.ctx.position or self._entry_pending_direction or self._cancel_only) and self.day != now.date():
            await self._request_exit(now, "overnight position found; flattening")
            return
        history_current = False
        if now.time() >= ENTRIES_FROM and await self._ensure_reference(now):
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
        else:
            self._minute_prices.append(float(price))
        self._observed_minute = minute
        self._last_tick_at = now

    async def _ensure_reference(self, now: datetime) -> bool:
        if self.reference_high is not None and self.reference_low is not None:
            return True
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
        by_start = {
            candle.start.astimezone(IST).replace(second=0, microsecond=0): candle
            for candle in candles
            if candle.start.astimezone(IST).date() == now.date()
        }
        rows = [by_start.get(start) for start in expected]
        if any(row is None for row in rows):
            found = sum(row is not None for row in rows)
            self._history_retry_at = now + HISTORY_RETRY
            self.ctx.log(f"only {found}/5 reference minutes 09:20-09:24 published; retrying")
            return False
        complete = [row for row in rows if row is not None]
        high = max(float(row.high) for row in complete)
        low = min(float(row.low) for row in complete)
        if high <= low:
            self._history_retry_at = now + HISTORY_RETRY
            self.ctx.log("invalid second-candle range; high is not above low")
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
            self.long_armed = float(candle.high) < self.reference_high
            self.short_armed = float(candle.low) > self.reference_low
            self._last_completed_minute = start
            if start.time() == FINAL_MINUTE and self.ctx.position:
                await self._request_exit(
                    now, "end of day after 15:29 close", event_minute=start,
                )
        self._history_retry_at = None
        await self._save_checkpoint()
        return True

    async def _maybe_enter(self, now: datetime) -> None:
        breakout = self._first_breakout(
            tuple(self._minute_prices),
            self.reference_high,
            self.reference_low,
            self.long_armed,
            self.short_armed,
        )
        if breakout is None:
            return
        direction = breakout.direction
        if direction > 0:
            self.long_armed = False
        else:
            self.short_armed = False
        self._install_trade(direction, breakout.entry, _minute_start(now))
        self._entry_pending_direction = direction
        await self._save_checkpoint()
        reason = (
            f"{'long' if direction > 0 else 'short'} fresh cross; {breakout.fill_mode} entry "
            f"{breakout.entry:.2f}; cloud stop {self.stop:.2f}; cloud target {self.target:.2f}"
        )
        if direction > 0:
            await self.ctx.buy(reason=reason, product=Product.INTRADAY)
        else:
            await self.ctx.sell(reason=reason, product=Product.INTRADAY)
        # Persist the adapter-selected symbol so a restarted process can cancel the stale entry
        # and flatten any fill that raced the cancellation.
        await self._save_checkpoint()
        if self.ctx.position or getattr(self.ctx, "order_pending", False):
            outcome = self._entry_path_exit(breakout.remaining_path)
            if outcome is not None:
                price, exit_kind = outcome
                await self._request_exit(
                    now,
                    f"{exit_kind} {price:.2f} after entry in buffered NIFTY minute path",
                    event_minute=_minute_start(now),
                )

    def _install_trade(self, direction: int, entry: float, minute: datetime) -> None:
        self._direction = direction
        self.entry_price = entry
        self.stop = entry - direction * self.params.stop_points
        self.target = entry + direction * self.params.target_points
        self._entry_minute = minute
        self._entry_filled_minute = None
        self._exit_sent_at = None
        self._exit_reason = None

    async def _manage_live_price(self, price: float, now: datetime) -> None:
        if now.time() >= LIVE_SQUARE_OFF:
            await self._request_exit(now, "live end-of-day exit at 15:29:45")
            return
        if self._exit_reason is not None:
            await self._retry_exit(now)
            return
        if self.stop is None or self.target is None:
            raise RuntimeError("open option position has no CloudTrader stop/target")
        if self._direction > 0:
            if price <= self.stop:
                await self._request_exit(now, f"cloud stop {self.stop:.2f} hit at NIFTY {price:.2f}")
            elif price >= self.target:
                await self._request_exit(now, f"cloud target {self.target:.2f} hit at NIFTY {price:.2f}")
        else:
            if price >= self.stop:
                await self._request_exit(now, f"cloud stop {self.stop:.2f} hit at NIFTY {price:.2f}")
            elif price <= self.target:
                await self._request_exit(now, f"cloud target {self.target:.2f} hit at NIFTY {price:.2f}")

    async def _request_exit(
        self, now: datetime, reason: str, event_minute: datetime | None = None,
    ) -> None:
        if not self.ctx.position and not self._entry_pending_direction and not self._cancel_only:
            return
        # Persist the trigger even while an entry limit is partially filled/open. Once that
        # order becomes terminal, the runner wakes us and the durable intent exits all fills.
        if self._exit_reason is None:
            self._exit_reason = reason
            self._last_exit_minute = event_minute or _minute_start(now)
            await self._save_checkpoint()
        if getattr(self.ctx, "order_pending", False):
            if self._entry_pending_direction or self._cancel_only:
                if self._exit_sent_at is not None and now - self._exit_sent_at < EXIT_RETRY:
                    return
                self._exit_sent_at = now
                await self._save_checkpoint()
                cancel = getattr(self.ctx, "cancel_pending_entry", None)
                if cancel is not None:
                    await cancel(self._exit_reason)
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
            return
        if self._exit_sent_at is not None and now - self._exit_sent_at < EXIT_RETRY:
            return
        self._exit_sent_at = now
        await self._save_checkpoint()
        await self.ctx.exit(self._exit_reason, product=Product.INTRADAY)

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

    def _entry_path_exit(self, remaining: tuple[float, ...]) -> tuple[float, str] | None:
        for start, end in zip(remaining, remaining[1:]):
            if self._direction > 0:
                if end < start and end <= self.stop <= start:
                    return self.stop, "SL"
                if end > start and start <= self.target <= end:
                    return self.target, "TP"
            else:
                if end > start and start <= self.stop <= end:
                    return self.stop, "SL"
                if end < start and end <= self.target <= start:
                    return self.target, "TP"
        return None

    def _older_position_exit(self, candle: Candle) -> tuple[float, str] | None:
        opened, high, low = float(candle.open), float(candle.high), float(candle.low)
        if self._direction > 0:
            if opened <= self.stop:
                return opened, "SL"
            if opened >= self.target:
                return self.target, "TP"
            hit_stop, hit_target = low <= self.stop, high >= self.target
        else:
            if opened >= self.stop:
                return opened, "SL"
            if opened <= self.target:
                return self.target, "TP"
            hit_stop, hit_target = high >= self.stop, low <= self.target
        if hit_stop:
            return self.stop, "SL"
        if hit_target:
            return self.target, "TP"
        return None

    async def on_backtest_candle(self, candle: Candle) -> None:
        """Replay the PDF's deterministic one-minute OHLC ordering exactly."""
        start = candle.start.astimezone(IST).replace(second=0, microsecond=0)
        if start.date() != self.day:
            self._new_day(start.date())
        self.ctx.mark(float(candle.open), start)

        if REFERENCE_FROM <= start.time() <= REFERENCE_UNTIL:
            self._reference_rows.append(candle)
            if start.time() == REFERENCE_UNTIL:
                expected = [time(9, 20 + index) for index in range(5)]
                got = [
                    row.start.astimezone(IST).time().replace(second=0, microsecond=0)
                    for row in self._reference_rows
                ]
                if got != expected:
                    raise RuntimeError("missing one or more 09:20-09:24 reference minutes")
                self.reference_high = max(float(row.high) for row in self._reference_rows)
                self.reference_low = min(float(row.low) for row in self._reference_rows)
                if self.reference_high <= self.reference_low:
                    raise RuntimeError("invalid second-candle range; high is not above low")
                self.long_armed = self.short_armed = True
                self._last_completed_minute = start
            self.ctx.mark(float(candle.close), start)
            return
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
            self.long_armed = float(candle.high) < self.reference_high
            self.short_armed = float(candle.low) > self.reference_low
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
                    self.long_armed = False
                else:
                    await self.ctx.sell_at(breakout.entry, start, reason)
                    self.short_armed = False
                if self.ctx.position:
                    outcome = self._entry_path_exit(breakout.remaining_path)
                    if outcome is not None:
                        await self.ctx.exit_at(outcome[0], start, outcome[1])
                        self._last_exit_minute = start
                        self._clear_trade()

        for price in self._path(candle)[1:]:
            self.ctx.mark(price, start)
        self.long_armed = float(candle.high) < self.reference_high
        self.short_armed = float(candle.low) > self.reference_low
        self._last_completed_minute = start
