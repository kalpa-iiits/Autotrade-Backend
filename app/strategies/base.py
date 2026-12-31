"""What a strategy is: a class that reacts to ticks or bars and asks for trades.

Write one by subclassing Strategy (see app/strategies/builtin/sma_crossover.py), then run it
by adding a Deployment to app/strategies/deployments.py:

    class MyStrategy(Strategy):
        name = "my_strategy"
        description = "One line shown in the UI"

        class Params(BaseModel):
            lookback: int = Field(20, ge=2)

        async def on_bar(self, bar: Bar) -> None:
            if <entry condition> and self.ctx.position == 0:
                await self.ctx.buy(reason="why")
            elif <exit condition> and self.ctx.position > 0:
                await self.ctx.exit(reason="why")

A strategy never talks to the broker directly. Its buy/sell/exit requests go through the
runner, which applies the instance's mode (signal or live) and risk limits first.
"""

from abc import ABC
from dataclasses import dataclass
from datetime import datetime, time, timezone
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel

if TYPE_CHECKING:
    from app.strategies.runner import StrategyContext


# Bar timeframes an instance can run on (chosen in the app, per instance).
# NSE's continuous session opens at 09:15 IST. Values published during the 09:00-09:08
# pre-open are not tradable prices for F&O (orders sent then are refused), so live
# strategies ignore ticks stamped before this.
MARKET_OPEN = time(9, 15)
OPENING_EXECUTION_BROKERS = ("fyers", "arrow")

ENTRY_LEDGER_PAUSED = "Trade ledger has queued or unsaved order updates (see /health); entries paused"


def before_market_open(at: datetime) -> bool:
    from zoneinfo import ZoneInfo
    return at.astimezone(ZoneInfo("Asia/Kolkata")).time() < MARKET_OPEN


TIMEFRAMES: dict[str, int] = {
    "1m": 60, "3m": 180, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "60m": 3600,
    "5s": 5, "10s": 10, "30s": 30,
}
DEFAULT_TIMEFRAMES = tuple(key for key in TIMEFRAMES if not key.endswith("s"))


@dataclass
class Tick:
    symbol: str
    price: float
    at: datetime
    # Local monotonic receipt time for latency measurement. Tests/backtests may omit it.
    received_ns: int | None = None
    traded_epoch: int | None = None
    traded_volume: int | None = None


@dataclass(frozen=True)
class OptionEntryLimits:
    """Two-sided quote requirements and last submission time for a new option entry."""

    max_quote_age_ms: float
    max_spread_pct: float | None  # None accepts any valid two-sided book.
    submit_before: datetime
    max_spread_points: float = 0.0
    stream_only: bool = False
    dispatch_before_ns: int | None = None


@dataclass
class Bar:
    symbol: str
    start: datetime
    seconds: int
    open: float
    high: float
    low: float
    close: float
    ticks: int
    volume: float = 0


class BarBuilder:
    """Groups ticks into fixed time bars (by tick arrival time); returns a bar when one closes."""

    def __init__(self, seconds: int, offset_seconds: int = 0) -> None:
        self.seconds = seconds
        self.offset_seconds = offset_seconds
        self._bucket: int | None = None
        self._bar: Bar | None = None

    def add(self, tick: Tick, *, volume: float = 0) -> Bar | None:
        bucket = (int(tick.at.timestamp()) - self.offset_seconds) // self.seconds
        if bucket == self._bucket and self._bar is not None:
            b = self._bar
            b.high, b.low, b.close = max(b.high, tick.price), min(b.low, tick.price), tick.price
            b.ticks += 1
            b.volume += volume
            return None
        finished = self._bar
        self._bucket = bucket
        self._bar = Bar(
            symbol=tick.symbol, seconds=self.seconds,
            start=datetime.fromtimestamp(bucket * self.seconds + self.offset_seconds, tz=timezone.utc),
            open=tick.price, high=tick.price, low=tick.price, close=tick.price, ticks=1, volume=volume,
        )
        return finished

    def close_due(self, now: datetime) -> Bar | None:
        bar = self._bar
        if bar is not None and now.timestamp() >= bar.start.timestamp() + self.seconds:
            self._bar = None
            return bar
        return None


class Strategy(ABC):
    name: ClassVar[str]
    description: ClassVar[str] = ""
    # Short labels for the strategy's page and list, e.g. ("Intraday", "Breakout").
    tags: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def rules(cls, params: BaseModel) -> list[dict]:
        """Its trigger conditions in plain words, with these params filled in, for the strategy's
        page: [{"kind": "entry_long" | "entry_short" | "exit" | "risk" | "filter",
        "title": str, "conditions": [str, ...]}]."""
        return []

    class Params(BaseModel):
        """Override with the strategy's settings; validated when the deployment is loaded."""

    hidden_parameters: ClassVar[frozenset[str]] = frozenset()

    # Shown above its Strategy Tester results, when the backtest differs from live trading.
    backtest_note: ClassVar[str | None] = None
    backtest_symbol: ClassVar[str | None] = None
    backtest_option_symbol: ClassVar[str | None] = None
    backtest_unavailable: ClassVar[str | None] = None
    backtest_realized_drawdown: ClassVar[bool] = False
    backtest_uses_execution_candles: ClassVar[bool] = True
    backtest_native_five_second: ClassVar[bool] = False
    backtest_commission_per_unit: ClassVar[float] = 0.0  # per side
    backtest_fixed_size_only: ClassVar[bool] = False
    backtest_show_gross: ClassVar[bool] = False
    backtest_without_broker: ClassVar[bool] = False
    paper_only: ClassVar[bool] = False

    @classmethod
    def backtest_assumptions(cls, params: BaseModel) -> tuple[str, ...] | None:
        """Supply report assumptions for a strategy-specific candle replay."""
        return None

    @classmethod
    def fixed_quantity_for_timeframe(cls, timeframe: str) -> int | None:
        """Return the mandatory position size, when this timeframe has one."""
        return None

    @classmethod
    def fixed_backtest_quantity_for_timeframe(cls, timeframe: str) -> int | None:
        return cls.fixed_quantity_for_timeframe(timeframe)

    # False when it can't be sized from capital per trade (e.g. it trades option lots).
    capital_sizing: ClassVar[bool] = True
    # A blank fixed size can mean one lot of the selected instrument.
    default_instrument_lot: ClassVar[bool] = False
    # Multi-leg strategies may trade auxiliary symbols without letting those quantities alter
    # the configured instrument's directional position, sizing, or protective stops.
    primary_symbol_only: ClassVar[bool] = False
    # Retain the entry-order average across reductions and restarts for direct positions.
    track_primary_entry_fill: ClassVar[bool] = False
    # Independent option legs receive their preselected ticks and may have one order each.
    independent_option_legs: ClassVar[bool] = False
    # Strategies whose execution or hedge legs are options must reconcile every option on the
    # broker account. This catches an order accepted just before a crash even when no database
    # signal was saved for its dynamically selected contract.
    reconcile_option_positions: ClassVar[bool] = False
    reconcile_external_nifty_longs: ClassVar[bool] = False
    # A direct-contract strategy may release a previous contract after all its trades settle.
    reconcile_closed_contract_history: ClassVar[bool] = True
    # Continue with normal order-level checks when a periodic broker snapshot is unavailable.
    # Startup reconciliation and a periodic audit that finds a mismatch still fail closed.
    trade_without_periodic_snapshot: ClassVar[bool] = False
    # Keep the worker and exposure intact while a failed broker audit is retried.
    keep_running_on_reconciliation_error: ClassVar[bool] = False
    # An active worker can size orders from its broker-confirmed fills while audits run.
    trade_during_reconciliation: ClassVar[bool] = False
    # Most strategies resume repricing an open option entry after a process restart. Strategies
    # with cloud-only risk state can disable that: their on_start() must cancel/contain the entry,
    # and the runner must not race that cancellation by making the entry more executable.
    resume_pending_option_entries: ClassVar[bool] = True

    # Use explicit strategy limits and take ownership of expiration and cancellation.
    manages_limit_orders: ClassVar[bool] = False
    # A single executable limit attempt avoids chasing a stale option signal.
    cancel_unfilled_option_entries: ClassVar[bool] = False
    # Opt in only when a strategy deliberately maintains fresh option-chain/stream snapshots.
    # Other option strategies retain the default fresh-depth REST pricing behavior.
    low_latency_option_pricing: ClassVar[bool] = False
    # Quote age for strategies that place directly at the streamed ask or bid.
    # Risk-reducing exits retain protected fallback pricing when that book is unavailable.
    best_option_quote_age_ms: ClassVar[float | None] = None
    # Reserve the exact client id and recovery state in memory, then submit to the broker
    # before persisting the order intent. A strategy can opt out if it needs durable intent
    # before dispatch to cover a process crash between submission and persistence.
    low_latency_order_submission: ClassVar[bool] = True
    low_latency_submission_brokers: ClassVar[tuple[str, ...]] = ()
    # Queue directly into Arrow's placement executor during dispatch-first admission.
    inline_arrow_dispatch: ClassVar[bool] = False
    # An owned terminal broker update can release the next decision while its ledger write finishes.
    advance_after_terminal_order: ClassVar[bool] = False
    # Optional telemetry objective for local dispatch. Submission deadlines are separate.
    broker_dispatch_target_ms: ClassVar[float | None] = None
    fast_reversal_ledger: ClassVar[bool] = False
    # Some strategies depend on execution features of a specific broker adapter.
    # Strategy Tester can still read historical data from other supported brokers.
    required_execution_brokers: ClassVar[tuple[str, ...]] = ()
    # A strategy with a hard local deadline may request a faster idle clock without increasing
    # polling frequency for every other deployment.
    clock_interval: ClassVar[float | None] = None

    # Timeframes this strategy may run on, and the one new deployments get by default.
    timeframes: ClassVar[tuple[str, ...]] = DEFAULT_TIMEFRAMES
    default_timeframe: ClassVar[str] = "5m"
    bar_offset_seconds: ClassVar[int] = 0

    @classmethod
    def reconciles_all_options(cls, symbol: str) -> bool:
        """Whether this deployment can select option contracts beyond its configured symbol."""
        return cls.reconcile_option_positions

    @classmethod
    def uses_instrument_lot(cls, symbol: str) -> bool:
        """Whether fixed-size orders use the configured instrument's actual trading lot."""
        return False

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        """Raise ValueError for an instrument the strategy cannot run on."""

    @classmethod
    def check_backtest_symbol(cls, symbol: str) -> None:
        """Validate the instrument supplied to the historical replay."""
        cls.check_symbol(symbol)

    def __init__(self, params: BaseModel, ctx: "StrategyContext", bar_seconds: int = 60) -> None:
        self.params = params
        self.ctx = ctx
        self.bar_seconds = bar_seconds  # the instance's timeframe
        self._bars = BarBuilder(bar_seconds, self.bar_offset_seconds)

    async def on_start(self) -> None:
        """Called once when the instance starts (indicators start empty)."""

    async def on_tick(self, tick: Tick) -> None:
        """Every price update. The default builds bars and calls on_bar."""
        if bar := self._bars.add(tick):
            await self.on_bar(bar)

    async def on_bar(self, bar: Bar) -> None:
        """A completed bar of the instance's timeframe (`self.bar_seconds`)."""

    async def on_clock(self, now: datetime) -> None:
        """Called every few seconds (`strategy_clock_interval`) when no ticks are waiting, so
        time-based rules (e.g. an intraday square-off) don't depend on a price update arriving."""

    async def on_stop(self) -> None:
        """Called when the instance stops."""

    def submission_recovery_state(self) -> dict | None:
        """Structured strategy state to bind to a risk-increasing order intent.

        The runner captures it in memory with the exact broker client id before sending the
        order, then persists it according to ``low_latency_order_submission``. Strategies with
        cloud-managed protection can override it so a late fill can restore risk state without
        parsing human-readable reasons or guessing from fill prices.
        """
        return None

    def expects_reversal_after_close(self) -> bool:
        """Whether this strategy is waiting for an old leg to close before a new entry."""
        return False
