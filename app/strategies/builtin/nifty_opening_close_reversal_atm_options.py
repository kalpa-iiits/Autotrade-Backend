"""Trade the opening-close range on the selected instrument or on NIFTY spot."""

import asyncio
import logging
from datetime import date, datetime, time, timedelta
from math import isfinite
from time import monotonic_ns

from pydantic import BaseModel, ConfigDict, Field

from app.brokers import OrderError
from app.brokers.base import Candle, OptionContract
from app.orders.schemas import Product
from app.strategies.base import OPENING_EXECUTION_BROKERS, MARKET_OPEN, OptionEntryLimits, Strategy, Tick
from app.strategies.builtin.nifty_opening_close_reversal_replay import (
    IST,
    ONE_MINUTE,
    OPENING_CLOSE_OFFSETS,
    REFERENCE_CANDLE_START,
    REFERENCE_READY,
    TRAILING_STOP_STAGES,
    OpeningCloseReversalReplay,
    ReplayPath,
    complete_session_candles,
    opening_close_cross_prices,
    opening_close_side,
    opening_close_trailing_stop,
)
from app.strategies.builtin.nifty_previous_candle_reversal_atm_options import ATMOptionLegs
from app.strategies.instruments import OPTION_SYMBOL


NIFTY_SPOT = "NSE:NIFTY50-INDEX"
NIFTY_SPOT_SYMBOLS = (NIFTY_SPOT, "NSE:NIFTY 50")
CONTRACT_WARMUP_START = time(9, 0)
CONTRACT_RETRY_INTERVAL = timedelta(seconds=30)
SPOT_TIMEOUT = timedelta(seconds=5)
MAX_QUEUE_AGE_NS = 1_000_000_000
LOCAL_DISPATCH_TARGET_MS = 2.0
ENTRY_DISPATCH_MS = 50
ENTRY_DISPATCH_NS = ENTRY_DISPATCH_MS * 1_000_000
EXIT_RETRY = timedelta(milliseconds=500)
POSITION_UPDATE_GRACE = timedelta(seconds=2)
FYERS_CUTOFF_CHANGE = date(2026, 12, 7)
LEGACY_LIVE_SQUARE_OFF = time(15, 24)
LIVE_SQUARE_OFF = time(15, 19)
ARROW_CASH_SQUARE_OFF = time(15, 9)
LIVE_SQUARE_OFF_NOTE = (
    f"Live FYERS square-off starts at {LIVE_SQUARE_OFF:%H:%M} IST from "
    f"{FYERS_CUTOFF_CHANGE:%d %b %Y}. Arrow cash positions square off at {ARROW_CASH_SQUARE_OFF:%H:%M} IST"
)


def live_square_off(day: date) -> time:
    return LEGACY_LIVE_SQUARE_OFF if day < FYERS_CUTOFF_CHANGE else LIVE_SQUARE_OFF


def _broker_square_off(ctx, day: date) -> time:
    if (getattr(ctx, "broker_name", None) == "arrow"
            and ctx.symbol.startswith(("NSE:", "BSE:")) and ctx.symbol not in NIFTY_SPOT_SYMBOLS
            and not OPTION_SYMBOL.search(ctx.symbol) and not ctx.symbol.endswith("FUT")):
        return ARROW_CASH_SQUARE_OFF
    return live_square_off(day)


def _broker_title(ctx) -> str:
    return (getattr(ctx, "broker_name", None) or "fyers").upper()


class _BrokerPositionMismatch(OrderError):
    def __init__(self, broker: str, symbol: str, expected: int, actual: int) -> None:
        super().__init__(f"{broker} reports {actual} intraday units of {symbol}, expected {expected}")
        self.symbol = symbol
        self.expected = expected
        self.actual = actual


async def _verify_broker_position(ctx, symbol: str, owned: int) -> None:
    try:
        async with asyncio.timeout(2):
            actual = await ctx.broker_position_quantity(symbol, Product.INTRADAY)
    except Exception as exc:
        raise OrderError(f"Could not verify the {_broker_title(ctx)} intraday position for {symbol}") from exc
    if actual != owned:
        raise _BrokerPositionMismatch(_broker_title(ctx), symbol, owned, actual)
    if ctx.position != owned or ctx.order_pending:
        raise OrderError(f"Position ownership changed while verifying {symbol}")


class _OpeningCloseInstrument:
    def __init__(self, ctx, *, max_quote_age_ms: float, max_spread_pct: float) -> None:
        self._ctx = ctx
        self.held = ctx.symbol
        self.expected_quantity: int | None = None
        self._option = OPTION_SYMBOL.search(ctx.symbol) is not None
        self._max_quote_age_ms = max_quote_age_ms
        self._max_spread_pct = max_spread_pct

    @property
    def position(self) -> int:
        return self._ctx.position

    def clear_held(self) -> None:
        self.expected_quantity = None

    def validate_quantity(self, quantity: int) -> None:
        lot = self._ctx.lot_size
        if lot <= 0:
            raise OrderError(f"The exchange lot size for {self.held} is unavailable")
        if quantity < lot or quantity % lot:
            raise OrderError(f"{self.held}: quantity {quantity} must be a positive multiple of the {lot}-unit exchange lot")

    async def open_direction(self, direction: int, today: date, reason: str, *, dispatch_before_ns: int):
        if not self._ctx.entry_orders_available:
            return
        quantity = self._ctx.quantity
        try:
            self.validate_quantity(quantity)
        except OrderError as exc:
            self._ctx.log(str(exc))
            return
        self.expected_quantity = quantity
        submit = self._ctx.buy if direction > 0 else self._ctx.sell
        limits = None
        if self._option:
            limits = OptionEntryLimits(
                submit_before=datetime.combine(today, _broker_square_off(self._ctx, today), IST),
                max_quote_age_ms=self._max_quote_age_ms, max_spread_pct=self._max_spread_pct,
                stream_only=True, dispatch_before_ns=dispatch_before_ns,
            )
        await submit(quantity, reason, symbol=self.held, product=Product.INTRADAY, option_entry_limits=limits)

    async def exit(self, reason: str) -> None:
        owned = self.position
        if not owned:
            return
        await _verify_broker_position(self._ctx, self.held, owned)
        await self._ctx.close_position(self.held, owned, reason, product=Product.INTRADAY)


class _OpeningCloseATMOptions(ATMOptionLegs):
    """Pin one call and put to the same strike and expiry for the whole session."""

    def __init__(self, ctx, *, max_quote_age_ms: float, max_spread_pct: float) -> None:
        super().__init__(ctx, max_quote_age_ms=max_quote_age_ms, max_spread_pct=max_spread_pct)
        self._pairs_by_strike: dict[float, dict[str, OptionContract]] = {}
        self._pair: dict[str, OptionContract] = {}
        self._books_seen: set[str] = set()
        self._prime_task: asyncio.Task | None = None

    def clear_pair(self) -> None:
        if self._prime_task is not None:
            self._prime_task.cancel()
        self._pair.clear()
        self._books_seen.clear()
        self._watch_pair(set())

    async def load_contracts(self, today: date | None = None) -> None:
        today = today or datetime.now(IST).date()
        await super().load_contracts(today)
        expiry = min((option.expiry for option in self._contracts if option.expiry >= today), default=None)
        strikes: dict[float, dict[str, OptionContract]] = {}
        for option in self._contracts:
            if option.expiry != expiry or option.lot <= 0 or not isfinite(option.strike) or option.strike <= 0:
                continue
            legs = strikes.setdefault(option.strike, {})
            existing = legs.get(option.kind)
            if existing is None or option.symbol < existing.symbol:
                legs[option.kind] = option

        self._pairs_by_strike = {
            strike: legs for strike, legs in strikes.items()
            if "CE" in legs and "PE" in legs and legs["CE"].lot == legs["PE"].lot
        }

    def pin_pair(self, reference: float) -> bool:
        strike = min(self._pairs_by_strike, key=lambda price: (abs(price - reference), price), default=None)
        if strike is None:
            return False
        self._pair = self._pairs_by_strike[strike]
        symbols = {self._pair["CE"].symbol, self._pair["PE"].symbol}
        self._watch_pair(symbols)
        self._prime_task = asyncio.create_task(self._prime_books(symbols), name="nifty-opening-close-bbo-warmup")
        expiry = self._pair["CE"].expiry
        self._ctx.log(f"Pinned ATM strike {strike:g} for {expiry:%d %b} from the NIFTY reference {reference:.2f}")
        return True

    def _watch_pair(self, symbols: set[str]) -> None:
        self._desired_preselected = symbols
        task = self._preselection_task
        if symbols != self._preselected and (task is None or task.done()):
            self._preselection_task = asyncio.create_task(
                self._sync_preselection(), name="nifty-opening-close-atm-subscription",
            )

    async def _observe_book(self, symbol: str) -> None:
        quote = await self._ctx.stream_executable_quote(
            symbol, "BUY", max_age_seconds=self.max_quote_age_ms / 1_000,
        )
        if quote is not None:
            self._books_seen.add(symbol)

    async def _prime_books(self, symbols: set[str]) -> None:
        """Warm both pinned options independently of the first entry signal."""
        try:
            async with asyncio.timeout(ENTRY_DISPATCH_MS / 1_000):
                while missing := symbols - self._books_seen:
                    for symbol in missing:
                        await self._observe_book(symbol)
                    if symbols - self._books_seen:
                        await asyncio.sleep(0.001)
        except TimeoutError:
            return

    async def _wait_for_initial_book(self, symbol: str, deadline_ns: int) -> None:
        if symbol in self._books_seen:
            return
        remaining = (deadline_ns - monotonic_ns()) / 1_000_000_000
        if remaining <= 0:
            return
        # The first quote follows the subscription asynchronously. Any wait uses the
        # original spot-trigger budget. The runner still validates the book at dispatch.
        try:
            async with asyncio.timeout(remaining):
                while symbol not in self._books_seen and monotonic_ns() < deadline_ns:
                    await self._observe_book(symbol)
                    if symbol not in self._books_seen:
                        await asyncio.sleep(0.001)
        except TimeoutError:
            return

    async def stop(self) -> None:
        if self._prime_task is not None:
            self._prime_task.cancel()
            await asyncio.gather(self._prime_task, return_exceptions=True)
        await super().stop()

    async def open_direction(
        self, direction: int, today: date, reason: str, *, dispatch_before_ns: int,
    ):
        if not self._ctx.entry_orders_available:
            self._ctx.log(f"Skipped {reason} because the daily order limit was reached")
            return None
        contract = self._pair.get("CE" if direction > 0 else "PE")
        if contract is None:
            self._ctx.log(f"Skipped {reason} because the session ATM pair was unavailable")
            return None
        await self._wait_for_initial_book(contract.symbol, dispatch_before_ns)
        self.held = contract.symbol
        self.expected_quantity = int(contract.lot)
        return await self._ctx.buy(
            self.expected_quantity,
            f"{reason} on ATM {contract.kind} {contract.strike:g} {contract.expiry:%d %b}",
            symbol=contract.symbol,
            product=Product.INTRADAY,
            option_entry_limits=OptionEntryLimits(
                submit_before=datetime.combine(today, _broker_square_off(self._ctx, today), IST),
                max_quote_age_ms=self.max_quote_age_ms,
                max_spread_pct=self.max_spread_pct,
                stream_only=True,
                dispatch_before_ns=dispatch_before_ns,
            ),
        )

    async def exit(self, reason: str):
        held = self._refresh_held()
        owned = int(self._ctx.position)
        if not held or owned <= 0:
            raise OrderError("No owned long option to close")
        await _verify_broker_position(self._ctx, held, owned)
        return await self._ctx.sell(owned, reason, symbol=held, product=Product.INTRADAY)


class NiftyOpeningCloseReversalATMOptions(Strategy):
    name = "nifty_opening_close_reversal_atm_options"
    reference_ready = REFERENCE_READY
    cross_offsets = OPENING_CLOSE_OFFSETS
    reference_reversal_reason = f"Opposite cross of the {REFERENCE_CANDLE_START:%H:%M} NIFTY spot reference"
    trailing_stop_stages = TRAILING_STOP_STAGES
    description = (
        f"Flip at the selected instrument’s {REFERENCE_CANDLE_START:%H:%M} IST candle close or one point above it. Trade the selected stock "
        f"or option directly, or choose NIFTY 50 spot to trade its ATM call and put. {LIVE_SQUARE_OFF_NOTE}."
    )
    tags = ("Reversal", "Stocks", "Options", "Low latency")
    timeframes = ("1m",)
    default_timeframe = "1m"
    capital_sizing = False
    reconcile_option_positions = True
    resume_pending_option_entries = False
    low_latency_option_pricing = True
    low_latency_order_submission = True
    broker_dispatch_target_ms = LOCAL_DISPATCH_TARGET_MS
    fast_reversal_ledger = True
    best_option_quote_age_ms = float(ENTRY_DISPATCH_MS)
    clock_interval = 0.25
    required_execution_brokers = OPENING_EXECUTION_BROKERS
    retry_zero_position_after_fill = True
    backtest_note = (
        "Gross P&L from observed 1-minute candles on the selected instrument. "
        "NIFTY spot tests report index P&L for the ATM option setup. "
        "The default intraminute path is open–high–low–close. "
        f"Historical replay exits at 15:30 IST. {LIVE_SQUARE_OFF_NOTE}."
    )
    backtest_realized_drawdown = True

    class Params(BaseModel):
        model_config = ConfigDict(extra="forbid")
        replay_path: ReplayPath = "high_first"
        max_quote_age_ms: float = Field(ENTRY_DISPATCH_MS, gt=0, le=ENTRY_DISPATCH_MS)
        max_spread_pct: float = Field(2.0, gt=0, allow_inf_nan=False)
        max_close_seconds: float = Field(5.0, gt=0, allow_inf_nan=False)

    @classmethod
    def reconciles_all_options(cls, symbol: str) -> bool:
        return symbol in NIFTY_SPOT_SYMBOLS

    @classmethod
    def uses_instrument_lot(cls, symbol: str) -> bool:
        return cls.backtest_symbol is None and symbol not in NIFTY_SPOT_SYMBOLS

    @classmethod
    def backtest_assumptions(cls, params: Params) -> tuple[str, ...]:
        path = "open–high–low–close" if params.replay_path == "high_first" else "open–low–high–close"
        lower, upper = cls.cross_offsets
        boundaries = f"reference {lower:+g} and reference {upper:+g}" if lower else f"reference and reference +{upper:g}"
        return (
            f"Use the {path} path for observed one-minute candles. Direct charts require the reference and closing candles.",
            f"The reversal levels are {boundaries}. A touch or a gap beyond an edge can flip the position.",
            "The 15:30 exit is based on the 15:29 minute close.",
            "Drawdown uses realized net P&L after each completed trade, starting at zero each year",
        )

    @classmethod
    def rules(cls, p: Params) -> list[dict]:
        lower, upper = cls.cross_offsets
        above = f"at or above the reference plus {upper:g} {'point' if upper == 1 else 'points'}"
        below = f"at or below the reference minus {-lower:g} points" if lower else "at or below the reference"
        direct = cls.backtest_symbol is None
        reference_source = "selected instrument's" if direct else "NIFTY spot"
        return [
            {"kind": "filter", "title": "Fixed opening reference", "conditions": [
                f"Use the {reference_source} {REFERENCE_CANDLE_START:%H:%M} IST one-minute candle close for the entire session",
                "With NIFTY spot selected, pin the nearest listed call and put pair for the session. Choose the lower strike on a tie",
                f"Evaluate every print from {cls.reference_ready:%H:%M}. Prices strictly inside the buffer keep the current side",
            ]},
            {"kind": "entry_long", "title": "Above the reference", "conditions": [
                (f"Go long when the signal price first trades {above} or returns from below" if direct else
                 f"Buy one ATM CE lot when spot first trades {above} or returns from below"),
                ("Buy the selected instrument, or buy one ATM CE lot in NIFTY spot mode" if direct else
                 "Close any held PE and confirm the fill before buying the CE"),
            ]},
            {"kind": "entry_short", "title": "Below the reference", "conditions": [
                (f"Go short when the signal price first trades {below} or returns from above" if direct else
                 f"Buy one ATM PE lot when spot first trades {below} or returns from above"),
                ("Sell the selected instrument, or buy one ATM PE lot in NIFTY spot mode" if direct else
                 "Close any held CE and confirm the fill before buying the PE"),
            ]},
            {"kind": "exit", "title": "Trailing stop and session close", "conditions": [
                *(f"A favorable move of {trigger} spot points from the entry signal "
                  + (f"locks {locked} spot points" if locked else "moves the stop to breakeven")
                  for trigger, locked in cls.trailing_stop_stages),
                "Keep the stop in strategy memory and tighten it as soon as spot reaches a higher stage",
                "Exit on a touch or breach of the armed stop, then wait for an opposite cross",
                LIVE_SQUARE_OFF_NOTE,
            ]},
            {"kind": "risk", "title": "Execution safeguards", "conditions": [
                "Confirm the existing position is flat before entering the other side",
                "Use protected limits for option orders, including on expiry day",
                f"Submit entries at the streamed best ask within {ENTRY_DISPATCH_MS} ms of the spot "
                "trigger or confirmed flat on a reversal",
                f"Record a {LOCAL_DISPATCH_TARGET_MS:g} ms local broker dispatch objective for each leg",
                f"Entries require a fresh two-sided book within {p.max_quote_age_ms:g} ms and "
                f"a spread within {p.max_spread_pct:g}%",
                "Use the streamed best bid for exits when fresh, with protected fallback pricing",
                "Verify the broker’s live intraday position before sending a closing order",
                "Skip a crossing if the day's option contracts are unavailable or its entry ends flat. "
                "Evaluate the next crossing on its own",
                "A spot feed interruption pauses entries and attempts to flatten any exposure. "
                "With a valid reference, fresh ticks and flat positions, resume from a new live baseline",
                f"An incomplete fill or close taking over {p.max_close_seconds:g} seconds halts entries "
                "and attempts to flatten any exposure",
            ]},
        ]

    async def on_start(self) -> None:
        symbol = getattr(self.ctx, "symbol", NIFTY_SPOT)
        self._uses_atm = symbol in NIFTY_SPOT_SYMBOLS
        if self.backtest_symbol and not self._uses_atm:
            raise ValueError("Opening-close reversal requires the NIFTY 50 spot index")
        self._signal_instrument = "NIFTY spot" if self._uses_atm else symbol
        self._replay = OpeningCloseReversalReplay(
            self.ctx, self.params.replay_path, trailing_stop_stages=self.trailing_stop_stages,
            reference_ready=self.reference_ready, cross_offsets=self.cross_offsets,
            require_opening_sequence=self._uses_atm,
        )
        self.legs: _OpeningCloseATMOptions | _OpeningCloseInstrument | None = None
        self._contracts_day: date | None = None
        self._contracts_task: asyncio.Task[None] | None = None
        self._contracts_retry_at: datetime | None = None
        self._day: date | None = None
        self._new_session()
        if hasattr(self.ctx, "option_contracts"):
            legs_type = _OpeningCloseATMOptions if self._uses_atm else _OpeningCloseInstrument
            self.legs = legs_type(
                self.ctx,
                max_quote_age_ms=self.params.max_quote_age_ms,
                max_spread_pct=self.params.max_spread_pct,
            )
            self._entry_requested = int(bool(getattr(self.ctx, "entry_order_pending", False)))
            now = datetime.now(IST)
            if self.ctx.position or self.ctx.order_pending or getattr(self.ctx, "positions", {}):
                self._day = now.date()
                self._halt("recovered option exposure after a feed gap" if self._uses_atm
                           else "recovered instrument exposure after a feed gap")
            else:
                if self._uses_atm:
                    await self._load_contracts(now.date())
                else:
                    self.legs.validate_quantity(self.ctx.quantity)
                take_recovery_day = getattr(self.ctx, "take_opening_close_recovery_day", None)
                if (
                    self.reference_ready <= now.time() < _broker_square_off(self.ctx, now.date())
                    and take_recovery_day is not None and take_recovery_day() == now.date()
                ):
                    await self._recover_opening_reference(now.date())

    def _new_session(self) -> None:
        if isinstance(self.legs, _OpeningCloseATMOptions):
            self.legs.clear_pair()
        self._opening_minute: int | None = None
        self._reference: float | None = None
        self._options_ready = not self._uses_atm
        self._cross_prices: tuple[float, float] | None = None
        self._opening_close: float | None = None
        self._last_tick_at: datetime | None = None
        self._spot_recovery_pending = False
        self._dropped_ticks = getattr(self.ctx, "dropped_ticks", 0)
        self._last_side = 0
        self._waiting_for_live_baseline = False
        self._direction = 0
        self._entry_spot: float | None = None
        self._trailing_stop: float | None = None
        self._entry_trigger_ns: int | None = None
        self._entry_requested = 0
        self._entry_started: datetime | None = None
        self._close_started: datetime | None = None
        self._retry_at: datetime | None = None
        self._halted = False
        self._finished = False
        self._exit_reason = ""

    def _start_day(self, day: date) -> None:
        if day == self._day:
            return
        self._day = day
        if self.ctx.position or self.ctx.order_pending:
            self._halt("carried position or pending order into a new session")
            return
        self._new_session()

    async def _recover_opening_reference(self, day: date) -> None:
        self._start_day(day)
        if self._halted:
            return
        history_requested_at = datetime.now(IST)
        try:
            async with asyncio.timeout(5):
                candles = await self.ctx.history("1", days=0)
        except (OrderError, TimeoutError) as exc:
            self._halt(f"{_broker_title(self.ctx)} opening history was unavailable ({type(exc).__name__})")
            return
        now = datetime.now(IST)
        if now.date() != day or now.time() >= _broker_square_off(self.ctx, day):
            self._halt("the session became ineligible while loading the opening reference")
            return
        if self.ctx.position or self.ctx.order_pending or getattr(self.ctx, "positions", {}):
            self._halt("position or order exposure appeared while loading the opening reference")
            return
        opened = datetime.combine(day, MARKET_OPEN, IST)
        ready = datetime.combine(day, self.reference_ready, IST)
        expected = ([opened + minute * ONE_MINUTE for minute in range((ready - opened) // ONE_MINUTE)]
                    if self._uses_atm else [ready - ONE_MINUTE])
        opening = [
            candle for candle in candles
            if candle.start.tzinfo is not None and expected[0] <= candle.start < ready
        ]
        if [candle.start for candle in opening] != expected or any(
            candle.close is None or not isfinite(candle.close) or candle.close <= 0 for candle in opening
        ):
            self._halt(f"{_broker_title(self.ctx)} did not return all valid opening candles in order")
            return
        self._opening_minute = self._opening_last_minute
        self._opening_close = opening[-1].close
        if self._capture_reference():
            self._spot_recovery_pending = True
            self.ctx.log(
                f"Recovered the {day} {expected[-1]:%H:%M} {self._signal_instrument} candle close "
                f"{self._opening_close:.2f} from {_broker_title(self.ctx)}",
                level=logging.WARNING,
            )
            self._recover_activation(candles, ready, history_requested_at)

    def _recover_activation(self, candles: list[Candle], ready: datetime, history_requested_at: datetime) -> None:
        """Allow a strategy with a separate activation level to recover it before trading."""

    async def _load_contracts(self, day: date) -> None:
        await self.legs.load_contracts(day)
        self._contracts_day = day

    def _schedule_contract_refresh(self, now: datetime) -> None:
        if (
            not self._uses_atm or self._contracts_day == now.date()
            or not CONTRACT_WARMUP_START <= now.time() < _broker_square_off(self.ctx, now.date())
            or (self._contracts_task is not None and not self._contracts_task.done())
            or (self._contracts_retry_at is not None and now < self._contracts_retry_at)
        ):
            return
        self._contracts_retry_at = now + CONTRACT_RETRY_INTERVAL
        self._contracts_task = asyncio.create_task(
            self._refresh_contracts(now.date()), name="nifty-opening-close-contract-refresh",
        )

    async def _refresh_contracts(self, day: date) -> None:
        try:
            await self._load_contracts(day)
        except Exception as exc:
            self.ctx.log(f"Could not refresh the {day} option contracts: {exc}")

    def _halt(self, reason: str) -> None:
        if not self._halted:
            self._exit_reason = reason
            self.ctx.log(f"Opening-close reversal halted: {reason}", level=logging.WARNING)
        self._halted = True
        self._direction = 0
        self._entry_spot = None
        self._trailing_stop = None

    def _pause_spot(self, reason: str) -> None:
        if self._reference is None:
            self._halt(reason)
            return
        self._last_tick_at = None
        self._dropped_ticks = getattr(self.ctx, "dropped_ticks", 0)
        if self._spot_recovery_pending:
            return
        self._spot_recovery_pending = True
        self._direction = 0
        self._entry_spot = None
        self._entry_trigger_ns = None
        self._trailing_stop = None
        self._exit_reason = f"{self._signal_instrument} feed interrupted: {reason}"
        self._reset_spot_recovery()
        self.ctx.log(f"{self._exit_reason}; paused for fresh ticks and flat positions", level=logging.WARNING)

    def _reset_spot_recovery(self) -> None:
        """Reset any extra activation state that depends on continuous spot data."""

    def _spot_recovery_is_flat(self) -> bool:
        if self.ctx.position or self.ctx.order_pending or getattr(self.ctx, "positions", {}):
            return False
        paired_strategies_are_flat = getattr(self.ctx, "spot_feed_recovery_is_flat", None)
        return paired_strategies_are_flat is None or paired_strategies_are_flat()

    def _resume_spot(self) -> bool:
        if not self._spot_recovery_is_flat():
            return False
        self._spot_recovery_pending = False
        self._waiting_for_live_baseline = True
        self._last_side = 0
        self.ctx.log(f"{self._signal_instrument} feed resumed with flat positions; establishing a fresh baseline",
                     level=logging.WARNING)
        return True

    def _skip_entry(self, reason: str) -> None:
        self.ctx.log(f"Opening-close reversal skipped an entry: {reason}", level=logging.WARNING)
        self._exit_reason = reason
        self._direction = 0
        self._entry_spot = None
        self._trailing_stop = None
        self._entry_trigger_ns = None

    def _square_off(self, cutoff: time) -> None:
        if not self._finished:
            self._retry_at = None
        self._finished = True
        self._direction = 0
        self._entry_spot = None
        self._trailing_stop = None
        self._exit_reason = f"{cutoff:%H:%M} IST {_broker_title(self.ctx)} intraday square-off"

    async def on_tick(self, tick: Tick) -> None:
        if self.legs is None or tick.symbol != self.ctx.symbol:
            return
        now = tick.at.astimezone(IST)
        if now.time() < MARKET_OPEN:
            self._schedule_contract_refresh(now)
            return
        self._start_day(now.date())
        self._settle_entry()
        cutoff = _broker_square_off(self.ctx, now.date())
        if now.time() >= cutoff:
            self._square_off(cutoff)
        elif not self._halted and not self._finished:
            self._process_spot_tick(tick, now)
        await self._drive_execution(now)

    def _process_spot_tick(self, tick: Tick, now: datetime) -> None:
        if not isfinite(tick.price) or tick.price <= 0:
            self._pause_spot(f"invalid {self._signal_instrument} price {tick.price!r}")
            return
        if tick.received_ns is not None:
            queued_ns = monotonic_ns() - tick.received_ns
            if queued_ns > MAX_QUEUE_AGE_NS:
                self._pause_spot(f"{self._signal_instrument} tick queued for {queued_ns / 1_000_000_000:.3f}s")
                return
        dropped_ticks = getattr(self.ctx, "dropped_ticks", 0)
        if dropped_ticks != self._dropped_ticks:
            self._pause_spot(f"runner dropped {dropped_ticks - self._dropped_ticks} {self._signal_instrument} ticks")
            return
        if self._last_tick_at is not None:
            elapsed = now - self._last_tick_at
            if elapsed < timedelta(0):
                self._pause_spot(f"out-of-order {self._signal_instrument} timestamp ({elapsed.total_seconds():.3f}s)")
                return
            if elapsed > SPOT_TIMEOUT and (self._uses_atm or self._reference is not None):
                self._pause_spot(f"{self._signal_instrument} tick gap of {elapsed.total_seconds():.3f}s")
                if self._halted:
                    return
        self._observe_spot(tick.price, now, tick.received_ns or monotonic_ns())

    def _observe_spot(self, spot: float, now: datetime, received_ns: int) -> None:
        self._schedule_contract_refresh(now)
        if now.time() < self.reference_ready:
            minute = now.hour * 60 + now.minute
            if self._uses_atm and self._opening_minute is None:
                opened = datetime.combine(now.date(), MARKET_OPEN, IST)
                if now - opened > SPOT_TIMEOUT:
                    self._halt("the opening reference candle was not observed")
                    return
            self._opening_minute = minute
            self._opening_close = spot
        elif self._reference is None:
            if not self._capture_reference():
                return

        self._last_tick_at = now
        if self._spot_recovery_pending and not self._resume_spot():
            return
        if self._cross_prices is not None:
            self._prepare_entry_options()
            if not self._halted:
                self._signal(spot, received_ns, self._cross_prices)

    @property
    def _opening_last_minute(self) -> int:
        return self.reference_ready.hour * 60 + self.reference_ready.minute - 1

    def _opening_reference(self) -> float | None:
        reference = self._opening_close
        if self._opening_minute != self._opening_last_minute or reference is None:
            self._halt("the opening reference candle was not observed")
            return None
        return reference

    def _capture_reference(self) -> bool:
        reference = self._opening_reference()
        if reference is None:
            return False
        self._reference = reference
        self._cross_prices = opening_close_cross_prices(reference, self.cross_offsets)
        return True

    def _prepare_entry_options(self) -> None:
        if not self._options_ready and self._reference is not None and self._contracts_day == self._day:
            self._options_ready = self._select_entry_options()

    def _select_entry_options(self) -> bool:
        if self.legs.pin_pair(self._reference):
            return True
        self._halt("no valid call and put pair was listed in the nearest expiry")
        return False

    def _signal(self, spot: float, received_ns: int, cross_prices: tuple[float, float]) -> None:
        side = opening_close_side(spot, cross_prices)
        if self._waiting_for_live_baseline:
            if side and self._spot_recovery_is_flat():
                self._last_side = side
                self._waiting_for_live_baseline = False
                self.ctx.log(
                    f"{_broker_title(self.ctx)} reference recovery armed at live spot {spot:.2f}; waiting for the next crossing",
                    level=logging.WARNING,
                )
            return
        stop = self._trailing_stop
        stop_hit = stop is not None and self._direction * (spot - stop) <= 0
        if stop_hit:
            self._direction = 0
            self._entry_spot = None
            self._trailing_stop = None
            if self._close_started is None:
                self._exit_reason = f"{self._signal_instrument} trailing stop"

        if side and side != self._last_side:
            self._last_side = side
            if not self._options_ready:
                self._skip_entry("the current session option contracts are still loading")
                return
            if self._entry_requested and self.ctx.order_pending:
                if self._direction and side != self._entry_requested:
                    self._skip_entry("a new crossing arrived while the previous ATM entry was pending")
                return
            self._direction = side
            self._entry_spot = spot
            self._trailing_stop = None
            self._entry_trigger_ns = received_ns
            if not stop_hit and self._close_started is None:
                self._exit_reason = (self.reference_reversal_reason if self._uses_atm else
                                     f"Opposite cross of the {self._signal_instrument} opening close")
        elif self._entry_spot is not None:
            self._trailing_stop = opening_close_trailing_stop(
                self._entry_spot, self._direction, spot, stop, stages=self.trailing_stop_stages,
            )

    async def on_clock(self, now: datetime) -> None:
        if self.legs is None:
            return
        now = now.astimezone(IST)
        self._schedule_contract_refresh(now)
        if now.time() < MARKET_OPEN:
            return
        self._start_day(now.date())
        cutoff = _broker_square_off(self.ctx, now.date())
        if now.time() >= cutoff:
            self._square_off(cutoff)
        elif not self._halted:
            if (self._last_tick_at is not None and (self._uses_atm or self._reference is not None)
                    and (elapsed := now - self._last_tick_at) > SPOT_TIMEOUT):
                self._pause_spot(f"no {self._signal_instrument} ticks for {elapsed.total_seconds():.3f}s")
            elif now.time() >= self.reference_ready:
                if self._reference is not None or self._capture_reference():
                    self._prepare_entry_options()
        await self._drive_execution(now)

    def _settle_entry(self) -> None:
        if not self._entry_requested or self.ctx.order_pending:
            return
        legs = self.legs
        if not self._finished and not self._halted:
            has_exposure = bool(self.ctx.position or getattr(self.ctx, "positions", {}))
            expected_fill = self._entry_requested * legs.position == legs.expected_quantity
            # Invalidating a pending entry clears its direction until the order settles.
            if has_exposure and self._direction != self._entry_requested:
                if not self._spot_recovery_pending or not expected_fill:
                    self._halt("the invalidated ATM entry filled before cancellation")
            elif not expected_fill:
                if has_exposure:
                    self._halt("the ATM entry became terminal with an incomplete or unexpected fill")
                else:
                    self._skip_entry("the ATM entry ended without a fill")
                    legs.clear_held()
        self._entry_requested = 0
        self._entry_started = None
        self._retry_at = None

    def _can_retry_broker_position(self, mismatch: _BrokerPositionMismatch) -> bool:
        if (
            not self.retry_zero_position_after_fill or mismatch.actual != 0
            or self._finished or self._halted or self.ctx.order_pending
            or self.ctx.position != mismatch.expected or abs(mismatch.expected) != self.legs.expected_quantity
            or getattr(self.ctx, "positions", {}) != {mismatch.symbol: mismatch.expected}
        ):
            return False
        filled_at = getattr(self.ctx, "entry_fill_at", None)
        if filled_at is None or filled_at.utcoffset() is None or self._close_started is None:
            return False
        now = datetime.now(IST)
        return (
            timedelta(0) <= now - filled_at < POSITION_UPDATE_GRACE
            and now - self._close_started < timedelta(seconds=self.params.max_close_seconds)
        )

    async def _drive_execution(self, now: datetime) -> None:
        legs = self.legs
        timeout = timedelta(seconds=self.params.max_close_seconds)
        if (
            not self._finished and self._close_started is not None
            and now - self._close_started > timeout
        ):
            self._halt("the old option leg did not close within the execution timeout")
        if self.ctx.order_pending:
            if self._entry_requested and (
                self._finished or self._entry_requested != self._direction
                or (self._entry_started is not None and now - self._entry_started > timeout)
            ):
                if not self._finished and not self._halted and self._direction:
                    self._skip_entry("the ATM entry was still pending after its signal or deadline changed")
                if self._retry_at is None or now >= self._retry_at:
                    self._retry_at = now + EXIT_RETRY
                    await self.ctx.cancel_pending_entry(self._exit_reason)
            if self.ctx.order_pending:
                return

        self._settle_entry()
        position = legs.position
        actual = (position > 0) - (position < 0)

        if actual and (actual != self._direction or self._close_started is not None):
            if self._retry_at is not None and now < self._retry_at:
                return
            held = legs.held
            positions = getattr(self.ctx, "positions", {})
            if (
                not held or (self._uses_atm and self.ctx.position < 0)
                or ((positions or not self._uses_atm) and positions != {held: self.ctx.position})
            ):
                self._halt("cannot safely identify a single owned position to flatten")
                return
            self._close_started = self._close_started or now
            self._retry_at = now + EXIT_RETRY
            self.ctx.start_execution_trace("exit")
            try:
                await legs.exit(self._exit_reason)
            except OrderError as exc:
                if isinstance(exc, _BrokerPositionMismatch) and self._can_retry_broker_position(exc):
                    if self._close_started == now:
                        self.ctx.log(
                            f"Waiting for {_broker_title(self.ctx)} to report the newly filled intraday position in {exc.symbol}",
                            level=logging.WARNING,
                        )
                else:
                    self._halt(str(exc))
                return
            if self.ctx.position or self.ctx.order_pending:
                return
            actual = 0

        if actual or not self._direction:
            if not actual:
                self._close_started = None
                legs.clear_held()
            return

        flat_ns = None
        if self._close_started is not None:
            flat_ns = getattr(self.ctx, "flat_confirmed_ns", None) or monotonic_ns()
        origin_ns = flat_ns or self._entry_trigger_ns
        if origin_ns is None:
            self._halt("the entry had no local trigger timestamp")
            return
        if flat_ns is not None and getattr(self.ctx, "broker_name", None) == "arrow":
            if not await self.ctx.wait_for_arrow_close_record(legs.held, origin_ns + ENTRY_DISPATCH_NS):
                self._skip_entry("Arrow close could not be recorded within the reversal deadline")
                self._close_started = None
                legs.clear_held()
                return
        self._close_started = None
        self._retry_at = None
        self._entry_requested = self._direction
        self._entry_started = now
        if flat_ns is None:
            self.ctx.start_execution_trace()
        else:
            self.ctx.start_execution_trace(flat_ns=flat_ns)
        direction = "LONG" if self._direction > 0 else "SHORT"
        await legs.open_direction(
            self._direction, now.date(),
            f"{self._signal_instrument} {direction} at {self._entry_spot:.2f}; reference {self._reference:.2f}",
            dispatch_before_ns=origin_ns + ENTRY_DISPATCH_NS,
        )
        # A definitive result is available immediately for a synchronous broker. Pending and
        # unknown outcomes are handled by the runner's terminal-order wakeup or next clock.
        self._settle_entry()
        if self._halted and self.ctx.position:
            await self._drive_execution(now)

    def submission_recovery_state(self) -> dict:
        return {
            "strategy": self.name,
            "day": self._day.isoformat(),
            "reference": self._reference,
            "direction": self._entry_requested,
            "entry_spot": self._entry_spot,
            "option_symbol": self.legs.held,
        }

    def expects_reversal_after_close(self) -> bool:
        return self._close_started is not None and bool(self._direction) and not (self._halted or self._finished)

    async def on_stop(self) -> None:
        if task := self._contracts_task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self.legs is not None:
            now = datetime.now(IST)
            self._square_off(_broker_square_off(self.ctx, now.date()))
            self._exit_reason = "Opening-close reversal stopped"
            try:
                await self._drive_execution(now)
            finally:
                if isinstance(self.legs, _OpeningCloseATMOptions):
                    await self.legs.stop()

    def backtest_candles(self, candles):
        return complete_session_candles(candles, allow_gaps=not self._uses_atm)

    async def on_backtest_candle(self, candle: Candle) -> None:
        await self._replay.on_backtest_candle(candle)
