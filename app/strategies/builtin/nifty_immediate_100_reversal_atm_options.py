"""Independent NIFTY ATM strategy activated by the first ±100-point move."""

import asyncio
import logging
from collections import Counter
from datetime import datetime, time
from math import isfinite

from app.brokers.base import Candle
from app.strategies.base import MARKET_OPEN
from app.strategies.builtin.nifty_opening_close_reversal_atm_options import (
    LIVE_SQUARE_OFF_NOTE,
    NIFTY_SPOT,
    NiftyOpeningCloseReversalATMOptions,
)
from app.strategies.builtin.nifty_opening_close_reversal_replay import (
    IST,
    ONE_MINUTE,
    REFERENCE_CANDLE_START,
    SESSION_CLOSE,
    SPOT_TICK,
    OpeningCloseReversalReplay,
    opening_close_cross_prices,
)


def _activation_levels(opening: float) -> tuple[float, float]:
    return round(opening - 100, 2), round(opening + 100, 2)


def _touched_level(price: float, levels: tuple[float, float]) -> float | None:
    lower, upper = levels
    if price >= upper:
        return upper
    if price <= lower:
        return lower
    return None


def _first_historical_touch(
    candles: list[Candle], start: datetime, through: datetime, levels: tuple[float, float],
) -> float | None:
    """Resolve the first touch from ordered, completed minutes before the handoff."""
    rows = [c for c in candles if c.start.tzinfo is not None and start <= c.start < through]
    counts = Counter(c.start for c in rows)
    expected = start
    lower, upper = levels
    for candle in rows:
        if candle.start != expected or counts[candle.start] != 1:
            raise ValueError("FYERS activation candles were incomplete or out of order")
        if any(value is None or not isfinite(value) or value <= 0
               for value in (candle.open, candle.high, candle.low, candle.close)) or not (
            candle.low <= min(candle.open, candle.close) <= max(candle.open, candle.close) <= candle.high
        ):
            raise ValueError("FYERS activation candle contained invalid prices")
        opening_touch = _touched_level(candle.open, levels)
        if opening_touch is not None:
            return opening_touch
        touched_upper, touched_lower = candle.high >= upper, candle.low <= lower
        if touched_upper and touched_lower:
            raise ValueError("the first FYERS activation candle touched both levels with an inside open")
        if touched_upper or touched_lower:
            return upper if touched_upper else lower
        expected += ONE_MINUTE
    if expected != through:
        raise ValueError("FYERS did not return all completed activation candles")
    return None


class _Immediate100Replay(OpeningCloseReversalReplay):
    _activation_prices: tuple[float, float] | None = None

    async def on_backtest_candle(self, candle: Candle) -> None:
        at = candle.start.astimezone(IST)
        if not MARKET_OPEN <= at.time() < SESSION_CLOSE:
            return
        if self._session_close is None or self._session_close.date() != at.date():
            self._activation_prices = None
        if at.time() < self._reference_ready:
            await super().on_backtest_candle(candle)
            if self._cross_prices is not None:
                self._activation_prices = _activation_levels(candle.close)
                self._cross_prices = None
            return

        levels = self._activation_prices
        if levels is None:
            await super().on_backtest_candle(candle)
            return
        if (reference := _touched_level(candle.open, levels)) is not None:
            self._activation_prices = None
            self._cross_prices = opening_close_cross_prices(reference, self._cross_offsets)
            await super().on_backtest_candle(candle)
            return

        # Replay just the remainder after an intraminute activation. From the next
        # minute onward, the ordinary opening-close replay handles all trade logic.
        extremes = (candle.high, candle.low) if self._high_first else (candle.low, candle.high)
        previous = candle.open
        for price in (*extremes, candle.close):
            if self._cross_prices is None:
                reference = _touched_level(price, levels)
                if reference is None:
                    continue
                self._activation_prices = None
                self._cross_prices = opening_close_cross_prices(reference, self._cross_offsets)
                previous = reference
            sell_at, buy_at = self._cross_prices
            if (stop := self._triggered_stop(price)) is not None:
                await self._exit(stop, at, "TRADE_SL")
            if previous < buy_at <= price:
                await self._cross(1, buy_at, at)
            elif price <= sell_at < previous:
                await self._cross(-1, sell_at, at)
            self._advance_stop(price)
            self.ctx.mark(price, at)
            previous = price

        if at + ONE_MINUTE == self._session_close and self.ctx.position:
            await self._exit(candle.close, self._session_close, "EOD")


class NiftyImmediate100ReversalATMOptions(NiftyOpeningCloseReversalATMOptions):
    name = "nifty_immediate_100_reversal_atm_options"
    reference_ready = time(9, 20)
    cross_offsets = (-SPOT_TICK, SPOT_TICK)
    backtest_symbol = NIFTY_SPOT
    backtest_note = (
        "Gross P&L from a NIFTY spot replay of complete 1-minute sessions. "
        "The default intraminute path is open–high–low–close. "
        f"Historical spot replay exits at 15:30 IST. {LIVE_SQUARE_OFF_NOTE}."
    )
    reference_reversal_reason = "Opposite cross of the immediate ±100 NIFTY spot reference"
    retry_zero_position_after_fill = False
    trailing_stop_stages = ((11, 10), (13, 12), (18, 17))
    description = (
        "Trade one NIFTY option lot at the first 100-point threshold touched from the 09:20 opening close. "
        f"Use a three-stage in-memory trailing stop on NIFTY spot. {LIVE_SQUARE_OFF_NOTE}."
    )

    async def on_start(self) -> None:
        await super().on_start()
        if self.legs is None:
            self._replay = _Immediate100Replay(
                self.ctx, self.params.replay_path, trailing_stop_stages=self.trailing_stop_stages,
                reference_ready=self.reference_ready, cross_offsets=self.cross_offsets,
            )

    def _new_session(self) -> None:
        super()._new_session()
        self._regular_reference_close: float | None = None
        self._offset_strikes: dict[float, float] = {}
        self._waiting_for_offset = True
        self._recovering_live_activation = False
        self._activation_live_through: datetime | None = None
        self._activation_recovery_task: asyncio.Task[tuple[float | None, str | None]] | None = None
        self._buffered_activation: float | None = None

    def _observe_spot(self, spot: float, now: datetime, received_ns: int) -> None:
        if now.hour == REFERENCE_CANDLE_START.hour and now.minute == REFERENCE_CANDLE_START.minute:
            self._regular_reference_close = spot
        super()._observe_spot(spot, now, received_ns)

    def _capture_reference(self) -> bool:
        opening = self._opening_reference()
        if opening is None:
            return False

        # Store the opening line so the inherited feed watcher captures it once.
        # Until activation, the signal hook reads these prices as offsets.
        self._reference = opening
        self._cross_prices = _activation_levels(opening)
        return True

    def _recover_activation(self, candles: list[Candle], ready: datetime, history_requested_at: datetime) -> None:
        regular_open = datetime.combine(ready.date(), REFERENCE_CANDLE_START, IST)
        self._regular_reference_close = next(candle.close for candle in candles if candle.start == regular_open)
        through = history_requested_at.replace(second=0, microsecond=0)
        try:
            reference = _first_historical_touch(candles, ready, through, self._cross_prices)
        except ValueError as exc:
            self._halt(str(exc))
            return
        if reference is None:
            self._recovering_live_activation = True
            return
        self._restore_activation(reference)

    def _reset_spot_recovery(self) -> None:
        """Recheck the first touch if spot updates stopped before the offset was fixed."""
        if not self._waiting_for_offset:
            return
        if task := self._activation_recovery_task:
            task.cancel()
        self._activation_recovery_task = None
        self._activation_live_through = None
        self._buffered_activation = None
        self._recovering_live_activation = True

    async def _load_activation_overlap(
        self, through: datetime, levels: tuple[float, float],
    ) -> tuple[float | None, str | None]:
        """Read the completed overlap in a recovery task while live ticks continue."""
        try:
            await asyncio.sleep(1)
            async with asyncio.timeout(5):
                candles = await self.ctx.history("1", days=0)
            ready = datetime.combine(through.date(), self.reference_ready, IST)
            return _first_historical_touch(candles, ready, through, levels), None
        except ValueError as exc:
            return None, str(exc)
        except Exception as exc:
            return None, f"FYERS activation history was unavailable ({type(exc).__name__})"

    def _observe_activation_overlap(self, spot: float, levels: tuple[float, float]) -> None:
        now = self._last_tick_at
        if self._activation_live_through is None:
            # The first live minute may have started before the subscription was ready.
            self._activation_live_through = now.replace(second=0, microsecond=0) + ONE_MINUTE
        through = self._activation_live_through
        if now < through:
            return
        if self._buffered_activation is None:
            self._buffered_activation = _touched_level(spot, levels)
        task = self._activation_recovery_task
        if task is None:
            self._activation_recovery_task = asyncio.create_task(
                self._load_activation_overlap(through, levels), name="nifty-immediate-100-startup-overlap",
            )
            return
        if not task.done() or not self._spot_recovery_is_flat():
            return
        self._recovering_live_activation = False
        reference, error = task.result()
        if error is not None:
            self._halt(error)
            return
        reference = reference if reference is not None else self._buffered_activation
        if reference is not None:
            self._restore_activation(reference)
        else:
            self._waiting_for_live_baseline = False
            self.ctx.log(
                f"FYERS ±100 recovery armed; waiting for the first live touch of {levels[0]:.2f} or {levels[1]:.2f}",
                level=logging.WARNING,
            )

    def _restore_activation(self, reference: float) -> None:
        if self._activate_offset(reference):
            self.ctx.log(
                f"FYERS ±100 recovery selected the first activation at {reference:.2f}; waiting for a fresh live baseline",
                level=logging.WARNING,
            )

    def _activate_offset(self, reference: float) -> bool:
        self._waiting_for_offset = False
        self._reference = reference
        self._cross_prices = opening_close_cross_prices(reference, self.cross_offsets)
        return not self._options_ready or self._pin_active_offset()

    def _select_entry_options(self) -> bool:
        opening = self._opening_close
        pairs = self.legs._pairs_by_strike
        if pairs:
            excluded_strikes = {
                min(pairs, key=lambda strike: (abs(strike - price), strike))
                for price in (opening, self._regular_reference_close) if price is not None
            }
            for reference in _activation_levels(opening):
                strike = min(pairs, key=lambda price: (abs(price - reference), price))
                if strike not in excluded_strikes:
                    self._offset_strikes[reference] = strike
        if self._waiting_for_offset:
            self.legs._watch_pair({
                contract.symbol for strike in self._offset_strikes.values() for contract in pairs[strike].values()
            })
            return True
        return self._pin_active_offset()

    def _pin_active_offset(self) -> bool:
        reference = self._reference
        strike = self._offset_strikes.get(reference)
        if strike is None:
            self._halt("no distinct ATM pair for the immediate ±100 reference")
            return False
        self._pin_offset_pair(strike, reference)
        return True

    def _signal(self, spot: float, received_ns: int, cross_prices: tuple[float, float]) -> None:
        if self._recovering_live_activation:
            self._observe_activation_overlap(spot, cross_prices)
            return
        if self._waiting_for_offset:
            reference = _touched_level(spot, cross_prices)
            if reference is None:
                return
            if not self._activate_offset(reference):
                return
            cross_prices = self._cross_prices
        super()._signal(spot, received_ns, cross_prices)

    def _pin_offset_pair(self, strike: float, reference: float) -> None:
        legs = self.legs
        pair = legs._pair = legs._pairs_by_strike[strike]
        symbols = {contract.symbol for contract in pair.values()}
        legs._watch_pair(symbols)
        legs._prime_task = asyncio.create_task(legs._prime_books(symbols), name="nifty-immediate-100-bbo-warmup")
        self.ctx.log(f"Pinned ATM strike {strike:g} for {pair['CE'].expiry:%d %b} from the immediate ±100 reference {reference:.2f}")

    async def on_stop(self) -> None:
        if task := self._activation_recovery_task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await super().on_stop()

    @classmethod
    def backtest_assumptions(cls, params: NiftyOpeningCloseReversalATMOptions.Params) -> tuple[str, ...]:
        return (
            "Start flat and activate one reference at the first touch of 100 points above or below the 09:20 close",
            *super().backtest_assumptions(params),
        )

    @classmethod
    def rules(cls, p: NiftyOpeningCloseReversalATMOptions.Params) -> list[dict]:
        rules = super().rules(p)
        rules[0] = {"kind": "filter", "title": "Immediate ±100 reference", "conditions": [
            "Use the 09:15–09:20 NIFTY spot candle close to set thresholds 100 points above and below it",
            "Fix the trading reference at the first threshold touched, including on an opening gap",
            "Pin the nearest listed call and put pair for that level in the nearest expiry. Choose the lower strike on a tie",
            "Require a strike distinct from the ATM strikes of the 09:16 reference and the 09:20 opening close",
            f"Evaluate crossings at {SPOT_TICK:g} points on either side of the activated reference",
        ]}
        return rules
