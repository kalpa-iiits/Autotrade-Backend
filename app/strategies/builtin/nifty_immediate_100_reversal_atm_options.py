"""Independent NIFTY ATM strategy activated by the first ±100-point move."""

import asyncio
from datetime import datetime

from app.brokers.base import Candle
from app.strategies.base import MARKET_OPEN
from app.strategies.builtin.nifty_opening_close_reversal_atm_options import (
    LIVE_SQUARE_OFF_NOTE,
    NiftyOpeningCloseReversalATMOptions,
)
from app.strategies.builtin.nifty_opening_close_reversal_replay import (
    IST,
    ONE_MINUTE,
    REFERENCE_READY,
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


class _Immediate100Replay(OpeningCloseReversalReplay):
    _activation_prices: tuple[float, float] | None = None

    async def on_backtest_candle(self, candle: Candle) -> None:
        at = candle.start.astimezone(IST)
        if not MARKET_OPEN <= at.time() < SESSION_CLOSE:
            return
        if self._session_close is None or self._session_close.date() != at.date():
            self._activation_prices = None
        if at.time() < REFERENCE_READY:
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
            self._cross_prices = opening_close_cross_prices(reference)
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
                self._cross_prices = opening_close_cross_prices(reference)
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
    description = (
        "Trade one NIFTY option lot at the first 100-point threshold touched from the 09:20 opening close. "
        f"Use a three-stage in-memory trailing stop on NIFTY spot. {LIVE_SQUARE_OFF_NOTE}."
    )

    async def on_start(self) -> None:
        await super().on_start()
        if self.legs is None:
            self._replay = _Immediate100Replay(self.ctx, self.params.replay_path)

    def _new_session(self) -> None:
        super()._new_session()
        self._offset_strikes: dict[float, float] = {}
        self._waiting_for_offset = True

    def _capture_reference(self) -> bool:
        opening = self._opening_reference()
        if opening is None:
            return False

        # Store the opening line so the inherited feed watcher captures it once.
        # Until activation, the signal hook reads these prices as offsets.
        self._reference = opening
        self._cross_prices = _activation_levels(opening)
        return True

    def _select_entry_options(self) -> bool:
        opening = self._opening_close
        pairs = self.legs._pairs_by_strike
        if pairs:
            opening_strike = min(pairs, key=lambda strike: (abs(strike - opening), strike))
            for reference in _activation_levels(opening):
                strike = min(pairs, key=lambda price: (abs(price - reference), price))
                if strike != opening_strike:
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
        if self._waiting_for_offset:
            reference = _touched_level(spot, cross_prices)
            if reference is None:
                return
            self._waiting_for_offset = False
            self._reference = reference
            cross_prices = self._cross_prices = opening_close_cross_prices(reference)
            if self._options_ready and not self._pin_active_offset():
                return
        super()._signal(spot, received_ns, cross_prices)
        if self._exit_reason == "Opposite cross of the 09:20 NIFTY spot reference":
            self._exit_reason = "Opposite cross of the immediate ±100 NIFTY spot reference"

    def _pin_offset_pair(self, strike: float, reference: float) -> None:
        legs = self.legs
        pair = legs._pair = legs._pairs_by_strike[strike]
        symbols = {contract.symbol for contract in pair.values()}
        legs._watch_pair(symbols)
        legs._prime_task = asyncio.create_task(legs._prime_books(symbols), name="nifty-immediate-100-bbo-warmup")
        self.ctx.log(f"Pinned ATM strike {strike:g} for {pair['CE'].expiry:%d %b} from the immediate ±100 reference {reference:.2f}")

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
            "Trade only when the pinned strike differs from the 09:20 opening strategy's ATM strike",
            f"Evaluate crossings at {SPOT_TICK:g} points on either side of the activated reference",
        ]}
        return rules
