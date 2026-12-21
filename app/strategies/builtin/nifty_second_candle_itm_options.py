"""Execute NIFTY spot range breakouts with weekly ITM option shorts."""

from __future__ import annotations

import asyncio
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from datetime import datetime, time
from itertools import groupby

from pydantic import Field

from app.brokers.base import Candle, OptionContract
from app.orders.schemas import Product
from app.strategies.instruments import NIFTY_OPTION_SYMBOL, option_side
from app.strategies.base import OptionEntryLimits, Tick
from app.strategies.builtin.nifty_second_candle_breakout_options import (
    IST,
    OPTION_BBO_MAX_AGE_SECONDS,
    TRADING_CUTOFF,
    HalfDeltaOptionLegs,
    NiftySecondCandleBreakoutOptions,
)

ITM_POINTS = 200
STRIKE_STEP = 100
LOCAL_DISPATCH_TARGET_MS = 2.0
STRIKE_DIRECTION = {"PE": 1, "CE": -1}


def select_itm_contract(contracts: list[OptionContract], kind: str, spot: float) -> OptionContract | None:
    sign = STRIKE_DIRECTION[kind]
    eligible = (c for c in contracts if c.kind == kind and sign * (c.strike - spot) >= ITM_POINTS)
    return min(eligible, key=lambda c: (c.strike % STRIKE_STEP != 0, sign * c.strike, c.symbol),
               default=None)


class ShortITMOptionLegs(HalfDeltaOptionLegs):
    """Map spot direction to an owned weekly short, using preloaded strikes and books."""

    def __init__(self, ctx) -> None:
        super().__init__(ctx)
        self.held = None
        self._strikes: dict[tuple[str, bool], list[tuple[float, OptionContract]]] = {}
        self._failed_entry_until: dict[str, float] = {}
        self._refresh_held()

    async def _load_option_contracts(self) -> tuple[OptionContract, ...]:
        contracts = tuple(await self._ctx.option_contracts())
        today = datetime.now(IST).date()
        expiry = min((c.expiry for c in contracts if c.expiry >= today), default=None)
        if expiry is not None and (expiry - today).days <= 7:
            for kind, direction in STRIKE_DIRECTION.items():
                chain = sorted(
                    ((direction * c.strike, c) for c in contracts if c.expiry == expiry and c.kind == kind),
                    key=lambda item: (item[0], item[1].symbol),
                )
                self._strikes[kind, False] = chain
                self._strikes[kind, True] = [item for item in chain if item[0] % STRIKE_STEP == 0]
        self._contracts = contracts
        return contracts

    def invalidate_option_snapshot(self) -> None:
        super().invalidate_option_snapshot()
        self._strikes.clear()
        self._failed_entry_until.clear()

    def _refresh_held(self) -> str | None:
        positions = self._ctx.positions
        if self.held and positions.get(self.held):
            return self.held
        candidates = [symbol for symbol, size in positions.items() if size and option_side(symbol) is not None]
        if len(candidates) > 1:
            raise RuntimeError("Multiple owned breakout contracts found during option reconciliation")
        if candidates:
            self.held = candidates[0]
        elif self._ctx.order_pending:
            recovery = getattr(self._ctx, "recoverable_strategy_state", None) or {}
            self.held = self.held or recovery.get("held_symbol") or self._ctx.held_symbol
        return self.held

    def signal_direction(self, symbol: str) -> int:
        # A long carried over from the 0.50-delta version keeps its original direction.
        long_option = self._ctx.positions.get(symbol, 0) > 0
        return super().signal_direction(symbol) * (1 if long_option else -1)

    async def exit(self, reason: str | None = None, product: Product | None = None) -> None:
        held = self._refresh_held()
        size = self._ctx.positions.get(held, 0)
        if held and size:
            await self._ctx.close_position(
                held, size, reason or "close breakout option",
                product=Product.DELIVERY if size < 0 else Product.INTRADAY,
            )

    async def buy(self, quantity=None, reason=None, product=None) -> None:
        await self._open("PE", reason)

    async def sell(self, quantity=None, reason=None, product=None) -> None:
        await self._open("CE", reason)

    def _candidates(self, kind: str, *, warm: bool = False) -> Iterator[OptionContract]:
        spot = self._ctx.last_price
        if not spot:
            return
        minimum = STRIKE_DIRECTION[kind] * spot + ITM_POINTS
        external = getattr(self._ctx, "external_long_options", ())
        for round_strikes in (True, False):
            chain = self._strikes.get((kind, round_strikes), ())
            index = bisect_left(chain, minimum, key=lambda item: item[0])
            # Preload adjacent strikes as well so a small spot gap can still use a warm book.
            start = max(index - 1, 0) if warm else index
            stop = min(index + 2, len(chain)) if warm else len(chain)
            for offset in range(start, stop):
                contract = chain[offset][1]
                if contract.symbol not in external:
                    yield contract

    @property
    def selected_entry_symbols(self) -> set[str]:
        return {
            contract.symbol for kind in STRIKE_DIRECTION
            if (contract := next(self._candidates(kind), None))
        }

    def warm_option_snapshot(self) -> None:
        update = getattr(self._ctx, "preselect_option_symbols", None)
        if update is None or (self._snapshot_task is not None and not self._snapshot_task.done()):
            return
        selected = {c.symbol for kind in STRIKE_DIRECTION for c in self._candidates(kind, warm=True)}
        if selected == self._preselected_symbols:
            return

        async def subscribe() -> None:
            if await update(selected):
                self._preselected_symbols = selected

        self._snapshot_task = asyncio.create_task(subscribe(), name="nifty-itm-option-books")
        self._snapshot_task.add_done_callback(self._consume_warmup_result)

    async def _open(self, kind: str, reason: str | None, product: Product | None = None) -> None:
        if not self._ctx.entry_orders_available:
            return
        now = datetime.now(IST)
        contract = next(self._candidates(kind), None)
        if (
            contract is None or contract.expiry < now.date() or now.time() >= TRADING_CUTOFF
            or contract.symbol not in self._preselected_symbols
        ):
            return
        quantity = self._ctx.quantity // contract.lot * contract.lot
        if not quantity:
            return
        loop = asyncio.get_running_loop()
        if loop.time() < self._failed_entry_until.get(contract.symbol, 0):
            return
        self.held = contract.symbol
        await self._ctx.sell(
            quantity, f"{reason}; sell {kind} {contract.strike:g} {contract.expiry:%d %b}",
            symbol=self.held, product=Product.DELIVERY,
            option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=OPTION_BBO_MAX_AGE_SECONDS * 1_000,
                max_spread_pct=None,
                submit_before=datetime.combine(now.date(), TRADING_CUTOFF, tzinfo=IST),
                stream_only=True,
            ),
        )
        if not self.position and not self._ctx.order_pending:
            self._failed_entry_until[contract.symbol] = loop.time() + 1


class NiftySecondCandleITMOptions(NiftySecondCandleBreakoutOptions):
    description = (
        "NIFTY 09:16 spot range breakout with SL5, +80 Lock50, +190 Lock120 and TP440. "
        "Sell a weekly PE on a bullish breakout or a weekly CE on a bearish breakout, "
        "at least 200 points ITM. Manually held long hedges are reconciled separately."
    )
    tags = ("NIFTY", "1-minute", "Second candle", "200+ ITM", "Low latency")
    Params = NiftySecondCandleBreakoutOptions.SpotParams
    reconcile_external_nifty_longs = True
    broker_dispatch_target_ms = LOCAL_DISPATCH_TARGET_MS
    best_option_quote_age_ms = OPTION_BBO_MAX_AGE_SECONDS * 1_000
    backtest_note = (
        "Strategy Tester replays the one-minute spot signal, stops and target in NIFTY points × quantity. "
        "Option premiums, manual hedge fills and margin requirements are outside this replay."
    )

    @staticmethod
    def select_backtest_short_option(
        contracts: list[OptionContract], direction: str, spot: float,
    ) -> OptionContract | None:
        kind = "PE" if direction == "LONG" else "CE"
        return select_itm_contract(contracts, kind, spot)

    @classmethod
    def _entry_rules(cls, p) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Sell a 200+ ITM put (PE)", "conditions": [
                "While flat, sell the PE when NIFTY spot is above the fixed high",
                "Prefer an eligible strike divisible by 100",
            ]},
            {"kind": "entry_short", "title": "Sell a 200+ ITM call (CE)", "conditions": [
                "While flat, sell the CE when NIFTY spot is below the fixed low",
                "Prefer an eligible strike divisible by 100",
            ]},
            {"kind": "filter", "title": "Manual weekly hedges", "conditions": [
                "Broker reconciliation tracks external NIFTY long options separately",
                "Breakout entries use preloaded strikes and fresh streaming books",
            ]},
        ]

    def _option_legs(self) -> ShortITMOptionLegs:
        return ShortITMOptionLegs(self.ctx)


class Nifty0922RangeBreakoutOptions(NiftySecondCandleBreakoutOptions):
    name = "nifty_0922_range_breakout_options"
    reference_minute = time(9, 22)
    entries_from = time(9, 23)
    checkpoint_version = 12
    legacy_checkpoint_versions = ()
    second_lock_trigger = 150
    second_lock_points = 100
    allow_short_entries = False
    signal_price = "option premium"
    reference_data_rule = (
        "Identical OHLC copies count as one candle. A missing, invalid, or conflicting "
        "reference disables only that chart for the session."
    )
    default_instrument_lot = True
    primary_symbol_only = True
    reconcile_option_positions = False
    reconcile_closed_contract_history = False
    best_option_quote_age_ms = OPTION_BBO_MAX_AGE_SECONDS * 1_000
    description = (
        "Buy the selected NIFTY CE or PE when its premium breaks its own 09:22 candle high. "
        "Apply a 5-point stop, lock 50 at +80 and 100 at +150, and target +440 premium points."
    )
    tags = ("NIFTY options", "1-minute", "09:22 range", "Buy only")
    backtest_note = "Select the option contract as the instrument. Signals and P&L use its premium candles."

    class Params(NiftySecondCandleBreakoutOptions.SpotParams):
        stop_points: float = Field(5, gt=0, description="Initial stop in option premium points")
        target_points: float = Field(440, gt=0, description="Target in option premium points")

    @classmethod
    def _entry_rules(cls, p) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Buy the selected CE or PE", "conditions": [
                "While flat, buy when the selected option's premium ticks strictly above its own range high",
                "After an exit, the range low helps define the return inside required before another buy",
            ]},
        ]

    @classmethod
    def uses_instrument_lot(cls, symbol: str) -> bool:
        return bool(NIFTY_OPTION_SYMBOL.fullmatch(symbol))

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if not cls.uses_instrument_lot(symbol):
            raise ValueError("Select a NIFTY CE or PE contract for the 09:22 option chart breakout")

    @staticmethod
    def _ohlc(candle: Candle) -> tuple[float, float, float, float]:
        return candle.open, candle.high, candle.low, candle.close

    def _reference_range(self, rows: list[Candle]) -> tuple[float, float]:
        if rows and len({self._ohlc(candle) for candle in rows}) > 1:
            raise ValueError(f"conflicting {self.reference_minute:%H:%M} candles")
        return super()._reference_range(rows[:1])

    def backtest_candles(self, candles: Iterable[Candle]) -> Iterator[Candle]:
        # Copies from separate broker history chunks can arrive apart. Sort by
        # start before grouping, and retain conflicting OHLC for reference validation.
        ordered = sorted(candles, key=lambda candle: candle.start)
        for _, copies in groupby(ordered, key=lambda candle: candle.start):
            distinct = {self._ohlc(candle): candle for candle in copies}
            yield from distinct.values()

    async def on_start(self) -> None:
        self.check_symbol(self.ctx.symbol)
        await super().on_start()

    async def on_tick(self, tick: Tick) -> None:
        if tick.symbol == self.ctx.symbol:
            await super().on_tick(tick)

    def _option_legs(self):
        return self.ctx

    def _recovery_symbol(self) -> str:
        return self.ctx.symbol

    def _recovery_direction(self, symbol: str) -> int:
        return int(symbol == self.ctx.symbol)

    def _restore_checkpoint(self, state: dict | None = None) -> bool:
        state = getattr(self.ctx, "strategy_state", None) if state is None else state
        return (
            isinstance(state, dict)
            and state.get("held_symbol") == self.ctx.symbol
            and state.get("direction") in (0, 1)
            and state.get("entry_pending_direction") in (0, 1)
            and super()._restore_checkpoint(state)
        )

    async def _submit_entry(self, direction: int, reason: str, now: datetime) -> None:
        if direction != 1:
            raise RuntimeError("The 09:22 option chart breakout only opens long positions")
        if not self.ctx.entry_orders_available:
            return
        lot = self.ctx.lot_size
        quantity = self.ctx.quantity // lot * lot if lot > 0 else 0
        if not quantity:
            return
        await self.ctx.buy(
            quantity, reason=reason, product=Product.INTRADAY,
            option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=OPTION_BBO_MAX_AGE_SECONDS * 1_000,
                max_spread_pct=None,
                submit_before=datetime.combine(now.date(), TRADING_CUTOFF, tzinfo=IST),
                stream_only=True,
            ),
        )

    async def _submit_exit(self, reason: str) -> None:
        if self.ctx.position:
            await self.ctx.close_position(self.ctx.symbol, self.ctx.position, reason, product=Product.INTRADAY)
