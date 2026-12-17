"""One account-level hedge book for the opening-reference strategies."""

import re
from collections import defaultdict
from datetime import date, datetime, time, timedelta
from math import isfinite

from app.brokers.base import OptionContract
from app.core.market import IST
from app.orders.schemas import Product
from app.strategies.instruments import option_side
from app.strategies.base import OPENING_EXECUTION_BROKERS, Strategy, Tick

HEDGE_KEY = "nifty-opening-reference-hedges"
HEDGE_AT = time(9, 16)
HEDGE_BUY_CUTOFF = time(9, 17)
HEDGE_EXIT = time(15, 15)
MARKET_CLOSE = time(15, 30)
HEDGE_DISTANCE = 1_000
ORDER_UNIT_LIMIT = 1_800
RETRY_DELAY = timedelta(seconds=2)
NIFTY_FUTURE = re.compile(r"^(?:(?:NSE|NFO):)?NIFTY\d{2}[A-Z]{3}FUT$")


def eligible_hedges(chain: list[OptionContract], spot: float, day: date) -> list[OptionContract]:
    if not isfinite(spot) or spot <= HEDGE_DISTANCE:
        return []
    expiry = min((contract.expiry for contract in chain if contract.expiry >= day), default=None)
    return [contract for contract in chain if contract.expiry == expiry and contract.lot > 0 and (
        contract.kind == "CE" and contract.strike >= spot + HEDGE_DISTANCE
        or contract.kind == "PE" and contract.strike <= spot - HEDGE_DISTANCE
    )]


def nearest_otm_hedges(eligible: list[OptionContract]) -> dict[str, OptionContract]:
    """Select the closest eligible call and put."""
    call = min((contract for contract in eligible if contract.kind == "CE"),
               key=lambda contract: (contract.strike, contract.symbol), default=None)
    put = min((contract for contract in eligible if contract.kind == "PE"),
              key=lambda contract: (-contract.strike, contract.symbol), default=None)
    return {contract.kind: contract for contract in (call, put) if contract is not None}


def missing_hedge_units(target: int, held: int, lot: int) -> int:
    """Round a shortfall up to the selected contract's exchange lot."""
    return ((max(0, target - held) + lot - 1) // lot) * lot


class OpeningReferenceHedges(Strategy):
    name = "nifty_opening_reference_hedges"
    description = "Manage the 09:16 NIFTY OTM hedges for the opening strategies until expiry day."
    tags = ("NIFTY options", "Overnight hedges")
    required_execution_brokers = OPENING_EXECUTION_BROKERS
    primary_symbol_only = True
    independent_option_legs = True
    capital_sizing = False
    reconcile_closed_contract_history = False
    keep_running_on_reconciliation_error = True
    cancel_unfilled_option_entries = True
    resume_pending_option_entries = False
    timeframes = ("1m",)
    default_timeframe = "1m"
    clock_interval = 1.0
    backtest_unavailable = "Hedge sizing and fills depend on live broker account positions and option quotes."

    async def on_start(self) -> None:
        self._contracts = dict(self.ctx.strategy_state.get("hedge_contracts", {}))
        self._morning_day: date | None = None
        self._eligible: list[OptionContract] | None = None
        self._targets: dict[str, int] | None = None
        self._retry_at: datetime | None = None

    async def on_tick(self, tick: Tick) -> None:
        return

    async def on_stop(self) -> None:
        for symbol in self.ctx.pending_order_symbols:
            await self.ctx.cancel_symbol_entry(symbol, "Hedge manager stopped before the buy filled")

    async def _buy_missing(self, now: datetime) -> None:
        if self._morning_day != now.date():
            self._morning_day = now.date()
            self._eligible = None
            self._targets = None
        if self._targets == {}:
            return
        if self._targets is None:
            targets = self.ctx.opening_reference_hedge_targets()
            if not targets:
                return
            self._targets = targets
        if self._eligible is None:
            spot = self.ctx.opening_hedge_spot(now)
            if spot is None:
                return
            chain = await self.ctx.option_contracts()
            self._eligible = eligible_hedges(chain, spot, now.date()) or None
            if self._eligible is None:
                return

        positions, orders = await self.ctx.opening_hedge_broker_book()
        owned = self.ctx.positions
        held_by_side: dict[str, int] = defaultdict(int)
        for contract in self._eligible:
            held_by_side[contract.kind] += max(0, positions.get(contract.symbol, 0), owned.get(contract.symbol, 0))
        candidates = nearest_otm_hedges([
            contract for contract in self._eligible
            if (contract.symbol not in orders and positions.get(contract.symbol, 0) == owned.get(contract.symbol, 0)
                and owned.get(contract.symbol, 0) + contract.lot <= ORDER_UNIT_LIMIT)
        ])
        before = datetime.combine(now.date(), HEDGE_BUY_CUTOFF, IST)
        for side, target in self._targets.items():
            contract = candidates.get(side)
            if (contract is None or target <= held_by_side[side]
                    or any(option_side(symbol) == side and self.ctx.symbol_order_pending(symbol) for symbol in self._contracts)
                    or any(c.kind == side and c.symbol in orders for c in self._eligible)):
                continue
            required = missing_hedge_units(target, held_by_side[side], contract.lot)
            capacity = ORDER_UNIT_LIMIT - owned.get(contract.symbol, 0)
            quantity = min(required, capacity // contract.lot * contract.lot)
            if quantity <= 0:
                continue
            if contract.symbol not in self._contracts:
                contracts = self._contracts | {
                    contract.symbol: {"expiry": contract.expiry.isoformat(), "lot": contract.lot},
                }
                await self.ctx.save_strategy_state({"hedge_contracts": contracts})
                self._contracts = contracts
            await self.ctx.buy(quantity, "09:16 NIFTY OTM hedge", symbol=contract.symbol,
                               product=Product.DELIVERY, submit_before=before)
            return
        if all(held_by_side[side] >= target for side, target in self._targets.items()):
            self._targets = {}

    async def _sell_expiring(self, now: datetime) -> None:
        expiring = {
            symbol: (owned, metadata["lot"])
            for symbol, owned in self.ctx.positions.items()
            if owned > 0 and (metadata := self._contracts.get(symbol)) and metadata["expiry"] == now.date().isoformat()
        }
        if not expiring:
            return
        positions, orders = await self.ctx.opening_hedge_broker_book()
        for symbol, (owned, lot) in expiring.items():
            if self.ctx.symbol_order_pending(symbol) or symbol in orders or positions.get(symbol, 0) < owned:
                continue
            quantity = min(owned, ORDER_UNIT_LIMIT // lot * lot)
            if quantity > 0:
                await self.ctx.close_position(
                    symbol, quantity, "15:15 NIFTY hedge expiry exit", product=Product.DELIVERY,
                    submit_before=datetime.combine(now.date(), MARKET_CLOSE, IST),
                )
                return

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        clock = now.time()
        if now.weekday() >= 5 or not HEDGE_AT <= clock < MARKET_CLOSE:
            return
        if self._retry_at is not None and now < self._retry_at:
            return
        self._retry_at = now + RETRY_DELAY
        try:
            if clock < HEDGE_BUY_CUTOFF:
                await self._buy_missing(now)
            else:
                for symbol in self.ctx.pending_order_symbols:
                    await self.ctx.cancel_symbol_entry(symbol, "09:17 hedge entry cutoff")
                if clock >= HEDGE_EXIT:
                    await self._sell_expiring(now)
        except Exception as error:
            self.ctx.log(f"Opening-reference hedge check deferred: {error}")
