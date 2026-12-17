"""The frozen 11:00 NIFTY option-premium breakout on NIFTY options."""

import asyncio
import logging
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import isfinite
from time import monotonic_ns

from app.brokers.base import Candle, OptionContract, OrderError
from app.core.market import IST
from app.orders.schemas import Product
from app.strategies.base import OPENING_EXECUTION_BROKERS, MARKET_OPEN, OptionEntryLimits, Strategy, Tick
from app.strategies.builtin.nifty_opening_close_reversal_atm_options import (
    ENTRY_DISPATCH_MS,
    ENTRY_DISPATCH_NS,
    LOCAL_DISPATCH_TARGET_MS,
    NIFTY_SPOT,
    live_square_off,
)

OPENING_READY = time(9, 16)
REFERENCE_START = time(11)
REFERENCE_READY = time(11, 1)
SESSION_END = time(15, 30)
ENTRY_REASON = "11:00 NIFTY option-premium fresh crossing"
RETRY_DELAY = timedelta(seconds=5)
EXIT_RETRY_DELAY = timedelta(milliseconds=500)
TICKS_PER_POINT = 20
log = logging.getLogger(__name__)


def premium_ticks(price: float) -> int:
    return round(price * TICKS_PER_POINT)


@dataclass(frozen=True)
class SideRules:
    buffer: float
    stop: float
    target: float | None
    cutoff: time
    lock: bool = False


@dataclass(frozen=True)
class Band:
    maximum: float
    buy: SideRules
    sell: SideRules
    cap: int


CE_BANDS = (
    Band(4, SideRules(3, 7, 200, time(15)), SideRules(3, 7, 200, time(14, 30), True), 10),
    Band(7.5, SideRules(1, 7, 200, SESSION_END), SideRules(0, 17, 200, time(12, 30)), 6),
    Band(float("inf"), SideRules(5, 15, None, time(13), True), SideRules(0, 7, 225, time(14, 30), True), 10),
)
PE_BANDS = (
    Band(110, SideRules(3, 12.5, 200, time(14, 30), True), SideRules(8, 39.5, 100, SESSION_END), 6),
    Band(190, SideRules(3, 40.5, None, time(13), True), SideRules(5, 7, 200, SESSION_END), 6),
    Band(float("inf"), SideRules(8, 12.5, None, time(12, 30)), SideRules(0, 8, 100, SESSION_END), 10),
)


def session_candle(candles: list[Candle], day: date, minute: time) -> Candle | None:
    start = datetime.combine(day, minute, IST)
    for candle in candles:
        if candle.start == start and candle.volume > 0 and all(
            isfinite(price) and price > 0 for price in (candle.open, candle.high, candle.low, candle.close)
        ) and candle.low <= min(candle.open, candle.close) <= max(candle.open, candle.close) <= candle.high:
            return candle
    return None


@dataclass
class Leg:
    contract: OptionContract
    quantity: int
    entries: int
    reference: Band | None = None
    buy_at: int = 0
    sell_at: int = 0
    previous: int | None = None
    subscribed_before_reference: bool = False
    requested_cutoff: time | None = None
    occupied: bool = False
    locked: bool = False
    exit_reason: str | None = None

    def set_reference(self, candle: Candle) -> None:
        high, low = premium_ticks(candle.high), premium_ticks(candle.low)
        if self.contract.kind == "CE":
            value, bands = (high - low) / TICKS_PER_POINT, CE_BANDS
        else:
            value, bands = candle.close, PE_BANDS
        self.reference = next(band for band in bands if value <= band.maximum)
        self.buy_at = high + premium_ticks(self.reference.buy.buffer) + 1
        self.sell_at = low - premium_ticks(self.reference.sell.buffer) - 1

    def exit_trigger(self, position: int, entry: float, price: float) -> str | None:
        rules = self.reference.buy if position > 0 else self.reference.sell
        # An average of multiple fills can fall between exchange ticks.
        move = round((price - entry) * (1 if position > 0 else -1), 8)
        if rules.lock and move >= 10:
            self.locked = True
        if move <= (5 if self.locked else -rules.stop):
            return "11:00 option profit lock" if self.locked else "11:00 option stop loss"
        if rules.target is not None and move >= rules.target:
            return "11:00 option take profit"
        return None


class Nifty1100CEPEBreakout(Strategy):
    name = "nifty_1100_ce_pe_breakout"
    description = "Trade independently selected NIFTY calls and puts on fresh breaks of their 11:00 premium ranges."
    tags = ("NIFTY", "Options", "Breakout", "Low latency")
    timeframes = ("1m",)
    default_timeframe = "1m"
    capital_sizing = False
    primary_symbol_only = True
    independent_option_legs = True
    reconcile_option_positions = True
    reconcile_external_nifty_longs = True
    resume_pending_option_entries = False
    required_execution_brokers = OPENING_EXECUTION_BROKERS
    low_latency_option_pricing = True
    low_latency_order_submission = True
    best_option_quote_age_ms = float(ENTRY_DISPATCH_MS)
    broker_dispatch_target_ms = LOCAL_DISPATCH_TARGET_MS
    clock_interval = 0.25
    backtest_unavailable = "This strategy needs historical opening premiums across the option chain and two option price series."
    backtest_note = backtest_unavailable

    @classmethod
    def rules(cls, params) -> list[dict]:
        rules = [
            {"kind": "filter", "title": "Opening contracts", "conditions": [
                "Pin the nearest-expiry CE and PE with 09:15 opening premiums closest to 150 independently. "
                "Include same-day expiry and choose the lower strike on a tie.",
                "Use each option’s completed 11:00–11:01 IST candle.",
            ]},
            {"kind": "filter", "title": "Fresh crossings", "conditions": [
                "Buy one tick above the buffered high or short one tick below the buffered low.",
                "Price must return to the buffered level before another same-side crossing. "
                "Each contract has its own combined long and short entry cap.",
                "Skip entries on contracts held as manual long hedges.",
            ]},
        ]
        for kind, metric, bands in (("CE", "range", CE_BANDS), ("PE", "close", PE_BANDS)):
            for band, boundary in zip(bands, (f"≤ {bands[0].maximum:g}",
                                             f"> {bands[0].maximum:g} to {bands[1].maximum:g}",
                                             f"> {bands[1].maximum:g}"), strict=True):
                conditions = []
                for label, side in (("Buy", band.buy), ("Short", band.sell)):
                    target = f"TP {side.target:g}" if side.target is not None else "no fixed TP"
                    lock = ", lock 5 at +10" if side.lock else ""
                    conditions.append(
                        f"{label} · buffer {side.buffer:g}, SL {side.stop:g}, {target}{lock}, "
                        f"entry before {side.cutoff:%H:%M} IST"
                    )
                rules.append({"kind": "risk", "title": f"{kind} {metric} {boundary} · cap {band.cap}",
                              "conditions": conditions})
        rules.append({"kind": "exit", "title": "Live square-off", "conditions": [
            "Measure SL, TP and profit lock from the actual entry fill.",
            "Start closing at 15:19 IST and stop accepting entries at that time.",
            "After a restart with open exposure, cancel pending entries and flatten before allowing a new session.",
        ]})
        return rules

    async def on_start(self) -> None:
        if self.ctx.symbol != NIFTY_SPOT:
            raise ValueError("The 11:00 breakout requires the NIFTY 50 spot symbol")
        self.day: date | None = None
        self.legs: dict[str, Leg] = {}
        self.recovery = False
        self.pin_task: asyncio.Task[dict[str, Leg]] | None = None
        self.reference_tasks: dict[str, asyncio.Task[Candle]] = {}
        self.retry_at: dict[str, datetime] = {}

    async def _pick_contract(
        self, day: date, contracts: list[OptionContract], opens: dict[str, float], kind: str,
    ) -> OptionContract:
        # Daily opening quotes rank the chain in batches. Require an actual 09:15 candle
        # before accepting a contract, since its first trade may have occurred later.
        ranked = sorted(
            (contract for contract in contracts if contract.kind == kind and contract.symbol in opens),
            key=lambda contract: (abs(premium_ticks(opens[contract.symbol]) - premium_ticks(150)),
                                  contract.strike),
        )
        for contract in ranked:
            history = await self.ctx.history("1", days=0, symbol=contract.symbol)
            candle = session_candle(history, day, MARKET_OPEN)
            if candle is None:
                continue
            if premium_ticks(candle.open) != premium_ticks(opens[contract.symbol]):
                raise OrderError(f"Broker opening quote and 09:15 candle disagree for {contract.symbol}")
            return contract
        raise OrderError(f"No nearest-expiry {kind} with a 09:15 opening premium")

    async def _pin(self, day: date) -> dict[str, Leg]:
        async with asyncio.timeout(20):
            state = self.ctx.strategy_state
            if state.get("day") == day.isoformat():
                selected = [OptionContract(expiry=date.fromisoformat(row["expiry"]), **{
                    key: row[key] for key in ("symbol", "kind", "strike", "lot")
                }) for row in state["contracts"]]
            else:
                contracts = await self.ctx.option_contracts()
                expiry = min((c.expiry for c in contracts if c.expiry >= day), default=None)
                nearest = [c for c in contracts if c.expiry == expiry]
                opens = await self.ctx.option_session_opens([c.symbol for c in nearest])
                async with asyncio.TaskGroup() as group:
                    ce = group.create_task(self._pick_contract(day, nearest, opens, "CE"))
                    pe = group.create_task(self._pick_contract(day, nearest, opens, "PE"))
                selected = [ce.result(), pe.result()]
                await self.ctx.save_strategy_state({
                    "day": day.isoformat(),
                    "contracts": [{"symbol": c.symbol, "kind": c.kind, "strike": c.strike,
                                   "expiry": c.expiry.isoformat(), "lot": c.lot} for c in selected],
                })
            counts = await self.ctx.filled_entry_counts(ENTRY_REASON, day)
            legs = {c.symbol: Leg(c, self.ctx.option_quantity(c.lot), counts.get(c.symbol, 0)) for c in selected}
            if not await self.ctx.preselect_option_symbols(set(legs)):
                raise OrderError("Could not subscribe to both selected options")
        self.ctx.log("Pinned 11:00 options: " + ", ".join(legs))
        for symbol, leg in legs.items():
            if not leg.quantity:
                self.ctx.log(f"{symbol} quantity must be a whole exchange lot within deployment limits",
                             level=logging.WARNING)
        return legs

    async def _load_reference(self, day: date, symbol: str) -> Candle:
        async with asyncio.timeout(5):
            history = await self.ctx.history("1", days=0, symbol=symbol)
        if candle := session_candle(history, day, REFERENCE_START):
            return candle
        raise OrderError(f"Broker has no completed 11:00 reference candle for {symbol}")

    async def on_stop(self) -> None:
        tasks = list(self.reference_tasks.values())
        if self.pin_task is not None:
            tasks.append(self.pin_task)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.pin_task = None
        self.reference_tasks.clear()

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        if self.day != now.date():
            await self.on_stop()
            self.day = now.date()
            self.legs.clear()
            self.retry_at.clear()
            self.recovery = bool(self.ctx.positions or self.ctx.order_pending)
            await self.ctx.preselect_option_symbols(set(self.ctx.positions) | self.ctx.pending_order_symbols)
        if not MARKET_OPEN <= now.time() < SESSION_END:
            return
        if self.recovery or now.time() >= live_square_off(self.day):
            reason = "11:00 option restart recovery" if self.recovery else "11:00 option live square-off"
            for symbol in self.ctx.positions.keys() | self.ctx.pending_order_symbols:
                await self._close(symbol, now, reason)
            return

        if self.pin_task is not None and self.pin_task.done():
            task, self.pin_task = self.pin_task, None
            try:
                self.legs = task.result()
                for leg in self.legs.values():
                    leg.subscribed_before_reference = now.time() < REFERENCE_READY
            except Exception:
                self.retry_at["selection"] = now + RETRY_DELAY
                log.warning("Could not select the 11:00 NIFTY contracts", exc_info=True)
        if not self.legs and self.pin_task is None and now.time() >= OPENING_READY and self._due("selection", now):
            self.pin_task = asyncio.create_task(self._pin(self.day))

        for symbol, leg in self.legs.items():
            position = self._observe_position(symbol, leg)
            if now.time() >= REFERENCE_READY and self._due(symbol, now):
                self._prepare_reference(symbol, leg, now)
            if position and not self.ctx.symbol_entry_fill(symbol) and not self.ctx.symbol_order_pending(symbol):
                leg.exit_reason = "11:00 option entry fill price missing"
            if leg.exit_reason:
                await self._close(symbol, now, leg.exit_reason)
            elif leg.requested_cutoff is not None and now.time() >= leg.requested_cutoff:
                await self._close(symbol, now, "11:00 option entry cutoff", cancel_only=True)

    def _due(self, key: str, now: datetime) -> bool:
        return now >= self.retry_at.get(key, now)

    def _prepare_reference(self, symbol: str, leg: Leg, now: datetime) -> None:
        if leg.reference is not None:
            return
        task = self.reference_tasks.get(symbol)
        if task is None:
            self.reference_tasks[symbol] = asyncio.create_task(self._load_reference(self.day, symbol))
        elif task.done():
            self.reference_tasks.pop(symbol)
            try:
                candle = task.result()
                leg.set_reference(candle)
                if leg.previous is None and leg.subscribed_before_reference and now.hour == 11 and now.minute == 1:
                    leg.previous = premium_ticks(candle.close)
            except Exception as exc:
                self.retry_at[symbol] = now + RETRY_DELAY
                self.ctx.log(str(exc), level=logging.WARNING)

    def _observe_position(self, symbol: str, leg: Leg) -> int:
        position = self.ctx.symbol_position(symbol)
        if position and not leg.occupied:
            leg.entries += 1
        leg.occupied = bool(position)
        if not self.ctx.symbol_order_pending(symbol):
            leg.requested_cutoff = None
            if not position:
                leg.locked = False
                leg.exit_reason = None
        return position

    async def _close(self, symbol: str, now: datetime, reason: str, *, cancel_only: bool = False) -> None:
        key = f"exit:{symbol}"
        if not self._due(key, now):
            return
        self.retry_at[key] = now + EXIT_RETRY_DELAY
        if self.ctx.symbol_order_pending(symbol):
            await self.ctx.cancel_symbol_entry(symbol, reason)
        elif not cancel_only and (position := self.ctx.symbol_position(symbol)):
            await self.ctx.close_position(symbol, position, reason)

    async def on_tick(self, tick: Tick) -> None:
        now = tick.at.astimezone(IST)
        if self.day != now.date() or now.time() >= live_square_off(now.date()):
            await self.on_clock(now)
            return
        leg = self.legs.get(tick.symbol)
        if self.recovery or leg is None or now.time() < REFERENCE_READY or not isfinite(tick.price) or tick.price <= 0:
            return
        if self._due(tick.symbol, now):
            self._prepare_reference(tick.symbol, leg, now)
        current, previous = premium_ticks(tick.price), leg.previous
        leg.previous = current
        if leg.reference is None:
            return
        position = self._observe_position(tick.symbol, leg)
        if position:
            fill = self.ctx.symbol_entry_fill(tick.symbol)
            if fill is not None and not leg.exit_reason:
                entry, filled_ns = fill
                if tick.received_ns is not None and tick.received_ns >= filled_ns:
                    leg.exit_reason = leg.exit_trigger(position, entry, tick.price)
            if leg.exit_reason:
                await self._close(tick.symbol, now, leg.exit_reason)
            return
        if (previous is None or tick.received_ns is None or monotonic_ns() >= tick.received_ns + ENTRY_DISPATCH_NS
                or not leg.quantity or leg.entries >= leg.reference.cap
                or not self.ctx.entry_orders_available or self.ctx.symbol_order_pending(tick.symbol)):
            return
        if previous < leg.buy_at <= current:
            rules, submit = leg.reference.buy, self.ctx.buy
        elif previous > leg.sell_at >= current:
            rules, submit = leg.reference.sell, self.ctx.sell
        else:
            return
        cutoff = min(rules.cutoff, live_square_off(self.day))
        if now.time() >= cutoff:
            return
        if tick.symbol in self.ctx.external_long_options:
            self.ctx.log(f"Skipped 11:00 entry on {tick.symbol}: manual long hedge on the account")
            return
        leg.requested_cutoff = cutoff
        self.ctx.start_execution_trace("entry")
        await submit(
            leg.quantity, ENTRY_REASON, symbol=tick.symbol, product=Product.INTRADAY,
            option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=ENTRY_DISPATCH_MS,
                max_spread_pct=None,
                submit_before=datetime.combine(self.day, cutoff, IST),
                stream_only=True,
                dispatch_before_ns=tick.received_ns + ENTRY_DISPATCH_NS,
            ),
        )
