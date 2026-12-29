"""Forward-test the EMA 200 automatic option pair on a paper account."""

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from math import isfinite

from app.brokers import OrderError
from app.brokers.base import OptionContract
from app.core.db import utcnow
from app.orders.schemas import Order, Product, Side
from app.strategies.base import BarBuilder, Tick
from app.strategies.builtin.nifty_ema200_tp28 import (
    BAR_LENGTH, DAILY_GOAL, GOAL_EXIT, MAX_TRADES_PER_DAY, SESSION_END, SESSION_EXIT, TRADE_START, WARMUP_DAYS,
    EntrySignal, NiftyEma200Tp28, Session, _candles_by_day, _new_session, _regular, entry_reason, profit_exit,
)
from app.strategies.nifty_option_replay import unique_candles
from app.strategies.nifty_spot_seconds import archived_instrument_sessions, fyers_history_symbol
from app.strategies.opening_option_pairs import IST, select_pair

HALT_DAY = "ema200_option_paper_halt_day"
RECOVERY_EXIT = "EMA options paper position recovery"


@dataclass
class PremiumChart:
    contract: OptionContract
    session: Session
    capture_from: datetime
    bars: BarBuilder = field(default_factory=lambda: BarBuilder(5))
    last_tick: datetime | None = None


@dataclass
class Basis:
    realized: float = 0.0
    symbol: str | None = None
    quantity: int = 0
    entry: float | None = None
    entries: int = 0


def _basis(fills: dict[str, tuple[str, Side, int, float | None]]) -> Basis | None:
    basis = Basis()
    for symbol, side, quantity, price in fills.values():
        if quantity <= 0 or price is None or not isfinite(price) or price <= 0:
            return None
        signed = quantity if side == Side.BUY else -quantity
        if basis.symbol is None:
            basis.symbol, basis.quantity, basis.entry = symbol, signed, price
            basis.entries += 1
        elif symbol == basis.symbol and signed == -basis.quantity:
            direction = 1 if basis.quantity > 0 else -1
            basis.realized = round(basis.realized + direction * (price - basis.entry), 8)
            basis.symbol, basis.quantity, basis.entry = None, 0, None
        else:
            return None
    return basis


class NiftyEma200OptionPaper(NiftyEma200Tp28):
    name = "nifty_ema200_option_paper"
    description = "Paper-trade the daily 200-point ITM CE and PE on their own five-second EMA crossovers."
    tags = ("NIFTY Options", "Long and short", "Paper")
    backtest_default_market = "options"
    primary_symbol_only = False
    independent_option_legs = True
    reconcile_option_positions = True
    low_latency_order_submission = False
    resume_pending_option_entries = False
    # Use the paper broker's market fills for the next quote instead of the live option limit chaser.
    manages_limit_orders = True

    @classmethod
    def fixed_quantity_for_timeframe(cls, timeframe: str) -> None:
        return None

    @classmethod
    def rules(cls, params) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Buy the selected CE or PE", "conditions": [
                "Select the nearest-expiry CE 200 points below ATM and PE 200 points above ATM using the 09:16 IST NIFTY open.",
                f"Go long when the option's own five-second close crosses above EMA {params.ema_length}.",
            ]},
            {"kind": "entry_short", "title": "Short the selected CE or PE", "conditions": [
                f"Go short when the option's own five-second close crosses below EMA {params.ema_length}.",
                "Hold one position at a time in whole lots. If both legs signal while flat, choose CE.",
            ]},
            {"kind": "exit", "title": "Premium target and EMA exits", "conditions": [
                f"Take profit intrabar at +{params.take_profit_points:g} premium points. Exit on a five-second close on the other side of EMA {params.ema_length} or at the session close.",
                "On an opposite crossover, close the held contract before entering in the other direction.",
                "Flatten and stop for the day as soon as realized plus open profit reaches +100 points.",
                f"Open at most {MAX_TRADES_PER_DAY} trades per day across CE and PE. A reversal counts as a new entry.",
            ]},
        ]

    async def on_start(self) -> None:
        await self._new_day(utcnow().astimezone(IST).date())

    async def _new_day(self, day: date) -> None:
        self.day = day
        self.charts: dict[str, PremiumChart] = {}
        self.fills = {order_id: (symbol, side, quantity, price)
                      for order_id, symbol, side, quantity, price in await self.ctx.session_order_fills(day)}
        self.halted = self.ctx.strategy_state.get(HALT_DAY) == day.isoformat()
        self.pending_entry: tuple[str, EntrySignal] | None = None
        self.exit_reason: str | None = None
        self.last_selection_attempt: datetime | None = None
        self.last_exit_at: datetime | None = None
        self.dropped_ticks = self.ctx.dropped_ticks
        await self.ctx.preselect_option_symbols(set(self.ctx.positions) | self.ctx.pending_order_symbols)

    def on_session_order_fill(self, order: Order) -> None:
        if order.created_at.astimezone(IST).date() != self.day or not order.filled_quantity:
            return
        signed = order.filled_quantity if order.side == Side.BUY else -order.filled_quantity
        if order.id not in self.fills and self.ctx.positions.get(order.symbol) == signed:
            self.last_exit_at = None
        self.fills[order.id] = order.symbol, order.side, order.filled_quantity, order.filled_price

    async def _warm_chart(self, contract: OptionContract, now: datetime) -> PremiumChart:
        day = now.date()
        saved, _ = await asyncio.to_thread(
            archived_instrument_sessions, fyers_history_symbol(contract.symbol), day - WARMUP_DAYS, day,
        )
        try:
            async with asyncio.timeout(10):
                rows = await self.ctx.five_second_history(day - WARMUP_DAYS, day, symbol=contract.symbol)
        except (OrderError, TimeoutError):
            pass
        else:
            for session_day, bars in _candles_by_day(unique_candles(rows)).items():
                if len(bars) >= len(saved.get(session_day, ())):
                    saved[session_day] = bars
        prior = max((d for d in saved if d < day), default=None)
        session = _new_session(day, saved.get(prior, []), self.params.take_profit_points, self.params.ema_length)
        for bar in sorted(saved.get(day, []), key=lambda candle: candle.start):
            if bar.start + BAR_LENGTH <= now:
                session.observe_close(bar.close)
        next_boundary = datetime.fromtimestamp((int(now.timestamp()) // 5 + 1) * 5, IST)
        return PremiumChart(contract, session, next_boundary)

    async def _select(self, now: datetime) -> None:
        minute = now.replace(second=0, microsecond=0)
        if self.charts or minute == self.last_selection_attempt or self.halted:
            return
        self.last_selection_attempt = minute
        reference = datetime.combine(self.day, TRADE_START, IST)
        try:
            spot = next((c.open for c in await self.ctx.history("1", days=0)
                         if c.start == reference and isfinite(c.open) and c.open > 0), None)
            if spot is None:
                return
            pair = select_pair(await self.ctx.option_contracts(), spot, self.day)
            charts = await asyncio.gather(*(self._warm_chart(contract, now) for contract in pair.values()))
        except (OrderError, ValueError, KeyError, OSError) as exc:
            self.ctx.log(f"Waiting for the option pair or EMA {self.params.ema_length} warmup: {exc}")
            return
        selected = {chart.contract.symbol: chart for chart in charts}
        if await self.ctx.preselect_option_symbols(set(selected) | set(self.ctx.positions)):
            capture = datetime.fromtimestamp((int(utcnow().timestamp()) // 5 + 1) * 5, IST)
            for chart in selected.values():
                chart.capture_from = max(chart.capture_from, capture)
            self.charts = selected

    async def _halt(self) -> None:
        self.halted = True
        self.pending_entry = None
        day = self.day.isoformat()
        if self.ctx.strategy_state.get(HALT_DAY) != day:
            await self.ctx.save_strategy_state(self.ctx.strategy_state | {HALT_DAY: day})

    async def _close(self, now: datetime) -> None:
        if self.ctx.order_pending:
            return
        boundary = now.replace(second=now.second // 5 * 5, microsecond=0)
        if self.last_exit_at == boundary:
            return
        self.last_exit_at = boundary
        for symbol, quantity in tuple(self.ctx.positions.items()):
            await self.ctx.close_position(symbol, quantity, self.exit_reason, product=Product.INTRADAY)
        if not self.ctx.positions:
            self.exit_reason = None

    async def _advance(self, now: datetime) -> None:
        if now.date() != self.day:
            await self._new_day(now.date())
        end = datetime.combine(self.day, SESSION_END, IST)
        if now.time() < TRADE_START or now >= end + 3 * BAR_LENGTH:
            return
        if self.pending_entry and now >= self.pending_entry[1].deadline:
            self.pending_entry = None
        if self.ctx.dropped_ticks != self.dropped_ticks:
            self.exit_reason = RECOVERY_EXIT if self.ctx.positions else None
            await self._halt()

        basis = _basis(self.fills)
        expected = {basis.symbol: basis.quantity} if basis and basis.symbol else {}
        # The runner may still be applying the matching order update.
        if not self.ctx.order_pending:
            if basis is None or expected != self.ctx.positions:
                self.exit_reason = RECOVERY_EXIT if self.ctx.positions else None
                await self._halt()
            elif not self.ctx.positions:
                self.exit_reason = None
        if now < end:
            await self._select(now)

        closed = [(symbol, chart, bar) for symbol, chart in self.charts.items()
                  if (bar := chart.bars.close_due(now)) is not None]
        candidates: list[tuple[datetime, str, str, int]] = []
        flat = not self.ctx.positions and not self.ctx.order_pending and self.pending_entry is None
        for symbol, chart, bar in closed:
            session = chart.session
            crossover = session.observe_close(bar.close)
            if basis is None or self.exit_reason:
                continue
            session.position = (1 if basis.quantity > 0 else -1) if basis.symbol == symbol else 0
            session.entry = basis.entry if session.position else None
            session.realized, session.halted = basis.realized, self.halted
            closed_at = bar.start + BAR_LENGTH
            reason, side = session.decision(bar.close, crossover, final_bar=closed_at >= end)
            if session.halted:
                await self._halt()
            if reason and session.position:
                self.exit_reason = reason
            if side and (flat or reason) and not self.halted and now < min(end, closed_at + BAR_LENGTH):
                candidates.append((closed_at, chart.contract.kind, symbol, side))
        if candidates:
            closed_at, _, symbol, side = min(candidates)
            self.pending_entry = symbol, EntrySignal(side, closed_at)
        if now >= end and self.ctx.positions:
            self.exit_reason = self.exit_reason or SESSION_EXIT
            await self._close(now)

    async def on_clock(self, now: datetime) -> None:
        await self._advance(now.astimezone(IST))

    async def on_tick(self, tick: Tick) -> None:
        now = tick.at.astimezone(IST)
        await self._advance(now)
        if not _regular(now) or now.time() < TRADE_START:
            return
        chart = self.charts.get(tick.symbol)
        at = datetime.fromtimestamp(tick.traded_epoch, IST) if tick.traded_epoch is not None else now
        if (not isfinite(tick.price) or tick.price <= 0
                or int(at.timestamp()) // 5 != int(now.timestamp()) // 5
                or (chart and chart.last_tick is not None and at < chart.last_tick)):
            return
        if quantity := self.ctx.positions.get(tick.symbol):
            if self.exit_reason is None and not self.ctx.order_pending:
                basis = _basis(self.fills)
                if basis and basis.symbol == tick.symbol and basis.quantity == quantity:
                    self.exit_reason = profit_exit(quantity, basis.entry, basis.realized, tick.price,
                                                   self.params.take_profit_points)
                    if self.exit_reason == GOAL_EXIT:
                        await self._halt()
            if self.exit_reason:
                await self._close(now)
        if chart is None or at < chart.capture_from:
            return
        chart.last_tick = at
        chart.bars.add(Tick(tick.symbol, tick.price, at))
        if self.pending_entry is None or self.pending_entry[0] != tick.symbol:
            return
        if self.ctx.positions or self.ctx.order_pending:
            return
        _, signal = self.pending_entry
        self.pending_entry = None
        basis = _basis(self.fills)
        if basis is None or basis.symbol is not None or basis.realized >= DAILY_GOAL:
            await self._halt()
            return
        if self.halted or basis.entries >= MAX_TRADES_PER_DAY or not self.ctx.entry_orders_available:
            return
        units = self.ctx.option_quantity(chart.contract.lot)
        if not units:
            self.ctx.log(f"Use a whole number of lots for {tick.symbol}")
            return
        submit = self.ctx.buy if signal.side > 0 else self.ctx.sell
        await submit(units, entry_reason(signal.side, chart.session.ema_length), symbol=tick.symbol, product=Product.INTRADAY,
                     submit_before=signal.deadline)
