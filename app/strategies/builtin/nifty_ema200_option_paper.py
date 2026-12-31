"""Forward-test the EMA 200 automatic option pair on a paper account."""

import asyncio
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from math import isfinite

from app.brokers import OrderError
from app.brokers.base import Candle, OptionContract
from app.core.db import utcnow
from app.orders.schemas import Order, Product, Side
from app.strategies.base import MARKET_OPEN, BarBuilder, Tick
from app.strategies.builtin.nifty_ema200_tp28 import (
    BAR_LENGTH, SESSION_END, SESSION_EXIT, TRADE_START,
    EntrySignal, NiftyEma200Tp28, Session, SessionVwap, _candles_by_day, _new_session, _regular,
    capture_start, entry_reason, profit_exit,
    signal_bars, warmup_bars, warmup_lookback,
)
from app.strategies.deployment import DailyProfitPoints, DailyTradeCap, TakeProfitPoints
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
    bars: BarBuilder
    last_tick: datetime | None = None
    session_volume: float | None = None

    def add_tick(self, tick: Tick, at: datetime) -> bool:
        volume = 0.0
        if self.session.vwap is not None:
            cumulative = tick.traded_volume
            if cumulative is None or (self.session_volume is not None and cumulative < self.session_volume):
                return False
            if self.session_volume is not None:
                volume = cumulative - self.session_volume
            self.session_volume = cumulative
        self.bars.add(Tick(tick.symbol, tick.price, at), volume=volume)
        self.last_tick = at
        return True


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
    long_only = False
    name = "nifty_ema200_option_paper"
    description = "Paper-trade the daily 200-point ITM CE and PE on their own EMA crossovers."
    tags = ("NIFTY Options", "Long and short", "Paper")
    backtest_default_market = "options"
    primary_symbol_only = False
    independent_option_legs = True
    reconcile_option_positions = True
    low_latency_order_submission = False
    resume_pending_option_entries = False
    # Use the paper broker's market fills for the next quote instead of the live option limit chaser.
    manages_limit_orders = True
    reference_name = "EMA"
    close_at = SESSION_END
    order_product = Product.INTRADAY

    @classmethod
    def fixed_quantity_for_timeframe(cls, timeframe: str) -> int | None:
        return None

    def _entry_quantity(self, contract: OptionContract) -> int:
        return self.ctx.option_quantity(contract.lot)

    async def _exit_product(self, symbol: str) -> Product:
        return self.order_product

    @classmethod
    def rules(cls, params) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "Buy the selected CE or PE", "conditions": [
                "Select the nearest-expiry CE 200 points below ATM and PE 200 points above ATM using the 09:16 IST NIFTY open.",
                f"Go long when the option's candle close crosses above EMA {params.ema_length}.",
            ]},
            {"kind": "entry_short", "title": "Short the selected CE or PE", "conditions": [
                f"Go short when the option's candle close crosses below EMA {params.ema_length}.",
                "Hold one position at a time in whole lots. If both legs signal while flat, choose CE.",
            ]},
            {"kind": "exit", "title": "Premium target and EMA exits", "conditions": [
                f"Take profit intrabar at +{params.take_profit_points:g} premium points. Exit on a candle close on the other side of EMA {params.ema_length} or at the session close.",
                "On an opposite crossover, close the held contract before entering in the other direction.",
                params.daily_limits.goal_rule(paired=True),
                params.daily_limits.cap_rule(paired=True),
            ]},
        ]

    async def on_start(self) -> None:
        await self._new_day(utcnow().astimezone(IST).date())

    async def _new_day(self, day: date) -> None:
        self.day = day
        self.limits = self.params.daily_limits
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
        first = day - warmup_lookback(self.params.ema_length, self.bar_seconds)
        saved, _ = await asyncio.to_thread(
            archived_instrument_sessions, fyers_history_symbol(contract.symbol), first, day,
        )
        try:
            async with asyncio.timeout(10):
                rows = await self.ctx.five_second_history(first, day, symbol=contract.symbol)
        except (OrderError, TimeoutError):
            pass
        else:
            for session_day, bars in _candles_by_day(unique_candles(rows)).items():
                if len(bars) >= len(saved.get(session_day, ())):
                    saved[session_day] = bars
        history = signal_bars(saved, self.bar_seconds, now)
        previous = warmup_bars(history, day, self.params.ema_length, self.bar_seconds)
        session = _new_session(day, previous, self.params, self.bar_seconds)
        for bar in history.get(day, []):
            session.observe_close(bar.close)
        return PremiumChart(contract, session, now, BarBuilder(self.bar_seconds))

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
            self.ctx.log(f"Waiting for the option pair or {self.reference_name} history: {exc}")
            return
        selected = {chart.contract.symbol: chart for chart in charts}
        if await self.ctx.preselect_option_symbols(set(selected) | set(self.ctx.positions)):
            capture = capture_start(utcnow().astimezone(IST), self.bar_seconds)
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
            try:
                product = await self._exit_product(symbol)
            except OrderError as exc:
                self.ctx.log(f"Exit waiting for product verification: {exc}")
                continue
            await self.ctx.close_position(symbol, quantity, self.exit_reason, product=product)
        if not self.ctx.positions:
            self.exit_reason = None

    async def _advance(self, now: datetime) -> None:
        if now.date() != self.day:
            await self._new_day(now.date())
        end = datetime.combine(self.day, self.close_at, IST)
        last_attempt = datetime.combine(self.day, SESSION_END, IST) + 3 * BAR_LENGTH
        if now.time() < TRADE_START or now >= last_attempt:
            return
        if self.pending_entry and now >= min(end, self.pending_entry[1].deadline):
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
            crossover = session.observe_candle(
                Candle(bar.start, bar.open, bar.high, bar.low, bar.close, bar.volume),
            )
            if basis is None or self.exit_reason:
                continue
            session.position = (1 if basis.quantity > 0 else -1) if basis.symbol == symbol else 0
            session.entry = basis.entry if session.position else None
            session.realized, session.halted = basis.realized, self.halted
            closed_at = bar.start + timedelta(seconds=bar.seconds)
            reason, side = session.decision(bar.close, crossover, final_bar=closed_at >= end, long_only=self.long_only)
            if session.halted:
                await self._halt()
            if reason and session.position:
                self.exit_reason = reason
            if session.vwap is not None and (chart.last_tick is None or closed_at - chart.last_tick > BAR_LENGTH):
                continue
            if side and (flat or reason) and not self.halted and now < min(end, closed_at + BAR_LENGTH):
                candidates.append((closed_at, chart.contract.kind, symbol, side))
        if candidates:
            closed_at, _, symbol, side = min(candidates)
            self.pending_entry = symbol, EntrySignal(side, closed_at)
        recovering_carry = self.order_product == Product.DELIVERY and self.exit_reason == RECOVERY_EXIT
        if self.ctx.positions and (now >= end or recovering_carry):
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
                                                   self.params.take_profit_points, self.limits)
                    if self.exit_reason == self.limits.goal_exit:
                        await self._halt()
            if self.exit_reason:
                await self._close(now)
        if chart is None or at < chart.capture_from:
            return
        if not chart.add_tick(tick, at):
            return
        if self.pending_entry is None or self.pending_entry[0] != tick.symbol:
            return
        if self.ctx.positions or self.ctx.order_pending:
            return
        _, signal = self.pending_entry
        self.pending_entry = None
        basis = _basis(self.fills)
        if basis is None or basis.symbol is not None or self.limits.goal_reached(basis.realized):
            await self._halt()
            return
        if (self.halted or (self.long_only and signal.side < 0)
                or not self.limits.allows_entry(basis.entries) or not self.ctx.entry_orders_available):
            return
        units = self._entry_quantity(chart.contract)
        if not units:
            self.ctx.log(f"Use a whole number of lots for {tick.symbol}")
            return
        submit = self.ctx.buy if signal.side > 0 else self.ctx.sell
        reason = entry_reason(signal.side, chart.session.ema_length, self.bar_seconds, vwap=chart.session.vwap is not None)
        await submit(units, reason, symbol=tick.symbol, product=self.order_product,
                     submit_before=signal.deadline)


class NiftyVwapOptionArrow(NiftyEma200OptionPaper):
    class Params(NiftyEma200OptionPaper.Params):
        take_profit_points: TakeProfitPoints = 120
        daily_profit_points: DailyProfitPoints = 200
        daily_trade_cap: DailyTradeCap = 200

    name = "nifty_vwap_option_arrow"
    hidden_parameters = frozenset({"ema_length"})
    description = "Buy NIFTY's 200-point ITM CE or PE on Arrow or FYERS using each contract's 15-minute session VWAP."
    tags = ("NIFTY Options", "VWAP", "Long only")
    timeframes = ("15m",)
    default_timeframe = "15m"
    reference_name = "VWAP"
    long_only = True
    paper_only = False
    required_execution_brokers = ("arrow", "fyers")
    manages_limit_orders = False
    low_latency_order_submission = False
    low_latency_submission_brokers = ("arrow", "fyers")
    inline_arrow_dispatch = True
    order_product = Product.DELIVERY  # The adapters map derivatives to Arrow NRML and FYERS MARGIN.
    close_at = time(15, 20)
    execution_lot = 65
    backtest_option_note = (
        "Each option uses its own 15-minute session VWAP. Live execution squares off from 15:20 IST."
    )

    @classmethod
    def fixed_quantity_for_timeframe(cls, timeframe: str) -> int:
        return cls.execution_lot

    def _entry_quantity(self, contract: OptionContract) -> int:
        return self.execution_lot if contract.lot == self.execution_lot else 0

    async def _new_day(self, day: date) -> None:
        self._position_products: dict[str, Product] = {}
        await super()._new_day(day)

    def on_session_order_fill(self, order: Order) -> None:
        super().on_session_order_fill(order)
        if not self.ctx.positions.get(order.symbol):
            self._position_products.pop(order.symbol, None)
        elif order.id == self.ctx.entry_order_id and order.product is not None:
            self._position_products[order.symbol] = order.product

    async def _exit_product(self, symbol: str) -> Product:
        if (product := self._position_products.get(symbol)) is None:
            product = await self.ctx.verified_closing_product(symbol)
            self._position_products[symbol] = product
        return product

    @classmethod
    def rules(cls, params: Params) -> list[dict]:
        return [
            {"kind": "entry_long", "title": "15-minute close crosses above option VWAP", "conditions": [
                "Select the upcoming-expiry CE 200 points below ATM and PE 200 points above ATM at the 09:16 IST NIFTY open.",
                "Buy one lot using Arrow NRML or FYERS MARGIN. Hold one position across the pair and choose CE if both signal together.",
            ]},
            {"kind": "exit", "title": "Intrabar target and VWAP exit", "conditions": [
                f"Take profit intrabar at +{params.take_profit_points:g} points.",
                f"Exit on a 15-minute close below the option's session VWAP. Square off from {cls.close_at:%H:%M} IST.",
                params.daily_limits.goal_rule(paired=True),
                params.daily_limits.cap_rule(paired=True, long_only=True),
            ]},
        ]

    async def _warm_chart(self, contract: OptionContract, now: datetime) -> PremiumChart:
        opened = datetime.combine(self.day, MARKET_OPEN, IST)
        try:
            async with asyncio.timeout(10):
                rows = await self.ctx.history("1", days=0, symbol=contract.symbol)
        except TimeoutError as exc:
            raise OrderError(f"Minute history timed out for {contract.symbol}") from exc
        minutes = [c for c in unique_candles(rows) if opened <= c.start and c.start + timedelta(minutes=1) <= now]
        volume = sum(c.volume for c in minutes)
        if not minutes or minutes[0].start != opened or not isfinite(volume) or volume <= 0:
            raise OrderError(f"Waiting for session opening volume for {contract.symbol}")
        session = Session(self.day, 0, 0, take_profit=self.params.take_profit_points, limits=self.limits,
                          bar_seconds=self.bar_seconds, vwap=SessionVwap())
        builder = BarBuilder(self.bar_seconds, int(opened.timestamp()) % self.bar_seconds)
        for candle in minutes:
            for price, volume in ((candle.open, candle.volume), (candle.high, 0), (candle.low, 0), (candle.close, 0)):
                if bar := builder.add(Tick(contract.symbol, price, candle.start), volume=volume):
                    session.observe_candle(Candle(bar.start, bar.open, bar.high, bar.low, bar.close, bar.volume))
        if bar := builder.close_due(now):
            session.observe_candle(Candle(bar.start, bar.open, bar.high, bar.low, bar.close, bar.volume))
        return PremiumChart(contract, session, now, builder, session_volume=volume)
