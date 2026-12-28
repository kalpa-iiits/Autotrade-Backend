"""Historical chart replay for the NIFTY 09:22 Crossover Arm."""

import asyncio
from dataclasses import replace
from datetime import date, datetime

from app.brokers import OrderError
from app.brokers.base import Broker, Candle, OptionContract
from app.strategies.backtest import (
    IST, BacktestError, History, Run, Simulation, _ticks, completed_minutes, fetch_execution_candles, fetch_minutes,
)
from app.strategies.backtest_execution import adverse_price
from app.strategies.base import Strategy
from app.strategies.builtin.nifty_opening_ema_auto import (
    BREAKOUT_ENTRY_CUTOFF, BREAKOUT_ENTRY_REASON, BREAKOUT_FROM, BREAKOUT_REFERENCE,
    BREAKOUT_STOP_POINTS, BREAKOUT_STOP_REASON, BREAKOUT_TARGET_POINTS, BREAKOUT_TARGET_REASON,
)
from app.strategies.deployment import Deployment
from app.strategies.nifty_option_replay import archive_options, broker_schedule, option_minutes, unique_candles
from app.strategies.opening_ema_basket import EXIT_AT
from app.strategies.opening_option_pairs import NIFTY_SPOT

REPLAY_ASSUMPTIONS = (
    f"Entry breaks the 09:22 high. The stop is {BREAKOUT_STOP_POINTS} points below that high, "
    f"and the take-profit is +{BREAKOUT_TARGET_POINTS} points from the entry fill",
    "After a stop, the chart must trade strictly inside the reference range before re-entry",
    f"Entries and re-entries stop at {BREAKOUT_ENTRY_CUTOFF:%H:%M} IST",
    "Five-second candles are used where available, with a one-minute OHLC path elsewhere. "
    "Simulated market fills include one adverse tick. Take-profit fills use the fixed target price",
    "Positions close at the 15:00 open or the last available pre-cutoff quote. "
    "Historical prices exclude bid–ask spreads, fees and taxes",
)


class NiftyCrossoverArmReplay(Strategy):
    name = "nifty_crossover_arm_replay"
    timeframes = ("1m",)
    default_timeframe = "1m"
    backtest_symbol = NIFTY_SPOT
    backtest_note = "Spot applies the Crossover Arm rules to NIFTY 50 as a single long-only chart."
    backtest_option_note = ("The Crossover Arm picks the nearest expiry and its own CE and PE each day "
                            "using the 09:20 NIFTY open. Each leg replays its own premium candles.")

    @classmethod
    def backtest_assumptions(cls, params: Strategy.Params) -> tuple[str, ...]:
        return (cls.backtest_note, *REPLAY_ASSUMPTIONS)

    def backtest_candles(self, candles: list[Candle]) -> list[Candle]:
        return unique_candles(candles)

    async def on_start(self) -> None:
        self._day: date | None = None
        self._last_quote: tuple[float, datetime] | None = None
        self._reference: Candle | None = None
        self._armed = True
        self._done = False
        self._stop = 0.0
        self._tick = self.ctx.tick_size or 0.05

    def _close(self, price: float, at: datetime, reason: str) -> None:
        self._done = reason == BREAKOUT_TARGET_REASON
        fill = price if self._done else adverse_price(price, False, self._tick)
        self.ctx.mark(price, at)
        self.ctx.fill_at(-self.ctx.position, fill, at, reason)
        self._armed = False

    def _advance_trade(self, price: float, at: datetime, opening: bool) -> float | None:
        entry = self.ctx.average_entry_price
        if entry is None:
            return None
        target = round(entry + BREAKOUT_TARGET_POINTS, 9)
        if price <= self._stop:
            fill = price if opening else self._stop
            self._close(fill, at, BREAKOUT_STOP_REASON)
            return fill
        if price >= target:
            self._close(target, at, BREAKOUT_TARGET_REASON)
            return target
        return None

    def _move(self, start: float, price: float, at: datetime, *, opening: bool) -> None:
        if self.ctx.position:
            exit_price = self._advance_trade(price, at, opening)
            if exit_price is None:
                self.ctx.mark(price, at)
                return
            if opening or exit_price == price:
                return
            start = exit_price
        if self._done or at.astimezone(IST).time() >= BREAKOUT_ENTRY_CUTOFF:
            return
        high, low = self._reference.high, self._reference.low
        if min(start, price) < high and max(start, price) > low:
            self._armed = True
        if self._armed and price > high and (opening or price > start):
            trigger = round(high + self._tick, 9)
            if price >= trigger:
                fill = price if opening else max(start, trigger)
                entry = adverse_price(fill, True, self._tick)
                self.ctx.mark(entry, at)
                self.ctx.fill_at(self.ctx.quantity, entry, at, BREAKOUT_ENTRY_REASON)
                if self.ctx.position:
                    self._armed = False
                    self._stop = round(high - BREAKOUT_STOP_POINTS, 9)
                    self._advance_trade(price, at, opening)
        self.ctx.mark(price, at)

    async def on_backtest_candle(self, candle: Candle) -> None:
        local = candle.start.astimezone(IST)
        if local.date() != self._day:
            if self.ctx.position and self._last_quote:
                self._close(*self._last_quote, "Session square-off")
            self._day, self._reference, self._last_quote = local.date(), None, None
            self._armed, self._done = True, False
        clock = local.time()
        if clock == BREAKOUT_REFERENCE:
            self._reference = candle
        elif clock >= EXIT_AT:
            if self.ctx.position:
                self._close(candle.open, candle.start, "Session square-off")
        elif clock >= BREAKOUT_FROM and self._reference and not self._done:
            execution = self.ctx.execution_candles(candle)
            for bar in execution or (candle,):
                previous = bar.open
                for index, (at, price) in enumerate(_ticks(bar, 5 if execution else 60)):
                    self._move(previous, price, at, opening=index == 0)
                    previous = price
                    self._last_quote = price, at

    async def on_stop(self) -> None:
        if self.ctx.position and self._last_quote:
            self._close(*self._last_quote, "Last available quote")

    @staticmethod
    async def replay_backtest_weekly_options(
        broker: Broker, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
        capital: float, size_pct: float, expiry: date | None, lots: int,
    ) -> Run:
        return await _replay_options(broker, dep, symbol, timeframe, start, end, capital, size_pct, expiry, lots)

    @staticmethod
    async def replay_backtest_option_pair(
        broker: Broker, dep: Deployment, symbol: str, timeframe: str, history: History, start: date, end: date,
        capital: float, size_pct: float, expiry: date, lots: int,
    ) -> Run:
        return await _replay_options(
            broker, dep, symbol, timeframe, start, end, capital, size_pct, expiry, lots, history.minutes,
        )


async def _replay_options(
    broker: Broker, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
    capital: float, size_pct: float, expiry: date | None, lots: int, spot: list[Candle] | None = None,
) -> Run:
    try:
        archive, covered = await asyncio.to_thread(archive_options, start, end, expiry)
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read archived Crossover Arm option data: {exc}") from exc
    scheduled, unlisted = {}, 0
    if getattr(broker, "name", None) != "paper":
        try:
            scheduled, unlisted = await broker_schedule(broker, symbol, start, end, expiry, covered, spot)
        except OrderError:
            if not archive:
                raise
    if not archive and not scheduled:
        raise BacktestError("No historical weekly NIFTY option pairs are available for this range. "
                            "Choose archived dates or use a broker with historical option contracts.")

    trades, chart_candles = [], []
    blocked = skipped = 0
    for contract in dict.fromkeys((*archive, *scheduled)):
        archived = archive.get(contract, [])
        candles, seconds = option_minutes(archived), tuple(archived)
        references = {c.start.date() for c in candles if c.start.time() == BREAKOUT_REFERENCE}
        skipped += len({c.start.date() for c in candles} - references)
        candles = [c for c in candles if c.start.date() in references]
        days = scheduled.get(contract)
        tick_size = None
        if days:
            first, last = min(days), max(days)
            try:
                rows, _ = await fetch_minutes(broker, contract.symbol, first, last)
            except OrderError:
                rows = []
            rows = unique_candles(completed_minutes(rows, first, last))
            references = {c.start.astimezone(IST).date() for c in rows
                          if c.start.astimezone(IST).time() == BREAKOUT_REFERENCE}
            ready = days & references
            skipped += len(days - ready)
            if ready:
                candles.extend(c for c in rows if c.start.astimezone(IST).date() in ready)
                detail = await fetch_execution_candles(broker, contract.symbol, first, last)
                seconds += tuple(c for c in detail if c.start.astimezone(IST).date() in ready)
                tick_size = await broker.get_tick_size(contract.symbol)
        if not candles:
            continue
        candles.sort(key=lambda c: c.start)
        sim = Simulation(
            dep, contract.symbol, timeframe, daily=[], capital=capital,
            tick_size=tick_size, fixed_quantity=lots * contract.lot,
        )
        await asyncio.to_thread(_run_contract, sim, candles, seconds)
        trades.extend(replace(trade, option=contract) for trade in sim.trades)
        chart_candles.extend(c.start for c in candles)
        blocked += sim.blocked
    if not chart_candles:
        raise BacktestError("No option charts with a usable 09:22 candle are available in this date range")
    return Run(
        dep.key, symbol, timeframe, capital, size_pct, start, end, len(chart_candles),
        min(chart_candles), max(chart_candles), blocked,
        sorted(trades, key=lambda trade: trade.exit_at), [],
        assumptions=(
            "Each day selects the CE and PE 200 points ITM using the 09:20 NIFTY open and the "
            + ("nearest expiry" if expiry is None else f"requested {expiry} expiry"),
            "Each contract trades independently on its own premium candles, with lots applied per leg",
            f"{len(covered)} archived sessions. Coverage can be partial. "
            f"Skipped {unlisted} broker sessions without both eligible strikes and "
            f"{skipped} contract sessions without usable 09:22 candles",
            *REPLAY_ASSUMPTIONS,
        ),
        option_expiry=expiry, option_lots=lots,
    )


def _run_contract(sim: Simulation, candles: list[Candle], seconds: tuple[Candle, ...]) -> None:
    asyncio.run(sim.run(candles, seconds))


CROSSOVER_ARM_REPLAY = Deployment(
    key="nifty-0922-crossover-arm-replay",
    label="NIFTY 09:22 Crossover Arm",
    strategy=NiftyCrossoverArmReplay,
    symbol=NIFTY_SPOT,
    quantity=65,
    backtest_fixed_quantity=65,
    max_orders_per_day=1_000,
)
