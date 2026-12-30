"""Historical chart replay for the NIFTY 09:16 Crossover Arm."""

import asyncio
from dataclasses import replace
from datetime import date, datetime

from app.brokers import OrderError
from app.brokers.base import Broker, Candle, OptionContract
from app.strategies.backtest import (
    IST, BacktestError, History, Run, Simulation, _run_sync, _ticks, completed_minutes, fetch_execution_candles,
    fetch_minutes,
)
from app.strategies.backtest_execution import adverse_price
from app.strategies.base import Strategy
from app.strategies.builtin.nifty_opening_ema_auto import (
    BREAKOUT_ENTRY_CUTOFF, BREAKOUT_ENTRY_REASON, BREAKOUT_FROM, BREAKOUT_REFERENCE,
    BREAKOUT_STOP_POINTS, BREAKOUT_STOP_REASON, BREAKOUT_TARGET_POINTS, BREAKOUT_TARGET_REASON, BREAKOUT_WINDOW,
)
from app.strategies.deployment import Deployment
from app.strategies.nifty_option_replay import archive_options, broker_schedule, option_minutes, unique_candles
from app.strategies.nifty_spot_seconds import archived_instrument_sessions
from app.strategies.opening_ema_basket import EXIT_AT
from app.strategies.opening_option_pairs import NIFTY_SPOT

REFERENCE_MINUTE = BREAKOUT_REFERENCE.replace(second=0)

REPLAY_ASSUMPTIONS = (
    f"Entry breaks the {BREAKOUT_WINDOW} IST body high from {BREAKOUT_FROM:%H:%M:%S} IST. "
    f"The stop is {BREAKOUT_STOP_POINTS} points below the body high, "
    f"and the take-profit is +{BREAKOUT_TARGET_POINTS} points from the entry fill",
    "After a stop, the chart must trade strictly inside the reference range before re-entry",
    f"Entries and re-entries stop at {BREAKOUT_ENTRY_CUTOFF:%H:%M} IST",
    "The reference requires five-second data. After the reference, execution uses five-second data where "
    "available, with a one-minute OHLC path elsewhere. "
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
                            "using the 09:15:30 NIFTY five-second open. Each leg replays its own premium candles.")

    @classmethod
    def backtest_assumptions(cls, params: Strategy.Params) -> tuple[str, ...]:
        return (cls.backtest_note, *REPLAY_ASSUMPTIONS)

    def backtest_candles(self, candles: list[Candle]) -> list[Candle]:
        return unique_candles(candles)

    async def on_start(self) -> None:
        self._day: date | None = None
        self._last_quote: tuple[float, datetime] | None = None
        self._reference: tuple[float, float] | None = None
        self._has_reference = False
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
        assert self._reference is not None
        high, low = self._reference
        if low < high and min(start, price) < high and max(start, price) > low:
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
        if clock == REFERENCE_MINUTE:
            bars = [bar for bar in self.ctx.execution_candles(candle)
                    if BREAKOUT_REFERENCE <= bar.start.astimezone(IST).time() < BREAKOUT_FROM]
            if bars:
                opened, closed = bars[0].open, bars[-1].close
                self._reference = max(opened, closed), min(opened, closed)
                self._has_reference = True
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
        if not self._has_reference:
            raise BacktestError(f"No five-second history for the {BREAKOUT_WINDOW} IST reference in this date range")
        if self.ctx.position and self._last_quote:
            self._close(*self._last_quote, "Last available quote")

    @staticmethod
    async def replay_backtest_spot(
        broker: Broker, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
        capital: float, size_pct: float, fixed_quantity: int | None,
    ) -> Run:
        seconds = await _spot_seconds(broker, symbol, start, end)
        days = _reference_days(seconds)
        if not days:
            raise BacktestError(f"No five-second NIFTY spot history for the {BREAKOUT_WINDOW} IST reference")
        minutes = await _chart_minutes(broker, symbol, days, seconds)
        history = History(minutes, [], start, tick_size=await broker.get_tick_size(symbol))
        return await asyncio.to_thread(
            _run_sync, dep, symbol, timeframe, history, start, end, capital, size_pct, fixed_quantity, tuple(seconds),
        )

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
            broker, dep, symbol, timeframe, start, end, capital, size_pct, expiry, lots,
        )


async def _replay_options(
    broker: Broker, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
    capital: float, size_pct: float, expiry: date | None, lots: int,
) -> Run:
    seconds = await _spot_seconds(broker, symbol, start, end)
    references = {bar.start.astimezone(IST).date(): bar for bar in seconds
                  if bar.start.astimezone(IST).time() == BREAKOUT_REFERENCE}
    try:
        archive, covered = await asyncio.to_thread(
            archive_options, start, end, expiry,
            reference_prices={day: bar.open for day, bar in references.items()},
        )
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read archived Crossover Arm option data: {exc}") from exc
    covered_by_side: dict[str, set[date]] = {"CE": set(), "PE": set()}
    for contract, bars in archive.items():
        covered_by_side[contract.kind].update(_reference_days(bars))
    covered &= covered_by_side["CE"] & covered_by_side["PE"]
    scheduled, unlisted = {}, 0
    if references.keys() - covered:
        try:
            scheduled, unlisted = await broker_schedule(
                broker, symbol, start, end, expiry, covered, list(references.values()), reference_at=BREAKOUT_REFERENCE,
            )
        except OrderError:
            if not covered:
                raise
    if not covered and not scheduled:
        raise BacktestError("No historical NIFTY option pairs with a 09:15:30 spot selection are available for this range.")

    trades, chart_candles = [], []
    blocked = skipped = 0
    for contract in dict.fromkeys((*archive, *scheduled)):
        archived = [c for c in archive.get(contract, []) if c.start.astimezone(IST).date() in covered]
        candles, seconds = option_minutes(archived), tuple(archived)
        days = scheduled.get(contract)
        tick_size = None
        if days:
            first, last = min(days), max(days)
            detail = unique_candles(list(await fetch_execution_candles(broker, contract.symbol, first, last)))
            ready = days & _reference_days(detail)
            skipped += len(days - ready)
            if ready:
                candles.extend(await _chart_minutes(broker, contract.symbol, ready, detail))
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
        raise BacktestError("No option charts with a usable 09:15:30–09:16:00 body are available in this date range")
    return Run(
        dep.key, symbol, timeframe, capital, size_pct, start, end, len(chart_candles),
        min(chart_candles), max(chart_candles), blocked,
        sorted(trades, key=lambda trade: trade.exit_at), [],
        assumptions=(
            "Each day selects the CE and PE 200 points ITM using the 09:15:30 NIFTY five-second open and the "
            + ("nearest expiry" if expiry is None else f"requested {expiry} expiry"),
            "Each contract trades independently on its own premium candles, with lots applied per leg",
            f"{len(covered)} archived sessions. Coverage can be partial. "
            f"Skipped {unlisted} broker sessions without both eligible strikes and "
            f"{skipped} contract sessions without a usable 09:15:30–09:16:00 body",
            *REPLAY_ASSUMPTIONS,
        ),
        option_expiry=expiry, option_lots=lots,
    )


async def _spot_seconds(broker: Broker, symbol: str, start: date, end: date) -> list[Candle]:
    seconds = unique_candles(list(await fetch_execution_candles(broker, symbol, start, end)))
    days = _reference_days(seconds)
    if len(days) < (end - start).days + 1:
        try:
            saved, _ = await asyncio.to_thread(archived_instrument_sessions, NIFTY_SPOT, start, end)
        except (OSError, ValueError, KeyError) as exc:
            if not seconds:
                raise BacktestError(f"Could not read archived NIFTY spot history: {exc}") from exc
        else:
            seconds = [bar for bar in seconds if bar.start.astimezone(IST).date() in days]
            seconds.extend(bar for day in saved.keys() - days for bar in saved[day])
    return seconds


async def _chart_minutes(broker: Broker, symbol: str, days: set[date], seconds: list[Candle]) -> list[Candle]:
    first, last = min(days), max(days)
    try:
        rows, _ = await fetch_minutes(broker, symbol, first, last)
    except OrderError:
        rows = []
    # Construct the opening minute from the same feed as the reference so minute
    # feed discrepancies cannot hide the five-second bars in that window.
    minutes = {c.start: c for c in option_minutes(seconds)}
    for candle in unique_candles(rows):
        if candle.start.astimezone(IST).time() != REFERENCE_MINUTE:
            minutes[candle.start] = candle
    return sorted((c for c in completed_minutes(list(minutes.values()), first, last)
                   if c.start.astimezone(IST).date() in days), key=lambda c: c.start)


def _reference_days(candles: list[Candle] | tuple[Candle, ...]) -> set[date]:
    local = (c.start.astimezone(IST) for c in candles)
    return {stamp.date() for stamp in local if BREAKOUT_REFERENCE <= stamp.time() < BREAKOUT_FROM}


def _run_contract(sim: Simulation, candles: list[Candle], seconds: tuple[Candle, ...]) -> None:
    asyncio.run(sim.run(candles, seconds))


CROSSOVER_ARM_REPLAY = Deployment(
    key="nifty-0922-crossover-arm-replay",
    label="NIFTY 09:16 Crossover Arm",
    strategy=NiftyCrossoverArmReplay,
    symbol=NIFTY_SPOT,
    quantity=65,
    backtest_fixed_quantity=65,
    max_orders_per_day=1_000,
)
