"""Historical NIFTY option contract selection shared by the strategy testers."""

import asyncio
import csv
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from itertools import groupby
from math import isfinite
from pathlib import Path

from app.brokers import OrderError
from app.brokers.base import Broker, Candle, OptionContract
from app.strategies.backtest import IST, BacktestError, Run, Simulation, completed_minutes, fetch_execution_candles, fetch_minutes
from app.strategies.base import MARKET_OPEN
from app.strategies.builtin.nifty_premium_trailing_replay import WORKSPACE, _archive_directory
from app.strategies.deployment import Deployment
from app.strategies.opening_ema_basket import ARM_AT
from app.strategies.opening_option_pairs import STRIKE_OFFSET, round_atm_strike, select_pair

MAX_EXPIRY_DISTANCE = timedelta(days=6)
DEFAULT_ARCHIVE = WORKSPACE / "outputs/nifty_option_buy1000/5s_0920"


def unique_candles(candles: list[Candle]) -> list[Candle]:
    """Accept identical copies and discard conflicting or invalid bars."""
    result = []
    ordered = sorted(candles, key=lambda candle: candle.start)
    for _, group in groupby(ordered, key=lambda candle: candle.start):
        distinct = {(c.open, c.high, c.low, c.close): c for c in group}
        if len(distinct) == 1:
            (opened, high, low, closed), candle = distinct.popitem()
            if all(isfinite(p) and p > 0 for p in (opened, high, low, closed)) and (
                low <= min(opened, closed) <= max(opened, closed) <= high
            ):
                result.append(candle)
    return result


def _option_archive_directory() -> Path:
    return _archive_directory("AUTOTRADE_NIFTY_CROSSOVER_ARCHIVE", DEFAULT_ARCHIVE, "options_100")


def archived_option_expiries(as_of: date) -> set[date]:
    directory = _option_archive_directory()
    manifest = directory / "daily_contracts.csv"
    if not manifest.is_file():
        return set()
    expiries = set()
    with manifest.open(newline="") as source:
        for row in csv.DictReader(source):
            day, expiry = date.fromisoformat(row["date"]), date.fromisoformat(row["expiry"])
            if as_of <= day <= expiry and all((directory / f"{day}_{side}.csv").is_file() for side in ("CE", "PE")):
                expiries.add(expiry)
    return expiries


def _archived_seconds(path: Path, day: date) -> list[Candle]:
    if not path.is_file():
        return []
    with path.open(newline="") as source:
        rows = [
            Candle(datetime.fromtimestamp(int(row["timestamp"]), IST), float(row["open"]),
                   float(row["high"]), float(row["low"]), float(row["close"]), float(row["volume"]))
            for row in csv.DictReader(source)
        ]
    return unique_candles([
        c for c in rows
        if c.start.date() == day and c.start.time() >= MARKET_OPEN
        and c.start.second % 5 == 0 and c.volume > 0
    ])


def archived_exact_option(symbol: str, start: date, end: date) -> dict[date, list[Candle]]:
    """Find the named contract in the manifest without requiring a second option leg."""
    directory = _option_archive_directory()
    manifest = directory / "daily_contracts.csv"
    if not manifest.is_file():
        return {}
    sessions = {}
    with manifest.open(newline="") as source:
        for row in csv.DictReader(source):
            day = date.fromisoformat(row["date"])
            if not start <= day <= end:
                continue
            for side in ("CE", "PE"):
                if row[f"{side.lower()}_symbol"] == symbol:
                    candles = _archived_seconds(directory / f"{day}_{side}.csv", day)
                    if candles:
                        sessions[day] = candles
    return sessions


def archive_options(
    start: date, end: date, expiry: date | None, *, reference_prices: dict[date, float] | None = None,
) -> tuple[dict[OptionContract, list[Candle]], set[date]]:
    directory = _option_archive_directory()
    manifest = directory / "daily_contracts.csv"
    if not manifest.is_file():
        return {}, set()
    contracts: dict[OptionContract, list[Candle]] = defaultdict(list)
    covered = set()
    with manifest.open(newline="") as source:
        for row in csv.DictReader(source):
            day, last = date.fromisoformat(row["date"]), date.fromisoformat(row["expiry"])
            if not start <= day <= min(end, last) or (expiry is not None and expiry != last) or day in covered:
                continue
            spot, lot = float(row["spot_open_0920"]), int(row["lot"])
            if not isfinite(spot) or spot <= 0 or lot <= 0:
                continue
            atm = round_atm_strike(spot)
            if reference_prices is not None:
                reference = reference_prices.get(day)
                if reference is None or not isfinite(reference) or reference <= 0 or round_atm_strike(reference) != atm:
                    continue
            call = OptionContract(row["ce_symbol"], "CE", atm - STRIKE_OFFSET, last, lot)
            put = OptionContract(row["pe_symbol"], "PE", atm + STRIKE_OFFSET, last, lot)
            if not all(contract.symbol.endswith(f"{contract.strike}{contract.kind}") for contract in (call, put)):
                continue
            calls, puts = (_archived_seconds(directory / f"{day}_{contract.kind}.csv", day)
                           for contract in (call, put))
            if calls and puts:
                contracts[call].extend(calls)
                contracts[put].extend(puts)
                covered.add(day)
    return contracts, covered


def option_minutes(seconds: list[Candle]) -> list[Candle]:
    def minute(candle: Candle) -> datetime:
        return candle.start.replace(second=0, microsecond=0)

    minutes = []
    for at, group in groupby(sorted(seconds, key=lambda c: c.start), key=minute):
        bars = list(group)
        minutes.append(Candle(at, bars[0].open, max(c.high for c in bars), min(c.low for c in bars),
                              bars[-1].close, sum(c.volume for c in bars)))
    return minutes


async def broker_schedule(
    broker: Broker, symbol: str, start: date, end: date, expiry: date | None, covered: set[date],
    spot: list[Candle] | None, *, reference_at: time = ARM_AT,
) -> tuple[dict[OptionContract, set[date]], int]:
    by_expiry: dict[date, list[OptionContract]] = defaultdict(list)
    for contract in await broker.get_option_contracts(symbol):
        if contract.lot > 0 and start <= contract.expiry and (expiry is None or contract.expiry == expiry):
            by_expiry[contract.expiry].append(contract)
    if not by_expiry or (expiry is None and min(by_expiry) > end + MAX_EXPIRY_DISTANCE):
        return {}, 0
    expiries = sorted(by_expiry)
    if spot is None:
        spot, _ = await fetch_minutes(broker, symbol, start, end)
    scheduled: dict[OptionContract, set[date]] = defaultdict(set)
    unlisted = 0
    for candle in unique_candles(completed_minutes(spot, start, end)):
        stamp = candle.start.astimezone(IST)
        day = stamp.date()
        if stamp.time() != reference_at or day in covered:
            continue
        index = bisect_left(expiries, day)
        # A current listing cannot stand in for an expired contract missing from history.
        if index == len(expiries) or (expiry is None and expiries[index] - day > MAX_EXPIRY_DISTANCE):
            unlisted += 1
            continue
        try:
            pair = select_pair(by_expiry[expiries[index]], candle.open, day)
        except OrderError:
            unlisted += 1
            continue
        for contract in pair.values():
            scheduled[contract].add(day)
    return scheduled, unlisted


@dataclass
class OptionSession:
    contract: OptionContract
    minutes: list[Candle]
    warmup: tuple[Candle, ...]
    execution: tuple[Candle, ...]
    tick_size: float | None


async def replay_minute_option_pair(
    broker: Broker, dep: Deployment, symbol: str, timeframe: str, start: date, end: date,
    capital: float, size_pct: float, expiry: date | None, lots: int,
) -> Run:
    """Replay each selected CE and PE independently on its premium for that session."""
    try:
        archive, covered = await asyncio.to_thread(archive_options, start, end, expiry)
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read archived NIFTY option data: {exc}") from exc

    sessions: dict[date, list[OptionSession]] = defaultdict(list)

    def add_sessions(contract: OptionContract, candles: list[Candle], days: set[date],
                     execution: list[Candle] | tuple[Candle, ...], tick_size: float | None) -> None:
        by_day: dict[date, list[Candle]] = defaultdict(list)
        for candle in unique_candles(completed_minutes(candles, min(days), max(days))):
            stamp = candle.start.astimezone(IST)
            if stamp.date() in days and MARKET_OPEN <= stamp.time() < time(15, 30):
                by_day[stamp.date()].append(candle)
        execution_by_day: dict[date, list[Candle]] = defaultdict(list)
        for candle in execution:
            execution_by_day[candle.start.astimezone(IST).date()].append(candle)
        for day, rows in by_day.items():
            warmup = tuple(c for c in rows if c.start.astimezone(IST).time() < ARM_AT)
            minutes = rows[len(warmup):]
            if minutes:
                sessions[day].append(OptionSession(contract, minutes, warmup, tuple(execution_by_day[day]), tick_size))

    for contract, seconds in archive.items():
        days = {candle.start.astimezone(IST).date() for candle in seconds}
        add_sessions(contract, option_minutes(seconds), days, seconds, 0.05)

    schedule, unlisted = {}, 0
    if len(covered) < (end - start).days + 1:
        try:
            schedule, unlisted = await broker_schedule(broker, symbol, start, end, expiry, covered, None)
        except OrderError:
            if not archive:
                raise
    for contract, days in schedule.items():
        first, last = min(days), max(days)
        try:
            candles, _ = await fetch_minutes(broker, contract.symbol, first, last)
        except OrderError:
            continue
        if candles:
            execution = await fetch_execution_candles(broker, contract.symbol, first, last)
            add_sessions(contract, candles, days, execution, await broker.get_tick_size(contract.symbol))

    async def replay() -> Run:
        trades, chart_times = [], []
        blocked = pairs = 0
        for legs in sessions.values():
            if len(legs) != 2:
                continue
            pairs += 1
            for leg in legs:
                contract = leg.contract
                sim = Simulation(dep, contract.symbol, timeframe, daily=[], capital=capital, size_pct=size_pct,
                                 tick_size=leg.tick_size, fixed_quantity=lots * contract.lot)
                await sim.run(leg.minutes, leg.execution, warmup=leg.warmup, end_reason="Session square-off")
                trades.extend(replace(trade, option=contract) for trade in sim.trades)
                chart_times.extend(c.start for c in leg.minutes)
                blocked += sim.blocked
        if not pairs:
            selection = f"the {expiry} expiry" if expiry else "the upcoming expiries"
            raise BacktestError(f"No sessions had CE and PE premium history for {selection} in this range.")
        skipped = len(covered.union(*schedule.values())) - pairs
        return Run(
            dep.key, symbol, timeframe, capital, size_pct, start, end, len(chart_times),
            min(chart_times), max(chart_times), blocked, sorted(trades, key=lambda trade: trade.exit_at), [],
            assumptions=(
                "Each session uses its upcoming NIFTY expiry" if expiry is None else f"Uses the selected {expiry} expiry",
                "Each session selects the CE 200 points below and PE 200 points above the rounded ATM strike "
                "using the 09:20 IST NIFTY open",
                "The two legs trade their own premiums, with the selected number of lots applied to each leg",
                "Earlier session candles warm up the EMA",
                *((dep.strategy.backtest_note,) if dep.strategy.backtest_note else ()),
                "If history ends before the strategy can exit, open positions close at the last available price "
                "with one adverse tick when available",
                f"Replayed {pairs} paired sessions, including {len(covered)} archived sessions. "
                f"Skipped {unlisted} sessions without eligible strikes "
                f"and {skipped} without both premium histories",
            ),
            option_expiry=expiry, option_lots=lots,
        )

    return await asyncio.to_thread(lambda: asyncio.run(replay()))
