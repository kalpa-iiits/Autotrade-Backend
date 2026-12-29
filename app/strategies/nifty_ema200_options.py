"""Buy-only EMA 200 replay on Crossover Arm's daily NIFTY option pair."""

import asyncio
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, timedelta

from app.brokers.base import Broker, Candle, OptionContract, OrderError
from app.strategies.backtest import IST, BacktestError, Run, SimTrade, Simulation
from app.strategies.builtin.nifty_ema200_tp28 import (
    BAR_LENGTH, DAILY_GOAL, EMA_PERIOD, ENTRY_REASON, SESSION_EXIT, _load_seconds, _new_session,
)
from app.strategies.deployment import Deployment
from app.strategies.nifty_option_replay import archive_options, broker_schedule
from app.strategies.opening_ema_basket import ARM_AT
from app.strategies.opening_option_pairs import NIFTY_SPOT


async def replay_ema200_options(
    broker: Broker | None, dep: Deployment, symbol: str, start: date, end: date,
    capital: float, size_pct: float, expiry: date | None, lots: int,
) -> Run:
    now = datetime.now(IST)
    try:
        archived, covered = await asyncio.to_thread(archive_options, start, end, expiry)
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read the Crossover Arm option archive: {exc}") from exc

    selected = {contract: {c.start.astimezone(IST).date() for c in bars} for contract, bars in archived.items()}
    recent = max(start, now.date() - timedelta(days=29))
    unlisted = 0
    if broker is not None and recent <= end:
        try:
            async with asyncio.timeout(15):
                scheduled, unlisted = await broker_schedule(broker, NIFTY_SPOT, recent, end, expiry, covered, None)
        except (OrderError, OSError, TimeoutError) as exc:
            if not archived:
                raise BacktestError(f"Could not select the nearest NIFTY option pair: {exc}") from exc
        else:
            for contract, days in scheduled.items():
                selected.setdefault(contract, set()).update(days)
    if not selected:
        raise BacktestError("No Crossover Arm option pairs are available for this range. Choose archived dates or connect FYERS.")

    ready: dict[date, dict[str, tuple[OptionContract, list[Candle], list[Candle]]]] = defaultdict(dict)
    for contract, days in selected.items():
        try:
            sessions, _ = await _load_seconds(broker, contract.symbol, min(days), max(days), now)
        except BacktestError:
            continue
        for day in days:
            prior = max((d for d in sessions if d < day), default=None)
            warmup = sessions.get(prior, [])
            bars = [c for c in sessions.get(day, []) if c.start + BAR_LENGTH <= now]
            if len(warmup) >= EMA_PERIOD and any(c.start.astimezone(IST).time() >= ARM_AT for c in bars):
                ready[day][contract.kind] = contract, warmup, bars

    return await asyncio.to_thread(
        _replay_pairs, dep, symbol, start, end, capital, size_pct, expiry, lots, ready,
        len(set().union(*selected.values())), unlisted,
    )


def _replay_pairs(
    dep: Deployment, symbol: str, start: date, end: date, capital: float, size_pct: float,
    expiry: date | None, lots: int, ready: dict[date, dict[str, tuple[OptionContract, list[Candle], list[Candle]]]],
    selected_days: int, unlisted: int,
) -> Run:
    trades: list[SimTrade] = []
    chart_times: list[datetime] = []
    blocked = days = 0
    for day, legs in sorted(ready.items()):
        if set(legs) != {"CE", "PE"}:
            continue
        day_trades, times, day_blocked = _replay_pair_day(dep, day, capital, size_pct, lots, legs)
        trades.extend(day_trades)
        chart_times.extend(times)
        blocked += day_blocked
        days += 1
    if not chart_times:
        raise BacktestError("No paired option sessions have five-second premium history and EMA 200 warmup for both contracts.")
    return Run(
        dep.key, symbol, "5s", capital, size_pct, start, end, len(chart_times),
        min(chart_times), max(chart_times), blocked, trades, [],
        assumptions=(
            "Select the CE 200 points below and PE 200 points above rounded ATM using the 09:20 IST NIFTY open.",
            "Use the upcoming expiry each session." if expiry is None else f"Use the selected {expiry} expiry.",
            "Each contract uses its own five-second EMA 200. Buy only after a completed premium crossover and fill at the next observed open.",
            "Hold one long at a time. If both legs signal together, choose CE.",
            "The +100-point running-profit exit is shared across both legs. TP 28 and daily P&L use premium points per unit.",
            "Prices use recorded candles. Closing the position when observations end uses the last observed close; fees and slippage are excluded.",
            f"Replayed {days} paired sessions. Skipped {selected_days - days} without usable premium history or warmup "
            f"and {unlisted} broker sessions without both strikes.",
        ),
        option_expiry=expiry, option_lots=lots,
    )


def _replay_pair_day(
    dep: Deployment, day: date, capital: float, size_pct: float, lots: int,
    legs: dict[str, tuple[OptionContract, list[Candle], list[Candle]]],
) -> tuple[list[SimTrade], list[datetime], int]:
    arm = datetime.combine(day, ARM_AT, IST)
    charts = {kind: _new_session(day, leg[1]) for kind, leg in legs.items()}
    sims = {
        kind: Simulation(dep, contract.symbol, "5s", [], capital, size_pct,
                         fixed_quantity=lots * contract.lot, enforce_order_cap=False)
        for kind, (contract, _, _) in legs.items()
    }
    closes: dict[datetime, list[tuple[str, Candle]]] = defaultdict(list)
    opens: dict[datetime, dict[str, Candle]] = defaultdict(dict)
    last_open = {}
    times = []
    for kind, (_, _, bars) in legs.items():
        last_open[kind] = bars[-1].start
        for bar in bars:
            closes[bar.start + BAR_LENGTH].append((kind, bar))
            opens[bar.start][kind] = bar
            if bar.start >= arm:
                times.append(bar.start)

    def exit_trade(kind: str, price: float, at: datetime, reason: str) -> float:
        sim, chart = sims[kind], charts[kind]
        sim.request_at(-sim.position, price, at, reason)
        chart.fill(-1, price)
        return chart.realized

    active = pending = exit_reason = None
    realized = 0.0
    halted = False
    for at in sorted(closes.keys() | opens.keys()):
        candidates = set()
        flat_at_close = active is None and pending is None
        for kind, bar in closes.get(at, ()):
            chart = charts[kind]
            crossed = chart.observe_close(bar.close)
            if at <= arm:
                continue
            chart.realized, chart.halted = realized, halted
            final = bar.start == last_open[kind]
            if kind == active:
                sims[kind].mark(bar.close, at)
                exit_reason, _ = chart.decision(bar.close, crossed, final_bar=final)
                halted = chart.halted
                if final:
                    realized = exit_trade(kind, bar.close, at, exit_reason or SESSION_EXIT)
                    halted = halted or realized >= DAILY_GOAL
                    active = exit_reason = None
            elif flat_at_close:
                _, buy = chart.decision(bar.close, crossed, final_bar=final)
                if buy:
                    candidates.add(kind)

        if active is None and pending is None and candidates and not halted:
            pending = "CE" if "CE" in candidates else "PE"
        opening = opens.get(at, {})
        if active in opening and exit_reason:
            realized = exit_trade(active, opening[active].open, at, exit_reason)
            halted = halted or realized >= DAILY_GOAL
            active = exit_reason = None
        if pending in opening and not halted:
            chart, sim = charts[pending], sims[pending]
            chart.realized = realized
            sim.request_at(sim.quantity, opening[pending].open, at, ENTRY_REASON)
            if sim.position:
                chart.fill(1, opening[pending].open)
                active = pending
            pending = None

    trades = [
        replace(trade, option=legs[kind][0])
        for kind, sim in sims.items() for trade in sim.trades
    ]
    return sorted(trades, key=lambda trade: trade.entry_at), times, sum(sim.blocked for sim in sims.values())
