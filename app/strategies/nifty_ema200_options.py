"""Reference-line replay on Crossover Arm's daily NIFTY option pair."""

import asyncio
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime, timedelta

from app.brokers.base import Broker, Candle, OptionContract, OrderError
from app.strategies.backtest import IST, BacktestCoverageError, BacktestError, Run, SimTrade, Simulation
from app.strategies.base import TIMEFRAMES
from app.strategies.builtin.nifty_ema200_tp28 import (
    BAR_LENGTH, LONG_PROFIT_EXIT_ASSUMPTION, PROFIT_EXIT_ASSUMPTION,
    SESSION_EXIT, TRADE_START, VWAP_ASSUMPTION,
    _load_seconds, entry_reason, minute_warmup_signals, replay_session, signal_bars, warmup_bars, warmup_lookback,
)
from app.strategies.deployment import Deployment
from app.strategies.nifty_option_replay import archive_options, broker_schedule
from app.strategies.nifty_spot_seconds import archived_instrument_sessions, has_volume
from app.strategies.opening_option_pairs import NIFTY_SPOT


async def replay_ema200_options(
    broker: Broker | None, dep: Deployment, symbol: str, start: date, end: date,
    capital: float, size_pct: float, expiry: date | None, lots: int, *, timeframe: str = "5s",
) -> Run:
    now = datetime.now(IST)
    seconds = TIMEFRAMES[timeframe]
    ema_length = dep.params.ema_length
    vwap = dep.backtest_reference == "vwap"
    lookback = timedelta(0) if vwap else warmup_lookback(ema_length, seconds)
    try:
        spot, _ = await asyncio.to_thread(archived_instrument_sessions, NIFTY_SPOT, start, end)
        reference_prices = {day: candle.open for day, bars in spot.items() for candle in bars
                            if candle.start.astimezone(IST).time() == TRADE_START}
        archived, covered = await asyncio.to_thread(
            archive_options, start, end, expiry, reference_prices=reference_prices,
        )
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read the Crossover Arm option archive: {exc}") from exc

    selected = {contract: {c.start.astimezone(IST).date() for c in bars} for contract, bars in archived.items()}
    recent = max(start, now.date() - timedelta(days=29))
    unlisted = 0
    if broker is not None and recent <= end:
        try:
            async with asyncio.timeout(15):
                scheduled, unlisted = await broker_schedule(
                    broker, NIFTY_SPOT, recent, end, expiry, covered, None, reference_at=TRADE_START,
                )
        except (OrderError, OSError, TimeoutError) as exc:
            if not archived:
                raise BacktestError(f"Could not select the nearest NIFTY option pair: {exc}") from exc
        else:
            for contract, days in scheduled.items():
                selected.setdefault(contract, set()).update(days)
    if not selected:
        raise BacktestError("No option pairs verified against the 09:16 IST NIFTY open. Choose dates with matching archives or connect FYERS.")

    ready: dict[date, dict[str, tuple[OptionContract, list[Candle], list[Candle]]]] = defaultdict(dict)
    for contract, days in selected.items():
        try:
            sessions, _ = await _load_seconds(broker, contract.symbol, min(days), max(days), now,
                                              lookback=lookback, prefer_volume=vwap)
        except BacktestError:
            continue
        completed = {day: [c for c in bars if c.start + BAR_LENGTH <= now] for day, bars in sessions.items()}
        signals = signal_bars(completed, seconds, now)
        warmup_history = signals
        if not vwap and seconds > 300 and (first := min((day for day in days if signals.get(day)), default=None)):
            older = await minute_warmup_signals(broker, contract.symbol, signals, first, now, ema_length, seconds)
            warmup_history = signals | older
        for day in days:
            warmup = [] if vwap else warmup_bars(warmup_history, day, ema_length, seconds)
            bars = completed.get(day, [])
            signal = signals.get(day, [])
            if (signal and (has_volume(signal) if vwap else len(warmup) >= ema_length)
                    and any(c.start.astimezone(IST).time() >= TRADE_START for c in bars)):
                ready[day][contract.kind] = contract, warmup, bars

    return await asyncio.to_thread(
        _replay_pairs, dep, symbol, start, end, capital, size_pct, expiry, lots, ready,
        len(set().union(*selected.values())), unlisted, timeframe,
    )


def _replay_pairs(
    dep: Deployment, symbol: str, start: date, end: date, capital: float, size_pct: float,
    expiry: date | None, lots: int, ready: dict[date, dict[str, tuple[OptionContract, list[Candle], list[Candle]]]],
    selected_days: int, unlisted: int, timeframe: str,
) -> Run:
    trades: list[SimTrade] = []
    vwap = dep.backtest_reference == "vwap"
    reference = "VWAP" if vwap else f"EMA {dep.params.ema_length}"
    requirement = "recorded volume for VWAP" if vwap else f"{reference} warmup"
    long_only = dep.strategy.long_only
    entry_rule = "Go long after a cross above." if long_only else "Go long after a cross above or short after a cross below."
    exit_rule = "Exit a long on a close below its reference line." if long_only else "Reverse the held contract on its opposite crossover."
    chart_times: list[datetime] = []
    blocked = days = 0
    for day, legs in sorted(ready.items()):
        if set(legs) != {"CE", "PE"}:
            continue
        day_trades, times, day_blocked = _replay_pair_day(dep, day, capital, size_pct, lots, legs, timeframe=timeframe)
        trades.extend(day_trades)
        chart_times.extend(times)
        blocked += day_blocked
        days += 1
    if not chart_times:
        raise BacktestCoverageError(
            f"No paired option sessions have completed {timeframe} premium candles and {requirement} for both contracts."
        )
    limits = dep.params.daily_limits
    return Run(
        dep.key, symbol, timeframe, capital, size_pct, start, end, len(chart_times),
        min(chart_times), max(chart_times), blocked, trades, [],
        assumptions=(
            "Select the CE 200 points below and PE 200 points above rounded ATM using the 09:16 IST NIFTY open.",
            "Archived pairs are used when their strikes match the 09:16 selection.",
            "Use the upcoming expiry each session." if expiry is None else f"Use the selected {expiry} expiry.",
            f"Each contract uses its own {timeframe} {reference}. {entry_rule} Entries fill at the following five-second open.",
            *((VWAP_ASSUMPTION,) if vwap else ()),
            f"Hold one position at a time. {exit_rule} If both legs signal while flat, choose CE.",
            limits.cap_rule(paired=True, long_only=long_only),
            limits.goal_rule(paired=True),
            f"TP {dep.params.take_profit_points:g} and the daily target use premium points per unit.",
            LONG_PROFIT_EXIT_ASSUMPTION if long_only else PROFIT_EXIT_ASSUMPTION,
            "Prices use recorded candles. Closing the position when observations end uses the last observed close; fees and slippage are excluded.",
            f"Replayed {days} paired sessions. Skipped {selected_days - days} without usable premium history or {requirement} "
            f"and {unlisted} broker sessions without both strikes.",
        ),
        option_expiry=expiry, option_lots=lots, take_profit_points=dep.params.take_profit_points,
        ema_length=None if vwap else dep.params.ema_length,
        daily_profit_points=limits.profit_points,
        daily_trade_cap=limits.trade_cap,
        backtest_reference=dep.backtest_reference,
    )


def _replay_pair_day(
    dep: Deployment, day: date, capital: float, size_pct: float, lots: int,
    legs: dict[str, tuple[OptionContract, list[Candle], list[Candle]]],
    *, timeframe: str = "5s",
) -> tuple[list[SimTrade], list[datetime], int]:
    arm = datetime.combine(day, TRADE_START, IST)
    seconds = TIMEFRAMES[timeframe]
    signal_length = timedelta(seconds=seconds)
    ema_length = dep.params.ema_length
    long_only = dep.strategy.long_only
    vwap = dep.backtest_reference == "vwap"
    limits = dep.params.daily_limits
    charts = {kind: replay_session(day, leg[1], dep, seconds) for kind, leg in legs.items()}
    sims = {
        kind: Simulation(dep, contract.symbol, timeframe, [], capital, size_pct,
                         fixed_quantity=lots * contract.lot, enforce_order_cap=False)
        for kind, (contract, _, _) in legs.items()
    }
    closes: dict[datetime, dict[str, Candle]] = defaultdict(dict)
    signals: dict[datetime, dict[str, Candle]] = defaultdict(dict)
    opens: dict[datetime, dict[str, Candle]] = defaultdict(dict)
    last_close = {}
    times = []
    for kind, (_, _, bars) in legs.items():
        last_close[kind] = bars[-1].start + BAR_LENGTH
        for bar in signal_bars({day: bars}, seconds, last_close[kind])[day]:
            signals[bar.start + signal_length][kind] = bar
        for bar in bars:
            closes[bar.start + BAR_LENGTH][kind] = bar
            opens[bar.start][kind] = bar
            if bar.start >= arm:
                times.append(bar.start)

    def exit_trade(kind: str, price: float, at: datetime, reason: str) -> float:
        sim, chart = sims[kind], charts[kind]
        sim.request_at(-sim.position, price, at, reason)
        chart.fill(-chart.position, price)
        return chart.realized

    active = exit_reason = None
    realized = 0.0
    halted = False
    for at in sorted(closes.keys() | opens.keys() | signals.keys()):
        completed = closes.get(at, {})
        if active in completed and exit_reason is None:
            if profit := charts[active].replay_profit_exit(completed[active]):
                reason, price, filled_at = profit
                sims[active].mark(price, filled_at)
                realized = exit_trade(active, price, filled_at, reason)
                halted = reason == limits.goal_exit or limits.goal_reached(realized)
                active = None
        candidates: dict[str, int] = {}
        flat_at_close = active is None
        if active in completed:
            sims[active].mark(completed[active].close, at)
        for kind, bar in signals.get(at, {}).items():
            chart = charts[kind]
            crossed = chart.observe_candle(bar)
            if at <= arm:
                continue
            chart.realized, chart.halted = realized, halted
            final = at == last_close[kind]
            if kind == active:
                if exit_reason is None:
                    exit_reason, side = chart.decision(bar.close, crossed, final_bar=final, long_only=long_only)
                    if side:
                        candidates[kind] = side
                halted = chart.halted
            elif flat_at_close:
                _, side = chart.decision(bar.close, crossed, final_bar=final, long_only=long_only)
                if side:
                    candidates[kind] = side

        if active is not None and at == last_close[active]:
            realized = exit_trade(active, completed[active].close, at, exit_reason or SESSION_EXIT)
            halted = halted or limits.goal_reached(realized)
            active = exit_reason = None

        opening = opens.get(at, {})
        if active in opening and exit_reason:
            realized = exit_trade(active, opening[active].open, at, exit_reason)
            halted = halted or limits.goal_reached(realized)
            active = exit_reason = None
        if (active is None and candidates and not halted
                and limits.allows_entry(sum(chart.entries for chart in charts.values()))):
            kind = min(candidates)
            if kind in opening:
                chart, sim = charts[kind], sims[kind]
                chart.realized = realized
                side, price = candidates[kind], opening[kind].open
                sim.request_at(side * sim.quantity, price, at, entry_reason(side, ema_length, seconds, vwap=vwap))
                if sim.position:
                    chart.fill(side, price)
                    active = kind

    trades = [
        replace(trade, option=legs[kind][0])
        for kind, sim in sims.items() for trade in sim.trades
    ]
    return sorted(trades, key=lambda trade: trade.entry_at), times, sum(sim.blocked for sim in sims.values())
