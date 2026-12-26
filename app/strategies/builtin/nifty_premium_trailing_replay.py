"""NIFTY spot and option trailing replays on observed five-second candles."""

import asyncio
import csv
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from functools import partial
from itertools import groupby
from math import isfinite
from pathlib import Path
from re import fullmatch

from app.brokers import Broker, OrderError
from app.brokers.base import Candle, OptionContract
from app.strategies.backtest import BacktestError, Run, SimTrade, completed_minutes, fetch_minutes
from app.strategies.base import MARKET_OPEN
from app.strategies.builtin.nifty_green_candle_option_arm import (
    DAILY_LOSS, DAILY_TRADE_LIMIT, ENTRY_START, INITIAL_STOP, IST, ITM_STRIKE_OFFSET, LIVE_EXIT,
    MAX_HOLD, MAX_PREMIUM, MIN_PREMIUM, MIN_RED_BODY, MINUTE, MONTHLY_PROFIT, STOP_REASON, SUBMISSION_WINDOW,
    TRAIL_ACTIVATION, TRAIL_DISTANCE, WARMUP, red_body_pct,
)
from app.strategies.deployment import Deployment

SESSION_CLOSE = time(15, 30)
BAR = SUBMISSION_WINDOW
WORKSPACE = Path(__file__).resolve().parents[4]
DEFAULT_ARCHIVE = WORKSPACE / "outputs/nifty_option_buy1000/5s"
DEFAULT_SPOT_ARCHIVE = WORKSPACE / "data/nifty50_spot_1s_2026_breeze"
PRIVATE_ARCHIVE = WORKSPACE / "autotrade_replay_data"

OPTION_NOTE = "Replay the live red-candle premium trailing rules on traded 5-second CE and PE bars, rolling to the nearest weekly expiry."
SPOT_NOTE = ("Buy NIFTY spot after a red one-minute candle of at least 4 index points. "
             "The 10-point initial stop trails 10 points behind the high after +40, using completed five-second bars.")

Bars = dict[datetime, Candle]
Entry = tuple[SimTrade, Bars]


def _archive_directory(setting: str, local: Path, subdirectory: str) -> Path:
    configured = os.environ.get(setting)
    if configured:
        return Path(configured)
    private = PRIVATE_ARCHIVE / subdirectory
    return private if private.is_dir() else local


@dataclass(frozen=True)
class WeeklyPair:
    call: OptionContract
    put: OptionContract
    atm: float
    start: date

    @property
    def expiry(self) -> date:
        return self.call.expiry


@dataclass
class Session:
    day: date
    pair: WeeklyPair
    calls: dict[datetime, Candle]
    puts: dict[datetime, Candle]
    spot: dict[datetime, float] | None = None


def _observed(candle: Candle) -> bool:
    return all(isfinite(price) and price > 0 for price in (
        candle.open, candle.high, candle.low, candle.close,
    ))


def _traded(candle: Candle) -> bool:
    return candle.volume > 0 and _observed(candle)


def _session_bars(rows: list[Candle], start: date, end: date) -> dict[date, dict[datetime, Candle]]:
    dates: dict[date, dict[datetime, Candle]] = {}
    for candle in rows:
        at = candle.start.astimezone(IST)
        if start <= at.date() <= end and MARKET_OPEN <= at.time() < SESSION_CLOSE and not at.second % 5 and not at.microsecond:
            dates.setdefault(at.date(), {})[at] = candle
    return dates


def _make_sessions(pair: WeeklyPair, call_rows: list[Candle], put_rows: list[Candle],
                   start: date, end: date) -> list[Session]:
    start, end = max(start, pair.start), min(end, pair.expiry)
    calls = _session_bars(call_rows, start, end)
    puts = _session_bars(put_rows, start, end)
    return [
        Session(day, pair, calls[day], puts[day])
        for day in sorted(calls.keys() & puts.keys())
        if any(map(_traded, calls[day].values())) and any(map(_traded, puts[day].values()))
    ]


def _archive_sessions(start: date, end: date, expiry: date | None) -> list[Session]:
    directory = _archive_directory("AUTOTRADE_NIFTY_PREMIUM_ARCHIVE", DEFAULT_ARCHIVE, "options")
    manifest = directory / "weekly_contracts.csv"
    if not manifest.is_file():
        return []
    sessions = []
    with manifest.open(newline="") as source:
        for row in csv.DictReader(source):
            first, last = date.fromisoformat(row["start"]), date.fromisoformat(row["expiry"])
            if first > end or last < start or (expiry is not None and last != expiry):
                continue
            atm, lot = int(row["atm"]), int(row["lot"])
            call = OptionContract(row["ce_symbol"], "CE", atm - ITM_STRIKE_OFFSET, last, lot)
            put = OptionContract(row["pe_symbol"], "PE", atm + ITM_STRIKE_OFFSET, last, lot)
            candles = []
            for kind in ("CE", "PE"):
                path = directory / f"{last.isoformat()}_200_{kind}.csv"
                with path.open(newline="") as bars:
                    candles.append([
                        Candle(datetime.fromtimestamp(int(bar["timestamp"]), IST), float(bar["open"]),
                               float(bar["high"]), float(bar["low"]), float(bar["close"]), float(bar["volume"]))
                        for bar in csv.DictReader(bars)
                    ])
            sessions.extend(_make_sessions(WeeklyPair(call, put, atm, first), *candles, start, end))
    return sessions


async def _broker_sessions(broker: Broker, symbol: str, start: date, end: date, expiry: date | None,
                           covered: set[date]) -> list[Session]:
    chain = await broker.get_option_contracts(symbol)
    expiries = sorted({c.expiry for c in chain})
    windows = []
    for index, last in enumerate(expiries):
        first = expiries[index - 1] + timedelta(days=1) if index else last - timedelta(days=6)
        if max(first, start) <= min(last, end) and (expiry is None or expiry == last):
            windows.append((first, last))
    if not windows:
        return []
    history, _ = await fetch_minutes(broker, symbol, min(windows[0][0], start), end)
    spot = completed_minutes(history, min(windows[0][0], start), end)
    opens = {bar.start.astimezone(IST).date(): bar.open
             for bar in spot if bar.start.astimezone(IST).time() == MARKET_OPEN}
    sessions = []
    for first, last in windows:
        days = sorted(day for day in opens if first <= day <= last)
        if not days or not any(start <= day <= end and day not in covered for day in days):
            continue
        calls = {c.strike: c for c in chain if c.kind == "CE" and c.expiry == last}
        puts = {c.strike: c for c in chain if c.kind == "PE" and c.expiry == last}
        strikes = calls.keys() & puts.keys()
        if not strikes:
            continue
        spot_open = opens[days[0]]
        atm = min(strikes, key=lambda strike: (abs(strike - spot_open), -strike))
        call, put = calls.get(atm - ITM_STRIKE_OFFSET), puts.get(atm + ITM_STRIKE_OFFSET)
        if call is None or put is None:
            continue
        begin, finish = max(first, start), min(last, end)
        ce, pe = await asyncio.gather(*(
            broker.get_backtest_execution_history(contract.symbol, begin, finish)
            for contract in (call, put)
        ))
        for session in _make_sessions(WeeklyPair(call, put, atm, days[0]), ce, pe, start, end):
            if session.day in covered:
                continue
            session.spot = {bar.start: bar.open for bar in spot if bar.start.astimezone(IST).date() == session.day}
            sessions.append(session)
    return sessions


def _signal_prices(bars: Bars, at: datetime, observed: Callable[[Candle], bool]) -> tuple[float, float] | None:
    entry = bars.get(at)
    if entry is None or not observed(entry):
        return None
    signal = [bars.get(at - MINUTE + i * BAR) for i in range(12)]
    if any(bar is None or not observed(bar) for bar in signal):
        return None
    return signal[0].open, signal[-1].close


def _entry_score(bars: dict[datetime, Candle], at: datetime) -> float:
    prices = _signal_prices(bars, at, _traded)
    return red_body_pct(*prices) if prices is not None else 0


def _exit(trade: SimTrade, bars: dict[datetime, Candle]) -> datetime:
    observed = _traded if trade.option is not None else _observed
    stop_reason = STOP_REASON if trade.option is not None else "Spot index stop"
    deadline = min(trade.entry_at + MAX_HOLD, datetime.combine(trade.entry_at.date(), LIVE_EXIT, IST))
    session_end = datetime.combine(trade.entry_at.date(), SESSION_CLOSE, IST)
    peak, stop = trade.entry_price, round(trade.entry_price - INITIAL_STOP, 8)
    at = trade.entry_at
    last = bars[at]
    while at < session_end:
        bar = bars.get(at)
        if bar is not None and observed(bar):
            last = bar
            if at >= deadline:
                trade.exit_at, trade.exit_price = at, bar.open
                trade.exit_reason = "Scheduled exit at next traded open"
                break
            if bar.open <= stop:
                trade.exit_at, trade.exit_price, trade.exit_reason = at, bar.open, stop_reason
                break
            if bar.low <= stop:
                trade.high = max(trade.high, bar.open)
                trade.exit_at, trade.exit_price, trade.exit_reason = at + BAR - timedelta(microseconds=1), stop, stop_reason
                break
            trade.high, trade.low = max(trade.high, bar.high), min(trade.low, bar.low)
            if at + BAR == deadline:
                trade.exit_at, trade.exit_price, trade.exit_reason = deadline, bar.close, "Scheduled exit"
                break
            peak = max(peak, bar.high)
            if peak >= round(trade.entry_price + TRAIL_ACTIVATION, 8):
                stop = max(stop, round(peak - TRAIL_DISTANCE, 8))
        at += BAR
    if trade.exit_at is None:
        trade.exit_at, trade.exit_price = last.start + BAR, last.close
        trade.exit_reason = "Last traded close proxy"
    trade.high, trade.low = max(trade.high, trade.exit_price), min(trade.low, trade.exit_price)
    return at


def _replay(sessions: Iterable[tuple[date, Callable[[datetime], Entry | None]]]) -> list[SimTrade]:
    trades: list[SimTrade] = []
    for _, month in groupby(sessions, key=lambda session: (session[0].year, session[0].month)):
        monthly_points = 0.0
        for day, entry_at in month:
            daily_points, count = 0.0, 0
            market_open = datetime.combine(day, MARKET_OPEN, IST)
            at = max(market_open + WARMUP + MINUTE, datetime.combine(day, ENTRY_START, IST))
            end = datetime.combine(day, LIVE_EXIT, IST)
            while at < end and count < DAILY_TRADE_LIMIT and daily_points > -DAILY_LOSS and monthly_points < MONTHLY_PROFIT:
                entry = entry_at(at)
                if entry is not None:
                    trade, bars = entry
                    last_bar = _exit(trade, bars)
                    trades.append(trade)
                    points = trade.exit_price - trade.entry_price
                    daily_points = round(daily_points + points, 8)
                    monthly_points = round(monthly_points + points, 8)
                    count += 1
                    at = last_bar.replace(second=0, microsecond=0)
                at += MINUTE
    return trades


def _option_entry(session: Session, lots: int, at: datetime) -> Entry | None:
    call_score, put_score = _entry_score(session.calls, at), _entry_score(session.puts, at)
    if not (call_score or put_score):
        return None
    contract, bars = ((session.pair.call, session.calls) if call_score >= put_score
                      else (session.pair.put, session.puts))
    premium = bars[at].open
    if not MIN_PREMIUM <= premium <= MAX_PREMIUM:
        return None
    return SimTrade("LONG", contract.lot * lots, at, premium, f"Red 1-minute {contract.kind} premium candle",
                    option=contract, atm_strike=session.pair.atm,
                    spot_entry_price=session.spot.get(at) if session.spot else None), bars


def replay_sessions(sessions: list[Session], lots: int) -> list[SimTrade]:
    return _replay((session.day, partial(_option_entry, session, lots)) for session in sessions)


def _spot_entry(bars: Bars, quantity: int, at: datetime) -> Entry | None:
    prices = _signal_prices(bars, at, _observed)
    if prices is None or round(prices[0] - prices[1], 8) < MIN_RED_BODY:
        return None
    return SimTrade("LONG", quantity, at, bars[at].open, "Red 1-minute NIFTY spot candle"), bars


def _spot_seconds(source, start: date, end: date) -> Iterable[Candle]:
    first, last = start.isoformat(), end.isoformat()
    for row in csv.DictReader(source):
        if not first <= row["datetime"][:10] <= last:
            continue
        at = datetime.fromisoformat(row["datetime"]).replace(tzinfo=IST)
        if MARKET_OPEN <= at.time() < SESSION_CLOSE:
            candle = Candle(at, float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]))
            if _observed(candle):
                yield candle


def _spot_archive(start: date, end: date) -> dict[date, Bars]:
    directory = _archive_directory("AUTOTRADE_NIFTY_SPOT_ARCHIVE", DEFAULT_SPOT_ARCHIVE, "spot")
    sessions: dict[date, Bars] = {}
    paths = sorted(directory.glob("NIFTY-*-1s*.csv")) + sorted(directory.glob("NIFTY-*-5s*.csv"))
    for path in paths:
        monthly = fullmatch(r"NIFTY-([0-9]{4}-[0-9]{2})-[15]s\.csv", path.name)
        daily = fullmatch(r"NIFTY-SPOT-[15]s-([0-9]{4}-[0-9]{2}-[0-9]{2})\.csv", path.name)
        if monthly is not None:
            if not start.isoformat()[:7] <= monthly[1] <= end.isoformat()[:7]:
                continue
        elif daily is None or not start <= date.fromisoformat(daily[1]) <= end:
            continue
        with path.open(newline="") as source:
            for at, group in groupby(_spot_seconds(source, start, end),
                                     key=lambda bar: bar.start.replace(second=bar.start.second // 5 * 5, microsecond=0)):
                bars = list(group)
                sessions.setdefault(at.date(), {})[at] = Candle(
                    at, bars[0].open, max(row.high for row in bars), min(row.low for row in bars), bars[-1].close,
                )
    return sessions


async def replay_spot(broker: Broker, dep: Deployment, symbol: str, timeframe: str,
                      start: date, end: date, capital: float, size_pct: float, quantity: int) -> Run:
    now = datetime.now(IST)
    # A live session still has time to reach its stop or deadline.
    completed_end = min(end, now.date() if now.time() >= SESSION_CLOSE else now.date() - timedelta(days=1))
    try:
        sessions = await asyncio.to_thread(_spot_archive, start, completed_end)
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read archived NIFTY spot history: {exc}") from exc
    try:
        seconds = await broker.get_backtest_execution_history(symbol, start, completed_end) if start <= completed_end else []
    except OrderError as exc:
        if not sessions:
            raise BacktestError(f"Could not load five-second NIFTY spot history: {exc}") from exc
        seconds = []
    archive_dates = set(sessions)
    for day, bars in _session_bars([bar for bar in seconds if _observed(bar)], start, completed_end).items():
        if len(bars) > len(sessions.get(day, {})):
            sessions[day] = bars
            archive_dates.discard(day)
    if not sessions:
        raise BacktestError("No observed five-second NIFTY spot data in this range. "
                            "Choose an archived date range or an account with five-second index history.")

    days = sorted(sessions)
    trades = await asyncio.to_thread(
        _replay, ((day, partial(_spot_entry, sessions[day], quantity)) for day in days),
    )
    closes = []
    for day in days:
        at = max(sessions[day])
        closes.append((at, sessions[day][at].close))
    assumptions = (
        f"Observed five-second NIFTY spot data covers {len(days)} sessions from {days[0]} to {days[-1]} "
        f"({len(archive_dates)} archive, {len(days) - len(archive_dates)} broker). Coverage can be partial",
        "Archive data uses native five-second candles or aggregates recorded one-second candles. Index observations require prices, regardless of reported volume",
        "After six opening minutes, buy at the next minute open after a red NIFTY spot candle of at least 4 index points with all twelve observed five-second bars",
        "Hold one position. Start with a 10-point stop and trail 10 points below the high after +40, based on completed five-second bars. There is no fixed target",
        "Stop gaps fill at the observed open. Exit by the 30-minute holding limit or at 15:20 IST. If the scheduled bar is missing, use the next same-session open or the last observed close as a proxy",
        "Pause entries at 35 trades or −100 realized index points per day, or +1,000 realized index points per month. Gross fills exclude brokerage, taxes and slippage",
    )
    return Run(dep.key, symbol, timeframe, capital, size_pct, start, end,
               sum(map(len, sessions.values())), min(sessions[days[0]]), closes[-1][0],
               0, trades, closes, fixed_quantity=quantity, assumptions=assumptions, show_gross=True)


async def replay_weekly_options(broker: Broker, dep: Deployment, symbol: str, timeframe: str,
                                start: date, end: date, capital: float, size_pct: float,
                                expiry: date | None, lots: int) -> Run:
    try:
        archive = await asyncio.to_thread(_archive_sessions, start, end, expiry)
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read the weekly NIFTY premium archive: {exc}") from exc
    try:
        extra = (await _broker_sessions(broker, symbol, start, end, expiry, {s.day for s in archive})
                 if getattr(broker, "name", None) != "paper" else [])
    except OrderError as exc:
        if not archive:
            raise BacktestError(f"Could not load traded 5-second NIFTY option history: {exc}") from exc
        extra = []
    sessions = sorted(archive + extra, key=lambda session: session.day)
    if not sessions:
        raise BacktestError("No paired, traded 5-second NIFTY option bars in this range. Use an archived date range or a broker account with 5-second option history.")
    trades = await asyncio.to_thread(replay_sessions, sessions, lots)
    first, last = sessions[0].day, sessions[-1].day
    assumptions = (
        f"Paired 5-second data for {len(sessions)} sessions from {first} to {last} inclusive ({len(archive)} archive, {len(extra)} broker)",
        "Coverage can be partial. Sessions without both contracts are excluded",
        "Fix 200-point ITM strikes at each expiry week's first spot open. Use red one-minute premium candles with all twelve traded bars and enter at the next observed opening bar",
        "One position across CE and PE. The larger percentage body wins, with CE first on ties",
        "10-point initial stop, then trail 10 points below the peak after +40 using completed 5-second bars. Stop gaps fill at the open; other stop touches fill at the active stop",
        "Exit after 30 minutes or at 15:20 IST. If the scheduled bar is untraded, use the next traded open or the last traded close as a proxy",
        "35 trades or −100 realized premium points daily, and +1,000 realized premium points monthly. Gross fills exclude fees, taxes and slippage",
    )
    return Run(dep.key, symbol, timeframe, capital, size_pct, start, end,
               sum(len(s.calls) + len(s.puts) for s in sessions),
               min(min(sessions[0].calls), min(sessions[0].puts)),
               max(max(sessions[-1].calls), max(sessions[-1].puts)),
               0, trades, [], assumptions=assumptions, option_expiry=expiry,
               option_lots=lots, show_gross=True)
