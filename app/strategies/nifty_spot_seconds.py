"""Load recorded five-second sessions for an exact instrument."""

import asyncio
import csv
from datetime import date, datetime, time, timedelta
from math import isfinite
from pathlib import Path
from re import fullmatch

from app.brokers.base import Broker, Candle, OrderError
from app.strategies.backtest import IST, BacktestError
from app.strategies.base import MARKET_OPEN
from app.strategies.builtin.nifty_premium_trailing_replay import WORKSPACE, _archive_directory, _spot_archive
from app.strategies.nifty_option_replay import archived_exact_option, unique_candles
from app.strategies.opening_option_pairs import NIFTY_SPOT

DEFAULT_FYERS_SPOT_ARCHIVE = WORKSPACE / "data/fyers"
FYERS_INDEX_ALIASES = {
    "NSE:NIFTY 50": NIFTY_SPOT,
    "NSE:NIFTY BANK": "NSE:BANKNIFTY-INDEX",
    "NSE:NIFTY FIN SERVICE": "NSE:FINNIFTY-INDEX",
    "NSE:NIFTY MID SELECT": "NSE:MIDCPNIFTY-INDEX",
    "NSE:INDIA VIX": "NSE:INDIAVIX-INDEX",
    "BSE:SENSEX": "BSE:SENSEX-INDEX",
}


def fyers_history_symbol(symbol: str) -> str:
    symbol = symbol.strip().upper()
    exchange, sep, ticker = symbol.partition(":")
    if not sep:
        exchange, ticker = "NSE", symbol
    symbol = f"{exchange}:{ticker}"
    if symbol in FYERS_INDEX_ALIASES:
        return FYERS_INDEX_ALIASES[symbol]
    if exchange not in ("NSE", "BSE", "NFO", "BFO") or not fullmatch(r"[A-Z0-9][A-Z0-9.&_-]*", ticker):
        raise ValueError("Enter an NSE or BSE instrument, such as NSE:NIFTY50-INDEX or NFO:NIFTY26DEC25200CE.")
    if exchange in ("NFO", "BFO"):
        exchange = "NSE" if exchange == "NFO" else "BSE"
    elif not fullmatch(r".*-(?:INDEX|EQ|BE|BZ|SM|ST|A|B|T|X|XT|Z)|.*\d(?:CE|PE)|.*\d[A-Z]{3}FUT", ticker):
        ticker += "-EQ" if exchange == "NSE" else "-A"
    return f"{exchange}:{ticker}"


def _native_paths(directory: Path, symbol: str, start: date, end: date) -> list[Path]:
    exchange, ticker = symbol.split(":")
    if exchange != "NSE":
        return []
    paths = []
    if symbol == NIFTY_SPOT:
        for path in sorted(directory.glob("nifty_spot_green_arm_1y/NIFTY50_5S_*.csv")):
            dates = fullmatch(r"NIFTY50_5S_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.csv", path.name)
            if dates and dates[1] <= end.isoformat() and dates[2] >= start.isoformat():
                paths.append(path)
    else:
        paths.extend(sorted(directory.glob(f"*_5s_*/{ticker}.csv")))
        paths.extend(sorted(directory.glob(f"*_5s_*/*_{ticker}.csv")))
    for offset in range((end - start).days + 1):
        path = directory / f"{start + timedelta(days=offset)}_5s" / f"{ticker}.csv"
        if path.is_file():
            paths.append(path)
    return paths


def has_volume(candles: list[Candle]) -> bool:
    return any(isfinite(candle.volume) and candle.volume > 0 for candle in candles)


def archived_instrument_sessions(
    symbol: str, start: date, end: date, *, prefer_volume: bool = False,
) -> tuple[dict[date, list[Candle]], dict[date, str]]:
    directory = _archive_directory("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", DEFAULT_FYERS_SPOT_ARCHIVE, "fyers_spot")
    sessions: dict[date, list[Candle]] = {}
    sources: dict[date, str] = {}

    def rank(candles: list[Candle]) -> tuple[bool, int]:
        return prefer_volume and has_volume(candles), len(candles)

    for path in _native_paths(directory, symbol, start, end):
        file_days: dict[date, list[Candle]] = {}
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                at = datetime.fromtimestamp(int(row["timestamp"]), IST)
                if not (start <= at.date() <= end and MARKET_OPEN <= at.time() < time(15, 30)
                        and at.second % 5 == 0):
                    continue
                file_days.setdefault(at.date(), []).append(Candle(
                    at, float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"]),
                    float(row.get("volume") or 0),
                ))
        for day, candles in file_days.items():
            observed = unique_candles(candles)
            if observed and rank(observed) >= rank(sessions.get(day, [])):
                sessions[day] = observed
                sources[day] = "saved FYERS"

    if symbol == NIFTY_SPOT:
        for day, candles in _spot_archive(start, end).items():
            bars = list(candles.values())
            if rank(bars) > rank(sessions.get(day, [])):
                sessions[day] = bars
                sources[day] = "saved Breeze"
    elif symbol.startswith("NSE:NIFTY") and symbol.endswith(("CE", "PE")):
        for day, candles in archived_exact_option(symbol, start, end).items():
            if rank(candles) > rank(sessions.get(day, [])):
                sessions[day] = candles
                sources[day] = "saved options"
    return sessions, sources


async def load_instrument_seconds(
    broker: Broker | None, symbol: str, start: date, end: date, now: datetime,
    *, lookback: timedelta = timedelta(0), prefer_volume: bool = False,
) -> tuple[dict[date, list[Candle]], dict[date, str]]:
    first = start - lookback
    try:
        history_symbol = fyers_history_symbol(symbol)
        sessions, sources = await asyncio.to_thread(
            archived_instrument_sessions, history_symbol, first, end, prefer_volume=prefer_volume,
        )
    except (OSError, ValueError, KeyError) as exc:
        raise BacktestError(f"Could not read saved history for {symbol}: {exc}") from exc
    recent = max(first, now.date() - timedelta(days=29))
    if broker is None or recent > end:
        return sessions, sources

    try:
        async with asyncio.timeout(15):
            seconds = await broker.get_backtest_execution_history(history_symbol, recent, end)
    except (OrderError, OSError, TimeoutError) as exc:
        if not any(start <= day <= end for day in sessions):
            raise BacktestError(f"Could not load five-second FYERS history for {symbol}: {exc}") from exc
        return sessions, sources

    connected: dict[date, list[Candle]] = {}
    for candle in unique_candles(seconds):
        at = candle.start.astimezone(IST)
        if recent <= at.date() <= end and MARKET_OPEN <= at.time() < time(15, 30):
            connected.setdefault(at.date(), []).append(candle)
    for day, bars in connected.items():
        saved = sessions.get(day, [])
        if prefer_volume and has_volume(bars) != has_volume(saved):
            if has_volume(bars):
                sessions[day], sources[day] = bars, "connected FYERS"
            continue
        saved_count = len(saved)
        if len(bars) > saved_count or (len(bars) == saved_count and sources.get(day) == "saved Breeze"):
            sessions[day], sources[day] = bars, "connected FYERS"
    return sessions, sources
