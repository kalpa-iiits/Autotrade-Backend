"""Replay one selected CE/PE pair from TradingView one-second and one-minute CSV exports."""

import argparse
import csv
import json
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path

from app.brokers.base import Candle
from app.core.market import IST
from app.strategies.opening_ema_basket import replay_ema_basket


def _timestamp(value: str) -> datetime:
    try:
        epoch = int(value)
    except ValueError:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=IST)
    return datetime.fromtimestamp(epoch / 1_000 if epoch >= 10**12 else epoch, IST)


def read_candles(path: Path) -> list[Candle]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = {name.strip().lower(): name for name in reader.fieldnames or ()}
        timestamp = columns.get("time") or columns.get("timestamp")
        prices = ("open", "high", "low", "close")
        if timestamp is None or not all(key in columns for key in prices):
            raise ValueError(f"{path} must contain time or timestamp and open, high, low, close columns")
        rows = []
        for row in reader:
            try:
                rows.append(Candle(_timestamp(row[timestamp]), *(float(row[columns[key]]) for key in prices)))
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
        return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    for side in ("ce", "pe"):
        parser.add_argument(f"--{side}-symbol", default=side.upper())
        parser.add_argument(f"--{side}-seconds", required=True, type=Path, help="One-second OHLC export")
        parser.add_argument(f"--{side}-minutes", required=True, type=Path, help="One-minute OHLC including EMA warm-up history")
    parser.add_argument("--output", type=Path, help="Write JSON to this path instead of stdout")
    args = parser.parse_args()
    try:
        result = replay_ema_basket(
            args.date,
            {args.ce_symbol: read_candles(args.ce_seconds), args.pe_symbol: read_candles(args.pe_seconds)},
            {args.ce_symbol: read_candles(args.ce_minutes), args.pe_symbol: read_candles(args.pe_minutes)},
        )
        report = asdict(result) | {"date": args.date, "realized_points": result.realized_points}
        for row, trade in zip(report["trades"], result.trades, strict=True):
            row["points"] = trade.points
        output = json.dumps(report, indent=2, default=lambda value: value.isoformat()) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
