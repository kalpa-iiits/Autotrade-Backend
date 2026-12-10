"""Shared historical execution prices for Strategy Tester."""

from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta
from operator import ge, gt, le, lt
from zoneinfo import ZoneInfo

from app.brokers.base import Candle

IST = ZoneInfo("Asia/Kolkata")
ONE_MINUTE = timedelta(minutes=1)


def adverse_price(price: float, buying: bool, tick_size: float | None) -> float:
    """One adverse price tick for a market order, including a minute fallback."""
    if not tick_size:
        return price
    return max(tick_size, round(price + tick_size if buying else price - tick_size, 8))


class BacktestExecution:
    """Index usable five-second prints against the run's complete minute history."""

    def __init__(self, minutes: list[Candle], seconds: tuple[Candle, ...]) -> None:
        rows: dict[datetime, dict[datetime, Candle]] = {}
        for row in seconds:
            minute = row.start.replace(second=0, microsecond=0)
            rows.setdefault(minute, {})[row.start] = row
        self.by_minute: dict[datetime, tuple[Candle, ...]] = {}
        for candle in minutes:
            minute = candle.start.replace(second=0, microsecond=0)
            samples = rows.get(minute)
            # An incomplete detail feed may omit a crossing that is visible in the minute bar.
            if (samples and min(c.low for c in samples.values()) <= candle.low
                    and max(c.high for c in samples.values()) >= candle.high):
                self.by_minute[minute] = tuple(samples[at] for at in sorted(samples))
        self.rows = sorted((row for group in self.by_minute.values() for row in group), key=lambda row: row.start)
        self.times = [row.start for row in self.rows]

    def next_open(self, at: datetime, *, include_at: bool = False) -> Candle | None:
        index = bisect_left(self.times, at) if include_at else bisect_right(self.times, at)
        if index == len(self.rows):
            return None
        row = self.rows[index]
        if row.start - at >= ONE_MINUTE or row.start.astimezone(IST).date() != at.astimezone(IST).date():
            return None
        return row

    def first_touch(self, price: float, at: datetime, end: datetime, *, rising: bool,
                    strict: bool = False) -> Candle | None:
        """Locate a level touch or strict crossing within the signal candle."""
        start_index = bisect_left(self.times, at)
        end_index = bisect_left(self.times, end)
        crosses = (gt if strict else ge) if rising else (lt if strict else le)
        for index in range(start_index, end_index):
            row = self.rows[index]
            if crosses(row.high if rising else row.low, price):
                return row
        return None
