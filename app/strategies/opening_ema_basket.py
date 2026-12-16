"""One-second execution rules for a two-contract EMA option basket."""

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from math import fsum, isfinite
from typing import Iterable, Mapping

from app.brokers.base import Candle
from app.core.market import IST

ARM_AT = time(9, 20)
SIGNALS_FROM = time(9, 20, 1)
EXIT_AT = time(15)
EMA_LENGTH = 100
TRADE_TARGET = 50
BASKET_TARGET = 100
SECOND = timedelta(seconds=1)
MINUTE = timedelta(minutes=1)


def ema_step(previous: float | None, close: float) -> float:
    return close if previous is None else previous + (close - previous) * (2 / (EMA_LENGTH + 1))


class CompletedMinuteEMA:
    def __init__(self, candles: Iterable[Candle]) -> None:
        self.ends: list[datetime] = []
        self.values: list[float] = []
        ema = None
        rows = list(candles)
        for candle in rows:
            _validate(candle, minute=True)
        for candle in sorted(rows, key=lambda row: row.start):
            end = candle.start + MINUTE
            if self.ends and self.ends[-1] == end:
                raise ValueError(f"Duplicate one-minute candle at {candle.start.isoformat()}")
            ema = ema_step(ema, candle.close)
            self.ends.append(end)
            self.values.append(ema)

    def at(self, second_open: datetime) -> float | None:
        # Match TradingView's previous confirmed higher-timeframe value on the one-second bar.
        index = bisect_right(self.ends, second_open) - 1
        return self.values[index] if index >= 0 else None


@dataclass
class SecondConfirmation:
    last_second: datetime | None = None
    side: int = 0
    count: int = 0
    crossed: bool = False

    def observe(self, second: datetime, close: float, ema: float | None, *, require_crossing: bool = False) -> int:
        side = 0 if ema is None else (close > ema) - (close < ema)
        consecutive = self.last_second is not None and second - self.last_second == SECOND
        if not side:
            self.count = 0
            self.crossed = False
        elif side != self.side or not consecutive:
            self.count = 1
            self.crossed = consecutive and self.side == -side
        else:
            self.count = min(self.count + 1, 2)
        self.side = side
        self.last_second = second
        return side if self.count == 2 and (self.crossed or not require_crossing) else 0


@dataclass(frozen=True)
class BasketPosition:
    symbol: str
    side: int
    opened_at: datetime
    entry: float

    def points_at(self, price: float) -> float:
        return self.side * (price - self.entry)

    @property
    def target(self) -> float:
        return self.entry + self.side * TRADE_TARGET


@dataclass(frozen=True)
class BasketTrade:
    position: BasketPosition
    closed_at: datetime
    exit: float
    reason: str
    phase: str

    @property
    def points(self) -> float:
        return self.position.points_at(self.exit)


@dataclass(frozen=True)
class BasketResult:
    trades: tuple[BasketTrade, ...]
    open_positions: tuple[BasketPosition, ...]
    stopped_at: datetime | None
    stop_phase: str | None

    @property
    def realized_points(self) -> float:
        return fsum(trade.points for trade in self.trades)


@dataclass
class _Leg:
    ema: CompletedMinuteEMA
    confirmation: SecondConfirmation = field(default_factory=SecondConfirmation)
    has_entered: bool = False
    position: BasketPosition | None = None
    pending: int = 0
    tp_side: int = 0
    mark: float = 0.0


class _Replay:
    def __init__(self, minutes: Mapping[str, Iterable[Candle]]) -> None:
        self.legs = {symbol: _Leg(CompletedMinuteEMA(rows)) for symbol, rows in minutes.items()}
        self.trades: list[BasketTrade] = []
        self.realized = 0.0
        self.stop_at: datetime | None = None
        self.stop_phase: str | None = None

    def flatten(self, leg: _Leg, at: datetime, price: float, reason: str, phase: str) -> None:
        if leg.position is not None:
            trade = BasketTrade(leg.position, at, price, reason, phase)
            self.trades.append(trade)
            self.realized += trade.points
            if reason == "take_profit":
                leg.tp_side = leg.position.side
                leg.pending = 0
            leg.position = None

    def reached_basket_target(self) -> bool:
        open_points = (leg.position.points_at(leg.mark) for leg in self.legs.values() if leg.position is not None)
        return round(self.realized + fsum(open_points), 9) >= BASKET_TARGET

    def process(self, at: datetime, bars: Mapping[str, Candle]) -> None:
        clock = at.astimezone(IST).time()
        for symbol, bar in bars.items():
            self.legs[symbol].mark = bar.open
        if self.stop_phase is None and clock < EXIT_AT and self.reached_basket_target():
            self.stop_at, self.stop_phase = at, "open"
        if clock >= EXIT_AT or self.stop_phase is not None:
            reason = "basket_target" if self.stop_phase is not None else "session_exit"
            for symbol, bar in bars.items():
                self.flatten(self.legs[symbol], at, bar.open, reason, "open")
            return

        # Existing targets that gap through fill at the observed open, before any new exposure.
        for symbol, bar in bars.items():
            leg = self.legs[symbol]
            if (position := leg.position) is not None:
                crossed = bar.open >= position.target if position.side > 0 else bar.open <= position.target
                if crossed:
                    self.flatten(leg, at, bar.open, "take_profit", "open")
            if leg.pending:
                self.flatten(leg, at, bar.open, "reversal", "open")
                leg.position = BasketPosition(symbol, leg.pending, at, bar.open)
                leg.has_entered = True
                leg.pending = leg.tp_side = 0
            if (position := leg.position) is not None:
                touched = bar.high >= position.target if position.side > 0 else bar.low <= position.target
                if touched:
                    self.flatten(leg, at, position.target, "take_profit", "intrabar")
            leg.mark = bar.close

        close_at = at + SECOND
        if self.reached_basket_target():
            self.stop_at, self.stop_phase = close_at, "close"
            return
        if not SIGNALS_FROM <= close_at.astimezone(IST).time() < EXIT_AT:
            return
        for symbol, bar in bars.items():
            leg = self.legs[symbol]
            confirmed = leg.confirmation.observe(at, bar.close, leg.ema.at(at), require_crossing=not leg.has_entered)
            current = leg.position.side if leg.position is not None else leg.tp_side
            if confirmed and confirmed != current:
                leg.pending = confirmed


def _validate(candle: Candle, *, minute: bool = False) -> None:
    at = candle.start
    if at.utcoffset() is None or at.microsecond or (minute and at.second):
        raise ValueError(f"Candle timestamps must be timezone-aware and aligned: {at!s}")
    if not all(isfinite(price) and price > 0 for price in (candle.open, candle.high, candle.low, candle.close)):
        raise ValueError(f"Invalid candle price at {at.isoformat()}")
    if candle.low > min(candle.open, candle.close) or candle.high < max(candle.open, candle.close):
        raise ValueError(f"Inconsistent candle OHLC at {at.isoformat()}")


def replay_ema_basket(
    day: date, seconds: Mapping[str, Iterable[Candle]], minutes: Mapping[str, Iterable[Candle]],
) -> BasketResult:
    """Replay two preselected contracts without filling missing seconds or missing session exits."""
    if len(seconds) != 2 or seconds.keys() != minutes.keys():
        raise ValueError("Supply one-second and one-minute candles for the same two option contracts")
    replay = _Replay(minutes)
    events: dict[datetime, dict[str, Candle]] = {}
    for symbol, bars in seconds.items():
        found = False
        for bar in bars:
            _validate(bar)
            at = bar.start.astimezone(IST)
            if at.date() != day or at.time() < ARM_AT:
                continue
            found = True
            batch = events.setdefault(at, {})
            if symbol in batch:
                raise ValueError(f"Duplicate one-second candle for {symbol} at {at.isoformat()}")
            batch[symbol] = bar
        if not found:
            raise ValueError(f"No one-second candles from {ARM_AT:%H:%M} IST for {symbol} on {day}")
        if not replay.legs[symbol].ema.ends:
            raise ValueError(f"No one-minute EMA history for {symbol}")
    for at, bars in sorted(events.items()):
        replay.process(at, bars)
    return BasketResult(
        tuple(replay.trades), tuple(leg.position for leg in replay.legs.values() if leg.position is not None),
        replay.stop_at, replay.stop_phase,
    )
