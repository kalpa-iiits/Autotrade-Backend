"""Intraday breakout, ported from a TradingView breakout strategy.

From 10:30, at each candle close it arms a buy level at the high and a sell level at the low
of the last 5 candles (today's only). Whichever breaks first during the next candle
is traded and the other is dropped; levels live for one candle. The stop is wide and trails
behind the best price; there is no target. After a stop-out the next breakout is taken again,
up to the daily cap. Everything is squared off at 15:15.

All distances are fractions of the average daily range (high - low) of the previous 14 days,
so they widen and narrow with volatility.

Differences from the Pine version (which simulates resting stop orders on bar data):
  - Strategy Tester uses a Pine-compatible candle replay, including stops rounded to the
    instrument's tick size (down for longs, up for shorts). The differences below describe
    live/signal execution only.
  - Entries and exits are market orders sent when a tick reaches the level, so live fills
    include slippage. Breakout levels and trailing-stop updates use the broker's completed
    one-minute OHLC candles, matching Strategy Tester; stop hits are enforced on every tick.
  - The square-off is checked on every tick and on the runner's clock, so it still happens on
    time when no ticks arrive (feed dropped, quiet market).
  - Commission is not modelled (the broker charges the real one).
  - The daily cap counts entries requested, including ones a risk check blocks.
"""

import math
from collections import deque
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, model_validator

from app.brokers import OrderError
from app.brokers.base import Candle
from app.strategies.base import Bar, Strategy, Tick, before_market_open

IST = ZoneInfo("Asia/Kolkata")
HISTORY_RETRY = timedelta(seconds=60)  # wait before asking the broker for daily candles again
EXIT_RETRY = timedelta(seconds=5)  # don't repeat an exit request while it's being filled


class IntradayBreakout(Strategy):
    checkpoint_version = 1
    name = "intraday_breakout"
    description = (
        "Breakout of the last N candles' high/low, with a wide trailing stop scaled to "
        "the average daily range, intraday only (square-off at 15:15)."
    )
    timeframes = ("1m", "3m", "5m", "10m", "15m")
    tags = ("Intraday", "Breakout", "Long & short", "Trailing stop")

    @classmethod
    def rules(cls, p: "IntradayBreakout.Params") -> list[dict]:
        n, rng = p.lookback, f"avg daily range ({p.avg_days} days)"
        width = f"; skipped if that high-low range is wider than {p.max_width:g} × {rng}" if p.max_width else ""
        cap = f"At most {p.max_trades_per_day} entries a day" if p.max_trades_per_day else "No daily entry cap"
        return [
            {"kind": "filter", "title": "When it trades", "conditions": [
                f"New entries only between {p.entries_from:%H:%M} and {p.entries_until:%H:%M} IST",
                f"Levels are armed at each candle close from the last {n} of today's candles{width}",
                "Levels live for one candle; whichever side breaks first is traded and the other dropped",
                cap,
            ]},
            {"kind": "entry_long", "title": "Buy", "conditions": [
                f"Price trades above the highest high of the last {n} candles",
                "Position is flat",
            ]},
            {"kind": "entry_short", "title": "Sell short", "conditions": [
                f"Price trades below the lowest low of the last {n} candles",
                "Position is flat",
            ]},
            {"kind": "risk", "title": "Stop-loss", "conditions": [
                f"Initial stop {p.stop_k:g} × {rng} from the entry price",
                (f"Trails {p.trail_k:g} × {rng} behind the best completed-candle price; stop hits are checked on every tick"
                 if p.trail_k else "No trailing stop"),
                "No profit target",
            ]},
            {"kind": "exit", "title": "Exit", "conditions": [
                "Stop (initial or trailing) is hit",
                f"Everything is squared off at {p.square_off:%H:%M} IST: never holds overnight",
                "After a stop-out, the next breakout is taken again (up to the daily cap)",
            ]},
        ]

    class Params(BaseModel):
        lookback: int = Field(5, ge=2, description="Breakout lookback (candles)")
        max_width: float = Field(
            0.4, ge=0, description="Skip if the lookback range is wider than this x avg daily range (0 = off)")
        avg_days: int = Field(14, ge=2, description="Days in the average daily range")
        stop_k: float = Field(0.25, gt=0, description="Initial stop, x avg daily range")
        trail_k: float = Field(0.40, ge=0, description="Trailing stop, x avg daily range (0 = off)")
        max_trades_per_day: int = Field(8, ge=0, description="Max entries per day (0 = no limit)")
        entries_from: time = Field(time(10, 30), description="First entry (IST)")
        entries_until: time = Field(time(14, 45), description="Last entry (IST)")
        square_off: time = Field(time(15, 15), description="Close everything at (IST)")

        @model_validator(mode="after")
        def _times_in_order(self):
            if not (self.entries_from <= self.entries_until < self.square_off):
                raise ValueError("need entries_from <= entries_until < square_off")
            return self

    async def on_start(self) -> None:
        self.day: date | None = None
        self.day_range: float | None = None
        self._range_retry_at: datetime | None = None
        self._new_day(None)
        self._clear_trade()
        self._checkpoint_restored = self._restore_checkpoint()
        self._last_checkpoint = self._checkpoint() if self._checkpoint_restored else None
        if self.ctx.position != 0:
            direction = 1 if self.ctx.position > 0 else -1
            if not self._checkpoint_restored:
                raise RuntimeError(
                    "broker position exists but no compatible intraday checkpoint; "
                    "stop state cannot be recovered safely"
                )
            if self._direction != direction:
                raise RuntimeError(
                    f"intraday checkpoint direction {self._direction} does not match "
                    f"broker position direction {direction}"
                )

    def _checkpoint(self) -> dict:
        return {
            "version": self.checkpoint_version,
            "strategy": self.name,
            "bar_seconds": self.bar_seconds,
            "params": self.params.model_dump(mode="json"),
            "day": self.day.isoformat() if self.day else None,
            "day_range": self.day_range,
            "bars_today": [
                {
                    "symbol": bar.symbol, "start": bar.start.isoformat(), "seconds": bar.seconds,
                    "open": bar.open, "high": bar.high, "low": bar.low, "close": bar.close,
                    "ticks": bar.ticks,
                }
                for bar in self.bars_today
            ],
            "trades_today": self.trades_today,
            "levels": list(self.levels) if self.levels else None,
            "direction": self._direction,
            "stop": self.stop,
            "best": self.best,
            "trade_range": self.trade_range,
            "entry_price": self.entry_price,
            "entry_pending_close": self._entry_pending_close,
            "exit_sent_at": self._exit_sent_at.isoformat() if self._exit_sent_at else None,
        }

    def _restore_checkpoint(self) -> bool:
        state = getattr(self.ctx, "strategy_state", None)
        if not isinstance(state, dict) or not state:
            return False
        expected = {
            "version": self.checkpoint_version,
            "strategy": self.name,
            "bar_seconds": self.bar_seconds,
            "params": self.params.model_dump(mode="json"),
        }
        if any(state.get(key) != value for key, value in expected.items()):
            return False
        try:
            direction = int(state["direction"])
            if direction not in (-1, 0, 1):
                return False
            day = date.fromisoformat(state["day"]) if state.get("day") else None
            bars = deque((
                Bar(
                    row["symbol"], datetime.fromisoformat(row["start"]), int(row["seconds"]),
                    float(row["open"]), float(row["high"]), float(row["low"]),
                    float(row["close"]), int(row["ticks"]),
                )
                for row in state.get("bars_today", [])
            ), maxlen=self.params.lookback)
            levels = state.get("levels")
            if levels is not None and len(levels) != 3:
                return False
            exit_sent = (datetime.fromisoformat(state["exit_sent_at"])
                         if state.get("exit_sent_at") else None)
            self.day = day
            self.day_range = self._optional_float(state.get("day_range"))
            self.bars_today = bars
            self.trades_today = int(state.get("trades_today", 0))
            self.levels = tuple(float(value) for value in levels) if levels is not None else None
            self._direction = direction
            self.stop = self._optional_float(state.get("stop"))
            self.best = self._optional_float(state.get("best"))
            self.trade_range = self._optional_float(state.get("trade_range"))
            self.entry_price = self._optional_float(state.get("entry_price"))
            self._entry_pending_close = bool(state.get("entry_pending_close"))
            self._exit_sent_at = exit_sent
            self._range_retry_at = None
        except (KeyError, TypeError, ValueError):
            return False
        return True

    @staticmethod
    def _optional_float(value) -> float | None:
        return float(value) if value is not None else None

    async def _save_checkpoint(self) -> None:
        save = getattr(self.ctx, "save_strategy_state", None)
        if save is None:
            return
        checkpoint = self._checkpoint()
        if checkpoint == self._last_checkpoint:
            return
        await save(checkpoint)
        self._last_checkpoint = checkpoint

    def _new_day(self, day: date | None) -> None:
        self.day = day
        self.bars_today: deque[Bar] = deque(maxlen=self.params.lookback)
        self.trades_today = 0
        self.levels: tuple[float, float, float] | None = None  # (buy at, sell at, day range)
        self.day_range = None
        self._range_retry_at = None

    def _clear_trade(self) -> None:
        self.stop: float | None = None
        self.best: float | None = None
        self.trade_range: float | None = None
        self.entry_price: float | None = None
        self._entry_pending_close = False
        self._exit_sent_at: datetime | None = None
        self._direction = 0

    # ---------- events ----------

    async def on_tick(self, tick: Tick) -> None:
        if before_market_open(tick.at):
            return  # pre-open values: no entries, stops or overnight exits until 09:15
        now = tick.at.astimezone(IST)
        if now.date() != self.day:
            self._new_day(now.date())
            if self.ctx.position == 0:
                self._clear_trade()
            await self._save_checkpoint()
            if self.ctx.position != 0:
                await self._exit(now, "overnight intraday position found after restart/day change")
                return
        if bar := self._bars.add(tick):
            await self.on_bar(bar)
        await self._on_price(tick.price, now)

    async def on_clock(self, now: datetime) -> None:
        """Square off on time even if no tick comes after the square-off time."""
        now = now.astimezone(IST)
        if now.time() >= self.params.square_off:
            self.levels = None
            if self.ctx.position != 0:
                await self._exit(now, f"square-off at {self.params.square_off:%H:%M}")
            else:
                await self._save_checkpoint()

    async def on_backtest_candle(self, candle: Candle) -> None:
        """Replay one broker candle with TradingView's bar-close strategy semantics.

        Live trading deliberately reacts to real ticks. The tester, however, is compared with
        the Pine source: its stop orders rest for the following bar, fill at their stop price
        (or the open after a gap), and its trailing stop is recalculated only at bar close.
        ``Simulation`` detects this hook and uses it instead of the generic four-tick replay.
        """
        start = candle.start.astimezone(IST)
        if start.date() != self.day:
            self._new_day(start.date())
        await self._load_day_range(start)

        # TradingView's default broker-emulator path: whichever extreme is nearer the open is
        # visited first. Ties take the open -> low -> high -> close path.
        first, second = ((candle.high, candle.low)
                         if abs(candle.open - candle.high) < abs(candle.open - candle.low)
                         else (candle.low, candle.high))
        seconds = self.bar_seconds
        # TradingView labels every historical fill with the containing bar's start time. The
        # list order still models its assumed open/extreme/extreme/close path.
        points = [(start, candle.open), (start, first), (start, second), (start, candle.close)]
        entered = False
        previous: float | None = None
        for at, price in points:
            # A resting stop fills while the emulator travels toward this point. Do not
            # mark the still-open position at the later extreme: it was already closed at
            # the stop. This matters for TradingView-style mark-to-market drawdown.
            if self.ctx.position > 0 and self.stop is not None and price <= self.stop:
                fill = price if previous is None else self.stop
                self.ctx.mark(fill, at)
                await self.ctx.exit_at(fill, at, f"stop {self.stop:.2f} hit at {fill:.2f}")
                self.ctx.mark(price, at)
            elif self.ctx.position < 0 and self.stop is not None and price >= self.stop:
                fill = price if previous is None else self.stop
                self.ctx.mark(fill, at)
                await self.ctx.exit_at(fill, at, f"stop {self.stop:.2f} hit at {fill:.2f}")
                self.ctx.mark(price, at)
            else:
                self.ctx.mark(price, at)

            if self.ctx.position == 0 and self.levels is not None:
                buy_at, sell_at, rng = self.levels
                long_hit = price >= buy_at and (previous is None or previous < buy_at)
                short_hit = price <= sell_at and (previous is None or previous > sell_at)
                if long_hit or short_hit:
                    self.levels = None  # OCA: the other entry is cancelled
                    self.trades_today += 1
                    self.trade_range = rng
                    if long_hit:
                        fill = price if previous is None else buy_at
                        self.stop = self._tick_stop(buy_at - self.params.stop_k * rng, long=True)
                        self.best = fill
                        await self.ctx.buy_at(fill, at, f"broke above {buy_at:.2f}; stop {self.stop:.2f}")
                    else:
                        fill = price if previous is None else sell_at
                        self.stop = self._tick_stop(sell_at + self.params.stop_k * rng, long=False)
                        self.best = fill
                        await self.ctx.sell_at(fill, at, f"broke below {sell_at:.2f}; stop {self.stop:.2f}")
                    entered = self.ctx.position != 0
                    self.ctx.mark(price, at)  # include the rest of this path leg in excursion
            previous = price

        self.bars_today.append(Bar(
            self.ctx.symbol, candle.start, seconds, candle.open, candle.high, candle.low, candle.close, 4))
        end = start + timedelta(seconds=seconds)
        p = self.params
        square_off = end.time() >= p.square_off

        if self.ctx.position != 0:
            long = self.ctx.position > 0
            if square_off:
                await self.ctx.exit_at(candle.close, end, f"square-off at {p.square_off:%H:%M}", observed=True)
                self._clear_trade()
                self.levels = None
                return
            if entered:
                # On its first calculation after the fill Pine replaces the pre-placed stop
                # (which was based on the breakout level) with one based on the actual fill.
                entry = self.ctx.average_entry_price
                stop = entry - p.stop_k * self.trade_range if long else entry + p.stop_k * self.trade_range
                self.stop = self._tick_stop(stop, long)
                self.best = candle.high if long else candle.low
            else:
                self.best = max(self.best, candle.high) if long else min(self.best, candle.low)
            if p.trail_k > 0:
                trail = self.best - p.trail_k * self.trade_range if long else self.best + p.trail_k * self.trade_range
                trail = self._tick_stop(trail, long)
                self.stop = max(self.stop, trail) if long else min(self.stop, trail)
            return

        # Flat at the close: Pine may arm a fresh pair even after a stop-out in this candle.
        self._clear_trade()
        self.levels = None
        if self.day_range is None or len(self.bars_today) < p.lookback or square_off:
            return
        if not (p.entries_from <= end.time() <= p.entries_until):
            return
        if p.max_trades_per_day and self.trades_today >= p.max_trades_per_day:
            return
        high = max(b.high for b in self.bars_today)
        low = min(b.low for b in self.bars_today)
        if p.max_width and high - low > p.max_width * self.day_range:
            return
        self.levels = (high, low, self.day_range)

    def _tick_stop(self, price: float, long: bool) -> float:
        """A stop on the instrument's tick grid, rounded against the position (down for a long,
        up for a short) like TradingView's broker emulator. Unchanged when the tick is unknown."""
        tick = self.ctx.tick_size
        if not tick:
            return price
        steps = price / tick
        steps = math.floor(steps + 1e-9) if long else math.ceil(steps - 1e-9)
        return round(steps * tick, 10)

    async def on_bar(self, bar: Bar) -> None:
        """A candle closed: use the broker's completed minute candles, like the backtest.

        Streaming index ticks can omit an intraminute high or low.  Building the breakout
        range from them made the live width filter and levels differ from the tester, which
        uses the broker's historical OHLC candles.  Fetch the just-completed candles here so
        both paths make decisions from the same bars.  Orders and stop hits still react to
        live prices.
        """
        try:
            await self._on_live_bar(bar)
        finally:
            await self._save_checkpoint()

    async def _on_live_bar(self, bar: Bar) -> None:
        """Live completed-bar calculation; ``on_bar`` durably records any state change."""
        closed_at = (bar.start + timedelta(seconds=bar.seconds)).astimezone(IST)
        if bar.start.astimezone(IST).date() != self.day:
            return  # yesterday's last candle; the lookback only uses today's
        await self._load_day_range(closed_at)

        p = self.params
        self.levels = None
        if self.day_range is None:
            return

        t = closed_at.time()
        in_entry_window = p.entries_from <= t <= p.entries_until and t < p.square_off
        if self.ctx.position == 0 and not in_entry_window:
            return

        history_bars = await self._completed_history_bars(
            closed_at, 1 if self.ctx.position != 0 else p.lookback)
        if history_bars is None:
            return

        if self.ctx.position != 0:
            completed = history_bars[-1]
            self.bars_today.append(completed)
            long = self.ctx.position > 0
            if self._entry_pending_close:
                self.stop = (self.entry_price - p.stop_k * self.trade_range if long
                             else self.entry_price + p.stop_k * self.trade_range)
                self.best = completed.high if long else completed.low
                self._entry_pending_close = False
            elif self.best is None or self.trade_range is None or self.stop is None:
                # A position restored after a server restart has no in-memory stop state.
                self.trade_range = self.day_range
                self.best = completed.high if long else completed.low
                self.stop = (completed.close - p.stop_k * self.trade_range if long
                             else completed.close + p.stop_k * self.trade_range)
            else:
                self.best = max(self.best, completed.high) if long else min(self.best, completed.low)
            if p.trail_k > 0:
                trail = (self.best - p.trail_k * self.trade_range if long
                         else self.best + p.trail_k * self.trade_range)
                self.stop = max(self.stop, trail) if long else min(self.stop, trail)
            return

        self.bars_today.clear()
        self.bars_today.extend(history_bars)
        if p.max_trades_per_day and self.trades_today >= p.max_trades_per_day:
            return
        high = max(b.high for b in self.bars_today)
        low = min(b.low for b in self.bars_today)
        if p.max_width and high - low > p.max_width * self.day_range:
            return
        self.levels = (high, low, self.day_range)

    async def _completed_history_bars(self, closed_at: datetime, count: int) -> list[Bar] | None:
        """Return the latest complete strategy bars reconstructed from broker 1-minute OHLC.

        Missing or not-yet-published minutes make the bar unusable; skipping that setup is
        safer than silently falling back to the incomplete streaming-tick bar.
        """
        try:
            candles = await self.ctx.history("1", days=1)
        except OrderError as e:
            self.ctx.log(f"no intraday candle history yet ({e}); skipping this candle")
            return None

        day = closed_at.date()
        latest_bucket = int(closed_at.timestamp()) // self.bar_seconds - 1
        first_bucket = latest_bucket - count + 1
        grouped: dict[int, list[Candle]] = {}
        for candle in candles:
            start = candle.start.astimezone(IST)
            if start.date() != day or start >= closed_at:
                continue
            bucket = int(candle.start.timestamp()) // self.bar_seconds
            if first_bucket <= bucket <= latest_bucket:
                grouped.setdefault(bucket, []).append(candle)

        expected_minutes = self.bar_seconds // 60
        out: list[Bar] = []
        for bucket in range(first_bucket, latest_bucket + 1):
            rows = sorted(grouped.get(bucket, []), key=lambda c: c.start)
            if len(rows) != expected_minutes:
                self.ctx.log(
                    f"only {len(rows)}/{expected_minutes} minute candles for the bar ending "
                    f"{datetime.fromtimestamp((bucket + 1) * self.bar_seconds, tz=IST):%H:%M}; skipping")
                return None
            out.append(Bar(
                self.ctx.symbol,
                datetime.fromtimestamp(bucket * self.bar_seconds, tz=rows[0].start.tzinfo),
                self.bar_seconds,
                rows[0].open,
                max(c.high for c in rows),
                min(c.low for c in rows),
                rows[-1].close,
                len(rows) * 4,
            ))
        return out

    # ---------- trading ----------

    async def _on_price(self, price: float, now: datetime) -> None:
        if self.ctx.position == 0:
            if getattr(self.ctx, "order_pending", False):
                return  # entry/exit transition is reconciled by its broker order
            self._exit_sent_at = None
            if self.stop is not None:
                self._clear_trade()
                await self._save_checkpoint()
            if now.time() >= self.params.square_off:
                self.levels = None
            elif self.levels is not None:
                await self._maybe_enter(price)
            return
        await self._manage(price, now)

    async def _maybe_enter(self, price: float) -> None:
        buy_at, sell_at, rng = self.levels
        if sell_at < price < buy_at:
            return
        self.levels = None  # one breakout per candle; the other side is cancelled
        self.trades_today += 1
        self.trade_range, self.best = rng, price
        self.entry_price = price
        self._entry_pending_close = True
        if price >= buy_at:
            self._direction = 1
            self.stop = buy_at - self.params.stop_k * rng
            await self._save_checkpoint()
            await self.ctx.buy(reason=f"broke above {buy_at:.2f}; stop {self.stop:.2f}")
        else:
            self._direction = -1
            self.stop = sell_at + self.params.stop_k * rng
            await self._save_checkpoint()
            await self.ctx.sell(reason=f"broke below {sell_at:.2f}; stop {self.stop:.2f}")

    async def _manage(self, price: float, now: datetime) -> None:
        p = self.params
        long = self.ctx.position > 0
        if now.time() >= p.square_off:
            await self._exit(now, f"square-off at {p.square_off:%H:%M}")
            return

        if self.stop is None:
            # Position we didn't open in this run (e.g. after a restart): protect it from here.
            rng = self.day_range
            if rng is None:
                return
            self.trade_range, self.best = rng, price
            self.stop = price - p.stop_k * rng if long else price + p.stop_k * rng
            self._direction = 1 if long else -1
            await self._save_checkpoint()

        if (long and price <= self.stop) or (not long and price >= self.stop):
            await self._exit(now, f"stop {self.stop:.2f} hit at {price:.2f}")

    async def _exit(self, now: datetime, reason: str) -> None:
        if self._exit_sent_at and now - self._exit_sent_at < EXIT_RETRY:
            return  # already asked; waiting for the fill
        self._exit_sent_at = now
        self.levels = None
        await self._save_checkpoint()
        await self.ctx.exit(reason=reason)

    # ---------- volatility ----------

    async def _load_day_range(self, now: datetime) -> None:
        """Average (high - low) of the previous `avg_days` completed daily candles."""
        if self.day_range is not None or (self._range_retry_at and now < self._range_retry_at):
            return
        try:
            candles = await self.ctx.history("D", days=self.params.avg_days * 2 + 10)
        except OrderError as e:
            self._range_retry_at = now + HISTORY_RETRY
            self.ctx.log(f"no daily history yet ({e}); retrying")
            return
        previous = [c for c in candles if c.start.astimezone(IST).date() < now.date()]
        if len(previous) < self.params.avg_days:
            self._range_retry_at = now + HISTORY_RETRY
            self.ctx.log(f"only {len(previous)} daily candles; need {self.params.avg_days}")
            return
        last = previous[-self.params.avg_days:]
        self.day_range = sum(c.high - c.low for c in last) / len(last)
        self.ctx.log(f"average daily range over {len(last)} days: {self.day_range:.2f}")
        await self._save_checkpoint()
