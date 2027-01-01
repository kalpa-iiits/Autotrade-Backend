from datetime import datetime, time, timedelta
from math import isfinite

from app.brokers import OrderError
from app.brokers.base import Candle
from app.core.db import utcnow
from app.core.market import IST
from app.orders.schemas import Side
from app.strategies.backtest import ASSUMPTIONS, BacktestContext, _ticks
from app.strategies.base import MARKET_OPEN, Bar, Strategy, Tick
from app.strategies.instruments import ARROW_FUTURE, OPTION_SYMBOL
from app.strategies.nifty_option_replay import replay_minute_option_pair
from app.strategies.opening_option_pairs import NIFTY_SPOT

EMA_PERIOD = 5
ENTRY_POINTS = 2.0
TARGET_POINTS = 100.0
STOP_POINTS = 20.0
STOP_REASON = f"{STOP_POINTS:g}-point stop-loss"
SQUARE_OFF = time(15, 15)
SESSION_CLOSE = time(15, 30)
SQUARE_OFF_REASON = f"{SQUARE_OFF:%H:%M} IST square-off"
EXIT_RETRY = timedelta(seconds=5)
PAPER_DISPATCH_TARGET_MS = 1.0
REPLAY_ASSUMPTIONS = (
    f"Buy fills use EMA({EMA_PERIOD}) − {ENTRY_POINTS:g} on an intrabar touch, or the candle open if it is lower. "
    f"Take-profit fills use EMA({EMA_PERIOD}) + {TARGET_POINTS:g}. "
    "The EMA uses completed one-minute closes.",
    f"The stop-loss is {STOP_POINTS:g} points below the entry fill. A gap below the stop fills at the lower open. "
    "Stop fills include one adverse tick when available.",
    "Five-second candles where available, or one-minute candles otherwise, approximate the order of level touches.",
    f"Open positions exit at the first available opening price at or after {SQUARE_OFF:%H:%M} IST, "
    "or the last available close if that session's data ends early. No new entries after the cutoff.",
)


class Ema5(Strategy):
    name = "ema5"
    description = (
        f"Buy {ENTRY_POINTS:g} points below the one-minute EMA({EMA_PERIOD}) after the first downward crossover. "
        f"Take profit {TARGET_POINTS:g} points above the current EMA({EMA_PERIOD})."
    )
    tags = ("Long only", "Moving averages")
    timeframes = ("1m",)
    default_timeframe = "1m"
    default_instrument_lot = True
    primary_symbol_only = True
    track_primary_entry_fill = True
    clock_interval = 1.0
    backtest_note = " ".join(REPLAY_ASSUMPTIONS)
    backtest_option_symbol = NIFTY_SPOT
    backtest_option_note = (
        "Auto selects the upcoming NIFTY expiry separately for each session. You can also choose a fixed expiry. "
        "The tester picks a CE and PE 200 points ITM from rounded ATM at the 09:20 NIFTY open "
        "and runs 5 EMA independently on each option premium."
    )
    replay_backtest_weekly_options = staticmethod(replay_minute_option_pair)

    @classmethod
    def backtest_assumptions(cls, params: Strategy.Params) -> tuple[str, ...]:
        return (*REPLAY_ASSUMPTIONS, *ASSUMPTIONS[1:])

    @classmethod
    def uses_instrument_lot(cls, symbol: str) -> bool:
        return bool(
            OPTION_SYMBOL.search(symbol)
            or symbol.endswith("FUT")
            or ARROW_FUTURE.fullmatch(symbol)
        )

    @classmethod
    def rules(cls, params: Strategy.Params) -> list[dict]:
        return [
            {
                "kind": "filter",
                "title": f"EMA({EMA_PERIOD})",
                "conditions": [
                    f"Use completed one-minute closes of the selected instrument. Warm up with at least {EMA_PERIOD} closes.",
                    "When starting flat, wait for live price to cross from at or above the EMA to below it.",
                ],
            },
            {
                "kind": "entry_long",
                "title": "Buy",
                "conditions": [
                    f"Once armed and flat, submit a buy on the first tick at least {ENTRY_POINTS:g} points below the EMA, "
                    "including the opening tick.",
                    "After taking profit, the same entry level applies without another crossover.",
                ],
            },
            {
                "kind": "exit",
                "title": "Take profit",
                "conditions": [
                    f"Submit a sell to close when price reaches {TARGET_POINTS:g} points above the EMA({EMA_PERIOD}) "
                    "calculated from completed one-minute candles.",
                ],
            },
            {
                "kind": "exit",
                "title": "Stop-loss",
                "conditions": [
                    f"Sell when price reaches {STOP_POINTS:g} points below the average entry fill or lower.",
                ],
            },
            {
                "kind": "exit",
                "title": "Daily square-off",
                "conditions": [
                    f"Close any open position at {SQUARE_OFF:%H:%M} IST and stop entering for the day.",
                ],
            },
        ]

    async def on_start(self) -> None:
        self._ema: float | None = None
        self._closes = 0
        self._previous_price: float | None = None
        self._last_tick: datetime | None = None
        self._last_replay_candle: Candle | None = None
        self._exit_retry_at: datetime | None = None
        self._stop_triggered = False
        self._armed = self.ctx.position > 0
        self._backtest = isinstance(self.ctx, BacktestContext)
        if self._backtest:
            return

        cutoff = utcnow().replace(second=0, microsecond=0)
        try:
            candles = await self.ctx.history("1", days=7)
        except OrderError as error:
            self.ctx.log(
                f"EMA history unavailable, warming up from live candles: {error}"
            )
        else:
            closes = {
                candle.start: candle.close
                for candle in candles
                if candle.start < cutoff
            }
            for _, close in sorted(closes.items()):
                self._add_close(close)

    def _add_close(self, close: float) -> None:
        if isfinite(close) and close > 0:
            self._ema = (
                close
                if self._ema is None
                else self._ema + (close - self._ema) * (2 / (EMA_PERIOD + 1))
            )
            self._closes += 1

    async def on_bar(self, bar: Bar) -> None:
        self._add_close(bar.close)

    async def _replay_square_off(self, price: float, at: datetime) -> None:
        if self.ctx.position:
            self.ctx.mark(price, at)
            await self.ctx.exit_at(price, at, SQUARE_OFF_REASON, observed=True)

    async def on_backtest_candle(self, candle: Candle) -> None:
        now = candle.start.astimezone(IST)
        previous = self._last_replay_candle
        if previous is not None and previous.start.astimezone(IST).date() < now.date():
            # A missing end-of-session window must never carry exposure into the next day.
            await self._replay_square_off(
                previous.close, previous.start + timedelta(seconds=59)
            )
        self._last_replay_candle = candle
        if now.time() >= SQUARE_OFF:
            await self._replay_square_off(candle.open, candle.start)
            self._add_close(candle.close)
            if self._closes >= EMA_PERIOD:
                self._previous_price = candle.close
            return

        execution = self.ctx.execution_candles(candle)
        for bar in execution or (candle,):
            for at, price in _ticks(bar, 5 if execution else 60):
                await self.on_tick(
                    Tick(self.ctx.symbol, price, at), opening=at == bar.start
                )
                self.ctx.mark(price, at)
        self._add_close(candle.close)

    async def on_clock(self, now: datetime) -> None:
        now = now.astimezone(IST)
        square_off = now.time() >= SQUARE_OFF
        if square_off and (self._last_tick is None or now > self._last_tick):
            self._last_tick = now
        if not MARKET_OPEN <= now.time() < SESSION_CLOSE:
            return
        if not (self.ctx.position or self.ctx.order_pending):
            self._stop_triggered = False
            self._exit_retry_at = None
            return
        if not (square_off or self._stop_triggered):
            return
        if self._exit_retry_at is not None and now < self._exit_retry_at:
            return
        self._exit_retry_at = now + EXIT_RETRY
        reason = SQUARE_OFF_REASON if square_off else STOP_REASON

        if self.ctx.order_pending:
            await self.ctx.cancel_symbol_entry(self.ctx.symbol, reason)
        if self.ctx.position and not self.ctx.order_pending:
            await self._close_live(reason)

    async def _close_live(self, reason: str) -> None:
        if self.ctx.broker_name == "paper" and self.ctx.position > 0:
            await self.ctx.submit_paper_tick(
                Side.SELL, reason, target_ms=PAPER_DISPATCH_TARGET_MS
            )
        else:
            await self.ctx.close_position(
                self.ctx.symbol, self.ctx.position, reason, product=None
            )

    async def _replay_stop(self, tick: Tick, opening: bool) -> bool:
        entry = self.ctx.average_entry_price
        if entry is None or round(entry - tick.price, 9) < STOP_POINTS:
            return False
        stop = entry - STOP_POINTS
        fill = min(tick.price, stop) if opening else stop
        self.ctx.mark(fill, tick.at)
        await self.ctx.exit_at(fill, tick.at, STOP_REASON, observed=True)
        return True

    async def on_tick(self, tick: Tick, *, opening: bool = False) -> None:
        if (
            tick.symbol != self.ctx.symbol
            or not isfinite(tick.price)
            or tick.price <= 0
        ):
            return
        if self._last_tick is not None and tick.at < self._last_tick:
            return
        self._last_tick = tick.at
        if not self._backtest:
            # Only the close is needed, so ticks from the first partial minute are usable.
            await super().on_tick(tick)

        ema = self._ema
        previous = self._previous_price
        ema_ready = ema is not None and self._closes >= EMA_PERIOD
        self._previous_price = tick.price if ema_ready else None
        now = tick.at.astimezone(IST)
        if not self._backtest and now.time() >= SQUARE_OFF:
            await self.on_clock(now)
            return

        position = self.ctx.position
        if position > 0:
            self._armed = True
        elif ema_ready and previous is not None and previous >= ema > tick.price:
            self._armed = True

        if self._backtest:
            if position > 0 and await self._replay_stop(tick, opening):
                return
        else:
            entry_fill = self.ctx.symbol_entry_fill(self.ctx.symbol) if position > 0 else None
            if entry_fill is not None and round(entry_fill[0] - tick.price, 9) >= STOP_POINTS:
                self._stop_triggered = True
            if not position and not self.ctx.order_pending:
                self._stop_triggered = False
                self._exit_retry_at = None
            if self._stop_triggered:
                await self.on_clock(now)
                return
            if self.ctx.order_pending:
                return
        if position > 0 and ema_ready and round(tick.price - ema, 9) >= TARGET_POINTS:
            reason = f"Take profit at EMA({EMA_PERIOD}) + {TARGET_POINTS:g} points"
            if self._backtest:
                target = ema + TARGET_POINTS
                self.ctx.mark(target, tick.at)
                await self.ctx.exit_at(
                    target, tick.at, reason, observed=True, limit=True
                )
            else:
                await self._close_live(reason)
        elif (
            position == 0
            and self._armed
            and ema_ready
            and round(ema - tick.price, 9) >= ENTRY_POINTS
        ):
            if self._backtest or self.ctx.entry_orders_available:
                reason = f"Live price at least {ENTRY_POINTS:g} points below EMA({EMA_PERIOD})"
                if self._backtest:
                    entry = ema - ENTRY_POINTS
                    reason = (
                        f"Buy at or below EMA({EMA_PERIOD}) − {ENTRY_POINTS:g} points"
                    )
                    fill = min(entry, tick.price) if opening else entry
                    await self.ctx.buy_at(
                        fill, tick.at, reason, observed=True, limit=True
                    )
                    await self._replay_stop(tick, opening)
                elif self.ctx.broker_name == "paper":
                    await self.ctx.submit_paper_tick(
                        Side.BUY, reason, target_ms=PAPER_DISPATCH_TARGET_MS
                    )
                else:
                    await self.ctx.buy(
                        reason=reason,
                        submit_before=datetime.combine(now.date(), SQUARE_OFF, IST),
                    )
