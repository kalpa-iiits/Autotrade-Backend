from collections import defaultdict
from datetime import date, datetime, time
from math import ceil, floor, isfinite

from app.brokers import OrderError
from app.brokers.base import OptionContract
from app.core.market import IST
from app.strategies.base import OPENING_EXECUTION_BROKERS, Strategy, Tick
from app.strategies.opening_option_pairs import NIFTY_SPOT, round_atm_strike

NIFTY_REFERENCE_BREAKOUT_LAUNCHER_KEY = "nifty-reference-breakout-launcher"
LEVEL_STEP = 50
ITM_POINTS = 200
LAUNCH_START = time(13, 30)
MARKET_CLOSE = time(15, 30)
OPENING_LAUNCH_DAY = "opening_launch_day"


def crossed_levels(previous: float, current: float) -> tuple[int, ...]:
    """List crossed levels in the order the index reached them."""
    if current > previous:
        first = (floor(previous / LEVEL_STEP) + 1) * LEVEL_STEP
        last = floor(current / LEVEL_STEP) * LEVEL_STEP
        return tuple(range(first, last + 1, LEVEL_STEP))
    first = (ceil(previous / LEVEL_STEP) - 1) * LEVEL_STEP
    last = ceil(current / LEVEL_STEP) * LEVEL_STEP
    return tuple(range(first, last - 1, -LEVEL_STEP))


def matching_pairs(
    chain: list[OptionContract], levels: tuple[int, ...], day: date,
) -> dict[int, tuple[OptionContract, OptionContract]]:
    expiry = min((contract.expiry for contract in chain if contract.expiry >= day), default=None)
    listed: dict[tuple[str, float], list[OptionContract]] = defaultdict(list)
    for contract in chain:
        if contract.expiry == expiry and contract.lot > 0:
            listed[contract.kind, contract.strike].append(contract)
    pairs = {}
    for level in levels:
        calls = listed.get(("CE", level - ITM_POINTS))
        puts = listed.get(("PE", level + ITM_POINTS))
        if calls and puts:
            pairs[level] = (min(calls, key=lambda c: c.symbol), min(puts, key=lambda c: c.symbol))
    return pairs


class NiftyReferenceBreakoutLauncher(Strategy):
    name = "nifty_reference_breakout_launcher"
    description = "Starts 200-point ITM NIFTY option breakouts from 1:30 p.m. IST, then follows 50-point index crossings."
    tags = ("NIFTY Options", "Live ticks")
    timeframes = ("1m",)
    default_timeframe = "1m"
    capital_sizing = False
    required_execution_brokers = OPENING_EXECUTION_BROKERS
    backtest_unavailable = "Backtest the individual option contracts in Reference Line Breakout."

    @classmethod
    def check_symbol(cls, symbol: str) -> None:
        if symbol != NIFTY_SPOT:
            raise ValueError(f"This strategy monitors {NIFTY_SPOT}")

    @classmethod
    def rules(cls, params: Strategy.Params) -> list[dict]:
        return [
            {"kind": "filter", "title": "Watch NIFTY 50", "conditions": [
                "Use the first live NIFTY price at or after 1:30 p.m. IST for the first pair.",
                "From the next tick through the regular session close, use every multiple of 50 crossed in either direction.",
            ]},
            {"kind": "entry_long", "title": "Start the option strategies", "conditions": [
                "Round the initial price or crossed level to the nearest 100, rounding halfway levels up.",
                "On the nearest expiry, select the call 200 points below that rounded level and the put 200 points above it.",
                "Use each option’s last traded price as its reference. Start each new Reference Line Breakout instance with one lot.",
                "Each launch creates separate instances with fresh option prices, including repeated selections of the same contract.",
            ]},
            {"kind": "risk", "title": "Manage the option instances", "conditions": [
                "Each option trades independently under its own Reference Line Breakout rules.",
                "Stopping the launcher leaves existing option instances running. Manage them in My Strategies.",
            ]},
        ]

    async def on_start(self) -> None:
        self._previous: Tick | None = None
        self._opening_day = self.ctx.strategy_state.get(OPENING_LAUNCH_DAY)

    async def on_tick(self, tick: Tick) -> None:
        at = tick.at.astimezone(IST)
        if (
            tick.symbol != self.ctx.symbol or not isfinite(tick.price) or tick.price <= 0
            or not LAUNCH_START <= at.time() < MARKET_CLOSE
        ):
            return
        previous = self._previous
        if previous is not None and tick.at < previous.at:
            return
        self._previous = tick
        day = at.date()
        opening = self._opening_day != day.isoformat()
        if opening:
            levels = (tick.price,)
        elif previous is not None and previous.at.astimezone(IST).date() == day:
            levels = crossed_levels(previous.price, tick.price)
        else:
            return
        rounded_levels = tuple(dict.fromkeys(round_atm_strike(level) for level in levels))
        if not rounded_levels:
            return
        try:
            pairs = matching_pairs(await self.ctx.option_contracts(), rounded_levels, day)
            if missing := [level for level in rounded_levels if level not in pairs]:
                self.ctx.log(f"No exact 200-point ITM pair on the nearest expiry for {missing}")
            if pairs:
                await self.ctx.launch_reference_breakouts(pairs, opening_day=day if opening else None)
        except OrderError as exc:
            self.ctx.log(f"Could not launch Reference Line Breakouts: {exc}")
        if opening:
            self._opening_day = day.isoformat()
            await self.ctx.save_strategy_state(self.ctx.strategy_state | {OPENING_LAUNCH_DAY: self._opening_day})
