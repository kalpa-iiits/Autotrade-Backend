"""The 13L NIFTY signal executed as a weekly synthetic future.

The index remains the only signal and stop source.  A long signal buys the ATM call and sells
the same-strike ATM put; a short signal buys the ATM put and sells the same-strike ATM call.
The pair is replaced only on a direction change or weekly-expiry rollover.
"""

import asyncio
from copy import deepcopy
from dataclasses import replace
from datetime import date, datetime, timedelta
from math import isfinite

from app.brokers.base import OptionContract
from app.strategies.instruments import option_side
from app.strategies.base import OptionEntryLimits
from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import (
    EXPIRY_EXIT_TIME,
    HEDGE_RETRY_DISTANCES,
    MIN_HEDGE_POINTS,
    NiftyTrailingReversalOptimizedITMOptionSeller,
    ShortWeeklyOptionLegs,
)
from app.strategies.builtin.nifty_trailing_reversal_optimized import (
    IST,
    NiftyTrailingReversalOptimized,
)


# NSE F&O circular NSE/FAOP/71777, dated 12 December 2025. Broker masters normally publish
# the exchange-adjusted expiry already; this calendar is an additional guard when they retain the
# nominal Tuesday date. Extend it when NSE publishes the next annual derivatives calendar.
NSE_FO_HOLIDAYS = frozenset({
    date(2026, 1, 26), date(2026, 3, 3), date(2026, 3, 26), date(2026, 3, 31),
    date(2026, 4, 3), date(2026, 4, 14), date(2026, 5, 1), date(2026, 5, 28),
    date(2026, 6, 26), date(2026, 9, 14), date(2026, 10, 2), date(2026, 10, 20),
    date(2026, 11, 10), date(2026, 11, 24), date(2026, 12, 25),
})


def _previous_nse_session(day: date) -> date:
    candidate = day
    while candidate.weekday() >= 5 or candidate in NSE_FO_HOLIDAYS:
        candidate -= timedelta(days=1)
    return candidate


def _hundred_strike(strike: float) -> bool:
    return abs(strike / 100 - round(strike / 100)) < 1e-9


class StrictHundredStrikeWeeklyOptionLegs(ShortWeeklyOptionLegs):
    """Select the nearest listed 100-point strike; never use a non-100 fallback."""

    same_session_expiry_roll = True
    require_fresh_hedge_quote = True
    reset_01 = 700.0
    reset_23_low = 700.0
    reset_23_high = 700.0
    reset_47_low = 700.0
    reset_47_high = 700.0
    # A Tuesday holiday moves the expiry exit to Monday. Rolling that session into the following
    # Tuesday is eight calendar days, while an ordinary Tuesday-to-Tuesday roll is seven.
    max_reset_dte = 8
    default_hedge_points = 800.0
    # Prefer the original deeper exposure, but step toward ATM whenever its live price is not
    # economically executable. All candidates are checked before any order is submitted.
    entry_itm_candidates = (1_000.0, 900.0, 800.0)
    validate_entry_prices = True
    max_quote_age_seconds = 2.0

    def _restore(self, strategy_state: dict | None = None) -> None:
        super()._restore(strategy_state)
        # Migrate a live checkpoint frozen under the former DTE/IV grid so an already-open leg
        # also follows the new flat ₹700 reset rule after restart.
        if self.frozen is not None and self.frozen.reset_level != self.reset_01:
            self.frozen = replace(self.frozen, reset_level=self.reset_01)

    async def _select(self, kind, now, earliest_expiry=None, exact_expiry=None):
        spot = self._ctx.last_price
        if not spot:
            return None
        contracts = [
            contract for contract in await self._contracts()
            if contract.kind == kind
            and _hundred_strike(contract.strike)
            and self._expiry_entry_eligible(contract.expiry, now)
        ]
        if exact_expiry is not None:
            contracts = [contract for contract in contracts if contract.expiry == exact_expiry]
        start = earliest_expiry or now.astimezone(IST).date()
        expiries = sorted({contract.expiry for contract in contracts if contract.expiry >= start})
        if not expiries:
            return None
        chain = [contract for contract in contracts if contract.expiry == expiries[0]]

        for depth in self.entry_itm_candidates:
            target = spot - depth if kind == "CE" else spot + depth
            deeper = 1 if kind == "CE" else -1
            contract = min(
                chain,
                key=lambda candidate: (
                    abs(candidate.strike - target), deeper * candidate.strike,
                ),
            )
            quote = await self._quote(contract.symbol, "SELL", now)
            if quote is None:
                self._ctx.log(
                    f"entry candidate {depth:g}-ITM {contract.symbol} skipped: "
                    "sell quote unavailable or stale"
                )
                continue
            _, problem = self._entry_price_guard(contract, quote, "SELL")
            if problem:
                self._ctx.log(
                    f"entry candidate {depth:g}-ITM {contract.symbol} skipped: {problem}"
                )
                continue
            self._ctx.log(
                f"entry candidate selected: {depth:g}-ITM {contract.symbol} at bid "
                f"{quote.price:g}"
            )
            return contract
        return None

    async def _select_hedge(self, kind, expiry):
        contract = await super()._select_hedge(kind, expiry)
        return contract if contract is not None and _hundred_strike(contract.strike) else None

    def _session_open(self, now):
        return (
            super()._session_open(now)
            and now.astimezone(IST).date() not in NSE_FO_HOLIDAYS
        )

    def _expiry_exit_day(self, expiry):
        return _previous_nse_session(expiry)


class SyntheticWeeklyOptionLegs(ShortWeeklyOptionLegs):
    """Execute the signal with a same-expiry, same-strike ATM CE/PE pair."""

    state_key = "synthetic_weekly_option_legs"
    same_session_expiry_roll = True
    max_quote_age_seconds = 2.0
    default_hedge_points = 800.0
    # A failed three-leg validation performs several synchronous broker depth requests.  Do not
    # repeat that work for every index tick: FYERS can publish multiple ticks per second, which
    # otherwise makes the strategy worker slower than its input queue.  Direction changes clear
    # this gate, so protective stops and reversals are never delayed by an earlier quote failure.
    transition_retry_seconds = 5.0
    contract_refresh_retry_seconds = 60.0
    recovery_version = 1
    entry_roles = frozenset({"open_hedge", "open_atm_long", "open_atm_short"})

    def __init__(self, ctx, _legacy_itm_points: float = 0, *,
                 strategy_state: dict | None = None) -> None:
        # Keep the constructor compatible with the parent strategy while intentionally ignoring
        # the former ITM-distance parameter. Synthetic selection is always ATM.
        initial = (
            deepcopy(strategy_state)
            if isinstance(strategy_state, dict)
            else deepcopy(getattr(ctx, "strategy_state", {}))
        )
        self._latest_state: dict = initial
        self._last_persisted_state: dict | None = None
        self._checkpoint_pending: dict | None = None
        self._checkpoint_task: asyncio.Task | None = None
        self._checkpoint_stopping = False
        self._checkpoint_dispatch_gate = asyncio.Event()
        self._checkpoint_dispatch_gate.set()
        self._submission_intent: dict | None = None
        self._transition_stop: float | None = None
        self._desired_preselected: set[str] = set()
        self._preselected: set[str] = set()
        self._preselection_task: asyncio.Task | None = None
        self._contract_warm_task: asyncio.Task | None = None
        self._contracts_loaded_on: date | None = None
        self._contract_refresh_after: datetime | None = None
        super().__init__(ctx, 0, strategy_state=initial)
        self.active_strike: float | None = None
        self.active_expiry: date | None = None
        self.pair_ce: OptionContract | None = None
        self.pair_pe: OptionContract | None = None
        self.pair_hedge: OptionContract | None = None
        self.obsolete_hedge_symbol: str | None = None
        self.replace_pair = False
        self._restored_pair_symbols: dict[str, str] = {}
        self._transition_retry_after: datetime | None = None
        self._restore_synthetic(initial)

    @property
    def strategy_state(self) -> dict:
        """Newest merged signal/leg state, including checkpoints still queued for storage."""
        return deepcopy(self._latest_state)

    async def save_strategy_state(self, state: dict) -> None:
        merged = deepcopy(state)
        merged[self.state_key] = self._leg_state()
        reversing_live_position = bool(
            self._option_positions()
            and state.get("direction") in (-1, 1)
            and self.desired_direction in (-1, 1)
            and state.get("direction") != self.desired_direction
        )
        self._stage_checkpoint(merged, hold_for_dispatch=reversing_live_position)
        if not reversing_live_position:
            self._start_checkpoint_writer()

    async def _save_leg_state(self) -> None:
        merged = deepcopy(self._latest_state)
        merged[self.state_key] = self._leg_state()
        self._queue_checkpoint(merged)

    async def _stage_leg_state(self) -> None:
        merged = deepcopy(self._latest_state)
        merged[self.state_key] = self._leg_state()
        self._stage_checkpoint(merged, hold_for_dispatch=True)

    def _stage_checkpoint(self, state: dict, *, hold_for_dispatch: bool = False) -> None:
        frozen = deepcopy(state)
        self._latest_state = frozen
        if self._checkpoint_stopping:
            return
        if hold_for_dispatch:
            self._checkpoint_dispatch_gate.clear()
        self._checkpoint_pending = frozen

    def _queue_checkpoint(self, state: dict) -> None:
        """Coalesce signal and leg checkpoints without putting PostgreSQL on the order path."""
        self._stage_checkpoint(state)
        self._start_checkpoint_writer()

    def _start_checkpoint_writer(self) -> None:
        if self._checkpoint_stopping or self._checkpoint_pending is None:
            return
        if self._checkpoint_task is not None and not self._checkpoint_task.done():
            return

        async def writer() -> None:
            attempt = 0
            while not self._checkpoint_stopping and self._checkpoint_pending is not None:
                await self._checkpoint_dispatch_gate.wait()
                current = self._checkpoint_pending
                if current == self._last_persisted_state:
                    if self._checkpoint_pending == current:
                        self._checkpoint_pending = None
                    continue
                try:
                    await self._ctx.save_strategy_state(deepcopy(current))
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    attempt += 1
                    if attempt in {1, 20, 60} or attempt % 120 == 0:
                        self._ctx.log(
                            f"13L checkpoint persistence delayed ({type(error).__name__}); "
                            "risk management remains active"
                        )
                    await asyncio.sleep(min(0.05 * 2 ** min(attempt - 1, 6), 5.0))
                    continue
                attempt = 0
                self._last_persisted_state = current
                if self._checkpoint_pending == current:
                    self._checkpoint_pending = None

        self._checkpoint_task = asyncio.create_task(
            writer(), name="nifty-13l-checkpoint",
        )

    def _release_checkpoint_after_dispatch(self) -> None:
        self._checkpoint_dispatch_gate.set()
        self._start_checkpoint_writer()

    async def stop_checkpoint_writer(self) -> None:
        self._checkpoint_dispatch_gate.set()
        self._start_checkpoint_writer()
        task, self._checkpoint_task = self._checkpoint_task, None
        preselection, self._preselection_task = self._preselection_task, None
        contract_warm, self._contract_warm_task = self._contract_warm_task, None
        if preselection is not None and not preselection.done():
            preselection.cancel()
            await asyncio.gather(preselection, return_exceptions=True)
        if contract_warm is not None and not contract_warm.done():
            contract_warm.cancel()
            await asyncio.gather(contract_warm, return_exceptions=True)
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.5)
            except asyncio.TimeoutError:
                self._checkpoint_stopping = True
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._checkpoint_stopping = True

    async def load_contracts(self) -> None:
        await super()._contracts()
        self._contracts_loaded_on = datetime.now(IST).date()
        if self._ctx.last_price:
            self.schedule_preselection(float(self._ctx.last_price))

    async def _contracts(self) -> list[OptionContract]:
        if self.contracts_by_symbol:
            if self._contracts_loaded_on != datetime.now(IST).date():
                self.schedule_contract_warm()
            return list(self.contracts_by_symbol.values())
        await self.load_contracts()
        return list(self.contracts_by_symbol.values())

    def schedule_contract_warm(self, *, exhausted: bool = False) -> None:
        """Refresh the contract catalogue off the signal path, at most once at a time."""
        if self._checkpoint_stopping:
            return
        now = datetime.now(IST)
        if exhausted:
            if self._contract_refresh_after is not None and now < self._contract_refresh_after:
                return
            self._contract_refresh_after = now + timedelta(
                seconds=self.contract_refresh_retry_seconds,
            )
        task = self._contract_warm_task
        if task is not None and not task.done():
            return

        async def warm() -> None:
            try:
                await self.load_contracts()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self._ctx.log(
                    f"13L contract warm-up deferred ({type(error).__name__}); "
                    "risk management remains active"
                )

        self._contract_warm_task = asyncio.create_task(
            warm(), name="nifty-13l-contract-warm",
        )

    def schedule_preselection(self, spot: float) -> None:
        """Keep the likely ATM pair and both permitted hedges on streamed BBO."""
        if not self.contracts_by_symbol:
            self.schedule_contract_warm()
            return
        if not hasattr(self._ctx, "preselect_option_symbols"):
            return
        today = datetime.now(IST).date()
        eligible = [
            contract for contract in self.contracts_by_symbol.values()
            if _hundred_strike(contract.strike)
            and self._expiry_entry_eligible(contract.expiry, datetime.now(IST))
        ]
        expiries = sorted({contract.expiry for contract in eligible if contract.expiry >= today})
        if not expiries:
            self.schedule_contract_warm(exhausted=True)
            return
        chain = [contract for contract in eligible if contract.expiry == expiries[0]]
        by_key = {(contract.strike, contract.kind): contract for contract in chain}
        strikes = sorted({
            strike for strike, kind in by_key
            if (strike, "CE") in by_key and (strike, "PE") in by_key
        })
        if not strikes:
            self.schedule_contract_warm(exhausted=True)
            return
        atm = min(strikes, key=lambda strike: (abs(strike - spot), strike))
        wanted = {(atm, "CE"), (atm, "PE")}
        for distance in (self.configured_hedge_points, MIN_HEDGE_POINTS):
            wanted.add((atm - distance, "PE"))
            wanted.add((atm + distance, "CE"))
        self._desired_preselected = {
            by_key[key].symbol for key in wanted if key in by_key
        }
        task = self._preselection_task
        if task is None or task.done():
            self._preselection_task = asyncio.create_task(
                self._sync_preselection(), name="nifty-13l-preselection",
            )

    async def _sync_preselection(self) -> None:
        while self._preselected != self._desired_preselected:
            selected = set(self._desired_preselected)
            subscribed = await self._ctx.preselect_option_symbols(selected)
            if subscribed is False:
                await asyncio.sleep(1)
                continue
            self._preselected = selected

    def _transition_retry_ready(self, now: datetime) -> bool:
        return self._transition_retry_after is None or now >= self._transition_retry_after

    def _defer_transition(self, now: datetime) -> None:
        self._transition_retry_after = now + timedelta(seconds=self.transition_retry_seconds)

    def _clear_transition_retry(self) -> None:
        self._transition_retry_after = None

    def _option_positions(self) -> dict[str, int]:
        return {
            symbol: quantity for symbol, quantity in self._ctx.positions.items()
            if quantity and option_side(symbol) is not None
        }

    def _actual_direction(self) -> int:
        positions = self._option_positions()
        quantity = self.option_quantity
        if (
            len(positions) == 3
            and sum(q == quantity and option_side(s) == "CE" for s, q in positions.items()) == 1
            and sum(q == -quantity and option_side(s) == "PE" for s, q in positions.items()) == 1
            and sum(q == quantity and option_side(s) == "PE" for s, q in positions.items()) == 1
        ):
            return 1
        if (
            len(positions) == 3
            and sum(q == -quantity and option_side(s) == "CE" for s, q in positions.items()) == 1
            and sum(q == quantity and option_side(s) == "PE" for s, q in positions.items()) == 1
            and sum(q == quantity and option_side(s) == "CE" for s, q in positions.items()) == 1
        ):
            return -1
        return 0

    @property
    def position(self) -> int:
        return self._actual_direction() * self.option_quantity

    def _leg_state(self) -> dict:
        return {
            "recovery_version": self.recovery_version,
            "desired_direction": self.desired_direction,
            "active_strike": self.active_strike,
            "active_expiry": self.active_expiry.isoformat() if self.active_expiry else None,
            "pair_ce": self.pair_ce.symbol if self.pair_ce else None,
            "pair_pe": self.pair_pe.symbol if self.pair_pe else None,
            "pair_hedge": self.pair_hedge.symbol if self.pair_hedge else None,
            "hedge_distance": self.hedge_points,
            "obsolete_hedge_symbol": self.obsolete_hedge_symbol,
            "replace_pair": self.replace_pair,
            "transition_stop": self._transition_stop,
            "roll_after": self.roll_after.isoformat() if self.roll_after else None,
            "roll_expiry_after": (
                self.roll_expiry_after.isoformat() if self.roll_expiry_after else None
            ),
        }

    @classmethod
    def _parse_synthetic_state(cls, root: dict | None) -> dict | None:
        if not isinstance(root, dict):
            return None
        state = root.get(cls.state_key, {})
        if not isinstance(state, dict):
            return None
        try:
            version = state.get("recovery_version", cls.recovery_version)
            direction = state.get("desired_direction", 0)
            if type(version) is not int or version != cls.recovery_version:
                return None
            if type(direction) is not int or direction not in (-1, 0, 1):
                return None
            strike = state.get("active_strike")
            if strike is not None and (
                isinstance(strike, bool)
                or not isinstance(strike, (int, float))
                or not isfinite(float(strike))
                or float(strike) <= 0
            ):
                return None
            distance = state.get("hedge_distance", cls.default_hedge_points)
            if (
                isinstance(distance, bool)
                or not isinstance(distance, (int, float))
                or not isfinite(float(distance))
                or not MIN_HEDGE_POINTS <= float(distance) <= cls.default_hedge_points
            ):
                return None
            replace_pair = state.get("replace_pair", False)
            if type(replace_pair) is not bool:
                return None
            symbols = {
                "CE": state.get("pair_ce"),
                "PE": state.get("pair_pe"),
                "HEDGE": state.get("pair_hedge"),
            }
            if any(value is not None and not isinstance(value, str) for value in symbols.values()):
                return None
            if symbols["CE"] is not None and option_side(symbols["CE"]) != "CE":
                return None
            if symbols["PE"] is not None and option_side(symbols["PE"]) != "PE":
                return None
            if symbols["HEDGE"] is not None and option_side(symbols["HEDGE"]) is None:
                return None
            obsolete = state.get("obsolete_hedge_symbol")
            if obsolete is not None and not isinstance(obsolete, str):
                return None
            transition_stop = state.get("transition_stop")
            if transition_stop is not None and (
                isinstance(transition_stop, bool)
                or not isinstance(transition_stop, (int, float))
                or not isfinite(float(transition_stop))
                or float(transition_stop) <= 0
            ):
                return None
            dates = {}
            for name in ("active_expiry", "roll_after", "roll_expiry_after"):
                value = state.get(name)
                dates[name] = date.fromisoformat(value) if value else None
            pending = state.get("pending_entry")
            if pending is not None and not isinstance(pending, dict):
                return None
        except (TypeError, ValueError):
            return None
        return {
            "direction": direction,
            "strike": float(strike) if strike is not None else None,
            "distance": float(distance),
            "replace_pair": replace_pair,
            "symbols": symbols,
            "obsolete": obsolete,
            "transition_stop": (
                float(transition_stop) if transition_stop is not None else None
            ),
            "pending": deepcopy(pending),
            **dates,
        }

    def _restore_synthetic(self, root: dict | None = None) -> bool:
        parsed = self._parse_synthetic_state(root)
        if parsed is None:
            return False
        self.desired_direction = parsed["direction"]
        self.active_strike = parsed["strike"]
        self.active_expiry = parsed["active_expiry"]
        self.hedge_points = parsed["distance"]
        self.obsolete_hedge_symbol = parsed["obsolete"]
        self.replace_pair = parsed["replace_pair"]
        self._transition_stop = parsed["transition_stop"]
        self.roll_after = parsed["roll_after"]
        self.roll_expiry_after = parsed["roll_expiry_after"]
        self._restored_pair_symbols = {
            key: value for key, value in parsed["symbols"].items() if value is not None
        }
        if self.active_expiry is not None and self.active_strike is not None:
            lot = max(int(self.option_quantity), 1)
            ce_symbol = parsed["symbols"]["CE"]
            pe_symbol = parsed["symbols"]["PE"]
            hedge_symbol = parsed["symbols"]["HEDGE"]
            if ce_symbol:
                self.pair_ce = OptionContract(
                    ce_symbol, "CE", self.active_strike, self.active_expiry, lot,
                )
            if pe_symbol:
                self.pair_pe = OptionContract(
                    pe_symbol, "PE", self.active_strike, self.active_expiry, lot,
                )
            if hedge_symbol:
                hedge_kind = "CE" if option_side(hedge_symbol) == "CE" else "PE"
                hedge_strike = self.active_strike + (
                    self.hedge_points if hedge_kind == "CE" else -self.hedge_points
                )
                self.pair_hedge = OptionContract(
                    hedge_symbol, hedge_kind, hedge_strike, self.active_expiry, lot,
                )
        return True

    @classmethod
    def complete_position_matches(cls, root: dict, positions: dict[str, int],
                                  quantity: int) -> bool:
        parsed = cls._parse_synthetic_state(root)
        if parsed is None or parsed["direction"] not in (-1, 1):
            return False
        symbols = parsed["symbols"]
        ce, pe, hedge = symbols["CE"], symbols["PE"], symbols["HEDGE"]
        if (
            not all(isinstance(symbol, str) and symbol for symbol in (ce, pe, hedge))
            or len({ce, pe, hedge}) != 3
            or parsed["strike"] is None
            or parsed["active_expiry"] is None
            or type(quantity) is not int
            or quantity <= 0
        ):
            return False
        expected = (
            {ce: quantity, pe: -quantity, hedge: quantity}
            if parsed["direction"] > 0
            else {ce: -quantity, pe: quantity, hedge: quantity}
        )
        actual = {
            symbol: int(held) for symbol, held in positions.items()
            if held and option_side(symbol) is not None
        }
        return actual == expected

    async def _submit_entry(self, side: str, quantity: int, reason: str, symbol: str,
                            guard: float | None, role: str, targets: dict[str, int]):
        if self._submission_intent is not None:
            raise RuntimeError("13L already owns a risk-increasing leg submission")
        self._submission_intent = {
            "role": role,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "positions_before": self._option_positions(),
            "targets": dict(targets),
        }
        try:
            method = self._ctx.buy if side == "BUY" else self._ctx.sell
            kwargs = {"symbol": symbol, "product": self.order_product}
            # The production StrategyContext exposes streamed executable quotes and supports
            # final-pricing limits. Lightweight adapter/backtest contexts deliberately retain
            # their existing synchronous contract for deterministic strategy tests.
            if hasattr(self._ctx, "stream_executable_quote"):
                kwargs["option_entry_limits"] = OptionEntryLimits(
                    max_quote_age_ms=self.max_quote_age_seconds * 1_000,
                    max_spread_pct=self.entry_spread_pct,
                    max_spread_points=self.entry_spread_floor,
                    submit_before=datetime.now(IST) + timedelta(
                        seconds=self.max_quote_age_seconds,
                    ),
                    stream_only=True,
                )
            if guard is not None:
                kwargs["option_price_guard"] = guard
            return await method(quantity, reason, **kwargs)
        finally:
            self._submission_intent = None
            # Broker dispatch/ack owns the hot path. Only now may staged strategy persistence
            # begin; the runner already bound the exact snapshot before physical submission.
            self._release_checkpoint_after_dispatch()

    def submission_recovery_state(self, signal_state: dict,
                                  initial_stop) -> dict:
        """Return complete immutable risk state for the exact leg about to be sent."""
        intent = deepcopy(self._submission_intent)
        parsed = self._parse_synthetic_state(
            dict(signal_state) | {self.state_key: self._leg_state()},
        )
        direction = self.desired_direction
        if (
            not isinstance(intent, dict)
            or intent.get("role") not in self.entry_roles
            or intent.get("side") not in {"BUY", "SELL"}
            or not isinstance(intent.get("symbol"), str)
            or type(intent.get("quantity")) is not int
            or intent["quantity"] <= 0
            or not isinstance(intent.get("positions_before"), dict)
            or not isinstance(intent.get("targets"), dict)
            or direction not in (-1, 1)
            or parsed is None
            or self.pair_ce is None
            or self.pair_pe is None
            or self.pair_hedge is None
            or bool(getattr(self._ctx, "order_pending", False))
        ):
            raise RuntimeError(
                "13L entry recovery state is incomplete; refusing broker submission"
            )
        bought = self.pair_ce if direction > 0 else self.pair_pe
        short = self.pair_pe if direction > 0 else self.pair_ce
        identity = {
            "open_hedge": (self.pair_hedge.symbol, "BUY"),
            "open_atm_long": (bought.symbol, "BUY"),
            "open_atm_short": (short.symbol, "SELL"),
        }[intent["role"]]
        before = intent["positions_before"]
        quantity = self.option_quantity
        expected_targets = {
            self.pair_ce.symbol: quantity if direction > 0 else -quantity,
            self.pair_pe.symbol: -quantity if direction > 0 else quantity,
            self.pair_hedge.symbol: quantity,
        }
        hedge_held = before.get(self.pair_hedge.symbol, 0)
        bought_held = before.get(bought.symbol, 0)
        short_held = before.get(short.symbol, 0)
        expected_quantity = {
            "open_hedge": quantity - hedge_held,
            "open_atm_long": quantity - bought_held,
            "open_atm_short": short_held + quantity,
        }[intent["role"]]
        phase_safe = {
            "open_hedge": (
                0 <= hedge_held < quantity and bought_held == 0 and short_held == 0
            ),
            "open_atm_long": (
                hedge_held >= quantity and 0 <= bought_held < quantity and short_held == 0
            ),
            "open_atm_short": (
                hedge_held >= quantity
                and bought_held >= quantity
                and -quantity < short_held <= 0
            ),
        }[intent["role"]]
        positions_match = (
            before == self._option_positions()
            and not (set(before) - set(expected_targets))
        )
        if (
            (intent["symbol"], intent["side"]) != identity
            or intent["targets"] != expected_targets
            or intent["quantity"] != expected_quantity
            or not positions_match
            or not phase_safe
        ):
            raise RuntimeError(
                "13L entry recovery state does not match the planned leg; "
                "refusing broker submission"
            )

        stop = signal_state.get("stop")
        if stop is None:
            if self._transition_stop is None:
                spot = getattr(self._ctx, "last_price", None)
                if (
                    isinstance(spot, bool)
                    or not isinstance(spot, (int, float))
                    or not isfinite(float(spot))
                    or float(spot) <= 0
                ):
                    raise RuntimeError(
                        "13L entry has no recoverable NIFTY stop; refusing broker submission"
                    )
                self._transition_stop = float(initial_stop(float(spot), direction > 0))
            stop = self._transition_stop
        if (
            isinstance(stop, bool)
            or not isinstance(stop, (int, float))
            or not isfinite(float(stop))
            or float(stop) <= 0
        ):
            raise RuntimeError("13L entry has an invalid NIFTY stop; refusing broker submission")
        self._transition_stop = float(stop)

        snapshot = deepcopy(signal_state)
        snapshot.update({
            "seeded": True,
            "direction": direction,
            "stop": float(stop),
            "seed_pending": False,
        })
        leg_state = self._leg_state()
        leg_state["transition_stop"] = float(stop)
        leg_state["pending_entry"] = intent
        snapshot[self.state_key] = leg_state
        return snapshot

    def _session_open(self, now):
        return (
            super()._session_open(now)
            and now.astimezone(IST).date() not in NSE_FO_HOLIDAYS
        )

    def _expiry_exit_day(self, expiry):
        return _previous_nse_session(expiry)

    def set_desired(self, direction: int) -> None:
        changed = direction != self.desired_direction
        super().set_desired(direction)
        if changed:
            # A new stop/reversal signal takes priority over quote backoff for the old direction.
            self._clear_transition_retry()
            self._transition_stop = None
        if changed and self._option_positions():
            self.replace_pair = True

    async def _select_pair(self, now, earliest_expiry=None, exact_expiry=None):
        spot = self._ctx.last_price
        if not spot:
            return None
        contracts = [
            contract for contract in await self._contracts()
            if _hundred_strike(contract.strike)
            and self._expiry_entry_eligible(contract.expiry, now)
        ]
        if exact_expiry is not None:
            contracts = [c for c in contracts if c.expiry == exact_expiry]
        start = earliest_expiry or now.astimezone(IST).date()
        expiries = sorted({c.expiry for c in contracts if c.expiry >= start})
        if not expiries:
            self.schedule_contract_warm(exhausted=True)
            return None
        expiry = expiries[0]
        by_key = {(c.strike, c.kind): c for c in contracts if c.expiry == expiry}
        strikes = sorted({
            strike for strike, kind in by_key
            if (strike, "CE") in by_key and (strike, "PE") in by_key
        })
        if not strikes:
            self.schedule_contract_warm(exhausted=True)
            return None
        # On an exact half-way tie, choose the lower strike deterministically.
        strike = min(strikes, key=lambda value: (abs(value - spot), value))
        return by_key[(strike, "CE")], by_key[(strike, "PE")]

    def _pair_guard(self, quote, side: str) -> tuple[float | None, str | None]:
        if quote.bid is None and quote.ask is None:
            return quote.price, None
        bid, ask = float(quote.bid or 0), float(quote.ask or 0)
        if bid <= 0 or ask <= 0 or ask < bid:
            return None, f"invalid two-sided depth (bid {bid:g}, ask {ask:g})"
        midpoint = (bid + ask) / 2
        allowed = max(self.entry_spread_floor, midpoint * self.entry_spread_pct / 100)
        if ask - bid > allowed:
            return None, f"spread {ask - bid:.2f} exceeds {allowed:.2f}"
        return (bid + allowed if side == "BUY" else ask - allowed), None

    async def _quote(self, symbol: str, side: str, now: datetime):
        # Production uses preselected WebSocket BBO here. Tests and non-runner contexts retain the
        # existing executable-depth path so adapter behavior remains independently testable.
        stream = getattr(self._ctx, "stream_executable_quote", None)
        if stream is not None:
            raw = await stream(symbol, side, self.max_quote_age_seconds)
            if raw is None:
                return None
            if isinstance(raw, (int, float)):
                from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import (
                    QuoteSnapshot,
                )
                raw = QuoteSnapshot(float(raw), now, "stream")
            if raw.price <= 0 or raw.observed_at.tzinfo is None:
                return None
            age = abs(
                (now.astimezone(IST) - raw.observed_at.astimezone(IST)).total_seconds()
            )
            return raw if age <= self.max_quote_age_seconds else None
        return await super()._quote(symbol, side, now)

    async def _validated_pair(self, now, direction, earliest_expiry=None):
        pair = await self._select_pair(now, earliest_expiry=earliest_expiry)
        if pair is None:
            self._ctx.log("entry deferred: no current-week nearest-100 ATM CE/PE pair")
            return None
        ce, pe = pair
        short = pe if direction > 0 else ce
        hedge = await self._select_hedge(short.kind, short.expiry)
        if hedge is None or not _hundred_strike(hedge.strike):
            self.schedule_contract_warm(exhausted=True)
            self._ctx.log(
                f"entry deferred: no {short.kind} {self.hedge_points:g}-point OTM margin hedge"
            )
            return None
        bought = ce if direction > 0 else pe
        sides = ((bought, "BUY"), (hedge, "BUY"), (short, "SELL"))
        guards = {}
        for contract, side in sides:
            quote = await self._quote(contract.symbol, side, now)
            if quote is None:
                self._ctx.log(f"entry deferred: fresh {side.lower()} quote unavailable for {contract.symbol}")
                return None
            guard, problem = self._pair_guard(quote, side)
            if problem:
                self._ctx.log(f"entry deferred: {contract.symbol} {problem}")
                return None
            guards[contract.symbol] = guard
        return ce, pe, hedge, guards

    async def _close_one(self, reason: str) -> bool:
        positions = self._option_positions()
        # FYERS can margin-reject a simultaneous three-leg close because it evaluates the hedge
        # sale before the short cover.  Close sequentially: remove the short, dispose of the ATM
        # long, and release the margin hedge only after no short exposure remains.
        item = next(((s, q) for s, q in sorted(positions.items()) if q < 0), None)
        if item is not None:
            try:
                await self._buy_overnight(abs(item[1]), reason, item[0])
            finally:
                self._release_checkpoint_after_dispatch()
            return True
        hedge_symbol = (
            self.pair_hedge.symbol if self.pair_hedge is not None
            else self._restored_pair_symbols.get("HEDGE")
        )
        item = next(
            ((s, q) for s, q in sorted(positions.items()) if s != hedge_symbol),
            None,
        )
        if item is None:
            item = next(iter(sorted(positions.items())), None)
        if item is not None:
            try:
                await self._sell_overnight(item[1], reason, item[0])
            finally:
                self._release_checkpoint_after_dispatch()
            return True
        return False

    async def _handle_margin_rejection(self, result) -> None:
        if not self._margin_rejection(result):
            return
        closer = next(
            (distance for distance in HEDGE_RETRY_DISTANCES
             if MIN_HEDGE_POINTS <= distance < self.hedge_points),
            None,
        )
        if closer is None:
            self.margin_retry_exhausted = True
            self._ctx.log("synthetic short margin retry stopped at the hedge safety limit")
        else:
            self.obsolete_hedge_symbol = self.pair_hedge.symbol
            self.hedge_points = closer
            self.pair_hedge = None
            self._ctx.log(
                f"synthetic short margin rejected; retrying with {closer:g}-point OTM hedge"
            )
        await self._save_leg_state()

    async def advance(self, now, reason="synthetic transition") -> None:
        if not self._session_open(now) or self._ctx.order_pending:
            return
        positions = self._option_positions()
        actual = self._actual_direction()
        changing_direction = bool(positions) and (
            self.replace_pair or actual not in (0, self.desired_direction)
        )
        # Containment and reversals need no contract catalogue: reconciled positions already
        # identify the exact symbols. Never put broker metadata ahead of a risk-reducing order.
        if positions and (
            not self.desired_direction or self.roll_after is not None or changing_direction
        ):
            await self._close_one(
                "weekly synthetic expiry roll" if self.roll_after else reason
            )
            return
        if positions and self.active_expiry is None:
            await self._contracts()
            held = [self.contracts_by_symbol.get(symbol) for symbol in positions]
            held = [contract for contract in held if contract is not None]
            if held:
                self.active_expiry = min(contract.expiry for contract in held)

        local = now.astimezone(IST)
        expiry_due = self.active_expiry is not None and (
            self._expiry_exit_day(self.active_expiry) < local.date()
            or (
                self._expiry_exit_day(self.active_expiry) == local.date()
                and local.time() >= EXPIRY_EXIT_TIME
            )
        )
        if expiry_due and self.roll_after is None:
            self.roll_expiry_after = self.active_expiry + timedelta(days=1)
            self.roll_after = local.date()
            await self._stage_leg_state()

        if (self.roll_after is not None or changing_direction) and positions:
            await self._close_one(
                "weekly synthetic expiry roll" if self.roll_after else reason
            )
            return
        if not self.desired_direction:
            return
        if not positions:
            if not self._transition_retry_ready(now):
                return
            rolling = self.roll_after is not None
            if self.replace_pair:
                self.pair_ce = self.pair_pe = self.pair_hedge = None
                self.active_strike = self.active_expiry = None
                self.hedge_points = self.configured_hedge_points
                self.replace_pair = False
            elif rolling:
                self.pair_ce = self.pair_pe = self.pair_hedge = None
                self.active_strike = self.active_expiry = None
                self.hedge_points = self.configured_hedge_points
                self.margin_retry_exhausted = False
            selected = await self._validated_pair(
                now, self.desired_direction,
                earliest_expiry=self.roll_expiry_after if self.roll_after else None,
            )
            if selected is None:
                self._defer_transition(now)
                return
            self._clear_transition_retry()
            self.pair_ce, self.pair_pe, self.pair_hedge, guards = selected
            self.active_strike = self.pair_ce.strike
            self.active_expiry = self.pair_ce.expiry
            self.roll_after = self.roll_expiry_after = None
            await self._stage_leg_state()
        else:
            guards = {}
            if self.pair_ce is None or self.pair_pe is None:
                await self._contracts()
                chain = list(self.contracts_by_symbol.values())
                self.pair_ce = self.contracts_by_symbol.get(
                    self._restored_pair_symbols.get("CE", "")
                ) or next(
                    (c for c in chain if c.kind == "CE" and c.strike == self.active_strike
                     and c.expiry == self.active_expiry), None,
                )
                self.pair_pe = self.contracts_by_symbol.get(
                    self._restored_pair_symbols.get("PE", "")
                ) or next(
                    (c for c in chain if c.kind == "PE" and c.strike == self.active_strike
                     and c.expiry == self.active_expiry), None,
                )
                self.pair_hedge = self.contracts_by_symbol.get(
                    self._restored_pair_symbols.get("HEDGE", "")
                )
        if self.pair_ce is None or self.pair_pe is None:
            return

        if self.obsolete_hedge_symbol:
            held = self._option_positions().get(self.obsolete_hedge_symbol, 0)
            if held > 0:
                try:
                    await self._sell_overnight(
                        held, "replace margin hedge after margin rejection",
                        self.obsolete_hedge_symbol,
                    )
                finally:
                    self._release_checkpoint_after_dispatch()
                return
            self.obsolete_hedge_symbol = None
            await self._save_leg_state()

        if self.pair_hedge is None:
            short_kind = "PE" if self.desired_direction > 0 else "CE"
            self.pair_hedge = await self._select_hedge(short_kind, self.pair_ce.expiry)
            if self.pair_hedge is None or not _hundred_strike(self.pair_hedge.strike):
                return

        quantity = self.option_quantity
        targets = (
            {
                self.pair_ce.symbol: quantity,
                self.pair_pe.symbol: -quantity,
                self.pair_hedge.symbol: quantity,
            }
            if self.desired_direction > 0 else
            {
                self.pair_ce.symbol: -quantity,
                self.pair_pe.symbol: quantity,
                self.pair_hedge.symbol: quantity,
            }
        )
        current = self._option_positions()

        # Reconcile risk-reducing changes before adding exposure, and establish the bought leg
        # before selling its synthetic counterpart.
        for symbol, held in sorted(current.items()):
            target = targets.get(symbol, 0)
            if held < target and held < 0:
                try:
                    await self._buy_overnight(min(target - held, abs(held)), reason, symbol)
                finally:
                    self._release_checkpoint_after_dispatch()
                return
        for symbol, held in sorted(current.items()):
            target = targets.get(symbol, 0)
            if held > target and held > 0:
                try:
                    await self._sell_overnight(min(held - target, held), reason, symbol)
                finally:
                    self._release_checkpoint_after_dispatch()
                return

        # Everything below can add exposure and may request live depth.  Risk-reducing closes
        # above always run immediately; only repeated entry/repair attempts are rate-limited.
        if not self._transition_retry_ready(now):
            return

        # Margin protection is established independently. Once it is fully held, FYERS can
        # submit the two ATM synthetic legs through one Multi Order request; other brokers use
        # the runner's ordered fallback with the same per-leg reconciliation.
        hedge_held = current.get(self.pair_hedge.symbol, 0)
        if hedge_held < quantity:
            guard = guards.get(self.pair_hedge.symbol)
            if guard is None:
                quote = await self._quote(self.pair_hedge.symbol, "BUY", now)
                if quote is None:
                    self._defer_transition(now)
                    return
                guard, problem = self._pair_guard(quote, "BUY")
                if problem:
                    self._defer_transition(now)
                    return
            self._clear_transition_retry()
            await self._submit_entry(
                "BUY", quantity - hedge_held, reason, self.pair_hedge.symbol, guard,
                "open_hedge", targets,
            )
            return

        bought = self.pair_ce if self.desired_direction > 0 else self.pair_pe
        short = self.pair_pe if self.desired_direction > 0 else self.pair_ce
        basket = getattr(self._ctx, "basket", None)
        crash_safe_basket = bool(
            getattr(self._ctx, "crash_safe_basket_available", basket is not None)
        )
        if (basket is not None and crash_safe_basket
                and current.get(bought.symbol, 0) == 0
                and current.get(short.symbol, 0) == 0):
            for contract, side in ((bought, "BUY"), (short, "SELL")):
                if contract.symbol in guards:
                    continue
                quote = await self._quote(contract.symbol, side, now)
                if quote is None:
                    self._defer_transition(now)
                    return
                guard, problem = self._pair_guard(quote, side)
                if problem:
                    self._defer_transition(now)
                    return
                guards[contract.symbol] = guard
            self._clear_transition_retry()
            try:
                results = await basket([
                    {
                        "side": "BUY", "quantity": quantity, "symbol": bought.symbol,
                        "product": self.order_product,
                        "option_price_guard": guards.get(bought.symbol),
                    },
                    {
                        "side": "SELL", "quantity": quantity, "symbol": short.symbol,
                        "product": self.order_product,
                        "option_price_guard": guards.get(short.symbol),
                    },
                ], reason)
            finally:
                self._release_checkpoint_after_dispatch()
            blocked_for_ownership = bool(results) and all(
                getattr(result, "outcome", None) == "blocked"
                and "Live basket disabled" in (getattr(result, "message", None) or "")
                for result in results
            )
            if blocked_for_ownership:
                self._ctx.log(
                    "live basket lacks crash-safe ownership; using ordered 13L legs"
                )
            elif len(results) == 2:
                await self._handle_margin_rejection(results[1])
                return
            else:
                return

        for symbol, target in targets.items():
            if symbol == self.pair_hedge.symbol:
                continue
            held = current.get(symbol, 0)
            if target > held and target > 0:
                guard = guards.get(symbol)
                if guard is None:
                    quote = await self._quote(symbol, "BUY", now)
                    if quote is None:
                        self._defer_transition(now)
                        return
                    guard, problem = self._pair_guard(quote, "BUY")
                    if problem:
                        self._defer_transition(now)
                        return
                self._clear_transition_retry()
                await self._submit_entry(
                    "BUY", target - held, reason, symbol, guard,
                    "open_atm_long", targets,
                )
                return
        for symbol, target in targets.items():
            held = current.get(symbol, 0)
            if target < held and target < 0:
                if self.margin_retry_exhausted:
                    return
                guard = guards.get(symbol)
                if guard is None:
                    quote = await self._quote(symbol, "SELL", now)
                    if quote is None:
                        self._defer_transition(now)
                        return
                    guard, problem = self._pair_guard(quote, "SELL")
                    if problem:
                        self._defer_transition(now)
                        return
                self._clear_transition_retry()
                result = await self._submit_entry(
                    "SELL", held - target, reason, symbol, guard,
                    "open_atm_short", targets,
                )
                await self._handle_margin_rejection(result)
                return

    async def monitor_reset(self, now) -> None:
        # Synthetic parity tracks the underlying without premium-triggered strike resets.
        return None

    async def monitor_expiry(self, now) -> None:
        await self.advance(now, "weekly synthetic expiry roll")


class NiftyAdaptivePremiumReset13LStrategy(NiftyTrailingReversalOptimizedITMOptionSeller):
    """The 13L signal with a 0.10% initial stop and synthetic-futures execution."""

    name = "nifty_adaptive_premium_reset_13l"
    # This is a separate rule set. Never restore a checkpoint created by the older 0.40%-stop
    # strategy, even though both variants intentionally share their execution implementation.
    legacy_checkpoint_names = ()
    description = (
        "13 L strategy: current-week NIFTY synthetic futures at the nearest listed 100-point "
        "ATM strike. Long buys the ATM call and sells the ATM put; short buys the ATM put and "
        "sells the ATM call. The sold leg retains the existing bought 800-OTM margin hedge "
        "and 600-point fallback. After the hedge fills, ATM entry uses a crash-safe broker basket "
        "when available and ordered independently recoverable legs otherwise; exits cover the "
        "short first and release the hedge last. Signals use a 0.10% "
        "initial and 0.40% trailing index stop."
    )
    tags = ("Experimental", "NIFTY", "Weekly options", "Synthetic futures", "ATM")
    initial_stop_pct = 0.1
    option_legs_class = SyntheticWeeklyOptionLegs
    resume_pending_option_entries = False
    low_latency_option_pricing = True
    low_latency_order_submission = True
    clock_interval = 0.25
    backtest_note = (
        "The tester replays the unchanged NIFTY signal. Live execution uses an ATM synthetic "
        "future with its existing margin hedge and same-session 15:10 weekly rollover."
    )

    def _checkpoint(self) -> dict:
        checkpoint = super()._checkpoint()
        checkpoint["recovery_containment"] = bool(
            getattr(self, "_recovery_containment", False)
        )
        return checkpoint

    def _valid_recovery_candidate(self, state: dict, *, exact: bool) -> bool:
        if not isinstance(state, dict):
            return False
        if (
            state.get("version") != self.checkpoint_version
            or state.get("strategy") != self.name
            or state.get("bar_seconds") != self.bar_seconds
            or not self._checkpoint_params_match(state.get("params"))
        ):
            return False
        parsed = SyntheticWeeklyOptionLegs._parse_synthetic_state(state)
        if parsed is None:
            return False
        direction = state.get("direction")
        stop = state.get("stop")
        if type(direction) is not int or direction not in (-1, 0, 1):
            return False
        if parsed["direction"] not in (0, direction):
            return False
        if stop is not None and (
            isinstance(stop, bool)
            or not isinstance(stop, (int, float))
            or not isfinite(float(stop))
            or float(stop) <= 0
        ):
            return False
        if exact:
            pending = parsed["pending"]
            if (
                stop is None
                or direction not in (-1, 1)
                or not isinstance(pending, dict)
                or pending.get("role") not in SyntheticWeeklyOptionLegs.entry_roles
                or pending.get("side") not in {"BUY", "SELL"}
                or not isinstance(pending.get("symbol"), str)
                or type(pending.get("quantity")) is not int
                or pending["quantity"] <= 0
            ):
                return False
        containment = state.get("recovery_containment", False)
        if type(containment) is not bool:
            return False
        return True

    def _enter_recovery_containment(self, reason: str) -> None:
        self._recovery_containment = True
        self.ctx.set_desired(0)
        self.ctx.log(f"13L restart containment: {reason}")

    def _stop_is_breached(self) -> bool:
        price = getattr(self.ctx, "last_price", None)
        if not isinstance(price, (int, float)) or self.stop is None:
            return False
        return (
            self._direction > 0 and float(price) <= self.stop
        ) or (
            self._direction < 0 and float(price) >= self.stop
        )

    async def on_start(self) -> None:
        self._recovery_containment = False
        raw_ctx = self.ctx
        if not hasattr(raw_ctx, "option_contracts"):
            await super().on_start()
            return

        positions = {
            symbol: int(quantity)
            for symbol, quantity in getattr(raw_ctx, "positions", {}).items()
            if quantity and option_side(symbol) is not None
        }
        pending = bool(getattr(raw_ctx, "order_pending", False))
        entry_pending = bool(getattr(raw_ctx, "entry_order_pending", False))
        exact = getattr(raw_ctx, "recoverable_strategy_state", None)
        durable = getattr(raw_ctx, "strategy_state", None)
        candidates: list[tuple[dict, bool]] = []
        durable_valid = bool(
            isinstance(durable, dict)
            and self._valid_recovery_candidate(durable, exact=False)
        )
        exact_valid = bool(
            isinstance(exact, dict)
            and self._valid_recovery_candidate(exact, exact=True)
        )
        forced_containment = bool(
            isinstance(durable, dict) and durable.get("recovery_containment") is True
        )
        quantity = int(getattr(raw_ctx, "quantity", 0))

        def resumable_complete(state: dict | None) -> bool:
            if not isinstance(state, dict):
                return False
            direction = state.get("direction")
            stop = state.get("stop")
            return bool(
                state.get("seeded") is True
                and direction in (-1, 1)
                and isinstance(stop, (int, float))
                and not isinstance(stop, bool)
                and isfinite(float(stop))
                and float(stop) > 0
                and SyntheticWeeklyOptionLegs.complete_position_matches(
                    state, positions, quantity,
                )
            )

        durable_complete = bool(
            durable_valid
            and positions
            and resumable_complete(durable)
        )
        exact_complete = bool(
            exact_valid
            and positions
            and resumable_complete(exact)
        )
        settled_candidate: tuple[dict, bool] | None = None
        if exact_complete:
            # The order-bound snapshot is the entry-epoch identity anchor. The ordinary
            # checkpoint is not generation-bound, so it may coincidentally describe an older
            # same-strike position. It may tighten the stop, but it can never widen the exact stop.
            settled = deepcopy(exact)
            if durable_complete and durable.get("direction") == exact.get("direction"):
                durable_stop = float(durable["stop"])
                exact_stop = float(exact["stop"])
                settled["stop"] = (
                    max(exact_stop, durable_stop)
                    if exact.get("direction") > 0
                    else min(exact_stop, durable_stop)
                )
            settled_candidate = (settled, True)
        elif durable_complete:
            settled_candidate = (durable, False)

        # A pending entry always uses its order-bound state. A pending exit keeps the durable
        # exit checkpoint. Settled exposure uses the entry identity plus the strictest compatible
        # stop, and a persisted containment marker always remains authoritative.
        if forced_containment and durable_valid:
            candidates.append((durable, False))
        elif entry_pending and exact_valid:
            candidates.append((exact, True))
            if durable_valid:
                candidates.append((durable, False))
        elif pending:
            if durable_valid:
                candidates.append((durable, False))
        elif settled_candidate is not None:
            candidates.append(settled_candidate)
            if durable_complete and settled_candidate[1]:
                candidates.append((durable, False))
        else:
            if positions and exact_valid:
                candidates.append((exact, True))
            if durable_valid:
                candidates.append((durable, False))

        selected: dict | None = None
        selected_exact = False
        for candidate, is_exact in candidates:
            if not self._valid_recovery_candidate(candidate, exact=is_exact):
                continue
            adapter = self.option_legs_class(
                raw_ctx, self.params.itm_points, strategy_state=candidate,
            )
            self.ctx = adapter
            await NiftyTrailingReversalOptimized.on_start(self)
            if self._checkpoint_restored:
                selected = candidate
                selected_exact = is_exact
                break

        if selected is None:
            self.ctx = self.option_legs_class(raw_ctx, self.params.itm_points, strategy_state={})
            await NiftyTrailingReversalOptimized.on_start(self)

        restored = selected is not None and self._checkpoint_restored
        complete = bool(
            positions
            and restored
            and self.stop is not None
            and self.seeded
            and self._direction in (-1, 1)
            and SyntheticWeeklyOptionLegs.complete_position_matches(
                selected, positions, int(self.ctx.option_quantity),
            )
            and self.ctx.desired_direction == self._direction
        )
        exposure = bool(positions or pending)

        if forced_containment:
            self._enter_recovery_containment("persisted fail-closed state")
        elif exposure and entry_pending:
            cancel = getattr(self.ctx, "cancel_pending_entry", None)
            if cancel is not None:
                await cancel("13L restart: cancel uncertain risk-increasing leg")
            self._enter_recovery_containment(
                "pending entry recovered; cancelling and flattening reconciled legs"
            )
        elif exposure and (not complete or self._stop_is_breached()):
            cause = (
                "recovered trailing stop is already breached"
                if complete else
                "live option exposure has incomplete or incompatible risk state"
            )
            self._enter_recovery_containment(cause)
        elif complete:
            # The user explicitly requires recovery of the exact trailing stop before deciding
            # whether to exit. A complete compatible pair continues with that stop unchanged.
            self.ctx.set_desired(self._direction)
            # transition_stop is only an in-flight fill handoff. The restored signal stop is
            # already armed, so leaving it set would queue redundant persistence before a
            # first-tick protective close can physically dispatch.
            self.ctx._transition_stop = None
            if not pending:
                # The reconciled three-leg position proves the entry finished while the process
                # was down. Keep its exact stop active on the very first resumed tick instead of
                # treating that tick as a delayed fill and rebuilding a wider stop from its price.
                self._seed_pending = False
                self._reversal_pending = False
                self._pre_reversal_stop = None
                self._reversal_reference = None
            self.ctx.log(
                f"13L recovered exact trailing stop {self.stop:.2f} for "
                f"{'LONG' if self._direction > 0 else 'SHORT'} synthetic position"
            )
            self.ctx.schedule_contract_warm()
        elif restored and self._direction:
            self.ctx.set_desired(self._direction)

        if self._recovery_containment:
            if positions and not bool(getattr(raw_ctx, "order_pending", False)):
                await self.ctx.advance(datetime.now(IST), "13L restart containment")
            await self._save_checkpoint()
            return

        if not exposure:
            try:
                await self.ctx.load_contracts()
            except Exception as error:
                self.ctx.log(
                    f"13L contract warm-up deferred ({type(error).__name__}); "
                    "risk management remains active"
                )
            if restored and self._direction:
                await self.ctx.advance(datetime.now(IST), "restore 13L option direction")
        elif selected_exact:
            # Queue the exact snapshot into the unified writer so it also becomes the ordinary
            # checkpoint after a dispatch-first crash window.
            await self._save_checkpoint()

    async def on_tick(self, tick) -> None:
        if isinstance(self.ctx, SyntheticWeeklyOptionLegs):
            if self._recovery_containment:
                self.ctx.set_desired(0)
                await self.ctx.advance(tick.at, "13L restart containment")
                await self._save_checkpoint()
                return
            waiting_roll = self.ctx.roll_after is not None and not self.ctx._short_options()
            if not waiting_roll:
                await self.ctx.advance(tick.at)
            # The first adapter advance can fill the final short on this very tick. Arm the
            # order-bound stop before the signal engine evaluates that same price, so a gap
            # through the original stop reverses immediately instead of being widened.
            await self._finish_filled_transition()
            await NiftyTrailingReversalOptimized.on_tick(self, tick)
            await self.ctx.advance(tick.at)
            await self._finish_filled_transition()
            # Subscription rotation is useful background work, but never gets a runnable turn
            # ahead of a stop close or reversal order from this tick.
            self.ctx.schedule_preselection(tick.price)
            return
        await NiftyTrailingReversalOptimized.on_tick(self, tick)
        await self._finish_filled_transition()

    async def on_clock(self, now: datetime) -> None:
        if isinstance(self.ctx, SyntheticWeeklyOptionLegs) and self._recovery_containment:
            self.ctx.set_desired(0)
            await self.ctx.advance(now, "13L restart containment")
            await self._save_checkpoint()
            return
        await super().on_clock(now)
        await self._finish_filled_transition()

    async def _finish_filled_transition(self) -> None:
        """Install the order-bound NIFTY stop as soon as all synthetic legs are filled."""
        if not isinstance(self.ctx, SyntheticWeeklyOptionLegs):
            return
        direction = self.ctx._actual_direction()
        transition_stop = self.ctx._transition_stop
        if (
            direction not in (-1, 1)
            or direction != self.ctx.desired_direction
            or transition_stop is None
            or bool(getattr(self.ctx._ctx, "order_pending", False))
        ):
            return
        self.seeded = True
        self._direction = direction
        self.stop = transition_stop
        self._seed_pending = False
        self._reversal_pending = False
        self._pre_reversal_stop = None
        self._reversal_reference = None
        self.ctx._transition_stop = None
        await self._save_checkpoint()

    async def on_stop(self) -> None:
        try:
            await super().on_stop()
        finally:
            if isinstance(self.ctx, SyntheticWeeklyOptionLegs):
                await self.ctx.stop_checkpoint_writer()

    def submission_recovery_state(self) -> dict:
        if not isinstance(self.ctx, SyntheticWeeklyOptionLegs):
            raise RuntimeError("13L option recovery is unavailable outside live execution")
        return self.ctx.submission_recovery_state(self._checkpoint(), self._initial_stop)

    @classmethod
    def rules(cls, p: "NiftyAdaptivePremiumReset13LStrategy.Params") -> list[dict]:
        rules = NiftyTrailingReversalOptimized.rules.__func__(cls, p)
        for rule in rules:
            if rule["kind"] == "filter":
                rule["conditions"] += [
                    "Signals and stops use NIFTY index prices only",
                    "Use the current-week nearest listed 100-point ATM strike for both option legs",
                    "Buy the same-expiry option 800 points OTM on the sold-leg side as a margin hedge",
                    "If margin rejects the short, replace the hedge at 600 points OTM and retry",
                    "Validate fresh two-sided ATM and hedge quotes from streamed BBO before every entry order",
                    "After the hedge is held, use a crash-safe basket when available and ordered recoverable legs otherwise",
                ]
            elif rule["kind"] == "entry_long":
                rule["title"] = "LONG signal: buy ATM CE + sell ATM PE"
                rule["conditions"].append(
                    "Buy the PE margin hedge first, then buy the ATM call before selling the ATM put"
                )
            elif rule["kind"] == "entry_short":
                rule["title"] = "SHORT signal: buy ATM PE + sell ATM CE"
                rule["conditions"].append(
                    "Buy the CE margin hedge first, then buy the ATM put before selling the ATM call"
                )
            elif rule["kind"] == "risk":
                rule["conditions"] = [
                    condition.replace("0.1%", "0.10%").replace("0.4%", "0.40%")
                    for condition in rule["conditions"]
                ]
                rule["conditions"] += [
                    "There is no option-premium reset for a live synthetic pair",
                    "Keep the pair's strike and expiry until reversal or weekly rollover",
                    "The bought OTM hedge always matches the configured synthetic quantity",
                ]
            elif rule["kind"] == "exit":
                rule["conditions"] += [
                    "On reversal, cover the sold leg before closing bought legs, then select a fresh ATM pair",
                    "Close the ATM long next and release the OTM margin hedge last",
                    "At 15:10 on expiry day, or the previous NSE session for a holiday expiry, close and roll into the next weekly pair in the same session",
                ]
        return rules
