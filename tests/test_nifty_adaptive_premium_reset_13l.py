import asyncio
from copy import deepcopy
from datetime import date
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from app.brokers.base import Candle, OptionContract
from app.strategies.base import Tick
from app.strategies.backtest import Simulation
from app.strategies.builtin import nifty_adaptive_premium_reset_13l as adaptive_13l
from app.strategies.builtin.nifty_adaptive_premium_reset_13l import (
    NiftyAdaptivePremiumReset13LStrategy,
    StrictHundredStrikeWeeklyOptionLegs,
    SyntheticWeeklyOptionLegs,
)
from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import (
    NiftyTrailingReversalOptimizedITMOptionSeller,
    QuoteSnapshot,
)
from app.strategies.builtin.nifty_trailing_reversal_optimized import (
    IST,
    NiftyTrailingReversalOptimized,
)
from app.strategies.deployment import Deployment
from app.strategies.deployments import DEPLOYMENTS


def deployment(key):
    return next(value for value in DEPLOYMENTS if value.key == key)


class ExperimentalSignalReference(NiftyTrailingReversalOptimized):
    """Independent 0.10% signal reference for backtest-parity regression coverage."""

    name = "test_13l_signal_reference"
    initial_stop_pct = 0.1


EXPIRY = date(2026, 12, 8)
CE = "NSE:NIFTY26D0825000CE"
PE = "NSE:NIFTY26D0825000PE"
PUT_HEDGE = "NSE:NIFTY26D0824200PE"
CALL_HEDGE = "NSE:NIFTY26D0825800CE"
LIVE_AT = datetime(2026, 12, 4, 10, 0, tzinfo=IST)


class Live13LContext:
    def __init__(self, positions=None, *, state=None, recovery=None):
        self.position = 0
        self.positions = dict(positions or {})
        self.quantity = 65
        self.last_price = 25_000.0
        self.last_fill_price = None
        self.order_pending = False
        self.entry_order_pending = False
        self.strategy_state = deepcopy(state or {})
        self.recoverable_strategy_state = deepcopy(recovery)
        self.orders = []
        self.snapshots = []
        self.logs = []
        self.saved = []
        self.cancelled = []
        self.preselected = set()
        self.entry_limits = []
        self.strategy = None
        self.contract_metadata_error = None
        self.save_started = asyncio.Event()
        self.release_save = asyncio.Event()
        self.block_saves = False
        self.crash_safe_basket_available = False
        self.contracts = [
            OptionContract(f"NSE:NIFTY26D08{strike}{kind}", kind, float(strike), EXPIRY, 65)
            for strike in range(23_500, 26_501, 100)
            for kind in ("CE", "PE")
        ]

    async def option_contracts(self):
        if self.contract_metadata_error is not None:
            raise self.contract_metadata_error
        return self.contracts

    async def preselect_option_symbols(self, symbols):
        self.preselected = set(symbols)

    async def stream_executable_quote(self, symbol, side, _max_age):
        price = 20.0 if symbol in {PUT_HEDGE, CALL_HEDGE} else 200.0
        return QuoteSnapshot(
            price, LIVE_AT, "stream", bid=max(price - 1, 0.05), ask=price + 1,
        )

    async def save_strategy_state(self, state):
        self.save_started.set()
        if self.block_saves:
            await self.release_save.wait()
        self.strategy_state = deepcopy(state)
        self.saved.append(deepcopy(state))

    def _risk_increasing(self, symbol, delta):
        held = self.positions.get(symbol, 0)
        updated = held + delta
        return abs(updated) > abs(held) or held * updated < 0

    async def buy(self, quantity=None, reason=None, symbol=None, product=None,
                  option_price_guard=None, option_entry_limits=None):
        quantity = int(quantity or self.quantity)
        if self._risk_increasing(symbol, quantity) and self.strategy is not None:
            self.entry_limits.append(option_entry_limits)
            self.snapshots.append(self.strategy.submission_recovery_state())
        self.orders.append(("BUY", quantity, symbol, reason))
        updated = self.positions.get(symbol, 0) + quantity
        if updated:
            self.positions[symbol] = updated
        else:
            self.positions.pop(symbol, None)
        return SimpleNamespace(outcome="placed", message=None)

    async def sell(self, quantity=None, reason=None, symbol=None, product=None,
                   option_price_guard=None, option_entry_limits=None):
        quantity = int(quantity or self.quantity)
        if self._risk_increasing(symbol, -quantity) and self.strategy is not None:
            self.entry_limits.append(option_entry_limits)
            self.snapshots.append(self.strategy.submission_recovery_state())
        self.orders.append(("SELL", quantity, symbol, reason))
        updated = self.positions.get(symbol, 0) - quantity
        if updated:
            self.positions[symbol] = updated
        else:
            self.positions.pop(symbol, None)
        return SimpleNamespace(outcome="placed", message=None)

    async def cancel_pending_entry(self, reason):
        self.cancelled.append(reason)
        self.order_pending = False
        self.entry_order_pending = False

    def log(self, message):
        self.logs.append(message)


def strategy_state(direction=1, stop=24_975.0, *, hedge=PUT_HEDGE, pending=None):
    leg = {
        "recovery_version": 1,
        "desired_direction": direction,
        "active_strike": 25_000.0,
        "active_expiry": EXPIRY.isoformat(),
        "pair_ce": CE,
        "pair_pe": PE,
        "pair_hedge": hedge,
        "hedge_distance": 800.0,
        "obsolete_hedge_symbol": None,
        "replace_pair": False,
        "transition_stop": stop,
        "roll_after": None,
        "roll_expiry_after": None,
    }
    if pending is not None:
        leg["pending_entry"] = deepcopy(pending)
    return {
        "version": 1,
        "strategy": NiftyAdaptivePremiumReset13LStrategy.name,
        "bar_seconds": 300,
        "params": {"itm_points": 900.0},
        "seeded": True,
        "direction": direction,
        "stop": stop,
        "seed_pending": False,
        "reversal_pending": False,
        "pre_reversal_stop": None,
        "reversal_reference": None,
        "fill_bucket": None,
        "pending_trails": [],
        SyntheticWeeklyOptionLegs.state_key: leg,
    }


def live_strategy(ctx):
    strategy = NiftyAdaptivePremiumReset13LStrategy(
        NiftyAdaptivePremiumReset13LStrategy.Params(itm_points=900), ctx, 300,
    )
    ctx.strategy = strategy
    return strategy


def test_13l_strategy_keeps_signal_math_and_uses_synthetic_option_execution():
    old = NiftyTrailingReversalOptimizedITMOptionSeller
    new = NiftyAdaptivePremiumReset13LStrategy

    assert new.name == "nifty_adaptive_premium_reset_13l"
    assert new.legacy_checkpoint_names == ()
    assert new.initial_stop_pct == 0.1
    assert old.initial_stop_pct == 0.4
    assert "trailing_stop_pct" not in new.__dict__
    assert "cadence_minutes" not in new.__dict__
    assert new.trailing_stop_pct == old.trailing_stop_pct == 0.4
    assert new.cadence_minutes == old.cadence_minutes == 10
    assert new.timeframes == old.timeframes == ("5m",)
    assert new.option_legs_class is SyntheticWeeklyOptionLegs
    assert old.option_legs_class is not SyntheticWeeklyOptionLegs

    # Signal/bar math remains inherited. Live lifecycle hooks now add exact multi-leg recovery,
    # nonblocking persistence and restart containment around the same signal implementation.
    assert new.on_start is not old.on_start
    assert new.on_tick is not old.on_tick
    assert new.on_clock is not old.on_clock
    assert new.on_bar is old.on_bar
    assert new.on_backtest_candle is old.on_backtest_candle
    assert new.reconcile_option_positions is True
    assert new.resume_pending_option_entries is False
    assert new.low_latency_option_pricing is True
    assert new.low_latency_order_submission is True


def test_13l_stop_math_uses_point_one_initial_and_point_four_trail():
    strategy = NiftyAdaptivePremiumReset13LStrategy(
        NiftyAdaptivePremiumReset13LStrategy.Params(itm_points=900), object(), 300,
    )

    assert strategy._initial_stop(25_000, long=True) == pytest.approx(24_975)
    assert strategy._initial_stop(25_000, long=False) == pytest.approx(25_025)

    strategy.stop = 24_975
    strategy._ratchet(25_100, long=True)
    assert strategy.stop == pytest.approx(24_999.6)


def test_13l_each_entry_leg_has_an_immutable_complete_recovery_snapshot():
    async def scenario():
        ctx = Live13LContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        strategy.seeded = True
        strategy._direction = 1
        strategy.stop = 24_975.0
        strategy.ctx.set_desired(1)
        for _ in range(3):
            await strategy.ctx.advance(LIVE_AT, "initial LONG synthetic")
        snapshots = deepcopy(ctx.snapshots)
        await strategy.on_stop()
        return ctx, snapshots

    ctx, snapshots = asyncio.run(scenario())
    assert [
        snapshot[SyntheticWeeklyOptionLegs.state_key]["pending_entry"]["role"]
        for snapshot in snapshots
    ] == ["open_hedge", "open_atm_long", "open_atm_short"]
    assert [
        snapshot[SyntheticWeeklyOptionLegs.state_key]["pending_entry"]["side"]
        for snapshot in snapshots
    ] == ["BUY", "BUY", "SELL"]
    assert all(snapshot["stop"] == 24_975.0 for snapshot in snapshots)
    assert all(snapshot["direction"] == 1 for snapshot in snapshots)
    assert all(snapshot["strategy"] == NiftyAdaptivePremiumReset13LStrategy.name
               for snapshot in snapshots)
    assert snapshots[0][SyntheticWeeklyOptionLegs.state_key]["pending_entry"]["symbol"] == PUT_HEDGE
    assert snapshots[0][SyntheticWeeklyOptionLegs.state_key]["pending_entry"]["positions_before"] == {}
    assert snapshots[1][SyntheticWeeklyOptionLegs.state_key]["pending_entry"]["positions_before"] == {
        PUT_HEDGE: 65,
    }
    assert snapshots[2][SyntheticWeeklyOptionLegs.state_key]["pending_entry"]["positions_before"] == {
        PUT_HEDGE: 65,
        CE: 65,
    }
    # Later fills and checkpoint merges must not mutate the exact snapshot bound to the hedge.
    assert snapshots[0][SyntheticWeeklyOptionLegs.state_key]["pending_entry"]["role"] == "open_hedge"
    assert ctx.positions == {PUT_HEDGE: 65, CE: 65, PE: -65}
    assert len(ctx.entry_limits) == 3
    assert all(limit.stream_only for limit in ctx.entry_limits)
    assert all(limit.max_quote_age_ms == 2_000 for limit in ctx.entry_limits)
    assert all(limit.max_spread_points == 10 for limit in ctx.entry_limits)


def test_13l_partial_final_short_retries_only_the_unfilled_quantity():
    async def scenario():
        ctx = Live13LContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        ctx.positions.update({PUT_HEDGE: 65, CE: 65, PE: -30})
        strategy.seeded = True
        strategy._direction = 1
        strategy.stop = 24_975.0
        assert strategy.ctx._restore_synthetic(strategy_state())
        assert strategy.ctx.position == 0
        await strategy.ctx.advance(LIVE_AT, "complete partial ATM short")
        snapshot = deepcopy(ctx.snapshots[-1])
        await strategy.on_stop()
        return ctx, snapshot

    ctx, snapshot = asyncio.run(scenario())
    assert ctx.orders == [("SELL", 35, PE, "complete partial ATM short")]
    pending = snapshot[SyntheticWeeklyOptionLegs.state_key]["pending_entry"]
    assert pending["role"] == "open_atm_short"
    assert pending["quantity"] == 35
    assert pending["positions_before"][PE] == -30
    assert ctx.positions == {PUT_HEDGE: 65, CE: 65, PE: -65}


def test_13l_initial_seed_snapshot_calculates_a_recoverable_stop_before_dispatch():
    async def scenario():
        ctx = Live13LContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        strategy._seed_pending = True
        strategy.ctx.set_desired(1)
        await strategy.ctx.advance(LIVE_AT, "initial seed")
        snapshot = deepcopy(ctx.snapshots[0])
        await strategy.on_stop()
        return snapshot

    snapshot = asyncio.run(scenario())
    assert snapshot["seeded"] is True
    assert snapshot["seed_pending"] is False
    assert snapshot["direction"] == 1
    assert snapshot["stop"] == pytest.approx(24_975.0)
    assert snapshot[SyntheticWeeklyOptionLegs.state_key]["transition_stop"] == pytest.approx(
        24_975.0,
    )


def test_13l_final_seed_fill_installs_order_bound_stop_without_waiting_for_a_tick():
    async def scenario():
        ctx = Live13LContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        strategy._seed_pending = True
        strategy.ctx.set_desired(1)
        for _ in range(3):
            await strategy.ctx.advance(LIVE_AT, "initial seed")
        assert strategy.stop is None
        await strategy.on_clock(LIVE_AT)
        result = (strategy.seeded, strategy._direction, strategy.stop)
        await strategy.on_stop()
        return result

    assert asyncio.run(scenario()) == (True, 1, pytest.approx(24_975.0))


def test_13l_gap_after_final_seed_fill_uses_original_stop_before_repricing_tick():
    async def scenario():
        ctx = Live13LContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        strategy._seed_pending = True
        strategy.ctx.set_desired(1)
        for _ in range(3):
            await strategy.ctx.advance(LIVE_AT, "initial seed")
        await strategy.on_tick(
            Tick("NSE:NIFTY50-INDEX", 24_950.0, LIVE_AT + timedelta(seconds=1)),
        )
        result = (strategy._direction, strategy.stop)
        await strategy.on_stop()
        return ctx, result

    ctx, (direction, stop) = asyncio.run(scenario())
    assert direction == -1
    assert stop == pytest.approx(24_974.95)
    assert ctx.orders[3][:3] == ("BUY", 65, PE)


def test_13l_gap_tick_that_fills_final_short_uses_original_stop_immediately():
    async def scenario():
        ctx = Live13LContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        ctx.positions.update({PUT_HEDGE: 65, CE: 65})
        assert strategy.ctx._restore_synthetic(strategy_state())
        strategy._seed_pending = True
        strategy.ctx._transition_stop = 24_975.0
        await strategy.on_tick(
            Tick("NSE:NIFTY50-INDEX", 24_950.0, LIVE_AT + timedelta(seconds=1)),
        )
        result = (strategy._direction, strategy.stop, strategy._fill_bucket)
        await strategy.on_stop()
        return ctx, result

    ctx, (direction, stop, fill_bucket) = asyncio.run(scenario())
    assert direction == -1
    assert stop == pytest.approx(24_974.95)
    assert [(side, quantity, symbol) for side, quantity, symbol, _ in ctx.orders[:2]] == [
        ("SELL", 65, PE),
        ("BUY", 65, PE),
    ]
    assert fill_bucket == int((LIVE_AT + timedelta(seconds=1)).timestamp()) // 300


def test_13l_blocked_checkpoint_writer_does_not_delay_entry_dispatch():
    async def scenario():
        ctx = Live13LContext()
        ctx.block_saves = True
        strategy = live_strategy(ctx)
        await strategy.on_start()
        strategy.seeded = True
        strategy._direction = 1
        strategy.stop = 24_975.0
        strategy.ctx.set_desired(1)
        await asyncio.wait_for(
            strategy.ctx.advance(LIVE_AT, "latency-first entry"), timeout=1,
        )
        await asyncio.wait_for(ctx.save_started.wait(), timeout=1)
        assert ctx.orders == [("BUY", 65, PUT_HEDGE, "latency-first entry")]
        assert not ctx.release_save.is_set()
        ctx.release_save.set()
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.saved
    assert ctx.saved[-1][SyntheticWeeklyOptionLegs.state_key]["pair_hedge"] == PUT_HEDGE


def test_13l_broker_dispatch_starts_before_strategy_checkpoint_io():
    class YieldingDispatchContext(Live13LContext):
        def __init__(self):
            super().__init__()
            self.events = []

        async def buy(self, *args, **kwargs):
            self.events.append("broker_request_started")
            await asyncio.sleep(0)
            self.events.append("broker_request_dispatched")
            return await super().buy(*args, **kwargs)

        async def save_strategy_state(self, state):
            self.events.append("checkpoint_io_started")
            await super().save_strategy_state(state)

    async def scenario():
        ctx = YieldingDispatchContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        strategy.seeded = True
        strategy._direction = 1
        strategy.stop = 24_975.0
        strategy.ctx.set_desired(1)
        await strategy.ctx.advance(LIVE_AT, "dispatch first")
        await asyncio.wait_for(ctx.save_started.wait(), timeout=1)
        events = list(ctx.events)
        await strategy.on_stop()
        return events

    events = asyncio.run(scenario())
    assert events[:3] == [
        "broker_request_started",
        "broker_request_dispatched",
        "checkpoint_io_started",
    ]


def test_13l_stop_close_dispatches_before_reversal_checkpoint_io():
    class YieldingCloseContext(Live13LContext):
        def __init__(self):
            super().__init__(
                {CE: 65, PE: -65, PUT_HEDGE: 65}, state=strategy_state(),
            )
            self.events = []

        async def buy(self, *args, **kwargs):
            self.events.append("broker_close_started")
            await asyncio.sleep(0)
            self.events.append("broker_close_dispatched")
            return await super().buy(*args, **kwargs)

        async def save_strategy_state(self, state):
            self.events.append("checkpoint_io_started")
            await super().save_strategy_state(state)

    async def scenario():
        ctx = YieldingCloseContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        await strategy.on_tick(Tick("NSE:NIFTY50-INDEX", 24_970.0, LIVE_AT))
        await asyncio.wait_for(ctx.save_started.wait(), timeout=1)
        events = list(ctx.events)
        await strategy.on_stop()
        return events

    assert asyncio.run(scenario())[:3] == [
        "broker_close_started",
        "broker_close_dispatched",
        "checkpoint_io_started",
    ]


def test_13l_running_checkpoint_writer_cannot_consume_reversal_state_before_dispatch():
    class InFlightCheckpointContext(Live13LContext):
        def __init__(self):
            super().__init__(
                {CE: 65, PE: -65, PUT_HEDGE: 65}, state=strategy_state(),
            )
            self.events = []
            self.first_save_started = asyncio.Event()
            self.release_first_save = asyncio.Event()
            self.second_save_started = asyncio.Event()
            self.save_count = 0

        async def buy(self, *args, **kwargs):
            self.events.append("broker_close_started")
            self.release_first_save.set()
            await asyncio.sleep(0)
            self.events.append("broker_close_dispatched")
            return await super().buy(*args, **kwargs)

        async def save_strategy_state(self, state):
            self.save_count += 1
            if self.save_count == 1:
                self.first_save_started.set()
                await self.release_first_save.wait()
            else:
                self.events.append("reversal_checkpoint_started")
                self.second_save_started.set()
            await super().save_strategy_state(state)

    async def scenario():
        ctx = InFlightCheckpointContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        await strategy._save_checkpoint()
        await asyncio.wait_for(ctx.first_save_started.wait(), timeout=1)
        await strategy.on_tick(Tick("NSE:NIFTY50-INDEX", 24_970.0, LIVE_AT))
        await asyncio.wait_for(ctx.second_save_started.wait(), timeout=1)
        events = list(ctx.events)
        await strategy.on_stop()
        return events

    assert asyncio.run(scenario())[:3] == [
        "broker_close_started",
        "broker_close_dispatched",
        "reversal_checkpoint_started",
    ]


def test_13l_checkpoint_writer_drains_latest_merged_signal_and_leg_state():
    async def scenario():
        ctx = Live13LContext()
        ctx.block_saves = True
        strategy = live_strategy(ctx)
        await strategy.on_start()
        strategy.seeded = True
        strategy._direction = 1
        strategy.stop = 24_975.0
        strategy.ctx.set_desired(1)
        await strategy.ctx.advance(LIVE_AT, "initial LONG")
        await asyncio.wait_for(ctx.save_started.wait(), timeout=1)

        strategy.stop = 24_990.0
        await strategy._save_checkpoint()
        ctx.release_save.set()
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.saved[-1]["stop"] == 24_990.0
    leg = ctx.saved[-1][SyntheticWeeklyOptionLegs.state_key]
    assert leg["pair_ce"] == CE
    assert leg["pair_pe"] == PE
    assert leg["pair_hedge"] == PUT_HEDGE


def test_13l_stop_close_dispatches_while_checkpoint_storage_is_blocked():
    async def scenario():
        ctx = Live13LContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65}, state=strategy_state(),
        )
        ctx.block_saves = True
        strategy = live_strategy(ctx)
        await strategy.on_start()
        await strategy._save_checkpoint()
        await asyncio.wait_for(ctx.save_started.wait(), timeout=1)
        await asyncio.wait_for(
            strategy.on_tick(Tick("NSE:NIFTY50-INDEX", 24_970.0, LIVE_AT)),
            timeout=1,
        )
        assert ctx.orders[0][:3] == ("BUY", 65, PE)
        assert not ctx.release_save.is_set()
        ctx.release_save.set()
        await strategy.on_stop()

    asyncio.run(scenario())


def test_13l_complete_position_restores_exact_trailing_stop_without_widening():
    async def scenario():
        state = strategy_state(stop=24_990.0)
        ctx = Live13LContext({CE: 65, PE: -65, PUT_HEDGE: 65}, state=state)
        strategy = live_strategy(ctx)
        await strategy.on_start()
        result = (strategy.stop, strategy._direction, strategy._recovery_containment)
        await strategy.on_stop()
        return ctx, result

    ctx, (stop, direction, contained) = asyncio.run(scenario())
    assert stop == 24_990.0
    assert direction == 1
    assert contained is False
    assert ctx.orders == []
    assert any("recovered exact trailing stop 24990.00" in message for message in ctx.logs)


def test_13l_newer_durable_trail_beats_immutable_entry_snapshot_on_restart():
    pending = {
        "role": "open_atm_short",
        "symbol": PE,
        "side": "SELL",
        "quantity": 65,
        "positions_before": {PUT_HEDGE: 65, CE: 65},
        "targets": {CE: 65, PE: -65, PUT_HEDGE: 65},
    }

    async def scenario():
        durable = strategy_state(stop=24_990.0)
        exact = strategy_state(stop=24_975.0, pending=pending)
        ctx = Live13LContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65}, state=durable, recovery=exact,
        )
        strategy = live_strategy(ctx)
        await strategy.on_start()
        result = (strategy.stop, strategy._direction, strategy._recovery_containment)
        await strategy.on_stop()
        return result

    assert asyncio.run(scenario()) == (24_990.0, 1, False)


def test_13l_exact_stop_recovers_when_complete_durable_state_lost_its_stop():
    pending = {
        "role": "open_atm_short",
        "symbol": PE,
        "side": "SELL",
        "quantity": 65,
        "positions_before": {PUT_HEDGE: 65, CE: 65},
        "targets": {CE: 65, PE: -65, PUT_HEDGE: 65},
    }

    async def scenario():
        ctx = Live13LContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65},
            state=strategy_state(stop=None),
            recovery=strategy_state(stop=24_975.0, pending=pending),
        )
        strategy = live_strategy(ctx)
        await strategy.on_start()
        result = (strategy.stop, strategy._direction, strategy._recovery_containment)
        await strategy.on_stop()
        return ctx, result

    ctx, result = asyncio.run(scenario())
    assert result == (24_975.0, 1, False)
    assert ctx.orders == []


def test_13l_stale_same_symbol_durable_stop_cannot_widen_order_bound_stop():
    pending = {
        "role": "open_atm_short",
        "symbol": PE,
        "side": "SELL",
        "quantity": 65,
        "positions_before": {PUT_HEDGE: 65, CE: 65},
        "targets": {CE: 65, PE: -65, PUT_HEDGE: 65},
    }

    async def scenario():
        ctx = Live13LContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65},
            state=strategy_state(stop=24_750.0),
            recovery=strategy_state(stop=24_975.0, pending=pending),
        )
        strategy = live_strategy(ctx)
        await strategy.on_start()
        result = (strategy.stop, strategy._direction, strategy._recovery_containment)
        await strategy.on_stop()
        return result

    assert asyncio.run(scenario()) == (24_975.0, 1, False)


def test_13l_safe_restart_warms_contracts_and_stream_subscriptions_in_background(monkeypatch):
    class SessionDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return LIVE_AT.astimezone(tz)

    monkeypatch.setattr(adaptive_13l, "datetime", SessionDateTime)

    async def scenario():
        contracts_started = asyncio.Event()
        release_contracts = asyncio.Event()
        subscriptions_ready = asyncio.Event()

        class BackgroundWarmupContext(Live13LContext):
            async def option_contracts(self):
                contracts_started.set()
                await release_contracts.wait()
                return await super().option_contracts()

            async def preselect_option_symbols(self, symbols):
                await super().preselect_option_symbols(symbols)
                subscriptions_ready.set()

        ctx = BackgroundWarmupContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65}, state=strategy_state(),
        )
        strategy = live_strategy(ctx)
        try:
            await asyncio.wait_for(strategy.on_start(), timeout=1)
            await asyncio.wait_for(contracts_started.wait(), timeout=1)
            assert ctx.preselected == set()

            release_contracts.set()
            await asyncio.wait_for(subscriptions_ready.wait(), timeout=1)
            assert {CE, PE, PUT_HEDGE, CALL_HEDGE}.issubset(ctx.preselected)
        finally:
            release_contracts.set()
            await strategy.on_stop()

    asyncio.run(scenario())


def test_13l_exhausted_same_day_contract_cache_refreshes_newly_listed_week():
    async def scenario():
        ctx = Live13LContext()
        legs = SyntheticWeeklyOptionLegs(ctx)
        expired = OptionContract(
            "NSE:NIFTY26D0125000CE", "CE", 25_000.0, date(2026, 12, 1), 65,
        )
        legs.contracts_by_symbol = {expired.symbol: expired}
        legs._contracts_loaded_on = datetime.now(IST).date()
        assert await legs._select_pair(LIVE_AT) is None
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        pair = await legs._select_pair(LIVE_AT)
        await legs.stop_checkpoint_writer()
        return pair

    ce, pe = asyncio.run(scenario())
    assert (ce.symbol, pe.symbol) == (CE, PE)


def test_13l_recovered_stop_is_active_on_the_first_resumed_tick():
    async def scenario():
        ctx = Live13LContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65},
            state=strategy_state(stop=24_990.0),
        )
        strategy = live_strategy(ctx)
        await strategy.on_start()
        await strategy.on_tick(
            Tick("NSE:NIFTY50-INDEX", 24_985.0, LIVE_AT),
        )
        await strategy.on_stop()
        return ctx

    ctx = asyncio.run(scenario())
    assert ctx.orders[0][:3] == ("BUY", 65, PE)


def test_13l_missing_stop_flattens_short_first_without_contract_metadata():
    async def scenario():
        state = strategy_state(stop=None)
        ctx = Live13LContext({CE: 65, PE: -65, PUT_HEDGE: 65}, state=state)
        ctx.contract_metadata_error = RuntimeError("contract service unavailable")
        strategy = live_strategy(ctx)
        await strategy.on_start()
        for _ in range(3):
            if not ctx.positions:
                break
            await strategy.on_clock(LIVE_AT)
        await strategy.on_stop()
        return ctx, strategy._recovery_containment

    ctx, contained = asyncio.run(scenario())
    assert contained is True
    assert [(side, symbol) for side, _, symbol, _ in ctx.orders] == [
        ("BUY", PE),
        ("SELL", CE),
        ("SELL", PUT_HEDGE),
    ]
    assert ctx.positions == {}
    assert not any("contract warm-up" in message for message in ctx.logs)


def test_13l_containment_dispatches_flatten_before_any_contract_or_stream_warmup():
    class PriorityContext(Live13LContext):
        def __init__(self):
            super().__init__(
                {CE: 65, PE: -65, PUT_HEDGE: 65}, state=strategy_state(stop=None),
            )
            self.events = []

        async def option_contracts(self):
            self.events.append("contract_warm_started")
            return await super().option_contracts()

        async def preselect_option_symbols(self, symbols):
            self.events.append("stream_warm_started")
            return await super().preselect_option_symbols(symbols)

        async def buy(self, *args, **kwargs):
            self.events.append("flatten_started")
            await asyncio.sleep(0)
            self.events.append("flatten_dispatched")
            return await super().buy(*args, **kwargs)

    async def scenario():
        ctx = PriorityContext()
        strategy = live_strategy(ctx)
        await strategy.on_start()
        await strategy.on_clock(LIVE_AT)
        events = list(ctx.events)
        await strategy.on_stop()
        return events

    assert asyncio.run(scenario())[:2] == ["flatten_started", "flatten_dispatched"]


def test_13l_containment_stays_disabled_after_flatten_and_second_restart():
    async def scenario():
        unsafe = strategy_state(stop=None)
        first_ctx = Live13LContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65}, state=unsafe,
        )
        first = live_strategy(first_ctx)
        await first.on_start()
        for _ in range(4):
            if not first_ctx.positions:
                break
            await first.on_clock(LIVE_AT)
        await first.on_stop()
        persisted = deepcopy(first_ctx.strategy_state)

        second_ctx = Live13LContext(state=persisted)
        second = live_strategy(second_ctx)
        await second.on_start()
        await second.on_clock(LIVE_AT)
        result = (
            second._recovery_containment,
            list(second_ctx.orders),
            deepcopy(second_ctx.positions),
        )
        await second.on_stop()
        return persisted, result

    persisted, result = asyncio.run(scenario())
    assert persisted["recovery_containment"] is True
    assert persisted[SyntheticWeeklyOptionLegs.state_key]["desired_direction"] == 0
    assert result == (True, [], {})


def test_13l_pending_entry_uses_exact_state_then_cancels_and_contains():
    pending = {
        "role": "open_atm_long",
        "symbol": PE,
        "side": "BUY",
        "quantity": 65,
        "positions_before": {CALL_HEDGE: 65},
        "targets": {CE: -65, PE: 65, CALL_HEDGE: 65},
    }

    async def scenario():
        exact = strategy_state(-1, 25_025.0, hedge=CALL_HEDGE, pending=pending)
        stale = strategy_state(1, 24_975.0)
        ctx = Live13LContext({CALL_HEDGE: 65}, state=stale, recovery=exact)
        ctx.order_pending = True
        ctx.entry_order_pending = True
        strategy = live_strategy(ctx)
        await strategy.on_start()
        if ctx.positions:
            await strategy.on_clock(LIVE_AT)
        result = (strategy._direction, strategy.stop, strategy._recovery_containment)
        await strategy.on_stop()
        return ctx, result

    ctx, (direction, stop, contained) = asyncio.run(scenario())
    assert (direction, stop, contained) == (-1, 25_025.0, True)
    assert len(ctx.cancelled) == 1
    assert [(side, symbol) for side, _, symbol, _ in ctx.orders] == [
        ("SELL", CALL_HEDGE),
    ]
    assert not any(symbol in {CE, PE} for _, _, symbol, _ in ctx.orders)


def test_13l_pending_exit_keeps_durable_stop_and_never_cancels_it():
    stale_pending = {
        "role": "open_atm_short",
        "symbol": CE,
        "side": "SELL",
        "quantity": 65,
        "positions_before": {CALL_HEDGE: 65, PE: 65},
        "targets": {CE: -65, PE: 65, CALL_HEDGE: 65},
    }

    async def scenario():
        durable = strategy_state(1, 24_990.0)
        stale_exact = strategy_state(-1, 25_025.0, hedge=CALL_HEDGE,
                                     pending=stale_pending)
        ctx = Live13LContext(
            {CE: 65, PE: -65, PUT_HEDGE: 65},
            state=durable,
            recovery=stale_exact,
        )
        ctx.order_pending = True
        ctx.entry_order_pending = False
        strategy = live_strategy(ctx)
        await strategy.on_start()
        result = (strategy._direction, strategy.stop, strategy._recovery_containment)
        await strategy.on_stop()
        return ctx, result

    ctx, result = asyncio.run(scenario())
    assert result == (1, 24_990.0, False)
    assert ctx.cancelled == []
    assert ctx.orders == []


def test_13l_malformed_synthetic_restore_is_atomic():
    ctx = Live13LContext()
    good = strategy_state()
    legs = SyntheticWeeklyOptionLegs(ctx, strategy_state=good)
    before = (
        legs.desired_direction,
        legs.active_strike,
        legs.active_expiry,
        legs.pair_ce,
        legs.pair_pe,
        legs.pair_hedge,
        dict(legs._restored_pair_symbols),
    )
    malformed = deepcopy(good)
    malformed[SyntheticWeeklyOptionLegs.state_key]["active_expiry"] = "not-a-date"

    assert legs._restore_synthetic(malformed) is False
    assert (
        legs.desired_direction,
        legs.active_strike,
        legs.active_expiry,
        legs.pair_ce,
        legs.pair_pe,
        legs.pair_hedge,
        dict(legs._restored_pair_symbols),
    ) == before


def test_13l_backtest_trades_exactly_match_point_one_signal_reference():
    first = datetime(2026, 11, 2, 9, 15, tzinfo=IST)
    candles = [
        Candle(first, 24_950, 25_000, 24_900, 24_980),
        # The initial LONG fills at 25,000. Its 0.10% stop at 24,975 is hit intrabar.
        Candle(first + timedelta(minutes=5), 25_000, 25_020, 24_950, 24_960),
        # The next candle gaps above the SHORT stop, so historical replay uses 25,050.
        Candle(first + timedelta(minutes=10), 25_050, 25_060, 25_010, 25_030),
        Candle(first + timedelta(minutes=15), 25_030, 25_100, 25_020, 25_090),
        Candle(first + timedelta(minutes=20), 25_090, 25_100, 25_000, 25_010),
    ]

    async def replay(strategy, params):
        candidate = Deployment(
            key=f"test-{strategy.name}",
            strategy=strategy,
            symbol="NSE:NIFTY50-INDEX",
            timeframe="5m",
            params=params,
            quantity=65,
            max_order_qty=1_800,
            max_position=1_800,
            max_orders_per_day=100,
            backtest_fixed_quantity=65,
        )
        simulation = Simulation(candidate, candidate.symbol, "5m", daily=[])
        await simulation.run(candles)
        return [
            (
                trade.direction,
                trade.entry_at,
                trade.entry_price,
                trade.exit_at,
                trade.exit_price,
                trade.quantity,
            )
            for trade in simulation.trades
        ]

    reference = asyncio.run(replay(
        ExperimentalSignalReference,
        ExperimentalSignalReference.Params(),
    ))
    strategy = asyncio.run(replay(
        NiftyAdaptivePremiumReset13LStrategy,
        NiftyAdaptivePremiumReset13LStrategy.Params(itm_points=900),
    ))
    previous = asyncio.run(replay(
        NiftyTrailingReversalOptimizedITMOptionSeller,
        NiftyTrailingReversalOptimizedITMOptionSeller.Params(itm_points=900),
    ))

    assert strategy == reference
    assert strategy != previous


def test_13l_rules_describe_synthetic_pair_no_premium_reset_and_existing_hedge():
    strategy = NiftyAdaptivePremiumReset13LStrategy
    rules = strategy.rules(strategy.Params(itm_points=900))
    filters = next(rule for rule in rules if rule["kind"] == "filter")["conditions"]
    risk = next(rule for rule in rules if rule["kind"] == "risk")["conditions"]
    exits = next(rule for rule in rules if rule["kind"] == "exit")["conditions"]

    assert any("0.10% from the fill" in condition for condition in risk)
    assert any("0.40% behind the completed close" in condition for condition in risk)
    assert any("100-point ATM strike" in condition for condition in filters)
    assert any("800 points OTM" in condition for condition in filters)
    assert any("600 points OTM" in condition for condition in filters)
    assert any("fresh two-sided ATM and hedge quotes" in condition for condition in filters)
    assert any("previous NSE session" in condition and "same session" in condition
               for condition in exits)
    assert any("no option-premium reset" in condition for condition in risk)
    assert any("strike and expiry until reversal or weekly rollover" in condition
               for condition in risk)


def test_13l_deployment_is_separate_editable_quantity_and_old_seller_is_unchanged():
    new = deployment("nifty-adaptive-premium-reset-13l")
    old = deployment("nifty-percentage-reversal-optimized-option-seller")

    assert new.label == "13 L strategy"
    assert new.strategy is NiftyAdaptivePremiumReset13LStrategy
    assert new.symbol == old.symbol == "NSE:NIFTY50-INDEX"
    assert new.timeframe == old.timeframe == "5m"
    assert new.params.itm_points == old.params.itm_points == 900
    assert new.quantity == new.backtest_fixed_quantity == 65
    assert new.max_order_qty == new.max_position == 1_800
    assert new.max_orders_per_day == 200
    assert not new.strategy.capital_sizing

    assert old.label == "NIFTY Adaptive Premium Reset Seller"
    assert old.strategy is NiftyTrailingReversalOptimizedITMOptionSeller
    assert old.quantity == old.backtest_fixed_quantity == 65
    assert old.max_order_qty == old.max_position == 1_800
    assert old.max_orders_per_day == 100
    assert old.strategy.initial_stop_pct == 0.4


@pytest.mark.parametrize(
    ("starting_position", "stop", "gap_price", "side", "ending_position", "new_stop"),
    [
        (65, 24_975, 24_500, "SELL", -65, 24_524.5),
        (-65, 25_025, 25_500, "BUY", 65, 25_474.5),
    ],
)
def test_13l_0915_gap_through_stop_reverses_from_the_first_tradable_tick(
    starting_position, stop, gap_price, side, ending_position, new_stop,
):
    class SignalContext:
        def __init__(self):
            self.position = starting_position
            self.quantity = 65
            self.tick_size = None
            self.order_pending = False
            self.last_fill_price = None
            self.orders = []

        async def buy(self, quantity=None, reason=None):
            quantity = quantity or self.quantity
            self.position += quantity
            self.orders.append(("BUY", quantity, reason))

        async def sell(self, quantity=None, reason=None):
            quantity = quantity or self.quantity
            self.position -= quantity
            self.orders.append(("SELL", quantity, reason))

    ctx = SignalContext()
    strategy = NiftyAdaptivePremiumReset13LStrategy(
        NiftyAdaptivePremiumReset13LStrategy.Params(itm_points=900), ctx, 300,
    )
    day = datetime(2026, 11, 20, tzinfo=IST)

    async def gap():
        await strategy.on_start()
        strategy.stop = stop
        # Pre-open values beyond the stop must not trigger an untradeable order.
        await strategy.on_tick(Tick("NSE:NIFTY50-INDEX", gap_price,
                                    day.replace(hour=9, minute=14, second=59)))
        assert not ctx.orders
        await strategy.on_tick(Tick("NSE:NIFTY50-INDEX", gap_price,
                                    day.replace(hour=9, minute=15)))

    asyncio.run(gap())

    assert ctx.orders[0][:2] == (side, 130)
    assert ctx.position == ending_position
    assert strategy.stop == pytest.approx(new_stop)
