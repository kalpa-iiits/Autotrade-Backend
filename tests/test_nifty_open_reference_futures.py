import asyncio
from datetime import datetime, time, timedelta
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.brokers import base as broker_base
from app.brokers.base import Candle, Depth
from app.core import broker_service
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Product, Side
from app.strategies import runner as runner_module
from app.strategies.base import Tick
from app.strategies.builtin import nifty_open_reference_futures as opening
from app.strategies.builtin.nifty_open_reference_futures_tp50 import NiftyPreopenOptionReferenceTP50
from app.strategies.deployment import Deployment
from tests.conftest import run, runtime
from tests.test_strategies import AUTH, by_key, deploy, start_strategy


DAY = datetime(2026, 12, 10, tzinfo=opening.IST)
REFERENCE_AT = DAY.replace(hour=9, minute=20)


def flat_minute_history(at, close):
    prior = at.replace(hour=13, minute=0, second=0, microsecond=0) - timedelta(days=1)
    opening = at.replace(hour=9, minute=15, second=0, microsecond=0)
    starts = [prior + timedelta(minutes=i) for i in range(100)]
    starts += [opening + timedelta(minutes=i) for i in range(375)]
    return [Candle(start, close, close, close, close) for start in starts]


async def prime_ema(rule, at):
    rule._refresh_reference(at)
    if rule._ema_task is not None:
        await rule._ema_task


class Context:
    symbol = "NSE:NIFTY26DECFUT"
    broker_name = "fyers"
    quantity = lot_size = 65
    dropped_ticks = 0
    entry_orders_available = True
    reconciliation_error = None

    def __init__(self):
        self.position = 0
        self.entry_fill_at = None
        self.order_pending = False
        self.fill = None
        self.hold_close = False
        self.orders = []
        self.pending_order_symbols = set()
        self.recoverable_strategy_state = None
        self.history = AsyncMock(return_value=flat_minute_history(DAY, 25_000))

    @property
    def positions(self):
        return {self.symbol: self.position} if self.position else {}

    def log(self, *args, **kwargs):
        pass

    def start_execution_trace(self, *args, **kwargs):
        pass

    def symbol_entry_fill(self, symbol):
        return self.fill

    async def buy(self, quantity, reason, *, product, submit_before):
        assert not self.order_pending and not self.position and quantity > 0
        assert product == Product.DELIVERY and submit_before.time() == time(15, 0)
        self.orders.append(("entry", quantity))
        self.position = quantity
        self.fill = (25_001.10, 0)

    async def close_position(self, symbol, quantity, reason, *, product):
        assert symbol == self.symbol and quantity == self.position and product == Product.DELIVERY
        self.orders.append(("close", reason))
        if self.hold_close:
            self.order_pending = True
        else:
            self.position = 0
            self.fill = None

    async def cancel_symbol_entry(self, symbol, reason):
        self.orders.append(("cancel", reason))


def tick(price, minute=20, second=0, *, hour=9, traded=None):
    at = DAY.replace(hour=hour, minute=minute, second=second)
    return Tick(Context.symbol, price, at, traded_epoch=int((traded or at).timestamp()))


def strategy(monkeypatch, ctx, start=None):
    monkeypatch.setattr(opening, "utcnow", lambda: start or DAY.replace(hour=9, minute=19))
    return opening.NiftyOpenReferenceFutures(opening.NiftyOpenReferenceFutures.Params(), ctx)


@pytest.mark.parametrize("strategy_type", [
    NiftyPreopenOptionReferenceTP50,
    opening.NiftyPreopenOptionReference,
])
@pytest.mark.parametrize("legacy_checkpoint", [False, True])
def test_option_reference_rolls_on_completed_candles_and_recovers(monkeypatch, strategy_type, legacy_checkpoint):
    now = [DAY.replace(hour=9, minute=14)]
    monkeypatch.setattr(opening, "utcnow", lambda: now[0])
    monkeypatch.setattr(opening, "monotonic_ns", lambda: 1_000_000_000)

    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500CE"
    ctx.strategy_state = {"selection_day": DAY.date().isoformat(), "contract": ctx.symbol}
    ctx.orders_today = 0
    ctx.auto_option_entry_enabled = True
    ctx.buy = AsyncMock()
    ctx.checkpoint_in_background = lambda state: setattr(ctx, "strategy_state", state)
    history = [c for c in flat_minute_history(DAY, 200) if c.start < REFERENCE_AT]
    history += [Candle(REFERENCE_AT, 250.5, 250.5, 250.5, 250.5)]
    ctx.history.return_value = history

    async def publish(rule, price):
        now[0] += timedelta(milliseconds=50)
        await rule.on_tick(Tick(rule.ctx.symbol, price, now[0], 1_000_000_000, int(now[0].timestamp())))

    async def run():
        active = strategy_type(strategy_type.Params(), ctx)
        await active.on_start()
        now[0] = DAY.replace(hour=9, minute=15)
        await publish(active, 220)
        ctx.history.assert_not_awaited()
        now[0] = REFERENCE_AT
        await prime_ema(active, now[0])
        await publish(active, 169)
        assert ctx.strategy_state["opening_reference"] == 20_000
        ctx.history.assert_awaited_once_with("1", days=7)

        now[0] = REFERENCE_AT + timedelta(minutes=1)
        ctx.history.return_value = history[:-1]
        await publish(active, 200.50)
        await prime_ema(active, now[0])
        await publish(active, 205)
        ctx.buy.assert_not_awaited()
        assert ctx.strategy_state["opening_reference"] == 20_000

        ctx.history.return_value = history
        now[0] += timedelta(seconds=5)
        await prime_ema(active, now[0])
        await active.on_clock(now[0])
        assert ctx.strategy_state["opening_reference"] == 20_100
        ctx.history.assert_awaited_with("1", days=0)

        if legacy_checkpoint:
            ctx.strategy_state.pop("reference_ema")
            ctx.strategy_state.pop("reference_ema_minute")
        restarted = strategy_type(strategy_type.Params(), ctx)
        await restarted.on_start()
        await publish(restarted, 201.45)
        ctx.buy.assert_not_awaited()
        await publish(restarted, 201.50)
        if legacy_checkpoint:
            ctx.buy.assert_not_awaited()
        else:
            ctx.buy.assert_awaited_once()

    asyncio.run(run())


def test_price_drop_keeps_long_open_until_target(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await prime_ema(rule, REFERENCE_AT)
        before_reference = DAY.replace(hour=9, minute=19, second=59)
        await rule.on_tick(tick(24_980, traded=before_reference))
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(24_900, second=2))
        assert ctx.position == 65
        assert ctx.orders == [("entry", 65)]
        await rule.on_tick(tick(25_101.10, second=3))
        assert ctx.position == 0
        assert ctx.orders == [("entry", 65), ("close", "100-point target")]

    asyncio.run(run())


def opening_execution_context(*, stream_depth=None, rest_depth=None, limits=None):
    limits = limits if limits is not None else {"old-stop": 140}
    inst = SimpleNamespace(
        id=8, account_id=1, symbol="NSE:NIFTY26DEC24500PE", tick_size=0.05,
        entry_order_id="our-buy", opening_reentry=None, strategy_state={},
        broker_stop_limits=limits, pending_order_ids=set(limits), filled={},
        opening_pending_sell_remaining={order_id: 65 for order_id in limits},
        opening_pending_buy_ids=set(), unknown_submission_ids=set(), position=65 * len(limits),
    )
    runner = SimpleNamespace(
        settings=SimpleNamespace(option_exit_stream_bbo_max_age=0.25, opening_option_exit_limit_buffer_pct=2),
        _stream_depth=AsyncMock(return_value=stream_depth),
        _depth=AsyncMock(return_value=rest_depth),
        _cancel_unfilled=AsyncMock(return_value=True),
        _opening_order_reconciliation_block=Mock(return_value=None),
        request=AsyncMock(),
        accounts=SimpleNamespace(publish=AsyncMock()),
        _strategy_checkpoints={},
        _order_closing={(inst.account_id, order_id): True for order_id in limits},
    )
    runner.checkpoint_in_background = lambda *args, **kwargs: runner_module.StrategyRunner.checkpoint_in_background(
        runner, *args, **kwargs,
    )

    async def save(instance, state):
        instance.strategy_state = state

    runner.save_strategy_state = AsyncMock(side_effect=save)
    runner._opening_unreserved_sell_quantity = lambda inst: runner_module.StrategyRunner._opening_unreserved_sell_quantity(
        runner, inst,
    )
    runner._pending_orders_for = lambda inst, symbol: sorted(inst.pending_order_ids)
    return runner_module.StrategyContext(runner, inst)


@pytest.mark.parametrize("rest_bid, fallback_limit", [(139, 136.20), (139.95, 137.15), (140, None), (None, None)])
def test_stop_replacement_checks_rest_when_stream_has_no_fresh_bid(rest_bid, fallback_limit):
    depth = Depth(bid=rest_bid, ask=141, source="rest") if rest_bid is not None else None
    ctx = opening_execution_context(rest_depth=depth)
    cancelled = fallback_limit is not None
    assert asyncio.run(ctx.release_broker_stop("1-point stop", bid_below_limit=True)) is cancelled
    ctx._runner._depth.assert_awaited_once_with(1, ctx.symbol, stream_max_age=0.25)
    assert ctx._runner._cancel_unfilled.await_count == int(cancelled)
    if cancelled:
        assert ctx.opening_exit_intent["fallback_limit"] == fallback_limit


def test_overlap_replaces_only_stranded_old_stop():
    ctx = opening_execution_context(
        stream_depth=Depth(bid=139.50, ask=140, source="stream"),
        limits={"old-a": 140, "old-b": 139, "new": 142},
    )
    assert asyncio.run(ctx.release_broker_stop("1-point stop", bid_below_limit=True,
                                               order_ids=("old-a", "old-b")))
    ctx._runner._cancel_unfilled.assert_awaited_once_with(
        ctx._inst, "old-a", "1-point stop", require_opening_exit_clear=True,
    )


@pytest.mark.parametrize("reason", ["50-point target", "100-point target", "15:29:30 IST square-off"])
def test_native_stop_release_needs_a_fresh_bid_and_durable_replacement_limit(reason):
    ctx = opening_execution_context(stream_depth=Depth(bid=199, ask=200, source="stream", age_ms=900))

    async def exercise():
        assert not await ctx.release_broker_stop(reason, bid_below_limit=False)
        ctx._runner._cancel_unfilled.assert_not_awaited()
        ctx._runner.save_strategy_state.assert_not_awaited()

        ctx._runner._depth.return_value = Depth(bid=200, ask=201, source="rest")
        original_save = ctx._runner.save_strategy_state.side_effect

        async def failed_save(*args):
            raise OSError("database unavailable")

        ctx._runner.save_strategy_state.side_effect = failed_save
        assert not await ctx.release_broker_stop(reason, bid_below_limit=False)
        ctx._runner._cancel_unfilled.assert_not_awaited()
        ctx._runner.save_strategy_state.side_effect = original_save

        async def cancel(*args, **kwargs):
            assert ctx.opening_exit_intent["fallback_limit"] == 196.0
            assert ctx.opening_exit_intent["reason"] == reason
            ctx._inst.broker_stop_limits.clear()
            return True

        ctx._runner._cancel_unfilled.side_effect = cancel
        assert await ctx.release_broker_stop(reason, bid_below_limit=False)
        ctx.checkpoint_in_background({"opening_reference": 15_000, "opening_exit_intent": None})
        await ctx._runner._strategy_checkpoints[ctx._inst.id]
        assert ctx.opening_exit_intent["entry_order_id"] == "our-buy"
        assert ctx.strategy_state["opening_reference"] == 15_000
        await ctx.close_position(ctx.symbol, 65, reason)
        assert ctx._runner.request.await_args.kwargs["opening_exit_fallback_limit"] == 196.0
        ctx._inst.entry_order_id = "later-buy"
        assert ctx.opening_exit_intent is None
        await ctx.close_position(ctx.symbol, 65, reason)
        assert "opening_exit_fallback_limit" not in ctx._runner.request.await_args.kwargs

    asyncio.run(exercise())


def test_flat_old_cohort_does_not_clear_an_unacknowledged_overlap_buy():
    ctx = opening_execution_context(limits={})
    inst = ctx._inst
    inst.position = 0
    inst.pending_order_ids = inst.unknown_submission_ids = set()
    inst.opening_reentry = runner_module.OpeningOptionReentry(("old-stop",), "new-client-id")

    assert not ctx.complete_opening_reentry()
    assert not ctx.clear_flat_opening_reentry()
    assert ctx.opening_reentry.client_order_id == "new-client-id"


@pytest.mark.parametrize("variant", [opening.NiftyPreopenOptionReference, NiftyPreopenOptionReferenceTP50])
def test_restarted_leg_resumes_owned_target(monkeypatch, variant):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500CE"
    ctx.strategy_state = {"selection_day": DAY.date().isoformat(), "contract": ctx.symbol,
                          "reference_ema": 149.0, "reference_ema_minute": int(REFERENCE_AT.timestamp())}
    ctx.orders_today, ctx.position = 1, 65
    ctx.fill = (150.0, 0)
    ctx.async_opening_option_orders = True
    ctx.opening_exit_intent = {"reason": f"{variant.target_points}-point target"}
    ctx.persist_opening_exit_intent = AsyncMock()
    ctx.close_position = AsyncMock()
    actions = []
    ctx.start_opening_exit_action = lambda action, *args: actions.append(action(*args))
    now = DAY.replace(hour=9, minute=21)
    monkeypatch.setattr(opening, "utcnow", lambda: now)
    rule = variant(variant.Params(), ctx)

    async def exercise():
        await rule.on_start()
        await rule.on_clock(now)
        await actions.pop()

    asyncio.run(exercise())
    ctx.close_position.assert_awaited_once_with(
        ctx.symbol, 65, ctx.opening_exit_intent["reason"], product=Product.DELIVERY,
    )
    ctx.persist_opening_exit_intent.assert_awaited_once_with(ctx.opening_exit_intent["reason"])


@pytest.mark.parametrize(("bid", "position_error", "cancelled"), [
    (139.95, None, True), (140, None, False), (139.95, "position mismatch", False),
])
def test_unmodifiable_exit_is_cancelled_only_with_fresh_worse_bid_and_owned_position(
    bid, position_error, cancelled,
):
    symbol = "NSE:NIFTY26DEC24500PE"
    order = Order(id="old-exit", symbol=symbol, side=Side.SELL, order_type=OrderType.LIMIT,
                  quantity=130, filled_quantity=65, limit_price=140)
    inst = SimpleNamespace(id=2, account_id=1, symbol=symbol, position=65, tick_size=0.05,
                           strategy=SimpleNamespace(opening_fallback_exit_reason="1-point stop"),
                           unknown_submission_ids=set(), pending_order_ids={order.id},
                           opening_reentry=None, strategy_state={})
    runner = SimpleNamespace(
        running={inst.id: inst}, _order_instances={(inst.account_id, order.id): inst},
        settings=SimpleNamespace(option_exit_stream_bbo_max_age=0.25, opening_option_exit_limit_buffer_pct=2),
        _opening_order_reconciliation_block=Mock(return_value=position_error),
        _stream_depth=AsyncMock(return_value=Depth(bid=bid, ask=141, source="stream")),
        _depth=AsyncMock(return_value=None),
        _cancel_unfilled=AsyncMock(return_value=True),
    )
    ctx = inst.strategy.ctx = runner_module.StrategyContext(runner, inst)
    ctx.persist_opening_exit_intent = AsyncMock(return_value=True)
    service = SimpleNamespace(recovery_orderbook=AsyncMock(return_value=[order]))
    result = asyncio.run(runner_module.StrategyRunner._cancel_unmodifiable_opening_exit(
        runner, inst, order.id, service,
    ))
    assert result is cancelled
    assert runner._cancel_unfilled.await_count == int(cancelled)
    assert ctx.persist_opening_exit_intent.await_count == int(cancelled)


def test_reentry_trace_preserves_pre_flat_detection_time(monkeypatch):
    cfg = runner_module.StrategyInstance(id=1, account_id=1, symbol=Context.symbol)
    inst = runner_module.RunningInstance(cfg)
    ctx = runner_module.StrategyContext(None, inst)
    inst.position = 65
    exit_trace = runner_module.ExecutionTrace(900_000_000, {"phase": "exit"})
    inst.execution_trace = exit_trace
    received = DAY.replace(hour=9, minute=21)
    reclaim = Tick(cfg.symbol, 151.0, received, 1_000_000_000)
    monkeypatch.setattr(runner_module, "monotonic_ns", lambda: 1_001_000_000)

    ctx.capture_reentry_trigger(reclaim)
    assert inst.execution_trace is exit_trace
    inst.position = 0
    monkeypatch.setattr(runner_module, "monotonic_ns", lambda: 1_150_000_000)
    assert ctx.use_reentry_trigger(reclaim)
    assert inst.execution_trace.values["tick_to_trigger_detected_ms"] == 1.0
    assert inst.execution_trace.decision_ns == 1_001_000_000
    assert inst.execution_trace.values["reentry_trigger_target_met"] is True
    assert inst.reentry_triggers_measured == 1
    assert inst.reentry_triggers_at_or_over_2ms == 0

    exactly_at_target = Tick(cfg.symbol, 151.0, received, 1_148_000_000)
    ctx.capture_reentry_trigger(exactly_at_target)
    assert ctx.use_reentry_trigger(exactly_at_target)
    assert inst.execution_trace.values["reentry_trigger_target_met"] is False
    assert inst.reentry_triggers_at_or_over_2ms == 1


def test_target_rearms_only_at_reference_and_cutoff_keeps_position(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await prime_ema(rule, REFERENCE_AT)
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(25_101.09, second=2))
        assert ctx.position == 65
        await rule.on_tick(tick(25_101.10, second=2))
        await rule.on_tick(tick(25_010, second=3))
        assert ctx.orders == [("entry", 65), ("close", "100-point target")]
        await rule.on_tick(tick(25_000, second=4))
        await rule.on_tick(tick(25_000.50, second=5))
        await rule.on_clock(DAY.replace(hour=15))
        assert ctx.position == 65
        await rule.on_clock(DAY.replace(hour=15, minute=29, second=55))
        assert ctx.orders[-1] == ("close", "15:29:55 IST square-off")
        assert ctx.position == 0

    asyncio.run(run())


def test_opening_breakout_buys_only_at_the_upper_trigger(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await prime_ema(rule, REFERENCE_AT)
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(24_999.50, second=1))
        await rule.on_tick(tick(25_000.49, second=2))
        assert ctx.position == 0 and ctx.orders == []
        await rule.on_tick(tick(25_000.50, second=3))
        assert ctx.position == 65 and ctx.orders == [("entry", 65)]

    asyncio.run(run())


def test_target_exit_and_no_new_entries_after_cutoff(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await prime_ema(rule, DAY.replace(hour=14, minute=59))
        await rule.on_tick(tick(25_000.50, hour=14, minute=59, second=58))
        await rule.on_tick(tick(24_900, hour=14, minute=59, second=59))
        assert ctx.position == 65
        await rule.on_tick(tick(25_101.10, hour=15, minute=0))
        await rule.on_tick(tick(25_000, hour=15, minute=0, second=1))
        await rule.on_tick(tick(25_000.50, hour=15, minute=0, second=2))
        assert ctx.orders == [("entry", 65), ("close", "100-point target")]

    asyncio.run(run())


def test_restart_does_not_resume_legacy_stop_exit(monkeypatch):
    ctx = Context()
    ctx.position = 30
    ctx.order_pending = True
    ctx.recoverable_strategy_state = {"signal_option": ctx.symbol, "option_reversal_from": 65}
    now = DAY.replace(hour=9, minute=21)
    rule = strategy(monkeypatch, ctx, now)

    async def cancel(symbol, reason):
        ctx.orders.append(("cancel", reason))
        ctx.order_pending = False

    ctx.cancel_symbol_entry = cancel

    async def run():
        await rule.on_start()
        await rule.on_clock(now)
        assert ctx.position == 30
        assert ctx.orders == [("cancel", "Cancel entry remaining from restart")]

    asyncio.run(run())


def test_restart_cancels_owned_legacy_short_entry_before_the_open(deploy, monkeypatch):
    symbol = Context.symbol
    deployment = Deployment(
        key="reference-legacy-short-test", strategy=opening.NiftyOpenReferenceFutures,
        symbol=symbol, quantity=65, max_order_qty=130, max_position=65, max_orders_per_day=100,
    )
    client = deploy(deployment)
    instance_id = by_key(client, deployment.key)["id"]
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    broker.prices[symbol] = 25_000
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    now = DAY.replace(hour=9, minute=14)
    monkeypatch.setattr(opening, "utcnow", lambda: now)
    monkeypatch.setattr(runner_module, "utcnow", lambda: now)

    async def place_legacy_entry():
        order = await service.place_order(PlaceOrder(
            action="place_order", symbol=symbol, side=Side.SELL, quantity=65,
            order_type=OrderType.LIMIT, limit_price=25_001, product=Product.DELIVERY,
        ))
        assert order.status == OrderStatus.OPEN
        await broker._drain_order_updates()
        await runner._record(runner_module.StrategySignal(
            instance_id=instance_id, symbol=symbol, side=Side.SELL.value, quantity=65,
            order_id=order.id, outcome="placed",
        ), service.account_id)
        return order.id

    order_id = run(client, place_legacy_entry)
    start_strategy(client, deployment.key)
    inst = runner.running[instance_id]

    async def check_clock():
        inst.enqueue(runner_module.Clock(now))
        await inst.ticks.join()

    run(client, check_clock)
    assert broker.orders[order_id].status == OrderStatus.CANCELLED
    assert inst.position == 0 and not inst.pending_order_ids
    assert set(broker.orders) == {order_id}


def test_target_submits_while_reconciliation_error_remains(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await prime_ema(rule, REFERENCE_AT)
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        ctx.reconciliation_error = "Broker positions disagree"
        await rule.on_tick(tick(25_101.10, second=2))
        assert ctx.orders[-1] == ("close", "100-point target")
        assert ctx.position == 0

    asyncio.run(run())


def test_reconciliation_leaves_manual_hedge_on_previous_contract_alone(deploy, monkeypatch):
    symbol = Context.symbol
    hedge = "NSE:NIFTY26DEC26000PE"
    deployment = Deployment(
        key="reference-hedge-test", strategy=opening.NiftyOpenReferenceFutures,
        symbol=symbol, quantity=65, max_order_qty=130, max_position=65, max_orders_per_day=100,
    )
    client = deploy(deployment)
    instance_id = by_key(client, deployment.key)["id"]
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    broker.prices.update({symbol: 25_000, hedge: 100})
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    monkeypatch.setattr(opening, "utcnow", lambda: DAY.replace(hour=9, minute=14))

    async def order(contract, side, order_type=OrderType.MARKET, limit=None, owned=False):
        result = await service.place_order(PlaceOrder(
            action="place_order", symbol=contract, side=side, quantity=65, order_type=order_type,
            limit_price=limit, product=Product.DELIVERY,
        ))
        await broker._drain_order_updates()
        if owned:
            await runner._record(runner_module.StrategySignal(
                instance_id=instance_id, symbol=contract, side=side.value, quantity=65,
                order_id=result.id, outcome="placed",
            ), service.account_id)
        return result

    async def prepare_hedge():
        await order(hedge, Side.BUY, owned=True)
        await order(hedge, Side.SELL, owned=True)
        return await order(hedge, Side.BUY), await order(hedge, Side.BUY, OrderType.LIMIT, 95)

    manual, resting = run(client, prepare_hedge)
    assert manual.status == OrderStatus.FILLED and resting.status == OrderStatus.OPEN
    monkeypatch.setattr(service, "name", "fyers")
    assert start_strategy(client, deployment.key)["status"] == "running"
    inst = runner.running[instance_id]

    run(client, runner._reconcile_running)
    assert inst.positions == {} and not inst.pending_order_ids
    assert inst.reconciliation_error is None
    assert broker.positions[hedge].quantity == 65
    assert broker.orders[resting.id].status == OrderStatus.OPEN

    # A manual hedge on the configured contract itself shares the strategy's broker position.
    run(client, runner.stop, instance_id)
    broker.cash = 5_000_000
    trade = run(client, order, symbol, Side.BUY)
    assert trade.status == OrderStatus.FILLED
    blocked = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert blocked.status_code == 200
    assert blocked.json()["status"] == "error"
    assert instance_id not in runner.running
    assert broker.positions[symbol].quantity == 65
    assert broker.positions[hedge].quantity == 65
    assert broker.orders[resting.id].status == OrderStatus.OPEN
    assert len(broker.orders) == 5


@pytest.mark.parametrize(("symbol", "lot", "reference", "order_type", "stream_book"), [
    ("NSE:NIFTY26DECFUT", 65, 25_000, OrderType.MARKET, False),
    ("NSE:BANKNIFTY26DEC49000PE", 30, 100, OrderType.LIMIT, False),
    ("NSE:IDEA26DEC10CE", 50, 10.01, OrderType.LIMIT, True),
])
def test_stream_dispatch_and_cutoff_through_runner(
    deploy, monkeypatch, symbol, lot, reference, order_type, stream_book,
):
    deployment = Deployment(
        key="reference-future-test", strategy=opening.NiftyOpenReferenceFutures,
        symbol=symbol, quantity=65, max_order_qty=130, max_position=65, max_orders_per_day=100,
    )
    client = deploy(deployment)
    service = runtime(client).service
    broker = service.broker
    broker.prices[symbol] = reference
    monkeypatch.setattr(broker, "get_history", AsyncMock(return_value=flat_minute_history(DAY, reference)))
    broker.cash = 5_000_000
    hedge = "NSE:NIFTY26DEC27000CE"
    broker.prices[hedge] = 100
    manual = run(client, service.place_order, PlaceOrder(
        action="place_order", symbol=hedge, side=Side.BUY, quantity=65,
        order_type=OrderType.MARKET, product=Product.DELIVERY,
    ))
    run(client, broker._drain_order_updates)
    assert manual.status == OrderStatus.FILLED
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=lot))
    if stream_book:
        monkeypatch.setattr(service, "name", "fyers")
        monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.01))

        async def book(symbol, **kwargs):
            price = broker.prices[symbol]
            return broker_base.Depth(bid=price - 0.01, ask=price, source="stream", age_ms=0)

        monkeypatch.setattr(broker, "get_stream_depth", book)
    current = [DAY.replace(hour=9, minute=14)]
    observed = list(current)
    for module in (opening, runner_module, broker_service):
        monkeypatch.setattr(module, "utcnow", lambda: current[0])
    monkeypatch.setattr(broker_base, "_now", lambda: observed[0])
    instance = start_strategy(client, deployment.key)
    runner = client.app.state.strategy_runner
    inst = runner.running[instance["id"]]
    placements = []
    real_place = broker.place_order

    async def place(req):
        placements.append((
            req.side, req.product, req.order_type, req.quantity,
            inst.execution_trace.snapshot(), req.limit_price,
        ))
        return await real_place(req)

    monkeypatch.setattr(broker, "place_order", place)

    async def stream(price, at, now=None):
        current[0] = now or at
        observed[0] = at
        await prime_ema(inst.strategy, at)
        broker.prices[symbol] = price
        await broker._emit_tick(
            symbol, price, received_ns=monotonic_ns(), traded_epoch=int(at.timestamp()),
        )
        await inst.ticks.join()

    async def wait_for_order_records():
        for _ in range(100):
            if not runner._unbound_submission_ids:
                return
            await asyncio.sleep(0.01)
        pytest.fail("The prior order did not finish recording")

    async def run_first_target():
        finalize_entry = asyncio.Event()
        entry_is_recording = asyncio.Event()
        release_audit = asyncio.Event()
        audit_started = asyncio.Event()
        original_record = runner._record

        async def record(signal, account_id):
            if signal.outcome == "placed" and signal.reason.endswith("breakout"):
                entry_is_recording.set()
                await finalize_entry.wait()
            await original_record(signal, account_id)

        async def slow_audit():
            audit_started.set()
            await release_audit.wait()

        await stream(reference, opening_at)
        with monkeypatch.context() as patch:
            patch.setattr(runner, "_record", record)
            patch.setattr(service, "name", "fyers")
            patch.setattr(service, "resync", slow_audit)
            patch.setattr(service, "records_reliable", lambda: False)
            inst.reconciliation_error = "Broker positions disagree"
            audit = asyncio.create_task(runner._reconcile_running())
            try:
                await asyncio.wait_for(audit_started.wait(), 1)
                await asyncio.wait_for(stream(reference + 0.50, opening_at + timedelta(seconds=1)), 1)
                assert inst.position == lot
                assert inst.symbol_entry_fills[symbol][0] == reference + 0.50
                await asyncio.wait_for(entry_is_recording.wait(), 1)
                await runner._refresh_durable_unknown_symbols()
                assert (inst.account_id, symbol) in runner._durable_unknown_symbols
                await asyncio.wait_for(stream(reference + 100.50, opening_at + timedelta(seconds=2)), 1)
                assert not audit.done()
                assert inst.position == 0
            finally:
                release_audit.set()
                finalize_entry.set()
                await audit

    opening_at = DAY.replace(hour=9, minute=20)
    run(client, run_first_target)
    assert placements[0][4]["dispatch_target_ms"] == 2.0
    assert placements[0][4]["signal_to_broker_dispatch_ms"] >= 0
    if stream_book:
        assert placements[0][5] == 10.51
        assert placements[0][4]["initial_price_source"] == "stream"

    run(client, wait_for_order_records)
    run(client, stream, reference, DAY.replace(hour=14, minute=59, second=57))
    run(client, stream, reference + 1.00, DAY.replace(hour=14, minute=59, second=58))
    assert inst.position == lot
    assert inst.symbol_entry_fills[symbol][0] == reference + 1.00

    run(client, wait_for_order_records)
    inst.symbol_entry_fills.clear()
    run(client, runner._restore_primary_entry_fill, inst)
    assert inst.symbol_entry_fills[symbol][0] == reference + 1.00
    run(client, stream, reference + 101.00, DAY.replace(hour=15))
    run(client, stream, reference + 1.00, DAY.replace(hour=15, second=1))
    assert inst.reconciliation_error
    assert inst.positions == {}
    assert broker.positions[hedge].quantity == 65
    assert [p[:4] for p in placements] == [
        (Side.BUY, Product.DELIVERY, order_type, lot),
        (Side.SELL, Product.DELIVERY, order_type, lot),
        (Side.BUY, Product.DELIVERY, order_type, lot),
        (Side.SELL, Product.DELIVERY, order_type, lot),
    ]


def test_net_reversal_fill_excludes_the_closed_quantity():
    symbol = Context.symbol
    inst = runner_module.RunningInstance(
        runner_module.StrategyInstance(id=1, account_id=1, symbol=symbol),
    )
    order = Order(
        symbol=symbol, side=Side.SELL, quantity=130, order_type=OrderType.MARKET,
        filled_quantity=65, filled_price=100, status=OrderStatus.OPEN,
    )
    track = runner_module.StrategyRunner._track_primary_fill
    inst.symbol_entry_fills[symbol] = (101.0, 0)
    track(inst, order, 65, 0, 0, 65)
    assert symbol not in inst.symbol_entry_fills
    # Another 20 units at 99 establish the short, so the cumulative average is not its entry.
    order.filled_quantity = 85
    order.filled_price = (65 * 100 + 20 * 99) / 85
    track(inst, order, 0, -20, 65, 85)
    assert inst.symbol_entry_fills[symbol][0] == pytest.approx(99)
    order.filled_quantity = 130
    order.filled_price = (65 * 100 + 20 * 99 + 45 * 98) / 130
    order.status = OrderStatus.FILLED
    track(inst, order, -20, -65, 85, 130)
    assert inst.symbol_entry_fills[symbol][0] == pytest.approx((20 * 99 + 45 * 98) / 65)


def test_reversal_that_crosses_with_fewer_units_replaces_old_fill_basis():
    symbol = Context.symbol
    inst = runner_module.RunningInstance(
        runner_module.StrategyInstance(id=1, account_id=1, symbol=symbol),
    )
    inst.symbol_entry_fills[symbol] = (101.0, 0)
    order = Order(
        symbol=symbol, side=Side.SELL, quantity=130, order_type=OrderType.MARKET,
        filled_quantity=80, filled_price=99, status=OrderStatus.OPEN,
    )
    runner_module.StrategyRunner._track_primary_fill(inst, order, 65, -15, 0, 80)
    assert inst.symbol_entry_fills[symbol][0] == 99


def test_fyers_option_entry_uses_selected_premium_and_streamed_book(monkeypatch):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC26000PE"
    ctx.sell = AsyncMock()
    ctx.buy = AsyncMock()
    ctx.history.return_value = flat_minute_history(DAY, 100)
    rule = strategy(monkeypatch, ctx)
    at = DAY.replace(hour=9, minute=20)

    async def run():
        await rule.on_start()
        await prime_ema(rule, at)
        await rule.on_tick(Tick("NSE:NIFTY26DECFUT", 25_000, at, traded_epoch=int(at.timestamp())))
        await rule.on_tick(Tick(ctx.symbol, 100, at, traded_epoch=int(at.timestamp())))
        await rule.on_tick(Tick(ctx.symbol, 99.50, at, traded_epoch=int(at.timestamp())))
        await rule.on_tick(Tick(ctx.symbol, 100.50, at, traded_epoch=int(at.timestamp())))

    asyncio.run(run())
    ctx.sell.assert_not_called()
    ctx.buy.assert_awaited_once()
    assert ctx.buy.call_args.args[0] == 65
    limits = ctx.buy.call_args.kwargs["option_entry_limits"]
    assert limits.stream_only and limits.max_quote_age_ms == 250
    assert limits.submit_before.time() == time(15, 0)
    assert rule.best_option_quote_age_ms == 250
