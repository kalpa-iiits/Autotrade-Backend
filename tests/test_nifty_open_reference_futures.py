import asyncio
from datetime import datetime, time, timedelta
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.brokers import base as broker_base
from app.brokers.base import Depth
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
        assert product == Product.DELIVERY and submit_before.time() == time(9, 19)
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


def tick(price, minute=15, second=0, *, traded=None):
    at = DAY.replace(hour=9, minute=minute, second=second)
    return Tick(Context.symbol, price, at, traded_epoch=int((traded or at).timestamp()))


def strategy(monkeypatch, ctx, start=None):
    monkeypatch.setattr(opening, "utcnow", lambda: start or DAY.replace(hour=9, minute=14))
    return opening.NiftyOpenReferenceFutures(opening.NiftyOpenReferenceFutures.Params(), ctx)


@pytest.mark.parametrize(("strategy_type", "shift"), [
    (NiftyPreopenOptionReferenceTP50, 20),
    (opening.NiftyPreopenOptionReference, 30),
])
@pytest.mark.parametrize(("side", "gap"), [("CE", 0), ("PE", 1.25)])
def test_option_reference_shifts_once_and_stays_independent_after_restart(
    monkeypatch, strategy_type, shift, side, gap,
):
    now = [DAY.replace(hour=9, minute=14)]
    monkeypatch.setattr(opening, "utcnow", lambda: now[0])
    monkeypatch.setattr(opening, "monotonic_ns", lambda: 1_000_000_000)

    def leg(kind):
        ctx = Context()
        ctx.symbol = f"NSE:NIFTY26DEC24500{kind}"
        ctx.strategy_state = {"selection_day": DAY.date().isoformat(), "contract": ctx.symbol}
        ctx.orders_today = 0
        ctx.auto_option_entry_enabled = True
        ctx.buy = AsyncMock()
        ctx.checkpoint_in_background = lambda state: setattr(ctx, "strategy_state", state)
        return ctx

    async def publish(rule, price, received_ns=1_000_000_000):
        now[0] += timedelta(milliseconds=50)
        await rule.on_tick(Tick(rule.ctx.symbol, price, now[0], received_ns, int(now[0].timestamp())))

    async def run():
        selected, other = leg(side), leg("PE" if side == "CE" else "CE")
        active = strategy_type(strategy_type.Params(), selected)
        unchanged = strategy_type(strategy_type.Params(), other)
        await active.on_start()
        await unchanged.on_start()
        now[0] = DAY.replace(hour=9, minute=15)
        await publish(active, 200)
        await publish(unchanged, 200)
        # An existing checkpoint from before this feature held only the opening reference.
        del selected.strategy_state["day_open"]
        active = strategy_type(strategy_type.Params(), selected)
        await active.on_start()

        trigger = 200 - shift
        await publish(active, trigger + 0.05)
        await publish(active, trigger - 1, received_ns=749_000_000)
        assert selected.strategy_state["opening_reference"] == 20_000

        new_reference = trigger - gap
        await publish(active, new_reference)
        assert selected.strategy_state["day_open"] == 20_000
        assert selected.strategy_state["opening_reference"] == round(new_reference * 100)
        assert other.strategy_state["opening_reference"] == 20_000
        selected.buy.assert_not_awaited()

        restarted = strategy_type(strategy_type.Params(), selected)
        await restarted.on_start()
        await publish(restarted, new_reference - shift)
        assert selected.strategy_state["opening_reference"] == round(new_reference * 100)
        await publish(restarted, new_reference + 0.45)
        selected.buy.assert_not_awaited()
        await publish(restarted, new_reference + 0.50)
        selected.buy.assert_awaited_once()
        other.buy.assert_not_awaited()

    asyncio.run(run())


def test_actual_fill_stop_closes_long_with_no_short_entry(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        preopen = DAY.replace(hour=9, minute=14, second=59)
        await rule.on_tick(tick(24_980, traded=preopen))
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(25_000.20, second=2))
        assert ctx.position == 65  # The actual long fill was 25001.10.
        await rule.on_tick(tick(24_999.50, second=3))
        await rule.on_tick(tick(24_999.00, second=4))
        assert ctx.orders == [("entry", 65), ("close", "1-point stop")]
        assert ctx.position == 0
        await rule.on_tick(tick(25_000.50, second=5))
        assert ctx.orders[-1] == ("entry", 65)

    asyncio.run(run())


def test_broker_stop_replacement_uses_remaining_quantity_after_a_cancel_race(monkeypatch):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500PE"
    ctx.broker_stop_enabled = True
    ctx.broker_stop_pending = True
    ctx.broker_stop_triggered = True
    ctx.broker_stop_action_pending = False
    ctx.order_pending = True
    ctx.position = 195
    ctx.fill = (150.0, 0)
    ctx.take_broker_stop_fill = lambda: None
    ctx.close_position = AsyncMock()
    local = DAY.replace(hour=9, minute=16)
    rule = strategy(monkeypatch, ctx)

    async def release(reason, *, bid_below_limit):
        assert reason == "1-point stop" and bid_below_limit
        ctx.position = 130  # One lot filled while the FYERS cancellation was in flight.
        ctx.broker_stop_pending = ctx.order_pending = False
        return True

    ctx.release_broker_stop = AsyncMock(side_effect=release)
    actions = []

    def start_action(action, *args, **kwargs):
        ctx.broker_stop_action_pending = True

        async def complete():
            try:
                await action(*args, **kwargs)
            finally:
                ctx.broker_stop_action_pending = False

        actions.append(asyncio.create_task(complete()))

    ctx.start_broker_stop_action = start_action

    async def run():
        await rule.on_start()
        await rule.on_tick(Tick(ctx.symbol, 143.0, local, traded_epoch=int(local.timestamp())))
        ctx.close_position.assert_not_awaited()
        await actions[0]
        await rule.on_clock(local)
        await actions[1]

    asyncio.run(run())
    ctx.close_position.assert_awaited_once_with(
        ctx.symbol, 130, "1-point stop", product=Product.DELIVERY, buffered=True,
    )


@pytest.mark.parametrize("variant", [opening.NiftyPreopenOptionReference, NiftyPreopenOptionReferenceTP50])
def test_partial_entry_protects_owned_quantity_while_rest_of_buy_is_open(monkeypatch, variant):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500PE"
    ctx.strategy_state = {"selection_day": DAY.date().isoformat(), "contract": ctx.symbol}
    ctx.broker_stop_enabled = True
    ctx.broker_stop_pending = ctx.broker_stop_triggered = ctx.broker_stop_action_pending = False
    ctx.take_broker_stop_fill = lambda: None
    ctx.arm_broker_stop = AsyncMock()
    pending = []
    ctx.start_broker_stop_action = lambda action, *args, **kwargs: pending.append(action(*args, **kwargs))
    now = DAY.replace(hour=9, minute=15, second=1)
    monkeypatch.setattr(opening, "utcnow", lambda: now)
    rule = variant(variant.Params(), ctx)

    async def exercise():
        await rule.on_start()
        ctx.position = 130
        ctx.order_pending = True
        ctx.opening_unreserved_sell_quantity = 65
        ctx.fill = (150.0, 0)
        await rule.on_clock(now)
        await pending.pop()

    asyncio.run(exercise())
    ctx.arm_broker_stop.assert_awaited_once_with(65, 149.0, 9.0, product=Product.DELIVERY)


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


def test_broker_stop_at_single_tick_keeps_a_valid_equal_sell_limit():
    ctx = opening_execution_context()
    asyncio.run(ctx.arm_broker_stop(65, -0.30, 9.0, product=Product.DELIVERY))
    ctx._runner.request.assert_awaited_once_with(
        ctx._inst, Side.SELL, 65, runner_module.BROKER_STOP_REASON, ctx.symbol, Product.DELIVERY,
        reduce_only=True, broker_stop=(0.05, 0.05), opening_protection=True,
    )


@pytest.mark.parametrize("overlap", [False, True])
def test_only_terminal_cancelled_stop_slice_is_replaced_when_another_stop_keeps_its_reservation(overlap):
    ctx = opening_execution_context(limits={"released-stop": 140, "still-covered": 139})
    inst, runner = ctx._inst, ctx._runner
    inst.opening_pending_sell_remaining["released-stop"] = 130
    inst.position = 195
    if overlap:
        inst.opening_reentry = runner_module.OpeningOptionReentry(
            ("released-stop",), "overlap-client", "overlap-buy",
        )
        inst.filled["overlap-buy"] = 65
    rule = opening.NiftyPreopenOptionReference(opening.NiftyPreopenOptionReference.Params(), ctx)
    reason = "Re-entry 100-point target" if overlap else "100-point target"
    ctx.start_execution_trace = Mock()

    async def exercise():
        quote = Depth(bid=200, ask=201, source="stream", age_ms=0)
        runner._stream_depth.side_effect = [quote, quote, None]
        runner._cancel_unfilled.return_value = False
        await rule._release_opening_protection(reason, overlap=overlap)
        runner.request.assert_not_awaited()
        assert ctx.opening_released_exit_quantity(overlap=overlap) == 0

        async def cancel_slice(instance, order_id, *args, **kwargs):
            assert instance is inst and order_id == "released-stop"
            assert ctx.opening_exit_intent["stop_replacements"] == {"released-stop": 130}
            # One lot fills before the cancellation confirms. Only the other lot is released.
            inst.position -= 65
            inst.filled[order_id] = 65
            inst.pending_order_ids.remove(order_id)
            del inst.opening_pending_sell_remaining[order_id]
            del inst.broker_stop_limits[order_id]
            return True

        runner._cancel_unfilled.side_effect = cancel_slice
        await rule._release_opening_protection(reason, overlap=overlap)
        assert inst.broker_stop_limits == {"still-covered": 139}
        runner.request.assert_awaited_once()
        assert runner.request.await_args.args[:3] == (inst, Side.SELL, 65)
        kwargs = runner.request.await_args.kwargs
        assert kwargs["opening_protection"] and kwargs["reduce_only"]
        assert kwargs["opening_exit_fallback_limit"] == 196
        assert kwargs["opening_exit_release_check"]()
        recovered = runner_module.StrategyContext(runner, inst)
        assert recovered.opening_released_exit_quantity(overlap=overlap) == 65

        # A queued replacement cannot duplicate units reserved by an already-working sell.
        inst.opening_pending_sell_remaining["working-replacement"] = 65
        inst.pending_order_ids.add("working-replacement")
        assert not kwargs["opening_exit_release_check"]()
        await rule._replace_released_opening_slice(reason, overlap=overlap)
        assert runner.request.await_count == 1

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
def test_fresh_overlap_buy_and_new_stop_do_not_wait_for_an_old_broker_action(monkeypatch, variant):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500PE"
    ctx.strategy_state = {"selection_day": DAY.date().isoformat(), "contract": ctx.symbol,
                          "opening_reference": 15_000}
    ctx.orders_today, ctx.auto_option_entry_enabled = 1, True
    ctx.position, ctx.order_pending, ctx.fill = 65, True, (150.0, 0)
    ctx.broker_stop_enabled = ctx.broker_stop_pending = ctx.broker_stop_action_pending = True
    ctx.broker_stop_triggered = False
    ctx.opening_entry_action_pending = False
    ctx.opening_reentry = None
    ctx.working_reentry_exits = ("old-sell",)
    ctx.take_broker_stop_fill = Mock(return_value=None)
    ctx.use_reentry_trigger = Mock(return_value=True)
    ctx.capture_reentry_trigger = Mock()
    ctx.arm_broker_stop = AsyncMock()
    rule = variant(variant.Params(), ctx)
    now = DAY.replace(hour=9, minute=16)
    monkeypatch.setattr(opening, "utcnow", lambda: now)

    async def exercise():
        buy_started, release_buy = asyncio.Event(), asyncio.Event()
        entries, stops = [], []

        async def buy(*args, **kwargs):
            buy_started.set()
            await release_buy.wait()

        def start_entry(action, *args, **kwargs):
            ctx.opening_entry_action_pending = True
            entries.append(asyncio.create_task(action(*args, **kwargs)))

        ctx.buy = AsyncMock(side_effect=buy)
        ctx.start_opening_entry_action = start_entry
        ctx.start_opening_overlap_stop_action = lambda action, *args, **kwargs: stops.append(action(*args, **kwargs))
        await rule.on_start()
        rule._exit_reason = "1-point stop"
        rule._wait_for_reference = False
        rule._stop_reentry = 15_050
        reclaim = Tick(ctx.symbol, 150.50, now, traded_epoch=int(now.timestamp()))
        await rule.on_tick(reclaim)
        await asyncio.wait_for(buy_started.wait(), 1)
        await rule.on_tick(reclaim)
        assert len(entries) == 1
        assert ctx.buy.await_args.args[0] == 65
        assert ctx.buy.await_args.kwargs["reentry_exit_order_ids"] == ("old-sell",)

        ctx.opening_reentry = SimpleNamespace(entry_price=150.50, new_stop_triggered=False)
        ctx.position = 130
        ctx.opening_reentry_unprotected_new_quantity = ctx.opening_unreserved_sell_quantity = 65
        await rule.on_clock(now)
        assert not entries[0].done()
        assert ctx.broker_stop_action_pending
        await stops.pop()
        ctx.arm_broker_stop.assert_awaited_once_with(65, 149.50, 9.0, product=Product.DELIVERY)
        release_buy.set()
        await entries[0]

    asyncio.run(exercise())


@pytest.mark.parametrize("variant", [opening.NiftyPreopenOptionReference, NiftyPreopenOptionReferenceTP50])
def test_restarted_leg_resumes_owned_target_instead_of_rearming_stop(monkeypatch, variant):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500CE"
    ctx.strategy_state = {"selection_day": DAY.date().isoformat(), "contract": ctx.symbol,
                          "opening_reference": 14_900}
    ctx.orders_today, ctx.position = 1, 65
    ctx.fill = (150.0, 0)
    ctx.broker_stop_enabled = True
    ctx.broker_stop_pending = ctx.broker_stop_triggered = ctx.broker_stop_action_pending = False
    ctx.opening_exit_intent = {"reason": f"{variant.target_points}-point target"}
    ctx.take_broker_stop_fill = lambda: None
    ctx.arm_broker_stop = AsyncMock()
    ctx.close_position = AsyncMock()
    actions = []
    ctx.start_broker_stop_action = lambda action, *args, **kwargs: actions.append(action(*args, **kwargs))
    now = DAY.replace(hour=9, minute=16)
    monkeypatch.setattr(opening, "utcnow", lambda: now)
    rule = variant(variant.Params(), ctx)

    async def exercise():
        await rule.on_start()
        await rule.on_clock(now)
        await actions.pop()

    asyncio.run(exercise())
    ctx.close_position.assert_awaited_once_with(
        ctx.symbol, 65, ctx.opening_exit_intent["reason"], product=Product.DELIVERY, buffered=False,
    )
    ctx.arm_broker_stop.assert_not_called()


@pytest.mark.parametrize("price_arrives", [False, True])
def test_unpriced_owned_fill_gets_bounded_grace_then_stop_or_close(monkeypatch, price_arrives):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500PE"
    ctx.broker_stop_enabled = True
    ctx.broker_stop_pending = ctx.broker_stop_triggered = ctx.broker_stop_action_pending = False
    ctx.take_broker_stop_fill = lambda: None
    ctx.arm_broker_stop = AsyncMock()
    ctx.close_position = AsyncMock()
    actions = []
    ctx.start_broker_stop_action = lambda action, *args, **kwargs: actions.append(action(*args, **kwargs))
    now = DAY.replace(hour=9, minute=16)
    rule = strategy(monkeypatch, ctx)

    async def exercise():
        await rule.on_start()
        ctx.position, ctx.entry_fill_at = 65, now
        await rule.on_clock(now + timedelta(milliseconds=100))
        assert not actions
        if price_arrives:
            ctx.fill = (150.0, 0)
        await rule.on_clock(now + opening.UNPRICED_FILL_GRACE)
        await actions.pop()

    asyncio.run(exercise())
    if price_arrives:
        ctx.arm_broker_stop.assert_awaited_once_with(65, 149.0, 9.0, product=Product.DELIVERY)
        ctx.close_position.assert_not_called()
    else:
        ctx.close_position.assert_awaited_once_with(
            ctx.symbol, 65, "Entry fill price unavailable", product=Product.DELIVERY, buffered=False,
        )
        ctx.arm_broker_stop.assert_not_called()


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


@pytest.mark.parametrize("elapsed_ms", [50, 251])
def test_broker_stop_rechecks_fresh_reclaim_after_protection_action_completes(monkeypatch, elapsed_ms):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24500PE"
    ctx.broker_stop_enabled = True
    ctx.broker_stop_pending = True
    ctx.broker_stop_triggered = False
    ctx.broker_stop_action_pending = False
    ctx.order_pending = True
    ctx.position = 0
    ctx.fill = (150.0, 0)
    ctx.take_broker_stop_fill = Mock(return_value=None)
    ctx.capture_reentry_trigger = Mock()
    ctx.use_reentry_trigger = Mock(return_value=True)
    ctx.buy = AsyncMock()
    clock_ns = [1_000_000_000]
    monkeypatch.setattr(opening, "monotonic_ns", lambda: clock_ns[0])
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        local = DAY.replace(hour=9, minute=15)
        await rule.on_tick(Tick(ctx.symbol, 145.0, local, clock_ns[0], int(local.timestamp())))
        ctx.position = 65
        ctx.broker_stop_action_pending = True
        stopped = local + timedelta(seconds=1)
        await rule.on_tick(Tick(ctx.symbol, 149.0, stopped, clock_ns[0], int(stopped.timestamp())))
        reclaimed = local + timedelta(seconds=2)
        reclaim_tick = Tick(ctx.symbol, 151.0, reclaimed, clock_ns[0], int(reclaimed.timestamp()))
        await rule.on_tick(reclaim_tick)
        ctx.capture_reentry_trigger.assert_called_once_with(reclaim_tick)
        ctx.buy.assert_not_awaited()
        ctx.broker_stop_pending = ctx.order_pending = False
        ctx.position = 0
        ctx.broker_stop_action_pending = False
        clock_ns[0] += elapsed_ms * 1_000_000
        await rule.on_clock(reclaimed + timedelta(milliseconds=elapsed_ms))

    asyncio.run(run())
    if elapsed_ms < 250:
        ctx.buy.assert_awaited_once()
        assert ctx.buy.await_args.kwargs["option_entry_limits"].dispatch_before_ns == 1_250_000_000
    else:
        ctx.buy.assert_not_awaited()


def test_reentry_trace_preserves_pre_flat_detection_time(monkeypatch):
    cfg = runner_module.StrategyInstance(id=1, account_id=1, symbol=Context.symbol)
    inst = runner_module.RunningInstance(cfg)
    ctx = runner_module.StrategyContext(None, inst)
    inst.position = 65
    exit_trace = runner_module.ExecutionTrace(900_000_000, {"phase": "exit"})
    inst.execution_trace = exit_trace
    received = DAY.replace(hour=9, minute=16)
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
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(25_101.09, second=2))
        assert ctx.position == 65
        await rule.on_tick(tick(25_101.10, second=2))
        await rule.on_tick(tick(25_010, second=3))
        assert ctx.orders == [("entry", 65), ("close", "100-point target")]
        await rule.on_tick(tick(25_000, second=4))
        await rule.on_tick(tick(25_000.50, second=5))
        await rule.on_clock(DAY.replace(hour=9, minute=19))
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
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(24_999.50, second=1))
        await rule.on_tick(tick(25_000.49, second=2))
        assert ctx.position == 0 and ctx.orders == []
        await rule.on_tick(tick(25_000.50, second=3))
        assert ctx.position == 65 and ctx.orders == [("entry", 65)]

    asyncio.run(run())


def test_same_side_stop_and_delayed_flat_across_entry_cutoff(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(25_000.10, second=2))
        await rule.on_tick(tick(25_001, second=3))
        assert ctx.orders == [("entry", 65), ("close", "1-point stop")]
        await rule.on_tick(tick(25_000, minute=18, second=57))
        await rule.on_tick(tick(25_000.50, minute=18, second=58))
        ctx.hold_close = True
        await rule.on_tick(tick(24_999.50, minute=18, second=59))
        ctx.position = 0
        ctx.order_pending = False
        await rule.on_clock(DAY.replace(hour=9, minute=19))
        await rule.on_tick(tick(24_999, minute=19))
        assert ctx.orders == [
            ("entry", 65), ("close", "1-point stop"),
            ("entry", 65), ("close", "1-point stop"),
        ]

    asyncio.run(run())


def test_restart_cancels_legacy_reversal_and_closes_residual_long(monkeypatch):
    ctx = Context()
    ctx.position = 30
    ctx.order_pending = True
    ctx.recoverable_strategy_state = {"signal_option": ctx.symbol, "option_reversal_from": 65}
    now = DAY.replace(hour=9, minute=16)
    rule = strategy(monkeypatch, ctx, now)

    async def cancel(symbol, reason):
        ctx.orders.append(("cancel", reason))
        ctx.order_pending = False

    ctx.cancel_symbol_entry = cancel

    async def run():
        await rule.on_start()
        await rule.on_clock(now)
        assert ctx.position == 0
        assert ctx.orders == [("cancel", "Cancel entry remaining from restart"), ("close", "1-point stop")]

    asyncio.run(run())


def test_cold_start_protects_reconciled_position(monkeypatch):
    ctx = Context()
    ctx.position = -65
    ctx.fill = (25_000, 0)
    now = DAY.replace(hour=9, minute=17)
    ctx.entry_fill_at = now - timedelta(minutes=1)
    rule = strategy(monkeypatch, ctx, now)

    async def run():
        await rule.on_start()
        await rule.on_tick(tick(25_001, minute=17))
        await rule.on_tick(tick(24_999, minute=17, second=1))
        assert ctx.orders == [("close", "1-point stop")]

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


def test_stop_submits_while_reconciliation_error_remains(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        ctx.reconciliation_error = "Broker positions disagree"
        await rule.on_tick(tick(25_000.10, second=2))
        assert ctx.orders[-1] == ("close", "1-point stop")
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

    async def run_first_stop():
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
                await asyncio.wait_for(stream(reference - 1.00, opening_at + timedelta(seconds=2)), 1)
                assert not audit.done()
                assert inst.position == 0
            finally:
                release_audit.set()
                finalize_entry.set()
                await audit

    opening_at = DAY.replace(hour=9, minute=15)
    run(client, run_first_stop)
    assert placements[0][4]["dispatch_target_ms"] == 2.0
    assert placements[0][4]["signal_to_broker_dispatch_ms"] >= 0
    if stream_book:
        assert placements[0][5] == 10.51
        assert placements[0][4]["initial_price_source"] == "stream"

    run(client, wait_for_order_records)
    run(client, stream, reference + 1.00, DAY.replace(hour=9, minute=18, second=58))
    assert inst.position == lot
    assert inst.symbol_entry_fills[symbol][0] == reference + 1.00

    run(client, wait_for_order_records)
    inst.symbol_entry_fills.clear()
    run(client, runner._restore_primary_entry_fill, inst)
    assert inst.symbol_entry_fills[symbol][0] == reference + 1.00
    run(client, stream, reference - 1.00, DAY.replace(hour=9, minute=19))
    run(client, stream, reference + 1.00, DAY.replace(hour=9, minute=19, second=1))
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
    rule = strategy(monkeypatch, ctx)
    at = DAY.replace(hour=9, minute=15)

    async def run():
        await rule.on_start()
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
    assert limits.submit_before.time() == time(9, 19)
    assert rule.best_option_quote_age_ms == 250


@pytest.mark.parametrize("touch_opening_reference", [False, True])
def test_option_stop_reentry_keeps_a_one_point_stop(monkeypatch, touch_opening_reference):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC24200CE"
    ctx.strategy_state = {"selection_day": DAY.date().isoformat(), "contract": ctx.symbol}
    ctx.orders_today = 0
    ctx.auto_option_entry_enabled = True
    ctx.checkpoint_in_background = lambda state: setattr(ctx, "strategy_state", state)
    second_fill = 238.50 if touch_opening_reference else 247.00
    fills = iter((246.00, second_fill))

    async def buy(quantity, reason, **kwargs):
        assert ctx.position == 0 and not ctx.order_pending
        ctx.position = quantity
        ctx.fill = (next(fills), 0)
        ctx.orders_today += 1
        ctx.orders.append(("entry", quantity))

    ctx.buy = buy

    async def run():
        now = DAY.replace(hour=9, minute=14)
        monkeypatch.setattr(opening, "utcnow", lambda: now)
        rule = opening.NiftyPreopenOptionReference(opening.NiftyPreopenOptionReference.Params(), ctx)
        await rule.on_start()

        async def feed(price, *, minute=15, second):
            at = DAY.replace(hour=9, minute=minute, second=second)
            await rule.on_tick(Tick(ctx.symbol, price, at, traded_epoch=int(at.timestamp())))

        await feed(238, second=0)
        await feed(246, second=1)
        await feed(245.01, second=2)
        assert ctx.position == 65
        await feed(245, second=3)
        assert ctx.position == 0
        assert ctx.strategy_state["stop_reentry"] == 24_600

        # The reference and reclaim level survive a restart after the confirmed close.
        now = DAY.replace(hour=9, minute=15, second=4)
        rule = opening.NiftyPreopenOptionReference(opening.NiftyPreopenOptionReference.Params(), ctx)
        await rule.on_start()
        if touch_opening_reference:
            await feed(238, second=5)
            await feed(238.49, second=6)
            trigger = 238.50
        else:
            await feed(245.99, second=6)
            trigger = 246.00
        assert ctx.position == 0
        await feed(trigger, second=7)
        assert ctx.position == 65

        await feed(second_fill - 0.99, second=8)
        assert ctx.position == 65
        await feed(second_fill - 1.00, second=9)
        assert ctx.position == 0
        assert ctx.orders == [
            ("entry", 65), ("close", "1-point stop"),
            ("entry", 65), ("close", "1-point stop"),
        ]

    asyncio.run(run())
