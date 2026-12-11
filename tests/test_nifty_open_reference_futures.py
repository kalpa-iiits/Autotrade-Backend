import asyncio
from datetime import datetime, time, timedelta
from time import monotonic_ns
from unittest.mock import AsyncMock

import pytest

from app.brokers import base as broker_base
from app.core import broker_service
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Product, Side
from app.strategies import runner as runner_module
from app.strategies.base import Tick
from app.strategies.builtin import nifty_open_reference_futures as opening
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
