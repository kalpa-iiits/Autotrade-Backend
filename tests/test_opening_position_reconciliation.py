import asyncio
from unittest.mock import AsyncMock

import pytest

from app.core import db
from app.orders.schemas import OrderStatus, OrderType, PlaceOrder, Position, Product, Side
from app.strategies.models import StrategyInstance, StrategySignal
from app.strategies.opening_option_pairs import BROKER_STOP_REASON, OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY
from app.strategies.runner import OpeningPositionMismatch, RunningInstance
from tests.conftest import ACCOUNT, run, runtime


def test_opening_stops_reconcile_margin_separately_from_intraday(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    symbol = "NSE:NIFTY26DEC24200CE"
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(broker, "reports_position_products", True, raising=False)
    broker.prices[symbol] = 150

    async def place(side, order_type, product=Product.DELIVERY):
        is_stop = order_type == OrderType.SL
        return await broker.place_order(PlaceOrder(
            action="place_order", symbol=symbol, side=side, quantity=65, product=product,
            order_type=order_type, trigger_price=149 if is_stop else None,
            limit_price=140 if is_stop else None,
        ))

    async def exercise():
        instances = []
        stops = []
        for deployment in (OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY):
            call, _ = await runner.opening_options.arm_pair(ACCOUNT, {}, {"CE": 65}, deployment)
            buy = await place(Side.BUY, OrderType.MARKET)
            stop = await place(Side.SELL, OrderType.SL)
            stops.append(stop)
            async with db.session() as session, session.begin():
                config = await session.get(StrategyInstance, call.id)
                config.symbol = symbol
                instances.append(config)
                for order, reason in ((buy, "entry"), (stop, BROKER_STOP_REASON)):
                    session.add(StrategySignal(instance_id=config.id, symbol=symbol, side=order.side.value,
                                               quantity=65, outcome="placed", order_id=order.id, reason=reason))

        margin = Position(symbol=symbol, quantity=130, avg_price=150, product=Product.DELIVERY)
        intraday = Position(symbol=symbol, quantity=65, avg_price=151, product=Product.INTRADAY)
        positions = AsyncMock(return_value=[margin, intraday])
        monkeypatch.setattr(broker, "get_positions", positions)
        for config in instances:
            await runner._reconcile_startup(config, service, attribute_exits=False)
        assert all(broker.orders[stop.id].status == OrderStatus.OPEN for stop in stops)

        external = await place(Side.SELL, OrderType.SL, Product.INTRADAY)
        # The old symbol-only audit equaled the 130 strategy units here. MARGIN is short 65.
        shortfall = [margin.model_copy(update={"quantity": 65}), intraday]
        positions.side_effect = [shortfall, [margin, intraday]]
        with pytest.raises(OpeningPositionMismatch):
            await runner._reconcile_startup(instances[0], service, attribute_exits=False)
        assert all(broker.orders[stop.id].status == OrderStatus.OPEN for stop in stops)

        positions.side_effect = None
        positions.return_value = shortfall
        with pytest.raises(OpeningPositionMismatch, match="strategy ledger 130, broker 65"):
            await runner._reconcile_startup(instances[0], service, attribute_exits=False)
        assert all(broker.orders[stop.id].status == OrderStatus.CANCELLED for stop in stops)
        assert broker.orders[external.id].status == OrderStatus.OPEN

    run(client, exercise)


def test_new_reconciliation_fence_preserves_stop_while_cancel_waits_for_capacity(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    symbol = "NSE:NIFTY26DEC24200PE"
    service.broker.prices[symbol] = 150

    async def exercise():
        _, put = await runner.opening_options.arm_pair(ACCOUNT, {}, {"PE": 65}, OPEN_REFERENCE_TP50_KEY)
        put.symbol = symbol
        inst = RunningInstance(put)
        stop = await service.broker.place_order(PlaceOrder(
            action="place_order", symbol=symbol, side=Side.SELL, quantity=65, product=Product.DELIVERY,
            order_type=OrderType.SL, trigger_price=149, limit_price=140,
        ))
        inst.pending_order_ids.add(stop.id)
        entered, release = asyncio.Event(), asyncio.Event()

        async def acquire(*, priority=False):
            entered.set()
            await release.wait()

        monkeypatch.setattr(service._orders_limit, "acquire", acquire)
        cancellation = asyncio.create_task(runner._cancel_unfilled(
            inst, stop.id, "target", require_opening_exit_clear=True,
        ))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            inst.opening_position_error = "Awaiting position reconciliation"
        finally:
            release.set()
        assert not await cancellation
        assert service.broker.orders[stop.id].status == OrderStatus.OPEN

    run(client, exercise)
