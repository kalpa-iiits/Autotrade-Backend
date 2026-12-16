import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from app.brokers.base import Depth, OptionContract
from app.core import broker_service, db
from app.core.market import IST
from app.orders.schemas import OrderStatus, Product, Side
from app.strategies import runner as runner_module
from app.strategies.models import StrategyInstance
from app.strategies.opening_option_pairs import NIFTY_SPOT, OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY
from app.strategies.opening_reference_hedges import (
    HEDGE_KEY, OpeningReferenceHedges, eligible_hedges, nearest_otm_hedges,
)
from tests.conftest import ACCOUNT, run, runtime


MORNING = datetime(2026, 12, 16, 9, 16, tzinfo=IST)
EXPIRY = MORNING.date() + timedelta(days=1)


def contract(strike, side, expiry=EXPIRY):
    return OptionContract(f"NSE:NIFTY26DEC{strike}{side}", side, strike, expiry, 65)


def test_hedge_strikes_use_the_nearest_expiry_and_minimum_otm_distance():
    call, put = contract(25_550, "CE"), contract(23_500, "PE")
    chain = [call, put, contract(25_500, "CE"), contract(23_450, "PE"),
             contract(25_525, "CE", EXPIRY + timedelta(days=7))]
    assert nearest_otm_hedges(eligible_hedges(chain, 24_525, MORNING.date())) == {"CE": call, "PE": put}


def test_buys_only_the_missing_units_and_sells_only_owned_expiry_hedges():
    manual_call = contract(25_500, "CE")
    call, put = contract(25_550, "CE"), contract(23_500, "PE")
    positions = {manual_call.symbol: 65, put.symbol: 130}
    ctx = SimpleNamespace(
        symbol=NIFTY_SPOT, positions={}, strategy_state={}, pending_order_symbols=set(),
        symbol_order_pending=Mock(return_value=False),
        opening_reference_hedge_targets=Mock(return_value={"CE": 190, "PE": 130}),
        opening_hedge_spot=Mock(return_value=24_500), option_contracts=AsyncMock(return_value=[manual_call, call, put]),
        opening_hedge_broker_book=AsyncMock(side_effect=lambda: (positions.copy(), set())),
        save_strategy_state=AsyncMock(), close_position=AsyncMock(), log=Mock(),
    )

    async def buy(quantity, reason, *, symbol, product, submit_before):
        assert symbol == call.symbol and quantity == 130 and product == Product.DELIVERY
        assert submit_before == MORNING + timedelta(minutes=1)
        assert ctx.strategy_state["hedge_contracts"][symbol]["expiry"] == EXPIRY.isoformat()
        ctx.positions[symbol] = quantity
        positions[symbol] = quantity

    async def save(state):
        ctx.strategy_state = state

    ctx.buy = AsyncMock(side_effect=buy)
    ctx.save_strategy_state.side_effect = save

    async def exercise():
        worker = OpeningReferenceHedges(OpeningReferenceHedges.Params(), ctx)
        await worker.on_start()
        await worker.on_clock(MORNING - timedelta(seconds=1))
        ctx.buy.assert_not_awaited()
        await worker.on_clock(MORNING)
        await worker.on_clock(MORNING + timedelta(seconds=2))
        ctx.buy.assert_awaited_once()

        restarted = OpeningReferenceHedges(OpeningReferenceHedges.Params(), ctx)
        await restarted.on_start()
        await restarted.on_clock(MORNING.replace(hour=15, minute=15))
        expiry_exit = datetime.combine(EXPIRY, MORNING.replace(hour=15, minute=15).time(), IST)
        await restarted.on_clock(expiry_exit - timedelta(seconds=2))
        ctx.close_position.assert_not_awaited()
        await restarted.on_clock(expiry_exit)
        ctx.close_position.assert_awaited_once_with(
            call.symbol, 130, "15:15 NIFTY hedge expiry exit", product=Product.DELIVERY,
            submit_before=expiry_exit + timedelta(minutes=15),
        )

    asyncio.run(exercise())


def test_combined_quantity_can_use_a_second_strike_without_exceeding_the_contract_limit():
    full_call, next_call, put = contract(25_500, "CE"), contract(25_550, "CE"), contract(23_500, "PE")
    ctx = SimpleNamespace(
        symbol=NIFTY_SPOT, positions={full_call.symbol: 1_755}, strategy_state={},
        opening_reference_hedge_targets=Mock(return_value={"CE": 1_820, "PE": 65}),
        opening_hedge_spot=Mock(return_value=24_500),
        option_contracts=AsyncMock(return_value=[full_call, next_call, put]),
        symbol_order_pending=Mock(return_value=False),
        opening_hedge_broker_book=AsyncMock(return_value=({full_call.symbol: 1_755, put.symbol: 65}, set())),
        save_strategy_state=AsyncMock(), buy=AsyncMock(), log=Mock(),
    )

    async def exercise():
        worker = OpeningReferenceHedges(OpeningReferenceHedges.Params(), ctx)
        await worker.on_start()
        await worker.on_clock(MORNING)

    asyncio.run(exercise())
    ctx.buy.assert_awaited_once_with(65, "09:16 NIFTY OTM hedge", symbol=next_call.symbol,
                                    product=Product.DELIVERY, submit_before=MORNING + timedelta(minutes=1))


def test_one_hedge_manager_uses_the_combined_opening_strategy_sizes(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [MORNING - timedelta(seconds=1)]
    for module in (db, runner_module, broker_service):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(service._orders_limit, "acquire", AsyncMock())
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    hedge_call, hedge_put = contract(25_500, "CE"), contract(23_500, "PE")
    broker.prices.update({NIFTY_SPOT: 24_500, hedge_call.symbol: 5, hedge_put.symbol: 5})
    monkeypatch.setattr(broker, "stream_index_snapshot", lambda symbol: (24_500, int(now[0].timestamp())))
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[hedge_call, hedge_put]))
    monkeypatch.setattr(broker, "get_depth", AsyncMock(return_value=Depth(bid=4.95, ask=5.05, source="test", age_ms=0)))
    original_positions = broker.get_positions

    async def delivery_positions():
        return [position.model_copy(update={"product": Product.DELIVERY}) for position in await original_positions()]

    monkeypatch.setattr(broker, "get_positions", delivery_positions)
    call, put = "NSE:NIFTY26DEC24300CE", "NSE:NIFTY26DEC24700PE"

    async def exercise():
        async with db.session() as session, session.begin():
            parents = []
            for key, symbol, quantity in (
                (OPEN_REFERENCE_KEY, call, 65), (OPEN_REFERENCE_TP50_KEY, call, 130),
                (OPEN_REFERENCE_KEY, put, 130), (OPEN_REFERENCE_TP50_KEY, put, 130),
            ):
                deployment = runner.deployments[key]
                row = StrategyInstance(account_id=ACCOUNT, deployment_key=key, symbol=symbol,
                                       timeframe=deployment.timeframe, fixed_quantity=quantity, **deployment.settings())
                parents.append(row)
                session.add(row)
        for row in parents:
            await runner.start(row.id)
        assert runner.opening_reference_hedge_targets(ACCOUNT) == {"CE": 195, "PE": 260}
        await runner.opening_options.prepare_hedges()
        await runner.opening_options.prepare_hedges()
        managers = [inst for inst in runner.running.values() if inst.config.deployment_key == HEDGE_KEY]
        manager, = managers
        assert manager.account_id == ACCOUNT and manager.symbol == NIFTY_SPOT
        assert not broker.orders

        async def clock(at):
            now[0] = at
            manager.enqueue(runner_module.Clock(at))
            await manager.ticks.join()
            await broker._drain_order_updates()
            await runner.drain()

        await clock(MORNING)
        await clock(MORNING + timedelta(seconds=2))
        assert manager.positions == {hedge_call.symbol: 195, hedge_put.symbol: 260}
        assert all(order.side == Side.BUY and order.product == Product.DELIVERY for order in broker.orders.values())
        await clock(MORNING.replace(hour=15, minute=15))
        assert len(broker.orders) == 2

        await runner.stop(manager.id)
        await runner.start(manager.id)
        manager = runner.running[manager.id]
        expiry_exit = datetime.combine(EXPIRY, MORNING.replace(hour=15, minute=15).time(), IST)
        await clock(expiry_exit)
        await clock(expiry_exit + timedelta(seconds=2))
        assert not manager.positions
        assert sorted(o.quantity for o in broker.orders.values()
                      if o.side == Side.SELL and o.status == OrderStatus.FILLED) == [195, 260]

    run(client, exercise)


def test_0916_hedge_can_size_auto_legs_before_the_0920_option_selection(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = MORNING - timedelta(seconds=1)
    monkeypatch.setattr(db, "utcnow", lambda: now)
    monkeypatch.setattr(runner_module, "utcnow", lambda: now)
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[contract(25_500, "CE")]))
    rows = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65, "PE": 130}, OPEN_REFERENCE_KEY)
    run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 130, "PE": 65}, OPEN_REFERENCE_TP50_KEY)
    run(client, runner.opening_options.prepare_hedges)
    assert all(row.id not in runner.running for row in rows)
    assert [inst.config.deployment_key for inst in runner.running.values()] == [HEDGE_KEY]
    assert runner.opening_reference_hedge_targets(ACCOUNT) == {"CE": 195, "PE": 195}
