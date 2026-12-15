import asyncio
from datetime import datetime, timedelta
from time import monotonic_ns
from unittest.mock import AsyncMock, Mock, call as mock_call

import pytest
from sqlalchemy import select

from app.accounts.models import BrokerAccount
from app.brokers import OrderError
from app.brokers.base import Depth, OptionContract
from app.core import broker_service, db
from app.core.preflight import check_opening_strategy_restart
from app.orders.schemas import OrderStatus, OrderType, Product, Side
from app.strategies import runner as runner_module
from app.strategies.builtin import nifty_open_reference_futures as opening
from app.strategies.models import StrategyInstance, StrategySignal
from app.strategies.opening_option_pairs import (
    LEG_KEYS, NIFTY_SPOT, OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY, RELEASE_AT, select_pair,
)
from tests.conftest import ACCOUNT, AUTH, run, runtime


PREOPEN = datetime(2026, 12, 10, 9, 14, tzinfo=opening.IST)
EXPIRY = PREOPEN.date() + timedelta(days=5)


def option(strike, kind, expiry=EXPIRY):
    return OptionContract(f"NSE:NIFTY26DEC{strike}{kind}", kind, strike, expiry, 65)


def test_strikes_are_on_grid_strictly_over_100_itm_for_same_expiry():
    chain = [option(strike, kind) for strike in range(24_100, 24_601, 50) for kind in LEG_KEYS]
    chain.append(option(24_300, "CE", EXPIRY + timedelta(days=7)))
    assert select_pair(chain, 24_342, PREOPEN.date()) == {"CE": option(24_200, "CE"), "PE": option(24_500, "PE")}
    assert select_pair(chain, 24_300, PREOPEN.date()) == {"CE": option(24_100, "CE"), "PE": option(24_500, "PE")}


def test_release_restart_leaves_armed_strategies_online_in_session(client, monkeypatch):
    runner = client.app.state.strategy_runner
    monkeypatch.setattr(runtime(client).service, "name", "fyers")
    run(client, check_opening_strategy_restart, PREOPEN)
    run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65}, OPEN_REFERENCE_TP50_KEY)
    with pytest.raises(RuntimeError, match="Restart after 15:45 IST"):
        run(client, check_opening_strategy_restart, PREOPEN)
    run(client, check_opening_strategy_restart, PREOPEN.replace(hour=15, minute=45))


def test_target_variants_share_preopen_snapshot_but_keep_separate_settings(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(db, "utcnow", lambda: PREOPEN)
    monkeypatch.setattr(runner, "start", AsyncMock())
    monkeypatch.setattr(broker, "subscribe", AsyncMock())
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    call, put = option(24_200, "CE"), option(24_500, "PE")
    chain = AsyncMock(return_value=[call, put])
    snapshot = Mock(return_value=(24_342, int((PREOPEN - timedelta(minutes=6)).timestamp())))
    monkeypatch.setattr(broker, "get_option_contracts", chain)
    monkeypatch.setattr(broker, "stream_index_snapshot", snapshot)

    original = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65})
    copy = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 130}, OPEN_REFERENCE_TP50_KEY)
    run(client, runner.opening_options.prepare, PREOPEN)
    snapshot.assert_called_once_with(NIFTY_SPOT)
    chain.assert_awaited_once_with(NIFTY_SPOT)
    assert {request.args[0] for request in runner.start.await_args_list} == {row.id for row in original + copy}
    for rows, ce_units in ((original, 65), (copy, 130)):
        instances = [client.get(f"/api/strategies/{row.id}", headers=AUTH).json() for row in rows]
        legs = {leg["opening_option"]["side"]: leg for leg in instances}
        assert legs["CE"]["fixed_quantity"] == ce_units
        assert (legs["CE"]["symbol"], legs["PE"]["symbol"]) == (call.symbol, put.symbol)


@pytest.mark.parametrize("failure", ["connection", "spot subscription", "snapshot", "chain", "option subscription"])
def test_transient_preopen_selection_failure_retries_both_variants(client, monkeypatch, failure):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [PREOPEN]
    call, put = option(24_200, "CE"), option(24_500, "PE")
    chain = AsyncMock(return_value=[call, put])
    snapshot = Mock(return_value=(24_342, int(PREOPEN.timestamp())))
    rejected = False

    async def subscribe(symbols):
        nonlocal rejected
        route = {NIFTY_SPOT: "spot subscription", call.symbol: "option subscription"}.get(symbols[0])
        if failure == route and not rejected:
            rejected = True
            raise OrderError("temporary subscription failure")

    monkeypatch.setattr(db, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "paper" if failure == "connection" else "fyers")
    monkeypatch.setattr(broker, "subscribe", AsyncMock(side_effect=subscribe))
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    monkeypatch.setattr(broker, "get_option_contracts", chain)
    monkeypatch.setattr(broker, "stream_index_snapshot", snapshot)
    monkeypatch.setattr(runner, "start", AsyncMock())
    if failure == "snapshot":
        snapshot.side_effect = [OrderError("temporary snapshot failure"), snapshot.return_value]
    elif failure == "chain":
        chain.side_effect = [OrderError("temporary chain failure"), chain.return_value]

    original = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65})
    copy = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 130}, OPEN_REFERENCE_TP50_KEY)
    run(client, runner.opening_options.prepare, now[0])
    if failure == "option subscription":
        assert {request.args[0] for request in runner.start.await_args_list} == {
            row.id for row in original + copy if "-pe" in row.deployment_key
        }
    else:
        runner.start.assert_not_awaited()
    monkeypatch.setattr(service, "name", "fyers")
    now[0] += timedelta(seconds=5)
    run(client, runner.opening_options.prepare, now[0])
    assert {request.args[0] for request in runner.start.await_args_list} == {row.id for row in original + copy}
    assert broker.subscribe.await_args_list.count(mock_call([NIFTY_SPOT])) == (
        2 if failure == "spot subscription" else 1
    )
    if failure == "option subscription":
        snapshot.assert_called_once_with(NIFTY_SPOT)
        chain.assert_awaited_once_with(NIFTY_SPOT)


def test_preopen_retries_one_unsettled_leg_without_restarting_ready_legs(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [PREOPEN]
    for module in (db, opening, runner_module):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "fyers")
    call, put = option(24_200, "CE"), option(24_500, "PE")
    snapshot = Mock(return_value=(24_342, int(PREOPEN.timestamp())))
    subscribe = AsyncMock()
    monkeypatch.setattr(broker, "stream_index_snapshot", snapshot)
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))
    monkeypatch.setattr(broker, "subscribe", subscribe)
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    start = AsyncMock(wraps=runner.start)
    monkeypatch.setattr(runner, "start", start)

    original = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65})
    copy = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 130}, OPEN_REFERENCE_TP50_KEY)
    stranded_leg = next(row for row in copy if row.deployment_key.endswith("ce-tp50"))
    unsettled = {stranded_leg.id}

    async def has_unsettled(row):
        return row.id in unsettled

    monkeypatch.setattr(runner, "has_unsettled_execution", has_unsettled)
    run(client, runner.opening_options.prepare, now[0])
    ready_ids = {row.id for row in original + copy} - unsettled
    already_running = {instance_id: runner.running[instance_id] for instance_id in ready_ids}
    assert set(runner.running) == ready_ids
    assert stranded_leg.id not in runner.running

    # Simulate loss of the in-memory selection cache. The successful sibling's persisted
    # snapshot supplies the same strike for the previously blocked leg.
    runner.opening_options._selections.clear()
    unsettled.clear()
    start.reset_mock()
    subscribe.reset_mock()
    now[0] += timedelta(seconds=5)
    run(client, runner.opening_options.prepare, now[0])
    snapshot.assert_called_once_with(NIFTY_SPOT)
    start.assert_awaited_once_with(stranded_leg.id)
    # The runner makes its normal per-instance call. The selector does not re-subscribe CE.
    subscribe.assert_awaited_once_with([call.symbol])
    assert runner.running[stranded_leg.id].symbol == call.symbol
    assert all(runner.running[instance_id] is inst for instance_id, inst in already_running.items())


def test_selector_does_not_launch_workers_after_option_subscription_crosses_open(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [PREOPEN]
    call, put = option(24_200, "CE"), option(24_500, "PE")
    monkeypatch.setattr(db, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "stream_index_snapshot", Mock(return_value=(24_342, int(PREOPEN.timestamp()))))
    monkeypatch.setattr(runner, "start", AsyncMock())

    async def subscribe(symbols):
        if symbols != [NIFTY_SPOT]:
            now[0] = PREOPEN + timedelta(minutes=1)

    monkeypatch.setattr(broker, "subscribe", AsyncMock(side_effect=subscribe))
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65})
    run(client, runner.opening_options.prepare, now[0])
    run(client, runner.opening_options.prepare, now[0])
    runner.start.assert_not_awaited()
    assert runner.opening_options.watches[ACCOUNT] == set()


def test_selector_retries_unconfirmed_subscription_even_with_another_watcher(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    call, put = option(24_200, "CE"), option(24_500, "PE")
    monkeypatch.setattr(db, "utcnow", lambda: PREOPEN)
    monkeypatch.setattr(service, "name", "fyers")
    service.add_watcher(lambda: {call.symbol, put.symbol})
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "stream_index_snapshot", Mock(return_value=(24_342, int(PREOPEN.timestamp()))))
    monkeypatch.setattr(broker, "unconfirmed_subscriptions", Mock(return_value={call.symbol}), raising=False)
    monkeypatch.setattr(broker, "subscribe", AsyncMock())
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    monkeypatch.setattr(runner, "start", AsyncMock())

    run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65})
    run(client, runner.opening_options.prepare, PREOPEN)

    assert mock_call([call.symbol]) in broker.subscribe.await_args_list
    assert mock_call([put.symbol]) not in broker.subscribe.await_args_list
    assert runner.start.await_count == 2


@pytest.mark.parametrize("side", ["CE", "PE"])
@pytest.mark.parametrize("buy_fills_before_reply", [False, True])
def test_target_variants_execute_independently_on_the_same_contract(client, monkeypatch, side, buy_fills_before_reply):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [PREOPEN]
    for module in (db, opening, runner_module, broker_service):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(service._orders_limit, "acquire", AsyncMock())
    call, put = option(24_200, "CE"), option(24_500, "PE")
    contract = call if side == "CE" else put
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))
    monkeypatch.setattr(broker, "stream_index_snapshot", Mock(return_value=(24_342, int(PREOPEN.timestamp()))))

    async def depth(symbol, **kwargs):
        price = broker.prices.get(symbol)
        return Depth(bid=price - 0.05, ask=price, source="stream", age_ms=0) if price else None

    monkeypatch.setattr(broker, "get_stream_depth", depth)
    first = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {side: 65}, OPEN_REFERENCE_KEY)
    second = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {side: 130}, OPEN_REFERENCE_TP50_KEY)
    run(client, runner.opening_options.prepare, now[0])
    tp100, tp50 = [next(runner.running[row.id] for row in group if runner.running[row.id].symbol == contract.symbol)
                   for group in (first, second)]

    async def tick(price):
        broker.prices[contract.symbol] = price
        await runner.on_tick(ACCOUNT, contract.symbol, price, at=now[0], received_ns=monotonic_ns(),
                             traded_epoch=int(now[0].timestamp()))

    async def until(predicate):
        async with asyncio.timeout(2):
            while not predicate():
                await asyncio.sleep(0.001)

    async def exercise():
        nonlocal tp100, tp50
        now[0] += timedelta(minutes=1)
        await tick(120)
        await runner.drain()

        entry_started, release_entry = asyncio.Event(), asyncio.Event()
        real_place = broker.place_order

        async def delay_tp100_entry(request):
            if request.side == Side.BUY and request.quantity == 65:
                if buy_fills_before_reply:
                    filled = await real_place(request)
                entry_started.set()
                await release_entry.wait()
                if buy_fills_before_reply:
                    return filled.model_copy(update={"status": OrderStatus.OPEN, "filled_quantity": 0, "filled_price": None})
            return await real_place(request)

        with monkeypatch.context() as patch:
            patch.setattr(broker, "place_order", delay_tp100_entry)
            now[0] += timedelta(seconds=1)
            await tick(120.50)
            try:
                await asyncio.wait_for(entry_started.wait(), 1)
                await until(lambda: tp50.position == 130)
                assert tp100.position == (65 if buy_fills_before_reply else 0)
                now[0] += timedelta(milliseconds=250)
                await tick(120.60)
                await until(lambda: tp50.broker_stop_limits and tp50.broker_stop_action is None)
                if buy_fills_before_reply:
                    await until(lambda: tp100.broker_stop_limits and tp100.broker_stop_action is None)
                    assert len(tp100.broker_stop_limits) == 1
                broker.prices[contract.symbol] = 120.50
            finally:
                release_entry.set()
            await until(lambda: tp100.position == 65)

        now[0] += timedelta(milliseconds=250)
        await tick(120.70)
        await until(lambda: tp100.broker_stop_limits and tp100.broker_stop_action is None)
        stop100, = tp100.broker_stop_limits
        stop50, = tp50.broker_stop_limits
        assert stop100 != stop50
        assert broker.orders[stop100].quantity == 65
        assert broker.orders[stop50].quantity == 130
        await runner.drain()
        async with db.session() as session:
            owners = (await session.execute(select(StrategySignal.order_id, StrategySignal.instance_id)
                                            .where(StrategySignal.order_id.in_([stop100, stop50])))).all()
        assert dict(owners) == {stop100: tp100.id, stop50: tp50.id}

        await runner.stop(tp100.id)
        await runner.start(tp100.id)
        tp100 = runner.running[tp100.id]
        assert tp100.position == 65 and set(tp100.broker_stop_limits) == {stop100}
        assert tp50.position == 130 and set(tp50.broker_stop_limits) == {stop50}

        now[0] += timedelta(seconds=1)
        await tick(171)
        await until(lambda: tp50.position == 0)
        assert tp100.position == 65
        assert broker.orders[stop50].status == OrderStatus.CANCELLED
        assert broker.orders[stop100].status == OrderStatus.OPEN

        now[0] += timedelta(seconds=1)
        await tick(120)
        await runner.drain()
        now[0] += timedelta(milliseconds=250)
        await tick(120.55)
        await until(lambda: tp50.position == 130)
        now[0] += timedelta(milliseconds=250)
        await tick(120.65)
        await until(lambda: tp50.broker_stop_limits and tp50.broker_stop_action is None)
        next_stop50, = tp50.broker_stop_limits
        assert next_stop50 != stop50
        assert broker.orders[stop100].status == OrderStatus.OPEN

        # A 130-unit position acquired in two lots can have two venue stops. Replay that
        # exact broker state while TP100 still owns its separate stop on this same contract.
        with monkeypatch.context() as patch:
            patch.setattr(tp50.strategy, "_broker_stop_retry_at", now[0] + timedelta(seconds=1))
            assert await runner._cancel_unfilled(tp50, next_stop50, "split protection across two fills")
            for trigger in (119.55, 119.45):
                await tp50.strategy.ctx.arm_broker_stop(65, trigger, 9, product=Product.DELIVERY)
        old_stop_ids = set(tp50.broker_stop_limits)
        assert len(old_stop_ids) == 2
        monkeypatch.setattr(tp100.config, "auto_armed", False)
        now[0] += timedelta(milliseconds=250)
        await tick(119.40)
        await tp50.ticks.join()
        assert all(broker.orders[old].status == OrderStatus.OPEN for old in old_stop_ids)
        now[0] += timedelta(milliseconds=250)
        await tick(121)
        await until(lambda: tp50.position == 260)
        assert tp50.opening_reentry is not None
        assert set(tp50.opening_reentry.exit_order_ids) == old_stop_ids
        assert all(broker.orders[old].filled_quantity == 0 for old in old_stop_ids)
        now[0] += timedelta(milliseconds=250)
        await tick(121.10)
        await until(lambda: len(tp50.broker_stop_limits) == 3 and tp50.broker_stop_action is None)
        new_stop, = set(tp50.broker_stop_limits) - old_stop_ids
        assert broker.orders[new_stop].quantity == 130

        await runner.drain()
        await runner.stop(tp50.id)
        await runner.start(tp50.id)
        tp50 = runner.running[tp50.id]
        assert set(tp50.opening_reentry.exit_order_ids) == old_stop_ids
        broker._triggered.update(old_stop_ids)
        await broker._match_limit_orders()
        await until(lambda: tp50.position == 130 and tp50.opening_reentry is None)
        assert set(tp50.broker_stop_limits) == {new_stop}

        now[0] += timedelta(seconds=1)
        await tick(119)
        await broker._match_limit_orders()
        await until(lambda: tp100.position == tp50.position == 0)
        assert broker.orders[stop100].status == OrderStatus.FILLED
        assert broker.orders[new_stop].status == OrderStatus.FILLED

    run(client, exercise)


@pytest.mark.parametrize(("deployment_key", "target"), [(None, 100), (OPEN_REFERENCE_TP50_KEY, 50)])
def test_one_snapshot_starts_independent_stream_only_legs(client, monkeypatch, deployment_key, target):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    monkeypatch.setattr(service, "name", "fyers")
    # This replay compresses an opening session into a few wall-clock ticks.
    monkeypatch.setattr(service._orders_limit, "acquire", AsyncMock())
    now = [PREOPEN - timedelta(minutes=1)]
    for module in (db, opening, runner_module, broker_service):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    payload = {"account_id": ACCOUNT}
    if deployment_key is not None:
        payload["deployment_key"] = deployment_key

    async def setup_account():
        async with db.session() as session, session.begin():
            account = await session.get(BrokerAccount, ACCOUNT)
            account.broker = "fyers"

    run(client, setup_account)
    call, put = option(24_200, "CE"), option(24_500, "PE")
    chain = AsyncMock(return_value=[call, put])
    subscribe = AsyncMock()
    unsubscribe = AsyncMock()
    snapshot = Mock(return_value=(24_342, int((PREOPEN - timedelta(minutes=6)).timestamp())))
    monkeypatch.setattr(broker, "get_option_contracts", chain)
    monkeypatch.setattr(broker, "subscribe", subscribe)
    monkeypatch.setattr(broker, "unsubscribe", unsubscribe)
    monkeypatch.setattr(broker, "stream_index_snapshot", snapshot)
    broker_lot = AsyncMock(return_value=65)
    monkeypatch.setattr(broker, "get_lot_size", broker_lot)
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))
    broker.prices.update({call.symbol: 120, put.symbol: 105})
    quoted = {call.symbol}

    async def stream_depth(symbol, **kwargs):
        if symbol not in quoted:
            return None
        price = broker.prices[symbol]
        return Depth(bid=price - 0.05, ask=price, source="stream", age_ms=0)

    monkeypatch.setattr(broker, "get_stream_depth", stream_depth)
    rest_depth = AsyncMock(side_effect=AssertionError("Entry consulted REST depth"))
    monkeypatch.setattr(broker, "get_depth", rest_depth)

    invalid = client.post("/api/strategies/opening-option-pair", headers=AUTH,
                          json={**payload, "ce_quantity": 65, "pe_quantity": 1801})
    assert invalid.status_code == 422 and "PE allows" in invalid.json()["detail"]
    assert client.get("/api/strategies", headers=AUTH).json()["strategies"] == []

    response = client.post("/api/strategies/opening-option-pair", headers=AUTH,
                           json={**payload, "ce_quantity": 65, "pe_quantity": 130})
    assert response.status_code == 201, response.text
    ids = {row["opening_option"]["side"]: row["id"] for row in response.json()["strategies"]}
    assert all(row["opening_option"]["armed"] for row in response.json()["strategies"])
    assert {row["opening_option"]["deployment_key"] for row in response.json()["strategies"]} == {
        deployment_key or OPEN_REFERENCE_KEY,
    }
    assert {row["opening_option"]["side"]: row["fixed_quantity"]
            for row in response.json()["strategies"]} == {"CE": 65, "PE": 130}
    assert not runner.running
    edited = client.patch(f"/api/strategies/{ids['PE']}", headers=AUTH, json={"fixed_quantity": 195})
    assert edited.status_code == 200, edited.text
    assert edited.json()["fixed_quantity"] == 195

    run(client, runner.opening_options.prepare, now[0])
    snapshot.assert_not_called()
    now[0] = PREOPEN
    run(client, runner.opening_options.prepare, now[0])
    run(client, runner.opening_options.prepare, now[0])
    snapshot.assert_called_once_with(NIFTY_SPOT)
    chain.assert_awaited_once_with(NIFTY_SPOT)
    assert subscribe.await_args_list[0].args == ([NIFTY_SPOT],)
    assert set(tuple(request.args[0]) for request in subscribe.await_args_list[1:3]) == {
        (call.symbol,), (put.symbol,),
    }
    unsubscribe.assert_awaited_once_with([NIFTY_SPOT])
    assert runner.running[ids["CE"]].symbol == call.symbol
    assert runner.running[ids["PE"]].symbol == put.symbol

    async def settle_actions(inst):
        while True:
            await inst.ticks.join()
            tasks = [task for task in (inst.strategy.ctx.opening_entry_action, inst.broker_stop_action) if task is not None]
            if not tasks:
                return
            await asyncio.wait_for(asyncio.gather(*(asyncio.shield(task) for task in tasks)), 1)

    async def tick(contract, price, received_ns=None, *, settle=True):
        broker.prices[contract.symbol] = price
        await runner.on_tick(ACCOUNT, contract.symbol, price, at=now[0],
                             received_ns=received_ns if received_ns is not None else monotonic_ns(),
                             traded_epoch=int(now[0].timestamp()))
        inst = runner.running[ids[contract.kind]]
        if settle:
            await settle_actions(inst)
        else:
            await inst.ticks.join()

    now[0] = PREOPEN + timedelta(minutes=1)
    run(client, tick, call, 120)
    run(client, tick, put, 105)
    now[0] += timedelta(seconds=1)
    run(client, tick, call, 120.50)
    run(client, tick, put, 105.50)
    assert runner.running[ids["CE"]].position == 65
    assert runner.running[ids["PE"]].position == 0
    quoted.add(put.symbol)
    run(client, tick, put, 105.55)
    assert runner.running[ids["PE"]].position == 195
    rest_depth.assert_not_called()
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 120.60)
    run(client, tick, put, 105.65)
    stops = {order.symbol: order for order in broker.orders.values()
             if order.order_type == OrderType.SL}
    assert set(stops) == {call.symbol, put.symbol}
    for contract, quantity, trigger in ((call, 65, 119.50), (put, 195, 104.55)):
        stop = stops[contract.symbol]
        assert (stop.side, stop.status, stop.quantity) == (Side.SELL, OrderStatus.OPEN, quantity)
        assert stop.trigger_price == pytest.approx(trigger)
        assert stop.limit_price == pytest.approx(trigger - 9)

    async def checkpoints():
        await runner.drain()
        async with db.session() as session:
            rows = (await session.scalars(select(StrategyInstance).where(StrategyInstance.id.in_(ids.values())))).all()
        return {row.id: row.strategy_state for row in rows}

    saved = run(client, checkpoints)
    assert saved[ids["CE"]]["opening_reference"] == 12_000
    assert saved[ids["PE"]]["opening_reference"] == 10_500
    assert saved[ids["CE"]]["day_open"] == 12_000
    assert saved[ids["PE"]]["day_open"] == 10_500
    timing = client.get(f"/api/strategies/{ids['CE']}/latency", headers=AUTH).json()["tick_to_dispatch"]
    assert timing["samples"] == 1
    assert timing["p50_ms"] == timing["p95_ms"] == timing["p99_ms"]

    run(client, runner.stop, ids["CE"])
    run(client, runner.start, ids["CE"])
    recovered = runner.running[ids["CE"]]
    assert recovered.position == 65
    assert recovered.broker_stop_limits == {stops[call.symbol].id: 110.50}
    assert recovered.strategy.opening_status(now[0]) == "Opening reference captured"
    assert snapshot.call_count == 1

    invalid_live = client.post("/api/strategies/opening-option-pair", headers=AUTH,
                               json={**payload, "ce_quantity": 1})
    assert invalid_live.status_code == 422 and "multiple of 65" in invalid_live.json()["detail"]
    resized = client.post("/api/strategies/opening-option-pair", headers=AUTH,
                          json={**payload, "ce_lots": 1, "pe_quantity": 650})
    assert resized.status_code == 201, resized.text
    assert runner.running[ids["CE"]].strategy.ctx.quantity == 65
    assert runner.running[ids["PE"]].strategy.ctx.quantity == 650
    assert runner.running[ids["PE"]].position == 195

    # One settled leg can release its feed while the other still has exposure.
    now[0] += timedelta(seconds=1)
    run(client, tick, put, 105.50 + target)
    assert runner.running[ids["PE"]].position == 195
    async def target_during_delayed_cancel():
        requested, confirmed = asyncio.Event(), asyncio.Event()
        real_cancel = broker.cancel_order
        original = stops[put.symbol]
        inst = runner.running[ids["PE"]]

        async def delayed_cancel(order_id):
            assert order_id == original.id
            requested.set()
            await confirmed.wait()
            return await real_cancel(order_id)

        with monkeypatch.context() as patch:
            patch.setattr(broker, "cancel_order", delayed_cancel)
            try:
                await asyncio.wait_for(tick(put, 105.60 + target, settle=False), 1)
                await asyncio.wait_for(requested.wait(), 1)
                now[0] += timedelta(milliseconds=25)
                await asyncio.wait_for(tick(put, 105.45 + target, settle=False), 1)
                assert inst.last_price == 105.45 + target
                assert inst.position == 195
                assert sum(order.symbol == put.symbol and order.side == Side.SELL
                           for order in broker.orders.values()) == 1
            finally:
                confirmed.set()
            await asyncio.wait_for(settle_actions(inst), 1)

    run(client, target_during_delayed_cancel)
    run(client, runner.drain)
    assert runner.running[ids["PE"]].position == 0
    assert broker.orders[stops[put.symbol].id].status == OrderStatus.CANCELLED
    release_at = datetime.combine(PREOPEN.date(), RELEASE_AT, opening.IST)
    unsubscribe.reset_mock()
    assert not run(client, runner.opening_options.release_flat_legs, release_at - timedelta(seconds=1))
    unsubscribe.assert_not_called()
    assert run(client, runner.opening_options.release_flat_legs, release_at)
    assert ids["PE"] not in runner.running
    assert ids["CE"] in runner.running
    unsubscribe.assert_awaited_once_with([put.symbol])
    pe = client.get(f"/api/strategies/{ids['PE']}", headers=AUTH).json()
    ce = client.get(f"/api/strategies/{ids['CE']}", headers=AUTH).json()
    assert pe["symbol"] == NIFTY_SPOT and pe["opening_option"]["selected_on"] is None
    assert ce["symbol"] == call.symbol and ce["opening_option"]["selected_on"] == PREOPEN.date().isoformat()

    # A gap through the first limit can only send a replacement after FYERS
    # confirms the old stop is terminal.
    stop_id = stops[call.symbol].id
    with monkeypatch.context() as patch:
        patch.setattr(broker, "cancel_order", AsyncMock(side_effect=OrderError("Cancel not confirmed")))
        run(client, tick, call, 108)
    assert broker.orders[stop_id].status == OrderStatus.OPEN
    assert recovered.position == 65
    assert sum(order.symbol == call.symbol and order.side == Side.SELL
               for order in broker.orders.values()) == 1
    monkeypatch.setattr(broker, "get_depth", stream_depth)
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 108)
    assert broker.orders[stop_id].status == OrderStatus.CANCELLED
    replacement, = [order for order in broker.orders.values()
                    if order.symbol == call.symbol and order.side == Side.SELL
                    and order.id != stop_id]
    assert replacement.status == OrderStatus.FILLED
    assert replacement.quantity == 65
    assert replacement.limit_price < stops[call.symbol].limit_price
    run(client, runner.drain)
    run(client, runner.stop, ids["CE"])  # Also clear a settled leg whose worker already stopped.
    assert not run(client, runner.opening_options.release_flat_legs, release_at + timedelta(seconds=2))
    assert not runner.running
    assert unsubscribe.await_args.args == ([call.symbol],)
    for instance_id in ids.values():
        leg = client.get(f"/api/strategies/{instance_id}", headers=AUTH).json()
        assert leg["status"] == "stopped"
        assert leg["opening_option"]["armed"]
        assert leg["symbol"] == NIFTY_SPOT
        assert leg["opening_option"]["selected_on"] is None
        assert leg["lot_size"] == 65

    # The same symbols can be selected again, but the prior premiums are discarded.
    now[0] = PREOPEN + timedelta(days=1)
    snapshot.return_value = (24_342, int((now[0] - timedelta(minutes=6)).timestamp()))
    broker_lot.return_value = 50
    run(client, runner.opening_options.prepare, now[0])
    assert set(runner.running) == set(ids.values())
    assert runner.running[ids["CE"]].strategy.ctx.quantity == 50
    assert runner.running[ids["PE"]].strategy.ctx.quantity == 650
    assert all(
        not {"opening_reference", "day_open"} & state.keys()
        for state in run(client, checkpoints).values()
    )
    now[0] += timedelta(minutes=1)
    run(client, tick, call, 123)
    run(client, tick, put, 108)
    fresh = run(client, checkpoints)
    assert fresh[ids["CE"]]["opening_reference"] == 12_300
    assert fresh[ids["PE"]]["opening_reference"] == 10_800

    now[0] += timedelta(seconds=1)
    run(client, tick, call, 130)
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 130.10)
    leg = runner.running[ids["CE"]]
    assert leg.position == 50
    old_stop_id, = leg.broker_stop_limits
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 128.50)
    assert broker.orders[old_stop_id].status == OrderStatus.OPEN
    assert broker.orders[old_stop_id].filled_quantity == 0

    # The overlap uses the existing position cap, even when the old sell is working.
    with monkeypatch.context() as patch:
        patch.setattr(leg.config, "max_position", 75)
        now[0] += timedelta(milliseconds=250)
        run(client, tick, call, 131)
        assert leg.position == 50 and leg.opening_reentry is None
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 132)
    async def wait_for_overlap():
        while leg.position != 100:
            await asyncio.sleep(0.01)

    async def wait_for_confirmed_overlap():
        await asyncio.wait_for(wait_for_overlap(), 1)
        await settle_actions(leg)

    run(client, wait_for_confirmed_overlap)
    assert leg.opening_reentry.exit_order_id == old_stop_id
    assert leg.opening_reentry.entry_price == pytest.approx(132)
    assert broker.orders[old_stop_id].filled_quantity == 0
    new_buy_id = leg.opening_reentry.entry_order_id
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 132.10)
    assert leg.position == 100
    assert leg.opening_reentry.entry_order_id == new_buy_id
    overlap_stop, = set(leg.broker_stop_limits) - {old_stop_id}
    assert broker.orders[old_stop_id].status == OrderStatus.OPEN
    assert broker.orders[overlap_stop].quantity == 50
    assert broker.orders[overlap_stop].trigger_price == pytest.approx(131)

    run(client, runner.drain)
    async def use_old_reentry_record():
        # Simulate a signal persisted before the full old-sell list was added.
        async with db.session() as session, session.begin():
            signal = await session.scalar(select(StrategySignal).where(StrategySignal.order_id == new_buy_id))
            assert signal.timings["reentry_exit_order_ids"] == [old_stop_id]
            signal.timings = {key: value for key, value in signal.timings.items()
                              if key != "reentry_exit_order_ids"}

    run(client, use_old_reentry_record)
    run(client, runner.stop, ids["CE"])
    run(client, runner.start, ids["CE"])
    leg = runner.running[ids["CE"]]
    assert leg.position == 100
    assert leg.opening_reentry.exit_order_id == old_stop_id
    assert leg.opening_reentry.entry_order_id == new_buy_id
    assert set(leg.broker_stop_limits) == {old_stop_id, overlap_stop}

    # The simulated broker missed the trigger tick because tick() only drives the
    # strategy. Activate that original stop and fill it at the recovered bid.
    broker._triggered.add(old_stop_id)
    run(client, broker._match_limit_orders)
    run(client, settle_actions, leg)
    assert broker.orders[old_stop_id].status == OrderStatus.FILLED
    assert leg.position == 50 and leg.opening_reentry is None
    assert leg.symbol_entry_fills[call.symbol][0] == pytest.approx(132)
    fresh_stop_id, = leg.broker_stop_limits
    assert fresh_stop_id == overlap_stop
    assert broker.orders[fresh_stop_id].trigger_price == pytest.approx(131)
    assert broker.orders[fresh_stop_id].limit_price == pytest.approx(122)

    # Exercise the usual stop and TP50's own target while the old sell is still open.
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 130.50)
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 134)
    assert leg.position == 100 and broker.orders[fresh_stop_id].filled_quantity == 0
    now[0] += timedelta(milliseconds=250)
    exit_price = 134 + target if target == 50 else 132.90
    run(client, tick, call, exit_price, leg.opening_reentry.entry_received_ns - 1)
    assert leg.position == 100 and broker.orders[fresh_stop_id].status == OrderStatus.OPEN
    if target == 50:
        run(client, tick, call, exit_price - 0.05)
        assert leg.position == 100 and broker.orders[fresh_stop_id].status == OrderStatus.OPEN
    run(client, tick, call, exit_price)
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, exit_price)
    assert broker.orders[fresh_stop_id].status == OrderStatus.CANCELLED
    assert leg.position == 0
    exits = [order for order in broker.orders.values()
             if order.symbol == call.symbol and order.side == Side.SELL
             and order.quantity == 100]
    assert len(exits) == 1 and exits[0].status == OrderStatus.FILLED

    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 123)
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 136)
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 136.10)
    preceding_stop, = leg.broker_stop_limits
    now[0] += timedelta(milliseconds=250)
    run(client, tick, call, 134.50)
    async def fill_previous_sell_first():
        real_place = broker.place_order
        dispatched = asyncio.Event()

        async def previous_sell_fills_before_the_new_buy(request):
            if request.side == Side.BUY and request.symbol == call.symbol:
                assert broker.orders[preceding_stop].status == OrderStatus.OPEN
                assert leg.opening_reentry.exit_order_id == preceding_stop
                broker._triggered.add(preceding_stop)
                await broker._match_limit_orders()
                assert leg.position == 0
                dispatched.set()
            return await real_place(request)

        with monkeypatch.context() as patch:
            patch.setattr(broker, "place_order", previous_sell_fills_before_the_new_buy)
            now[0] += timedelta(milliseconds=250)
            await tick(call, 138, settle=False)
            await asyncio.wait_for(dispatched.wait(), 1)
            await settle_actions(leg)

    run(client, fill_previous_sell_first)
    assert leg.position == 50 and leg.opening_reentry is None, [
        (pending.side, pending.quantity, pending.rest_error) for pending in runner._pending_submissions.values()
    ]
    assert leg.symbol_entry_fills[call.symbol][0] == pytest.approx(138)
    successor_stop, = leg.broker_stop_limits
    assert broker.orders[successor_stop].trigger_price == pytest.approx(137)

    reset = client.patch(f"/api/strategies/{ids['PE']}", headers=AUTH, json={"fixed_quantity": None})
    assert reset.status_code == 200 and reset.json()["fixed_quantity"] is None
    assert runner.running[ids["PE"]].strategy.ctx.quantity == 50

    stopped = client.post("/api/strategies/stop-all", headers=AUTH)
    assert set(stopped.json()["stopped"]) == set(ids.values())
    for instance_id in ids.values():
        leg = client.get(f"/api/strategies/{instance_id}", headers=AUTH).json()
        assert not leg["opening_option"]["armed"]
