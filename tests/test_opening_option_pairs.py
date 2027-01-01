import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial
from time import monotonic_ns
from unittest.mock import AsyncMock, Mock, call as mock_call

import pytest

from app.brokers import OrderError
from app.brokers.arrow_depth import ArrowDepthFeed
from app.brokers.base import Candle, Depth, OptionContract
from app.core import broker_service, db
from app.core.preflight import check_opening_strategy_restart
from app.orders.schemas import OrderStatus, OrderType, Side
from app.strategies import runner as runner_module
from app.strategies.builtin import nifty_opening_ema_auto as ema_live
from app.strategies.builtin import nifty_open_reference_futures as opening
from app.strategies.opening_option_pairs import (
    LEG_KEYS, NIFTY_SPOT, OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY, RELEASE_AT, SIDES, select_pair,
)
from tests.conftest import ACCOUNT, AUTH, run, runtime
from tests.test_arrow_broker import CREDENTIALS
from tests.test_nifty_open_reference_futures import flat_minute_history, prime_ema


SELECTION = datetime(2026, 12, 10, 9, 15, 30, tzinfo=opening.IST)
EXPIRY = SELECTION.date() + timedelta(days=5)


def option(strike, kind, expiry=EXPIRY):
    return OptionContract(f"NSE:NIFTY26DEC{strike}{kind}", kind, strike, expiry, 65)


def test_strikes_are_200_itm_from_nearest_100_atm_for_same_expiry():
    chain = [option(strike, kind) for strike in range(24_100, 24_601, 50) for kind in LEG_KEYS]
    chain.append(option(24_100, "CE", EXPIRY + timedelta(days=7)))
    assert select_pair(chain, 24_349.99, SELECTION.date()) == {
        "CE": option(24_100, "CE"), "PE": option(24_500, "PE"),
    }
    assert select_pair(chain, 24_350, SELECTION.date()) == {
        "CE": option(24_200, "CE"), "PE": option(24_600, "PE"),
    }
    chain.remove(option(24_100, "CE"))
    with pytest.raises(OrderError, match="nearest NIFTY expiry"):
        select_pair(chain, 24_349.99, SELECTION.date())


def test_release_restart_leaves_armed_strategies_online_in_session(client, monkeypatch):
    runner = client.app.state.strategy_runner
    monkeypatch.setattr(runtime(client).service, "name", "fyers")
    run(client, check_opening_strategy_restart, SELECTION)
    run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65}, OPEN_REFERENCE_TP50_KEY)
    with pytest.raises(RuntimeError, match="Restart after 15:45 IST"):
        run(client, check_opening_strategy_restart, SELECTION)
    run(client, check_opening_strategy_restart, SELECTION.replace(hour=15, minute=45))


def test_retired_auto_legs_disarm_and_archive_only_when_settled(client, monkeypatch):
    runner = client.app.state.strategy_runner
    deployments = list(runner.deployments.values())
    retired = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65}, OPEN_REFERENCE_KEY)
    retained = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 130})
    retained_keys = {row.deployment_key for row in retained}

    run(client, runner.sync, [replace(dep, label=f"Old {dep.key}") if dep.key in retained_keys else dep
                              for dep in deployments])
    run(client, runner.sync, deployments)

    unsettled = {retired[0].id}

    async def has_unsettled(row):
        return row.id in unsettled

    monkeypatch.setattr(runner, "has_unsettled_execution", has_unsettled)
    assert run(client, runner.opening_options.release_flat_legs, SELECTION)
    for row in retired:
        instance = client.get(f"/api/strategies/{row.id}", headers=AUTH).json()
        assert instance["opening_option"]["retired"]
        assert not instance["opening_option"]["armed"]
        assert instance["status"] == ("stopped" if row.id in unsettled else "archived")
        assert client.post(f"/api/strategies/{row.id}/start", headers=AUTH).status_code == 409
    assert client.delete(f"/api/strategies/{retired[0].id}", headers=AUTH).status_code == 409

    unsettled.clear()
    assert not run(client, runner.opening_options.release_flat_legs, SELECTION)
    assert client.get(f"/api/strategies/{retired[0].id}", headers=AUTH).json()["status"] == "archived"
    for row in retained:
        instance = client.get(f"/api/strategies/{row.id}", headers=AUTH).json()
        side = SIDES[row.deployment_key]
        assert instance["label"] == f"NIFTY 09:16 Crossover Arm · {side}"
        assert instance["opening_option"]["armed"]
        assert instance["fixed_quantity"] == (130 if side == "CE" else None)


@pytest.mark.parametrize("broker", ["fyers", "arrow"])
def test_only_one_auto_option_pair_can_be_armed_through_api(client, broker):
    account = client.post("/api/accounts", headers=AUTH, json={
        "broker": broker, "label": f"Offline {broker}",
        "credentials": CREDENTIALS if broker == "arrow" else {"client_id": "XB12345-100", "secret_key": "unused"},
    }).json()
    url = "/api/strategies/opening-option-pair"
    settings = {"account_id": account["id"], "ce_quantity": 65}
    assert client.post(url, headers=AUTH, json={**settings, "deployment_key": OPEN_REFERENCE_KEY}).status_code == 422
    response = client.post(url, headers=AUTH, json=settings)
    assert response.status_code == 201, response.text
    legs = response.json()["strategies"]
    assert {leg["opening_option"]["side"] for leg in legs} == {"CE", "PE"}
    assert all(leg["opening_option"]["deployment_key"] == OPEN_REFERENCE_TP50_KEY for leg in legs)


def test_catalog_has_one_opening_reference_entry_and_keeps_direct_manual_access(client):
    url = "/api/strategies/catalog"
    catalog = client.get(url, headers=AUTH).json()["strategies"]
    keys = {strategy["key"] for strategy in catalog}
    assert keys & {OPEN_REFERENCE_KEY, OPEN_REFERENCE_TP50_KEY, *SIDES} == {OPEN_REFERENCE_TP50_KEY}
    assert client.get(f"{url}/{OPEN_REFERENCE_KEY}", headers=AUTH).json()["key"] == OPEN_REFERENCE_KEY
    detail = client.get(f"{url}/{OPEN_REFERENCE_TP50_KEY}", headers=AUTH).json()
    auto = detail["opening_option_details"]
    assert "09:15:30–09:16:00 IST" in auto["description"]
    assert {rule["kind"] for rule in auto["rules"]} == {"filter", "entry_long", "exit"}
    assert {param["name"]: param["value"] for param in auto["params"]} == {
        "selection_time": "09:15:30", "reference_candle": "09:15:30–09:16:00",
        "evaluation_start": "09:16:00 IST", "stop_offset": 5,
        "trade_target": 80, "entry_cutoff": "13:00", "session_exit": "15:00",
    }
    assert all(rule["kind"] != "entry_short" for rule in detail["rules"])


def test_target_variants_share_preopen_snapshot_but_keep_separate_settings(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(db, "utcnow", lambda: SELECTION)
    monkeypatch.setattr(runner, "start", AsyncMock())
    monkeypatch.setattr(broker, "subscribe", AsyncMock())
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    call, put = option(24_200, "CE"), option(24_500, "PE")
    active_call = option(24_100, "CE")
    chain = AsyncMock(return_value=[call, put, active_call])
    snapshot = Mock(return_value=(24_342, int((SELECTION - timedelta(seconds=6)).timestamp())))
    monkeypatch.setattr(broker, "get_option_contracts", chain)
    monkeypatch.setattr(broker, "stream_index_snapshot", snapshot)

    original = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65}, OPEN_REFERENCE_KEY)
    copy = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 130}, OPEN_REFERENCE_TP50_KEY)
    run(client, runner.opening_options.prepare, SELECTION)
    snapshot.assert_called_once_with(NIFTY_SPOT)
    chain.assert_awaited_once_with(NIFTY_SPOT)
    assert {request.args[0] for request in runner.start.await_args_list} == {row.id for row in original + copy}
    for rows, ce_units, expected_call in ((original, 65, call), (copy, 130, active_call)):
        instances = [client.get(f"/api/strategies/{row.id}", headers=AUTH).json() for row in rows]
        legs = {leg["opening_option"]["side"]: leg for leg in instances}
        assert legs["CE"]["fixed_quantity"] == ce_units
        assert (legs["CE"]["symbol"], legs["PE"]["symbol"]) == (expected_call.symbol, put.symbol)


@pytest.mark.parametrize("failure", ["connection", "spot subscription", "snapshot", "chain", "option subscription"])
def test_transient_preopen_selection_failure_retries_both_variants(client, monkeypatch, failure):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [SELECTION]
    call, put = option(24_100, "CE"), option(24_500, "PE")
    chain = AsyncMock(return_value=[call, put])
    snapshot = Mock(return_value=(24_300, int(SELECTION.timestamp())))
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

    original = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65}, OPEN_REFERENCE_KEY)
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


def test_arrow_crossover_pair_selects_from_index_packet_with_non_epoch_timestamp(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    spot_epoch = int(SELECTION.timestamp())
    call, put = option(24_100, "CE"), option(24_500, "PE")
    feed = ArrowDepthFeed("app", "token", None, lambda *_: None)
    feed._connected = True
    feed._wanted = {NIFTY_SPOT}
    feed._active[(1, 26000)] = NIFTY_SPOT
    packet = {"exch_seg": 1, "token": 26000, "bid_px": [0], "ask_px": [0],
              "ltp": 2_430_000, "ts": 185_171_717_341_640, "ltt": spot_epoch}
    feed._on_tick(packet | {"ltt": 0})
    assert feed.index_snapshot(NIFTY_SPOT) is None
    feed._on_tick(packet)
    feed._on_tick(packet | {"ltp": 2_450_000, "ltt": spot_epoch - 30})

    monkeypatch.setattr(db, "utcnow", lambda: SELECTION)
    monkeypatch.setattr(service, "name", "arrow")
    monkeypatch.setattr(broker, "stream_index_snapshot", feed.index_snapshot)
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(runner, "start", AsyncMock())
    rows = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {}, OPEN_REFERENCE_TP50_KEY)
    run(client, runner.opening_options.prepare, SELECTION)

    assert {request.args[0] for request in runner.start.await_args_list} == {row.id for row in rows}
    for row, contract in zip(rows, (call, put), strict=True):
        instance = client.get(f"/api/strategies/{row.id}", headers=AUTH).json()
        assert instance["symbol"] == contract.symbol
        assert instance["last_error"] is None


def test_preopen_retries_one_unsettled_leg_without_restarting_ready_legs(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [SELECTION]
    for module in (db, opening, runner_module):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "fyers")
    call, put = option(24_100, "CE"), option(24_500, "PE")
    snapshot = Mock(return_value=(24_300, int(SELECTION.timestamp())))
    subscribe = AsyncMock()
    monkeypatch.setattr(broker, "stream_index_snapshot", snapshot)
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))
    monkeypatch.setattr(broker, "subscribe", subscribe)
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    start = AsyncMock(wraps=runner.start)
    monkeypatch.setattr(runner, "start", start)

    original = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65}, OPEN_REFERENCE_KEY)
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
    runner.opening_options._selection_snapshots.clear()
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
    now = [SELECTION]
    call, put = option(24_100, "CE"), option(24_500, "PE")
    monkeypatch.setattr(db, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "stream_index_snapshot", Mock(return_value=(24_342, int(SELECTION.timestamp()))))
    monkeypatch.setattr(runner, "start", AsyncMock())

    async def subscribe(symbols):
        if symbols != [NIFTY_SPOT]:
            now[0] = SELECTION + timedelta(minutes=1)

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
    call, put = option(24_100, "CE"), option(24_500, "PE")
    monkeypatch.setattr(db, "utcnow", lambda: SELECTION)
    monkeypatch.setattr(service, "name", "fyers")
    service.add_watcher(lambda: {call.symbol, put.symbol})
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "stream_index_snapshot", Mock(return_value=(24_342, int(SELECTION.timestamp()))))
    monkeypatch.setattr(broker, "unconfirmed_subscriptions", Mock(return_value={call.symbol}), raising=False)
    monkeypatch.setattr(broker, "subscribe", AsyncMock())
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    monkeypatch.setattr(runner, "start", AsyncMock())

    run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65})
    run(client, runner.opening_options.prepare, SELECTION)

    assert mock_call([call.symbol]) in broker.subscribe.await_args_list
    assert mock_call([put.symbol]) not in broker.subscribe.await_args_list
    assert runner.start.await_count == 2


def test_selector_warms_provisional_option_books_before_selection_without_binding_strikes(client, monkeypatch):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [SELECTION - timedelta(seconds=10)]
    spot = [24_342]
    call, put = option(24_100, "CE"), option(24_500, "PE")
    selected_call, selected_put = option(24_200, "CE"), option(24_600, "PE")
    monkeypatch.setattr(db, "utcnow", lambda: now[0])
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put, selected_call, selected_put]))
    monkeypatch.setattr(broker, "stream_index_snapshot", lambda _: (spot[0], int(now[0].timestamp())))
    monkeypatch.setattr(broker, "subscribe", AsyncMock())
    monkeypatch.setattr(broker, "unsubscribe", AsyncMock())
    monkeypatch.setattr(runner, "start", AsyncMock())

    rows = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65, "PE": 65})
    run(client, runner.opening_options.prepare, now[0])
    assert broker.subscribe.await_args_list == [
        mock_call([NIFTY_SPOT]), mock_call(sorted([call.symbol, put.symbol, selected_call.symbol, selected_put.symbol])),
    ]
    runner.start.assert_not_awaited()
    assert all(row.symbol == NIFTY_SPOT for row in rows)

    now[0] = SELECTION
    spot[0] = 24_420
    run(client, runner.opening_options.prepare, now[0])
    assert broker.subscribe.await_count == 2
    warmed_symbols = set().union(*(call.args[0] for call in broker.unsubscribe.await_args_list))
    assert {call.symbol, put.symbol} <= warmed_symbols
    instances = [client.get(f"/api/strategies/{row.id}", headers=AUTH).json() for row in rows]
    assert {row["symbol"] for row in instances} == {selected_call.symbol, selected_put.symbol}


@pytest.mark.parametrize(("exit_kind", "expected_gain"), [
    ("initial_stop", -7),
    ("stop_after_75_points", -7),
    ("target", 80),
])
@pytest.mark.parametrize("broker_name", ["fyers", "arrow"])
def test_active_pair_buys_each_opening_body_breakout_and_exits_each_leg_independently(
    client, monkeypatch, exit_kind, expected_gain, broker_name,
):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [SELECTION]
    for module in (db, opening, runner_module, broker_service, ema_live):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    receipt = monotonic_ns()
    for module in (runner_module, ema_live):
        monkeypatch.setattr(module, "monotonic_ns", lambda: receipt)
    monkeypatch.setattr(service, "name", broker_name)
    monkeypatch.setattr(service._orders_limit, "acquire", AsyncMock())
    call, put = option(24_100, "CE"), option(24_500, "PE")
    if broker_name == "arrow":
        call = replace(call, symbol="NFO:NIFTY15DEC26C24100")
        put = replace(put, symbol="NFO:NIFTY15DEC26P24500")
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))

    unavailable_books = set()

    def book(symbol, **kwargs):
        if symbol in unavailable_books:
            return None
        price = broker.prices[symbol]
        return Depth(bid=price, ask=price, source="stream", age_ms=0)

    monkeypatch.setattr(broker, "stream_depth_snapshot", book)
    broker.prices.update({call.symbol: 100, put.symbol: 200})
    rows = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65, "PE": 130})
    now[0] = SELECTION - timedelta(seconds=10)
    monkeypatch.setattr(broker, "stream_index_snapshot", lambda _: (24_342, int(now[0].timestamp())))
    run(client, runner.opening_options.prepare, now[0])
    for offset, symbol, price in ((-1, call.symbol, 150), (0, call.symbol, 100), (1, put.symbol, 200)):
        now[0] = SELECTION + timedelta(seconds=offset)
        run(client, partial(runner.on_tick, at=now[0], traded_epoch=int(now[0].timestamp())), ACCOUNT, symbol, price)
    now[0] = SELECTION + timedelta(seconds=2)
    run(client, runner.opening_options.prepare, now[0])
    ce, pe = (runner.running[row.id] for row in rows)

    async def trade(inst, offset, price):
        nonlocal receipt
        now[0] = SELECTION + timedelta(seconds=offset)
        receipt = monotonic_ns()
        broker.prices[inst.symbol] = price
        await runner.on_tick(ACCOUNT, inst.symbol, price, at=now[0], received_ns=receipt,
                             traded_epoch=int(now[0].timestamp()))
        async with asyncio.timeout(2):
            await inst.ticks.join()
            if action := inst.strategy.ctx.opening_exit_action:
                await asyncio.shield(action)
        await broker._drain_order_updates()
        await runner.drain()

    run(client, trade, ce, 15, 150)
    run(client, trade, pe, 15, 300)
    run(client, trade, ce, 17, 80)
    run(client, trade, ce, 29, 90)
    run(client, trade, pe, 29, 190)
    assert not broker.orders

    run(client, trade, pe, 30, 180)
    assert not broker.orders
    unavailable_books.add(put.symbol)
    run(client, trade, ce, 30, 102)
    assert (ce.position, pe.position) == (65, 0)
    unavailable_books.clear()
    unavailable_books.add(call.symbol)
    run(client, trade, pe, 30, 205)
    assert (ce.position, pe.position) == (65, 130)
    assert [order.side for order in broker.orders.values()] == [Side.BUY, Side.BUY]
    unavailable_books.clear()

    run(client, trade, pe, 31, 195.05)
    if exit_kind == "initial_stop":
        run(client, trade, ce, 31, 95.05)
        assert (ce.position, pe.position) == (65, 130)
        run(client, trade, ce, 31, 95)
    elif exit_kind == "stop_after_75_points":
        run(client, trade, ce, 31, 177)
        assert ce.strategy._active_stop() == 95
        legacy = ce.strategy_state | {"breakout_profit_stop": 152}
        run(client, runner.save_strategy_state, ce, legacy)
        run(client, runner.stop, ce.id)
        run(client, runner.start, ce.id)
        ce = runner.running[ce.id]
        assert ce.strategy._active_stop() == 95
        run(client, trade, ce, 33, 152)
        assert ce.position == 65
        run(client, trade, ce, 34, 95)
    else:
        run(client, trade, ce, 31, 181.95)
        assert ce.position == 65
        run(client, trade, ce, 32, 182)
    assert ce.strategy.points.realized == pytest.approx(expected_gain)
    assert (ce.position, pe.position) == (0, 130)
    assert ce.strategy.basket.halt_reason is None
    run(client, trade, pe, 35, 195)
    assert (ce.position, pe.position) == (0, 0)
    if exit_kind == "initial_stop":
        legacy = {key: value for key, value in ce.strategy_state.items() if key != "breakout_low"}
        run(client, runner.save_strategy_state, ce, legacy)
        bar = Candle(SELECTION, 100, 150, 80, 90)
        monkeypatch.setattr(runner_module.StrategyContext, "five_second_history",
                            AsyncMock(return_value=[bar, bar]))
        run(client, runner.stop, ce.id)
        run(client, runner.start, ce.id)
        ce = runner.running[ce.id]

        async def recover_range():
            ce.strategy._refresh_breakout_range(now[0])
            if task := ce.strategy._range_task:
                await task
                ce.strategy._refresh_breakout_range(now[0])

        run(client, recover_range)
        assert (ce.strategy.reference_high, ce.strategy.reference_low) == (100, 90)
    run(client, trade, ce, 36, 102)
    run(client, trade, pe, 36, 205)
    assert len(broker.orders) == 4

    # Neither boundary nor trading below the low qualifies as a return inside.
    for offset, price in enumerate((89, 90, 100, 102), start=37):
        run(client, trade, ce, offset, price)
    assert len(broker.orders) == 4

    run(client, trade, ce, 41, 97)
    run(client, trade, ce, 42, 100)
    assert len(broker.orders) == 4
    if exit_kind == "stop_after_75_points":
        run(client, runner.stop, ce.id)
        run(client, runner.start, ce.id)
        ce = runner.running[ce.id]
        assert ce.strategy.reference_low == 90
    if exit_kind == "target":
        for legacy_reason in ("120-point breakout target", "200-point breakout target", "440-point breakout target"):
            legacy = ce.strategy_state | {"breakout_exit_reason": legacy_reason}
            run(client, runner.save_strategy_state, ce, legacy)
            run(client, runner.stop, ce.id)
            run(client, runner.start, ce.id)
            ce = runner.running[ce.id]
            assert ce.strategy._risk_exit_reason == legacy_reason
            run(client, trade, ce, 43, 103)
            assert len(broker.orders) == 4
            assert ce.position == 0
        return

    run(client, trade, ce, 43, 103)
    assert (ce.position, pe.position) == (65, 0)
    assert list(broker.orders.values())[-1].side == Side.BUY
    assert ce.strategy._active_stop() == 95
    run(client, trade, ce, 44, 95)
    run(client, trade, ce, 45, 103)
    assert ce.position == 0
    assert len(broker.orders) == 6
    run(client, trade, ce, 46, 97)
    run(client, trade, ce, 47, 103)
    assert ce.position == 65
    assert list(broker.orders.values())[-1].side == Side.BUY

    cutoff = int((SELECTION.replace(hour=13, minute=0, second=0) - SELECTION).total_seconds())
    run(client, trade, pe, cutoff - 2, 199)
    run(client, trade, pe, cutoff - 1, 205)
    assert pe.position == 130
    run(client, trade, ce, cutoff, 95)
    assert (ce.position, pe.position) == (0, 130)
    run(client, trade, ce, cutoff + 1, 97)
    run(client, trade, ce, cutoff + 2, 103)
    assert ce.position == 0
    assert ce.strategy.opening_status(now[0]) == "Entry window closed at 13:00 IST"
    run(client, trade, pe, cutoff + 3, 325)
    assert pe.position == 0


@pytest.mark.parametrize("deployment_key", [OPEN_REFERENCE_KEY])
@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("broker_name", ["fyers", "arrow"])
def test_auto_basket_reverses_and_halts_at_combined_target(client, monkeypatch, deployment_key, direction, broker_name):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    now = [SELECTION]
    for module in (db, opening, runner_module, broker_service, ema_live):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    # Replay time advances with the injected ticks, independently of CI scheduling delays.
    receipt = monotonic_ns()
    for module in (runner_module, broker_service, ema_live):
        monkeypatch.setattr(module, "monotonic_ns", lambda: receipt)
    monkeypatch.setattr(service, "name", broker_name)
    monkeypatch.setattr(service._orders_limit, "acquire", AsyncMock())
    call, put = option(24_200, "CE"), option(24_500, "PE")
    if broker_name == "arrow":
        call = replace(call, symbol="NFO:NIFTY15DEC26C24200")
        put = replace(put, symbol="NFO:NIFTY15DEC26P24500")
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[call, put]))
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))
    monkeypatch.setattr(broker, "get_history", AsyncMock(return_value=flat_minute_history(SELECTION, 100)))
    monkeypatch.setattr(broker, "stream_index_snapshot", Mock(return_value=(24_342, int(SELECTION.timestamp()))))

    unavailable = set()

    def snapshot(symbol, **kwargs):
        price = broker.prices.get(symbol)
        if price is None:
            return None
        if symbol in unavailable:
            return Depth(bid=price, ask=price, source="stream", age_ms=251) if direction > 0 else None
        return Depth(bid=price, ask=price, source="stream", age_ms=0)

    async def rest_depth(symbol, **kwargs):
        price = broker.prices[symbol]
        return Depth(bid=price, ask=price, source="rest", age_ms=0)

    monkeypatch.setattr(broker, "stream_depth_snapshot", snapshot)
    monkeypatch.setattr(broker, "get_depth", rest_depth)
    rows = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {"CE": 65, "PE": 130}, deployment_key)
    run(client, runner.opening_options.prepare, now[0])
    ce, pe = (runner.running[row.id] for row in rows)
    assert ce.strategy.basket is pe.strategy.basket

    async def tick(offset, ce_price, pe_price):
        nonlocal receipt
        now[0] = SELECTION.replace(minute=20, second=0) + timedelta(seconds=offset)
        receipt = monotonic_ns()
        for inst, price in ((ce, ce_price), (pe, pe_price)):
            price = 100 + direction * (price - 100)
            await prime_ema(inst.strategy, now[0])
            broker.prices[inst.symbol] = price
            await runner.on_tick(ACCOUNT, inst.symbol, price, at=now[0], received_ns=receipt,
                                 traded_epoch=int(now[0].timestamp()))
        await asyncio.gather(ce.ticks.join(), pe.ticks.join())
        for inst in (ce, pe):
            if action := inst.strategy.ctx.opening_exit_action:
                await asyncio.wait_for(asyncio.shield(action), 2)
        await broker._drain_order_updates()
        await runner.drain()

    run(client, tick, 0, 110, 90)
    run(client, tick, 1, 110, 90)
    run(client, tick, 2, 110, 90)
    assert (ce.position, pe.position) == (0, 0)
    run(client, tick, 3, 90, 110)
    run(client, tick, 4, 110, 90)
    run(client, tick, 5, 110, 90)
    assert (ce.position, pe.position) == (0, 0)
    unavailable.add(put.symbol)
    run(client, tick, 6, 110, 90)
    assert (ce.position, pe.position) == (0, 0)
    assert ce.strategy.opening_status(now[0]) == "Waiting for live bid and ask on both option legs"
    unavailable.clear()
    run(client, tick, 7, 110, 90)
    assert (ce.position, pe.position) == (65 * direction, -130 * direction)

    run(client, tick, 8, 98, 90)
    run(client, tick, 9, 98, 90)
    assert ce.position == 65 * direction
    before = set(broker.orders)
    run(client, tick, 10, 100, 90)
    assert ce.position == -65 * direction
    reversal, = [order for order_id, order in broker.orders.items() if order_id not in before]
    assert (reversal.symbol, reversal.side, reversal.quantity) == (call.symbol, Side.SELL if direction > 0 else Side.BUY, 130)
    assert ce.strategy.points.realized == pytest.approx(-10)

    run(client, tick, 11, 40, 50)
    assert (ce.position, pe.position) == (0, -130 * direction)
    assert ce.strategy.points.realized == pytest.approx(50)
    unavailable.add(put.symbol)
    run(client, tick, 12, 42, 40)
    assert ce.strategy.basket.halt_reason == "100-point EMA basket target"
    assert (ce.position, pe.position) == (0, 0)
    for row in rows:
        run(client, runner.stop, row.id)
    runner.opening_options.ema_baskets.clear()
    for row in rows:
        run(client, runner.start, row.id)
    ce, pe = (runner.running[row.id] for row in rows)
    assert ce.strategy.basket.halt_reason == "100-point EMA basket target"
    assert ce.strategy.points.realized == pytest.approx(50)
    assert pe.strategy.points.realized == pytest.approx(50)
    for offset in (13, 14, 15):
        run(client, tick, offset, 110, 90)
    assert (ce.position, pe.position) == (0, 0)
    assert not any(order.order_type == OrderType.SL for order in broker.orders.values())
    release_at = datetime.combine(SELECTION.date(), RELEASE_AT, opening.IST)
    assert not run(client, runner.opening_options.release_flat_legs, release_at)
    assert not runner.running
