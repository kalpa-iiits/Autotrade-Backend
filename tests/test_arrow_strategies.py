import asyncio
from dataclasses import replace
from datetime import date, datetime, timedelta
from threading import current_thread
from time import monotonic, monotonic_ns
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.accounts import registry
from app.brokers import OrderError, create_broker
from app.brokers import base as broker_base
from app.brokers.arrow import ArrowBroker, ArrowOrderSocket
from app.brokers.base import Candle, Depth
from app.core import broker_service, db
from app.orders.models import OrderRecord
from app.orders.schemas import OrderStatus, Product, Side
from app.strategies import runner as strategy_runner
from app.strategies.base import TIMEFRAMES
from app.strategies.builtin import nifty_opening_close_reversal_atm_options as reversal
from app.strategies.builtin.nifty_opening_ema_auto import NiftyAutoOpeningEmaLegTP50
from app.strategies.builtin import previous_body_breakout as body
from app.strategies.deployments import DEPLOYMENTS
from app.strategies.models import StrategyInstance
from app.strategies.opening_option_pairs import PREVIOUS_BODY_LEG_KEYS
from tests.conftest import AUTH, run, runtime
from tests.test_arrow_broker import CREDENTIALS, FakeArrow
from tests.test_nifty_opening_close_reversal_atm_options import REFERENCE_READY, START
from tests.test_strategies import SCRIPT, dep, deploy, ensure_instance


CALL = "NFO:NIFTY29DEC26C24000"


class LocalArrow(FakeArrow):
    def get_positions(self):
        positions = {}
        for order in self.orders:
            key = order["exchange"], order["symbol"], order["product"]
            positions[key] = positions.get(key, 0) + int(order["cumulativeFillQty"]) * (
                1 if order["transactionType"] == "B" else -1
            )
        return [{"exchange": exchange, "symbol": symbol, "product": product, "qty": quantity, "avgPrice": "100"}
                for (exchange, symbol, product), quantity in positions.items() if quantity]

    def place_order(self, **kwargs):
        super().place_order(**kwargs)
        order = self.orders[-1]
        order["id"] = str(20261217000 + len(self.orders))
        order["transactionType"] = str(kwargs["transaction_type"])
        return order["id"]

    def get_quote(self, mode, symbol, exchange):
        assert (symbol, str(exchange)) == (CALL.partition(":")[2], "NFO")
        return {"ltp": 10_000, "bids": [{"price": 9_995}], "asks": [{"price": 10_000}]}


def connect_arrow(client, monkeypatch):
    sdk = LocalArrow()
    guarded = registry.create_broker
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *args: sdk)
    monkeypatch.setattr(registry, "create_broker", lambda settings, kind, *args, **kwargs:
                        (create_broker if kind == "arrow" else guarded)(settings, kind, *args, **kwargs))
    monkeypatch.setattr(ArrowOrderSocket, "connect", lambda socket: socket.on_connect())
    monkeypatch.setattr(ArrowOrderSocket, "disconnect", lambda socket: None)
    # The HFT protocol is tested separately. Do not start any real market-data socket.
    monkeypatch.setattr("app.brokers.arrow.ArrowDepthFeed.watch", lambda self, symbols: None)
    created = client.post("/api/accounts", headers=AUTH,
                          json={"broker": "arrow", "label": "Test Arrow", "credentials": CREDENTIALS})
    assert created.status_code == 201, created.text
    account_id = created.json()["id"]
    connected = client.post(f"/api/accounts/{account_id}/access-token", headers=AUTH,
                            json={"access_token": "mock-token"})
    assert connected.json()["connected"], connected.text
    return account_id, sdk, runtime(client, account_id).service.broker


@pytest.mark.parametrize("fill_path", ["order_stream", "order_book"])
def test_strategy_routes_and_reconciles_arrow_fills(deploy, monkeypatch, fill_path):
    deployment = dep(key="arrow-execution", symbol=CALL, quantity=65, max_position=130)
    client = deploy(deployment)
    account_id, sdk, broker = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, deployment, account_id)
    data = client.get("/api/strategies", headers=AUTH).json()["strategies"]
    strategy = next(row for row in data if row["account_id"] == account_id)
    start = client.post(f"/api/strategies/{strategy['id']}/start", headers=AUTH)
    assert start.status_code == 200, start.text

    runner = client.app.state.strategy_runner
    assert isinstance(broker, ArrowBroker)
    inst = runner.running[strategy["id"]]

    async def scenario():
        SCRIPT.append(("buy", 65, "test entry"))
        await runner.on_tick(account_id, CALL, 100)
        await runner.drain()
        assert len(sdk.calls) == 1
        assert not sdk.calls[0]["mpp"]
        assert str(sdk.calls[0]["order_type"]) == "LMT"
        assert str(sdk.calls[0]["exchange"]) == "NFO"
        order_id = sdk.orders[0]["id"]
        assert order_id in inst.pending_order_ids
        assert sdk.calls[0]["symbol"] == CALL.split(":")[1]
        assert sdk.calls[0]["quantity"] == 65

        async def wait_for_position(position):
            for _ in range(100):
                if inst.position == position:
                    break
                await asyncio.sleep(0.01)
            assert inst.position == position

        sdk.orders[0] |= {"orderStatus": "PARTIALLY_FILLED", "cumulativeFillQty": "25", "averagePrice": "100"}
        broker._socket.on_order_update(dict(sdk.orders[0]))
        await wait_for_position(25)
        assert order_id in inst.pending_order_ids

        sdk.orders[0] |= {"orderStatus": "COMPLETE", "cumulativeFillQty": "65", "averagePrice": "100"}
        if fill_path == "order_stream":
            broker._socket.on_order_update(dict(sdk.orders[0]))
        else:
            await runtime(client, account_id).service.resync()
        await wait_for_position(65)
        await runtime(client, account_id).service.resync()  # A replay must not apply the fill twice.
        await runner.drain()
        assert inst.position == 65
        assert order_id not in inst.pending_order_ids
        return order_id

    order_id = run(client, scenario)
    history = client.get(f"/api/accounts/{account_id}/orders/history", headers=AUTH).json()
    recorded = next(order for order in history if order["id"] == order_id)
    assert recorded["status"] == OrderStatus.FILLED
    assert recorded["filled_quantity"] == 65
    assert recorded["filled_price"] == 100


@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
@pytest.mark.parametrize("dispatch", [
    "task", "queued",
    pytest.param("eager", marks=pytest.mark.skipif(
        not hasattr(asyncio, "eager_task_factory"), reason="Requires Python 3.12",
    )),
])
def test_crossover_arm_arrow_dispatches_before_persisting(deploy, monkeypatch, caplog, side, dispatch):
    deployment = dep(key="arrow-execution", symbol=CALL, quantity=65, max_position=65)
    client = deploy(deployment)
    account_id, sdk, broker = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, deployment, account_id)
    strategies = client.get("/api/strategies", headers=AUTH).json()["strategies"]
    instance_id = next(row["id"] for row in strategies if row["account_id"] == account_id)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text
    runner = client.app.state.strategy_runner
    inst = runner.running[instance_id]
    service = runner.service(account_id)
    monkeypatch.setattr(runner.settings, "crossover_eager_actions", dispatch == "eager")
    if dispatch != "task":
        place = service.place_order

        async def inline_place(*args, **kwargs):
            return await place(*args, **kwargs, inline_arrow_dispatch=True)

        monkeypatch.setattr(service, "place_order", inline_place)
    monkeypatch.setattr(inst.strategy, "low_latency_order_submission",
                        NiftyAutoOpeningEmaLegTP50.low_latency_order_submission)
    monkeypatch.setattr(
        inst.strategy, "low_latency_submission_brokers",
        NiftyAutoOpeningEmaLegTP50.low_latency_submission_brokers,
    )

    async def scenario():
        if side == Side.SELL:
            await runner.request(inst, Side.BUY, 65, "test entry", symbol=CALL)
            sdk.orders[0] |= {"orderStatus": "COMPLETE", "cumulativeFillQty": "65", "averagePrice": "100"}
            broker._socket.on_order_update(dict(sdk.orders[0]))
            await asyncio.sleep(0)
            await broker._updates.join()
            await runner.drain()
            assert inst.position == 65

        limiter_reached = asyncio.Event()
        release_request = asyncio.Event()
        persistence_started = asyncio.Event()
        release_persistence = asyncio.Event()
        persist = runner._persist_submission_intent
        prior_calls = len(sdk.calls)
        sdk_threads = []
        sdk_entries = []
        send = sdk.place_order

        def place_order(**kwargs):
            sdk_entries.append(monotonic_ns())
            sdk_threads.append(current_thread())
            return send(**kwargs)

        async def acquire(*, priority=False):
            assert priority
            limiter_reached.set()
            await release_request.wait()

        async def delayed_persist(*args, **kwargs):
            assert kwargs["after_dispatch"] is True
            assert kwargs["closing"] == (side == Side.SELL)
            persistence_started.set()
            await release_persistence.wait()
            await persist(*args, **kwargs)

        monkeypatch.setattr(broker._order_limit, "acquire", acquire)
        monkeypatch.setattr(runner, "_persist_submission_intent", delayed_persist)
        monkeypatch.setattr(sdk, "place_order", place_order)
        runner.start_execution_trace(inst, "entry" if side == Side.BUY else "exit")
        decision_ns = inst.execution_trace.decision_ns
        result = asyncio.get_running_loop().create_future()
        action_started = asyncio.Event()

        async def request():
            action_started.set()
            result.set_result(await runner.request(inst, side, 65, "crossover arm", symbol=CALL))

        context = inst.strategy.ctx
        if dispatch != "task":
            context.start_crossover_dispatcher()
            context.start_opening_exit_action(request)
            assert action_started.is_set() == (dispatch == "eager")
            placement = context.opening_exit_action
        else:
            placement = asyncio.create_task(request())
        try:
            await asyncio.wait_for(limiter_reached.wait(), 1)
            await asyncio.sleep(0)
            assert not persistence_started.is_set()
            assert len(sdk.calls) == prior_calls
            release_request.set()
            await asyncio.wait_for(persistence_started.wait(), 1)
            await asyncio.wait_for(placement, 1)
            signal = result.result()
            assert len(sdk.calls) == prior_calls + 1
            assert len(sdk_threads) == 1
            assert sdk_threads[0].name.startswith("arrow-placement")
            assert str(sdk.calls[-1]["transaction_type"]) == side.value[0]
            assert signal.outcome == "placed"
            assert signal.timings["submission_dispatch_first"] is True
        finally:
            release_request.set()
            release_persistence.set()
            await asyncio.gather(placement, return_exceptions=True)
            await runner.drain()

        assert signal.timings["submission_arrow_worker"] == sdk_threads[0].name
        started_ns = signal.timings["submission_arrow_sdk_start_ns"]
        assert decision_ns <= started_ns <= sdk_entries[0]
        assert signal.timings["submission_signal_to_arrow_sdk_start_ns"] == started_ns - decision_ns
        tag = sdk.calls[-1]["remarks"]
        assert any(
            record.msg.startswith("arrow_order_sdk_start") and record.args[1] == tag
            for record in caplog.records
        )
        writes = [
            (record.args[3], record.args[4]) for record in caplog.records
            if record.msg.startswith("arrow_order_sql_start") and record.args[1] == tag
        ]
        assert {"intent", "ledger"} <= {source for source, _ in writes}
        assert sdk_entries[0] < min(started for _, started in writes)
        async with db.session() as session:
            stored = await session.get(strategy_runner.StrategySignal, signal.id)
            assert stored.timings["submission_arrow_sdk_start_ns"] == started_ns

    with caplog.at_level("INFO", logger="uvicorn.error"):
        run(client, scenario)


@pytest.mark.parametrize("timeframe", TIMEFRAMES)
def test_previous_body_breakout_queues_arrow_inline_from_the_order_action(deploy, monkeypatch, timeframe):
    deployment = replace(
        next(item for item in DEPLOYMENTS if item.key == "previous-body-breakout"),
        symbol=CALL, timeframe=timeframe,
    )
    client = deploy(deployment)
    account_id, sdk, _ = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, deployment, account_id)
    rows = client.get("/api/strategies", headers=AUTH).json()["strategies"]
    instance_id = next(row["id"] for row in rows if row["account_id"] == account_id)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text

    runner = client.app.state.strategy_runner
    service = runner.service(account_id)
    place = service.place_order
    observed = []

    async def observe_place(*args, **kwargs):
        observed.append((kwargs["inline_arrow_dispatch"], asyncio.current_task().get_name()))
        return await place(*args, **kwargs)

    monkeypatch.setattr(service, "place_order", observe_place)

    async def breakout():
        opening = datetime(2030, 1, 2, 9, 15, tzinfo=START.tzinfo)
        close = opening + timedelta(seconds=TIMEFRAMES[timeframe])
        await runner.on_tick(account_id, CALL, 800, at=opening)
        await runner.on_tick(account_id, CALL, 802, at=close - timedelta(seconds=1))
        await runner.on_tick(account_id, CALL, 803, at=close)
        await runner.drain()

    run(client, breakout)
    (inline, task_name), = observed
    assert inline
    assert task_name.startswith("arrow-order-") == hasattr(asyncio, "eager_task_factory")
    order, = sdk.calls
    assert str(order["order_type"]) == "LMT"
    assert str(order["transaction_type"]) == "B"
    assert order["price"] == 803.05


@pytest.mark.parametrize("eager", [False, pytest.param(True, marks=pytest.mark.skipif(
    not hasattr(asyncio, "eager_task_factory"), reason="Requires Python 3.12",
))])
@pytest.mark.parametrize("key", [PREVIOUS_BODY_LEG_KEYS["CE"], body.PREVIOUS_BODY_SINGLE_OPTION_KEY])
def test_previous_body_option_stop_uses_arrow_exit_dispatcher_without_blocking_ticks(
    deploy, monkeypatch, eager, caplog, key,
):
    single_option = key == body.PREVIOUS_BODY_SINGLE_OPTION_KEY
    deployment = replace(next(item for item in DEPLOYMENTS if item.key == key), symbol=CALL)
    client = deploy(deployment)
    account_id, sdk, broker = connect_arrow(client, monkeypatch)
    opening = datetime(2026, 12, 22, 9, 15, tzinfo=START.tzinfo)
    monkeypatch.setattr(broker, "get_history", AsyncMock(return_value=[Candle(opening, 100, 104, 99, 101)]))
    if single_option:
        response = client.post("/api/strategies", headers=AUTH, json={
            "deployment_key": key, "account_id": account_id, "symbol": CALL, "timeframe": "1m",
        })
        assert response.status_code == 201, response.text
        assert response.json().get("opening_option") is None
    else:
        run(client, ensure_instance, deployment, account_id)
    rows = client.get("/api/strategies", headers=AUTH).json()["strategies"]
    instance_id = next(row["id"] for row in rows if row["account_id"] == account_id)
    runner = client.app.state.strategy_runner
    monkeypatch.setattr(runner.settings, "crossover_eager_actions", eager)
    now = opening + timedelta(seconds=1)
    for module in (body, db, broker_service, strategy_runner):
        monkeypatch.setattr(module, "utcnow", lambda: now)
    monkeypatch.setattr(broker_base, "_now", lambda: now)

    async def scenario():
        nonlocal now
        if key == PREVIOUS_BODY_LEG_KEYS["CE"]:
            async with db.session() as session, session.begin():
                row = await session.get(StrategyInstance, instance_id)
                row.auto_armed = True
                row.strategy_state = {"selection_day": opening.date().isoformat(), "contract": CALL}
        await runner.start(instance_id, manual_start=single_option)
        inst = runner.running[instance_id]
        ctx = inst.strategy.ctx
        now = opening + timedelta(minutes=1, seconds=1)
        await runner.on_tick(account_id, CALL, 101.10, at=now)
        await runner.drain()
        sdk.orders[0] |= {"orderStatus": "COMPLETE", "cumulativeFillQty": "65", "averagePrice": "101.10"}
        broker._socket.on_order_update(dict(sdk.orders[0]))
        await asyncio.sleep(0)
        await broker._updates.join()
        assert inst.position == 65
        await runner.on_tick(account_id, CALL, 101.10, at=now)
        await runner.drain()
        submitted = 1 if single_option else 2
        assert len(sdk.calls) == submitted

        entered = asyncio.Event()
        release = asyncio.Event()
        sdk_actions = []
        cancel = ctx.cancel_managed_limits
        close_position = ctx.close_position
        place = sdk.place_order
        cancel_order = sdk.cancel_order
        order_details = sdk.get_order_details

        async def pause_exit_dispatcher():
            assert asyncio.current_task().get_name() == f"crossover-arm-{instance_id}"
            entered.set()
            await release.wait()

        async def blocked_cancel(reason):
            await pause_exit_dispatcher()
            await cancel(reason)

        async def blocked_close(*args, **kwargs):
            await pause_exit_dispatcher()
            await close_position(*args, **kwargs)

        def record_thread(name, method):
            def call(*args, **kwargs):
                sdk_actions.append((name, current_thread().name))
                return method(*args, **kwargs)
            return call

        if single_option:
            monkeypatch.setattr(ctx, "close_position", blocked_close)
        else:
            monkeypatch.setattr(ctx, "cancel_managed_limits", blocked_cancel)
        monkeypatch.setattr(sdk, "cancel_order", record_thread("cancel", cancel_order))
        monkeypatch.setattr(sdk, "get_order_details", record_thread("confirm", order_details))
        monkeypatch.setattr(sdk, "place_order", record_thread("sell", place))
        now += timedelta(seconds=1)
        await runner.on_tick(account_id, CALL, 100, at=now)
        if single_option:
            await asyncio.wait_for(inst.ticks.join(), 2)
            assert ctx.opening_exit_action is None and len(sdk.calls) == submitted
            now = opening + timedelta(minutes=2)
            inst.enqueue(strategy_runner.Clock(now))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            exit_action = ctx.opening_exit_action
            await runner.on_tick(account_id, CALL, 99, at=now)
            await asyncio.wait_for(inst.ticks.join(), 2)
            assert inst.last_price == 99
            assert ctx.opening_exit_action is exit_action
            assert len(sdk.calls) == submitted
        finally:
            released_ns = monotonic_ns()
            release.set()
        await asyncio.wait_for(exit_action, 2)
        assert len(sdk.calls) == submitted + 1
        order = sdk.calls[-1]
        assert str(order["transaction_type"]) == "S" and order["quantity"] == 65
        assert [action for action, _ in sdk_actions] == (["sell"] if single_option else ["cancel", "confirm", "sell"])
        assert all(thread.startswith("arrow-protective-cancel_") for _, thread in sdk_actions[:-1])
        assert sdk_actions[-1][1].startswith("arrow-placement_")
        stop, = [record for record in caplog.records if record.msg.startswith("arrow_breakout_stop_sdk ")]
        _, tag, symbol, worker, sdk_started_ns, signal_to_sdk_ns, paths = stop.args
        assert (tag, symbol, worker) == (order["remarks"], CALL, sdk_actions[-1][1])
        assert sdk_started_ns - signal_to_sdk_ns < released_ns < sdk_started_ns
        assert paths == ({} if single_option else {str(sdk.orders[1]["id"]): "rest"})
        sql_starts = [record.args[4] for record in caplog.records
                      if record.msg.startswith("arrow_order_sql_start") and record.args[1] == tag]
        assert sql_starts and sdk_started_ns < min(sql_starts)

    with caplog.at_level("INFO", logger="uvicorn.error"):
        run(client, scenario)


def test_arrow_option_greeks_and_exact_product_positions(monkeypatch):
    sdk = LocalArrow()
    sdk._routes = SimpleNamespace(OPTION_CHAIN="option_chain")
    expiry = date(2026, 12, 29)

    def option_chain(route, *, params):
        assert route == "option_chain"
        assert params == {"underlying": "NIFTY", "exchange": "INDEX", "count": "50",
                          "expiry": "29-DEC-2026", "greeks": True}
        return [{"segment": "NSEFO", "symbol": CALL.partition(":")[2],
                 "greeks": {"iv": "0.142", "delta": "0.52"}}]

    sdk._post = option_chain
    intraday = {"exchange": "NFO", "symbol": CALL.partition(":")[2], "qty": "-65", "product": "I"}
    positions = [intraday, intraday | {"qty": "130", "product": "M"}]
    sdk.get_positions = lambda: positions
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *args: sdk)
    broker = ArrowBroker("app", "token", "TRADER1")

    async def scenario():
        option, = await broker.get_option_greeks("NSE:NIFTY50-INDEX", expiry)
        assert (option.symbol, option.kind, option.delta, option.iv) == (CALL, "CE", 0.52, pytest.approx(14.2))
        assert await broker.get_position_quantity(CALL, Product.INTRADAY) == -65
        assert await broker.get_position_quantity(CALL, Product.DELIVERY) == 130
        positions.append(intraday)
        with pytest.raises(OrderError, match="Ambiguous Arrow INTRADAY position"):
            await broker.get_position_quantity(CALL, Product.INTRADAY)

    asyncio.run(scenario())


def test_opening_close_reversal_uses_arrow_fills_to_close_and_reverse(deploy, monkeypatch):
    now = [START]

    class MarketClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now[0].astimezone(tz)

    monkeypatch.setattr(reversal, "datetime", MarketClock)
    tick_ns = monotonic_ns()
    for module in (broker_base, broker_service, strategy_runner, reversal):
        monkeypatch.setattr(module, "monotonic_ns", lambda: tick_ns)
    for module in (db, strategy_runner, broker_service):
        monkeypatch.setattr(module, "utcnow", lambda: now[0])
    deployment = dep(key="arrow-opening-close", strategy=reversal.NiftyOpeningCloseReversalATMOptions,
                     symbol=CALL, quantity=65, max_position=65)
    client = deploy(deployment)
    account_id, sdk, broker = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, deployment, account_id)
    strategies = client.get("/api/strategies", headers=AUTH).json()["strategies"]
    instance_id = next(row["id"] for row in strategies if row["account_id"] == account_id)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text

    runner = client.app.state.strategy_runner
    inst = runner.running[instance_id]
    place_order = sdk.place_order
    fill_next_entry = True

    def place_and_maybe_fill(**kwargs):
        order_id = place_order(**kwargs)
        if fill_next_entry:
            sdk.orders[-1] |= {"orderStatus": "COMPLETE", "cumulativeFillQty": "65", "averagePrice": "100"}
            broker._socket.on_order_update(dict(sdk.orders[-1]))
        return order_id

    sdk.place_order = place_and_maybe_fill
    submit = broker.place_order
    close_recorded = False

    async def assert_close_recorded(req, **kwargs):
        nonlocal close_recorded
        if len(sdk.orders) == 2:
            async with db.session() as session:
                closed = await session.get(OrderRecord, (account_id, sdk.orders[1]["id"]))
                assert closed.status == OrderStatus.FILLED and closed.filled_quantity == 65
            close_recorded = True
        return await submit(req, **kwargs)

    monkeypatch.setattr(broker, "place_order", assert_close_recorded)

    async def tick(at, price):
        now[0] = at
        broker._depth._books[CALL] = (monotonic(), Depth(99.95, 100.0, source="stream"))
        await runner.on_tick(account_id, CALL, price, at=at, received_ns=tick_ns)
        await runner.drain()
        await broker._updates.join()

    async def fill(index):
        sdk.orders[index] |= {"orderStatus": "COMPLETE", "cumulativeFillQty": "65", "averagePrice": "100"}
        broker._socket.on_order_update(dict(sdk.orders[index]))
        await asyncio.sleep(0)  # Allow the socket callback to enqueue the update.
        await broker._updates.join()

    async def scenario():
        nonlocal fill_next_entry
        at = REFERENCE_READY
        await tick(at - timedelta(seconds=40), 99)
        await tick(at - timedelta(seconds=1), 100)
        await tick(at, 100.5)
        assert not sdk.orders
        await tick(at + timedelta(seconds=1), 100)
        assert [row["transactionType"] for row in sdk.orders] == ["S"]
        assert sdk.orders[0]["product"] == "I"
        assert inst.position == -65

        fill_next_entry = False
        await tick(at + timedelta(seconds=2), 101)
        assert [row["transactionType"] for row in sdk.orders] == ["S", "B"]
        assert inst.position == -65
        fill_next_entry = True
        await fill(1)
        await tick(at + timedelta(seconds=2, milliseconds=1), 101)
        assert [row["transactionType"] for row in sdk.orders] == ["S", "B", "B"]
        assert close_recorded
        assert inst.position == 65

    run(client, scenario)
