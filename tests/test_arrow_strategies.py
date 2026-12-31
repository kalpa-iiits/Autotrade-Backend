import asyncio
from dataclasses import replace
from datetime import date, datetime, timedelta
from threading import current_thread
from time import monotonic_ns
from types import SimpleNamespace

import pytest

from app.accounts import registry
from app.brokers import OrderError, create_broker
from app.brokers import base as broker_base
from app.brokers.base import Depth, OptionContract
from app.brokers.arrow import ArrowBroker, ArrowOrderSocket
from app.core import db
from app.core.market import IST
from app.orders.models import OrderRecord
from app.orders.schemas import OrderStatus, Product, Side
from app.strategies import runner as strategy_runner
from app.strategies.base import Tick
from app.strategies.deployments import DEPLOYMENTS, NIFTY_GREEN_OPTION_ARM
from app.strategies.builtin.nifty_opening_ema_auto import NiftyAutoOpeningEmaLegTP50
from tests.conftest import AUTH, run, runtime
from tests.test_arrow_broker import CREDENTIALS, FakeArrow
from tests.test_strategies import SCRIPT, Scripted, dep, deploy, ensure_instance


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


def test_arrow_funds_returns_scalar_margins(client, monkeypatch):
    account_id, sdk, _ = connect_arrow(client, monkeypatch)
    monkeypatch.setattr(sdk, "get_user_limits", lambda: {"margin": {
        "usableMargin": "1250.50", "usedMargin": 0, "segmentBreakdown": {"NFO": "300"},
        "unavailable": "", "nonFinite": "NaN",
    }}, raising=False)

    response = client.get(f"/api/accounts/{account_id}/funds", headers=AUTH)
    assert response.status_code == 200, response.text
    assert response.json() == {"cash": 1250.50, "limits": {"usableMargin": 1250.50, "usedMargin": 0}}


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


def test_15m_vwap_routes_a_protected_limit_through_inline_arrow_dispatch(deploy, monkeypatch):
    deployment = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-vwap-15m-options-arrow")
    client = deploy(deployment)
    account_id, sdk, _ = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, deployment, account_id)
    rows = client.get("/api/strategies", headers=AUTH, params={"account_id": account_id}).json()["strategies"]
    instance_id = next(row["id"] for row in rows if row["deployment_key"] == deployment.key)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text
    runner = client.app.state.strategy_runner
    service = runner.service(account_id)
    place_order = service.place_order
    persist_intent = runner._persist_submission_intent

    async def scenario():
        inline_requests = []
        persistence_started = asyncio.Event()
        release_persistence = asyncio.Event()

        async def observe_placement(*args, **kwargs):
            inline_requests.append(kwargs.get("inline_arrow_dispatch"))
            return await place_order(*args, **kwargs)

        async def wait_to_persist(*args, **kwargs):
            assert kwargs["after_dispatch"] is True
            persistence_started.set()
            await release_persistence.wait()
            await persist_intent(*args, **kwargs)

        monkeypatch.setattr(service, "place_order", observe_placement)
        monkeypatch.setattr(runner, "_persist_submission_intent", wait_to_persist)
        inst = runner.running[instance_id]
        try:
            signal = await asyncio.wait_for(
                inst.strategy.ctx.buy(65, "Fifteen-minute close crossed above VWAP", symbol=CALL,
                                      product=inst.strategy.order_product), 2,
            )
            await asyncio.wait_for(persistence_started.wait(), 1)
            assert signal.outcome == "placed"
            assert signal.timings["submission_dispatch_first"] is True
            assert inline_requests == [True]
            assert len(sdk.calls) == 1
            assert str(sdk.calls[0]["order_type"]) == "LMT"
            assert str(sdk.calls[0]["product"]) == "M"
            assert sdk.calls[0]["quantity"] == 65
        finally:
            release_persistence.set()
            await runner.drain()

    run(client, scenario)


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


def test_strategy_queues_arrow_inline_from_the_order_action(deploy, monkeypatch):
    class InlineLimit(Scripted):
        manages_limit_orders = True
        low_latency_order_submission = True
        inline_arrow_dispatch = True

        async def on_tick(self, tick):
            await self.ctx.run_arrow_order_action(
                self.ctx.place_limit(Side.BUY, 65, tick.price, "Test inline buy"),
            )

    deployment = dep("arrow-inline", strategy=InlineLimit, symbol=CALL, quantity=65, max_position=65)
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

    async def place_limit_on_tick():
        at = datetime(2030, 1, 2, 9, 15, tzinfo=IST)
        await runner.on_tick(account_id, CALL, 803.05, at=at)
        await runner.drain()

    run(client, place_limit_on_tick)
    (inline, task_name), = observed
    assert inline
    assert task_name.startswith("arrow-order-") == hasattr(asyncio, "eager_task_factory")
    order, = sdk.calls
    assert str(order["order_type"]) == "LMT"
    assert str(order["transaction_type"]) == "B"
    assert order["price"] == 803.05


def test_reference_line_breakout_queues_arrow_entry_and_exit_inline(deploy, monkeypatch):
    configured = next(d for d in DEPLOYMENTS if d.key == "reference-line-breakout")
    deployment = replace(configured, symbol=CALL, quantity=65, params={"reference_price": 100})
    client = deploy(deployment)
    account_id, sdk, _ = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, deployment, account_id)
    rows = client.get("/api/strategies", headers=AUTH).json()["strategies"]
    instance_id = next(row["id"] for row in rows if row["account_id"] == account_id)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text

    runner = client.app.state.strategy_runner
    service = runner.service(account_id)
    queued = []
    queue = service._queue_arrow_placement

    async def observe_queue(broker, request, **kwargs):
        queued.append(request.side)
        return await queue(broker, request, **kwargs)

    monkeypatch.setattr(service, "_queue_arrow_placement", observe_queue)

    async def scenario():
        start = datetime(2030, 1, 2, 10, tzinfo=IST)
        for second, price in enumerate((99, 101)):
            await runner.on_tick(account_id, CALL, price, at=start + timedelta(seconds=second))
            await runner.drain()

        assert queued == [Side.BUY]
        entry, = sdk.orders
        entry.update(orderStatus="COMPLETE", cumulativeFillQty="65", averagePrice="101")
        await service.resync()
        assert runner.running[instance_id].position == 65

        await runner.on_tick(account_id, CALL, 100, at=start + timedelta(seconds=2))
        await runner.drain()
        assert queued == [Side.BUY]

        await runner.on_tick(account_id, CALL, 104, at=start + timedelta(seconds=3))
        await runner.drain()
        assert queued == [Side.BUY, Side.SELL]
        assert [call["quantity"] for call in sdk.calls] == [65, 65]

    run(client, scenario)


def test_green_candle_arm_dispatches_arrow_entry_and_exit_before_database_write(deploy, monkeypatch):
    client = deploy(NIFTY_GREEN_OPTION_ARM)
    account_id, sdk, broker = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, NIFTY_GREEN_OPTION_ARM, account_id)
    rows = client.get("/api/strategies", headers=AUTH).json()["strategies"]
    instance_id = next(row["id"] for row in rows if row["account_id"] == account_id)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text
    runner = client.app.state.strategy_runner
    inst = runner.running[instance_id]
    arm = inst.strategy
    contract = OptionContract(CALL, "CE", 24_000, date(2026, 12, 29), 65)

    monkeypatch.setattr(broker, "stream_depth_snapshot", lambda *_, **__: Depth(99.95, 100, source="stream", age_ms=20))

    async def forbid_rest(*_, **__):
        raise AssertionError("The Arrow arm must use the warmed streaming book")

    monkeypatch.setattr(broker, "get_depth", forbid_rest)
    sdk_starts = []
    sql_starts = []
    send, persist = sdk.place_order, runner._persist_submission_intent

    def place_order(**kwargs):
        sdk_starts.append((kwargs["remarks"], current_thread().name, monotonic_ns()))
        return send(**kwargs)

    async def observe_persistence(signal, client_id, *args, **kwargs):
        assert kwargs["after_dispatch"]
        sql_starts.append((client_id, monotonic_ns()))
        return await persist(signal, client_id, *args, **kwargs)

    monkeypatch.setattr(sdk, "place_order", place_order)
    monkeypatch.setattr(runner, "_persist_submission_intent", observe_persistence)

    async def scenario():
        now = db.utcnow().astimezone(IST)
        arm.decision = contract, now + timedelta(seconds=4)
        tick = Tick(CALL, 100, now, received_ns=monotonic_ns())
        await arm._enter(tick, now)
        entry = arm.ctx.opening_entry_action
        assert entry is not None
        arm.decision = contract, now + timedelta(seconds=4)
        await arm._enter(tick, now)
        await asyncio.wait_for(asyncio.shield(entry), 2)
        assert len(sdk.calls) == 1
        sdk.orders[0] |= {"orderStatus": "COMPLETE", "cumulativeFillQty": "65", "averagePrice": "100"}
        broker._socket.on_order_update(dict(sdk.orders[0]))
        await asyncio.sleep(0)
        await broker._updates.join()
        assert inst.position == 65

        arm.exit_reason = "3-point stop"
        await arm._flatten(db.utcnow().astimezone(IST))
        exit_action = arm.ctx.opening_exit_action
        assert exit_action is not None
        await asyncio.wait_for(asyncio.shield(exit_action), 2)
        assert [str(call["transaction_type"]) for call in sdk.calls] == ["B", "S"]
        await runner.drain()

    run(client, scenario)
    assert len(sql_starts) == len(sdk_starts) == 2
    for tag, worker, started_at in sdk_starts:
        assert worker.startswith("arrow-placement")
        assert started_at < dict(sql_starts)[tag]
    stats = client.get(f"/api/strategies/{instance_id}/latency", headers=AUTH).json()
    assert stats["decision_to_arrow_sdk"]["samples"] == 2
    assert 0 <= stats["arrow_sdk_within_1ms"] <= 2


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
