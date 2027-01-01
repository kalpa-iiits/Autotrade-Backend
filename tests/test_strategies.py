import asyncio
from collections import deque
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import select

from app.brokers.base import Candle, Depth, OptionContract
from app.core.config import settings
from app.core.market import IST
from app.core.preflight import check_0922_option_chart_migration
from app.main import app
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Position, Product, Side
from app.strategies import deployments
from app.strategies.base import Bar, BarBuilder, Strategy, Tick
from app.strategies.builtin.ema5 import TARGET_POINTS as EMA5_TARGET
from app.strategies.builtin.sma_crossover import SmaCrossover
from app.strategies.deployment import Deployment
from app.strategies.models import StrategySignal
from app.strategies.runner import Clock, SUBMISSION_STRATEGY_STATE, StrategyError, _stopped_entry_residual
from tests.conftest import ACCOUNT, TOKEN, add_user, run, runtime

AUTH = {"Authorization": f"Bearer {TOKEN}"}
SYM = "NSE:SBIN-EQ"
SCRIPT: deque = deque()  # commands the scripted strategy runs, one per tick
CLOCK_SCRIPT: deque = deque()  # commands it runs, one per clock event


class Scripted(Strategy):
    """Test strategy: each tick runs the next command from SCRIPT, each clock event the next
    from CLOCK_SCRIPT."""
    name = "test_scripted"

    class Params(BaseModel):
        pass

    async def on_tick(self, tick: Tick) -> None:
        await self._next(SCRIPT)

    async def on_clock(self, now: datetime) -> None:
        await self._next(CLOCK_SCRIPT)

    async def _next(self, script: deque) -> None:
        if not script:
            return
        cmd, *args = script.popleft()
        if cmd == "raise":
            raise RuntimeError("boom")
        await getattr(self.ctx, cmd)(*args)


class AuxiliaryRecoveryScripted(Scripted):
    """Keep option fills auxiliary while opting into exact dispatch-first recovery state."""

    primary_symbol_only = True
    low_latency_order_submission = True


def dep(key="test", **overrides):
    fields = {"key": key, "strategy": Scripted, "symbol": SYM, "quantity": 1,
              "max_position": 2, "max_orders_per_day": 5} | overrides
    return Deployment(**fields)


@pytest.fixture
def deploy(monkeypatch):
    """deploy(*deployments) -> a running app with exactly those deployments in code.
    Its paper broker sends no random ticks during the test."""
    monkeypatch.setattr(settings, "tick_interval", 3600)
    SCRIPT.clear()
    CLOCK_SCRIPT.clear()
    clients = []

    def start(*deps):
        monkeypatch.setattr(deployments, "DEPLOYMENTS", list(deps))
        if clients:
            clients[-1].__exit__(None, None, None)  # "restart the server"
        c = TestClient(app)
        c.__enter__()
        if not clients:
            add_user(c, "admin", token=TOKEN)  # with paper account ACCOUNT
        clients.append(c)
        for d in deps:
            run(c, ensure_instance, d)
        return c

    yield start
    if clients:
        clients[-1].__exit__(None, None, None)


async def ensure_instance(d: Deployment, account_id: int = ACCOUNT) -> None:
    """The deployment's first instance on the account, on its default symbol and timeframe,
    like a user adding it in the app (without the broker's symbol check)."""
    from app.core import db
    from app.strategies.models import StrategyInstance

    async with db.session() as s, s.begin():
        exists = await s.scalar(select(StrategyInstance.id).where(
            StrategyInstance.account_id == account_id, StrategyInstance.deployment_key == d.key))
        if exists is None:
            s.add(StrategyInstance(account_id=account_id, deployment_key=d.key, symbol=d.symbol,
                                   timeframe=d.timeframe, status="stopped", **d.settings()))


def by_key(client, key, include_removed=False):
    """The (first) instance of a deployment."""
    q = "?include_hidden=true" if include_removed else ""
    rows = client.get(f"/api/strategies{q}", headers=AUTH).json()["strategies"]
    return next((r for r in rows if r["deployment_key"] == key), None)


def start_strategy(client, key):
    inst = by_key(client, key)
    r = client.post(f"/api/strategies/{inst['id']}/start", headers=AUTH)
    assert r.status_code == 200, r.text
    return r.json()


def tick(client, price=100.0, symbol=SYM):
    """Feed a tick and wait until the strategies have handled it (they run on their own tasks)."""
    runner = client.app.state.strategy_runner
    run(client, runner.on_tick, ACCOUNT, symbol, price)
    run(client, runner.drain)


def signals(client, instance_id):
    return client.get(f"/api/strategies/{instance_id}/signals", headers=AUTH).json()


def latency(client, instance_id):
    return client.get(f"/api/strategies/{instance_id}/latency", headers=AUTH).json()


def instance(client, instance_id):
    return client.get(f"/api/strategies/{instance_id}", headers=AUTH).json()


def test_second_candle_reconciles_external_longs_without_adopting_their_orders(deploy, monkeypatch):
    deployment = next(item for item in deployments.DEPLOYMENTS if item.key == "nifty-second-candle-breakout-options")
    client = deploy(deployment)
    row = start_strategy(client, deployment.key)
    runner = client.app.state.strategy_runner
    running = runner.running[row["id"]]
    service = runtime(client).service
    call, put = "NSE:NIFTY26D1527000CE", "NSE:NIFTY26D1525000PE"
    positions = [Position(symbol=symbol, quantity=130, avg_price=10) for symbol in (call, put)]
    hedges = {call: 130, put: 130}
    manual_buy = Order(
        symbol=put, side=Side.BUY, quantity=65, order_type=OrderType.LIMIT,
        product=Product.DELIVERY, limit_price=10, client_order_id="manualHedgeOrder",
    )
    manual_exit = manual_buy.model_copy(update={"id": "manual-exit", "symbol": call, "side": Side.SELL})
    filled_hedges = [
        manual_buy.model_copy(update={
            "id": f"filled-{symbol}", "symbol": symbol, "status": OrderStatus.FILLED,
            "quantity": 130, "filled_quantity": 130,
        })
        for symbol in (call, put)
    ]
    entered_snapshot = asyncio.Event()
    release_snapshot = asyncio.Event()

    async def overlapping_positions():
        entered_snapshot.set()
        await release_snapshot.wait()
        return [Position(symbol=put, quantity=-65, avg_price=10)]

    async def scenario():
        from app.core import db
        from app.strategies.models import StrategySignal

        external = await runner._reconcile_broker_state(
            running.config, service,
            (positions, [*filled_hedges, manual_buy, manual_exit]), running=running,
        )
        assert external == hedges
        assert running.positions == {}
        assert not running.pending_order_ids

        with monkeypatch.context() as patches:
            patches.setattr(runner, "_durable_unknown_symbols", {(running.account_id, put)})
            with pytest.raises(StrategyError, match="unmatched broker open orders"):
                await runner._reconcile_broker_state(running.config, service, (positions, [manual_buy]))
        with pytest.raises(StrategyError, match="broker -65"):
            short = Position(symbol=put, quantity=-65, avg_price=10)
            await runner._reconcile_broker_state(running.config, service, ([positions[0], short], []))

        with monkeypatch.context() as patches:
            patches.setattr(service, "name", "fyers")
            patches.setattr(service, "resync", AsyncMock(return_value=0))
            patches.setattr(service.broker, "get_orders", AsyncMock(return_value=filled_hedges))
            patches.setattr(service.broker, "get_positions", overlapping_positions)
            audit = asyncio.create_task(runner._reconcile_running())
            try:
                await entered_snapshot.wait()
                assert not running.lock.locked()
                # An overlapping execution invalidates this broker snapshot.
                running.execution_revision += 1
            finally:
                release_snapshot.set()
                await audit
            assert runner.running.get(running.id) is running
            patches.setattr(service.broker, "get_positions", AsyncMock(return_value=positions))
            await runner._reconcile_running()
            assert set(running.strategy.ctx.external_long_options) == set(hedges)

        owned_short = manual_buy.model_copy(update={
            "id": "owned-short", "symbol": put, "side": Side.SELL, "status": OrderStatus.FILLED,
            "filled_quantity": 65, "filled_price": 10,
        })
        service.broker.orders[owned_short.id] = owned_short
        await service.resync()
        async with db.session() as session, session.begin():
            session.add(StrategySignal(
                instance_id=running.id, symbol=put, side=Side.SELL.value,
                quantity=65, outcome="placed", order_id=owned_short.id,
            ))
        with pytest.raises(StrategyError, match="database -65, broker 130"):
            await runner._reconcile_broker_state(running.config, service, (positions, filled_hedges))

    run(client, scenario)
    response = client.get(f"/api/strategies/{row['id']}/bbo", headers=AUTH)
    assert response.json()["external_long_options"] == hedges


def test_second_candle_bbo_is_owner_scoped_and_reads_only_cached_stream_depth(deploy, monkeypatch):
    key = "nifty-second-candle-breakout-options"
    client = deploy(dep(key), dep("other"))
    strategy = start_strategy(client, key)
    route = f"/api/strategies/{strategy['id']}/bbo"
    live = client.app.state.strategy_runner.running[strategy["id"]]
    live.strategy.reference_high, live.strategy.reference_low = 25_810, 25_780
    live.strategy.long_armed = live.strategy.short_armed = True
    call, put = "NSE:NIFTY26D0825800CE", "NSE:NIFTY26D0825800PE"
    live.preselected_option_symbols = {call, put}
    broker = runtime(client).service.broker
    streamed = AsyncMock(side_effect=lambda symbol: Depth(90.0, 90.05, "stream", 12.5) if symbol == call else None)
    monkeypatch.setattr(broker, "get_stream_depth", streamed)
    depth = AsyncMock(side_effect=AssertionError("diagnostics must not request broker REST depth"))
    subscribe = AsyncMock(side_effect=AssertionError("diagnostics must not subscribe"))
    monkeypatch.setattr(broker, "get_depth", depth)
    monkeypatch.setattr(broker, "subscribe", subscribe)

    other, _ = add_user(client, "other-bbo-user", paper=False)
    assert client.get(route).status_code == 401
    assert client.get(route, headers=other).status_code == 404
    assert client.get(f"/api/strategies/{by_key(client, 'other')['id']}/bbo", headers=AUTH).status_code == 404
    streamed.assert_not_called()

    result = client.get(route, headers=AUTH)
    assert result.status_code == 200, result.text
    assert result.headers["cache-control"] == "no-store"
    data = result.json()
    assert data["runtime_active"] and data["long_armed"] and data["short_armed"]
    assert (data["reference_high"], data["reference_low"]) == (25_810, 25_780)
    assert data["legs"]["CE"] == {
        "symbol": call, "subscription_requested": True, "has_two_sided_bbo": True,
        "bid": 90.0, "ask": 90.05, "age_ms": 12.5, "source": "stream",
    }
    assert data["legs"]["PE"] == {
        "symbol": put, "subscription_requested": True, "has_two_sided_bbo": False,
        "bid": None, "ask": None, "age_ms": None, "source": None,
    }
    live.preselected_option_symbols = {call}
    assert client.get(route, headers=AUTH).json()["legs"]["PE"] is None
    depth.assert_not_called()
    subscribe.assert_not_called()


# ---------- defined in code ----------

def test_deployments_come_from_code(deploy):
    c = deploy(dep("a"), dep("b", strategy=SmaCrossover, params={"fast": 5, "slow": 10}, quantity=3,
                             max_position=None))
    rows = c.get("/api/strategies", headers=AUTH).json()["strategies"]
    assert [(r["deployment_key"], r["symbol"], r["timeframe"]) for r in rows] == [
        ("a", SYM, "5m"), ("b", SYM, "5m")]
    b = rows[1]
    assert (b["strategy"], b["status"]) == ("sma_crossover", "stopped")
    assert (b["max_order_qty"], b["max_position"]) == (3, 3)  # default to quantity
    assert b["params"] == {"fast": 5, "slow": 10, "allow_short": False}


def test_catalog_and_my_strategies_are_paginated_in_fives(deploy):
    deps = [dep(f"s{i}") for i in range(1, 8)]
    c = deploy(*deps)

    first = c.get("/api/strategies/catalog", headers=AUTH).json()
    second = c.get("/api/strategies/catalog?page=2", headers=AUTH).json()
    assert [d["key"] for d in first["strategies"]] == [f"s{i}" for i in range(1, 6)]
    assert [d["key"] for d in second["strategies"]] == ["s6", "s7"]
    assert first["pagination"] == {"page": 1, "page_size": 5, "total": 7, "total_pages": 2}

    mine = c.get("/api/strategies", headers=AUTH).json()
    more = c.get("/api/strategies?page=2", headers=AUTH).json()
    assert [s["deployment_key"] for s in mine["strategies"]] == [f"s{i}" for i in range(1, 6)]
    assert [s["deployment_key"] for s in more["strategies"]] == ["s6", "s7"]
    assert mine["pagination"]["total"] == 7 and mine["pagination"]["total_pages"] == 2
    assert mine["pagination"]["counts"] == {"all": 7, "running": 0, "stopped": 7}


def test_logic_and_limits_cannot_be_changed_in_the_app(deploy):
    c = deploy(dep("a"))
    inst = by_key(c, "a")
    # Only symbol/timeframe (and sizing) are accepted; anything else is ignored.
    r = c.patch(f"/api/strategies/{inst['id']}", json={"quantity": 999, "max_position": 999,
                                                    "params": {"x": 1}}, headers=AUTH)
    assert r.status_code == 200
    assert (r.json()["quantity"], r.json()["max_position"], r.json()["params"]) == (1, 2, {})
    # A brand-new strategy can't be defined from the app.
    assert c.post("/api/strategies", json={"deployment_key": "nope", "account_id": ACCOUNT, "symbol": SYM,
                                           "timeframe": "1m"}, headers=AUTH).status_code == 404


def test_invalid_deployments_fail_fast():
    with pytest.raises(ValueError, match="fast must be smaller"):
        Deployment(key="x", strategy=SmaCrossover, symbol=SYM, quantity=1, params={"fast": 30, "slow": 10})
    with pytest.raises(ValueError, match="lowercase"):
        Deployment(key="Bad Key", strategy=Scripted, symbol=SYM, quantity=1)
    with pytest.raises(ValueError, match="positive"):
        Deployment(key="x", strategy=Scripted, symbol=SYM, quantity=0)
    with pytest.raises(TypeError):
        Deployment(key="x", strategy=object, symbol=SYM, quantity=1)


def test_all_production_deployments_allow_the_shared_position_ceiling():
    live = [d for d in deployments.DEPLOYMENTS if not d.strategy.paper_only]
    assert live
    assert all(d.max_position == 1_800 for d in live)
    assert all((d.max_order_qty or d.quantity) >= 1_800 for d in live)


@pytest.mark.parametrize("symbol", [SYM, "NFO:NIFTY26DEC25100CE", "NFO:NIFTY26DEC25500PE"])
def test_ema5_requires_first_cross_and_trades_at_the_current_ema_offsets(deploy, monkeypatch, symbol):
    deployment = next(d for d in deployments.DEPLOYMENTS if d.key == "5-ema")
    client = deploy(replace(deployment, symbol=symbol))
    catalog = client.get("/api/strategies/catalog/5-ema", headers=AUTH).json()
    assert catalog["label"] == "5 EMA"

    broker = runtime(client).service.broker
    start = datetime(2026, 12, 18, 10, tzinfo=IST)
    history = [Candle(start - timedelta(minutes=minute), 100, 100, 100, 100) for minute in range(5, 0, -1)]
    history.append(Candle(start, 80, 80, 80, 80))  # The minute in progress cannot change the EMA.
    monkeypatch.setattr("app.strategies.builtin.ema5.utcnow", lambda: start)
    monkeypatch.setattr("app.strategies.runner.utcnow", lambda: start)
    monkeypatch.setattr(broker, "get_history", AsyncMock(return_value=history))
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=1))
    rest_depth = AsyncMock(side_effect=AssertionError("Paper strategy must use the cached quote"))
    monkeypatch.setattr(broker, "get_depth", rest_depth)
    row = start_strategy(client, deployment.key)
    runner = client.app.state.strategy_runner

    async def send(price, second, fill_price=None):
        broker.prices[symbol] = price if fill_price is None else fill_price
        await runner.on_tick(ACCOUNT, symbol, price, at=start + timedelta(seconds=second))
        await runner.drain()

    run(client, send, 98.0, 0)
    run(client, send, 100.25, 1)
    run(client, send, 98.01, 2)
    assert not broker.orders

    run(client, send, 98.0, 3, 98.25)
    assert [order.side for order in broker.orders.values()] == [Side.BUY]
    run(client, send, 80.0, 4)
    run(client, send, 100 + EMA5_TARGET - 0.01, 5)
    assert len(broker.orders) == 1

    stopped = client.post(f"/api/strategies/{row['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200, stopped.text
    start_strategy(client, deployment.key)
    run(client, send, 100 + EMA5_TARGET, 6)
    assert [order.side for order in broker.orders.values()] == [Side.BUY, Side.SELL]
    run(client, send, 98.0, 7)
    run(client, send, 94.0, 8)
    assert [order.side for order in broker.orders.values()] == [Side.BUY, Side.SELL, Side.BUY]

    run(client, send, 98 + EMA5_TARGET - 0.01, 60)  # The completed close at 94 moves the EMA from 100 to 98.
    assert len(broker.orders) == 3
    run(client, send, 98 + EMA5_TARGET, 61)
    assert [order.side for order in broker.orders.values()] == [Side.BUY, Side.SELL, Side.BUY, Side.SELL]
    run(client, send, 93.0, 120, 94.0)  # The broker fills one point above the opening tick.
    assert [order.side for order in broker.orders.values()] == [Side.BUY, Side.SELL, Side.BUY, Side.SELL, Side.BUY]
    assert broker.positions[symbol].avg_price == 94
    run(client, send, 74.01, 121)
    assert len(broker.orders) == 5
    run(client, send, 74.0, 122)
    assert len(broker.orders) == 6 and symbol not in broker.positions
    assert any(item["reason"] == "20-point stop-loss" for item in signals(client, row["id"]))
    run(client, send, 94, 123)
    assert len(broker.orders) == 7

    async def check_clock(at):
        running = next(iter(runner.running.values()))
        running.enqueue(Clock(at))
        await runner.drain()

    cutoff = start.replace(hour=15, minute=15)
    run(client, check_clock, cutoff - timedelta(seconds=1))
    assert len(broker.orders) == 7
    run(client, check_clock, cutoff)  # The square-off needs no new price tick.
    assert [order.side for order in broker.orders.values()][-1] == Side.SELL
    assert len(broker.orders) == 8
    run(client, send, 90, int((cutoff - start).total_seconds()) + 1)
    assert len(broker.orders) == 8
    assert any(item["reason"] == "15:15 IST square-off" for item in signals(client, row["id"]))
    rest_depth.assert_not_awaited()
    recorded = signals(client, row["id"])
    assert {item["timings"]["phase"] for item in recorded} == {"entry", "exit"}
    for item in recorded:
        timing = item["timings"]
        assert timing["broker_dispatch_at"]
        assert timing["signal_to_broker_dispatch_ms"] >= 0
        assert timing["dispatch_target_ms"] == 1


def test_0922_option_chart_migration_requires_legacy_strategy_to_be_flat(deploy):
    key = "nifty-0922-range-breakout-options"
    client = deploy(dep(key, label="NIFTY 09:22 Range Breakout · 200+ ITM Shorts"))
    outside_session = datetime(2026, 12, 18, 8, tzinfo=IST)
    run(client, check_0922_option_chart_migration, outside_session)

    async def update_checkpoint(direction, status):
        from app.core import db
        from app.strategies.models import StrategyInstance

        async with db.session() as session, session.begin():
            row = await session.scalar(select(StrategyInstance).where(StrategyInstance.deployment_key == key))
            row.strategy_state = {"direction": direction}
            row.status = status

    run(client, update_checkpoint, -1, "running")
    with pytest.raises(RuntimeError, match="09:22 option chart release blocked"):
        run(client, check_0922_option_chart_migration, outside_session)
    run(client, update_checkpoint, -1, "archived")
    run(client, check_0922_option_chart_migration, outside_session)


def test_changed_settings_come_back_stopped(deploy):
    c = deploy(dep("a"), dep("b", symbol="NSE:TCS-EQ"))
    start_strategy(c, "a")
    start_strategy(c, "b")

    c = deploy(dep("a", max_orders_per_day=7), dep("b", symbol="NSE:TCS-EQ"))  # only "a" changed
    a, b = by_key(c, "a"), by_key(c, "b")
    assert (a["status"], a["max_orders_per_day"]) == ("stopped", 7)
    assert "changed in code" in a["last_error"]
    assert b["status"] == "running"  # unchanged: resumes


def test_removed_and_readded(deploy):
    c = deploy(dep("a"), dep("b"))
    start_strategy(c, "b")
    c = deploy(dep("a"))
    assert by_key(c, "b") is None
    gone = by_key(c, "b", include_removed=True)
    assert gone["status"] == "removed"
    assert c.post(f"/api/strategies/{gone['id']}/start", headers=AUTH).status_code == 409

    c = deploy(dep("a"), dep("b"))
    assert by_key(c, "b")["status"] == "stopped"


def test_start_stop(deploy):
    c = deploy(dep("a"))
    started = start_strategy(c, "a")
    assert started["status"] == "running" and started["position"] == 0
    assert SYM in c.app.state.accounts.get(1).service.watched_symbols()  # kept subscribed for the strategy
    assert c.post(f"/api/strategies/{started['id']}/stop", headers=AUTH).json()["status"] == "stopped"


def test_requires_login(deploy):
    c = deploy(dep("a"))
    for method, path in [("get", "/api/strategies"), ("post", "/api/strategies/stop-all"), ("post", "/api/strategies/1/start")]:
        assert getattr(c, method)(path).status_code == 401


# ---------- orders (paper broker) ----------

def test_orders_are_placed_within_the_limits(deploy):
    quiet = deploy(dep("a", max_position=2, max_orders_per_day=3))
    inst = start_strategy(quiet, "a")
    SCRIPT.extend([("buy",), ("buy",), ("buy",), ("exit", "done"), ("buy",), ("buy",), ("exit",)])
    for _ in range(7):
        tick(quiet)

    got = list(reversed(signals(quiet, inst["id"])))
    assert [(s["side"], s["quantity"], s["outcome"]) for s in got] == [
        ("BUY", 1, "placed"),
        ("BUY", 1, "placed"),
        ("BUY", 1, "blocked"),   # would make position 3 > max_position 2
        ("SELL", 2, "placed"),   # exit: above max_order_qty 1, still allowed
        ("BUY", 1, "blocked"),   # 3 orders today already
        ("BUY", 1, "blocked"),
    ]
    assert "max_position" in got[2]["message"] and "max_orders_per_day" in got[4]["message"]
    assert got[3]["reason"] == "done" and got[0]["price"] == 100.0
    assert instance(quiet, inst["id"])["position"] == 0
    history = quiet.get("/api/accounts/1/orders/history", headers=AUTH).json()
    assert len(history) == 3  # every allowed trade went to the broker; blocked ones didn't


def test_orders_reach_the_broker_and_track_fills(deploy):
    quiet = deploy(dep("a", quantity=2, max_position=2))
    inst = start_strategy(quiet, "a")
    SCRIPT.extend([("buy",), ("exit", "take profit")])
    tick(quiet)
    assert instance(quiet, inst["id"])["position"] == 2
    tick(quiet)

    placed = list(reversed(signals(quiet, inst["id"])))
    assert [(s["side"], s["outcome"]) for s in placed] == [("BUY", "placed"), ("SELL", "placed")]
    assert all(s["order_id"] for s in placed)
    assert instance(quiet, inst["id"])["position"] == 0
    # The orders went through the normal pipeline: history and the trades ledger.
    history = quiet.get("/api/accounts/1/orders/history", headers=AUTH).json()
    assert {o["id"] for o in history} == {s["order_id"] for s in placed}
    assert {o["strategy"] for o in history} == {inst["label"]}  # attributed to the strategy
    closed = quiet.get("/api/trades/closed", headers=AUTH).json()
    assert closed["totals"]["count"] == 1 and closed["positions"][0]["strategy"] == inst["label"]


def test_rejection_is_recorded(deploy):
    quiet = deploy(dep("a", symbol="NSE:NOPE"))  # paper broker doesn't know it
    inst = start_strategy(quiet, "a")
    SCRIPT.append(("buy",))
    tick(quiet, symbol="NSE:NOPE")
    [sig] = signals(quiet, inst["id"])
    assert sig["outcome"] == "rejected" and "Unknown symbol" in sig["message"]
    assert instance(quiet, inst["id"])["position"] == 0


def test_queued_ledger_update_pauses_entries_but_never_protective_exit(deploy, monkeypatch):
    quiet = deploy(dep("a", quantity=1, max_position=2))
    record = start_strategy(quiet, "a")
    SCRIPT.append(("buy",))
    tick(quiet)
    runner = quiet.app.state.strategy_runner
    running = runner.running[record["id"]]
    service = runtime(quiet).service
    monkeypatch.setattr(service, "records_reliable", lambda: False)

    assert runner._check(running, Side.SELL, 1, SYM) is None
    assert "entries paused" in runner._check(running, Side.BUY, 1, SYM)


OPT = "NSE:NIFTY26N0425000CE"  # an option, which the paper broker is taught a price for
BOOK: dict = {}  # best "bid" / "ask" the paper broker reports for OPT; missing = last price


@pytest.fixture
def options(deploy, monkeypatch):
    """deploy() for option trading: OPT priced at 200, market depth from BOOK,
    and quick repricing checks (the defaults are seconds)."""
    from app.brokers.base import Depth
    from app.brokers.paper import PaperBroker

    async def depth(self, symbol, *, stream_max_age=None):
        price = self.prices[symbol]
        return Depth(bid=BOOK.get("bid", price), ask=BOOK.get("ask", price))

    BOOK.clear()
    monkeypatch.setattr(PaperBroker, "get_depth", depth)
    monkeypatch.setattr(settings, "option_reprice_interval", 0.02)
    monkeypatch.setattr(settings, "option_exit_reprice_interval", 0.02)

    def start(**overrides):
        c = deploy(dep("a", **overrides))
        runtime(c).service.broker.prices[OPT] = 200.0
        return c, start_strategy(c, "a")

    return start


def option_orders(client):
    history = client.get("/api/accounts/1/orders/history", headers=AUTH).json()
    return [(o["side"], o["limit_price"], o["status"]) for o in reversed(history)]


def test_execution_sync_replays_a_missed_close_and_blocks_stale_recovery_orders(options):
    client, inst = options()
    runner = client.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(client).service
    broker = service.broker

    SCRIPT.append(("buy", 1, "entry", OPT))
    tick(client)
    assert running.positions == {OPT: 1}

    BOOK["bid"] = 220
    SCRIPT.append(("sell", 1, "close", OPT))
    tick(client)
    close_id, = running.pending_order_ids
    service.name = "fyers"  # test the live reconciliation gate with deterministic broker state

    async def fill_without_socket_update():
        async with broker._lock:
            broker._fill(broker.orders[close_id], 200)

    run(client, fill_without_socket_update)
    assert running.positions == {OPT: 1} and close_id in running.pending_order_ids
    assert run(client, running.strategy.ctx.sync_execution)
    assert not running.positions and not running.pending_order_ids

    run(client, running.strategy.ctx.close_position, OPT, 1, "stale recovery close")
    assert len(option_orders(client)) == 2
    assert signals(client, inst["id"])[0]["outcome"] == "blocked"

    running.positions[OPT] = 1
    assert not run(client, running.strategy.ctx.sync_execution)
    running.positions.clear()


def wait(client, seconds=0.15):
    run(client, asyncio.sleep, seconds)


def test_strategy_basket_places_and_accounts_for_each_leg(options):
    quiet, inst = options(max_position=65, max_order_qty=65)
    other = "NSE:NIFTY26N0425000PE"
    runtime(quiet).service.broker.prices[other] = 195.0
    SCRIPT.append(("basket", [
        {"side": "BUY", "quantity": 65, "symbol": OPT, "product": Product.DELIVERY},
        {"side": "SELL", "quantity": 65, "symbol": other, "product": Product.DELIVERY},
    ], "synthetic entry"))

    tick(quiet)

    placed = signals(quiet, inst["id"])
    assert [(signal["side"], signal["symbol"], signal["outcome"]) for signal in placed] == [
        ("SELL", other, "placed"),
        ("BUY", OPT, "placed"),
    ]
    running = quiet.app.state.strategy_runner.running[inst["id"]]
    assert running.positions == {OPT: 65, other: -65}
    assert not running.pending_order_ids


def test_live_basket_fails_closed_until_per_leg_async_ownership_is_available(
        options, monkeypatch):
    quiet, inst = options(max_position=65, max_order_qty=65)
    service = runtime(quiet).service
    monkeypatch.setattr(service, "name", "fyers")
    before = len(service.broker.orders)
    SCRIPT.append(("basket", [{
        "side": "BUY", "quantity": 65, "symbol": OPT,
        "product": Product.DELIVERY,
    }], "live basket"))

    tick(quiet)

    [signal] = signals(quiet, inst["id"])
    assert signal["outcome"] == "blocked"
    assert "per-leg asynchronous broker ownership" in signal["message"]
    assert len(service.broker.orders) == before


@pytest.mark.parametrize(("side", "position", "quantity", "closing"), [
    ("SELL", 0, 65, False),     # opening a short
    ("SELL", -30, 65, False),   # increasing a partially filled short
    ("BUY", -30, 30, True),     # covering a partially filled short
    ("SELL", 30, 30, True),     # closing a long hedge
    ("BUY", 30, 65, False),     # increasing a long hedge
    ("BUY", -30, 65, False),    # reversing short to long, not merely closing
    ("SELL", 30, 65, False),    # reversing long to short, not merely closing
])
def test_restarted_option_chase_classifies_order_from_position(
        options, monkeypatch, side, position, quantity, closing):
    quiet, instance_record = options()
    limit = 1000 if side == "SELL" else 1  # deliberately leave the paper order open
    response = quiet.post("/api/accounts/1/orders", json={
        "symbol": OPT, "side": side, "quantity": quantity,
        "order_type": "LIMIT", "limit_price": limit,
    }, headers=AUTH)
    assert response.status_code == 201, response.text
    order = response.json()
    assert order["status"] == "OPEN"

    runner = quiet.app.state.strategy_runner
    running = runner.running[instance_record["id"]]
    running.positions[OPT] = position
    running.pending_order_id = order["id"]
    resumed = []

    async def capture_chase(inst, order_id, symbol, order_side, first_limit, is_closing):
        resumed.append((inst, order_id, symbol, order_side, first_limit, is_closing))

    monkeypatch.setattr(runner, "_chase", capture_chase)
    run(quiet, runner._resume_pending_option_chase, running)
    run(quiet, asyncio.sleep, 0)  # let the newly created chase task run

    assert len(resumed) == 1
    assert resumed[0][1:] == (order["id"], OPT, Side(side), float(limit), closing)


def test_restarted_option_entry_chase_respects_strategy_startup_containment(options, monkeypatch):
    quiet, instance_record = options()
    response = quiet.post("/api/accounts/1/orders", json={
        "symbol": OPT, "side": "BUY", "quantity": 65,
        "order_type": "LIMIT", "limit_price": 1,
    }, headers=AUTH)
    assert response.status_code == 201, response.text
    order = response.json()
    assert order["status"] == "OPEN"

    runner = quiet.app.state.strategy_runner
    running = runner.running[instance_record["id"]]
    running.pending_order_id = order["id"]
    running.strategy.resume_pending_option_entries = False
    resumed = []

    async def capture_chase(*args):
        resumed.append(args)

    monkeypatch.setattr(runner, "_chase", capture_chase)
    run(quiet, runner._resume_pending_option_chase, running)
    run(quiet, asyncio.sleep, 0)

    assert resumed == []


def test_startup_replays_option_fill_cached_before_instance_registration(options):
    quiet, instance_record = options()
    response = quiet.post("/api/accounts/1/orders", json={
        "symbol": OPT, "side": "BUY", "quantity": 1,
        "order_type": "LIMIT", "limit_price": 1,
    }, headers=AUTH)
    order = response.json()
    assert response.status_code == 201 and order["status"] == "OPEN"

    runner = quiet.app.state.strategy_runner
    running = runner.running[instance_record["id"]]
    running.pending_order_id = order["id"]
    terminal = Order(
        id=order["id"], symbol=OPT, side=Side.BUY, quantity=1,
        order_type=OrderType.LIMIT, limit_price=1,
        status=OrderStatus.FILLED, filled_quantity=1, filled_price=200,
    )
    runner._recent_orders[(ACCOUNT, order["id"])] = terminal

    runner._apply_recent_pending_updates(running)

    assert running.position == 1
    assert running.positions == {OPT: 1}
    assert order["id"] not in running.pending_order_ids


def test_failed_startup_cancel_applies_racing_cached_fill(options, monkeypatch):
    quiet, instance_record = options()
    response = quiet.post("/api/accounts/1/orders", json={
        "symbol": OPT, "side": "BUY", "quantity": 1,
        "order_type": "LIMIT", "limit_price": 1,
    }, headers=AUTH)
    order = response.json()
    assert response.status_code == 201 and order["status"] == "OPEN"

    runner = quiet.app.state.strategy_runner
    running = runner.running[instance_record["id"]]
    running.pending_order_id = order["id"]
    runner._recent_orders[(ACCOUNT, order["id"])] = Order(
        id=order["id"], symbol=OPT, side=Side.BUY, quantity=1,
        order_type=OrderType.LIMIT, limit_price=1,
        status=OrderStatus.FILLED, filled_quantity=1, filled_price=200,
    )

    async def already_filled(_order_id):
        raise RuntimeError("already filled")

    monkeypatch.setattr(runtime(quiet).service, "cancel_order", already_filled)
    run(quiet, runner._cancel_unfilled, running, order["id"], "startup containment")

    assert running.position == 1
    assert running.positions == {OPT: 1}
    assert order["id"] not in running.pending_order_ids


def test_option_entry_and_exit_use_depth_priced_limits(options):
    quiet, inst = options()
    SCRIPT.extend([("buy", None, "entry", OPT), ("sell", 1, "exit", OPT)])
    tick(quiet)
    assert instance(quiet, inst["id"])["position"] == 1  # filled straight away
    tick(quiet)

    assert option_orders(quiet) == [
        ("BUY", 201.0, "FILLED"),   # best ask 200 + 0.5%
        ("SELL", 198.0, "FILLED"),  # protective exit: best bid 200 - 1%
    ]
    assert [s["message"] for s in reversed(signals(quiet, inst["id"]))] == [
        "Limit 201.00 (ask 200)", "Limit 198.00 (bid 200)"]
    assert instance(quiet, inst["id"])["position"] == 0


def test_fresh_option_chain_book_skips_redundant_entry_depth_request(options, monkeypatch):
    from datetime import date

    from app.brokers.base import OptionGreeks
    from app.brokers.paper import PaperBroker

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    runner.running[inst["id"]].strategy.low_latency_option_pricing = True
    runner._remember_option_books(ACCOUNT, [
        OptionGreeks(OPT, "CE", 25_000, date(2026, 12, 3), 0.5, bid=199, ask=200),
    ])

    async def unexpected_depth(self, symbol, *, stream_max_age=None):
        raise AssertionError("fresh option-chain ask should avoid a depth REST request")

    monkeypatch.setattr(PaperBroker, "get_depth", unexpected_depth)
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    assert option_orders(quiet) == [("BUY", 201.0, "FILLED")]
    assert "option-chain ask 200" in signals(quiet, inst["id"])[0]["message"]


def test_fresh_streamed_option_price_does_not_override_exit_best_bid(options, monkeypatch):
    from app.brokers.paper import PaperBroker

    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    runner = quiet.app.state.strategy_runner
    runner.running[inst["id"]].strategy.low_latency_option_pricing = True
    run(quiet, runner.on_tick, ACCOUNT, OPT, 260.0)
    depth_calls = 0
    original_depth = PaperBroker.get_depth

    async def counted_depth(self, symbol, *, stream_max_age=None):
        nonlocal depth_calls
        depth_calls += 1
        return await original_depth(self, symbol)

    async def unexpected_quotes(self, symbols):
        raise AssertionError("best bid should avoid the LTP quote fallback")

    monkeypatch.setattr(PaperBroker, "get_depth", counted_depth)
    monkeypatch.setattr(PaperBroker, "get_quotes", unexpected_quotes)
    SCRIPT.append(("sell", 1, "exit", OPT))
    tick(quiet)

    assert depth_calls == 1
    assert option_orders(quiet)[1] == ("SELL", 198.0, "FILLED")
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 198.00 (bid 200)"


def test_initial_exit_prefers_current_depth_over_fresh_option_chain_bid(options, monkeypatch):
    from datetime import date

    from app.brokers.base import OptionGreeks
    from app.brokers.paper import PaperBroker

    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    runner = quiet.app.state.strategy_runner
    runner.running[inst["id"]].strategy.low_latency_option_pricing = True
    runner._remember_option_books(ACCOUNT, [
        OptionGreeks(
            OPT, "CE", 25_000, date(2026, 12, 3), 0.5,
            bid=260.0, ask=261.0,
        ),
    ])
    BOOK["bid"] = 200.0

    async def unexpected_quotes(self, symbols):
        raise AssertionError("current best bid should avoid the LTP quote fallback")

    monkeypatch.setattr(PaperBroker, "get_quotes", unexpected_quotes)
    SCRIPT.append(("sell", 1, "exit", OPT))
    tick(quiet)

    assert option_orders(quiet)[1] == ("SELL", 198.0, "FILLED")
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 198.00 (bid 200)"


def test_fresh_streamed_option_price_does_not_override_entry_best_ask(options, monkeypatch):
    from app.brokers.paper import PaperBroker

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    runner.running[inst["id"]].strategy.low_latency_option_pricing = True
    run(quiet, runner.on_tick, ACCOUNT, OPT, 150.0)

    async def unexpected_quotes(self, symbols):
        raise AssertionError("best ask should avoid the LTP quote fallback")

    monkeypatch.setattr(PaperBroker, "get_quotes", unexpected_quotes)
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    assert option_orders(quiet) == [("BUY", 201.0, "FILLED")]
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 201.00 (ask 200)"


def test_low_latency_entry_prefers_websocket_bbo_over_option_chain(options, monkeypatch):
    from datetime import date

    from app.brokers.base import Depth, OptionGreeks

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_option_pricing = True
    broker = runtime(quiet).service.broker
    runner._remember_option_books(ACCOUNT, [
        OptionGreeks(OPT, "CE", 25_000, date(2026, 12, 3), 0.5, bid=199, ask=200),
    ])

    async def stream_depth(symbol, *, max_age=None):
        assert symbol == OPT
        return Depth(bid=149.0, ask=150.0)

    async def unexpected_depth(symbol, *, stream_max_age=None):
        raise AssertionError("fresh WebSocket BBO must avoid REST depth")

    monkeypatch.setattr(broker, "get_stream_depth", stream_depth)
    monkeypatch.setattr(broker, "get_depth", unexpected_depth)
    broker.prices[OPT] = 150.0
    SCRIPT.append(("buy", None, "websocket-first entry", OPT))
    tick(quiet)

    assert option_orders(quiet) == [("BUY", 150.75, "FILLED")]
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 150.75 (stream ask 150)"


def test_failed_option_preselection_remains_retryable(options, monkeypatch):
    client, inst = options()
    running = client.app.state.strategy_runner.running[inst["id"]]
    broker = runtime(client).service.broker
    attempts = 0

    async def subscribe(symbols):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary stream subscription failure")

    monkeypatch.setattr(broker, "subscribe", subscribe)

    first = run(client, running.strategy.ctx.preselect_option_symbols, {OPT})
    assert first is False
    assert running.preselected_option_symbols == set()

    second = run(client, running.strategy.ctx.preselect_option_symbols, {OPT})
    assert second is True
    assert running.preselected_option_symbols == {OPT}
    assert attempts == 2


@pytest.mark.parametrize("bid,age_ms,expected", [
    (199, 250, "placed"),
    (199, 251, "rejected"),
    (190, 250, "rejected"),
])
def test_option_entry_limits_are_enforced_by_the_runner(options, monkeypatch, bid, age_ms, expected):
    from app.brokers.base import Depth
    from app.strategies.base import OptionEntryLimits

    client, inst = options()
    running = client.app.state.strategy_runner.running[inst["id"]]
    running.strategy.low_latency_option_pricing = True
    broker = runtime(client).service.broker

    async def stream_depth(symbol, *, max_age=None):
        assert symbol == OPT
        assert max_age == 0.25
        return Depth(bid=bid, ask=200, source="stream", age_ms=age_ms)

    monkeypatch.setattr(broker, "get_stream_depth", stream_depth)

    async def enter():
        return await running.strategy.ctx.buy(
            1, symbol=OPT, option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=250, max_spread_pct=2,
                submit_before=datetime.now(timezone.utc) + timedelta(minutes=1),
            ),
        )

    signal = run(client, enter)
    assert signal.outcome == expected
    assert len(option_orders(client)) == (1 if expected == "placed" else 0)


@pytest.mark.parametrize(("side", "expected_price"), [
    ("buy", 201.0),
    ("sell", 199.0),
])
def test_stream_only_option_entry_prices_buy_and_sell_without_rest(
    options, monkeypatch, side, expected_price,
):
    from app.brokers.base import Depth
    from app.strategies.base import OptionEntryLimits

    client, inst = options()
    running = client.app.state.strategy_runner.running[inst["id"]]
    broker = runtime(client).service.broker

    async def stream_depth(symbol, *, max_age=None):
        assert symbol == OPT
        assert max_age == 2.0
        return Depth(bid=200, ask=200, source="stream", age_ms=0)

    async def unexpected_depth(symbol, *, stream_max_age=None):
        raise AssertionError("stream-only entry must not request REST depth")

    monkeypatch.setattr(broker, "get_stream_depth", stream_depth)
    monkeypatch.setattr(broker, "get_depth", unexpected_depth)

    async def enter():
        return await getattr(running.strategy.ctx, side)(
            1, symbol=OPT, option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=2_000,
                max_spread_pct=1.5,
                max_spread_points=10,
                submit_before=datetime.now(timezone.utc) + timedelta(seconds=2),
                stream_only=True,
            ),
        )

    signal = run(client, enter)
    assert signal.outcome == "placed"
    assert option_orders(client) == [(side.upper(), expected_price, "FILLED")]


@pytest.mark.parametrize(("side", "streamed"), [
    ("buy", None),
    ("sell", "stale"),
])
def test_stream_only_option_entry_fails_fast_without_fresh_bbo(
    options, monkeypatch, side, streamed,
):
    from app.brokers.base import Depth
    from app.strategies.base import OptionEntryLimits

    client, inst = options()
    running = client.app.state.strategy_runner.running[inst["id"]]
    broker = runtime(client).service.broker

    async def stream_depth(symbol, *, max_age=None):
        assert symbol == OPT
        if streamed == "stale":
            return Depth(bid=199, ask=200, source="stream", age_ms=2_001)
        return None

    async def unexpected_depth(symbol, *, stream_max_age=None):
        raise AssertionError("missing stream BBO must fail instead of falling back to REST")

    monkeypatch.setattr(broker, "get_stream_depth", stream_depth)
    monkeypatch.setattr(broker, "get_depth", unexpected_depth)

    async def enter():
        return await getattr(running.strategy.ctx, side)(
            1, symbol=OPT, option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=2_000,
                max_spread_pct=1.5,
                max_spread_points=10,
                submit_before=datetime.now(timezone.utc) + timedelta(seconds=2),
                stream_only=True,
            ),
        )

    signal = run(client, enter)
    assert signal.outcome == "rejected"
    assert option_orders(client) == []


def test_option_entry_is_rejected_if_order_rate_limit_wait_reaches_cutoff(options, monkeypatch):
    from app.brokers.base import Depth
    from app.core import broker_service
    from app.strategies.base import OptionEntryLimits

    client, inst = options()
    running = client.app.state.strategy_runner.running[inst["id"]]
    service = runtime(client).service
    now = datetime.now(timezone.utc)
    deadline = now + timedelta(minutes=1)

    async def depth(symbol, *, stream_max_age=None):
        return Depth(bid=199, ask=200, source="paper", age_ms=0)

    async def wait_for_order_slot(*, priority):
        nonlocal now
        now = deadline

    monkeypatch.setattr(service.broker, "get_depth", depth)
    monkeypatch.setattr(service._orders_limit, "acquire", wait_for_order_slot)
    monkeypatch.setattr(broker_service, "utcnow", lambda: now)

    async def enter():
        return await running.strategy.ctx.buy(
            1, symbol=OPT, option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=250, max_spread_pct=2, submit_before=deadline,
            ),
        )

    signal = run(client, enter)
    assert signal.outcome == "rejected"
    assert signal.message == "Order submission cutoff reached"
    assert option_orders(client) == []


def test_entry_execution_timings_are_persisted_after_submission(options):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.current_tick_received_at = datetime.now(timezone.utc)
    runner.start_execution_trace(running)
    SCRIPT.append(("buy", None, "timed entry", OPT))

    tick(quiet)
    wait(quiet, 0.1)

    timing = signals(quiet, inst["id"])[0]["timings"]
    assert timing["tick_to_trigger_detected_ms"] >= 0
    assert timing["tick_to_submit_started_ms"] >= timing["tick_to_trigger_detected_ms"]
    assert timing["tick_to_broker_response_received_ms"] >= timing["tick_to_submit_started_ms"]
    # An order-socket fill may legitimately beat the synchronous REST acknowledgement.
    assert timing["tick_to_fill_received_ms"] >= timing["tick_to_submit_started_ms"]
    assert timing["unknown_client_order_id"]
    assert timing["submission_closing"] is False
    assert timing["submission_account_position_before"] == 0
    assert timing["submission_strategy_signed_fills_before"] == 0


def test_latency_summary_uses_monotonic_trigger_to_stage_timings(options):
    quiet, inst = options()

    async def seed():
        from app.core import db
        from app.strategies.models import StrategySignal

        traces = [
            {"phase": "entry", "tick_to_trigger_detected_ms": 2,
             "tick_to_submit_started_ms": 3, "tick_to_broker_response_received_ms": 12,
             "tick_to_fill_received_ms": 102},
            {"phase": "entry", "tick_to_trigger_detected_ms": 2,
             "tick_to_submit_started_ms": 4, "tick_to_broker_response_received_ms": 22,
             "tick_to_fill_received_ms": 202},
            {"phase": "entry", "tick_to_trigger_detected_ms": 2,
             "tick_to_submit_started_ms": 5, "tick_to_broker_response_received_ms": 32},
        ]
        async with db.session() as session, session.begin():
            for trace in traces:
                session.add(StrategySignal(
                    instance_id=inst["id"], symbol=SYM, side="BUY", quantity=1,
                    outcome="placed", timings=trace,
                ))

    run(quiet, seed)
    summary = latency(quiet, inst["id"])

    assert summary["window_signals"] == 3
    assert summary["measured_signals"] == 3
    assert summary["submit"] == {
        "samples": 3, "p50_ms": 2.0, "p95_ms": 2.9, "max_ms": 3.0,
    }
    assert summary["acknowledgement"] == {
        "samples": 3, "p50_ms": 20.0, "p95_ms": 29.0, "max_ms": 30.0,
    }
    assert summary["fill"] == {
        "samples": 2, "p50_ms": 150.0, "p95_ms": 195.0, "max_ms": 200.0,
    }


def test_discard_execution_trace_is_phase_guarded_and_unsubmitted_only(options):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]

    runner.start_execution_trace(running, phase="exit")
    trace = running.execution_trace
    assert not runner.discard_execution_trace(running, phase="entry")
    assert running.execution_trace is trace

    running.execution_traces_by_order["submitted"] = trace
    assert not runner.discard_execution_trace(running, phase="exit")
    assert running.execution_trace is trace

    running.execution_traces_by_order.clear()
    assert runner.discard_execution_trace(running, phase="exit")
    assert running.execution_trace is None


def test_fresh_streamed_ltp_is_used_only_when_exit_bid_is_unavailable(options, monkeypatch):
    from app.brokers.base import Depth
    from app.brokers.paper import PaperBroker

    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    runner = quiet.app.state.strategy_runner
    runner.running[inst["id"]].strategy.low_latency_option_pricing = True
    run(quiet, runner.on_tick, ACCOUNT, OPT, 200.0)

    async def no_bid(self, symbol):
        return Depth(bid=0.0, ask=201.0)

    async def unexpected_quotes(self, symbols):
        raise AssertionError("fresh streamed LTP should avoid a quote REST fallback")

    monkeypatch.setattr(PaperBroker, "get_depth", no_bid)
    monkeypatch.setattr(PaperBroker, "get_quotes", unexpected_quotes)
    SCRIPT.append(("sell", 1, "exit", OPT))
    tick(quiet)

    assert option_orders(quiet)[1] == ("SELL", 194.0, "FILLED")
    assert "stream last 200" in signals(quiet, inst["id"])[0]["message"]


def test_low_latency_held_option_stream_is_released_after_exit(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_option_pricing = True
    broker = runtime(quiet).service.broker
    subscribed, unsubscribed = [], []

    async def subscribe(symbols):
        subscribed.extend(symbols)

    async def unsubscribe(symbols):
        unsubscribed.extend(symbols)

    monkeypatch.setattr(broker, "subscribe", subscribe)
    monkeypatch.setattr(broker, "unsubscribe", unsubscribe)
    SCRIPT.extend([("buy", None, "entry", OPT), ("sell", 1, "exit", OPT)])

    tick(quiet)
    wait(quiet, 0.01)
    tick(quiet)
    wait(quiet, 0.01)

    assert OPT in subscribed
    assert OPT in unsubscribed
    assert (ACCOUNT, OPT) not in runner._stream_prices


def test_preselected_option_streams_are_rotated_and_kept_in_watcher(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    replacement = "NSE:NIFTY26N0425000PE"
    subscribed, unsubscribed = [], []

    async def subscribe(symbols):
        subscribed.extend(symbols)

    async def unsubscribe(symbols):
        unsubscribed.extend(symbols)

    monkeypatch.setattr(broker, "subscribe", subscribe)
    monkeypatch.setattr(broker, "unsubscribe", unsubscribe)

    run(quiet, runner.set_preselected_option_symbols, running, {OPT})
    assert OPT in runtime(quiet).service.watched_symbols()
    run(quiet, runner.set_preselected_option_symbols, running, {replacement})

    assert subscribed == [OPT, replacement]
    assert unsubscribed == [OPT]
    assert replacement in runtime(quiet).service.watched_symbols()
    assert OPT not in runtime(quiet).service.watched_symbols()


def test_option_stream_release_retries_after_a_broker_failure(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    unsubscribe = AsyncMock(side_effect=[RuntimeError("temporary socket failure"), None])
    monkeypatch.setattr(service.broker, "unsubscribe", unsubscribe)

    assert run(quiet, runner.set_preselected_option_symbols, running, {OPT})
    assert run(quiet, runner.set_preselected_option_symbols, running, set()) is False
    assert OPT in service.watched_symbols()
    assert run(quiet, runner.set_preselected_option_symbols, running, set())
    assert OPT not in service.watched_symbols()
    assert [call.args for call in unsubscribe.call_args_list] == [([OPT],), ([OPT],)]


def test_option_entry_price_guard_clamps_order_and_chase(options):
    quiet, inst = options()
    # The book ask is 200 and the normal entry buffer would submit 201. The strategy-level
    # ceiling must win, leaving a patient limit rather than paying an invalid price.
    SCRIPT.append(("buy", None, "guarded entry", OPT, None, 199.50))

    tick(quiet)

    assert option_orders(quiet) == [("BUY", 199.50, "OPEN")]
    assert signals(quiet, inst["id"])[0]["message"] == (
        "Limit 199.50 (ask 200; protected at 199.5)"
    )


def test_without_depth_option_orders_use_ltp_for_a_protected_limit(options, monkeypatch):
    from app.brokers.paper import PaperBroker

    async def no_depth(self, symbol, *, stream_max_age=None):
        return None

    monkeypatch.setattr(PaperBroker, "get_depth", no_depth)
    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    assert option_orders(quiet) == [("BUY", 206.0, "FILLED")]
    signal = signals(quiet, inst["id"])[0]
    assert signal["outcome"] == "placed"
    assert signal["message"] == "Limit 206.00 (last 200; no depth)"


def test_without_bid_option_exit_uses_ltp_limit(options, monkeypatch):
    from app.brokers.paper import PaperBroker

    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    async def no_depth(self, symbol, *, stream_max_age=None):
        return None

    monkeypatch.setattr(PaperBroker, "get_depth", no_depth)
    SCRIPT.append(("sell", 1, "stop", OPT))
    tick(quiet)

    assert option_orders(quiet)[1] == ("SELL", 194.0, "FILLED")
    signal = signals(quiet, inst["id"])[0]
    assert signal["message"] == "Limit 194.00 (last 200; no depth)"


def test_unfilled_entry_is_repriced_to_the_new_ask(options, monkeypatch):
    monkeypatch.setattr(settings, "option_entry_max_reprices", 1000)  # not what's tested here
    quiet, inst = options()
    BOOK["ask"] = 190.0  # stale book: the buy goes in at 190.95 while the option trades at 200
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    assert option_orders(quiet) == [("BUY", 190.95, "OPEN")]

    BOOK["ask"] = 196.0  # within 5% of 190.95: chase it
    wait(quiet)
    assert option_orders(quiet) == [("BUY", 197.0, "OPEN")]  # 196.98 up to the tick; 200 is still above it
    BOOK["ask"] = 199.0
    wait(quiet)
    assert option_orders(quiet) == [("BUY", 200.0, "FILLED")]  # 199.995 up to the tick: fills at 200
    assert instance(quiet, inst["id"])["position"] == 1


def test_option_entry_reprices_immediately_before_first_interval(options, monkeypatch):
    from app.brokers.base import Depth
    from app.brokers.paper import PaperBroker

    calls = 0

    async def moving_depth(self, symbol, *, stream_max_age=None):
        nonlocal calls
        calls += 1
        return Depth(bid=190.0, ask=190.0 if calls == 1 else 199.0)

    monkeypatch.setattr(PaperBroker, "get_depth", moving_depth)
    monkeypatch.setattr(settings, "option_reprice_interval", 1.0)
    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    wait(quiet, 0.05)  # much shorter than the configured one-second repeat interval

    assert option_orders(quiet) == [("BUY", 200.0, "FILLED")]
    assert instance(quiet, inst["id"])["position"] == 1


def test_immediate_reprice_uses_fresh_depth_not_cached_entry_book(options, monkeypatch):
    from datetime import date

    from app.brokers.base import OptionGreeks

    monkeypatch.setattr(settings, "option_reprice_interval", 1.0)
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    runner.running[inst["id"]].strategy.low_latency_option_pricing = True
    runner._remember_option_books(ACCOUNT, [
        OptionGreeks(OPT, "CE", 25_000, date(2026, 12, 3), 0.5, bid=189, ask=190),
    ])
    BOOK["ask"] = 199.0
    SCRIPT.append(("buy", None, "entry", OPT))

    tick(quiet)
    wait(quiet, 0.05)  # the first chase runs immediately, before the one-second interval

    assert option_orders(quiet) == [("BUY", 200.0, "FILLED")]
    assert instance(quiet, inst["id"])["position"] == 1


def test_immediate_exit_reprice_uses_stream_only_after_bid_is_missing(options, monkeypatch):
    from app.brokers.base import Depth
    from app.brokers.paper import PaperBroker

    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    runner = quiet.app.state.strategy_runner
    runner.running[inst["id"]].strategy.low_latency_option_pricing = True
    run(quiet, runner.on_tick, ACCOUNT, OPT, 200.0)
    depth_calls = 0

    async def moving_depth(self, symbol, *, stream_max_age=None):
        nonlocal depth_calls
        depth_calls += 1
        # The initial exit is patient at the current bid. The immediate chase then sees
        # that side empty and may use the sub-second stream instead of a quote REST call.
        return Depth(bid=260.0 if depth_calls == 1 else 0.0, ask=261.0)

    async def unexpected_quotes(self, symbols):
        raise AssertionError("fresh stream should avoid quote REST after bid disappears")

    monkeypatch.setattr(PaperBroker, "get_depth", moving_depth)
    monkeypatch.setattr(PaperBroker, "get_quotes", unexpected_quotes)
    SCRIPT.append(("sell", 1, "exit", OPT))
    tick(quiet)
    wait(quiet, 0.05)

    assert depth_calls == 2
    assert option_orders(quiet)[1] == ("SELL", 194.0, "FILLED")
    assert instance(quiet, inst["id"])["position"] == 0


def test_terminal_order_update_cancels_its_option_repricing_task(options, monkeypatch):
    monkeypatch.setattr(settings, "option_reprice_interval", 0.2)
    quiet, inst = options()
    BOOK["ask"] = 190.0
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    history = quiet.get("/api/accounts/1/orders/history", headers=AUTH).json()
    order_id = history[0]["id"]
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    chase = runner._chase_by_order[(ACCOUNT, order_id)]
    modify_calls = 0
    service = runtime(quiet).service

    async def unexpected_modify(*args, **kwargs):
        nonlocal modify_calls
        modify_calls += 1
        return await original_modify(*args, **kwargs)

    original_modify = service.modify_order
    monkeypatch.setattr(service, "modify_order", unexpected_modify)
    BOOK["ask"] = 199.0
    terminal = Order(
        id=order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=190.95,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=190.0,
    )
    run(quiet, runner.on_order, ACCOUNT, terminal)
    wait(quiet, 0.25)

    assert chase.cancelled()
    assert (ACCOUNT, order_id) not in runner._chase_by_order
    assert order_id not in running.pending_order_ids
    assert modify_calls == 0


def test_entry_is_cancelled_rather_than_chase_too_far(options, monkeypatch):
    monkeypatch.setattr(settings, "option_entry_max_reprices", 10_000)
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    BOOK["ask"] = 190.0
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    async def move_ask_and_wait_for_chase():
        chase = runner._chase_by_order[(ACCOUNT, running.pending_order_id)]
        BOOK["ask"] = 205.0  # 206.05 would be 7.9% above 190.95
        await asyncio.wait_for(asyncio.shield(chase), timeout=5)

    run(quiet, move_ask_and_wait_for_chase)
    run(quiet, runner.drain)
    assert option_orders(quiet) == [("BUY", 190.95, "CANCELLED")]
    assert running.pending_order_id is None
    assert instance(quiet, inst["id"])["position"] == 0
    SCRIPT.append(("buy", None, "again", OPT))  # free to place another order
    tick(quiet)
    assert signals(quiet, inst["id"])[0]["outcome"] == "placed"


def test_entry_is_cancelled_after_max_reprices(options, monkeypatch):
    monkeypatch.setattr(settings, "option_entry_max_reprices", 2)
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    chase_order = runner._chase
    release_chase = asyncio.Event()

    async def held_chase(*args):
        await release_chase.wait()
        await chase_order(*args)

    monkeypatch.setattr(runner, "_chase", held_chase)
    BOOK["ask"] = 190.0  # stays stale: nothing to move to, it just sits
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    assert option_orders(quiet) == [("BUY", 190.95, "OPEN")]

    async def finish_chase():
        task = runner._chase_by_order[(ACCOUNT, running.pending_order_id)]
        release_chase.set()
        await asyncio.wait_for(asyncio.shield(task), timeout=5)

    run(quiet, finish_chase)
    assert option_orders(quiet) == [("BUY", 190.95, "CANCELLED")]


def test_option_exit_uses_bid_without_ltp_override(options):
    quiet, inst = options()
    SCRIPT.extend([("buy", None, "entry", OPT), ("sell", 1, "stop", OPT)])
    tick(quiet)
    BOOK["bid"] = 260.0
    tick(quiet)
    assert option_orders(quiet)[1] == ("SELL", 257.4, "OPEN")
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 257.40 (bid 260)"


def test_exit_open_socket_update_is_owned_before_rest_response(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    calls = []
    release = asyncio.Event()

    async def held_chase(*args):
        calls.append(args)
        await release.wait()

    monkeypatch.setattr(runner, "_chase", held_chase)
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    BOOK["bid"] = 260.0  # sell limit remains above paper LTP, so its early update is OPEN
    SCRIPT.append(("sell", 1, "exit", OPT))
    tick(quiet)
    wait(quiet, 0.01)

    exit_signal = signals(quiet, inst["id"])[0]
    timings = exit_signal["timings"]
    assert len(calls) == 1
    assert running.pending_order_id == exit_signal["order_id"]
    assert runner._order_owner[(ACCOUNT, exit_signal["order_id"])] == inst["id"]
    assert timings["phase"] == "exit"
    assert timings["decision_to_open_received_ms"] <= timings[
        "decision_to_broker_response_received_ms"
    ]
    assert not runner._pending_submissions

    release.set()
    wait(quiet, 0.01)
    run(quiet, runtime(quiet).service.cancel_order, exit_signal["order_id"])


def test_early_open_survives_lost_rest_reply_without_duplicate_exit(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    release = asyncio.Event()
    placements = []

    async def held_chase(*_args):
        await release.wait()

    monkeypatch.setattr(runner, "_chase", held_chase)
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    async def open_then_lose_reply(req):
        placements.append(req.client_order_id)
        await runner.on_order(ACCOUNT, Order(
            id="early-open-lost-reply",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            status=OrderStatus.OPEN,
        ))
        raise ConnectionError("REST reply lost after broker accepted the order")

    monkeypatch.setattr(broker, "place_order", open_then_lose_reply)
    SCRIPT.append(("sell", 1, "first exit", OPT))
    tick(quiet)
    first = signals(quiet, inst["id"])[0]
    assert placements, first

    # A strategy retry must remain blocked by the accepted order, never submit a fresh client id.
    SCRIPT.append(("sell", 1, "duplicate exit", OPT))
    tick(quiet)
    second = signals(quiet, inst["id"])[0]

    release.set()
    run(quiet, runner.on_order, ACCOUNT, Order(
        id="early-open-lost-reply",
        client_order_id=placements[0],
        symbol=OPT,
        side=Side.SELL,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=198.0,
        status=OrderStatus.CANCELLED,
    ))
    wait(quiet, 0.01)

    assert first["outcome"] == "placed"
    assert first["order_id"] == "early-open-lost-reply"
    assert second["outcome"] == "blocked"
    assert len(placements) == 1
    assert "early-open-lost-reply" not in running.pending_order_ids


def test_mismatched_early_client_tag_never_binds_to_strategy(options, monkeypatch):
    from app.brokers import OrderError

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker

    async def mismatched_then_reject(req):
        await runner.on_order(ACCOUNT, Order(
            id="mismatched-client-tag",
            client_order_id=req.client_order_id,
            symbol="NSE:NIFTY26N0426000CE",
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            status=OrderStatus.OPEN,
        ))
        raise OrderError("expected test rejection")

    monkeypatch.setattr(broker, "place_order", mismatched_then_reject)
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    signal = signals(quiet, inst["id"])[0]
    assert signal["outcome"] == "rejected"
    assert (ACCOUNT, "mismatched-client-tag") not in runner._order_owner
    assert "mismatched-client-tag" not in running.pending_order_ids
    assert (ACCOUNT, "mismatched-client-tag") not in runner._chase_by_order
    assert not runner._pending_submissions


def test_transient_exit_reprice_failure_keeps_protective_order(options, monkeypatch):
    from app.brokers import OrderError

    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    service = runtime(quiet).service
    original_modify = service.modify_order
    calls = 0

    async def flaky_modify(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OrderError("order is still settling at broker")
        return await original_modify(*args, **kwargs)

    monkeypatch.setattr(service, "modify_order", flaky_modify)
    BOOK["bid"] = 260.0
    SCRIPT.append(("sell", 1, "protective exit", OPT))
    tick(quiet)
    BOOK["bid"] = 200.0
    wait(quiet, 0.25)

    assert calls >= 2, (
        signals(quiet, inst["id"]), option_orders(quiet),
        quiet.app.state.strategy_runner.running[inst["id"]].pending_order_ids,
    )
    assert option_orders(quiet)[1] == ("SELL", 198.0, "FILLED")
    assert instance(quiet, inst["id"])["position"] == 0


def test_permanent_exit_modify_rejection_backs_off_without_resync_hammer(options, monkeypatch):
    from app.brokers import OrderError

    quiet, inst = options()
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    service = runtime(quiet).service
    modify_calls = 0
    resync_calls = 0

    async def reject_modify(*_args, **_kwargs):
        nonlocal modify_calls
        modify_calls += 1
        raise OrderError("maximum allowed order modifications exceeded")

    async def count_resync():
        nonlocal resync_calls
        resync_calls += 1
        return 0

    monkeypatch.setattr(service, "modify_order", reject_modify)
    monkeypatch.setattr(service, "resync", count_resync)
    BOOK["bid"] = 260.0
    SCRIPT.append(("sell", 1, "protective exit", OPT))
    tick(quiet)
    BOOK["bid"] = 200.0
    wait(quiet, 0.18)

    # A fixed 20 ms retry would make about nine modify + orderbook calls here. Consecutive
    # deterministic failures instead back off (20, 40, 80, 160 ms). The first failure resyncs
    # once in case the original order filled/cancelled; later failures do not hammer orderbook.
    assert 2 <= modify_calls <= 4
    assert resync_calls == 1
    assert option_orders(quiet)[1][2] == "OPEN"
    assert quiet.app.state.strategy_runner.running[inst["id"]].pending_order_ids


def test_early_fill_before_rest_response_is_applied_exactly_once(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker

    async def fill_then_stale_open(req):
        filled = Order(
            id="early-fill-before-rest",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            status=OrderStatus.FILLED,
            filled_quantity=req.quantity,
            filled_price=200.0,
        )
        await runner.on_order(ACCOUNT, filled)
        return filled.model_copy(update={
            "status": OrderStatus.OPEN,
            "filled_quantity": 0,
            "filled_price": None,
        })

    monkeypatch.setattr(broker, "place_order", fill_then_stale_open)
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    wait(quiet, 0.01)

    signal = signals(quiet, inst["id"])[0]
    assert signal["outcome"] == "placed", signal
    assert signal["order_id"] == "early-fill-before-rest"
    assert running.position == 1
    assert running.positions == {OPT: 1}
    assert running.filled["early-fill-before-rest"] == 1
    assert "early-fill-before-rest" not in running.pending_order_ids
    assert (ACCOUNT, "early-fill-before-rest") not in runner._chase_by_order


def test_late_socket_fill_resolves_unknown_submission_without_resending(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    service = runtime(quiet).service
    broker = service.broker
    placements = []
    recovery_state = {"strategy": "test", "entry": 123.45, "stop": 120.0}
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: recovery_state,
    )

    async def lose_reply_before_socket(req):
        placements.append(req.client_order_id)
        raise ConnectionError("REST reply lost before the first socket update")

    monkeypatch.setattr(broker, "place_order", lose_reply_before_socket)
    SCRIPT.append(("buy", None, "unknown entry", OPT))
    tick(quiet)

    first = signals(quiet, inst["id"])[0]
    client_order_id = placements[0]
    assert first["outcome"] == "blocked"
    assert first["order_id"] is None
    assert running.orders_today == 0
    assert running.unknown_submission_ids == {client_order_id}
    assert running.strategy.ctx.order_pending
    assert client_order_id in service._unknown_outcome
    assert first["timings"]["submission_strategy_state"] == recovery_state
    assert first["timings"]["submission_dispatch_first"] is True
    assert running.recoverable_strategy_state is not None
    assert running.recoverable_strategy_state.client_order_id == client_order_id
    assert running.strategy.ctx.recoverable_strategy_state["stop"] == 120.0
    recovery_state["stop"] = 0.0
    assert first["timings"]["submission_strategy_state"]["stop"] == 120.0

    # A strategy retry while the outcome is unknown must not create another physical order.
    SCRIPT.append(("buy", None, "retry unknown entry", OPT))
    tick(quiet)
    retry = signals(quiet, inst["id"])[0]
    assert retry["outcome"] == "blocked"
    assert "being reconciled" in retry["message"]
    assert placements == [client_order_id]

    filled = Order(
        id="late-fill-after-lost-reply",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=200.0,
    )
    run(quiet, runner.on_order, ACCOUNT, filled)
    wait(quiet, 0.1)

    resolved = next(
        signal for signal in signals(quiet, inst["id"]) if signal["id"] == first["id"]
    )
    assert resolved["outcome"] == "placed"
    assert resolved["order_id"] == filled.id
    assert not running.unknown_submission_ids
    assert not running.strategy.ctx.order_pending
    assert client_order_id not in service._unknown_outcome
    assert not runner._pending_submissions
    assert running.orders_today == 1
    assert runner._order_owner[(ACCOUNT, filled.id)] == inst["id"]
    assert running.position == 1
    assert running.entry_order_id == filled.id
    assert running.strategy.ctx.recoverable_strategy_state["stop"] == 120.0
    assert running.positions == {OPT: 1}
    assert running.filled == {filled.id: 1}
    assert placements == [client_order_id]
    run(quiet, runtime(quiet).ledger.on_order, filled)
    durable = run(
        quiet,
        runner._load_recoverable_strategy_state,
        running.config,
        filled.id,
    )
    assert durable is not None
    assert durable.order_id == filled.id
    assert durable.state["stop"] == 120.0


@pytest.mark.parametrize("as_exception", [False, True])
def test_rejected_entry_clears_recoverable_strategy_state(
    options, monkeypatch, as_exception,
):
    from app.brokers import OrderError

    quiet, inst = options()
    running = quiet.app.state.strategy_runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: {"strategy": "test", "entry": 123.45, "stop": 120.0},
    )

    async def reject(req):
        if as_exception:
            raise OrderError("definite pre-acceptance rejection")
        return Order(
            id="rejected-entry-with-risk-state",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            status=OrderStatus.REJECTED,
            reason="test rejection",
        )

    monkeypatch.setattr(broker, "place_order", reject)
    SCRIPT.append(("buy", None, "rejected entry", OPT))
    tick(quiet)

    assert signals(quiet, inst["id"])[0]["outcome"] == "rejected"
    assert running.position == 0
    assert running.entry_order_id is None
    assert running.recoverable_strategy_state is None


def test_partial_fill_after_late_open_wakes_strategy_recovery(options, monkeypatch):
    quiet, inst = options(max_order_qty=2, max_position=2)
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    placements = []
    observed = []
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: {"strategy": "test", "entry": 123.45, "stop": 120.0},
    )

    async def observe_recovery(_now):
        observed.append((
            running.position,
            running.strategy.ctx.recoverable_strategy_state,
        ))

    monkeypatch.setattr(running.strategy, "on_clock", observe_recovery)

    async def lose_reply(req):
        placements.append(req.client_order_id)
        raise ConnectionError("REST reply lost")

    monkeypatch.setattr(broker, "place_order", lose_reply)
    SCRIPT.append(("buy", 2, "unknown partial entry", OPT))
    tick(quiet)
    client_order_id = placements[0]
    opened = Order(
        id="late-open-before-partial-fill",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.OPEN,
        filled_quantity=0,
    )
    run(quiet, runner.on_order, ACCOUNT, opened)
    wait(quiet, 0.05)
    assert observed == []

    partial = opened.model_copy(update={
        "filled_quantity": 1,
        "filled_price": 200.0,
    })
    run(quiet, runner.on_order, ACCOUNT, partial)
    wait(quiet, 0.1)

    assert running.position == 1
    assert running.entry_order_id == opened.id
    assert observed
    assert observed[-1][0] == 1
    assert observed[-1][1]["stop"] == 120.0


def test_pending_entry_exposes_exact_recovery_state_before_any_fill(options):
    from app.strategies.runner import RecoverableStrategyState

    quiet, inst = options()
    running = quiet.app.state.strategy_runner.running[inst["id"]]
    state = {"strategy": "pending-entry", "held_symbol": OPT, "stop": 120.0}
    running.entry_order_id = None
    running.pending_order_ids = {"pending-entry-order"}
    running.recoverable_strategy_state = RecoverableStrategyState(
        state=state,
        client_order_id="pendingentryclient",
        symbol=OPT,
        side=Side.BUY,
        order_id="pending-entry-order",
    )

    assert running.strategy.ctx.entry_order_pending is True
    exposed = running.strategy.ctx.recoverable_strategy_state
    assert exposed == state
    exposed["stop"] = 0.0
    assert running.strategy.ctx.recoverable_strategy_state["stop"] == 120.0

    running.pending_order_ids = {"different-order"}
    assert running.strategy.ctx.entry_order_pending is False
    assert running.strategy.ctx.recoverable_strategy_state is None


@pytest.mark.parametrize(
    ("open_command", "close_command", "signed_quantity"),
    [("buy", "sell", 1), ("sell", "buy", -1)],
)
def test_auxiliary_entry_recovery_survives_fill_until_its_position_is_flat(
    options, monkeypatch, open_command, close_command, signed_quantity,
):
    quiet, inst = options(
        strategy=AuxiliaryRecoveryScripted,
        max_order_qty=1,
        max_position=1,
    )
    running = quiet.app.state.strategy_runner.running[inst["id"]]
    state = {"strategy": "auxiliary-recovery", "phase": open_command, "stop": 120.0}
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: state,
    )

    SCRIPT.append((open_command, 1, "open auxiliary", OPT))
    tick(quiet)

    assert running.position == 0
    assert running.entry_order_id is None
    assert running.positions == {OPT: signed_quantity}
    assert running.recoverable_strategy_state is not None
    assert running.recoverable_strategy_state.symbol == OPT
    assert running.recoverable_strategy_state.side == Side(open_command.upper())
    exposed = running.strategy.ctx.recoverable_strategy_state
    assert exposed == state
    exposed["stop"] = 0.0
    assert running.strategy.ctx.recoverable_strategy_state["stop"] == 120.0

    SCRIPT.append((close_command, 1, "close auxiliary", OPT))
    tick(quiet)

    assert running.position == 0
    assert running.positions == {}
    assert running.recoverable_strategy_state is None
    assert running.strategy.ctx.recoverable_strategy_state is None


def test_restart_loads_newest_recovery_for_live_auxiliary_positions(options, monkeypatch):
    other = "NSE:NIFTY26N0425000PE"
    quiet, inst = options(
        strategy=AuxiliaryRecoveryScripted,
        max_order_qty=1,
        max_position=1,
        max_orders_per_day=5,
    )
    runtime(quiet).service.broker.prices[other] = 200.0
    running = quiet.app.state.strategy_runner.running[inst["id"]]
    snapshot = {"phase": "bought-atm"}
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: dict(snapshot),
    )

    SCRIPT.append(("buy", 1, "open bought ATM", OPT))
    tick(quiet)
    snapshot["phase"] = "short-atm"
    SCRIPT.append(("sell", 1, "open short ATM", other))
    tick(quiet)
    assert running.position == 0
    assert running.entry_order_id is None
    assert running.positions == {OPT: 1, other: -1}

    restarted, restarted_inst = options(
        strategy=AuxiliaryRecoveryScripted,
        max_order_qty=1,
        max_position=1,
        max_orders_per_day=5,
    )
    restored = restarted.app.state.strategy_runner.running[restarted_inst["id"]]

    assert restored.position == 0
    assert restored.entry_order_id is None
    assert restored.positions == {OPT: 1, other: -1}
    assert restored.recoverable_strategy_state is not None
    assert restored.recoverable_strategy_state.symbol == other
    assert restored.recoverable_strategy_state.side == Side.SELL
    assert restored.strategy.ctx.recoverable_strategy_state == {"phase": "short-atm"}


def test_restart_ignores_newer_auxiliary_recovery_after_that_leg_is_flat(
    options, monkeypatch,
):
    other = "NSE:NIFTY26N0425000PE"
    quiet, inst = options(
        strategy=AuxiliaryRecoveryScripted,
        max_order_qty=1,
        max_position=1,
        max_orders_per_day=5,
    )
    runtime(quiet).service.broker.prices[other] = 200.0
    running = quiet.app.state.strategy_runner.running[inst["id"]]
    snapshot = {"phase": "older-live-leg"}
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: dict(snapshot),
    )

    SCRIPT.append(("buy", 1, "open older auxiliary", OPT))
    tick(quiet)
    snapshot["phase"] = "newer-closed-leg"
    SCRIPT.append(("sell", 1, "open newer auxiliary", other))
    tick(quiet)
    SCRIPT.append(("buy", 1, "close newer auxiliary", other))
    tick(quiet)
    assert running.positions == {OPT: 1}

    restarted, restarted_inst = options(
        strategy=AuxiliaryRecoveryScripted,
        max_order_qty=1,
        max_position=1,
        max_orders_per_day=5,
    )
    restored = restarted.app.state.strategy_runner.running[restarted_inst["id"]]

    assert restored.position == 0
    assert restored.positions == {OPT: 1}
    assert restored.recoverable_strategy_state is not None
    assert restored.recoverable_strategy_state.symbol == OPT
    assert restored.strategy.ctx.recoverable_strategy_state == {"phase": "older-live-leg"}


def test_restart_does_not_reuse_auxiliary_recovery_from_an_earlier_flat_epoch(
    options, monkeypatch,
):
    quiet, inst = options(
        strategy=AuxiliaryRecoveryScripted,
        max_order_qty=1,
        max_position=1,
        max_orders_per_day=5,
    )
    running = quiet.app.state.strategy_runner.running[inst["id"]]
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: {"phase": "old-position"},
    )

    SCRIPT.append(("buy", 1, "open old auxiliary", OPT))
    tick(quiet)
    SCRIPT.append(("sell", 1, "flatten old auxiliary", OPT))
    tick(quiet)
    wait(quiet, 0.1)
    monkeypatch.setattr(running.strategy, "submission_recovery_state", lambda: None)
    SCRIPT.append(("buy", 1, "reopen without recovery", OPT))
    tick(quiet)
    assert running.positions == {OPT: 1}
    assert running.recoverable_strategy_state is None

    restarted, restarted_inst = options(
        strategy=AuxiliaryRecoveryScripted,
        max_order_qty=1,
        max_position=1,
        max_orders_per_day=5,
    )
    restored = restarted.app.state.strategy_runner.running[restarted_inst["id"]]

    assert restored.position == 0
    assert restored.positions == {OPT: 1}
    assert restored.recoverable_strategy_state is None
    assert restored.strategy.ctx.recoverable_strategy_state is None


def test_client_order_intent_is_durable_before_physical_send(options, monkeypatch):
    """Strategies that opt out leave a restart-stable broker tag before dispatch."""
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    monkeypatch.setattr(running.strategy, "low_latency_order_submission", False)
    broker = runtime(quiet).service.broker
    placements = []

    async def die_in_flight(req):
        placements.append(req.client_order_id)
        # BaseException deliberately bypasses the normal unknown-response catch, approximating
        # a task/process disappearing while the broker request is in flight.
        raise asyncio.CancelledError

    monkeypatch.setattr(broker, "place_order", die_in_flight)

    async def interrupted_request():
        with pytest.raises(asyncio.CancelledError):
            await runner.request(
                running, Side.BUY, 1, "crash-window entry", symbol=OPT,
            )

    run(quiet, interrupted_request)

    recorded = signals(quiet, inst["id"])
    assert len(recorded) == 1
    assert recorded[0]["outcome"] == "blocked"
    assert recorded[0]["order_id"] is None
    assert recorded[0]["timings"]["unknown_client_order_id"] == placements[0]
    assert recorded[0]["timings"]["submission_intent_at"]
    assert next(iter(runner._pending_submissions))[1] == placements[0]

    run(quiet, runner.on_order, ACCOUNT, Order(
        id="cancelled-intent-cleanup",
        client_order_id=placements[0],
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.REJECTED,
        reason="test cleanup rejection",
    ))


def test_default_entry_dispatches_before_intent_persistence_and_owns_fast_fill(
    options, monkeypatch,
):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    recovery_state = {"strategy": "latency-test", "entry": 123.45, "stop": 120.0}
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: recovery_state,
    )

    broker_started = asyncio.Event()
    persistence_started = asyncio.Event()
    release_persistence = asyncio.Event()
    release_broker = asyncio.Event()
    risk_processed = asyncio.Event()
    events = []
    original_persist = runner._persist_submission_intent

    async def observe_recovered_risk(now):
        assert running.position == 1
        assert running.strategy.ctx.recoverable_strategy_state["stop"] == 120.0
        risk_processed.set()

    monkeypatch.setattr(running.strategy, "on_clock", observe_recovered_risk)

    async def delayed_persist(*args, **kwargs):
        events.append("persistence")
        assert broker_started.is_set(), "database work ran before broker dispatch"
        assert kwargs["after_dispatch"] is True
        persistence_started.set()
        await release_persistence.wait()
        await original_persist(*args, **kwargs)

    async def fill_before_rest_ack(req):
        events.append("broker")
        broker_started.set()
        key = (ACCOUNT, req.client_order_id)
        assert key in runner._pending_submissions
        assert running.recoverable_strategy_state is not None
        assert running.recoverable_strategy_state.client_order_id == req.client_order_id
        assert running.recoverable_strategy_state.state["stop"] == 120.0
        filled = Order(
            id="dispatch-first-fast-fill",
            client_order_id=req.client_order_id,
            symbol=OPT,
            side=Side.BUY,
            quantity=1,
            order_type=OrderType.LIMIT,
            limit_price=201.0,
            status=OrderStatus.FILLED,
            filled_quantity=1,
            filled_price=200.0,
        )
        await runner.on_order(ACCOUNT, filled)
        # Match production listener ordering: the strategy owns the fill first, then the ledger
        # records it. Persistence must subtract this exact client-id fill from its later snapshot.
        await runtime(quiet).ledger.on_order(filled)
        assert running.position == 1
        assert running.entry_order_id == filled.id
        assert running.strategy.ctx.recoverable_strategy_state["stop"] == 120.0
        await release_broker.wait()
        # Exercise the real FYERS race where the older REST OPEN follows the socket fill.
        return filled.model_copy(update={
            "status": OrderStatus.OPEN,
            "filled_quantity": 0,
            "filled_price": None,
        })

    monkeypatch.setattr(runner, "_persist_submission_intent", delayed_persist)
    monkeypatch.setattr(broker, "place_order", fill_before_rest_ack)

    async def place():
        task = asyncio.create_task(
            runner.request(
                running, Side.BUY, 1, "latency-first entry", symbol=OPT,
            )
        )
        await asyncio.wait_for(broker_started.wait(), 1)
        await asyncio.wait_for(persistence_started.wait(), 1)
        assert events[:2] == ["broker", "persistence"]
        assert not task.done()
        release_broker.set()
        signal = await asyncio.wait_for(task, 1)
        await asyncio.wait_for(risk_processed.wait(), 1)
        assert not release_persistence.is_set()
        release_persistence.set()
        await runner.drain()
        return signal

    signal = run(quiet, place)

    assert signal.outcome == "placed"
    assert signal.order_id == "dispatch-first-fast-fill"
    assert running.position == 1
    assert not running.pending_order_ids
    assert signal.timings["submission_strategy_state"]["stop"] == 120.0
    assert signal.timings["submission_dispatch_first"] is True
    assert signal.timings["submission_baseline_rebased_after_dispatch"] is True
    assert signal.timings["submission_account_position_before"] == 0
    assert signal.timings["submission_strategy_signed_fills_before"] == 0


def test_low_latency_post_dispatch_persistence_failure_keeps_fill_owned(
    options, monkeypatch,
):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    running.strategy.low_latency_order_submission = True
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: {"strategy": "latency-test", "entry": 123.45, "stop": 120.0},
    )
    placements = []
    attempts = 0
    original_persist = runner._persist_submission_intent

    async def unavailable_database(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary intent database failure")
        await original_persist(*args, **kwargs)

    async def fill(req):
        placements.append(req.client_order_id)
        filled = Order(
            id="dispatch-first-persistence-failure",
            client_order_id=req.client_order_id,
            symbol=OPT,
            side=Side.BUY,
            quantity=1,
            order_type=OrderType.LIMIT,
            limit_price=201.0,
            status=OrderStatus.FILLED,
            filled_quantity=1,
            filled_price=200.0,
        )
        await runner.on_order(ACCOUNT, filled)
        await runtime(quiet).ledger.on_order(filled)
        return filled

    monkeypatch.setattr(runner, "_persist_submission_intent", unavailable_database)
    monkeypatch.setattr(broker, "place_order", fill)

    signal = run(
        quiet,
        runner.request,
        running,
        Side.BUY,
        1,
        "latency-first persistence failure",
        OPT,
    )
    run(quiet, runner.drain)

    assert placements == [signal.timings["unknown_client_order_id"]]
    assert attempts == 2
    assert signal.outcome == "placed"
    assert signal.order_id == "dispatch-first-persistence-failure"
    assert running.position == 1
    assert running.recoverable_strategy_state is not None
    assert running.recoverable_strategy_state.state["stop"] == 120.0
    assert signal.timings["submission_strategy_state"]["stop"] == 120.0
    assert signal.timings["submission_dispatch_first"] is True
    assert not runner._pending_submissions


def test_low_latency_intent_retry_reuses_ambiguously_committed_row(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    running.strategy.low_latency_order_submission = True
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: {"strategy": "latency-test", "entry": 123.45, "stop": 120.0},
    )
    original_persist = runner._persist_submission_intent
    attempts = 0

    async def commit_then_lose_ack(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        await original_persist(*args, **kwargs)
        if attempts == 1:
            # Model an ambiguous COMMIT acknowledgement: the row exists, but the caller does
            # not know that and retries without the assigned in-process identity.
            args[0].id = None
            raise ConnectionError("database COMMIT acknowledgement lost")

    async def fill(req):
        filled = Order(
            id="dispatch-first-ambiguous-commit",
            client_order_id=req.client_order_id,
            symbol=OPT,
            side=Side.BUY,
            quantity=1,
            order_type=OrderType.LIMIT,
            limit_price=201.0,
            status=OrderStatus.FILLED,
            filled_quantity=1,
            filled_price=200.0,
        )
        await runner.on_order(ACCOUNT, filled)
        await runtime(quiet).ledger.on_order(filled)
        return filled

    monkeypatch.setattr(runner, "_persist_submission_intent", commit_then_lose_ack)
    monkeypatch.setattr(broker, "place_order", fill)

    signal = run(
        quiet,
        runner.request,
        running,
        Side.BUY,
        1,
        "ambiguous intent commit",
        OPT,
    )
    run(quiet, runner.drain)

    client_id = signal.timings["unknown_client_order_id"]
    matching = [
        row for row in signals(quiet, inst["id"])
        if row["timings"].get("unknown_client_order_id") == client_id
    ]
    assert attempts == 2
    assert len(matching) == 1
    assert matching[0]["outcome"] == "placed"
    assert matching[0]["order_id"] == "dispatch-first-ambiguous-commit"


def test_low_latency_protective_exit_dispatches_before_persistence(options, monkeypatch):
    quiet, inst = options()
    SCRIPT.append(("buy", None, "seed position", OPT))
    tick(quiet)

    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    running.strategy.low_latency_order_submission = True
    broker_started = asyncio.Event()
    persistence_started = asyncio.Event()
    release_persistence = asyncio.Event()
    original_persist = runner._persist_submission_intent

    async def delayed_persist(*args, **kwargs):
        assert kwargs["after_dispatch"] is True
        assert kwargs["closing"] is True
        assert broker_started.is_set()
        persistence_started.set()
        await release_persistence.wait()
        await original_persist(*args, **kwargs)

    async def fill_exit(req):
        broker_started.set()
        filled = Order(
            id="dispatch-first-protective-exit",
            client_order_id=req.client_order_id,
            symbol=OPT,
            side=Side.SELL,
            quantity=1,
            order_type=OrderType.LIMIT,
            limit_price=198.0,
            status=OrderStatus.FILLED,
            filled_quantity=1,
            filled_price=199.0,
        )
        await runner.on_order(ACCOUNT, filled)
        await runtime(quiet).ledger.on_order(filled)
        return filled

    monkeypatch.setattr(runner, "_persist_submission_intent", delayed_persist)
    monkeypatch.setattr(broker, "place_order", fill_exit)

    async def exit_position():
        task = asyncio.create_task(
            runner.request(
                running, Side.SELL, 1, "protective stop", symbol=OPT,
            )
        )
        await asyncio.wait_for(broker_started.wait(), 1)
        await asyncio.wait_for(persistence_started.wait(), 1)
        signal = await asyncio.wait_for(task, 1)
        assert running.position == 0
        assert not release_persistence.is_set()
        release_persistence.set()
        await runner.drain()
        return signal

    signal = run(quiet, exit_position)

    assert signal.outcome == "placed"
    assert signal.order_id == "dispatch-first-protective-exit"
    assert signal.timings["submission_dispatch_first"] is True
    assert signal.timings["submission_closing"] is True
    assert signal.timings["submission_account_position_before"] == 1
    assert "submission_strategy_state" not in signal.timings


def test_low_latency_same_symbol_baselines_follow_submission_order(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    running.strategy.low_latency_order_submission = True
    first_persistence_started = asyncio.Event()
    release_first_persistence = asyncio.Event()
    persistence_sides = []
    original_persist = runner._persist_submission_intent

    async def ordered_persist(signal, *args, **kwargs):
        persistence_sides.append(signal.side)
        if len(persistence_sides) == 1:
            first_persistence_started.set()
            await release_first_persistence.wait()
        await original_persist(signal, *args, **kwargs)

    order_number = 0
    broker_fills = []

    async def immediate_fill(req):
        nonlocal order_number
        order_number += 1
        filled = Order(
            id=f"ordered-background-fill-{order_number}",
            client_order_id=req.client_order_id,
            symbol=OPT,
            side=req.side,
            quantity=1,
            order_type=OrderType.LIMIT,
            limit_price=201.0 if req.side == Side.BUY else 198.0,
            status=OrderStatus.FILLED,
            filled_quantity=1,
            filled_price=200.0,
        )
        await runner.on_order(ACCOUNT, filled)
        broker_fills.append(filled)
        return filled

    monkeypatch.setattr(runner, "_persist_submission_intent", ordered_persist)
    monkeypatch.setattr(broker, "place_order", immediate_fill)

    async def place_entry_then_exit():
        entry = asyncio.create_task(
            runner.request(running, Side.BUY, 1, "ordered entry", symbol=OPT)
        )
        await asyncio.wait_for(first_persistence_started.wait(), 1)
        entry_signal = await asyncio.wait_for(entry, 1)
        assert running.position == 1

        exit_signal = await asyncio.wait_for(
            runner.request(running, Side.SELL, 1, "ordered exit", symbol=OPT),
            1,
        )
        assert running.position == 0
        await asyncio.sleep(0.05)
        assert persistence_sides == [Side.BUY.value]

        new_risk = await runner.request(
            running, Side.BUY, 1, "new risk before entry ledger proof", symbol=OPT,
        )
        assert new_risk.outcome == "blocked"
        assert "still being reconciled" in (new_risk.message or "")
        assert len(broker_fills) == 2

        release_first_persistence.set()
        for _ in range(100):
            if (ACCOUNT, broker_fills[0].id) in runner._durability_proof_by_order:
                break
            await asyncio.sleep(0.01)
        assert (ACCOUNT, broker_fills[0].id) in runner._durability_proof_by_order

        # StrategyRunner has linked the signal, but the deferred TradeLedger listener has not
        # committed the order/fill yet. The exit was already sent; only its background baseline
        # persistence remains ordered behind this exact ledger proof.
        assert persistence_sides == [Side.BUY.value]
        await runtime(quiet).ledger.on_order(broker_fills[0])
        for _ in range(100):
            if persistence_sides == [Side.BUY.value, Side.SELL.value]:
                break
            await asyncio.sleep(0.01)
        assert persistence_sides == [Side.BUY.value, Side.SELL.value]
        await runtime(quiet).ledger.on_order(broker_fills[1])
        await runner.drain()
        for _ in range(100):
            if not runner._intent_persistence_tails:
                break
            await asyncio.sleep(0.01)
        return entry_signal, exit_signal, new_risk

    entry_signal, exit_signal, new_risk = run(quiet, place_entry_then_exit)

    assert persistence_sides == [Side.BUY.value, Side.SELL.value]
    assert entry_signal.timings["submission_account_position_before"] == 0
    assert entry_signal.timings["submission_strategy_signed_fills_before"] == 0
    assert exit_signal.timings["submission_account_position_before"] == 1
    assert exit_signal.timings["submission_strategy_signed_fills_before"] == 1
    assert new_risk.order_id is None
    assert not runner._intent_persistence_tails
    assert not runner._unbound_submission_ids


def test_low_latency_definite_rejection_releases_durability_tail(options, monkeypatch):
    from app.brokers import OrderError

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    broker = runtime(quiet).service.broker
    original_place = broker.place_order
    attempts = 0

    async def reject_once_after_dispatch(req):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            # Yield once so BrokerService has crossed its dispatch boundary and started the
            # deferred persistence callback before the broker gives a definite refusal.
            await asyncio.sleep(0)
            raise OrderError("definite broker refusal")
        return await original_place(req)

    monkeypatch.setattr(broker, "place_order", reject_once_after_dispatch)

    async def reject_then_place():
        rejected = await runner.request(
            running, Side.BUY, 1, "rejected first attempt", symbol=OPT,
        )
        await runner.drain()
        for _ in range(100):
            if (
                not runner._intent_persistence_tails
                and not runner._unbound_submission_ids
            ):
                break
            await asyncio.sleep(0.01)
        assert not runner._intent_persistence_tails
        assert not runner._unbound_submission_ids

        placed = await runner.request(
            running, Side.BUY, 1, "second attempt", symbol=OPT,
        )
        await runner.drain()
        return rejected, placed

    rejected, placed = run(quiet, reject_then_place)

    assert rejected.outcome == "rejected"
    assert rejected.order_id is None
    assert placed.outcome == "placed"
    assert attempts == 2


def test_cancelled_placement_caller_still_owns_late_shielded_broker_result(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    monkeypatch.setattr(
        running.strategy,
        "submission_recovery_state",
        lambda: {"strategy": "latency-test", "entry": 123.45, "stop": 120.0},
    )
    broker = runtime(quiet).service.broker
    started = asyncio.Event()
    release = asyncio.Event()
    recorded_fill = asyncio.Event()
    placements = []
    publish = runner.accounts.publish

    async def observe_signal(account_id, message):
        await publish(account_id, message)
        signal = message.get("signal", {})
        if signal.get("order_id") == "shielded-fill-after-caller-cancel" and signal.get("outcome") == "placed":
            recorded_fill.set()

    monkeypatch.setattr(runner.accounts, "publish", observe_signal)

    async def delayed_fill(req):
        placements.append(req.client_order_id)
        started.set()
        await release.wait()
        filled = Order(
            id="shielded-fill-after-caller-cancel",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            status=OrderStatus.FILLED,
            filled_quantity=req.quantity,
            filled_price=200.0,
        )
        await runner.on_order(ACCOUNT, filled)
        await runtime(quiet).ledger.on_order(filled)
        return filled

    monkeypatch.setattr(broker, "place_order", delayed_fill)

    async def cancel_caller_not_send():
        caller = asyncio.create_task(runner.request(
            running, Side.BUY, 1, "cancelled caller", symbol=OPT,
        ))
        await started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        pending = next(iter(runner._pending_submissions.values()))
        assert pending.submission_unknown is True
        assert running.unknown_submission_ids == {placements[0]}
        release.set()
        await asyncio.wait_for(recorded_fill.wait(), timeout=5)
        await runner.drain()

    run(quiet, cancel_caller_not_send)

    recorded = signals(quiet, inst["id"])
    assert len(recorded) == 1
    assert recorded[0]["outcome"] == "placed"
    assert recorded[0]["order_id"] == "shielded-fill-after-caller-cancel"
    assert not runner._pending_submissions
    assert not running.unknown_submission_ids
    assert running.position == 1
    assert running.filled == {"shielded-fill-after-caller-cancel": 1}
    assert running.recoverable_strategy_state is not None
    assert running.recoverable_strategy_state.state["stop"] == 120.0
    assert not runner._intent_persistence_by_signal
    assert not runner._durability_by_signal
    assert not runner._submission_persistence_tasks


def test_cancelled_dispatch_first_cutoff_releases_unknown_owner(options, monkeypatch):
    from app.brokers.base import Depth
    from app.core import broker_service as broker_service_module
    from app.strategies.base import OptionEntryLimits

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    service = runtime(quiet).service
    broker = service.broker
    rate_waiting = asyncio.Event()
    release_rate = asyncio.Event()
    broker_calls = []
    submit_before = datetime.now(timezone.utc) + timedelta(minutes=1)

    async def delayed_capacity(*, priority=False):
        rate_waiting.set()
        await release_rate.wait()

    async def must_not_reach_broker(req):
        broker_calls.append(req)
        raise AssertionError("expired cancelled request reached broker")

    async def fresh_depth(symbol, *, stream_max_age=None):
        return Depth(bid=199.0, ask=200.0, source="test", age_ms=0.0)

    monkeypatch.setattr(service._orders_limit, "acquire", delayed_capacity)
    monkeypatch.setattr(broker, "get_depth", fresh_depth)
    monkeypatch.setattr(broker, "place_order", must_not_reach_broker)

    async def cancel_before_cutoff():
        caller = asyncio.create_task(runner.request(
            running,
            Side.BUY,
            1,
            "cancelled while rate-limited",
            symbol=OPT,
            option_entry_limits=OptionEntryLimits(
                max_quote_age_ms=1000,
                max_spread_pct=100,
                submit_before=submit_before,
            ),
        ))
        await asyncio.wait_for(rate_waiting.wait(), 1)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert running.unknown_submission_ids
        assert runner._pending_submissions

        monkeypatch.setattr(
            broker_service_module,
            "utcnow",
            lambda: submit_before + timedelta(seconds=1),
        )
        release_rate.set()
        for _ in range(100):
            if (
                not running.unknown_submission_ids
                and not runner._pending_submissions
                and not runner._unbound_submission_ids
                and not runner._intent_persistence_tails
            ):
                break
            await asyncio.sleep(0.01)

    run(quiet, cancel_before_cutoff)

    assert broker_calls == []
    assert not running.unknown_submission_ids
    assert not runner._pending_submissions
    assert not runner._unbound_submission_ids
    assert not runner._intent_persistence_tails


def test_cancelled_dispatch_first_definite_rejection_is_finalized(options, monkeypatch):
    from app.brokers import OrderError

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    broker = runtime(quiet).service.broker
    original_place = broker.place_order
    broker_started = asyncio.Event()
    release_broker = asyncio.Event()
    attempts = 0

    async def reject_cancelled_once(req):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            broker_started.set()
            await release_broker.wait()
            raise OrderError("definite rejection after caller cancellation")
        return await original_place(req)

    monkeypatch.setattr(broker, "place_order", reject_cancelled_once)

    async def cancel_then_retry():
        caller = asyncio.create_task(runner.request(
            running, Side.BUY, 1, "cancelled rejected entry", symbol=OPT,
        ))
        await asyncio.wait_for(broker_started.wait(), 1)
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        pending = next(iter(runner._pending_submissions.values()))
        rejected_signal = pending.signal
        assert pending.intent_persistence_task is not None
        assert pending.submission_unknown is True

        release_broker.set()
        for _ in range(100):
            if (
                rejected_signal.outcome == "rejected"
                and not runner._pending_submissions
                and not runner._unbound_submission_ids
                and not runner._intent_persistence_tails
            ):
                break
            await asyncio.sleep(0.01)
        assert rejected_signal.outcome == "rejected"
        assert rejected_signal.order_id is None
        assert not running.unknown_submission_ids
        assert not runner._pending_submissions
        assert not runner._unbound_submission_ids
        assert not runner._intent_persistence_tails

        placed = await runner.request(
            running, Side.BUY, 1, "retry after definite rejection", symbol=OPT,
        )
        await runner.drain()
        return rejected_signal, placed

    rejected, placed = run(quiet, cancel_then_retry)

    assert rejected.outcome == "rejected"
    assert placed.outcome == "placed"
    assert attempts == 2


def test_cancelled_socket_open_then_retained_rest_fill_applies_newer_state(
    options, monkeypatch,
):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    broker = runtime(quiet).service.broker
    open_seen = asyncio.Event()
    release_fill = asyncio.Event()
    order_id = "cancelled-open-then-rest-fill"

    async def open_then_return_fill(req):
        opened = Order(
            id=order_id,
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            status=OrderStatus.OPEN,
            filled_quantity=0,
        )
        await runner.on_order(ACCOUNT, opened)
        await runtime(quiet).ledger.on_order(opened)
        open_seen.set()
        await release_fill.wait()
        filled = opened.model_copy(update={
            "status": OrderStatus.FILLED,
            "filled_quantity": req.quantity,
            "filled_price": 200.0,
        })
        # Model a broker REST result that made the durable listener but whose newer fill socket
        # callback did not reach StrategyRunner. The retained-result handoff must apply it.
        await runtime(quiet).ledger.on_order(filled)
        return filled

    monkeypatch.setattr(broker, "place_order", open_then_return_fill)

    async def cancel_between_open_and_fill():
        caller = asyncio.create_task(runner.request(
            running, Side.BUY, 1, "cancel between OPEN and REST fill", symbol=OPT,
        ))
        await asyncio.wait_for(open_seen.wait(), 1)
        pending = next(iter(runner._pending_submissions.values()))
        retained_signal = pending.signal
        assert pending.latest_order is not None
        assert pending.latest_order.status == OrderStatus.OPEN

        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert not runner._pending_submissions
        assert running.position == 0
        assert order_id in running.pending_order_ids

        release_fill.set()
        for _ in range(100):
            if (
                running.position == 1
                and order_id not in running.pending_order_ids
                and not runner._intent_persistence_tails
            ):
                break
            await asyncio.sleep(0.01)
        return retained_signal

    signal = run(quiet, cancel_between_open_and_fill)

    assert signal.outcome == "placed"
    assert signal.order_id == order_id
    assert running.position == 1
    assert running.positions == {OPT: 1}
    assert running.filled == {order_id: 1}
    assert order_id not in running.pending_order_ids
    assert not runner._pending_submissions
    assert not running.unknown_submission_ids


def test_manual_stop_cannot_restart_while_submission_is_unknown(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    broker = runtime(quiet).service.broker
    placements = []

    async def lose_reply_before_socket(req):
        placements.append(req.client_order_id)
        raise ConnectionError("REST reply lost before the first socket update")

    monkeypatch.setattr(broker, "place_order", lose_reply_before_socket)
    SCRIPT.append(("buy", None, "unknown entry", OPT))
    tick(quiet)

    client_order_id = placements[0]
    assert running.unknown_submission_ids == {client_order_id}
    assert next(iter(runner._pending_submissions.values())).instance is running

    stopped = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200
    assert stopped.json()["status"] == "stopped"
    assert inst["id"] not in runner.running
    assert next(iter(runner._pending_submissions.values())).instance is running

    restarted = quiet.post(f"/api/strategies/{inst['id']}/start", headers=AUTH)
    assert restarted.status_code == 409
    assert "still being reconciled" in restarted.json()["detail"]
    assert placements == [client_order_id]

    run(quiet, runner.on_order, ACCOUNT, Order(
        id="manual-stop-unknown-cleanup",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.REJECTED,
        reason="test cleanup rejection",
    ))


def test_stopped_unknown_fill_is_recovered_and_contained_without_resuming_strategy(
        options, monkeypatch):
    from app.core import db
    from app.orders.schemas import Position

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    broker = service.broker
    placements = []

    async def lose_reply(req):
        placements.append(req.client_order_id)
        raise ConnectionError("placement acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_reply)
    SCRIPT.append(("buy", None, "unknown entry before stop", OPT))
    tick(quiet)
    client_order_id = placements[0]
    stopped = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200

    # Approximate a process restart: in-memory ownership is gone, while broker/orderbook truth
    # shows that the stopped strategy's unknown entry actually filled.
    runner._pending_submissions.clear()
    running.unknown_submission_ids.clear()
    filled = Order(
        id="stopped-unknown-recovered-fill",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=200.0,
    )
    broker.orders[filled.id] = filled
    broker.positions[OPT] = Position(symbol=OPT, quantity=1, avg_price=200.0)
    run(quiet, service.resync)

    monkeypatch.setattr(broker, "place_order", type(broker).place_order.__get__(broker))

    async def record_unsent_containment():
        async with db.session() as session, session.begin():
            session.add(StrategySignal(
                instance_id=inst["id"], symbol=OPT, side=Side.SELL.value, quantity=1,
                outcome="blocked", reason="Contain entry fill received after strategy stop",
                timings={"containment_for_client_order_id": client_order_id,
                         "containment_for_order_id": filled.id},
            ))

    run(quiet, record_unsent_containment)
    run(quiet, runner._recover_stopped_unknown_submissions)

    recorded = signals(quiet, inst["id"])
    original = next(signal for signal in recorded if signal["reason"] == "unknown entry before stop")
    containment = next(
        signal for signal in recorded
        if signal["reason"] == "Contain stopped entry fill recovered after restart"
    )
    assert original["outcome"] == "placed"
    assert original["order_id"] == filled.id
    assert containment["outcome"] == "placed"
    assert containment["side"] == "SELL" and containment["quantity"] == 1
    assert OPT not in broker.positions
    assert inst["id"] not in runner.running


def test_stopped_recovery_reprices_open_containment_and_replaces_partial_terminal_residual(
        options, monkeypatch):
    from app.orders.schemas import Position

    quiet, inst = options(max_position=2, max_order_qty=2)
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    broker = service.broker
    original_place = broker.place_order
    requests = []

    async def lose_entry_ack(req):
        requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_entry_ack)
    SCRIPT.append(("buy", 2, "unknown two-lot entry", OPT))
    tick(quiet)
    client_order_id = requests[0].client_order_id
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    runner._pending_submissions.clear()
    running.unknown_submission_ids.clear()

    entry = Order(
        id="recovered-two-lot-entry",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=2,
        filled_price=200.0,
    )
    broker.orders[entry.id] = entry
    broker.positions[OPT] = Position(symbol=OPT, quantity=2, avg_price=200.0)
    run(quiet, service.resync)
    monkeypatch.setattr(broker, "place_order", original_place)

    # First recovery close is deliberately non-marketable and must remain durable/managed rather
    # than being treated as complete merely because the broker accepted it OPEN.
    BOOK["bid"] = 260.0
    run(quiet, runner._recover_stopped_unknown_submissions)
    first_pass = signals(quiet, inst["id"])
    parent = next(signal for signal in first_pass if signal["reason"] == "unknown two-lot entry")
    children = [
        signal for signal in first_pass
        if signal["reason"] == "Contain stopped entry fill recovered after restart"
    ]
    assert parent["outcome"] == "blocked"
    assert len(children) == 1 and children[0]["outcome"] == "blocked"
    first_close = broker.orders[children[0]["order_id"]]
    assert first_close.status == OrderStatus.OPEN
    assert (ACCOUNT, OPT) in runner._recovery_submission_symbols
    assert "Stopped-order recovery owns" in runner._check(
        running, Side.SELL, 1, OPT, force_closing=True,
    )
    BOOK["bid"] = 250.0
    wait(quiet, 0.08)
    assert (first_close.limit_price, first_close.status) == (247.5, OrderStatus.OPEN)

    # It then terminates after filling only one. Recovery must send exactly the residual one,
    # never mark the parent safe and never duplicate the original two-lot close.
    first_close.status = OrderStatus.CANCELLED
    first_close.filled_quantity = 1
    first_close.filled_price = 200.0
    broker.positions[OPT].quantity = 1
    BOOK["bid"] = 200.0

    async def settle_recovery():
        # Explicitly replay the fake broker book change through the durable order ledger.
        # The original socket event is intentionally absent in this test.
        await service.resync(recovery_priority=True)
        async with asyncio.timeout(8):
            while (ACCOUNT, OPT) in runner._recovery_submission_symbols or runner._recovery_chase_by_order:
                await asyncio.sleep(0.02)

    run(quiet, settle_recovery)

    final = signals(quiet, inst["id"])
    parent = next(signal for signal in final if signal["reason"] == "unknown two-lot entry")
    children = [
        signal for signal in final
        if signal["reason"] == "Contain stopped entry fill recovered after restart"
    ]
    assert parent["outcome"] == "placed"
    assert len(children) == 2
    assert sorted((child["quantity"], child["outcome"]) for child in children) == [
        (1, "placed"), (2, "rejected"),
    ]
    assert OPT not in broker.positions
    assert not runner._recovery_chase_by_order
    assert (ACCOUNT, OPT) not in runner._recovery_submission_symbols

    async def check_completed_lineage():
        await broker._drain_order_updates()
        get_orders = AsyncMock(wraps=broker.get_orders)
        with monkeypatch.context() as replay:
            replay.setattr(broker, "get_orders", get_orders)
            await runner._recover_stopped_unknown_submissions()
            get_orders.assert_not_awaited()
            assert (ACCOUNT, OPT) not in runner._recovery_submission_symbols

            # A newer cached fill on a terminal child invalidates the historical proof.
            replay.setitem(runner._recent_orders, (ACCOUNT, first_close.id),
                           first_close.model_copy(update={"filled_quantity": 2}))
            await runner._recover_stopped_unknown_submissions()
            get_orders.assert_awaited()

    run(quiet, check_completed_lineage)


@pytest.mark.parametrize(("side", "origin", "filled", "expected"), [
    (Side.SELL, 130, 65, 0),
    (Side.SELL, 130, 130, 0),
    (Side.SELL, 130, 195, 65),
    (Side.SELL, 130, 260, 130),
    (Side.BUY, -130, 195, 65),
])
def test_stopped_reversal_recovery_only_contains_the_new_side(side, origin, filled, expected):
    signal = StrategySignal(symbol=OPT, timings={
        SUBMISSION_STRATEGY_STATE: {"signal_option": OPT, "option_reversal_from": origin},
    })
    baseline = origin + 20  # Other account exposure is outside this strategy.
    actual = baseline + (filled if side == Side.BUY else -filled)
    assert _stopped_entry_residual(signal, side, actual, baseline, filled) == expected
    assert _stopped_entry_residual(signal, side, 20, baseline, filled) == 0
    additional_account_trade = -1000 if side == Side.SELL else 1000
    assert _stopped_entry_residual(signal, side, actual + additional_account_trade, baseline, filled) == expected
    assert _stopped_entry_residual(signal, side, actual, baseline, 10, total_filled=filled) == min(10, expected)


def test_stopped_recovery_does_not_overclose_durable_presubmit_baseline(
        options, monkeypatch):
    quiet, inst = options(max_position=3, max_order_qty=3)
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    monkeypatch.setattr(running.strategy, "low_latency_order_submission", False)
    service = runtime(quiet).service
    broker = service.broker
    original_place = broker.place_order
    requests = []

    SCRIPT.append(("buy", 2, "durable baseline long", OPT))
    tick(quiet)
    assert broker.positions[OPT].quantity == 2

    async def lose_entry_ack(req):
        requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_entry_ack)
    SCRIPT.append(("buy", 1, "unknown add after baseline", OPT))
    tick(quiet)
    unknown_signal = signals(quiet, inst["id"])[0]
    assert unknown_signal["timings"]["submission_account_position_before"] == 2
    assert unknown_signal["timings"]["submission_strategy_signed_fills_before"] == 2
    client_order_id = requests[0].client_order_id
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    runner._pending_submissions.clear()
    running.unknown_submission_ids.clear()

    # The unknown BUY filled, but a manual/broker SELL already removed exactly that extra unit
    # while the process was down. Broker net is back at the durable baseline, so auto-recovery
    # must not sell another unit and reduce the original long.
    filled = Order(
        id="unknown-add-manually-squared-off",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=200.0,
    )
    broker.orders[filled.id] = filled
    broker.positions[OPT].quantity = 2
    run(quiet, service.resync)
    monkeypatch.setattr(broker, "place_order", original_place)
    before = len(broker.orders)
    run(quiet, runner._recover_stopped_unknown_submissions)

    assert len(broker.orders) == before
    assert broker.positions[OPT].quantity == 2
    recovered = next(
        signal for signal in signals(quiet, inst["id"])
        if signal["reason"] == "unknown add after baseline"
    )
    assert recovered["outcome"] == "placed"
    assert not any(
        signal["reason"] == "Contain stopped entry fill recovered after restart"
        for signal in signals(quiet, inst["id"])
    )


def test_stopped_recovery_passes_are_serialized(options, monkeypatch):
    quiet, _ = options()
    runner = quiet.app.state.strategy_runner
    active = 0
    maximum = 0
    calls = 0

    async def held_recovery():
        nonlocal active, maximum, calls
        calls += 1
        active += 1
        maximum = max(maximum, active)
        await asyncio.sleep(0.03)
        active -= 1

    monkeypatch.setattr(runner, "_recover_stopped_unknown_submissions_locked", held_recovery)

    async def concurrent_passes():
        await asyncio.gather(
            runner._recover_stopped_unknown_submissions(),
            runner._recover_stopped_unknown_submissions(),
        )

    run(quiet, concurrent_passes)
    assert calls == 2
    assert maximum == 1


def test_stopped_recovery_retries_transient_broker_uncertainty(options, monkeypatch):
    quiet, _ = options()
    runner = quiet.app.state.strategy_runner
    calls = 0
    retried = asyncio.Event()

    async def transient_then_clear():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary recovery database failure")
        if calls == 2:
            retried.set()

    monkeypatch.setattr(
        runner, "_recover_stopped_unknown_submissions_locked", transient_then_clear,
    )
    runner._recovery_submission_symbols.add((ACCOUNT, OPT))

    async def recover_and_wait():
        with pytest.raises(RuntimeError, match="temporary recovery"):
            await runner._recover_stopped_unknown_submissions()
        assert (ACCOUNT, OPT) in runner._recovery_submission_symbols
        await asyncio.wait_for(retried.wait(), timeout=1)
        task = runner._stopped_recovery_retry_task
        if task is not None:
            await task

    run(quiet, recover_and_wait)
    assert calls == 2
    assert runner._stopped_recovery_retry_task is None
    assert (ACCOUNT, OPT) not in runner._recovery_submission_symbols


@pytest.mark.parametrize("side", ("CE", "PE"))
def test_stopped_opening_sell_keeps_its_peer_free_to_exit(deploy, side):
    from app.core import db
    from app.strategies.opening_option_pairs import BROKER_STOP_REASON, LEG_KEYS, TP50_LEG_KEYS

    first_key, second_key = LEG_KEYS[side], TP50_LEG_KEYS[side]
    symbol = OPT[:-2] + side
    quiet = deploy(dep(first_key, symbol=symbol), dep(second_key, symbol=symbol))
    runner = quiet.app.state.strategy_runner
    broker = runtime(quiet).service.broker
    broker.prices[symbol] = 200
    first_id, second_id = (by_key(quiet, key)["id"] for key in (first_key, second_key))

    async def exercise():
        await runner.start(first_id)
        await runner.start(second_id)
        first, second = runner.running[first_id], runner.running[second_id]
        stops = []
        for owner in (first, second):
            owner.config.auto_armed = True
            buy = await runner.request(owner, Side.BUY, 1, "Entry", product=Product.DELIVERY)
            assert buy.outcome == "placed", buy.message
            assert owner.position == 1
            stop = await runner.request(
                owner, Side.SELL, 1, BROKER_STOP_REASON, product=Product.DELIVERY,
                broker_stop=(199, 190), reduce_only=True,
            )
            assert stop.outcome == "placed" and broker.orders[stop.order_id].status == OrderStatus.OPEN
            stops.append(stop)
            await broker._drain_order_updates()
            await runner.drain()

        stopped_stop, live_stop = stops
        intraday = await broker.place_order(PlaceOrder(
            action="place_order", symbol=symbol, side=Side.BUY, quantity=1,
            order_type=OrderType.LIMIT, limit_price=180, product=Product.INTRADAY,
        ))
        # This same-strike INTRADAY order belongs to another strategy in the runner.
        runner._order_symbols[(ACCOUNT, intraday.id)] = symbol
        peer_entry = await broker.place_order(PlaceOrder(
            action="place_order", symbol=symbol, side=Side.BUY, quantity=2,
            order_type=OrderType.LIMIT, limit_price=180, product=Product.DELIVERY,
            client_order_id="peerentry",
        ))
        peer_entry.filled_quantity, peer_entry.filled_price = 1, 180
        broker.positions[symbol].quantity += 1
        entry_key = (ACCOUNT, peer_entry.id)
        runner._order_owner[entry_key] = second.id
        runner._order_instances[entry_key] = second
        runner._order_symbols[entry_key] = symbol
        runner._order_closing[entry_key] = False
        second.pending_order_ids.add(peer_entry.id)
        await broker._emit_order(peer_entry)
        async with db.session() as session, session.begin():
            session.add(StrategySignal(
                instance_id=second.id, order_id=peer_entry.id, symbol=symbol, side=Side.BUY.value,
                quantity=2, outcome="placed", timings={"submission_closing": False,
                                                     "unknown_client_order_id": peer_entry.client_order_id},
            ))
        assert second.position == 2
        await runner.stop(first.id)
        await runner._recover_stopped_unknown_submissions()

        assert (ACCOUNT, symbol) not in runner._recovery_submission_symbols
        assert not runner._stopped_recovery_retry_needed
        async with db.session() as session:
            stored = await session.get(StrategySignal, stopped_stop.id)
            assert stored.outcome == "placed" and stored.timings.get("stopped_opening_exit_monitor")

        extra_stop = await runner.request(
            second, Side.SELL, 1, BROKER_STOP_REASON, product=Product.DELIVERY,
            broker_stop=(179, 170), reduce_only=True, opening_protection=True,
        )
        assert extra_stop.outcome == "placed", extra_stop.message
        assert broker.orders[extra_stop.order_id].status == OrderStatus.OPEN
        await broker.cancel_order(peer_entry.id)
        assert await runner._cancel_unfilled(second, extra_stop.order_id, "50-point target")
        assert await runner._cancel_unfilled(second, live_stop.order_id, "50-point target")
        close = await runner.request(
            second, Side.SELL, 2, "50-point target", product=Product.DELIVERY, reduce_only=True,
        )
        assert close.outcome == "placed" and second.position == 0
        assert broker.orders[stopped_stop.order_id].status == OrderStatus.OPEN
        assert broker.orders[live_stop.order_id].status == OrderStatus.CANCELLED
        assert broker.orders[intraday.id].status == OrderStatus.OPEN

        broker.prices[symbol] = 195
        await broker._match_limit_orders()
        assert broker.orders[stopped_stop.order_id].status == OrderStatus.FILLED
        await broker._drain_order_updates()
        await runner.drain()
        await runner._recover_stopped_unknown_submissions()
        async with db.session() as session:
            stored = await session.get(StrategySignal, stopped_stop.id)
            assert stored.outcome == "placed" and not stored.timings.get("stopped_opening_exit_monitor")

    run(quiet, exercise)


def test_stopped_opening_retries_unsent_containment_while_peer_stop_remains(deploy):
    from app.core import db
    from app.strategies.opening_option_pairs import BROKER_STOP_REASON, LEG_KEYS, TP50_LEG_KEYS

    first_key, second_key = LEG_KEYS["CE"], TP50_LEG_KEYS["CE"]
    quiet = deploy(dep(first_key, symbol=OPT), dep(second_key, symbol=OPT))
    runner = quiet.app.state.strategy_runner
    broker = runtime(quiet).service.broker
    broker.prices[OPT] = 200
    first_id, second_id = (by_key(quiet, key)["id"] for key in (first_key, second_key))

    async def exercise():
        await runner.start(first_id)
        await runner.start(second_id)
        stopped, live = runner.running[first_id], runner.running[second_id]
        stopped.config.auto_armed = live.config.auto_armed = True
        assert (await runner.request(live, Side.BUY, 1, "Peer entry", product=Product.DELIVERY)).outcome == "placed"
        stop = await runner.request(live, Side.SELL, 1, BROKER_STOP_REASON, product=Product.DELIVERY,
                                    broker_stop=(199, 190), reduce_only=True)
        assert stop.outcome == "placed"
        await broker._drain_order_updates()
        await runner.drain()
        entry = await runner.request(stopped, Side.BUY, 1, "Stopped fill", product=Product.DELIVERY)
        assert entry.outcome == "placed", entry.message
        assert broker.positions[OPT].quantity == 2
        await broker._drain_order_updates()
        await runner.drain()
        await runner.stop(first_id)
        tag = broker.orders[entry.order_id].client_order_id
        async with db.session() as session, session.begin():
            session.add(StrategySignal(
                instance_id=first_id, symbol=OPT, side=Side.SELL.value, quantity=1,
                outcome="blocked", reason="Contain entry fill received after strategy stop",
                timings={"containment_for_client_order_id": tag, "containment_for_order_id": entry.order_id},
            ))

        await runner._recover_stopped_unknown_submissions()
        assert broker.positions[OPT].quantity == 1
        assert live.position == 1
        assert broker.orders[stop.order_id].status == OrderStatus.OPEN
        assert (ACCOUNT, OPT) not in runner._recovery_submission_symbols
        async with db.session() as session:
            containment = await session.scalar(select(StrategySignal).where(
                StrategySignal.instance_id == first_id,
                StrategySignal.reason == "Contain stopped entry fill recovered after restart",
            ))
        assert containment.outcome == "placed" and broker.orders[containment.order_id].status == OrderStatus.FILLED
        await broker.cancel_order(stop.order_id)

    run(quiet, exercise)


def test_stopped_recovery_releases_resolved_symbol_while_another_retries(options):
    from app.core import db

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner

    async def recover_two_symbols():
        await runner.stop(inst["id"])
        async with db.session() as session, session.begin():
            session.add(StrategySignal(
                instance_id=inst["id"], symbol=OPT, side=Side.BUY.value, quantity=1,
                outcome="blocked", timings={"unknown_client_order_id": "unknown1"},
            ))
        runner._recovery_submission_symbols.update({(ACCOUNT, OPT), (ACCOUNT, SYM)})
        await runner._recover_stopped_unknown_submissions()
        assert runner._stopped_recovery_retry_needed
        assert runner._recovery_submission_symbols == {(ACCOUNT, OPT)}
        async with db.session() as session, session.begin():
            pending = await session.scalar(select(StrategySignal).where(StrategySignal.instance_id == inst["id"]))
            pending.outcome = "rejected"
        await runner._recover_stopped_unknown_submissions()
        assert not runner._recovery_submission_symbols

    run(quiet, recover_two_symbols)


@pytest.mark.parametrize("other_product", (Product.INTRADAY, None))
def test_stopped_opening_recovery_rejects_mixed_position_products(options, monkeypatch, other_product):
    from app.strategies.opening_option_pairs import LEG_KEYS

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    broker = runtime(quiet).service.broker
    config = runner.running[inst["id"]].config
    monkeypatch.setattr(config, "deployment_key", LEG_KEYS["CE"])
    order = Order(symbol=OPT, side=Side.SELL, quantity=1, order_type=OrderType.LIMIT,
                  limit_price=199, product=Product.DELIVERY)
    margin = Position(symbol=OPT, quantity=1, avg_price=200, product=Product.DELIVERY)
    other = Position(symbol=OPT, quantity=3, avg_price=200, product=other_product)
    monkeypatch.setattr(broker, "get_positions", AsyncMock(return_value=[other, margin]))
    with pytest.raises(StrategyError, match="cannot verify a single MARGIN position"):
        run(quiet, runner._stopped_recovery_position_quantity, broker, config, order)
    monkeypatch.setattr(broker, "get_positions", AsyncMock(return_value=[margin]))
    assert run(quiet, runner._stopped_recovery_position_quantity, broker, config, order) == 1


def test_multiple_ambiguous_same_symbol_roots_fail_closed_for_manual_reconciliation(
        options, monkeypatch):
    from app.core import db
    from app.orders.schemas import Position
    from app.strategies.models import StrategySignal

    quiet, inst = options(max_position=2, max_order_qty=2)
    runner = quiet.app.state.strategy_runner
    service = runtime(quiet).service
    broker = service.broker
    requests = []

    async def lose_ack(req):
        requests.append(req)
        raise ConnectionError("first acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_ack)
    SCRIPT.append(("buy", 1, "first ambiguous root", OPT))
    tick(quiet)
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    runner._pending_submissions.clear()

    first = Order(
        id="first-ambiguous-open-entry",
        client_order_id=requests[0].client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.OPEN,
    )
    second = Order(
        id="second-ambiguous-partial-entry",
        client_order_id="second-ambiguous-client-id",
        symbol=OPT,
        side=Side.BUY,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.OPEN,
        filled_quantity=1,
        filled_price=200.0,
    )
    broker.orders[first.id] = first
    broker.orders[second.id] = second
    broker.positions[OPT] = Position(symbol=OPT, quantity=1, avg_price=200.0)
    # Make both accepted orders durable. The second signal deliberately remains ``placed`` so
    # multi-root detection must include fresh DB-open rows, not only blocked acknowledgements.
    run(quiet, service.resync)

    async def add_second_root():
        async with db.session() as session, session.begin():
            session.add(StrategySignal(
                instance_id=inst["id"],
                symbol=OPT,
                side=Side.BUY.value,
                quantity=1,
                reason="second ambiguous root",
                outcome="placed",
                order_id=second.id,
                message="broker accepted",
                timings={
                    "unknown_client_order_id": "second-ambiguous-client-id",
                    "submission_closing": False,
                    "submission_account_position_before": 0,
                    "submission_strategy_signed_fills_before": 0,
                },
            ))

    run(quiet, add_second_root)
    run(quiet, runner._recover_stopped_unknown_submissions)

    ambiguous = [
        signal for signal in signals(quiet, inst["id"])
        if signal["reason"] in {"first ambiguous root", "second ambiguous root"}
    ]
    assert len(ambiguous) == 2
    assert all(signal["timings"]["recovery_manual_required"] for signal in ambiguous)
    assert all("manual reconciliation" in signal["message"] for signal in ambiguous)
    assert {order.status for order in broker.orders.values()} == {OrderStatus.CANCELLED}
    assert all(order.side == Side.BUY for order in broker.orders.values())
    assert broker.positions[OPT].quantity == 1
    assert not any(
        "Contain" in signal["reason"] for signal in signals(quiet, inst["id"])
    )
    assert (ACCOUNT, OPT) in runner._manual_reconciliation_symbols


def test_recovery_claim_suppresses_late_live_containment_after_child_is_open(
        options, monkeypatch):
    from app.orders.schemas import Position

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    broker = service.broker
    original_place = broker.place_order
    requests = []

    async def lose_entry_ack(req):
        requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_entry_ack)
    SCRIPT.append(("buy", 1, "recovery-first late socket entry", OPT))
    tick(quiet)
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)

    entry = Order(
        id="recovery-first-entry",
        client_order_id=requests[0].client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=200.0,
    )
    # Expose broker truth to restart recovery without emitting the delayed original socket event.
    broker.orders[entry.id] = entry
    broker.positions[OPT] = Position(symbol=OPT, quantity=1, avg_price=200.0)
    monkeypatch.setattr(broker, "place_order", original_place)
    BOOK["bid"] = 260.0  # keep the recovery SELL child open
    run(quiet, runner._recover_stopped_unknown_submissions)

    recovery_children = [
        order for order in broker.orders.values()
        if order.side == Side.SELL and order.id != entry.id
    ]
    assert len(recovery_children) == 1
    assert recovery_children[0].status == OrderStatus.OPEN

    # The original terminal event now reaches the retained instance. The recovery lineage claim
    # must suppress the ordinary live containment path rather than submit a second SELL.
    run(quiet, runner.on_order, ACCOUNT, entry)
    wait(quiet, 0.05)

    assert len([
        order for order in broker.orders.values()
        if order.side == Side.SELL and order.id != entry.id
    ]) == 1
    assert not any(
        signal["reason"] == "Contain entry fill received after strategy stop"
        for signal in signals(quiet, inst["id"])
    )
    assert (ACCOUNT, entry.id) in runner._containment_claims
    assert runner._containment_claims[(ACCOUNT, entry.id)] == "recovery"
    assert running.position == 1


def test_zero_residual_recovery_claim_suppresses_delayed_original_fill_socket(
        options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    service = runtime(quiet).service
    broker = service.broker
    original_place = broker.place_order
    requests = []

    async def lose_entry_ack(req):
        requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_entry_ack)
    SCRIPT.append(("buy", 1, "manually squared before late socket", OPT))
    tick(quiet)
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)

    entry = Order(
        id="zero-residual-late-socket-entry",
        client_order_id=requests[0].client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=200.0,
    )
    broker.orders[entry.id] = entry
    # Broker position is already back at the durable zero baseline (manual square-off).
    broker.positions.pop(OPT, None)
    monkeypatch.setattr(broker, "place_order", original_place)

    run(quiet, runner._recover_stopped_unknown_submissions)
    assert list(broker.orders) == [entry.id]
    assert runner._containment_claims[(ACCOUNT, entry.id)] == "recovery"

    run(quiet, runner.on_order, ACCOUNT, entry)
    wait(quiet, 0.05)

    assert list(broker.orders) == [entry.id]
    assert not any(
        signal["reason"] == "Contain entry fill received after strategy stop"
        for signal in signals(quiet, inst["id"])
    )
    assert not runner._containment_tasks


def test_live_first_late_socket_does_not_reverse_manual_square_off(options, monkeypatch):
    from app.orders.schemas import Position

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    broker = runtime(quiet).service.broker
    original_place = broker.place_order
    requests = []

    async def lose_entry_ack(req):
        requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_entry_ack)
    SCRIPT.append(("buy", 1, "live first after manual square off", OPT))
    tick(quiet)
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    monkeypatch.setattr(broker, "place_order", original_place)

    entry = Order(
        id="live-first-manually-squared-entry",
        client_order_id=requests[0].client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=200.0,
    )
    broker.orders[entry.id] = entry
    broker.positions.pop(OPT, None)  # manual SELL already restored the durable zero baseline
    position_reads = 0

    async def stale_exposure_then_manual_flat():
        nonlocal position_reads
        position_reads += 1
        if position_reads == 1:
            return [Position(symbol=OPT, quantity=1, avg_price=200.0)]
        return []

    monkeypatch.setattr(broker, "get_positions", stale_exposure_then_manual_flat)
    run(quiet, runner.on_order, ACCOUNT, entry)
    for _ in range(40):
        if not runner._containment_tasks:
            break
        wait(quiet, 0.1)

    assert list(broker.orders) == [entry.id]
    assert not any(
        signal["reason"] == "Contain entry fill received after strategy stop"
        for signal in signals(quiet, inst["id"])
    )
    assert not runner._containment_tasks
    assert runner._containment_claims[(ACCOUNT, entry.id)] == "live"


def test_stopped_known_open_entry_is_cancelled_after_restart_recovery(
        options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    broker = runtime(quiet).service.broker

    async def leave_entry_open(req):
        order = Order(
            id="known-open-entry-after-stop",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            product=req.product,
            status=OrderStatus.OPEN,
        )
        broker.orders[order.id] = order
        await broker._emit_order(order)
        return order

    monkeypatch.setattr(broker, "place_order", leave_entry_open)
    monkeypatch.setattr(runner, "_start_chase", lambda *args, **kwargs: None)
    runner.start_execution_trace(runner.running[inst["id"]])
    SCRIPT.append(("buy", 1, "known open before stop", OPT))
    tick(quiet)
    [placed] = signals(quiet, inst["id"])
    assert placed["outcome"] == "placed"
    assert broker.orders[placed["order_id"]].status == OrderStatus.OPEN
    runner._order_symbols.clear()
    run(quiet, runner._preload_resuming_open_orders)
    assert runner._order_symbols[(ACCOUNT, placed["order_id"])] == OPT

    response = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert response.status_code == 200
    before = len(broker.orders)
    run(quiet, runner._recover_stopped_unknown_submissions)

    assert broker.orders[placed["order_id"]].status == OrderStatus.CANCELLED
    assert len(broker.orders) == before
    recovered = next(
        signal for signal in signals(quiet, inst["id"])
        if signal["id"] == placed["id"]
    )
    assert recovered["outcome"] == "placed"
    assert not runner._recovery_chase_by_order


def test_quiesce_finishes_recovered_stopped_entry_cancellation(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    service = runtime(quiet).service
    broker = service.broker

    async def leave_entry_open(req):
        order = Order(
            id="recovered-open-entry-at-shutdown",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            product=req.product,
            status=OrderStatus.OPEN,
        )
        broker.orders[order.id] = order
        await broker._emit_order(order)
        return order

    monkeypatch.setattr(broker, "place_order", leave_entry_open)
    monkeypatch.setattr(runner, "_start_chase", lambda *args, **kwargs: None)
    SCRIPT.append(("buy", 1, "open entry before shutdown", OPT))
    tick(quiet)
    [placed] = signals(quiet, inst["id"])
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)

    original_cancel = service.cancel_order

    async def transient_cancel_failure(*args, **kwargs):
        raise ConnectionError("temporary cancel failure")

    monkeypatch.setattr(service, "cancel_order", transient_cancel_failure)
    run(quiet, runner._recover_stopped_unknown_submissions)
    key = (ACCOUNT, placed["order_id"])
    assert key in runner._stopped_entry_cancel_orders

    monkeypatch.setattr(service, "cancel_order", original_cancel)
    run(quiet, runner.quiesce)

    assert broker.orders[placed["order_id"]].status == OrderStatus.CANCELLED
    assert key not in runner._stopped_entry_cancel_orders


def test_legacy_stopped_open_order_is_cancelled_and_left_for_manual_reconciliation(
        options, monkeypatch):
    from app.core import db
    from app.strategies.models import StrategySignal

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    broker = runtime(quiet).service.broker

    async def leave_entry_open(req):
        order = Order(
            id="legacy-open-entry-after-stop",
            client_order_id=None,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            product=req.product,
            status=OrderStatus.OPEN,
        )
        broker.orders[order.id] = order
        await broker._emit_order(order)
        return order

    monkeypatch.setattr(broker, "place_order", leave_entry_open)
    monkeypatch.setattr(runner, "_start_chase", lambda *args, **kwargs: None)
    SCRIPT.append(("buy", 1, "legacy known open", OPT))
    tick(quiet)
    [placed] = signals(quiet, inst["id"])

    async def strip_pre_upgrade_metadata():
        async with db.session() as session, session.begin():
            row = await session.get(StrategySignal, placed["id"])
            row.timings = {}

    run(quiet, strip_pre_upgrade_metadata)
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    run(quiet, runner._recover_stopped_unknown_submissions)

    assert broker.orders[placed["order_id"]].status == OrderStatus.CANCELLED
    recovered = next(
        signal for signal in signals(quiet, inst["id"])
        if signal["id"] == placed["id"]
    )
    assert recovered["outcome"] == "blocked"
    assert recovered["timings"]["recovery_manual_required"] is True
    assert (ACCOUNT, OPT) in runner._durable_unknown_symbols


def test_unknown_entry_filled_after_stop_is_contained_exactly_once(options, monkeypatch):
    from app.orders.schemas import Position

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    service = runtime(quiet).service
    broker = service.broker
    original_place = broker.place_order
    placement_requests = []

    async def lose_entry_reply_then_place_containment(req):
        placement_requests.append(req)
        if len(placement_requests) == 1:
            raise ConnectionError("entry REST reply lost before its socket update")
        return await original_place(req)

    monkeypatch.setattr(broker, "place_order", lose_entry_reply_then_place_containment)
    SCRIPT.append(("buy", None, "unknown entry", OPT))
    tick(quiet)

    first = signals(quiet, inst["id"])[0]
    client_order_id = placement_requests[0].client_order_id
    assert first["outcome"] == "blocked"
    assert first["timings"]["submission_dispatch_first"] is True
    assert first["timings"]["submission_account_position_before"] == 0
    assert running.position == 0

    stopped = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200
    late_fill = Order(
        id="unknown-entry-filled-after-stop",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=1,
        filled_price=200.0,
    )
    broker.orders[late_fill.id] = late_fill
    broker.positions[OPT] = Position(symbol=OPT, quantity=1, avg_price=200.0)
    actual_positions = broker.get_positions
    position_reads = 0

    async def socket_leads_positions_once():
        nonlocal position_reads
        position_reads += 1
        if position_reads == 1:
            return []
        return await actual_positions()

    monkeypatch.setattr(broker, "get_positions", socket_leads_positions_once)
    run(quiet, runner.on_order, ACCOUNT, late_fill)
    run(quiet, runtime(quiet).ledger.on_order, late_fill)
    for _ in range(40):
        if not runner._containment_tasks:
            break
        wait(quiet, 0.1)

    recorded = signals(quiet, inst["id"])
    resolved = next(signal for signal in recorded if signal["id"] == first["id"])
    containment = next(
        signal for signal in recorded
        if signal["reason"] == "Contain entry fill received after strategy stop"
    )
    assert resolved["outcome"] == "placed"
    assert resolved["order_id"] == late_fill.id
    assert (containment["side"], containment["quantity"], containment["outcome"]) == (
        "SELL", 1, "placed",
    )
    assert [(request.side, request.quantity) for request in placement_requests] == [
        (Side.BUY, 1),
        (Side.SELL, 1),
    ]
    assert running.position == 0
    assert not running.positions
    assert not running.pending_order_ids
    assert not running.unknown_submission_ids
    assert not runner._containment_tasks
    assert not runner._stop_fill_baseline


def test_live_late_fill_containment_replaces_partial_terminal_residual(
        options, monkeypatch):
    from app.orders.schemas import Position

    quiet, inst = options(max_position=2, max_order_qty=2)
    runner = quiet.app.state.strategy_runner
    service = runtime(quiet).service
    broker = service.broker
    original_place = broker.place_order
    place = runner._place
    persist_intent = runner._persist_submission_intent
    containment_reason = "Contain entry fill received after strategy stop"
    placed = {}

    async def persist_after_placement(signal, *args, **kwargs):
        if signal.reason == containment_reason:
            await placed.setdefault(id(signal), asyncio.Event()).wait()
        await persist_intent(signal, *args, **kwargs)

    async def release_intent_after_placement(inst, side, quantity, signal, *args, **kwargs):
        await place(inst, side, quantity, signal, *args, **kwargs)
        if signal.reason == containment_reason:
            placed.setdefault(id(signal), asyncio.Event()).set()

    # Reproduce the broker acknowledgement winning the race with intent persistence.
    monkeypatch.setattr(runner, "_place", release_intent_after_placement)
    monkeypatch.setattr(runner, "_persist_submission_intent", persist_after_placement)
    requests = []

    async def lose_entry_ack(req):
        requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_entry_ack)
    SCRIPT.append(("buy", 2, "two-lot late live fill", OPT))
    tick(quiet)
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    monkeypatch.setattr(broker, "place_order", original_place)

    entry = Order(
        id="two-lot-live-late-entry",
        client_order_id=requests[0].client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=2,
        filled_price=200.0,
    )
    broker.orders[entry.id] = entry
    broker.positions[OPT] = Position(symbol=OPT, quantity=2, avg_price=200.0)
    BOOK["bid"] = 260.0  # first SELL stays OPEN
    # Deliver the fill to both the strategy and the ledger, as the broker does.
    run(quiet, broker._emit_order, entry)
    for _ in range(40):
        if any(
            order.id != entry.id and order.side == Side.SELL
            for order in broker.orders.values()
        ):
            break
        wait(quiet, 0.1)

    [first_close] = [
        order for order in broker.orders.values()
        if order.id != entry.id and order.side == Side.SELL
    ]
    assert first_close.status == OrderStatus.OPEN
    first_close.status = OrderStatus.CANCELLED
    first_close.filled_quantity = 1
    first_close.filled_price = 200.0
    broker.positions[OPT].quantity = 1
    BOOK["bid"] = 200.0
    run(quiet, broker._emit_order, first_close)
    for _ in range(50):
        if not runner._containment_tasks:
            break
        wait(quiet, 0.1)

    closes = [
        order for order in broker.orders.values()
        if order.id != entry.id and order.side == Side.SELL
    ]
    assert sorted((order.quantity, order.filled_quantity) for order in closes) == [
        (1, 1), (2, 1),
    ]
    assert OPT not in broker.positions
    run(quiet, runner.drain)
    live_signals = [
        signal for signal in signals(quiet, inst["id"])
        if signal["reason"] == containment_reason
    ]
    assert sorted((signal["quantity"], signal["outcome"]) for signal in live_signals) == [
        (1, "placed"), (2, "placed"),
    ]
    assert all(
        signal["timings"]["containment_for_client_order_id"]
        == entry.client_order_id
        for signal in live_signals
    )
    assert not runner._containment_tasks


def test_live_containment_lost_ack_then_terminal_partial_retries_residual(
        options, monkeypatch):
    from app.orders.schemas import Position

    quiet, inst = options(max_position=2, max_order_qty=2)
    runner = quiet.app.state.strategy_runner
    broker = runtime(quiet).service.broker
    original_place = broker.place_order
    entry_requests = []

    async def lose_entry_ack(req):
        entry_requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_entry_ack)
    SCRIPT.append(("buy", 2, "late fill with unknown containment", OPT))
    tick(quiet)
    quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)

    containment_requests = []
    unknown_children = []

    async def accept_containment_but_lose_ack(req):
        containment_requests.append(req)
        child = Order(
            id="unknown-live-containment",
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            product=req.product,
            status=OrderStatus.OPEN,
        )
        broker.orders[child.id] = child
        unknown_children.append(child)
        raise ConnectionError("containment acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", accept_containment_but_lose_ack)
    entry = Order(
        id="entry-before-unknown-live-containment",
        client_order_id=entry_requests[0].client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.FILLED,
        filled_quantity=2,
        filled_price=200.0,
    )
    broker.orders[entry.id] = entry
    broker.positions[OPT] = Position(symbol=OPT, quantity=2, avg_price=200.0)
    run(quiet, runner.on_order, ACCOUNT, entry)
    for _ in range(40):
        if containment_requests:
            break
        wait(quiet, 0.1)
    assert len(containment_requests) == len(unknown_children) == 1

    child = unknown_children[0]
    child.status = OrderStatus.CANCELLED
    child.filled_quantity = 1
    child.filled_price = 200.0
    broker.positions[OPT].quantity = 1
    BOOK["bid"] = 200.0
    monkeypatch.setattr(broker, "place_order", original_place)
    run(quiet, broker._emit_order, child)
    for _ in range(50):
        if not runner._containment_tasks:
            break
        wait(quiet, 0.1)

    closes = [
        order for order in broker.orders.values()
        if order.id != entry.id and order.side == Side.SELL
    ]
    assert sorted((order.quantity, order.filled_quantity) for order in closes) == [
        (1, 1), (2, 1),
    ]
    assert OPT not in broker.positions
    assert not runner._containment_tasks


def test_durable_unknown_gate_allows_known_exit_but_still_blocks_new_risk(
        options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    SCRIPT.append(("buy", 1, "owned position", OPT))
    tick(quiet)
    assert running.positions[OPT] == 1

    runner._durable_unknown_symbols.add((ACCOUNT, OPT))

    async def retain_cross_strategy_gate():
        return None

    monkeypatch.setattr(
        runner, "_refresh_durable_unknown_symbols", retain_cross_strategy_gate,
    )
    SCRIPT.append(("sell", 1, "protective exit", OPT))
    tick(quiet)
    placed = signals(quiet, inst["id"])[0]
    assert placed["reason"] == "protective exit"
    assert placed["outcome"] == "placed"
    assert running.positions.get(OPT, 0) == 0

    SCRIPT.append(("buy", 1, "new risk before reconciliation", OPT))
    tick(quiet)
    blocked = signals(quiet, inst["id"])[0]
    assert blocked["reason"] == "new risk before reconciliation"
    assert blocked["outcome"] == "blocked"
    assert "still being reconciled" in blocked["message"]


def test_other_strategy_known_open_order_blocks_same_symbol_submission(options):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    runner._order_symbols[(ACCOUNT, "other-strategy-open")] = OPT

    signal = run(
        quiet, runner.request, running, Side.BUY, 1,
        "would overlap known order", OPT,
    )

    assert signal.outcome == "blocked"
    assert "strategy order on this account is still open" in signal.message
    assert not runtime(quiet).service.broker.orders


def test_active_stopped_recovery_blocks_even_internal_force_close(options):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    runner._recovery_submission_symbols.add((ACCOUNT, OPT))

    signal = run(
        quiet, runner.request, running, Side.SELL, 1,
        "must wait for recovery", OPT, None, None, True,
    )

    assert signal.outcome == "blocked"
    assert "Stopped-order recovery owns" in signal.message
    assert not runtime(quiet).service.broker.orders


def test_unrelated_live_containment_cannot_bypass_recovery_reservation(options):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]

    async def attempt_unrelated_force_close():
        release = asyncio.Event()
        other_key = (ACCOUNT, "other-original-entry")
        other_task = asyncio.create_task(release.wait())
        runner._containment_claims[other_key] = "live"
        runner._containment_tasks[other_key] = other_task
        runner._containment_task_symbols[other_key] = (ACCOUNT, OPT)
        runner._recovery_submission_symbols.add((ACCOUNT, OPT))
        try:
            return await runner.request(
                running,
                Side.SELL,
                1,
                "unrelated force close must wait",
                OPT,
                None,
                None,
                True,
            )
        finally:
            other_task.cancel()
            await asyncio.gather(other_task, return_exceptions=True)
            runner._containment_tasks.pop(other_key, None)
            runner._containment_task_symbols.pop(other_key, None)

    signal = run(quiet, attempt_unrelated_force_close)

    assert signal.outcome == "blocked"
    assert "Stopped-order recovery owns" in signal.message
    assert not runtime(quiet).service.broker.orders


def test_transferred_containment_token_stays_blocked_after_reservation_clears(options):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    parent_id = "recovery-took-live-claim"
    runner._containment_claims[(ACCOUNT, parent_id)] = "recovery"

    signal = run(
        quiet,
        runner.request,
        running,
        Side.SELL,
        1,
        "stale queued live containment",
        OPT,
        None,
        None,
        True,
        parent_id,
    )

    assert signal.outcome == "blocked"
    assert "recovery owns original order" in signal.message
    assert not runner._recovery_submission_symbols
    assert not runtime(quiet).service.broker.orders


def test_durable_unknown_refresh_cannot_restore_an_older_snapshot(options, monkeypatch):
    quiet, _ = options()
    runner = quiet.app.state.strategy_runner
    stale_loaded = asyncio.Event()
    release_stale = asyncio.Event()
    calls = 0

    async def staged_load():
        nonlocal calls
        calls += 1
        if calls == 1:
            stale_loaded.set()
            await release_stale.wait()
            return {(ACCOUNT, OPT)}
        return set()

    monkeypatch.setattr(runner, "_load_durable_unknown_symbols", staged_load)

    async def race():
        stale = asyncio.create_task(runner._refresh_durable_unknown_symbols())
        await stale_loaded.wait()
        final = asyncio.create_task(runner._refresh_durable_unknown_symbols())
        await asyncio.sleep(0)
        release_stale.set()
        await asyncio.gather(stale, final)

    run(quiet, race)
    assert calls == 2
    assert (ACCOUNT, OPT) not in runner._durable_unknown_symbols


def test_reversal_fill_after_stop_restores_preorder_position(options, monkeypatch):
    quiet, inst = options(max_position=2, max_order_qty=2)
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_order_submission = True
    broker = runtime(quiet).service.broker
    original_place = broker.place_order
    reversal_requests = []

    async def lose_only_reversal(req):
        if req.side == Side.SELL and req.quantity == 2:
            reversal_requests.append(req)
            raise ConnectionError("reversal acknowledgement lost")
        return await original_place(req)

    monkeypatch.setattr(broker, "place_order", lose_only_reversal)
    SCRIPT.append(("buy", 1, "baseline long", OPT))
    tick(quiet)
    assert running.position == 1
    for _ in range(40):
        if not runner._unbound_submission_ids:
            break
        wait(quiet, 0.01)
    assert not runner._unbound_submission_ids

    SCRIPT.append(("sell", 2, "unknown long-to-short reversal", OPT))
    tick(quiet)
    unknown = signals(quiet, inst["id"])[0]
    client_order_id = reversal_requests[0].client_order_id
    assert unknown["outcome"] == "blocked"
    assert unknown["timings"]["submission_closing"] is False
    assert unknown["timings"]["submission_dispatch_first"] is True
    assert unknown["timings"]["submission_account_position_before"] == 1

    stopped = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200
    broker.positions[OPT].quantity -= 2
    reversal_fill = Order(
        id="reversal-filled-after-stop",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.SELL,
        quantity=2,
        order_type=OrderType.LIMIT,
        limit_price=198.0,
        status=OrderStatus.FILLED,
        filled_quantity=2,
        filled_price=199.0,
    )
    broker.orders[reversal_fill.id] = reversal_fill
    run(quiet, runner.on_order, ACCOUNT, reversal_fill)
    run(quiet, runtime(quiet).ledger.on_order, reversal_fill)
    for _ in range(40):
        if any(
            signal["reason"] == "Contain entry fill received after strategy stop"
            and signal["outcome"] == "placed"
            for signal in signals(quiet, inst["id"])
        ):
            break
        wait(quiet, 0.1)

    containments = [
        signal for signal in signals(quiet, inst["id"])
        if signal["reason"] == "Contain entry fill received after strategy stop"
    ]
    containment = next(signal for signal in containments if signal["side"] == "BUY")
    assert containment["quantity"] == 2
    assert containment["outcome"] == "placed"
    assert running.position == 1
    assert running.positions == {OPT: 1}
    assert broker.positions[OPT].quantity == 1


def test_partial_entry_after_stop_cancels_remainder_and_contains_only_late_delta(
        options, monkeypatch):
    quiet, inst = options(max_position=5, max_order_qty=5)
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    broker = service.broker

    # This position predates the stopped entry and must survive containment unchanged.
    SCRIPT.append(("buy", 2, "baseline position", OPT))
    tick(quiet)
    assert running.position == 2

    BOOK["ask"] = 190.0
    SCRIPT.append(("buy", 3, "resting risk-increasing entry", OPT))
    tick(quiet)
    entry_signal = signals(quiet, inst["id"])[0]
    entry_id = entry_signal["order_id"]
    entry_key = (ACCOUNT, entry_id)
    assert option_orders(quiet)[1] == ("BUY", 190.95, "OPEN")

    original_cancel = service.cancel_order
    cancel_release = asyncio.Event()
    cancel_calls = []

    async def fail_once_then_cancel_partial(*args, **kwargs):
        cancel_calls.append(args[0])
        if len(cancel_calls) == 1:
            raise ConnectionError("cancel acknowledgement timed out")
        await cancel_release.wait()
        return await original_cancel(*args, **kwargs)

    monkeypatch.setattr(service, "cancel_order", fail_once_then_cancel_partial)
    stopped = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200

    # One contract fills after stop while the remaining two are still live at the broker.
    paper_order = broker.orders[entry_id]
    paper_order.filled_quantity = 1
    paper_order.filled_price = 200.0
    broker.positions[OPT].quantity += 1
    partial = paper_order.model_copy()
    run(quiet, runner.on_order, ACCOUNT, partial)
    assert running.position == 3
    assert running.filled[entry_id] == 1
    assert runner._stop_fill_baseline[entry_key] == 0

    cancel_release.set()
    for _ in range(40):
        if any(
            signal["reason"] == "Contain entry fill received after strategy stop"
            for signal in signals(quiet, inst["id"])
        ):
            break
        wait(quiet, 0.1)

    containment = next(
        signal for signal in signals(quiet, inst["id"])
        if signal["reason"] == "Contain entry fill received after strategy stop"
    )
    assert cancel_calls == [entry_id, entry_id]
    assert (containment["side"], containment["quantity"], containment["outcome"]) == (
        "SELL", 1, "placed",
    )
    assert running.position == 2
    assert running.positions == {OPT: 2}
    assert broker.positions[OPT].quantity == 2
    assert entry_id not in running.pending_order_ids
    assert entry_key not in runner._order_instances
    assert not runner._containment_tasks
    assert entry_key not in runner._stop_fill_baseline


def test_protective_exit_keeps_chasing_and_stream_ownership_after_stop(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_option_pricing = True
    service = runtime(quiet).service

    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)

    original_modify = service.modify_order
    modify_while_running = []

    async def track_modify(*args, **kwargs):
        modify_while_running.append(inst["id"] in runner.running)
        return await original_modify(*args, **kwargs)

    monkeypatch.setattr(service, "modify_order", track_modify)
    BOOK["bid"] = 260.0
    SCRIPT.append(("sell", 1, "protective exit", OPT))
    tick(quiet)

    exit_signal = signals(quiet, inst["id"])[0]
    order_id = exit_signal["order_id"]
    key = (ACCOUNT, order_id)
    assert option_orders(quiet)[1] == ("SELL", 257.4, "OPEN")
    assert runner._order_instances[key] is running

    stopped = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200
    assert key in runner._chase_by_order
    assert runner._order_instances[key] is running
    assert OPT in service.watched_symbols()

    BOOK["bid"] = 200.0
    wait(quiet, 0.15)

    assert modify_while_running and not any(modify_while_running)
    assert option_orders(quiet)[1] == ("SELL", 198.0, "FILLED")
    assert running.position == 0
    assert not running.positions
    assert not running.pending_order_ids
    assert key not in runner._order_instances
    assert OPT not in service.watched_symbols()


def test_stopped_entry_chaser_retries_cancel_after_transient_failure(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    original_cancel = service.cancel_order
    cancel_while_running = []

    async def flaky_cancel(*args, **kwargs):
        cancel_while_running.append(inst["id"] in runner.running)
        if len(cancel_while_running) == 1:
            raise ConnectionError("broker cancel acknowledgement timed out")
        return await original_cancel(*args, **kwargs)

    monkeypatch.setattr(service, "cancel_order", flaky_cancel)
    BOOK["ask"] = 190.0
    SCRIPT.append(("buy", None, "resting entry", OPT))
    tick(quiet)

    order_id = signals(quiet, inst["id"])[0]["order_id"]
    key = (ACCOUNT, order_id)
    assert option_orders(quiet) == [("BUY", 190.95, "OPEN")]

    stopped = quiet.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200
    wait(quiet, 0.15)

    assert cancel_while_running == [False, False]
    assert option_orders(quiet) == [("BUY", 190.95, "CANCELLED")]
    assert running.position == 0
    assert not running.pending_order_ids
    assert key not in runner._order_instances


def test_quiesce_retains_open_order_attribution_until_final_shutdown(options):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    running.strategy.low_latency_option_pricing = True
    accounts = quiet.app.state.accounts
    service = runtime(quiet).service

    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    BOOK["bid"] = 260.0
    SCRIPT.append(("sell", 1, "resting protective exit", OPT))
    tick(quiet)

    order_id = signals(quiet, inst["id"])[0]["order_id"]
    key = (ACCOUNT, order_id)
    assert runner._order_instances[key] is running

    run(quiet, runner.quiesce)
    assert runner._order_owner[key] == inst["id"]
    assert runner._order_instances[key] is running
    assert OPT in runner.symbols(ACCOUNT)

    run(quiet, accounts.stop_all)
    assert not service.connected
    assert runner._order_instances[key] is running
    assert OPT in runner.symbols(ACCOUNT)

    run(quiet, runner.shutdown)
    assert not runner._order_instances
    assert not runner.running


def test_quiesce_contains_only_fill_that_wins_entry_cancel_race(options, monkeypatch):
    from app.orders.schemas import Position

    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    broker = service.broker

    BOOK["ask"] = 190.0
    SCRIPT.append(("buy", None, "entry resting at shutdown", OPT))
    tick(quiet)
    entry_id = signals(quiet, inst["id"])[0]["order_id"]
    entry = broker.orders[entry_id]
    assert entry.status == OrderStatus.OPEN

    async def fill_while_cancelling(order_id, **_kwargs):
        assert order_id == entry_id
        entry.status = OrderStatus.FILLED
        entry.filled_quantity = 1
        entry.filled_price = 200.0
        broker.positions[OPT] = Position(symbol=OPT, quantity=1, avg_price=200.0)
        return entry.model_copy()

    monkeypatch.setattr(service, "cancel_order", fill_while_cancelling)
    run(quiet, runner.quiesce)

    assert running.position == 0
    assert not running.positions
    assert OPT not in broker.positions
    assert not runner._containment_tasks
    # The protective order finishes during quiesce. Its final signal is persisted separately.
    run(quiet, runner.drain)
    containment = next(
        signal for signal in signals(quiet, inst["id"])
        if signal["reason"] == "Contain entry fill received after strategy stop"
    )
    assert containment["side"] == "SELL"
    assert containment["quantity"] == 1
    assert containment["outcome"] == "placed"


def test_quiesce_reconciles_unknown_client_id_before_cancelling_entry(options, monkeypatch):
    quiet, inst = options()
    runner = quiet.app.state.strategy_runner
    running = runner.running[inst["id"]]
    service = runtime(quiet).service
    broker = service.broker
    requests = []

    async def lose_ack(req):
        requests.append(req)
        raise ConnectionError("entry acknowledgement lost")

    monkeypatch.setattr(broker, "place_order", lose_ack)
    SCRIPT.append(("buy", None, "unknown entry before shutdown", OPT))
    tick(quiet)
    client_order_id = requests[0].client_order_id
    assert running.unknown_submission_ids == {client_order_id}

    accepted = Order(
        id="accepted-unknown-before-shutdown",
        client_order_id=client_order_id,
        symbol=OPT,
        side=Side.BUY,
        quantity=1,
        order_type=OrderType.LIMIT,
        limit_price=201.0,
        status=OrderStatus.OPEN,
    )
    broker.orders[accepted.id] = accepted
    run(quiet, runner.quiesce)
    wait(quiet, 0.05)

    assert broker.orders[accepted.id].status == OrderStatus.CANCELLED
    assert not running.pending_order_ids
    assert not running.unknown_submission_ids
    assert not runner._pending_submissions
    recovered = next(
        signal for signal in signals(quiet, inst["id"])
        if signal["reason"] == "unknown entry before shutdown"
    )
    assert recovered["outcome"] == "placed"
    assert recovered["order_id"] == accepted.id


def test_unfilled_option_exit_reprices_until_filled(options, monkeypatch):
    monkeypatch.setattr(settings, "option_exit_reprice_interval", 0.05)
    quiet, inst = options()
    SCRIPT.extend([("buy", None, "entry", OPT), ("sell", 1, "stop", OPT)])
    tick(quiet)
    BOOK["bid"] = 260.0
    tick(quiet)
    assert option_orders(quiet)[1] == ("SELL", 257.4, "OPEN")

    BOOK["bid"] = 200.0
    wait(quiet, 0.12)
    assert option_orders(quiet)[1] == ("SELL", 198.0, "FILLED")
    assert instance(quiet, inst["id"])["position"] == 0
    timing = signals(quiet, inst["id"])[0]["timings"]
    assert timing["phase"] == "exit"
    assert timing["initial_buffer_pct"] == 1.0
    assert timing["reprice_count"] >= 1
    assert timing["reprices"][0]["old_limit"] == 257.4
    assert timing["reprices"][0]["new_limit"] == 198.0
    assert timing["decision_to_fill_received_ms"] >= timing["decision_to_submit_started_ms"]


def test_option_limit_price_rounds_to_the_tick():
    from app.orders.schemas import Side
    from app.strategies.runner import OPTION_SYMBOL, option_limit_price

    assert option_limit_price(187.33, Side.BUY, 3) == 192.95  # 192.9499 up to the next tick
    assert option_limit_price(187.33, Side.SELL, 3) == 181.7   # 181.7101 down
    assert option_limit_price(0.04, Side.SELL, 3) == 0.05      # never below one tick
    assert [bool(OPTION_SYMBOL.search(s)) for s in (OPT, "NFO:NIFTY25OCT25000PE", SYM, "NSE:NIFTY50-INDEX")] == [
        True, True, False, False]


def test_option_exit_buffer_is_spread_aware_and_capped():
    from app.brokers.base import Depth
    from app.strategies.runner import option_exit_buffer_pct

    assert option_exit_buffer_pct(Depth(165.35, 165.55), 1.0, 3.0, 2.0) == 1.0
    assert option_exit_buffer_pct(Depth(100.0, 101.0), 1.0, 3.0, 2.0) == 2.0
    assert option_exit_buffer_pct(Depth(100.0, 0.0), 1.0, 3.0, 2.0) == 1.0
    assert option_exit_buffer_pct(Depth(101.0, 100.0), 1.0, 3.0, 2.0) == 1.0


# ---------- failures, kill switch, restarts ----------

def test_exception_stops_strategy_with_error(deploy):
    quiet = deploy(dep("a"))
    inst = start_strategy(quiet, "a")
    SCRIPT.append(("raise",))
    tick(quiet)
    got = instance(quiet, inst["id"])
    assert got["status"] == "error" and "boom" in got["last_error"]
    assert inst["id"] not in quiet.app.state.strategy_runner.running


def test_error_state_is_saved_before_drain_returns(deploy, monkeypatch):
    """Regression: stop() takes the instance out of `running` before it saves the error, so
    drain() used to return early whenever the stop was slow (seen as a flaky CI failure)."""
    async def slow_on_stop(self):
        await asyncio.sleep(0.2)
    monkeypatch.setattr(Scripted, "on_stop", slow_on_stop)
    quiet = deploy(dep("a"))
    inst = start_strategy(quiet, "a")
    SCRIPT.append(("raise",))
    runner = quiet.app.state.strategy_runner
    run(quiet, runner.on_tick, ACCOUNT, SYM, 100.0)
    run(quiet, asyncio.sleep, 0.05)  # the worker is now inside stop(), awaiting on_stop
    run(quiet, runner.drain)
    got = instance(quiet, inst["id"])
    assert got["status"] == "error" and "boom" in got["last_error"]


def test_clock_events_arrive_without_ticks(deploy, monkeypatch):
    monkeypatch.setattr(settings, "strategy_clock_interval", 0.01)
    quiet = deploy(dep("a"))
    inst = start_strategy(quiet, "a")
    SCRIPT.append(("buy",))
    tick(quiet)
    assert instance(quiet, inst["id"])["position"] == 1

    CLOCK_SCRIPT.append(("exit", "square-off"))  # no more ticks: only the clock can do it
    for _ in range(100):
        if not CLOCK_SCRIPT:
            break
        run(quiet, asyncio.sleep, 0.01)
    run(quiet, quiet.app.state.strategy_runner.drain)
    assert instance(quiet, inst["id"])["position"] == 0
    assert any(s["reason"] == "square-off" for s in signals(quiet, inst["id"]))


def test_stop_all(deploy):
    quiet = deploy(dep("a"), dep("b", symbol="NSE:TCS-EQ"))
    a, b = start_strategy(quiet, "a"), start_strategy(quiet, "b")
    assert sorted(quiet.post("/api/strategies/stop-all", headers=AUTH).json()["stopped"]) == [a["id"], b["id"]]
    assert {i["status"] for i in quiet.get("/api/strategies", headers=AUTH).json()["strategies"]} == {"stopped"}


def test_running_strategies_resume_after_restart(deploy):
    quiet = deploy(dep("a"))
    inst = start_strategy(quiet, "a")
    SCRIPT.append(("buy",))
    tick(quiet)

    fresh = deploy(dep("a"))  # same code, server restarted on the same database
    got = fresh.get(f"/api/strategies/{inst['id']}", headers=AUTH).json()
    assert got["status"] == "running"
    assert got["position"] == 1  # rebuilt from its signals


# ---------- building blocks ----------

def test_bar_builder():
    bars = BarBuilder(60)
    t = lambda sec, p: Tick(SYM, p, datetime.fromtimestamp(sec, tz=timezone.utc))
    assert bars.add(t(0, 10)) is None
    assert bars.add(t(30, 12)) is None
    assert bars.add(t(59, 9)) is None
    done = bars.add(t(61, 11))  # next minute closes the first bar
    assert (done.open, done.high, done.low, done.close, done.ticks) == (10, 12, 9, 9, 3)


class FakeCtx:
    def __init__(self):
        self.position, self.calls = 0, []

    async def buy(self, quantity=None, reason=None):
        self.calls.append("buy"); self.position += 1

    async def sell(self, quantity=None, reason=None):
        self.calls.append("sell"); self.position -= 1

    async def exit(self, reason=None):
        self.calls.append("exit"); self.position = 0


def test_sma_crossover_logic():
    async def run_closes(closes, **params):
        ctx = FakeCtx()
        strat = SmaCrossover(SmaCrossover.Params(fast=2, slow=3, **params), ctx)
        await strat.on_start()
        for i, c in enumerate(closes):
            await strat.on_bar(Bar(SYM, datetime.now(timezone.utc), 60, c, c, c, c, 1))
        return ctx.calls

    import asyncio
    falling_then_rising_then_falling = [10, 9, 8, 7, 9, 11, 12, 9, 6, 5]
    assert asyncio.run(run_closes(falling_then_rising_then_falling)) == ["buy", "exit"]
    assert asyncio.run(run_closes(falling_then_rising_then_falling, allow_short=True)) == [
        "buy", "exit", "sell"
    ]


def test_exits_are_never_blocked_by_limits(deploy):
    quiet = deploy(dep("a", quantity=1, max_position=1, max_orders_per_day=1))
    inst = start_strategy(quiet, "a")
    SCRIPT.extend([("buy",), ("sell", 2), ("exit",)])  # flip attempt, then exit
    for _ in range(3):
        tick(quiet)
    got = list(reversed(signals(quiet, inst["id"])))
    assert [(s["side"], s["quantity"], s["outcome"]) for s in got] == [
        ("BUY", 1, "placed"),
        ("SELL", 2, "blocked"),   # a flip opens new risk, so limits apply
        ("SELL", 1, "placed"),    # exit allowed despite max_orders_per_day=1
    ]


def test_failed_startup_closes_the_broker(deploy, monkeypatch):
    """Regression: a startup error after the broker connected left its socket threads
    running, so the server process hung instead of exiting."""
    deploy(dep("a")).__exit__(None, None, None)  # a user with a paper account exists
    stopped = []

    class Broker:
        async def start(self): pass
        async def stop(self): stopped.append(True)
        async def subscribe(self, symbols): pass
        def on_order_update(self, fn): pass
        def on_tick(self, fn): pass

    monkeypatch.setattr("app.accounts.registry.create_broker", lambda *a, **kw: Broker())
    monkeypatch.setattr(deployments, "DEPLOYMENTS", [dep("same"), dep("same")])  # duplicate keys
    with pytest.raises(ValueError, match="Duplicate deployment keys"):
        with TestClient(app):
            pass
    assert stopped == [True]


# ---------- symbol and timeframe chosen in the app ----------

def add(client, key, symbol, timeframe="1m", account_id=ACCOUNT, headers=AUTH):
    return client.post("/api/strategies", json={"deployment_key": key, "account_id": account_id,
                                                "symbol": symbol, "timeframe": timeframe}, headers=headers)


def test_add_copies_on_other_symbols_and_timeframes(deploy):
    c = deploy(dep("a"))
    r = add(c, "a", "NSE:TCS-EQ", "5m")
    assert r.status_code == 201, r.text
    copy = r.json()
    assert (copy["symbol"], copy["timeframe"], copy["status"]) == ("NSE:TCS-EQ", "5m", "stopped")
    assert copy["warning"] is None  # paper broker knows the symbol

    assert add(c, "a", "NSE:TCS-EQ", "5m").status_code == 409  # same target twice
    assert add(c, "a", "NSE:NOPE").status_code == 422  # broker doesn't know it
    assert add(c, "a", "NSE:TCS-EQ", "2m").status_code == 422  # not a timeframe

    both = [i for i in c.get("/api/strategies", headers=AUTH).json()["strategies"] if i["deployment_key"] == "a"]
    assert {(i["symbol"], i["timeframe"]) for i in both} == {(SYM, "5m"), ("NSE:TCS-EQ", "5m")}


def test_timeframe_sets_the_bar_length(deploy):
    c = deploy(dep("a"))
    copy = add(c, "a", "NSE:TCS-EQ", "15m").json()
    c.post(f"/api/strategies/{copy['id']}/start", headers=AUTH)
    running = c.app.state.strategy_runner.running[copy["id"]]
    assert running.strategy.bar_seconds == 900 and running.strategy.ctx.timeframe == "15m"


def test_strategy_history_reaches_the_broker(deploy):
    client = deploy(dep())
    row = start_strategy(client, "test")
    running = client.app.state.strategy_runner.running[row["id"]]
    candles = run(client, running.strategy.ctx.history, "D", 30)
    assert len(candles) >= 14 and all(candle.high > candle.low for candle in candles)


def test_strategy_can_restrict_timeframes(deploy):
    class LimitedTimeframes(Scripted):
        timeframes = ("1m", "5m")

    c = deploy(dep("brk", strategy=LimitedTimeframes))
    assert add(c, "brk", "NSE:TCS-EQ", "60m").status_code == 422
    assert add(c, "brk", "NSE:TCS-EQ", "5m").status_code == 201
    with pytest.raises(ValueError, match="supports"):
        dep("x", strategy=LimitedTimeframes, timeframe="60m")


def test_change_symbol_and_timeframe_while_stopped(deploy):
    c = deploy(dep("a"))
    inst = by_key(c, "a")
    r = c.patch(f"/api/strategies/{inst['id']}", json={"symbol": "NSE:INFY-EQ", "timeframe": "3m"}, headers=AUTH)
    assert (r.json()["symbol"], r.json()["timeframe"]) == ("NSE:INFY-EQ", "3m")
    assert c.patch(f"/api/strategies/{inst['id']}", json={"symbol": "NSE:NOPE"}, headers=AUTH).status_code == 422

    other = add(c, "a", "NSE:TCS-EQ", "3m").json()
    clash = c.patch(f"/api/strategies/{other['id']}", json={"symbol": "NSE:INFY-EQ"}, headers=AUTH)
    assert clash.status_code == 409  # #1 already runs there

    start_strategy(c, "a")
    assert c.patch(f"/api/strategies/{inst['id']}", json={"timeframe": "5m"}, headers=AUTH).status_code == 409


def test_archive_and_bring_back(deploy):
    c = deploy(dep("a"))
    copy = add(c, "a", "NSE:TCS-EQ").json()
    SCRIPT.append(("buy",))
    c.post(f"/api/strategies/{copy['id']}/start", headers=AUTH)
    tick(c, symbol="NSE:TCS-EQ")
    assert c.delete(f"/api/strategies/{copy['id']}", headers=AUTH).status_code == 409  # running
    c.post(f"/api/strategies/{copy['id']}/stop", headers=AUTH)

    assert c.delete(f"/api/strategies/{copy['id']}", headers=AUTH).json()["status"] == "archived"
    visible = [i["id"] for i in c.get("/api/strategies", headers=AUTH).json()["strategies"]]
    assert copy["id"] not in visible
    assert c.post(f"/api/strategies/{copy['id']}/start", headers=AUTH).status_code == 409

    back = add(c, "a", "NSE:TCS-EQ").json()
    assert back["id"] == copy["id"] and back["status"] == "stopped"
    assert len(signals(c, back["id"])) == 1  # history kept


def test_code_changes_apply_to_every_instance(deploy):
    c = deploy(dep("a"))
    copy = add(c, "a", "NSE:TCS-EQ", "5m").json()
    start_strategy(c, "a")
    c.post(f"/api/strategies/{copy['id']}/start", headers=AUTH)

    c = deploy(dep("a", quantity=2))  # admin edits the deployment
    rows = [i for i in c.get("/api/strategies", headers=AUTH).json()["strategies"] if i["deployment_key"] == "a"]
    assert {(i["symbol"], i["timeframe"], i["quantity"], i["status"]) for i in rows} == {
        (SYM, "5m", 2, "stopped"), ("NSE:TCS-EQ", "5m", 2, "stopped")}  # app's choices kept


def test_code_creates_no_instances(deploy, monkeypatch):
    """Code is the catalog; instances exist only where a user added them, on their account."""
    c = deploy()
    monkeypatch.setattr(deployments, "DEPLOYMENTS", [dep("a")])
    c.__exit__(None, None, None)
    with TestClient(app) as fresh:  # restart with a deployment in code
        body = fresh.get("/api/strategies", headers=AUTH).json()
        assert [d["key"] for d in body["deployments"]] == ["a"] and body["strategies"] == []
        r = add(fresh, "a", SYM)
        assert r.status_code == 201 and r.json()["account_id"] == ACCOUNT


def test_orders_per_day_starts_again_the_next_day(deploy, monkeypatch):
    """max_orders_per_day counts per IST day, also for an instance running past midnight."""
    import app.strategies.runner as runner_module
    from datetime import date

    monkeypatch.setattr(runner_module, "_today_ist", lambda: date(2026, 10, 26))
    quiet = deploy(dep("a", max_orders_per_day=1, max_position=5))
    inst = start_strategy(quiet, "a")
    SCRIPT.extend([("buy",), ("buy",)])
    tick(quiet)
    tick(quiet)
    assert [s["outcome"] for s in reversed(signals(quiet, inst["id"]))] == ["placed", "blocked"]

    monkeypatch.setattr(runner_module, "_today_ist", lambda: date(2026, 10, 27))  # midnight passes
    assert instance(quiet, inst["id"])["orders_today"] == 0
    SCRIPT.append(("buy",))
    tick(quiet)
    assert signals(quiet, inst["id"])[0]["outcome"] == "placed"
    assert instance(quiet, inst["id"])["orders_today"] == 1


# ---------- position sizing chosen in the app ----------

def test_sizing_fixed_quantity_or_capital_per_trade(deploy):
    c = deploy(dep("a", quantity=1, max_order_qty=10, max_position=10, max_orders_per_day=20))
    inst = by_key(c, "a")
    assert (inst["size_mode"], inst["fixed_quantity"], inst["sized_quantity"]) == ("fixed", None, 1)  # code's quantity

    def patch(**body):
        return c.patch(f"/api/strategies/{inst['id']}", json=body, headers=AUTH)

    assert patch(fixed_quantity=11).status_code == 422  # above max_order_qty
    assert patch(size_mode="capital").status_code == 422  # needs an amount
    assert patch(fixed_quantity=3).json()["sized_quantity"] == 3

    start_strategy(c, "a")
    SCRIPT.extend([("buy",), ("exit",)])
    tick(c)
    tick(c)
    c.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)

    r = patch(size_mode="capital", capital_per_trade=450)
    assert r.status_code == 200, r.text
    assert (r.json()["size_mode"], r.json()["capital_per_trade"], r.json()["sized_quantity"]) == ("capital", 450, None)
    start_strategy(c, "a")
    SCRIPT.extend([("buy",), ("exit",)])
    tick(c, price=100.0)  # ₹450 buys 4 at 100
    tick(c, price=100.0)
    c.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)

    r = patch(capital_per_trade=5000)
    start_strategy(c, "a")
    SCRIPT.extend([("buy",)])
    tick(c, price=100.0)  # 50 units, capped at max_order_qty 10

    got = [(s["side"], s["quantity"]) for s in reversed(signals(c, inst["id"]))]
    assert got == [("BUY", 3), ("SELL", 3), ("BUY", 4), ("SELL", 4), ("BUY", 10)]
    assert instance(c, inst["id"])["sized_quantity"] == 10


def test_quantity_can_change_while_running_and_only_affects_future_orders(deploy):
    c = deploy(dep("a", quantity=1, max_order_qty=5, max_position=5, max_orders_per_day=20))
    inst = start_strategy(c, "a")

    SCRIPT.append(("buy",))
    tick(c, price=100.0)
    before = signals(c, inst["id"])[0]

    r = c.patch(f"/api/strategies/{inst['id']}", json={"size_mode": "fixed", "fixed_quantity": 3},
                headers=AUTH)
    assert r.status_code == 200, r.text
    assert (r.json()["lots"], r.json()["total_quantity"], r.json()["position"]) == (3, 3, 1)

    SCRIPT.extend([("exit", "old position"), ("buy",)])
    tick(c, price=100.0)
    tick(c, price=100.0)
    got = list(reversed(signals(c, inst["id"])))
    assert [(s["side"], s["quantity"]) for s in got] == [("BUY", 1), ("SELL", 1), ("BUY", 3)]
    assert got[0]["id"] == before["id"]  # prior history was not rewritten


def test_quantity_edit_validates_lots_limits_and_available_capital(deploy):
    class LotScripted(Scripted):
        capital_sizing = False

    c = deploy(dep("a", strategy=LotScripted, quantity=65, max_order_qty=650, max_position=650))
    inst = by_key(c, "a")
    # This derivative-style deployment exposes 65 units as one lot.
    r = c.patch(f"/api/strategies/{inst['id']}", json={"fixed_quantity": 100}, headers=AUTH)
    assert r.status_code == 422 and "65-unit lots" in r.json()["detail"]
    r = c.patch(f"/api/strategies/{inst['id']}", json={"fixed_quantity": 195}, headers=AUTH)
    assert r.status_code == 200 and (r.json()["lot_size"], r.json()["lots"]) == (65, 3)

    # A direct instrument can be checked against the latest quote before saving.
    c = deploy(dep("cash", quantity=1, max_order_qty=5, max_position=5))
    inst = start_strategy(c, "cash")
    tick(c, price=400_000.0)
    r = c.patch(f"/api/strategies/{inst['id']}", json={"fixed_quantity": 3}, headers=AUTH)
    assert r.status_code == 422 and "available" in r.json()["detail"]


def test_sized_quantity_rounds_to_lots_and_caps():
    from decimal import Decimal

    from app.strategies.models import StrategyInstance
    from app.strategies.runner import sized_quantity

    row = StrategyInstance(quantity=65, max_order_qty=650, max_position=650, size_mode="capital",
                           capital_per_trade=Decimal("5000000"))
    assert sized_quantity(row, 26000.0, lot=65) == 130  # 192 units -> 2 lots
    assert sized_quantity(row, 26000.0, lot=1) == 192
    assert sized_quantity(row, None) == 0
    row.capital_per_trade = Decimal("1000000")
    assert sized_quantity(row, 26000.0, lot=65) == 0  # can't pay for one lot
    row.size_mode, row.fixed_quantity = "fixed", None
    assert sized_quantity(row, 26000.0) == 65


def test_trading_another_symbol_is_remembered_across_restarts(deploy):
    c = deploy(dep("a", quantity=1, max_order_qty=5, max_position=5))
    runtime(c).service.broker.prices["NSE:SBIN26NOV800CE"] = 50.0  # the paper broker learns the option
    inst = start_strategy(c, "a")
    SCRIPT.extend([("buy", 2, "opened", "NSE:SBIN26NOV800CE")])
    tick(c)
    got = signals(c, inst["id"])[0]
    assert (got["symbol"], got["side"], got["quantity"], got["outcome"]) == ("NSE:SBIN26NOV800CE", "BUY", 2, "placed")
    assert c.app.state.strategy_runner.running[inst["id"]].held_symbol == "NSE:SBIN26NOV800CE"

    c = deploy(dep("a", quantity=1, max_order_qty=5, max_position=5))  # restart
    start_strategy(c, "a")
    running = c.app.state.strategy_runner.running[inst["id"]]
    assert (running.position, running.held_symbol) == (2, "NSE:SBIN26NOV800CE")


def test_auxiliary_hedge_does_not_change_primary_position_and_restores_separately(deploy):
    class MultiLegScripted(Scripted):
        primary_symbol_only = True

    future = "NSE:NIFTY26NOVFUT"
    hedge = "NSE:NIFTY26NOV24500PE"
    deployment = dep(
        "hedged", strategy=MultiLegScripted, symbol=future, quantity=65,
        max_order_qty=130, max_position=65, max_orders_per_day=10,
    )
    c = deploy(deployment)
    runtime(c).service.broker.prices[future] = 100.0
    runtime(c).service.broker.prices[hedge] = 100.0
    inst = start_strategy(c, "hedged")

    SCRIPT.append(("buy", 65, "margin hedge", hedge))
    tick(c, price=100, symbol=future)
    running = c.app.state.strategy_runner.running[inst["id"]]
    assert running.position == 0
    assert running.positions == {hedge: 65}

    SCRIPT.append(("buy", 65, "long future"))
    tick(c, price=100, symbol=future)
    assert running.position == 65
    assert running.positions == {hedge: 65, future: 65}

    c = deploy(deployment)
    start_strategy(c, "hedged")
    restored = c.app.state.strategy_runner.running[inst["id"]]
    assert restored.position == 65
    assert restored.positions == {hedge: 65, future: 65}


def test_auxiliary_option_cover_bypasses_limits_but_new_risk_remains_capped(deploy):
    class MultiLegScripted(Scripted):
        primary_symbol_only = True

    option = "NSE:NIFTY26NOV25000PE"
    deployment = dep(
        "option-limits", strategy=MultiLegScripted, quantity=65,
        max_order_qty=65, max_position=65, max_orders_per_day=1,
    )
    c = deploy(deployment)
    runtime(c).service.broker.prices[option] = 100.0
    inst = start_strategy(c, deployment.key)

    SCRIPT.append(("sell", 65, "open short", option))
    tick(c)
    running = c.app.state.strategy_runner.running[inst["id"]]
    assert running.position == 0
    assert running.positions == {option: -65}

    # Enlarging this auxiliary leg is still subject to its per-symbol position ceiling.
    SCRIPT.append(("sell", 65, "increase short", option))
    tick(c)

    # A full cover must remain possible even when its quantity is now above both configured
    # size limits and the only ordinary order permitted today has already been used.
    running.config.max_order_qty = 1
    running.config.max_position = 1
    SCRIPT.append(("buy", 65, "risk-reducing cover", option))
    tick(c)
    assert running.positions == {}

    # Restore the size limits to isolate the daily-order check: a fresh auxiliary position is
    # risk-increasing and therefore remains blocked after the cover.
    running.config.max_order_qty = 65
    running.config.max_position = 65
    SCRIPT.append(("buy", 65, "new risk", option))
    tick(c)

    got = list(reversed(signals(c, inst["id"])))
    assert [(row["side"], row["quantity"], row["outcome"]) for row in got] == [
        ("SELL", 65, "placed"),
        ("SELL", 65, "blocked"),
        ("BUY", 65, "placed"),
        ("BUY", 65, "blocked"),
    ]
    assert "max_position" in got[1]["message"]
    assert "max_orders_per_day" in got[3]["message"]


def test_strategy_product_override_reaches_entry_and_exit_orders(deploy):
    c = deploy(dep("a"))
    start_strategy(c, "a")
    SCRIPT.extend([
        ("buy", 1, "overnight entry", None, Product.DELIVERY),
        ("exit", "overnight exit", Product.DELIVERY),
    ])

    tick(c)
    tick(c)

    orders = list(runtime(c).service.broker.orders.values())
    assert [order.product for order in orders] == [Product.DELIVERY, Product.DELIVERY]


def test_option_strategies_take_fixed_quantity_only(deploy):
    class FixedQuantity(Scripted):
        capital_sizing = False
        backtest_note = "Use fixed units."

    c = deploy(dep("opt", strategy=FixedQuantity, quantity=65, max_position=650, max_order_qty=650))
    inst = by_key(c, "opt")
    r = c.patch(f"/api/strategies/{inst['id']}", json={"size_mode": "capital", "capital_per_trade": 100000}, headers=AUTH)
    assert r.status_code == 422 and "fixed quantity" in r.json()["detail"]
    assert c.patch(f"/api/strategies/{inst['id']}", json={"fixed_quantity": 130}, headers=AUTH).status_code == 200
    catalog = {d["key"]: d for d in c.get("/api/strategies/catalog", headers=AUTH).json()["strategies"]}
    assert catalog["opt"]["capital_sizing"] is False and catalog["opt"]["backtest_note"]


def test_timeframe_can_lock_quantity_in_the_api(deploy):
    class LockedQuantity(Scripted):
        @classmethod
        def fixed_quantity_for_timeframe(cls, timeframe):
            return 65 if timeframe == "5m" else None

    key = "locked-quantity"
    client = deploy(dep(key, strategy=LockedQuantity, timeframe="5m", quantity=65, max_position=650))
    instance = by_key(client, key)
    assert instance["fixed_quantity"] == instance["total_quantity"] == 65
    url = f"/api/strategies/{instance['id']}"
    rejected = client.patch(url, json={"fixed_quantity": 130}, headers=AUTH)
    assert rejected.status_code == 422 and "65 units" in rejected.json()["detail"]
    allowed = client.patch(url, json={"fixed_quantity": 65}, headers=AUTH)
    assert allowed.status_code == 200 and allowed.json()["fixed_quantity"] == 65


def test_13l_quantity_can_be_edited_from_frontend_api(deploy):
    production = next(
        value for value in deployments.DEPLOYMENTS
        if value.key == "nifty-adaptive-premium-reset-13l"
    )
    c = deploy(production)
    inst = by_key(c, production.key)

    updated = c.patch(
        f"/api/strategies/{inst['id']}",
        json={"fixed_quantity": 130},
        headers=AUTH,
    )
    assert updated.status_code == 200
    assert updated.json()["fixed_quantity"] == updated.json()["total_quantity"] == 130

    partial_lot = c.patch(
        f"/api/strategies/{inst['id']}",
        json={"fixed_quantity": 131},
        headers=AUTH,
    )
    assert partial_lot.status_code == 422
    assert "whole number of 65-unit lots" in partial_lot.json()["detail"]

    over_limit = c.patch(
        f"/api/strategies/{inst['id']}",
        json={"fixed_quantity": 1_820},
        headers=AUTH,
    )
    assert over_limit.status_code == 422
    assert "at most 1800 units" in over_limit.json()["detail"]


def test_before_market_open_boundary_in_ist():
    from datetime import timezone as tz
    from zoneinfo import ZoneInfo

    from app.strategies.base import before_market_open
    IST = ZoneInfo("Asia/Kolkata")
    assert before_market_open(datetime(2026, 11, 2, 9, 14, 59, tzinfo=IST))
    assert not before_market_open(datetime(2026, 11, 2, 9, 15, tzinfo=IST))
    assert not before_market_open(datetime(2026, 11, 2, 3, 45, tzinfo=tz.utc))  # 09:15 IST
    assert before_market_open(datetime(2026, 11, 2, 3, 44, tzinfo=tz.utc))
