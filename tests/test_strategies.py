import asyncio
from collections import deque
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import select

from app.core.config import settings
from app.main import app
from app.orders.schemas import Order, OrderStatus, OrderType, Product, Side
from app.strategies import deployments
from app.strategies.base import Bar, BarBuilder, Strategy, Tick
from app.strategies.builtin.sma_crossover import SmaCrossover
from app.strategies.deployment import Deployment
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


def instance(client, instance_id):
    return client.get(f"/api/strategies/{instance_id}", headers=AUTH).json()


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
    assert deployments.DEPLOYMENTS
    assert all(d.max_position == 1_800 for d in deployments.DEPLOYMENTS)
    assert all((d.max_order_qty or d.quantity) >= 1_800 for d in deployments.DEPLOYMENTS)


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

    async def depth(self, symbol):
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


@pytest.mark.parametrize(("side", "position", "closing"), [
    ("SELL", 0, False),     # opening a short
    ("SELL", -30, False),   # increasing a partially filled short
    ("BUY", -30, True),     # covering a partially filled short
    ("SELL", 30, True),     # closing a long hedge
    ("BUY", 30, False),     # increasing a long hedge
])
def test_restarted_option_chase_classifies_order_from_position(
        options, monkeypatch, side, position, closing):
    quiet, instance_record = options()
    limit = 1000 if side == "SELL" else 1  # deliberately leave the paper order open
    response = quiet.post("/api/accounts/1/orders", json={
        "symbol": OPT, "side": side, "quantity": 65,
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
        ("SELL", 199.0, "FILLED"),  # protective exit: best bid 200 - 0.5%
    ]
    assert [s["message"] for s in reversed(signals(quiet, inst["id"]))] == [
        "Limit 201.00 (ask 200)", "Limit 199.00 (bid 200)"]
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

    async def unexpected_depth(self, symbol):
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

    async def counted_depth(self, symbol):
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
    assert option_orders(quiet)[1] == ("SELL", 199.0, "FILLED")
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 199.00 (bid 200)"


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

    assert option_orders(quiet)[1] == ("SELL", 199.0, "FILLED")
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 199.00 (bid 200)"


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

    async def stream_depth(symbol):
        assert symbol == OPT
        return Depth(bid=149.0, ask=150.0)

    async def unexpected_depth(symbol):
        raise AssertionError("fresh WebSocket BBO must avoid REST depth")

    monkeypatch.setattr(broker, "get_stream_depth", stream_depth)
    monkeypatch.setattr(broker, "get_depth", unexpected_depth)
    broker.prices[OPT] = 150.0
    SCRIPT.append(("buy", None, "websocket-first entry", OPT))
    tick(quiet)

    assert option_orders(quiet) == [("BUY", 150.75, "FILLED")]
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 150.75 (stream ask 150)"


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
    assert timing["tick_to_fill_received_ms"] >= timing["tick_to_broker_response_received_ms"]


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

    async def no_depth(self, symbol):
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

    async def no_depth(self, symbol):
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

    async def moving_depth(self, symbol):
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

    async def moving_depth(self, symbol):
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


def test_entry_is_cancelled_rather_than_chase_too_far(options):
    quiet, inst = options()
    BOOK["ask"] = 190.0
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    BOOK["ask"] = 205.0  # 206.05 would be 7.9% above 190.95
    wait(quiet)
    assert option_orders(quiet) == [("BUY", 190.95, "CANCELLED")]
    assert quiet.app.state.strategy_runner.running[inst["id"]].pending_order_id is None
    assert instance(quiet, inst["id"])["position"] == 0
    SCRIPT.append(("buy", None, "again", OPT))  # free to place another order
    tick(quiet)
    assert signals(quiet, inst["id"])[0]["outcome"] == "placed"


def test_entry_is_cancelled_after_max_reprices(options, monkeypatch):
    monkeypatch.setattr(settings, "option_entry_max_reprices", 2)
    # Leave a deterministic margin between the first assertion and the third check that
    # cancels the order; the fixture's 20 ms interval is too close under scheduler jitter.
    monkeypatch.setattr(settings, "option_reprice_interval", 0.05)
    quiet, inst = options()
    BOOK["ask"] = 190.0  # stays stale: nothing to move to, it just sits
    SCRIPT.append(("buy", None, "entry", OPT))
    tick(quiet)
    wait(quiet, 0.03)
    assert option_orders(quiet)[0][2] == "OPEN"
    wait(quiet, 0.2)
    assert option_orders(quiet) == [("BUY", 190.95, "CANCELLED")]


def test_option_exit_uses_bid_without_ltp_override(options):
    quiet, inst = options()
    SCRIPT.extend([("buy", None, "entry", OPT), ("sell", 1, "stop", OPT)])
    tick(quiet)
    BOOK["bid"] = 260.0
    tick(quiet)
    assert option_orders(quiet)[1] == ("SELL", 258.7, "OPEN")
    assert signals(quiet, inst["id"])[0]["message"] == "Limit 258.70 (bid 260)"


def test_unfilled_option_exit_reprices_until_filled(options, monkeypatch):
    monkeypatch.setattr(settings, "option_exit_reprice_interval", 0.05)
    quiet, inst = options()
    SCRIPT.extend([("buy", None, "entry", OPT), ("sell", 1, "stop", OPT)])
    tick(quiet)
    BOOK["bid"] = 260.0
    tick(quiet)
    assert option_orders(quiet)[1] == ("SELL", 258.7, "OPEN")

    BOOK["bid"] = 200.0
    wait(quiet, 0.12)
    assert option_orders(quiet)[1] == ("SELL", 199.0, "FILLED")
    assert instance(quiet, inst["id"])["position"] == 0


def test_option_limit_price_rounds_to_the_tick():
    from app.orders.schemas import Side
    from app.strategies.runner import OPTION_SYMBOL, option_limit_price

    assert option_limit_price(187.33, Side.BUY, 3) == 192.95  # 192.9499 up to the next tick
    assert option_limit_price(187.33, Side.SELL, 3) == 181.7   # 181.7101 down
    assert option_limit_price(0.04, Side.SELL, 3) == 0.05      # never below one tick
    assert [bool(OPTION_SYMBOL.search(s)) for s in (OPT, "NFO:NIFTY25OCT25000PE", SYM, "NSE:NIFTY50-INDEX")] == [
        True, True, False, False]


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


def test_strategy_can_restrict_timeframes(deploy):
    from app.strategies.builtin.intraday_breakout import IntradayBreakout

    c = deploy(dep("brk", strategy=IntradayBreakout))
    assert add(c, "brk", "NSE:TCS-EQ", "60m").status_code == 422  # breakout allows up to 15m
    assert add(c, "brk", "NSE:TCS-EQ", "5m").status_code == 201
    with pytest.raises(ValueError, match="supports"):
        dep("x", strategy=IntradayBreakout, timeframe="60m")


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
    from app.strategies.builtin.intraday_breakout_options import IntradayBreakoutOptions

    c = deploy(dep("opt", strategy=IntradayBreakoutOptions, quantity=65, max_position=650, max_order_qty=650))
    inst = by_key(c, "opt")
    r = c.patch(f"/api/strategies/{inst['id']}", json={"size_mode": "capital", "capital_per_trade": 100000}, headers=AUTH)
    assert r.status_code == 422 and "fixed quantity" in r.json()["detail"]
    assert c.patch(f"/api/strategies/{inst['id']}", json={"fixed_quantity": 130}, headers=AUTH).status_code == 200
    catalog = {d["key"]: d for d in c.get("/api/strategies/catalog", headers=AUTH).json()["strategies"]}
    assert catalog["opt"]["capital_sizing"] is False and catalog["opt"]["backtest_note"]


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
