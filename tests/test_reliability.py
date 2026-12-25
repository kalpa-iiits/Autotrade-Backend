"""Reliability guarantees: reconciliation with the broker, isolation of slow consumers, the
single-process lock, rate limiting, ledger failures that are retried instead of dropped,
exact money, and /health."""

import asyncio
import sqlite3
import threading
import time
from datetime import date
from decimal import Decimal

import pytest
from alembic import command
from fastapi.testclient import TestClient
from pydantic import BaseModel
from sqlalchemy import create_engine, select

import app.main
from app.accounts.models import BrokerApiUsage
from app.brokers import OrderError, zerodha
from app.brokers.zerodha import ZerodhaBroker
from app.core import db
from app.core.broker_service import BrokerService, DailyApiQuotaExceeded
from app.core.config import settings
from app.core.connections import ConnectionManager
from app.core.db import alembic_config
from app.core.instance_lock import AlreadyRunning, InstanceLock, lock_path
from app.core.ratelimit import RateLimiter
from app.orders.models import OrderRecord
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Position, Product, Side
from app.strategies.base import Strategy, Tick
from app.strategies.runner import StrategyError
from app.trades.models import Fill
from tests.conftest import TOKEN, run, runtime
from tests.test_fyers import FakeSocket, make_broker
from tests.test_strategies import (  # noqa: F401
    CLOCK_SCRIPT,
    SCRIPT,
    SYM,
    Scripted,
    by_key,
    deploy,
    dep,
    signals,
    start_strategy,
    tick,
)
from tests.test_zerodha import FakeKite, FakeWS

AUTH = {"Authorization": f"Bearer {TOKEN}"}


def place_limit(client, price=1.0, qty=2):
    r = client.post("/api/accounts/1/orders", json={"symbol": SYM, "side": "BUY", "quantity": qty,
                                         "order_type": "LIMIT", "limit_price": price}, headers=AUTH)
    assert r.status_code == 201, r.text
    return r.json()


# ---------- reconciliation ----------


def test_strategy_startup_reconciliation_requires_broker_position_match(deploy):
    c = deploy(dep("reconcile"))
    inst = start_strategy(c, "reconcile")
    SCRIPT.append(("buy",))
    tick(c)

    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    running = runner.running[inst["id"]]
    # Recorded fills and the live broker position agree.
    run(c, runner._reconcile_broker_state, running.config, service)

    # A broker-side/manual discrepancy is not guessed through: startup must stop for review.
    service.broker.positions[SYM].quantity = 2
    with pytest.raises(StrategyError, match=r"database 1, broker 2"):
        run(c, runner._reconcile_broker_state, running.config, service)


def test_strategy_startup_reconciliation_rejects_unmatched_open_order(deploy):
    c = deploy(dep("reconcile-order"))
    inst = start_strategy(c, "reconcile-order")
    order = place_limit(c, price=1, qty=1)  # manual/app order on the strategy symbol

    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    running = runner.running[inst["id"]]
    with pytest.raises(StrategyError, match=rf"unmatched broker open orders.*{order['id']}"):
        run(c, runner._reconcile_broker_state, running.config, service)


def test_options_reconciliation_rejects_unrecorded_broker_option_position(deploy):
    class OptionExecutingScripted(Scripted):
        reconcile_option_positions = True

    c = deploy(dep("reconcile-option", strategy=OptionExecutingScripted))
    inst = start_strategy(c, "reconcile-option")
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    running = runner.running[inst["id"]]
    symbol = "NSE:NIFTY071124700CE"
    service.broker.positions[symbol] = Position(symbol=symbol, quantity=65, avg_price=100)

    with pytest.raises(StrategyError, match=rf"{symbol}: database 0, broker 65"):
        run(c, runner._reconcile_broker_state, running.config, service)


def test_renamed_adaptive_seller_reconciles_unrecorded_option_position(deploy):
    from app.strategies.builtin.nifty_trailing_reversal_itm_option_seller import (
        NiftyTrailingReversalOptimizedITMOptionSeller,
    )

    deployment = dep(
        "reconcile-adaptive-seller",
        strategy=NiftyTrailingReversalOptimizedITMOptionSeller,
        symbol="NSE:NIFTY50-INDEX",
        quantity=65,
        max_order_qty=1_800,
        max_position=1_800,
        max_orders_per_day=100,
    )
    c = deploy(deployment)
    inst = start_strategy(c, deployment.key)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    running = runner.running[inst["id"]]
    symbol = "NSE:NIFTY26N2425900PE"
    service.broker.positions[symbol] = Position(symbol=symbol, quantity=-65, avg_price=950)

    assert running.config.strategy == "nifty_adaptive_premium_reset_seller"
    with pytest.raises(StrategyError, match=rf"{symbol}: database 0, broker -65"):
        run(c, runner._reconcile_broker_state, running.config, service)


@pytest.mark.parametrize("trade_during_reconciliation", [False, True])
def test_periodic_reconciliation_holds_entries_and_resumes_same_worker(
    deploy, monkeypatch, trade_during_reconciliation,
):
    class AuditStrategy(Scripted):
        pass

    AuditStrategy.trade_during_reconciliation = trade_during_reconciliation
    c = deploy(dep("periodic-reconcile", strategy=AuditStrategy))
    inst = start_strategy(c, "periodic-reconcile")
    SCRIPT.append(("buy",))
    tick(c)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"  # exercise the real-account gate with the deterministic fake broker
    running = runner.running[inst["id"]]
    worker = running.worker

    run(c, runner._reconcile_running)  # matching state stays live
    assert inst["id"] in runner.running

    service.broker.positions[SYM].quantity = 2
    run(c, runner._reconcile_running)
    assert runner.running[inst["id"]] is running and running.worker is worker and not worker.done()
    got = _status(c, inst["id"])
    assert got["status"] == "error" and got["active"] is True
    assert "database 1, broker 2" in got["last_error"]
    assert not running.strategy.ctx.entry_orders_available
    active = c.get("/api/strategies?status=running", headers=AUTH).json()["strategies"]
    assert any(row["id"] == inst["id"] for row in active)
    for command in [("buy",), ("sell", 2)]:
        SCRIPT.append(command)
        tick(c)
        assert "new entries are paused" in signals(c, inst["id"])[0]["message"]
    assert len(service.broker.orders) == 1

    with monkeypatch.context() as patch:
        _break_order_book(service, patch)
        run(c, runner._reconcile_running)
        assert runner.running[inst["id"]] is running and running.reconciliation_hold

    service.broker.positions[SYM].quantity = 1
    run(c, runner._reconcile_running)
    assert runner.running[inst["id"]] is running and running.worker is worker
    assert _status(c, inst["id"])["status"] == "running"
    assert _status(c, inst["id"])["last_error"] is None
    SCRIPT.append(("buy",))
    tick(c)
    assert running.position == 2


def test_reconciliation_hold_allows_only_broker_verified_closes(deploy):
    c = deploy(dep("held-close"))
    inst = start_strategy(c, "held-close")
    SCRIPT.append(("buy",))
    tick(c)
    runner = c.app.state.strategy_runner
    service = runtime(c).service
    service.name = "fyers"
    running = runner.running[inst["id"]]
    position = service.broker.positions[SYM]
    position.product = Product.INTRADAY
    position.quantity = 2
    run(c, runner._reconcile_running)

    SCRIPT.append(("exit",))
    tick(c)
    assert running.position == 1 and len(service.broker.orders) == 1

    position.quantity = 1
    SCRIPT.append(("exit",))
    tick(c)
    assert running.position == 0 and len(service.broker.orders) == 2
    assert running.reconciliation_hold
    run(c, runner._reconcile_running)
    assert not running.reconciliation_hold


def test_fast_audit_only_reconciles_held_strategies_on_a_shared_account(deploy, monkeypatch):
    c = deploy(dep("held-strategy"), dep("healthy-strategy"))
    held = start_strategy(c, "held-strategy")
    healthy = start_strategy(c, "healthy-strategy")
    runner = c.app.state.strategy_runner
    runtime(c).service.name = "fyers"
    runner.running[held["id"]].reconciliation_hold = True
    reconciled = []

    async def reconcile(config, service, snapshot, *, running):
        reconciled.append(config.id)
        return {}

    monkeypatch.setattr(runner, "_reconcile_broker_state", reconcile)

    run(c, lambda: runner._reconcile_running(account_ids={1}, held_only=True))
    assert reconciled == [held["id"]]
    assert not runner.running[held["id"]].reconciliation_hold

    reconciled.clear()
    run(c, runner._reconcile_running)
    assert set(reconciled) == {held["id"], healthy["id"]}


class KeepRunningOnAuditError(Scripted):
    keep_running_on_reconciliation_error = True


@pytest.mark.parametrize("failure", ["flat_snapshot", "unavailable"])
def test_open_reference_policy_keeps_worker_and_position_in_error(deploy, monkeypatch, failure):
    c = deploy(dep("keep-active", strategy=KeepRunningOnAuditError))
    inst = start_strategy(c, "keep-active")
    SCRIPT.append(("buy",))
    tick(c)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"
    running = runner.running[inst["id"]]
    worker = running.worker
    orders_before = set(service.broker.orders)

    async def flat_snapshot():
        return []

    async def unavailable():
        raise OrderError("Temporary broker snapshot failure")

    with monkeypatch.context() as patch:
        patch.setattr(service.broker, "get_positions",
                      flat_snapshot if failure == "flat_snapshot" else unavailable)
        run(c, runner._reconcile_running)
        assert runner.running[inst["id"]] is running
        assert running.worker is worker and not worker.done()
        assert running.position == service.broker.positions[SYM].quantity == 1
        state = _status(c, inst["id"])
        assert state["status"] == "error" and state["active"] is True
        assert state["last_error"].endswith("(retrying automatically)")
        active = c.get("/api/strategies?status=running", headers=AUTH).json()["strategies"]
        assert any(row["id"] == inst["id"] for row in active)
        SCRIPT.append(("exit", "should remain gated during an audit error"))
        tick(c)
        assert running.position == 1 and set(service.broker.orders) == orders_before

    run(c, runner._reconcile_running)
    assert runner.running[inst["id"]] is running and running.worker is worker
    assert running.position == 1 and set(service.broker.orders) == orders_before
    assert _status(c, inst["id"])["status"] == "running"
    assert _status(c, inst["id"])["last_error"] is None


def test_open_reference_policy_retries_startup_mismatch_without_closing(deploy, monkeypatch):
    c = deploy(dep("keep-active-start", strategy=KeepRunningOnAuditError))
    inst = start_strategy(c, "keep-active-start")
    SCRIPT.append(("buy",))
    tick(c)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"
    orders_before = set(service.broker.orders)
    run(c, runner.stop, inst["id"])

    async def flat_snapshot():
        return []

    with monkeypatch.context() as patch:
        patch.setattr(service.broker, "get_positions", flat_snapshot)
        response = c.post(f"/api/strategies/{inst['id']}/start", headers=AUTH)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "error"
        assert response.json()["active"] is True
        assert inst["id"] in runner._retries
        run(c, runner._recover_stopped_unknown_submissions)
        assert set(service.broker.orders) == orders_before
        assert service.broker.positions[SYM].quantity == 1

    run(c, runner._retry_one, inst["id"])
    assert runner.running[inst["id"]].position == 1
    assert set(service.broker.orders) == orders_before
    assert _status(c, inst["id"])["status"] == "running"


def test_persisted_legacy_reconciliation_error_is_kept_active(deploy):
    definition = dep("legacy-keep-active", strategy=KeepRunningOnAuditError)
    c = deploy(definition)
    runner = c.app.state.strategy_runner
    inst = start_strategy(c, definition.key)
    run(c, runner.stop, inst["id"], "error", "StrategyError: Broker state mismatch; strategy not resumed")
    run(c, runner.sync, [definition])
    status = _status(c, inst["id"])
    assert status["status"] == "error" and status["active"] is True
    assert status["last_error"].endswith("(retrying automatically)")


@pytest.mark.parametrize("endpoint", ["get_orders", "get_positions"])
def test_missing_periodic_snapshot_allows_trading_until_confirmed_mismatch(deploy, monkeypatch, endpoint):
    class TradeWithoutSnapshot(Scripted):
        trade_without_periodic_snapshot = True

    c = deploy(dep("missing-audit", strategy=TradeWithoutSnapshot))
    inst = start_strategy(c, "missing-audit")
    SCRIPT.append(("buy",))
    tick(c)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"
    running = runner.running[inst["id"]]

    async def rate_limited():
        raise OrderError("You've reached your API request limit. Please retry later.")

    with monkeypatch.context() as patch:
        patch.setattr(service.broker, endpoint, rate_limited)
        run(c, runner._reconcile_running)
        assert runner.running[inst["id"]] is running
        SCRIPT.extend([("exit",), ("buy",)])
        tick(c)
        assert running.position == 0
        tick(c)
        assert running.position == 1

    run(c, runner._reconcile_running)
    assert runner.running[inst["id"]] is running
    service.broker.positions[SYM].quantity = 2
    run(c, runner._reconcile_running)
    assert runner.running[inst["id"]] is running and running.reconciliation_hold
    assert "database 1, broker 2" in _status(c, inst["id"])["last_error"]


def _status(c, instance_id):
    return c.get(f"/api/strategies/{instance_id}", headers=AUTH).json()


def _wait_running(c, instance_id, running=True, timeout=3.0, *, require_persisted_status=False):
    runner = c.app.state.strategy_runner
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (instance_id in runner.running) == running and (
            not require_persisted_status or (_status(c, instance_id)["status"] == "running") == running
        ):
            return True
        time.sleep(0.02)
    return False


def _break_order_book(service, monkeypatch):
    """Make the broker's order book fail; returns a function that makes it answer again."""
    original = service.broker.get_orders

    async def down():
        raise ConnectionError("Fyers unreachable")
    monkeypatch.setattr(service.broker, "get_orders", down)
    return lambda: monkeypatch.setattr(service.broker, "get_orders", original)


def test_strategy_stopped_by_a_broker_blip_resumes_when_the_broker_is_back(deploy, monkeypatch):
    c = deploy(dep("blip"))
    inst = start_strategy(c, "blip")
    SCRIPT.append(("buy",))
    tick(c)  # an open position
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"  # exercise the real-account gate with the deterministic fake broker

    restore = _break_order_book(service, monkeypatch)
    run(c, runner._reconcile_running)
    assert inst["id"] not in runner.running
    got = _status(c, inst["id"])
    assert got["status"] == "error" and got["last_error"].endswith("(retrying automatically)")

    restore()  # Fyers answers again
    run(c, runner.retry_now)  # e.g. the account reconnected
    # The worker is registered before its running status is committed.
    assert _wait_running(c, inst["id"], require_persisted_status=True)
    assert runner.running[inst["id"]].position == 1  # resumed holding its position


def test_failed_retry_backs_off_and_keeps_trying(deploy, monkeypatch):
    import app.strategies.runner as runner_mod
    c = deploy(dep("backoff"))
    inst = start_strategy(c, "backoff")
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"
    _break_order_book(service, monkeypatch)
    run(c, runner._reconcile_running)

    first_delay = runner._retries[inst["id"]][1]
    run(c, runner.retry_now)
    time.sleep(0.3)  # the retry runs and fails again
    assert inst["id"] not in runner.running
    assert runner._retries[inst["id"]][1] == min(first_delay * 2, runner_mod.RETRY_MAX_DELAY)
    assert _status(c, inst["id"])["last_error"].endswith("(retrying automatically)")


def test_reconciliation_hold_survives_worker_reconstruction(deploy):
    c = deploy(dep("mismatch"))
    inst = start_strategy(c, "mismatch")
    SCRIPT.append(("buy",))
    tick(c)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"
    service.broker.positions[SYM].quantity = 2  # e.g. changed by hand in the Fyers app
    run(c, runner._reconcile_running)
    assert inst["id"] not in runner._retries
    held_status = _status(c, inst["id"])
    run(c, runner.stop, inst["id"], "error", held_status["last_error"])
    run(c, runner.resume)
    assert _status(c, inst["id"])["active"] is True
    assert inst["id"] not in runner.running and inst["id"] in runner._retries
    assert runner._retries[inst["id"]][1] == 10.0
    run(c, runner._retry_one, inst["id"])
    assert runner._retries[inst["id"]][1] == 10.0

    service.broker.positions[SYM].quantity = 1
    run(c, runner._retry_one, inst["id"])
    assert runner.running[inst["id"]].position == 1
    assert _status(c, inst["id"])["status"] == "running"


@pytest.mark.parametrize(("entry", "exit_side", "startup"), [
    ("buy", Side.SELL, True),
    ("sell", Side.BUY, False),
])
def test_broker_confirmed_full_exit_is_attributed_and_strategy_resumes(deploy, entry, exit_side, startup):
    c = deploy(dep("reconciled-exit", quantity=2))
    inst = start_strategy(c, "reconciled-exit")
    SCRIPT.append((entry,))
    tick(c)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"

    if startup:
        run(c, runner.stop, inst["id"], "running")  # reconstruct from persisted state
    else:
        # A flat position snapshot can precede the broker's order-book update.
        exposure = service.broker.positions.pop(SYM)
        run(c, runner._reconcile_running)
        held_worker = runner.running[inst["id"]].worker
        assert runner.running[inst["id"]].reconciliation_hold
        assert _status(c, inst["id"])["last_error"].endswith("(retrying automatically)")
        assert len(signals(c, inst["id"])) == 1
        service.broker.positions[SYM] = exposure

    exits = [
        run(c, service.broker.place_order, PlaceOrder(
            action="place_order", symbol=SYM, quantity=1, side=exit_side, order_type=OrderType.MARKET,
        ))
        for _ in range(2)
    ]
    if startup:
        run(c, runner.resume)
    else:
        run(c, runner._reconcile_running)
        assert runner.running[inst["id"]].worker is held_worker
    running = runner.running[inst["id"]]
    assert running.position == 0 and running.positions == {}
    assert running.strategy.ctx.broker_exit_reconciled
    assert _status(c, inst["id"])["last_error"] is None
    attributed = signals(c, inst["id"])
    assert {s["order_id"] for s in attributed if s["reason"] == "Reconciled broker exit"} == {
        order.id for order in exits
    }
    assert len(service.broker.orders) == 3
    assert running.orders_today == 1
    run(c, runner.stop, inst["id"], "running")
    run(c, runner.resume)
    assert len(signals(c, inst["id"])) == 3


def test_broker_exit_with_mixed_position_ownership_is_not_attributed(deploy):
    c = deploy(dep("mixed-exit"))
    inst = start_strategy(c, "mixed-exit")
    SCRIPT.append(("buy",))
    tick(c)
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"
    for side, quantity in [(Side.BUY, 1), (Side.SELL, 2)]:
        run(c, service.broker.place_order, PlaceOrder(
            action="place_order", symbol=SYM, side=side, quantity=quantity, order_type=OrderType.MARKET,
        ))
    run(c, runner._reconcile_running)
    assert runner.running[inst["id"]].reconciliation_hold
    assert "database 1, broker 0" in _status(c, inst["id"])["last_error"]
    assert len(signals(c, inst["id"])) == 1


def test_stopping_by_hand_ends_the_retries(deploy, monkeypatch):
    c = deploy(dep("hand-stop"))
    inst = start_strategy(c, "hand-stop")
    runner = c.app.state.strategy_runner
    service = c.app.state.accounts.get(1).service
    service.name = "fyers"
    restore = _break_order_book(service, monkeypatch)
    run(c, runner._reconcile_running)
    restore()

    r = c.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH)
    assert r.status_code == 200, r.text
    run(c, runner.retry_now)
    assert not _wait_running(c, inst["id"], timeout=0.5)
    assert _status(c, inst["id"])["status"] == "stopped"
    assert inst["id"] not in runner._retries


def test_server_start_resumes_an_instance_that_was_waiting_to_retry(deploy):
    from app.strategies.runner import RETRY_NOTE
    c = deploy(dep("restart-retry"))
    inst = start_strategy(c, "restart-retry")
    runner = c.app.state.strategy_runner
    run(c, runner.stop, inst["id"], "error", "Could not resume: Broker not connected" + RETRY_NOTE)
    assert inst["id"] not in runner.running

    run(c, runner.resume)  # what startup does
    assert inst["id"] in runner.running


def test_concurrent_starts_run_one_instance(deploy):
    c = deploy(dep("double-start"))
    inst = by_key_id(c, "double-start")
    runner = c.app.state.strategy_runner
    created = []
    original = runner._start

    async def counting(instance_id, *, manual_start=False):
        before = instance_id in runner.running
        await original(instance_id, manual_start=manual_start)
        if not before and instance_id in runner.running:
            created.append(runner.running[instance_id])

    runner._start = counting

    async def both():
        await asyncio.gather(runner.start(inst), runner.start(inst))

    run(c, both)
    assert len(created) == 1

def test_resync_applies_updates_the_socket_never_delivered(client, monkeypatch):
    brokers = client.app.state.accounts.get(1).service
    order = place_limit(client)  # far below the price: stays open
    # The broker fills it, but the update is lost (socket down): only its order book knows.
    paper_order = brokers.broker.orders[order["id"]]
    paper_order.status, paper_order.filled_quantity, paper_order.filled_price = OrderStatus.FILLED, 2, 1.0

    assert run(client, brokers.resync) == 1
    history = client.get("/api/accounts/1/orders/history", headers=AUTH).json()
    assert (history[0]["status"], history[0]["filled_quantity"]) == ("FILLED", 2)
    assert client.get("/api/trades/open", headers=AUTH).json()["totals"]["count"] == 1  # fill recorded
    assert run(client, brokers.resync) == 0  # nothing missed any more
    health = client.get("/api/accounts/1", headers=AUTH).json()["connection"]["broker"]
    assert health["resynced_orders"] == 1 and health["last_resync_at"] is not None


def test_resync_replays_known_ledger_state_for_an_exact_unknown_client_id(client):
    service = runtime(client).service
    existing = place_limit(client)
    order = service.broker.orders[existing["id"]]
    resolved = []

    async def resolve(update):
        resolved.append(update.client_order_id)
        service.confirm_client_order_id(update.client_order_id)

    service._unknown_outcome.add(order.client_order_id)
    service.on_order_update(resolve)
    assert run(client, service.resync) == 1
    assert resolved == [order.client_order_id]
    assert run(client, service.resync) == 0


def test_resync_persists_a_late_client_tag_without_replaying_unchanged_fill(client):
    from app.orders.history import find_by_client_order_id

    service = runtime(client).service
    order = Order(id="tag-later", symbol=SYM, side=Side.BUY, quantity=2, order_type=OrderType.MARKET,
                  status=OrderStatus.FILLED, filled_quantity=2, filled_price=100)
    run(client, service.broker._record, order)
    service.broker.orders[order.id] = order.model_copy(update={"client_order_id": "latertag"})
    assert run(client, service.resync) == 1
    recorded = run(client, find_by_client_order_id, 1, "latertag")
    assert recorded.id == order.id and recorded.filled_quantity == 2
    assert run(client, service.resync) == 0
    assert client.get("/api/trades/open", headers=AUTH).json()["totals"]["count"] == 1


def test_resync_unblocks_a_strategy_waiting_on_a_lost_fill(deploy, monkeypatch):
    c = deploy(dep("a"))
    inst = start_strategy(c, "a")
    runner, brokers = c.app.state.strategy_runner, c.app.state.accounts.get(1).service
    SCRIPT.append(("buy",))
    tick(c)
    order = c.post(
        "/api/accounts/1/orders",
        json={"symbol": SYM, "side": "SELL", "quantity": 1,
              "order_type": "LIMIT", "limit_price": 1_000},
        headers=AUTH,
    ).json()
    # As if the strategy had placed this closing order: it owns it and awaits the fill.
    running = runner.running[inst["id"]]
    running.pending_order_id, runner._order_owner[(1, order["id"])] = order["id"], inst["id"]

    paper_order = brokers.broker.orders[order["id"]]
    paper_order.status, paper_order.filled_quantity, paper_order.filled_price = OrderStatus.FILLED, 1, 1.0
    CLOCK_SCRIPT.append(("buy",))
    run(c, brokers.resync)
    run(c, runner.drain)
    assert (running.pending_order_id, running.position) == (None, 1)
    assert not CLOCK_SCRIPT  # the terminal order update woke the strategy immediately


def test_zerodha_reconnect_triggers_resync(monkeypatch):
    monkeypatch.setattr(zerodha, "RECONNECT_DELAY", 0)

    class TwoConnections:
        def __init__(self):
            self.sockets = [FakeWS(), FakeWS()]

        def __call__(self, url):
            return self._connections()

        async def _connections(self):
            for ws in self.sockets:
                yield ws
            await asyncio.Event().wait()

    async def go():
        connect = TwoConnections()
        broker = ZerodhaBroker(api_key="k", access_token="t", kite=FakeKite(), connect=connect)
        reconnects = []

        async def on_reconnect():
            reconnects.append(True)

        broker.on_reconnect(on_reconnect)
        await broker.start()
        await asyncio.sleep(0.01)
        assert reconnects == []  # first connect: nothing missed
        await connect.sockets[0].close()  # connection drops
        for _ in range(100):
            if reconnects:
                break
            await asyncio.sleep(0.01)
        assert reconnects == [True]
        await broker.stop()

    asyncio.run(go())


def test_fyers_reconnect_triggers_resync_and_events_stay_in_order():
    async def go():
        broker, _ = make_broker()
        reconnects, seen, active = [], [], [0]

        async def on_reconnect():
            reconnects.append(True)

        async def on_tick(symbol, price):
            active[0] += 1
            assert active[0] == 1, "listeners must never run concurrently"
            await asyncio.sleep(0)
            seen.append(price)
            active[0] -= 1

        broker.on_reconnect(on_reconnect)
        broker.on_tick(on_tick)
        await broker.start()
        await broker.subscribe([SYM])
        data_sock, order_sock = FakeSocket.instances

        def burst():  # the SDK thread delivers a burst faster than listeners handle it
            for i in range(50):
                data_sock.kwargs["on_message"]({"symbol": SYM, "ltp": float(i + 1)})
        t = threading.Thread(target=burst)
        t.start()
        t.join()
        order_sock.kwargs["on_connect"]()  # the SDK reconnected the order socket
        await asyncio.sleep(0.2)
        assert seen == [float(i + 1) for i in range(50)]
        assert reconnects == [True]
        await broker.stop()

    asyncio.run(go())


# ---------- slow consumers are isolated ----------

def test_slow_websocket_client_is_disconnected_not_waited_for():
    class StuckWS:
        client = "stuck"
        closed_with = None

        async def send_json(self, message):
            await asyncio.Event().wait()  # never finishes

        async def close(self, code, reason):
            self.closed_with = code

    class FastWS:
        client = "fast"

        def __init__(self):
            self.got = []

        async def send_json(self, message):
            self.got.append(message["i"])

    async def go():
        cm = ConnectionManager(max_queue=2)
        stuck, fast = StuckWS(), FastWS()
        cm.add(stuck)
        cm.add(fast)
        for i in range(6):
            await asyncio.wait_for(cm.broadcast({"i": i}), timeout=0.5)  # never blocks
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        assert stuck not in cm.subscriptions and cm.evicted == 1 and stuck.closed_with == 1013
        assert fast.got == list(range(6))

    asyncio.run(go())


GATE: dict = {}


class Blocking(Strategy):
    """Test strategy whose tick handling waits until GATE["open"] is set."""
    name = "test_blocking"

    class Params(BaseModel):
        pass

    async def on_tick(self, tick: Tick) -> None:
        await GATE["open"].wait()


def test_slow_strategy_does_not_stall_the_feed(deploy, monkeypatch):
    monkeypatch.setattr(settings, "strategy_queue_size", 2)
    c = deploy(dep("slow", strategy=Blocking))
    inst = start_strategy(c, "slow")
    runner = c.app.state.strategy_runner

    async def feed():
        GATE["open"] = asyncio.Event()
        await runner.on_tick(1, SYM, 1.0)
        await asyncio.sleep(0.01)  # the worker takes tick 1 and blocks on it
        for price in (2.0, 3.0, 4.0, 5.0):
            await asyncio.wait_for(runner.on_tick(1, SYM, price), timeout=0.5)  # returns at once
        return runner.running[inst["id"]].dropped_ticks

    assert run(c, feed) == 2  # queue holds 2: ticks 2 and 3 were dropped for 4 and 5
    health = c.get("/health")
    assert health.json()["strategies"]["dropped_ticks"] == 2
    assert health.json()["status"] == "degraded"
    # Stopping a stuck strategy still works.
    assert c.post(f"/api/strategies/{inst['id']}/stop", headers=AUTH).json()["status"] == "stopped"


# ---------- single process ----------

def test_second_lock_holder_is_refused(tmp_path):
    first, second = InstanceLock(tmp_path / "a.lock"), InstanceLock(tmp_path / "a.lock")
    first.acquire()
    with pytest.raises(AlreadyRunning, match="already running"):
        second.acquire()
    first.release()
    second.acquire()  # free again once the first one is gone
    second.release()


def test_server_refuses_to_start_twice():
    holder = InstanceLock(lock_path(settings.lock_file, settings.database_url))
    holder.acquire()
    try:
        with pytest.raises(AlreadyRunning):
            with TestClient(app.main.app):
                pass
    finally:
        holder.release()


def test_lock_file_defaults_next_to_the_sqlite_file(tmp_path):
    assert lock_path("", f"sqlite+aiosqlite:///{tmp_path}/x.db") == tmp_path / "x.lock"
    assert lock_path("/run/at.lock", "postgresql+asyncpg://h/db").as_posix() == "/run/at.lock"


# ---------- rate limit ----------


def test_option_chain_warm_quota_is_account_scoped_and_survives_service_restart(
    client, monkeypatch,
):
    import app.core.broker_service as broker_service_module

    day = [date(2026, 12, 1)]
    monkeypatch.setattr(broker_service_module, "_today_ist", lambda: day[0])
    response = client.post(
        "/api/accounts", json={"broker": "paper", "label": "Other"}, headers=AUTH,
    )
    assert response.status_code == 201, response.text
    other_account = response.json()["id"]

    async def unused_broker():
        raise AssertionError("quota reservation does not need a broker")

    first = runtime(client).service
    restarted = BrokerService(
        settings, unused_broker, name="fyers", account_id=first.account_id,
    )
    other = runtime(client, other_account).service

    async def scenario():
        await first.reserve_option_chain_request(2)
        # A fresh service has no in-memory count; it must reconstruct from the durable row.
        await restarted.reserve_option_chain_request(2)
        with pytest.raises(DailyApiQuotaExceeded):
            await first.reserve_option_chain_request(2)
        with pytest.raises(DailyApiQuotaExceeded):
            await restarted.reserve_option_chain_request(2)

        # The same daily limit belongs to each broker account, not the process or strategy.
        await other.reserve_option_chain_request(2)
        day[0] = date(2026, 12, 2)
        await restarted.reserve_option_chain_request(2)

        async with db.session() as session:
            rows = list(await session.scalars(
                select(BrokerApiUsage).order_by(
                    BrokerApiUsage.account_id, BrokerApiUsage.trading_day,
                )
            ))
        return [
            (row.account_id, row.trading_day, row.resource, row.count) for row in rows
        ]

    assert run(client, scenario) == [
        (first.account_id, date(2026, 12, 1), "option_chain_warm", 2),
        (first.account_id, date(2026, 12, 2), "option_chain_warm", 1),
        (other_account, date(2026, 12, 1), "option_chain_warm", 1),
    ]


def test_rate_limiter_spaces_out_calls():
    async def go():
        limiter = RateLimiter(rate=20, burst=1)
        start = time.monotonic()
        for _ in range(5):
            await limiter.acquire()
        return time.monotonic() - start

    assert asyncio.run(go()) >= 0.18  # 4 waits of 1/20 s


def test_rate_limiter_reports_monotonic_token_waits_without_wall_clock_sleep():
    async def go():
        now = 0.0

        def clock():
            return now

        async def advance(seconds):
            nonlocal now
            now += seconds

        limiter = RateLimiter(rate=2, burst=1, clock=clock, sleep=advance)
        await limiter.acquire()  # the burst token is immediate
        await limiter.acquire()  # the next token is available after 0.5 seconds
        return limiter.snapshot()

    stats = asyncio.run(go())
    assert stats["acquisitions"] == 2
    assert stats["throttled_acquisitions"] == 1
    assert stats["pending"] == stats["cancelled_acquisitions"] == 0
    assert stats["last_wait_seconds"] == stats["max_wait_seconds"] == 0.5
    assert stats["total_wait_seconds"] == 0.5
    assert stats["average_wait_seconds"] == 0.25


def test_rate_limiter_reports_oldest_pending_age_and_cleans_up_cancellation():
    async def go():
        now = 0.0
        sleeping = asyncio.Event()
        never_release = asyncio.Event()

        def clock():
            return now

        async def block(_seconds):
            sleeping.set()
            await never_release.wait()

        limiter = RateLimiter(rate=1, burst=1, clock=clock, sleep=block)
        await limiter.acquire()
        waiting = asyncio.create_task(limiter.acquire())
        await sleeping.wait()
        now = 0.75
        while_waiting = limiter.snapshot()
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        return while_waiting, limiter.snapshot()

    waiting, cancelled = asyncio.run(go())
    assert waiting["pending"] == waiting["max_pending"] == 1
    assert waiting["oldest_pending_seconds"] == 0.75
    assert cancelled["pending"] == cancelled["oldest_pending_seconds"] == 0
    assert cancelled["cancelled_acquisitions"] == 1


def test_rate_limiter_protective_request_borrows_without_waiting_behind_entry():
    async def go():
        now = 0.0
        normal_sleeping = asyncio.Event()
        never_release = asyncio.Event()

        def clock():
            return now

        async def block(_seconds):
            normal_sleeping.set()
            await never_release.wait()

        limiter = RateLimiter(
            rate=1, burst=1, priority_borrow=1, clock=clock, sleep=block,
        )
        await limiter.acquire()  # consume the ordinary burst token
        normal = asyncio.create_task(limiter.acquire())
        await normal_sleeping.wait()

        # The normal caller is waiting for the next token, but it no longer holds the lock.
        # A protective order consumes the reserved future token immediately.
        await limiter.acquire(priority=True)
        stats = limiter.snapshot()
        normal.cancel()
        with pytest.raises(asyncio.CancelledError):
            await normal
        return stats

    stats = asyncio.run(go())
    assert stats["priority_acquisitions"] == 1
    assert stats["acquisitions"] == 2
    assert stats["pending"] == 1


def test_second_protective_request_waits_only_until_borrow_threshold():
    async def go():
        now = 0.0

        def clock():
            return now

        async def advance(seconds):
            nonlocal now
            now += seconds

        limiter = RateLimiter(
            rate=8, burst=1, priority_borrow=1, clock=clock, sleep=advance,
        )
        await limiter.acquire()
        await limiter.acquire(priority=True)  # borrows immediately: token balance is -1
        await limiter.acquire(priority=True)  # only 1/8s is needed to reach the zero threshold
        return limiter.snapshot()

    stats = asyncio.run(go())
    assert stats["priority_acquisitions"] == 2
    assert stats["last_wait_seconds"] == pytest.approx(0.125)


def test_fyers_rate_limits_bound_rolling_windows_and_reserve_protective_capacity():
    async def go():
        now = 0.0

        async def advance(seconds):
            nonlocal now
            now += seconds

        limiter = RateLimiter(rate=8, priority_borrow=1,
                              rolling_limits=((1.0, 10, 1), (60.0, 200, 12)),
                              clock=lambda: now, sleep=advance)
        sends = []
        for _ in range(188):
            await limiter.acquire()
            sends.append(now)
        assert now < 60
        for _ in range(12):
            await limiter.acquire(priority=True)
            sends.append(now)
        assert now < 60

        await limiter.acquire(priority=True)
        assert now == 60
        sends.append(now)
        assert all(sum(at <= other < at + 1 for other in sends) <= 10 for at in sends)
        assert all(sum(at <= other < at + 60 for other in sends) <= 200 for at in sends)

    asyncio.run(go())


# ---------- ledger failures ----------

def test_ledger_failure_is_retried_and_pauses_trading(deploy, monkeypatch):
    c = deploy(dep("a"))
    inst = start_strategy(c, "a")
    ledger, brokers = c.app.state.accounts.get(1).ledger, c.app.state.accounts.get(1).service
    order = Order(id="lost1", symbol=SYM, side=Side.BUY, quantity=3, order_type=OrderType.MARKET,
                  status=OrderStatus.FILLED, filled_quantity=3, filled_price=100.5)

    real_apply = ledger._apply_order

    async def broken(s, o):
        raise RuntimeError("disk full")

    monkeypatch.setattr(ledger, "_apply_order", broken)
    run(c, ledger.on_order, order)
    r = c.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "failing"
    assert r.json()["accounts"]["ledger_unhealthy"] == 1  # public: a count, no details
    detail = c.get("/api/accounts/1", headers=AUTH).json()["connection"]["ledger"]
    assert detail == {"healthy": False, "unsaved_orders": 1, "last_error": "RuntimeError: disk full"}
    assert brokers.records_reliable() is False

    SCRIPT.append(("buy",))
    tick(c)
    blocked = signals(c, inst["id"])[0]
    assert blocked["outcome"] == "blocked" and "ledger" in blocked["message"]

    monkeypatch.setattr(ledger, "_apply_order", real_apply)  # the database is back
    run(c, ledger.retry)
    assert ledger.healthy and c.get("/health").status_code == 200

    async def saved():
        async with db.session() as s:
            return (await s.get(OrderRecord, (1, "lost1"))).filled_quantity
    assert run(c, saved) == 3  # the update was not lost


# ---------- money ----------

def test_money_is_exact(client):
    ledger = client.app.state.accounts.get(1).ledger
    for i, (side, price) in enumerate([(Side.BUY, 0.1), (Side.BUY, 0.2), (Side.SELL, 0.3)]):
        run(client, ledger.on_order, Order(
            id=f"m{i}", symbol="NSE:X", side=side, quantity=1 if side == Side.BUY else 2,
            order_type=OrderType.MARKET, status=OrderStatus.FILLED,
            filled_quantity=1 if side == Side.BUY else 2, filled_price=price))
    closed = client.get("/api/trades/closed", headers=AUTH).json()
    # (0.3 - 0.15) * 2 with floats is 0.29999999999999993.
    assert closed["positions"][0]["realized_pnl"] == 0.3

    async def prices():
        async with db.session() as s:
            return [f.price for f in await s.scalars(select(Fill).order_by(Fill.id))]
    assert run(client, prices) == [Decimal("0.1"), Decimal("0.2"), Decimal("0.3")]


def test_money_migration_keeps_values(tmp_path):
    path = tmp_path / "old.db"
    with create_engine(f"sqlite:///{path}").begin() as conn:
        command.upgrade(alembic_config(conn), "900261617dfe")
        conn.exec_driver_sql(
            "insert into fills (id, broker, order_id, symbol, side, quantity, price, filled_at) "
            "values ('f', 'paper', 'o', 'NSE:X', 'BUY', 1, 101.1, '2026-01-01')")

    async def go():
        await db.init(f"sqlite+aiosqlite:///{path}")
        try:
            async with db.session() as s:
                return (await s.get(Fill, "f")).price
        finally:
            await db.close()

    assert asyncio.run(go()) == Decimal("101.1")
    assert sqlite3.connect(path).execute("select price from fills").fetchone() == (1011000,)


# ---------- auth ----------

def test_rest_api_token_only_in_the_header(client):
    assert client.get(f"/api/accounts/1/funds?token={TOKEN}").status_code == 401  # would leak into logs
    assert client.get("/api/accounts/1/funds", headers=AUTH).status_code == 200


# ---------- health ----------

def test_health_reports_components(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] is True
    assert body["accounts"]["active"] == body["accounts"]["connected"] == 1
    assert body["accounts"]["ledger_unhealthy"] == 0
    assert "admin" not in str(body) and "Paper" not in str(body)  # public: nothing per user
    detail = client.get("/api/accounts/1", headers=AUTH).json()["connection"]
    assert {"ticks_received", "stream_error", "last_resync_at"} <= set(detail["broker"])
    assert set(detail["websockets"]) == {"orders", "tickers"}


def by_key_id(client, key):
    return by_key(client, key)["id"]
