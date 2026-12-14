from datetime import datetime, timedelta
from time import monotonic_ns
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import select

from app.accounts.models import BrokerAccount
from app.brokers.base import Depth, OptionContract
from app.core import broker_service, db
from app.strategies import runner as runner_module
from app.strategies.builtin import nifty_open_reference_futures as opening
from app.strategies.builtin import nifty_open_reference_futures_tp50 as opening_tp50
from app.strategies.models import StrategyInstance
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


@pytest.mark.parametrize(("deployment_key", "target"), [(None, 100), (OPEN_REFERENCE_TP50_KEY, 50)])
def test_one_snapshot_starts_independent_stream_only_legs(client, monkeypatch, deployment_key, target):
    runner = client.app.state.strategy_runner
    service = runtime(client).service
    broker = service.broker
    monkeypatch.setattr(service, "name", "fyers")
    now = [PREOPEN - timedelta(minutes=1)]
    for module in (db, opening, opening_tp50, runner_module, broker_service):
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
    assert subscribe.await_args_list[1].args == (sorted([call.symbol, put.symbol]),)
    unsubscribe.assert_awaited_once_with([NIFTY_SPOT])
    assert runner.running[ids["CE"]].symbol == call.symbol
    assert runner.running[ids["PE"]].symbol == put.symbol

    async def tick(contract, price):
        broker.prices[contract.symbol] = price
        await runner.on_tick(ACCOUNT, contract.symbol, price, at=now[0], received_ns=monotonic_ns(),
                             traded_epoch=int(now[0].timestamp()))
        await runner.running[ids[contract.kind]].ticks.join()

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

    async def checkpoints():
        await runner.drain()
        async with db.session() as session:
            rows = (await session.scalars(select(StrategyInstance).where(StrategyInstance.id.in_(ids.values())))).all()
        return {row.id: row.strategy_state for row in rows}

    saved = run(client, checkpoints)
    assert saved[ids["CE"]]["opening_reference"] == 12_000
    assert saved[ids["PE"]]["opening_reference"] == 10_500
    timing = client.get(f"/api/strategies/{ids['CE']}/latency", headers=AUTH).json()["tick_to_dispatch"]
    assert timing["samples"] == 1
    assert timing["p50_ms"] == timing["p95_ms"] == timing["p99_ms"]

    run(client, runner.stop, ids["CE"])
    run(client, runner.start, ids["CE"])
    recovered = runner.running[ids["CE"]]
    assert recovered.position == 65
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
    run(client, tick, put, 105.60 + target)
    run(client, runner.drain)
    assert runner.running[ids["PE"]].position == 0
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

    run(client, tick, call, 120.55 + target)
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
    assert all("opening_reference" not in state for state in run(client, checkpoints).values())
    now[0] += timedelta(minutes=1)
    run(client, tick, call, 123)
    run(client, tick, put, 108)
    fresh = run(client, checkpoints)
    assert fresh[ids["CE"]]["opening_reference"] == 12_300
    assert fresh[ids["PE"]]["opening_reference"] == 10_800

    reset = client.patch(f"/api/strategies/{ids['PE']}", headers=AUTH, json={"fixed_quantity": None})
    assert reset.status_code == 200 and reset.json()["fixed_quantity"] is None
    assert runner.running[ids["PE"]].strategy.ctx.quantity == 50

    stopped = client.post("/api/strategies/stop-all", headers=AUTH)
    assert set(stopped.json()["stopped"]) == set(ids.values())
    for instance_id in ids.values():
        leg = client.get(f"/api/strategies/{instance_id}", headers=AUTH).json()
        assert not leg["opening_option"]["armed"]
