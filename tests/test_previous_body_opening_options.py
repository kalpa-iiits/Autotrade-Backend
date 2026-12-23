from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Candle
from app.core import broker_service, db
from app.orders.schemas import Side
from app.strategies import runner as runner_module
from app.strategies.builtin import previous_body_breakout as body
from app.strategies.opening_option_pairs import NIFTY_SPOT, OPEN_REFERENCE_TP50_KEY, PREVIOUS_BODY_KEY
from tests.conftest import ACCOUNT, AUTH, run, runtime
from tests.test_opening_option_pairs import CREDENTIALS, SELECTION, option

OPEN = SELECTION.replace(minute=15)


def test_api_arms_previous_body_at_one_of_its_seven_timeframes(client):
    created = client.post("/api/accounts", headers=AUTH, json={
        "broker": "arrow", "label": "Offline Arrow", "credentials": CREDENTIALS,
    }).json()
    endpoint = "/api/strategies/opening-option-pair"
    params = {"account_id": created["id"], "deployment_key": PREVIOUS_BODY_KEY, "timeframe": "30m"}
    assert client.post(endpoint, headers=AUTH, json=params | {"timeframe": "2m"}).status_code == 422
    response = client.post(endpoint, headers=AUTH, json=params | {"ce_quantity": 65, "pe_quantity": 65})
    assert response.status_code == 201, response.text
    legs = response.json()["strategies"]
    assert {leg["opening_option"]["side"] for leg in legs} == {"CE", "PE"}
    assert all(leg["status"] == "stopped" and leg["opening_option"]["armed"] for leg in legs)
    assert all(leg["timeframe"] == "30m" and len(leg["timeframes"]) == 7 for leg in legs)
    assert all(leg["fixed_quantity"] == leg["lot_size"] == 65 and leg["opening_option"]["lots"] == 1 for leg in legs)

    detail = client.get(f"/api/strategies/catalog/{PREVIOUS_BODY_KEY}", headers=AUTH).json()
    assert detail["opening_option_details"]["default_lot_size"] == 65
    settings = {item["name"]: item["value"] for item in detail["opening_option_details"]["params"]}
    assert settings["selection_time"] == "09:15"
    assert settings["strike_offset"] == 200
    assert "entry_long" in {rule["kind"] for rule in detail["opening_option_details"]["rules"]}
    assert "entry_short" not in {rule["kind"] for rule in detail["opening_option_details"]["rules"]}
    assert "entry_short" in {rule["kind"] for rule in detail["rules"]}
    manual = client.post("/api/strategies", headers=AUTH, json={
        "account_id": ACCOUNT, "deployment_key": PREVIOUS_BODY_KEY, "timeframe": "1m", "symbol": "NSE:SBIN-EQ",
    })
    assert manual.status_code == 201, manual.text


def test_single_option_breakout_adds_only_the_selected_put(client):
    account_id = client.post("/api/accounts", headers=AUTH, json={
        "broker": "arrow", "label": "Offline Arrow", "credentials": CREDENTIALS,
    }).json()["id"]
    key = body.PREVIOUS_BODY_SINGLE_OPTION_KEY
    params = {"account_id": account_id, "deployment_key": key, "timeframe": "3m"}
    assert client.post("/api/strategies", headers=AUTH,
                       json=params | {"symbol": NIFTY_SPOT}).status_code == 422
    symbol = "NFO:NIFTY29DEC26P25000"
    added = client.post("/api/strategies", headers=AUTH, json=params | {"symbol": symbol})
    assert added.status_code == 201, added.text
    strategy = added.json()
    assert strategy["symbol"] == symbol and strategy["status"] == "stopped"
    assert strategy.get("opening_option") is None

    rows = client.get("/api/strategies", headers=AUTH, params={"account_id": account_id}).json()["strategies"]
    assert [(row["deployment_key"], row["symbol"]) for row in rows] == [(key, symbol)]
    detail = client.get(f"/api/strategies/catalog/{key}", headers=AUTH).json()
    assert {rule["kind"] for rule in detail["rules"]} == {"entry_long", "exit", "risk"}


@pytest.mark.parametrize("minutes", [1, 3, 5, 10, 15, 30, 60])
def test_market_open_buys_each_leg_and_can_reenter_in_the_same_candle(client, monkeypatch, minutes):
    runner = client.app.state.strategy_runner
    selector = runner.market_open_options
    service = runtime(client).service
    broker = service.broker
    now = OPEN
    for module in (body, broker_service, db, runner_module):
        monkeypatch.setattr(module, "utcnow", lambda: now)
    monkeypatch.setattr(service, "name", "fyers")
    monkeypatch.setattr(service._orders_limit, "acquire", AsyncMock())
    ce, pe = option(24_100, "CE"), option(24_500, "PE")
    monkeypatch.setattr(broker, "get_option_contracts", AsyncMock(return_value=[
        ce, pe, option(24_300, "CE"), option(24_700, "PE"),
    ]))
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=65))
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))
    monkeypatch.setattr(broker, "stream_index_snapshot", lambda _: (24530, int(OPEN.timestamp())))
    broker.prices.update({ce.symbol: 100, pe.symbol: 300})
    history_ready = False

    async def history(symbol, resolution, start, end):
        if symbol == NIFTY_SPOT:
            return [Candle(OPEN, 24340, 24550, 24330, 24530)] if history_ready else []
        premium = 100 if symbol == ce.symbol else 300
        return [Candle(OPEN + timedelta(minutes=i), premium, premium + 2, premium - 1, premium + 1)
                for i in range(minutes)]

    monkeypatch.setattr(broker, "get_history", history)

    rows = run(client, selector.arm_pair, ACCOUNT, {}, {"CE": 65, "PE": 130}, PREVIOUS_BODY_KEY, f"{minutes}m")
    crossover = run(client, runner.opening_options.arm_pair, ACCOUNT, {}, {}, OPEN_REFERENCE_TP50_KEY)
    run(client, selector.prepare, OPEN - timedelta(seconds=10))
    assert not runner.running
    run(client, selector.prepare, OPEN)
    assert not runner.running
    history_ready = True
    now = OPEN + timedelta(seconds=2)
    run(client, selector.prepare, now)
    assert not any(leg.id in runner.running for leg in crossover)
    call, put = (runner.running[row.id] for row in rows)
    assert (call.symbol, put.symbol) == (ce.symbol, pe.symbol)
    assert call.config.strategy_state["spot"] == 24340
    assert call.config.strategy_state["spot_epoch"] == int(OPEN.timestamp())
    assert call.config.fixed_quantity == call.lot_size == 65
    assert put.config.fixed_quantity == 130
    assert all(leg.config.timeframe == f"{minutes}m" for leg in (call, put))

    async def trade(symbol, price):
        broker.prices[symbol] = price
        await runner.on_tick(ACCOUNT, symbol, price, at=now)
        await runner.drain()

    run(client, trade, ce.symbol, 108)
    run(client, trade, pe.symbol, 292)
    assert not broker.orders

    now = OPEN + timedelta(minutes=minutes, seconds=1)
    run(client, trade, NIFTY_SPOT, 24999)
    run(client, trade, ce.symbol, 99.90)
    run(client, trade, pe.symbol, 299.90)
    assert not broker.orders
    run(client, trade, ce.symbol, 101.10)
    assert call.position == 65 and put.position == 0
    entry = next(iter(broker.orders.values()))
    assert (entry.symbol, entry.side, entry.limit_price) == (ce.symbol, Side.BUY, 102.05)
    run(client, trade, pe.symbol, 301.10)
    assert call.position == 65 and put.position == 130
    assert any(
        (order.symbol, order.side, order.limit_price) == (pe.symbol, Side.BUY, 302.05)
        for order in broker.orders.values()
    )

    new_timeframe = "15m" if minutes != 15 else "30m"
    with pytest.raises(ValueError, match="settle"):
        run(client, selector.arm_pair, ACCOUNT, {}, {}, PREVIOUS_BODY_KEY, new_timeframe)

    now += timedelta(seconds=1)
    run(client, trade, ce.symbol, 100)
    assert call.position == 0 and put.position == 130
    run(client, trade, pe.symbol, 300)
    assert call.position == put.position == 0
    order_count = len(broker.orders)
    run(client, trade, ce.symbol, 99.90)
    assert call.position == put.position == 0
    assert len(broker.orders) == order_count

    run(client, trade, ce.symbol, 101.10)
    run(client, trade, pe.symbol, 301.10)
    assert call.position == 65 and put.position == 130

    now += timedelta(seconds=1)
    run(client, trade, ce.symbol, 301.10)
    run(client, broker._match_limit_orders)
    run(client, runner.drain)
    assert call.position == 0 and put.position == 130
    assert any(order.symbol == ce.symbol and order.side == Side.SELL and order.limit_price == 301.10
               for order in broker.orders.values())
    order_count = len(broker.orders)
    run(client, trade, ce.symbol, 101.50)  # Within the chase cap, but still above the breakout.
    assert call.position == 0
    assert len(broker.orders) == order_count
    run(client, trade, ce.symbol, 100.50)
    run(client, trade, ce.symbol, 101.10)
    assert call.position == 65

    now += timedelta(days=1)
    assert not selector.can_open(call.config)
    assert not selector.can_open(put.config)
