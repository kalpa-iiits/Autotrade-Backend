import asyncio
from dataclasses import replace
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Candle
from app.orders.schemas import OrderStatus, OrderType, Side
from app.strategies import runner as runner_module
from app.strategies.backtest import Simulation
from app.strategies.builtin.previous_body_breakout import (
    IST, PREVIOUS_BODY_SINGLE_OPTION_KEY, SQUARE_OFF_REASON, TARGET_REASON,
)
from app.strategies.deployments import DEPLOYMENTS
from tests.conftest import ACCOUNT, run, runtime
from tests.test_strategies import AUTH, SYM, deploy, start_strategy  # noqa: F401

DEPLOYMENT = next(dep for dep in DEPLOYMENTS if dep.key == "previous-body-breakout")
START = datetime(2030, 1, 2, 9, 15, tzinfo=IST)
TIMEFRAME_CASES = [
    ("1m", 1, 0),
    ("3m", 3, 0),
    ("5m", 5, 0),
    ("10m", 10, 5),
    ("15m", 15, 0),
    ("30m", 30, 15),
    ("60m", 60, 15),
]


def replay(rows, timeframe="1m"):
    candles = [Candle(START + timedelta(minutes=offset), *ohlc) for offset, ohlc in rows]
    sim = Simulation(DEPLOYMENT, SYM, timeframe, daily=[], tick_size=0.05)
    asyncio.run(sim.run(candles))
    return sim.trades


def test_body_breakout_reverses_and_takes_target_in_the_same_candle():
    trades = replay([
        (0, (800, 820, 790, 802)),
        # The gap is through the chase cap. On retracement the activated long limit
        # fills at 803.05, then the previous body low reverses it at 800.
        (1, (804, 807, 595, 800)),
        # A new confirmed body is required after the short target.
        (2, (800, 800, 800, 800)),
    ])

    long, short = trades
    assert (long.direction, long.entry_price, long.exit_price, long.quantity) == ("LONG", 803.05, 800, 1)
    assert (short.direction, short.entry_price, short.exit_price, short.exit_reason) == (
        "SHORT", 800, 600, TARGET_REASON,
    )
    assert long.exit_at == short.entry_at


def test_short_breakout_reverses_long_with_zero_chase():
    deployment = replace(DEPLOYMENT, params={"max_chase_points": 0})
    sim = Simulation(deployment, SYM, "1m", daily=[], tick_size=0.05)
    asyncio.run(sim.run([
        Candle(START, 802, 830, 790, 800),
        Candle(START + timedelta(minutes=1), 799.95, 1005, 799, 1002),
    ]))

    short, long = sim.trades
    assert (short.direction, short.entry_price, short.exit_price) == ("SHORT", 799.95, 802)
    assert (long.direction, long.entry_price, long.exit_price, long.exit_reason) == (
        "LONG", 802, 1002, TARGET_REASON,
    )


def test_unfilled_gap_order_is_replaced_at_close_and_wicks_do_not_set_stops():
    trades = replay([
        (0, (800, 830, 770, 802)),
        (1, (804, 808, 803.10, 806)),
        (2, (806, 807, 805, 806)),
        (344, (807, 808, 807, 807.50)),
    ])
    trade, = trades
    assert trade.entry_price == 806.05
    assert trade.exit_price == 807.50
    assert trade.exit_reason == SQUARE_OFF_REASON
    assert trade.exit_at == START.replace(hour=15, minute=0)


@pytest.mark.parametrize("timeframe, minutes, cutoff_minute", TIMEFRAME_CASES)
def test_timeframes_anchor_candles_to_market_open(timeframe, minutes, cutoff_minute):
    cutoff = START.replace(hour=15, minute=cutoff_minute)
    last_minute = (cutoff - START) // timedelta(minutes=1) - 1
    trades = replay([
        (0, (800, 802, 800, 802)),
        (minutes, (803, 803, 803, 803)),
        (last_minute, (804, 804, 804, 804)),
    ], timeframe)
    trade, = trades
    assert trade.entry_at == START + timedelta(minutes=minutes)
    assert trade.exit_at == cutoff
    assert trade.exit_reason == SQUARE_OFF_REASON


def test_catalog_deployment_and_strategy_tester_expose_all_timeframes(deploy):
    client = deploy(replace(DEPLOYMENT, symbol=SYM))
    url = f"/api/strategies/catalog/{DEPLOYMENT.key}"
    timeframes = [timeframe for timeframe, _, _ in TIMEFRAME_CASES]
    catalog = client.get(url, headers=AUTH)
    assert catalog.status_code == 200
    assert catalog.json()["timeframes"] == timeframes
    assert catalog.json()["default_timeframe"] == "1m"

    end = datetime.now(IST).date() - timedelta(days=1)
    params = {"account_id": ACCOUNT, "symbol": SYM, "start": end - timedelta(days=7), "end": end}
    matrix = client.get(f"{url}/performance/matrix", params=params, headers=AUTH)
    assert matrix.status_code == 200, matrix.text
    assert list(matrix.json()["timeframes"]) == timeframes

    for timeframe in timeframes:
        response = client.post("/api/strategies", headers=AUTH, json={
            "account_id": ACCOUNT, "deployment_key": DEPLOYMENT.key, "symbol": "NSE:TCS-EQ",
            "timeframe": timeframe,
        })
        assert response.status_code == 201, response.text
        assert (response.json()["timeframe"], response.json()["status"]) == (timeframe, "stopped")


@pytest.mark.parametrize("key", [DEPLOYMENT.key, PREVIOUS_BODY_SINGLE_OPTION_KEY])
def test_strategy_tester_replays_buy_only_with_same_candle_reentry(deploy, monkeypatch, key):
    symbol = "NFO:NIFTY29DEC26C25300" if key == PREVIOUS_BODY_SINGLE_OPTION_KEY else "NSE:NIFTY25JAN24000CE"
    deployment = replace(next(dep for dep in DEPLOYMENTS if dep.key == key), symbol=symbol)
    client = deploy(deployment)
    broker = runtime(client).service.broker
    opening = (datetime.now(IST) - timedelta(days=1)).replace(hour=9, minute=15, second=0, microsecond=0)
    candles = [
        Candle(opening, 800, 820, 790, 802),
        Candle(opening + timedelta(minutes=1), 802.10, 809, 799, 803),
        Candle(opening + timedelta(minutes=2), 803, 804, 803, 804),
    ]
    monkeypatch.setattr(broker, "get_contract_history", AsyncMock(
        side_effect=lambda symbol, resolution, start, end: (
            candles if resolution == "1" and start <= opening.date() <= end else []
        ),
    ))
    params = {"account_id": ACCOUNT, "symbol": symbol, "timeframe": "1m",
              "start": opening.date(), "end": opening.date()}
    response = client.get(f"/api/strategies/catalog/{key}/performance", params=params, headers=AUTH)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["symbol"] == symbol
    assert report["summary"]["short"]["trades"] == 0
    first_trade, second_trade = report["trades"]
    assert first_trade["direction"] == second_trade["direction"] == "LONG"
    assert first_trade["exit_price"] == 800
    assert first_trade["exit_at"][:16] == second_trade["entry_at"][:16]
    assert client.app.state.strategy_runner.deployments[key].strategy is deployment.strategy


@pytest.mark.parametrize("timeframe, minutes, cutoff_minute", TIMEFRAME_CASES)
def test_paper_broker_dispatches_each_order_before_persistence(
    deploy, monkeypatch, timeframe, minutes, cutoff_minute,
):
    now = START
    monkeypatch.setattr(runner_module, "utcnow", lambda: now)
    client = deploy(replace(DEPLOYMENT, symbol=SYM, timeframe=timeframe))
    row = start_strategy(client, DEPLOYMENT.key)
    runner = client.app.state.strategy_runner
    broker = runtime(client).service.broker
    running = runner.running[row["id"]]

    broker_client_ids = set()
    persisted_client_ids = set()
    release_persistence = asyncio.Event()
    place_order = broker.place_order
    persist_intent = runner._persist_submission_intent

    async def observe_send(request):
        key = (ACCOUNT, request.client_order_id)
        pending = runner._pending_submissions[key]
        assert pending.intent_persisted is not None
        assert not pending.intent_persisted.done()
        assert pending.signal.timings["submission_dispatch_first"]
        if not pending.closing:
            body = pending.signal.timings[runner_module.SUBMISSION_STRATEGY_STATE]["body"]
            assert body["low"] <= body["high"]
        broker_client_ids.add(request.client_order_id)
        return await place_order(request)

    async def delay_intent(signal, client_id, *args, **kwargs):
        assert client_id in broker_client_ids
        assert kwargs["after_dispatch"] is True
        await release_persistence.wait()
        await persist_intent(signal, client_id, *args, **kwargs)
        persisted_client_ids.add(client_id)

    monkeypatch.setattr(broker, "place_order", observe_send)
    monkeypatch.setattr(runner, "_persist_submission_intent", delay_intent)

    async def publish(price):
        broker.prices[SYM] = price
        await broker._match_limit_orders()
        await runner.on_tick(ACCOUNT, SYM, price, at=now)
        await running.ticks.join()

    def feed(seconds, price):
        nonlocal now
        now = START + timedelta(seconds=seconds)
        run(client, publish, price)

    feed(0, 800)
    duration = minutes * 60
    feed(duration - 10, 802)
    feed(duration, 804)
    entry, = broker.orders.values()
    assert (entry.order_type, entry.side, entry.limit_price, entry.status) == (
        OrderType.LIMIT, Side.BUY, 803.05, OrderStatus.OPEN,
    )
    feed(2 * duration, 805)
    assert entry.status == OrderStatus.CANCELLED
    assert running.position == 1
    long_target = list(broker.orders.values())[-1]
    assert (long_target.side, long_target.limit_price, long_target.status) == (
        Side.SELL, 1005, OrderStatus.OPEN,
    )

    feed(2 * duration + 10, 804)
    reversal = next(o for o in broker.orders.values() if o.order_type == OrderType.MARKET)
    assert running.position == -1
    assert long_target.status == OrderStatus.CANCELLED
    assert (reversal.side, reversal.quantity, reversal.filled_price) == (Side.SELL, 2, 804)

    feed(2 * duration + 20, 604)
    assert running.position == 0
    assert len(broker.orders) == 5
    feed(2 * duration + 30, 810)
    assert len(broker.orders) == 5

    feed(3 * duration, 811)
    assert running.position == 1
    target = list(broker.orders.values())[-1]
    assert target.limit_price == 1011

    async def square_off():
        running.enqueue(runner_module.Clock(now))
        await running.ticks.join()

    now = START.replace(hour=15, minute=cutoff_minute)
    run(client, square_off)
    assert target.status == OrderStatus.CANCELLED
    assert running.position == 0
    exit_order = list(broker.orders.values())[-1]
    assert (exit_order.order_type, exit_order.side, exit_order.quantity) == (OrderType.MARKET, Side.SELL, 1)

    assert len(broker_client_ids) == 8
    assert not persisted_client_ids

    async def finish_persistence():
        release_persistence.set()
        await runner.drain()

    run(client, finish_persistence)
    assert persisted_client_ids == broker_client_ids
