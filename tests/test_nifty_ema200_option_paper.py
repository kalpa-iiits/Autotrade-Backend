import asyncio
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Candle, OptionContract, OrderError
from app.orders.schemas import Order, OrderStatus, OrderType, Product, Side
from app.strategies.backtest import IST
from app.strategies.base import Tick
from app.strategies.builtin import nifty_ema200_option_paper as paper
from app.strategies.builtin.nifty_ema200_tp28 import EMA_EXIT, GOAL_EXIT, NIFTY_SPOT, TARGET_EXIT
from app.strategies.deployment import Deployment
from app.strategies.nifty_ema200_options import _replay_pair_day
from tests.test_strategies import deploy  # noqa: F401 (fixture)

DEPLOYMENT = Deployment(
    key="nifty-ema200-tp28-options",
    strategy=paper.NiftyEma200OptionPaper,
    symbol=NIFTY_SPOT,
    quantity=65,
    max_order_qty=1_800,
    max_position=1_800,
    max_orders_per_day=9_000,
    backtest_fixed_quantity=65,
)


def test_five_minute_option_paper_entry_and_intrabar_take_profit(monkeypatch):
    selection = datetime(2026, 12, 29, 9, 16, tzinfo=IST)
    day = selection.date()
    boundary = selection.replace(minute=20)
    call = OptionContract("NFO:NIFTY26DEC25100CE", "CE", 25100, day, 65)
    put = OptionContract("NFO:NIFTY26DEC25500PE", "PE", 25500, day, 65)
    prior = selection - timedelta(days=1)
    previous = [Candle(prior, 100, 100, 100, 100), Candle(prior.replace(minute=20), 100, 100, 100, 100)]
    monkeypatch.setattr(paper, "utcnow", lambda: selection)
    monkeypatch.setattr(paper, "archived_instrument_sessions", lambda *args: ({prior.date(): previous}, {}))
    ctx = SimpleNamespace(
        positions={}, pending_order_symbols=set(), strategy_state={}, dropped_ticks=0, order_pending=False,
        entry_orders_available=True, session_order_fills=AsyncMock(return_value=[]),
        preselect_option_symbols=AsyncMock(return_value=True), option_contracts=AsyncMock(return_value=[call, put]),
        history=AsyncMock(return_value=[Candle(selection, 25332, 25332, 25332, 25332)]),
        five_second_history=AsyncMock(return_value=[]), option_quantity=lambda lot: lot, log=lambda msg: None,
        buy=AsyncMock(), sell=AsyncMock(), close_position=AsyncMock(), save_strategy_state=AsyncMock(),
    )
    strategy = DEPLOYMENT.strategy(DEPLOYMENT.params_with_overrides({"ema_length": 2}), ctx, 300)

    async def run_paper():
        await strategy.on_start()
        await strategy.on_tick(Tick(call.symbol, 103, selection))
        await strategy.on_tick(Tick(call.symbol, 104, boundary - timedelta(seconds=1)))
        ctx.buy.assert_not_awaited()
        await strategy.on_tick(Tick(call.symbol, 105, boundary))
        ctx.buy.assert_awaited_once()
        assert ctx.buy.call_args.args == (65, "Five-minute close crossed above EMA 2")
        ctx.positions[call.symbol] = 65
        strategy.fills["filled-buy"] = call.symbol, Side.BUY, 65, 105
        await strategy.on_tick(Tick(call.symbol, 133, boundary + timedelta(seconds=1)))
        ctx.close_position.assert_awaited_once()
        assert ctx.close_position.call_args.args == (call.symbol, 65, TARGET_EXIT)

    asyncio.run(run_paper())


@pytest.mark.parametrize("starting_entries", [0, 49])
def test_paper_and_backtester_agree_on_option_entry_and_exit(monkeypatch, starting_entries):
    day = date(2026, 12, 29)
    selection = datetime.combine(day, time(9, 16), IST)
    clock = [selection]
    start = selection + timedelta(seconds=5)
    call = OptionContract("NFO:NIFTY26DEC25100CE", "CE", 25100, day, 65)
    put = OptionContract("NFO:NIFTY26DEC25500PE", "PE", 25500, day, 65)
    wrong = OptionContract("NFO:NIFTY26DEC25300CE", "CE", 25300, day, 65)
    previous = [Candle(selection - timedelta(days=1) + timedelta(seconds=5*i), 100, 100, 100, 100)
                for i in range(200)]
    monkeypatch.setattr(paper, "utcnow", lambda: clock[0])
    monkeypatch.setattr(paper, "archived_instrument_sessions", lambda *args: ({previous[0].start.date(): previous}, {}))
    earlier_fills = [(f"{i}-{side.value}", call.symbol if i % 2 else put.symbol, side, 65, 100)
                     for i in range(starting_entries) for side in (Side.BUY, Side.SELL)]
    ctx = SimpleNamespace(
        positions={}, pending_order_symbols=set(), strategy_state={}, dropped_ticks=0, order_pending=False,
        entry_orders_available=True, session_order_fills=AsyncMock(return_value=earlier_fills),
        preselect_option_symbols=AsyncMock(return_value=True),
        history=AsyncMock(return_value=[Candle(selection, 25332.55, 25335, 25330, 25332)]),
        option_contracts=AsyncMock(return_value=[wrong, put, call]),
        five_second_history=AsyncMock(side_effect=OrderError("FYERS not connected")),
        option_quantity=lambda lot: lot, log=lambda msg: None,
        save_strategy_state=AsyncMock(),
    )
    strategy = DEPLOYMENT.strategy(DEPLOYMENT.params, ctx, 5)
    fills = []
    quotes = {}

    def record(side, symbol, units, price, reason):
        event_time = clock[0]
        fills.append((side, symbol, units, price, event_time, reason))
        position = ctx.positions.get(symbol, 0) + (units if side == Side.BUY else -units)
        if position:
            ctx.positions[symbol] = position
        else:
            ctx.positions.pop(symbol)
        strategy.on_session_order_fill(Order(
            symbol=symbol, side=side, quantity=units, order_type=OrderType.MARKET,
            status=OrderStatus.FILLED, filled_quantity=units, filled_price=price,
            created_at=event_time, updated_at=event_time,
        ))

    async def buy(units, reason, *, symbol, **kwargs):
        record(Side.BUY, symbol, units, quotes[symbol], reason)

    async def sell(units, reason, *, symbol, **kwargs):
        record(Side.SELL, symbol, units, quotes[symbol], reason)

    async def close(symbol, units, reason, **kwargs):
        record(Side.SELL if units > 0 else Side.BUY, symbol, abs(units), quotes[symbol], reason)

    ctx.buy, ctx.sell, ctx.close_position = buy, sell, close

    async def tick(symbol, price, offset):
        clock[0] = start + timedelta(seconds=offset)
        quotes[symbol] = price
        await strategy.on_tick(Tick(symbol, price, clock[0], traded_epoch=int(clock[0].timestamp())))

    opens_and_closes = [(101, 101), (102, 103), (103, 103), (133, 99), (98, 96),
                        (96, 105), (106, 99), (98, 96), (96, 110), (111, 111), (111, 111)]
    profit_ticks = {1: 130, 4: 70, 7: 70, 9: 135}

    async def run_paper():
        await strategy.on_start()
        await strategy.on_clock(selection - timedelta(seconds=1))
        ctx.history.assert_not_awaited()
        await strategy.on_clock(selection)
        assert set(strategy.charts) == {call.symbol, put.symbol}
        for i, (opened, closed) in enumerate(opens_and_closes):
            await tick(put.symbol, 101, 5*i)
            await tick(call.symbol, opened, 5*i)
            if i in profit_ticks:
                if not starting_entries or i == 1:
                    assert ctx.positions
                await tick(call.symbol, profit_ticks[i], 5*i+1)
                assert not ctx.positions
            await tick(call.symbol, closed, 5*i+4)
        assert not ctx.positions
        assert strategy.halted == (starting_entries == 0)
    asyncio.run(run_paper())

    calls = [Candle(start + timedelta(seconds=5*i), opened, max(opened, closed, profit_ticks.get(i, opened)),
                    min(opened, closed, profit_ticks.get(i, opened)), closed)
             for i, (opened, closed) in enumerate(opens_and_closes)]
    puts = [Candle(bar.start, 101, 101, 101, 101) for bar in calls]
    trades, _, _ = _replay_pair_day(
        DEPLOYMENT, day, 500_000, 100, 1, {"CE": (call, previous, calls), "PE": (put, previous, puts)},
    )
    assert [(t.direction, t.exit_reason) for t in trades] == [
        ("LONG", TARGET_EXIT), ("SHORT", TARGET_EXIT), ("LONG", EMA_EXIT), ("SHORT", TARGET_EXIT), ("LONG", GOAL_EXIT),
    ]
    assert trades[2].exit_at == trades[3].entry_at
    assert {trade.option.symbol for trade in trades} == {call.symbol}
    expected = []
    for trade in trades:
        opening, closing = (Side.BUY, Side.SELL) if trade.long else (Side.SELL, Side.BUY)
        exit_at = trade.exit_at - timedelta(seconds=4) if trade.exit_reason in (TARGET_EXIT, GOAL_EXIT) else trade.exit_at
        expected.extend([
            (opening, trade.option.symbol, trade.quantity, trade.entry_price, trade.entry_at, trade.entry_reason),
            (closing, trade.option.symbol, trade.quantity, trade.exit_price, exit_at, trade.exit_reason),
        ])
    assert fills == (expected[:2] if starting_entries else expected)


def test_paper_option_instance_can_be_added_stopped(deploy):
    from tests.conftest import ACCOUNT
    from tests.test_strategies import AUTH

    client = deploy(DEPLOYMENT)
    catalog = client.get(f"/api/strategies/catalog/{DEPLOYMENT.key}", headers=AUTH).json()
    assert catalog["paper_only"] and catalog["backtest_default_market"] == "options"
    rows = client.get("/api/strategies", headers=AUTH, params={"account_id": ACCOUNT}).json()["strategies"]
    instance, = [row for row in rows if row["deployment_key"] == DEPLOYMENT.key]
    assert instance["status"] == "stopped"
    assert instance["symbol"] == NIFTY_SPOT


def test_vwap_arrow_confirms_a_15_minute_option_close_and_takes_profit_intrabar(monkeypatch):
    selection = datetime(2026, 12, 29, 9, 16, tzinfo=IST)
    opened = selection - timedelta(minutes=1)
    first, second, third = (opened + timedelta(minutes=i) for i in (15, 30, 45))
    day = selection.date()
    clock = [selection]
    call = OptionContract("NFO:NIFTY26DEC25100CE", "CE", 25100, day, 65)
    put = OptionContract("NFO:NIFTY26DEC25500PE", "PE", 25500, day, 65)
    monkeypatch.setattr(paper, "utcnow", lambda: clock[0])

    async def history(resolution, days, *, symbol=None):
        if symbol is None:
            return [Candle(selection, 25332, 25332, 25332, 25332)]
        return [Candle(opened, 100, 100, 100, 100, 1000)]

    ctx = SimpleNamespace(
        positions={}, pending_order_symbols=set(), strategy_state={}, dropped_ticks=0, order_pending=False,
        entry_orders_available=True, session_order_fills=AsyncMock(return_value=[]),
        preselect_option_symbols=AsyncMock(return_value=True), option_contracts=AsyncMock(return_value=[call, put]),
        history=history, option_quantity=lambda lot: lot, log=lambda msg: None,
        buy=AsyncMock(), sell=AsyncMock(), close_position=AsyncMock(), save_strategy_state=AsyncMock(),
    )
    strategy = paper.NiftyVwapOptionArrow(paper.NiftyVwapOptionArrow.Params(), ctx, 900)

    async def tick(at, price, volume):
        clock[0] = at
        await strategy.on_tick(Tick(call.symbol, price, at, traded_volume=volume))

    async def run_paper():
        await strategy.on_start()
        await tick(selection, 100, 1050)
        await tick(first - timedelta(seconds=1), 100, 2000)
        await tick(first, 100, 2010)
        await tick(second - timedelta(seconds=1), 110, 3000)
        ctx.buy.assert_not_awaited()
        await tick(second, 111, 3010)
        ctx.buy.assert_awaited_once()
        assert ctx.buy.call_args.args == (65, "Fifteen-minute close crossed above VWAP")
        assert ctx.buy.call_args.kwargs["product"] == Product.DELIVERY
        ctx.positions[call.symbol] = 65
        ctx.entry_order_id = "buy"
        strategy.on_session_order_fill(Order(
            id="buy", symbol=call.symbol, side=Side.BUY, quantity=65, order_type=OrderType.LIMIT,
            status=OrderStatus.FILLED, filled_quantity=65, filled_price=111, product=Product.DELIVERY,
            created_at=second, updated_at=second,
        ))
        await tick(second + timedelta(seconds=1), 231, 3100)
        assert ctx.close_position.call_args.args == (call.symbol, 65, "Position reached +120 points intrabar")
        assert ctx.close_position.call_args.kwargs["product"] == Product.DELIVERY
        ctx.positions.clear()
        strategy.fills["sell"] = call.symbol, Side.SELL, 65, 231
        await tick(third - timedelta(seconds=1), 99, 4000)
        await tick(third, 98, 4010)
        ctx.sell.assert_not_awaited()

    asyncio.run(run_paper())


def test_vwap_arrow_configures_on_arrow_with_the_requested_defaults(deploy, monkeypatch):
    from app.strategies.deployments import DEPLOYMENTS
    from tests.conftest import ACCOUNT, AUTH, run
    from tests.test_arrow_strategies import connect_arrow
    from tests.test_strategies import ensure_instance

    dep = next(item for item in DEPLOYMENTS if item.key == "nifty-vwap-15m-options-arrow")
    client = deploy(dep)
    catalog = client.get(f"/api/strategies/catalog/{dep.key}", headers=AUTH).json()
    assert catalog["execution_quantity_locked"]
    assert catalog["required_execution_brokers"] == ["arrow", "fyers"]
    assert catalog["backtest_references"] == ["vwap"]
    assert "ema_length" not in catalog
    assert "ema_length" not in {field["name"] for field in catalog["params"]}
    account_id, sdk, _ = connect_arrow(client, monkeypatch)
    run(client, ensure_instance, dep, account_id)
    rows = client.get("/api/strategies", headers=AUTH, params={"account_id": account_id}).json()["strategies"]
    instance, = [row for row in rows if row["deployment_key"] == dep.key]
    assert instance["status"] == "stopped"
    assert instance["timeframe"] == "15m"
    assert instance["quantity"] == 65
    assert instance["params"]["take_profit_points"] == 120
    assert instance["params"]["daily_profit_points"] == 200
    assert instance["params"]["daily_trade_cap"] == 200
    assert "ema_length" not in instance["params"]
    result = client.get(f"/api/strategies/catalog/{dep.key}/performance", headers=AUTH, params={
        "account_id": account_id, "symbol": NIFTY_SPOT, "timeframe": "15m", "backtest_reference": "ema",
    })
    assert result.status_code == 422
    assert "VWAP" in result.json()["detail"]
    rows = client.get("/api/strategies", headers=AUTH, params={"account_id": ACCOUNT}).json()["strategies"]
    paper_instance, = [row for row in rows if row["deployment_key"] == dep.key]
    refused = client.post(f"/api/strategies/{paper_instance['id']}/start", headers=AUTH)
    assert refused.status_code == 409 and "ARROW" in refused.json()["detail"]
    assert not sdk.calls


def test_vwap_routes_a_margin_limit_through_fyers_before_persisting_intent(deploy, monkeypatch):
    from app.accounts import registry
    from app.strategies.deployments import DEPLOYMENTS
    from tests.conftest import AUTH, run
    from tests.test_fyers import add_fyers_account, make_broker
    from tests.test_strategies import ensure_instance

    dep = next(item for item in DEPLOYMENTS if item.key == "nifty-vwap-15m-options-arrow")
    client = deploy(dep)
    broker, model = make_broker()
    monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.05))
    monkeypatch.setattr(model, "positions", lambda: {"s": "ok", "netPositions": []})
    monkeypatch.setattr(model, "orderbook", lambda: {"s": "ok", "orderBook": []})
    create_broker = registry.create_broker
    monkeypatch.setattr(registry, "create_broker",
                        lambda settings, name, *args, **kwargs: (
                            broker if name == "fyers" else create_broker(settings, name, *args, **kwargs)
                        ))
    account_id = add_fyers_account(client)
    run(client, ensure_instance, dep, account_id)
    rows = client.get("/api/strategies", headers=AUTH, params={"account_id": account_id}).json()["strategies"]
    instance_id = next(row["id"] for row in rows if row["deployment_key"] == dep.key)
    response = client.post(f"/api/strategies/{instance_id}/start", headers=AUTH)
    assert response.status_code == 200, response.text

    runner = client.app.state.strategy_runner
    persist_intent = runner._persist_submission_intent

    async def enter():
        persistence_started = asyncio.Event()
        release_persistence = asyncio.Event()

        async def wait_to_persist(*args, **kwargs):
            assert kwargs["after_dispatch"] is True
            persistence_started.set()
            await release_persistence.wait()
            await persist_intent(*args, **kwargs)

        monkeypatch.setattr(runner, "_persist_submission_intent", wait_to_persist)
        ctx = runner.running[instance_id].strategy.ctx
        try:
            signal = await asyncio.wait_for(
                ctx.buy(65, "Fifteen-minute close crossed above VWAP",
                        symbol="NSE:NIFTY26DEC25100CE", product=Product.DELIVERY), 2,
            )
            await asyncio.wait_for(persistence_started.wait(), 1)
            return signal
        finally:
            release_persistence.set()

    signal = run(client, enter)
    assert signal.outcome == "placed", signal.message
    order, = model.placed
    assert (order["symbol"], order["qty"], order["type"], order["productType"]) == (
        "NSE:NIFTY26DEC25100CE", 65, 1, "MARGIN",
    )


@pytest.mark.parametrize("product", [Product.DELIVERY, Product.INTRADAY])
def test_arrow_vwap_squares_off_at_1520_using_the_recovered_position_product(product):
    at = datetime(2026, 12, 29, 15, 20, tzinfo=IST)
    symbol = "NFO:NIFTY29DEC26C25100"
    ctx = SimpleNamespace(
        positions={symbol: 65}, order_pending=False, pending_order_symbols=set(), strategy_state={},
        dropped_ticks=0, session_order_fills=AsyncMock(return_value=[("filled", symbol, Side.BUY, 65, 100)]),
        preselect_option_symbols=AsyncMock(), close_position=AsyncMock(),
        verified_closing_product=AsyncMock(return_value=product),
    )
    strategy = paper.NiftyVwapOptionArrow(paper.NiftyVwapOptionArrow.Params(), ctx, 900)

    async def square_off():
        await strategy._new_day(at.date())
        await strategy.on_clock(at)
        ctx.verified_closing_product.assert_awaited_once_with(symbol)
        ctx.close_position.assert_awaited_once_with(symbol, 65, paper.SESSION_EXIT, product=product)

    asyncio.run(square_off())
