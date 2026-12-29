import asyncio
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.brokers.base import Candle, OptionContract, OrderError
from app.orders.schemas import Order, OrderStatus, OrderType, Side
from app.strategies.backtest import IST
from app.strategies.base import Tick
from app.strategies.builtin import nifty_ema200_option_paper as paper
from app.strategies.builtin.nifty_ema200_tp28 import NIFTY_SPOT, TARGET_EXIT
from app.strategies.deployments import DEPLOYMENTS
from app.strategies.nifty_ema200_options import _replay_pair_day
from tests.test_strategies import deploy  # noqa: F401 (fixture)

DEPLOYMENT = next(item for item in DEPLOYMENTS if item.key == "nifty-ema200-tp28-options")


def test_paper_and_backtester_agree_on_option_entry_and_exit(monkeypatch):
    day = date(2026, 12, 29)
    selection = datetime.combine(day, time(9, 20), IST)
    clock = [selection]
    start = selection + timedelta(seconds=5)
    call = OptionContract("NFO:NIFTY26DEC25100CE", "CE", 25100, day, 65)
    put = OptionContract("NFO:NIFTY26DEC25500PE", "PE", 25500, day, 65)
    wrong = OptionContract("NFO:NIFTY26DEC25300CE", "CE", 25300, day, 65)
    previous = [Candle(selection - timedelta(days=1) + timedelta(seconds=5*i), 100, 100, 100, 100)
                for i in range(200)]
    monkeypatch.setattr(paper, "utcnow", lambda: clock[0])
    monkeypatch.setattr(paper, "archived_instrument_sessions", lambda *args: ({previous[0].start.date(): previous}, {}))
    ctx = SimpleNamespace(
        positions={}, pending_order_symbols=set(), strategy_state={}, dropped_ticks=0, order_pending=False,
        entry_orders_available=True, session_order_fills=AsyncMock(return_value=[]),
        preselect_option_symbols=AsyncMock(return_value=True),
        history=AsyncMock(return_value=[Candle(selection, 25332.55, 25335, 25330, 25332)]),
        option_contracts=AsyncMock(return_value=[wrong, put, call]),
        five_second_history=AsyncMock(side_effect=OrderError("FYERS not connected")),
        option_quantity=lambda lot: lot, log=lambda msg: None,
        save_strategy_state=AsyncMock(),
    )
    strategy = DEPLOYMENT.strategy(DEPLOYMENT.params, ctx, 5)
    fills = []

    def record(side, symbol, units, price, reason):
        event_time = clock[0]
        fills.append((side, symbol, units, price, event_time, reason))
        if side == Side.BUY:
            ctx.positions[symbol] = units
        else:
            ctx.positions.pop(symbol)
        strategy.on_session_order_fill(Order(
            symbol=symbol, side=side, quantity=units, order_type=OrderType.MARKET,
            status=OrderStatus.FILLED, filled_quantity=units, filled_price=price,
            created_at=event_time, updated_at=event_time,
        ))

    async def buy(units, reason, *, symbol, **kwargs):
        record(Side.BUY, symbol, units, 102.0, reason)

    async def close(symbol, units, reason, **kwargs):
        record(Side.SELL, symbol, units, 133.0, reason)

    ctx.buy, ctx.close_position = buy, close

    async def tick(symbol, price, offset):
        clock[0] = start + timedelta(seconds=offset)
        await strategy.on_tick(Tick(symbol, price, clock[0], traded_epoch=int(clock[0].timestamp())))

    async def run_paper():
        await strategy.on_start()
        await strategy.on_clock(selection)
        assert set(strategy.charts) == {call.symbol, put.symbol}
        await tick(call.symbol, 101, 0)
        await tick(put.symbol, 101, 0)
        assert not fills
        await tick(put.symbol, 102, 5)
        await tick(call.symbol, 102, 5)
        await tick(call.symbol, 207, 6)
        await tick(call.symbol, 103, 9)
        await tick(call.symbol, 103, 10)
        assert len(fills) == 1
        await tick(call.symbol, 132, 14)
        assert len(fills) == 1
        await tick(call.symbol, 133, 15)
    asyncio.run(run_paper())

    calls = [Candle(start + timedelta(seconds=5*i), *ohlc) for i, ohlc in enumerate(
        [(101, 101, 101, 101), (102, 207, 102, 103), (103, 132, 103, 132), (133, 133, 133, 133)]
    )]
    puts = [Candle(start + timedelta(seconds=5*i), price, price, price, price)
            for i, price in enumerate((101, 102, 102, 102))]
    trades, _, _ = _replay_pair_day(
        DEPLOYMENT, day, 500_000, 100, 1, {"CE": (call, previous, calls), "PE": (put, previous, puts)},
    )
    trade, = trades
    assert fills == [
        (Side.BUY, trade.option.symbol, trade.quantity, trade.entry_price, trade.entry_at, trade.entry_reason),
        (Side.SELL, trade.option.symbol, trade.quantity, trade.exit_price, trade.exit_at, TARGET_EXIT),
    ]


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
