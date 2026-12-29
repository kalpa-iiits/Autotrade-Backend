import asyncio
import csv
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.brokers.base import Candle, OptionContract
from app.strategies.backtest import IST, Backtester
from app.strategies.base import Tick
from app.strategies.builtin.nifty_ema200_tp28 import (
    EMA_EXIT, ENTRY_REASON, GOAL_EXIT, NIFTY_SPOT, PAPER_MAX_TRADES, SESSION_EXIT, TARGET_EXIT,
    NiftyEma200Tp28, Session, _replay,
)
from app.strategies.deployments import DEPLOYMENTS
from app.strategies.nifty_ema200_options import _replay_pair_day
from tests.conftest import ACCOUNT, run
from tests.test_strategies import AUTH, deploy  # noqa: F401 (fixture)

DEPLOYMENT = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-ema200-tp28")


def test_paper_exits_only_after_the_five_second_close():
    start = datetime(2026, 12, 29, 9, 15, tzinfo=IST)
    ctx = SimpleNamespace(
        symbol=NIFTY_SPOT, position=1, order_pending=False, strategy_state={},
        exit=AsyncMock(), save_strategy_state=AsyncMock(),
    )
    strategy = NiftyEma200Tp28(DEPLOYMENT.params, ctx, 5)
    strategy._session = Session(start.date(), 100, 101, position=1, entry=100, entries=1)
    strategy._last_tick = strategy._processed = None
    strategy._capture_from = start
    strategy._carry = False
    strategy._exit_pending = None

    async def run():
        await strategy.on_tick(Tick(NIFTY_SPOT, 205, start))
        await strategy.on_tick(Tick(NIFTY_SPOT, 102, start + timedelta(seconds=4)))
        await strategy.on_clock(start + timedelta(seconds=5))
        ctx.exit.assert_not_awaited()
        await strategy.on_tick(Tick(NIFTY_SPOT, 201, start + timedelta(seconds=5)))
        await strategy.on_clock(start + timedelta(seconds=9))
        ctx.exit.assert_not_awaited()
        await strategy.on_clock(start + timedelta(seconds=10))
        ctx.exit.assert_awaited_once_with(reason=GOAL_EXIT)
        ctx.save_strategy_state.assert_awaited_once()

    asyncio.run(run())


def test_tester_uses_five_second_closes_and_next_opens(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=2)
    start = datetime.combine(day, time(9, 15), IST)
    previous = start - timedelta(days=1)
    candles = [Candle(previous + timedelta(seconds=5*i), 100, 100, 100, 100) for i in range(200)]
    candles += [
        Candle(start, 100, 101, 100, 101),
        Candle(start + timedelta(seconds=5), 103, 220, 103, 104),
        Candle(start + timedelta(seconds=10), 104, 134, 104, 132),
        Candle(start + timedelta(seconds=15), 133, 134, 130, 131),
        Candle(start + timedelta(seconds=20), 131, 132, 130, 131),
        Candle(start + timedelta(seconds=25), 131, 131, 98, 99),
        Candle(start + timedelta(seconds=30), 99, 100, 98, 99),
        Candle(start + timedelta(seconds=35), 99, 105, 99, 105),
        Candle(start + timedelta(seconds=40), 106, 106, 98, 99),
        Candle(start + timedelta(seconds=45), 98, 100, 98, 99),
    ]

    async def history(symbol, first, last):
        assert symbol == NIFTY_SPOT and first < day <= last
        return candles

    broker = SimpleNamespace(get_backtest_execution_history=history)
    run = asyncio.run(Backtester().run(1, broker, DEPLOYMENT, NIFTY_SPOT, "5s", day, day))
    assert run.candles == 10
    trade, second = run.trades
    assert trade.long and second.long
    assert (trade.entry_price, trade.exit_price, trade.exit_reason) == (103, 133, TARGET_EXIT)
    assert trade.entry_at == start + timedelta(seconds=5)
    assert trade.exit_at == start + timedelta(seconds=15)
    assert second.entry_at == start + timedelta(seconds=40)
    assert second.exit_at == start + timedelta(seconds=45)
    assert second.exit_reason == EMA_EXIT


def test_performance_uses_saved_spot_on_disconnected_zerodha_account(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=45)
    open_at = datetime.combine(day, time(9, 15), IST)
    previous = open_at - timedelta(days=1)
    for at, closes in ((previous, [100] * 200), (open_at, [101, 103, 99, 98])):
        folder = tmp_path / f"{at.date()}_5s"
        folder.mkdir()
        for ticker, adjustment in (("NIFTY50-INDEX", 0), ("NIFTY26DEC25200CE", 50)):
            with (folder / f"{ticker}.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("timestamp", "open", "high", "low", "close"))
                for index, close in enumerate(closes):
                    price = close + adjustment
                    writer.writerow((int(at.timestamp()) + index * 5, price, price, price, price))
    client = deploy(DEPLOYMENT)

    async def create_disconnected_account():
        from app.accounts.models import BrokerAccount
        from app.core import db

        async with db.session() as session, session.begin():
            paper = await session.get(BrokerAccount, ACCOUNT)
            account = BrokerAccount(user_id=paper.user_id, broker="zerodha", label="Zerodha")
            session.add(account)
            await session.flush()
            return account.id

    zerodha_id = run(client, create_disconnected_account)
    for account_id, symbol in ((zerodha_id, "NSE:NIFTY 50"), (ACCOUNT, NIFTY_SPOT)):
        response = client.get(
            f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
            headers=AUTH,
            params={"account_id": account_id, "symbol": symbol, "timeframe": "5s", "start": day, "end": day},
        )
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["symbol"] == symbol
        assert report["candles"] == 4
        assert len(report["trades"]) == 1
        assert report["fixed_quantity"] == report["trades"][0]["quantity"] == 65
        assert report["trades"][0]["pnl"] == -325
        assert "saved FYERS" in report["assumptions"][0]

    custom = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": zerodha_id, "symbol": "NSE:NIFTY 50", "timeframe": "5s", "start": day, "end": day,
                "size_mode": "fixed", "quantity": 130},
    )
    assert custom.status_code == 200, custom.text
    report = custom.json()
    assert report["fixed_quantity"] == report["trades"][0]["quantity"] == 130
    assert report["trades"][0]["pnl"] == -650

    derivative = "NFO:NIFTY26DEC25200CE"
    response = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": zerodha_id, "symbol": derivative, "timeframe": "5s", "start": day, "end": day},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["symbol"] == derivative
    assert report["trades"][0]["entry_price"] == 153

    missing = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": zerodha_id, "symbol": "NSE:SBIN", "timeframe": "5s", "start": day, "end": day},
    )
    assert missing.status_code == 422
    assert "NSE:SBIN" in missing.json()["detail"]


def test_both_replays_can_exceed_fifty_trades():
    day = date(2026, 12, 29)
    start = datetime.combine(day, time(9, 20), IST)
    prior = start - timedelta(days=1)
    warmup = [Candle(prior + timedelta(seconds=5*i), 100, 100, 100, 100) for i in range(200)]
    prices = [101, 101, 99, 99] * 60
    bars = [Candle(start + timedelta(seconds=5*i), p, p, p, p) for i, p in enumerate(prices)]
    manual = _replay(DEPLOYMENT, NIFTY_SPOT, day, day, 500_000, 100, 65,
                     warmup + bars, start + timedelta(hours=6), {day: "test"})
    assert len(manual.trades) == 60 and manual.blocked == 0

    legs = {
        kind: (OptionContract(f"NSE:NIFTY26DEC{strike}{kind}", kind, strike, day, 65), warmup, bars)
        for kind, strike in (("CE", 24900), ("PE", 25300))
    }
    trades, _, blocked = _replay_pair_day(DEPLOYMENT, day, 500_000, 100, 1, legs)
    assert len(trades) == 60 and blocked == 0


def test_automatic_options_replay_buys_selected_contract_after_close(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_CROSSOVER_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=2)
    previous = day - timedelta(days=1)
    start = datetime.combine(day, time(9, 20), IST)
    prior_start = start - timedelta(days=1)
    call, put = "NSE:NIFTY26DEC24900CE", "NSE:NIFTY26DEC25300PE"
    with (tmp_path / "daily_contracts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("date", "expiry", "spot_open_0920", "lot", "ce_symbol", "pe_symbol"))
        writer.writerows((d, day, 25050, 65, call, put) for d in (previous, day))
    for side in ("CE", "PE"):
        for at, closes in ((prior_start, [100] * 200), (start, [101, 102, 205, 206, 99, 110, 111])):
            with (tmp_path / f"{at.date()}_{side}.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("timestamp", "open", "high", "low", "close", "volume"))
                for i, price in enumerate(closes):
                    high = 220 if i == 1 and at == start else price
                    writer.writerow((int(at.timestamp()) + i * 5, price, high, price, price, 100))
    client = deploy(DEPLOYMENT)
    response = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": ACCOUNT, "symbol": NIFTY_SPOT, "timeframe": "5s", "start": day, "end": day,
                "option_lots": 2},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["option_lots"] == 2
    trade, = report["trades"]
    assert trade["direction"] == "LONG" and trade["quantity"] == 130
    assert trade["option"]["symbol"] == call
    assert datetime.fromisoformat(trade["entry_at"]) == start + timedelta(seconds=5)
    assert datetime.fromisoformat(trade["exit_at"]) == start + timedelta(seconds=15)
    assert trade["exit_reason"] == GOAL_EXIT


def test_paper_buy_waits_for_a_confirmed_cross_above():
    start = datetime(2026, 12, 29, 9, 15, tzinfo=IST)
    ctx = SimpleNamespace(symbol=NIFTY_SPOT, position=0, order_pending=False, buy=AsyncMock())
    strategy = NiftyEma200Tp28(DEPLOYMENT.params, ctx, 5)
    strategy._session = Session(start.date(), 100, 99)
    strategy._last_tick = strategy._processed = None
    strategy._capture_from = start
    strategy._carry = False

    async def run():
        await strategy.on_tick(Tick(NIFTY_SPOT, 105, start))
        await strategy.on_tick(Tick(NIFTY_SPOT, 99, start + timedelta(seconds=4)))
        await strategy.on_clock(start + timedelta(seconds=5))
        ctx.buy.assert_not_awaited()
        await strategy.on_tick(Tick(NIFTY_SPOT, 105, start + timedelta(seconds=5)))
        await strategy.on_clock(start + timedelta(seconds=9))
        ctx.buy.assert_not_awaited()
        await strategy.on_clock(start + timedelta(seconds=10))
        ctx.buy.assert_awaited_once_with(reason=ENTRY_REASON, submit_before=start + timedelta(seconds=15))
        strategy._session.entries = PAPER_MAX_TRADES
        await strategy.on_tick(Tick(NIFTY_SPOT, 99, start + timedelta(seconds=10)))
        await strategy.on_clock(start + timedelta(seconds=15))
        await strategy.on_tick(Tick(NIFTY_SPOT, 105, start + timedelta(seconds=15)))
        await strategy.on_clock(start + timedelta(seconds=20))
        assert ctx.buy.await_count == 1

    asyncio.run(run())


def test_session_boundary_flattens_even_if_final_bar_has_no_ticks():
    end = datetime(2026, 12, 29, 15, 30, tzinfo=IST)
    ctx = SimpleNamespace(position=1, order_pending=False, exit=AsyncMock())
    strategy = NiftyEma200Tp28(DEPLOYMENT.params, ctx, 5)
    strategy._square_off_at = None

    async def run():
        await strategy.on_clock(end - timedelta(milliseconds=100))
        ctx.exit.assert_not_awaited()
        await strategy.on_clock(end)
        await strategy.on_clock(end + timedelta(seconds=1))
        ctx.exit.assert_awaited_once_with(reason=SESSION_EXIT)

    asyncio.run(run())
