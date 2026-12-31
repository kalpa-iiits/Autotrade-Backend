import asyncio
import csv
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Candle, OptionContract
from app.orders.schemas import Side
from app.strategies.backtest import IST, Backtester
from app.strategies.base import TIMEFRAMES, Tick
from app.strategies.builtin.nifty_ema200_tp28 import (
    DailyLimits, EMA_EXIT, GOAL_EXIT, NIFTY_SPOT, SESSION_EXIT, TARGET_EXIT,
    NiftyEma200Tp28, Session, _replay, entry_reason, signal_bars, warmup_bars,
)
from app.strategies.deployments import DEPLOYMENTS
from app.strategies.nifty_ema200_options import _replay_pair_day
from app.strategies.runner import StrategyContext
from tests.conftest import ACCOUNT, run
from tests.test_strategies import AUTH, deploy, start_strategy  # noqa: F401 (fixture)

DEPLOYMENT = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-ema200-tp28")


@pytest.mark.parametrize("goal", [100, 80])
def test_paper_halts_on_recovered_short_profit_tick_before_the_candle_closes(goal):
    start = datetime(2026, 12, 29, 9, 16, tzinfo=IST)
    ctx = SimpleNamespace(
        symbol=NIFTY_SPOT, position=-1, order_pending=False, strategy_state={},
        exit=AsyncMock(), save_strategy_state=AsyncMock(),
    )
    strategy = NiftyEma200Tp28(DEPLOYMENT.params, ctx, 5)
    limits = DailyLimits(profit_points=goal)
    strategy._session = Session(start.date(), 200, 199, position=-1, entry=201, limits=limits)
    strategy._last_tick = strategy._processed = None
    strategy._capture_from = start
    strategy._carry = False
    strategy._entry_pending = strategy._exit_pending = strategy._last_exit_at = None

    async def run():
        await strategy.on_tick(Tick(NIFTY_SPOT, 198, start))
        ctx.exit.assert_not_awaited()
        await strategy.on_tick(Tick(NIFTY_SPOT, 201 - goal, start + timedelta(seconds=1)))
        ctx.exit.assert_awaited_once_with(reason=f"Daily running profit reached +{goal} points intrabar")
        await strategy.on_tick(Tick(NIFTY_SPOT, 198, start + timedelta(seconds=4)))
        ctx.exit.assert_awaited_once()
        ctx.save_strategy_state.assert_awaited_once()

    asyncio.run(run())


def test_tester_uses_wicks_for_profit_and_five_second_closes_for_ema(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=2)
    start = datetime.combine(day, time(9, 16), IST)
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
    async def reports():
        tester = Backtester()
        default = await tester.run(1, broker, DEPLOYMENT, NIFTY_SPOT, "5s", day, day)
        custom_dep = replace(DEPLOYMENT, params=DEPLOYMENT.params_with_overrides({"take_profit_points": 19.5}))
        custom = await tester.run(1, broker, custom_dep, NIFTY_SPOT, "5s", day, day)
        return default, custom

    run, custom = asyncio.run(reports())
    assert run.candles == 10
    trade, second = run.trades
    assert trade.long and second.long
    assert (trade.entry_price, trade.exit_price, trade.exit_reason) == (103, 131, TARGET_EXIT)
    assert trade.entry_at == start + timedelta(seconds=5)
    assert trade.exit_at == start + timedelta(seconds=10)
    assert second.entry_at == start + timedelta(seconds=40)
    assert second.exit_at == start + timedelta(seconds=45)
    assert second.exit_reason == EMA_EXIT
    assert custom.report()["take_profit_points"] == 19.5
    assert custom.trades[0].entry_at == trade.entry_at
    assert custom.trades[0].exit_price == 122.5
    assert custom.trades[0].exit_reason == "Position reached +19.5 points intrabar"


def test_ema_length_changes_the_crossover_and_required_warmup():
    day = date(2026, 12, 29)
    start = datetime.combine(day, time(9, 16), IST)
    previous = start - timedelta(days=1)
    warmup = [Candle(previous + timedelta(seconds=5*i), 100, 100, 100, 100) for i in range(200)]
    bars = [Candle(start + timedelta(seconds=5*i), p, p, p, p) for i, p in enumerate(range(110, 98, -1))]
    now = start + timedelta(hours=7)
    fast_dep = replace(DEPLOYMENT, params=DEPLOYMENT.params_with_overrides({"ema_length": 2}))
    standard = _replay(DEPLOYMENT, NIFTY_SPOT, day, day, 500_000, 100, 65, warmup + bars, now, {day: "test"})
    fast = _replay(fast_dep, NIFTY_SPOT, day, day, 500_000, 100, 65, warmup[-2:] + bars, now, {day: "test"})
    assert fast.report()["ema_length"] == 2 and standard.report()["ema_length"] == 200
    assert fast.trades[0].entry_at == standard.trades[0].entry_at
    assert fast.trades[0].exit_at < standard.trades[0].exit_at
    assert fast.trades[0].exit_reason == "Five-second close below EMA 2"
    assert len(fast.trades) == len(standard.trades) == 1


def test_tester_selects_vwap_as_the_entry_and_exit_reference(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=2)
    at = datetime.combine(day, time(9, 15, 55), IST)
    folder = tmp_path / f"{day}_5s"
    folder.mkdir()
    with (folder / "NIFTY50-INDEX.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("timestamp", "open", "high", "low", "close", "volume"))
        for index, price in enumerate([100, 105, 106, 98, 97, 95]):
            writer.writerow((int(at.timestamp()) + index * 5, price, price, price, price, 100))

    client = deploy(DEPLOYMENT)
    path = f"/api/strategies/catalog/{DEPLOYMENT.key}/performance"
    query = {"account_id": ACCOUNT, "symbol": NIFTY_SPOT, "start": day, "end": day}
    ema = client.get(path, headers=AUTH, params={**query, "timeframe": "5s", "backtest_reference": "ema"})
    assert ema.status_code == 422 and "prior candles" in ema.json()["detail"]
    result = client.get(path, headers=AUTH, params={**query, "timeframe": "5s", "backtest_reference": "vwap"})
    assert result.status_code == 200, result.text
    report = result.json()
    assert report["backtest_reference"] == "vwap"
    assert report.get("ema_length") is None
    first, = report["trades"]
    assert first["entry_reason"] == "Five-second close crossed above VWAP"
    assert first["exit_reason"] == "Five-second close below VWAP"
    assert first["direction"] == "LONG"
    matrix = client.get(f"{path}/matrix", headers=AUTH, params={**query, "backtest_reference": "vwap"})
    assert matrix.status_code == 200, matrix.text
    assert "5s" in matrix.json()["timeframes"]


def test_weekly_option_replay_uses_each_contracts_vwap_without_ema_warmup():
    day = date(2026, 12, 29)
    at = datetime.combine(day, time(9, 15, 55), IST)
    dep = replace(DEPLOYMENT, backtest_reference="vwap")
    call = OptionContract("NSE:NIFTY26DEC25100CE", "CE", 25100, day, 65)
    put = OptionContract("NSE:NIFTY26DEC25500PE", "PE", 25500, day, 65)
    rising = [Candle(at + timedelta(seconds=i * 5), p, p, p, p, 100)
              for i, p in enumerate([100, 105, 106, 98, 97, 96])]
    flat = [replace(bar, open=500, high=500, low=500, close=500) for bar in rising]
    trades, _, _ = _replay_pair_day(dep, day, 500_000, 100, 1,
                                    {"CE": (call, [], rising), "PE": (put, [], flat)})
    trade, = trades
    assert trade.long
    assert trade.option == call
    assert trade.entry_reason == "Five-second close crossed above VWAP"
    assert trade.exit_reason == "Five-second close below VWAP"


@pytest.mark.parametrize("timeframe", ["10s", "30s", "1m", "5m", "10m", "15m", "30m", "60m"])
def test_longer_ema_timeframes_keep_intrabar_spot_and_option_exits(timeframe):
    seconds = TIMEFRAMES[timeframe]
    start = datetime(2026, 12, 29, 9, 15 if seconds > 300 else 20, tzinfo=IST)
    day = start.date()
    prior = start - timedelta(days=1)
    boundary = start + timedelta(seconds=seconds)
    now = boundary + timedelta(seconds=10)
    dep = replace(DEPLOYMENT, params=DEPLOYMENT.params_with_overrides({"ema_length": 2, "daily_trade_cap": 1}))
    warmup = {d.date(): [Candle(d + timedelta(seconds=i), 100, 100, 100, 100) for i in range(0, seconds, 5)]
              for d in (prior - timedelta(days=1), prior)}
    bars = [Candle(start + timedelta(seconds=i), 101, 101, 101, 101) for i in range(0, seconds, 5)]
    bars += [Candle(boundary, 102, 132, 101, 105), Candle(boundary + timedelta(seconds=5), 104, 104, 104, 104)]

    candles = [bar for session in warmup.values() for bar in session] + bars
    spot = _replay(dep, NIFTY_SPOT, day, day, 500_000, 100, 65, candles, now, {day: "test"}, timeframe=timeframe)
    assert spot.timeframe == timeframe
    prior_bars = warmup_bars(signal_bars(warmup, seconds, start), day, 2, seconds)
    call = OptionContract("NSE:NIFTY26DEC25100CE", "CE", 25100, day, 65)
    put = OptionContract("NSE:NIFTY26DEC25500PE", "PE", 25500, day, 65)
    flat = [Candle(bar.start, 100, 100, 100, 100) for bar in bars]
    options, _, _ = _replay_pair_day(dep, day, 500_000, 100, 1,
                                     {"CE": (call, prior_bars, bars), "PE": (put, prior_bars, flat)}, timeframe=timeframe)
    for portfolio in (spot.trades, options):
        trade, = portfolio
        assert trade.entry_at == boundary
        assert trade.entry_reason == entry_reason(1, 2, seconds)
        assert trade.exit_at == boundary + timedelta(seconds=5)
        assert trade.exit_price == 130 and trade.exit_reason == TARGET_EXIT


def test_hourly_tester_can_use_minute_history_for_warmup_only(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=2)
    opened = datetime.combine(day, time(9, 15), IST)
    prior = opened - timedelta(days=1)
    boundary = opened + timedelta(hours=1)
    broker = SimpleNamespace(
        get_backtest_execution_history=AsyncMock(return_value=[
            Candle(opened + timedelta(seconds=i), 101, 101, 101, 101) for i in range(0, 3600, 5)
        ] + [Candle(boundary, 102, 132, 101, 105)]),
        get_contract_history=AsyncMock(return_value=[
            Candle(prior + timedelta(minutes=i), 100, 100, 100, 100) for i in range(120)
        ]),
    )
    dep = replace(DEPLOYMENT, params=DEPLOYMENT.params_with_overrides({"ema_length": 2}))
    report = asyncio.run(dep.strategy.replay_backtest_spot(broker, dep, NIFTY_SPOT, "60m", day, day,
                                                         500_000, 100, 65))
    broker.get_contract_history.assert_awaited_once()
    assert broker.get_contract_history.await_args.args[1] == "1"
    assert report.candles == 721
    trade, = report.trades
    assert trade.entry_at == boundary
    assert trade.exit_reason == TARGET_EXIT


def test_performance_uses_saved_spot_on_disconnected_zerodha_account(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=45)
    open_at = datetime.combine(day, time(9, 16), IST)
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
    matrix = client.get(f"/api/strategies/catalog/{DEPLOYMENT.key}/performance/matrix", headers=AUTH,
                        params={"account_id": zerodha_id, "symbol": "NSE:NIFTY 50", "start": day, "end": day})
    assert matrix.status_code == 200, matrix.text
    assert set(matrix.json()["timeframes"]) == {"5s"}
    assert set(matrix.json()["unavailable"]) == set(DEPLOYMENT.tester_timeframes) - {"5s"}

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
        assert [trade["direction"] for trade in report["trades"]] == ["LONG"]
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


def test_replays_cap_filled_entries_per_day_and_share_the_options_limit():
    day = date(2026, 12, 29)
    start = datetime.combine(day, time(9, 16), IST)
    prior = start - timedelta(days=1)
    warmup = [Candle(prior + timedelta(seconds=5*i), 100, 100, 100, 100) for i in range(200)]
    prices = [101, 101, 99, 99] * 120
    bars = [Candle(start + timedelta(seconds=5*i), p, p, p, p) for i, p in enumerate(prices)]
    tomorrow = day + timedelta(days=1)
    next_bars = [Candle(bar.start + timedelta(days=1), bar.open, bar.high, bar.low, bar.close) for bar in bars]
    manual = _replay(DEPLOYMENT, NIFTY_SPOT, day, tomorrow, 500_000, 100, 65,
                     warmup + bars + next_bars, start + timedelta(days=1, hours=6), {day: "test", tomorrow: "test"})
    for session in (day, tomorrow):
        trades = [trade for trade in manual.trades if trade.entry_at.astimezone(IST).date() == session]
        assert len(trades) == 50
        assert all(trade.long for trade in trades)
        assert trades[-1].exit_reason == EMA_EXIT

    legs = {
        kind: (OptionContract(f"NSE:NIFTY26DEC{strike}{kind}", kind, strike, day, 65), warmup, session_bars)
        for kind, strike, session_bars in (("CE", 24900, bars[:60]), ("PE", 25300, bars[60:]))
    }
    trades, _, _ = _replay_pair_day(DEPLOYMENT, day, 500_000, 100, 1, legs)
    assert len(trades) == 50
    assert {trade.option.kind for trade in trades} == {"CE", "PE"}
    assert trades[-1].option.kind == "PE"
    assert all(trade.long for trade in trades)
    assert trades[-1].exit_reason == EMA_EXIT

    uncapped = replace(DEPLOYMENT, params=DEPLOYMENT.params_with_overrides({"daily_trade_cap": 0, "daily_profit_points": 0}))
    manual = _replay(uncapped, NIFTY_SPOT, day, day, 500_000, 100, 65,
                     warmup + bars, start + timedelta(hours=6), {day: "test"})
    assert len(manual.trades) == 120
    assert manual.report()["daily_trade_cap"] == manual.report()["daily_profit_points"] == 0
    trades, _, _ = _replay_pair_day(uncapped, day, 500_000, 100, 1, legs)
    assert len(trades) > 50 and {trade.option.kind for trade in trades} == {"CE", "PE"}


def test_automatic_options_replay_buys_selected_contract_after_close(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_CROSSOVER_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_FYERS_SPOT_ARCHIVE", str(tmp_path))
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    day = datetime.now(IST).date() - timedelta(days=2)
    previous = day - timedelta(days=1)
    start = datetime.combine(day, time(9, 16), IST)
    prior_start = start - timedelta(days=1)
    call, put = "NSE:NIFTY26DEC24900CE", "NSE:NIFTY26DEC25300PE"
    spot_file = tmp_path / f"{day}_5s" / "NIFTY50-INDEX.csv"
    spot_file.parent.mkdir()

    def write_spot(price):
        with spot_file.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("timestamp", "open", "high", "low", "close"))
            writer.writerow((int(start.timestamp()), price, price, price, price))

    write_spot(25050)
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
                    high = 110 if i == 1 and at == start else price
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
    assert datetime.fromisoformat(trade["exit_at"]) == start + timedelta(seconds=10)
    assert trade["exit_price"] == 205
    assert trade["exit_reason"] == GOAL_EXIT

    custom = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": ACCOUNT, "symbol": NIFTY_SPOT, "timeframe": "5s", "start": day, "end": day,
                "option_lots": 2, "take_profit_points": 4, "ema_length": 30},
    )
    assert custom.status_code == 200, custom.text
    assert custom.json()["take_profit_points"] == 4
    assert custom.json()["ema_length"] == 30
    assert custom.json()["trades"][0]["exit_price"] == 106
    assert custom.json()["trades"][0]["entry_reason"] == "Five-second close crossed above EMA 30"

    limited = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": ACCOUNT, "symbol": NIFTY_SPOT, "timeframe": "5s", "start": day, "end": day,
                "option_lots": 2, "take_profit_points": 10, "daily_profit_points": 6, "daily_trade_cap": 1},
    )
    assert limited.status_code == 200, limited.text
    assert limited.json()["daily_profit_points"] == 6 and limited.json()["daily_trade_cap"] == 1
    trade, = limited.json()["trades"]
    assert trade["exit_price"] == 108
    assert trade["exit_reason"] == "Daily running profit reached +6 points intrabar"

    without_goal = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": ACCOUNT, "symbol": NIFTY_SPOT, "timeframe": "5s", "start": day, "end": day,
                "option_lots": 2, "take_profit_points": 10, "daily_profit_points": 0, "daily_trade_cap": 1},
    )
    assert without_goal.status_code == 200, without_goal.text
    assert without_goal.json()["daily_profit_points"] == 0
    trade, = without_goal.json()["trades"]
    assert trade["exit_price"] == 205
    assert trade["exit_reason"] == "Position reached +10 points intrabar"

    write_spot(25150)
    wrong_pair = client.get(
        f"/api/strategies/catalog/{DEPLOYMENT.key}/performance",
        headers=AUTH,
        params={"account_id": ACCOUNT, "symbol": NIFTY_SPOT, "timeframe": "5s", "start": day, "end": day,
                "option_lots": 1},
    )
    assert wrong_pair.status_code == 422
    assert "09:16 IST" in wrong_pair.json()["detail"]


@pytest.mark.parametrize("seconds", [5, 10, 30, 60, 300])
def test_paper_only_opens_on_confirmed_crosses_above_ema(seconds):
    start = datetime(2026, 12, 29, 9, 20, tzinfo=IST)
    length = timedelta(seconds=seconds)
    ctx = SimpleNamespace(symbol=NIFTY_SPOT, position=0, order_pending=False, buy=AsyncMock(), sell=AsyncMock())
    strategy = NiftyEma200Tp28(DEPLOYMENT.params, ctx, seconds)
    strategy._session = Session(start.date(), 100, 99, bar_seconds=seconds)
    strategy._last_tick = strategy._processed = None
    strategy._capture_from = start
    strategy._carry = False
    strategy._entry_pending = strategy._exit_pending = None

    async def run():
        await strategy.on_tick(Tick(NIFTY_SPOT, 105, start))
        await strategy.on_tick(Tick(NIFTY_SPOT, 99, start + length - timedelta(seconds=1)))
        await strategy.on_clock(start + length)
        ctx.buy.assert_not_awaited()
        await strategy.on_tick(Tick(NIFTY_SPOT, 105, start + length))
        await strategy.on_clock(start + 2 * length - timedelta(seconds=1))
        ctx.buy.assert_not_awaited()
        await strategy.on_clock(start + 2 * length)
        ctx.buy.assert_not_awaited()
        await strategy.on_tick(Tick(NIFTY_SPOT, 99, start + 2 * length))
        ctx.buy.assert_awaited_once_with(reason=entry_reason(1, 200, seconds), submit_before=start + 2 * length + timedelta(seconds=5))
        ctx.sell.assert_not_awaited()
        await strategy.on_clock(start + 3 * length)
        ctx.sell.assert_not_awaited()
        await strategy.on_tick(Tick(NIFTY_SPOT, 105, start + 3 * length))
        ctx.sell.assert_not_awaited()
        ctx.buy.assert_awaited_once()

    asyncio.run(run())


def test_session_boundary_flattens_even_if_final_bar_has_no_ticks():
    end = datetime(2026, 12, 29, 15, 30, tzinfo=IST)
    ctx = SimpleNamespace(position=1, order_pending=False, exit=AsyncMock())
    strategy = NiftyEma200Tp28(DEPLOYMENT.params, ctx, 5)
    strategy._square_off_at = None
    strategy._exit_pending = None

    async def run():
        await strategy.on_clock(end - timedelta(milliseconds=100))
        ctx.exit.assert_not_awaited()
        await strategy.on_clock(end)
        await strategy.on_clock(end + timedelta(seconds=1))
        ctx.exit.assert_awaited_once_with(reason=SESSION_EXIT)

    asyncio.run(run())


@pytest.mark.parametrize(("prior_entries", "late_ticks", "next_trade"), [
    (0, [(14, 93), (15, 92), (19, 205), (20, 206), (21, 234)], (206, 234)),
    (48, [(14, 202), (15, 203), (19, 199), (20, 198)], (203, 198)),
    (49, [(14, 202), (15, 203), (19, 199), (20, 198)], None),
])
def test_spot_paper_runner_keeps_exits_enabled_after_recovering_fills(deploy, monkeypatch, prior_entries, late_ticks, next_trade):
    today = datetime.now(IST).date()
    start = datetime.combine(today, time(9, 15, 55), IST)
    prior = start - timedelta(days=1)
    warmup = [Candle(prior + timedelta(seconds=5*i), 200, 200, 200, 200) for i in range(200)]
    clock = [start - timedelta(seconds=6)]
    monkeypatch.setattr(StrategyContext, "five_second_history", AsyncMock(return_value=warmup))
    prior_fills = [(f"{i}-{side.value}", NIFTY_SPOT, side, 1, 200)
                   for i in range(prior_entries) for side in (Side.BUY, Side.SELL)]
    monkeypatch.setattr(StrategyContext, "session_order_fills", AsyncMock(return_value=prior_fills))
    for module in ("app.strategies.builtin.nifty_ema200_tp28", "app.strategies.runner", "app.core.broker_service"):
        monkeypatch.setattr(f"{module}.utcnow", lambda: clock[0])

    client = deploy(DEPLOYMENT)
    runner = client.app.state.strategy_runner
    broker = runner.service(ACCOUNT).broker
    instance = start_strategy(client, DEPLOYMENT.key)

    async def send(price, seconds):
        clock[0] = start + timedelta(seconds=seconds)
        broker.prices[NIFTY_SPOT] = price
        await runner.on_tick(ACCOUNT, NIFTY_SPOT, price, at=clock[0])
        await runner.drain()

    run(client, send, 199, -5)
    run(client, send, 201, 0)
    assert not broker.orders

    for second, price in [(5, 202), (9, 199), (10, 198), *late_ticks]:
        run(client, send, price, second)

    expected = [(Side.BUY, 202), (Side.SELL, 198)]
    if next_trade:
        expected.extend([(Side.BUY, next_trade[0]), (Side.SELL, next_trade[1])])
    assert [(order.side, order.filled_price) for order in broker.orders.values()] == expected
    assert runner.running[instance["id"]].position == 0


def test_paper_parameters_are_persisted_and_locked_while_running(deploy, monkeypatch):
    today = datetime.now(IST).date()
    prior = datetime.combine(today - timedelta(days=1), time(9, 16), IST)
    warmup = [Candle(prior + timedelta(seconds=5*i), 200, 200, 200, 200) for i in range(200)]
    monkeypatch.setattr(StrategyContext, "five_second_history", AsyncMock(return_value=warmup))
    client = deploy()
    runner = client.app.state.strategy_runner
    run(client, runner.sync, [DEPLOYMENT])

    created = client.post("/api/strategies", headers=AUTH, json={
        "account_id": ACCOUNT, "deployment_key": DEPLOYMENT.key, "symbol": NIFTY_SPOT,
        "timeframe": "5s", "take_profit_points": 18.5, "ema_length": 75,
    })
    assert created.status_code == 201, created.text
    assert created.json()["params"]["take_profit_points"] == 18.5
    assert created.json()["params"]["ema_length"] == 75
    instance = f"/api/strategies/{created.json()['id']}"
    invalid = client.patch(instance, headers=AUTH, json={"take_profit_points": 0})
    assert invalid.status_code == 422
    updated = client.patch(instance, headers=AUTH, json={"take_profit_points": 37})
    assert updated.status_code == 200 and updated.json()["params"]["take_profit_points"] == 37
    assert updated.json()["params"]["ema_length"] == 75

    async def restore_legacy_params():
        from app.core import db
        from app.strategies.models import StrategyInstance

        async with db.session() as session, session.begin():
            row = await session.get(StrategyInstance, created.json()["id"])
            row.params = {"take_profit_points": 37}

    run(client, restore_legacy_params)
    run(client, runner.sync, [DEPLOYMENT])
    rows = client.get("/api/strategies", headers=AUTH, params={"account_id": ACCOUNT}).json()["strategies"]
    assert rows[0]["params"] == {"take_profit_points": 37, "ema_length": 200, "daily_profit_points": 100, "daily_trade_cap": 50}

    assert client.patch(instance, headers=AUTH, json={"ema_length": 4501}).status_code == 422
    updated = client.patch(instance, headers=AUTH, json={"ema_length": 50, "daily_profit_points": 125, "daily_trade_cap": 0})
    assert updated.status_code == 200
    assert updated.json()["params"] == {"take_profit_points": 37, "ema_length": 50, "daily_profit_points": 125, "daily_trade_cap": 0}

    run(client, runner.sync, [DEPLOYMENT])
    active = start_strategy(client, DEPLOYMENT.key)
    assert runner.running[active["id"]].strategy.params.take_profit_points == 37
    assert runner.running[active["id"]].strategy.params.ema_length == 50
    assert runner.running[active["id"]].strategy.params.daily_limits == DailyLimits(125, 0)
    locked = client.patch(instance, headers=AUTH, json={"daily_trade_cap": 20})
    assert locked.status_code == 409
