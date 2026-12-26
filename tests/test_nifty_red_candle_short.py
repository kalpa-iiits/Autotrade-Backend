import csv
from datetime import datetime, timedelta
from functools import partial
from zoneinfo import ZoneInfo

from app.brokers.base import Candle
from app.strategies import runner as runner_module
from app.strategies.builtin.nifty_premium_trailing_replay import _replay, _spot_entry
from app.strategies.builtin import nifty_red_candle_short as strategy_module
from app.strategies.deployments import NIFTY_RED_CANDLE_SHORT
from tests.conftest import ACCOUNT, run, runtime
from tests.test_strategies import AUTH, deploy, signals, start_strategy  # noqa: F401 (fixture)

IST = ZoneInfo("Asia/Kolkata")
OPEN = datetime(2026, 12, 24, 9, 15, tzinfo=IST)
SYMBOL = strategy_module.NIFTY_SPOT
MINUTE = timedelta(minutes=1)


def test_spot_tester_uses_observed_index_candles_and_completed_bar_trailing(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_SPOT_ARCHIVE", str(tmp_path))
    with (tmp_path / "NIFTY-2026-12-1s.csv").open("w", newline="") as source:
        writer = csv.writer(source)
        writer.writerow(["datetime", "open", "high", "low", "close", "volume"])
        for i in range(12):
            if i == 4:  # An incomplete signal cannot buy at 09:23.
                continue
            at = OPEN + 7 * MINUTE + timedelta(seconds=i * 5)
            price = 25010 if i == 0 else 25000
            writer.writerow([at.replace(tzinfo=None), price, price, price, price, 0])
        for i in range(12):
            at = OPEN + 8 * MINUTE + timedelta(seconds=i * 5)
            price = 25010 if i == 0 else 25000
            writer.writerow([at.replace(tzinfo=None), price, price, price, price, 0])
        for seconds, o, h, low, close in ((0, 25000, 25040, 24995, 25020), (5, 25020, 25022, 25015, 25021)):
            at = OPEN + 9 * MINUTE + timedelta(seconds=seconds)
            writer.writerow([at.replace(tzinfo=None), o, h, low, close, 0])

    client = deploy(NIFTY_RED_CANDLE_SHORT)
    response = client.get(f"/api/strategies/catalog/{NIFTY_RED_CANDLE_SHORT.key}/performance", headers=AUTH,
                          params={"account_id": ACCOUNT, "symbol": SYMBOL, "timeframe": "1m",
                                  "start": "2026-12-24", "end": "2026-12-24",
                                  "size_mode": "fixed", "quantity": 2})
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["option_lots"] is None and report["fixed_quantity"] == 2
    assert report["pnl_basis"] == "gross" and report["summary"]["all"]["net_pnl"] == 40
    trade, = report["trades"]
    assert "option" not in trade and trade["commission"] == 0
    assert trade["entry_price"] == 25000 and trade["exit_price"] == 25020
    assert trade["exit_at"] == "2026-12-24T09:24:05+05:30"
    assert trade["exit_reason"] == "Spot index stop"
    uncovered = client.get(f"/api/strategies/catalog/{NIFTY_RED_CANDLE_SHORT.key}/performance", headers=AUTH,
                           params={"account_id": ACCOUNT, "symbol": SYMBOL, "timeframe": "1m",
                                   "start": "2026-12-23", "end": "2026-12-23"})
    assert uncovered.status_code == 422
    assert "No observed five-second NIFTY spot data" in uncovered.json()["detail"]


def test_spot_continues_after_1000_points_and_handles_a_missing_squareoff_bar():
    def entry_for(day):
        signal = day.replace(hour=15, minute=18)
        bars = {}
        for i in range(12):
            at = signal + timedelta(seconds=i * 5)
            price = 25010 if i == 0 else 25000
            bars[at] = Candle(at, price, price, price, price)
        start = signal + MINUTE
        bars[start] = Candle(start, 25000, 26040, 25000, 26030)
        after_close = start + MINUTE + timedelta(seconds=5)
        bars[after_close] = Candle(after_close, 26010, 26020, 26000, 26000)
        return day.date(), partial(_spot_entry, bars, 65)

    next_session = OPEN + timedelta(days=4)
    trades = _replay(map(entry_for, (OPEN, next_session)))
    assert [trade.entry_at.date() for trade in trades] == [OPEN.date(), next_session.date()]
    assert all(trade.exit_price == 26010 and trade.exit_at.minute == 20 and trade.exit_at.second == 5
               and trade.exit_reason == "Scheduled exit at next traded open" for trade in trades)


def test_options_tester_uses_weekly_archive_and_completed_bar_trailing(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_PREMIUM_ARCHIVE", str(tmp_path))
    (tmp_path / "weekly_contracts.csv").write_text(
        "start,expiry,atm,lot,ce_symbol,pe_symbol\n"
        "2026-12-17,2026-12-24,25050,65,OFF-GRID-CALL,OFF-GRID-PUT\n"
        "2026-12-24,2026-12-29,25000,65,CALL,PUT\n"
    )
    for kind, opening, closing in (("CE", 200, 190), ("PE", 100, 95)):
        with (tmp_path / f"2026-12-29_200_{kind}.csv").open("w", newline="") as source:
            writer = csv.writer(source)
            writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
            for i in range(12):
                price = opening if i == 0 else closing
                at = OPEN + 6 * MINUTE + timedelta(seconds=i * 5)
                writer.writerow([int(at.timestamp()), price, price, price, price, 65])
            for seconds, o, h, low, close in ((0, 100, 140, 95, 120), (5, 120, 122, 115, 121)):
                at = OPEN + 7 * MINUTE + timedelta(seconds=seconds)
                writer.writerow([int(at.timestamp()), o, h, low, close, 65])
    client = deploy(NIFTY_RED_CANDLE_SHORT)
    response = client.get(f"/api/strategies/catalog/{NIFTY_RED_CANDLE_SHORT.key}/performance", headers=AUTH,
                          params={"account_id": ACCOUNT, "symbol": SYMBOL, "timeframe": "1m",
                                  "start": "2026-12-24", "end": "2026-12-24", "option_lots": 2})
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["option_expiry"] is None and report["option_lots"] == 2
    assert report["pnl_basis"] == "gross" and report["summary"]["all"]["net_pnl"] == 2600
    trade, = report["trades"]
    assert trade["option"]["symbol"] == "CALL"
    assert trade["option"]["strike"] == 24800
    assert trade["entry_price"] == 100 and trade["exit_price"] == 120
    assert trade["exit_at"] == "2026-12-24T09:22:05+05:30"


def test_paper_catalog_and_actual_paper_long_entry_exit_and_loss_halt(deploy, monkeypatch):
    client = deploy(NIFTY_RED_CANDLE_SHORT)
    worker_time = [OPEN - MINUTE]
    # The rest of the app uses these timestamps for order admission and ledger events.
    import app.brokers.paper as paper_module
    import app.core.broker_service as broker_module
    monkeypatch.setattr(strategy_module, "utcnow", lambda: worker_time[0])
    monkeypatch.setattr(runner_module, "utcnow", lambda: worker_time[0])
    monkeypatch.setattr(broker_module, "utcnow", lambda: worker_time[0])
    monkeypatch.setattr(paper_module, "_now", lambda: worker_time[0])
    key = NIFTY_RED_CANDLE_SHORT.key
    catalog = client.get(f"/api/strategies/catalog/{key}", headers=AUTH).json()
    assert catalog["paper_only"] and catalog["execution_quantity_locked"]
    assert catalog["backtest_weekly_options"] and catalog["backtest_spot_five_second"]
    assert catalog["backtest_fixed_size_only"] and not catalog["backtest_quantity_locked"]
    assert catalog["backtest_fixed_quantity"] == 65
    assert catalog["max_position"] == 1 and catalog["backtest_commission_per_unit"] == 0
    live = client.post("/api/accounts", headers=AUTH, json={
        "label": "Live", "broker": "fyers",
        "credentials": {"client_id": "test-client", "secret_key": "test-secret"},
    })
    assert live.status_code == 201, live.text
    result = client.post("/api/strategies", headers=AUTH, json={
        "account_id": live.json()["id"], "deployment_key": key, "timeframe": "1m", "symbol": SYMBOL,
    })
    assert result.status_code == 422 and "paper account" in result.json()["detail"]
    row = start_strategy(client, key)
    runner = client.app.state.strategy_runner
    broker = runtime(client).service.broker

    async def publish(at, price):
        worker_time[0] = at
        broker.prices[SYMBOL] = price
        await runner.on_tick(ACCOUNT, SYMBOL, price, at=at)
        await runner.drain()

    placements = [(i, 0, 100) for i in range(10)]
    placements += [(0, 59, 101), (9, 59, 101), (10, 0, 100), (11, 0, 20), (12, 0, 20)]
    for step, seconds, price in sorted(placements):
        run(client, publish, OPEN + timedelta(minutes=step, seconds=seconds), price)
    placed = [s for s in signals(client, row["id"]) if s["outcome"] == "placed"]
    assert [(s["side"], s["quantity"]) for s in reversed(placed)] == [("BUY", 1), ("SELL", 1)]
    assert runner.running[row["id"]].position == 0
    assert runner.running[row["id"]].strategy.halted
    stopped = client.post(f"/api/strategies/{row['id']}/stop", headers=AUTH)
    assert stopped.status_code == 200, stopped.text
    start_strategy(client, key)
    restarted = runner.running[row["id"]].strategy
    assert restarted.realized == -8050 and restarted.halted
