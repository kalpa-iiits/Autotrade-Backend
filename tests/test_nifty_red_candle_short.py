import asyncio
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.brokers.base import Candle, OptionContract
from app.strategies import runner as runner_module
from app.strategies.backtest import Backtester, BacktestError, History, Simulation, _run_sync, trade_rows
from app.strategies.builtin import nifty_red_candle_short as strategy_module
from app.strategies.deployments import NIFTY_RED_CANDLE_SHORT
from tests.conftest import ACCOUNT, run, runtime
from tests.test_strategies import AUTH, deploy, signals, start_strategy  # noqa: F401 (fixture)

IST = ZoneInfo("Asia/Kolkata")
OPEN = datetime(2026, 12, 24, 9, 15, tzinfo=IST)
SYMBOL = strategy_module.NIFTY_SPOT
MINUTE = timedelta(minutes=1)


def test_replay_respects_open_exposure_and_gap_stop_and_deducts_costs():
    bars = [Candle(OPEN + i * MINUTE, 100, 100, 100, 100) for i in range(375)]
    bars[0] = Candle(OPEN, 100, 102, 100, 102)  # Green before the entry window.
    bars[9] = Candle(OPEN + 9 * MINUTE, 100, 101, 100, 101)
    bars[10] = Candle(OPEN + 10 * MINUTE, 100, 102, 100, 101)
    bars[11] = Candle(OPEN + 11 * MINUTE, 95, 100, 95, 100)  # Held through the gap down.
    bars[12] = Candle(OPEN + 12 * MINUTE, 100, 141, 96, 100)  # Stop takes precedence.
    sim = Simulation(NIFTY_RED_CANDLE_SHORT, SYMBOL, "1m", daily=[], fixed_quantity=1, tick_size=0.05)
    asyncio.run(sim.run(bars))
    assert sim.position == 0
    assert [(trade.direction, trade.entry_at, trade.entry_price, trade.exit_price, trade.quantity) for trade in sim.trades] == [
        ("LONG", OPEN + 10 * MINUTE, 100.05, 94.95, 1), ("LONG", OPEN + 12 * MINUTE, 100.05, 97, 1),
    ]
    assert [(row["pnl"], row["commission"]) for row in trade_rows(sim.trades)] == [
        (-5.6, 0.5), (-3.55, 0.5),
    ]
    sized = Simulation(NIFTY_RED_CANDLE_SHORT, SYMBOL, "1m", daily=[], fixed_quantity=3, tick_size=0.05)
    asyncio.run(sized.run(bars))
    assert sized.position == 0
    assert [(trade.entry_at, trade.exit_at) for trade in sized.trades] == [
        (trade.entry_at, trade.exit_at) for trade in sim.trades
    ]
    assert [(row["quantity"], row["pnl"], row["commission"]) for row in trade_rows(sized.trades)] == [
        (3, -16.8, 1.5), (3, -10.65, 1.5),
    ]


def test_replay_uses_only_completed_five_minute_candles_and_resets_loss_cutoff():
    bars = []
    for start in (OPEN, OPEN + timedelta(days=1)):
        session = [Candle(start + i * MINUTE, 100, 100, 100, 100) for i in range(375)]
        # The green 09:24 candle has no green completed five-minute bar.
        session[5] = Candle(start + 5 * MINUTE, 101, 101, 101, 101)
        session[9] = Candle(start + 9 * MINUTE, 99, 100, 99, 100)
        # The next five-minute bar is green and complete at 09:30.
        session[10] = Candle(start + 10 * MINUTE, 110, 110, 110, 110)
        session[14] = Candle(start + 14 * MINUTE, 110, 111, 110, 111)
        session[16] = Candle(start + 16 * MINUTE, 20, 100, 20, 100)
        bars.extend(session)
    sim = Simulation(NIFTY_RED_CANDLE_SHORT, SYMBOL, "1m", daily=[])
    asyncio.run(sim.run(bars))
    assert [t.entry_at for t in sim.trades] == [OPEN + 15 * MINUTE, OPEN + timedelta(days=1, minutes=15)]
    assert [(t.quantity, t.pnl) for t in sim.trades] == [(65, -5232.50), (65, -5232.50)]


def test_gross_reporting_preserves_costed_execution_and_trade_times():
    bars = [Candle(OPEN + i * MINUTE, 100, 100, 100, 100) for i in range(375)]
    bars[9] = Candle(OPEN + 9 * MINUTE, 100, 102, 100, 102)
    bars[10] = Candle(OPEN + 10 * MINUTE, 100, 140, 100, 100)
    date = OPEN.date()
    run = _run_sync(NIFTY_RED_CANDLE_SHORT, SYMBOL, "1m", History(bars, [], date, None),
                    date, date, 500_000, 100, 2)
    net = run.report()
    gross = run.report(gross_only=run.show_gross)
    assert gross["pnl_basis"] == "gross" and net["pnl_basis"] == "net"
    assert gross["summary"]["all"]["net_pnl"] == 80.0
    assert net["summary"]["all"]["net_pnl"] == 79.0
    assert gross["trades"][0]["pnl"] == gross["trades"][0]["cum_pnl"] == 80.0
    assert gross["trades"][0]["exit_at"] == net["trades"][0]["exit_at"]
    assert run.trades[0].commission == 1.0


def test_options_backtest_buys_stronger_signal_from_0925_and_honors_cutoff():
    expiry = OPEN.date()
    first_call = OptionContract("FIRST-CALL", "CE", 24800, expiry, 65)
    second_call = OptionContract("SECOND-CALL", "CE", 24850, expiry, 65)
    first_put = OptionContract("FIRST-PUT", "PE", 25200, expiry, 65)
    second_put = OptionContract("SECOND-PUT", "PE", 25250, expiry, 65)
    contracts = [first_call, second_call, first_put, second_put]
    contracts.extend(OptionContract(f"ATM-{strike}-{kind}", kind, strike, expiry, 65)
                     for strike in (25000, 25050) for kind in ("CE", "PE"))

    def candles(level):
        return [Candle(OPEN + i * MINUTE, level, level, level, level) for i in range(375)]

    def bar(i, opening, high, low, close):
        return Candle(OPEN + i * MINUTE, opening, high, low, close)

    spot = candles(24994)
    spot[11:] = candles(25044)[11:]
    premiums = {c.symbol: candles(300) for c in (first_call, second_call, first_put, second_put)}
    first_ce, first_pe = premiums[first_call.symbol], premiums[first_put.symbol]
    second_ce, second_pe = premiums[second_call.symbol], premiums[second_put.symbol]
    first_ce[0] = bar(0, 299, 301, 299, 301)  # Would qualify at 09:16 before the entry window.
    first_ce[9] = bar(9, 296, 306, 296, 306)
    first_pe[9] = bar(9, 300, 305, 300, 305)
    first_ce[11] = bar(11, 300, 341, 299, 305)  # Strike is held even after ATM moves.
    second_pe[11] = bar(11, 299, 301, 299, 301)  # No green completed five-minute bar at 09:27.
    second_ce[14] = second_pe[14] = bar(14, 300, 305, 300, 305)  # Equal candle bodies choose PE.
    second_pe[15] = bar(15, 300, 341, 296, 301)  # Both levels touched. Stop wins.
    second_pe[17] = bar(17, 175, 301, 175, 301)  # The gap stop halts new trades.

    class Broker:
        async def get_option_contracts(self, symbol):
            assert symbol == SYMBOL
            return contracts

        async def get_contract_history(self, symbol, timeframe, begin, end):
            if symbol == SYMBOL:
                return spot if timeframe == "1" else []
            assert (timeframe, begin, end) == ("1", expiry, expiry)
            return premiums[symbol]

        async def get_tick_size(self, symbol):
            return 0.05

    def replay():
        return asyncio.run(Backtester().run(
            ACCOUNT, Broker(), NIFTY_RED_CANDLE_SHORT, SYMBOL, "1m", expiry, expiry,
            option_expiry=expiry, option_lots=2,
        ))

    result = replay()
    assert [(t.entry_at, t.exit_reason) for t in result.trades] == [
        (OPEN + 10 * MINUTE, "40-point target"),
        (OPEN + 15 * MINUTE, "3-point stop"),
        (OPEN + 16 * MINUTE, "3-point stop"),
    ]
    assert [t.option for t in result.trades] == [first_call, second_put, second_put]
    assert all(t.quantity == 130 and t.long for t in result.trades)
    assert [(t.entry_price, t.exit_price) for t in result.trades] == [
        (300.05, 340.05), (300.05, 297), (300.05, 174.95),
    ]
    report = result.report(gross_only=result.show_gross)
    assert report["pnl_basis"] == "gross" and report["option_lots"] == 2
    assert report["summary"]["all"]["net_pnl"] == -11459.5
    assert result.trades[-1].commission == 65
    assert [row["option"]["spot_entry_price"] for row in report["trades"]] == [24994, 25044, 25044]
    for row in report["trades"]:
        option = row["option"]
        assert option["strike"] - option["atm_strike"] == (-200 if option["kind"] == "CE" else 200)

    del first_ce[11]
    with pytest.raises(BacktestError, match="Missing held premium candle for FIRST-CALL .*09:26"):
        replay()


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
    assert catalog["backtest_option_shorts"]
    assert catalog["backtest_fixed_size_only"] and not catalog["backtest_quantity_locked"]
    assert catalog["backtest_fixed_quantity"] == 65
    assert catalog["max_position"] == 1 and catalog["backtest_commission_per_unit"] == 0.25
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
