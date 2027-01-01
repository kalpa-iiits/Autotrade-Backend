import asyncio
import csv
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from pydantic import BaseModel

from app.brokers.base import Candle, OptionContract
from app.strategies.backtest import Backtester, History, SimTrade, Simulation, _aggregate, summarize, trade_rows
from app.strategies.base import Bar, Strategy
from app.strategies.builtin.ema5 import TARGET_POINTS as EMA5_TARGET
from app.strategies.builtin.sma_crossover import SmaCrossover
from app.strategies.deployment import Deployment
from app.strategies.deployments import DEPLOYMENTS
from tests.test_strategies import AUTH, SYM, deploy  # noqa: F401  (fixture)
from tests.conftest import ACCOUNT

IST = ZoneInfo("Asia/Kolkata")


class EveryBar(Strategy):
    """Test strategy: long on even bars, flat on odd ones."""
    name = "test_every_bar"

    class Params(BaseModel):
        pass

    async def on_start(self) -> None:
        self.n = 0

    async def on_bar(self, bar: Bar) -> None:
        self.n += 1
        if self.ctx.position == 0:
            await self.ctx.buy(reason="even")
        else:
            await self.ctx.exit(reason="odd")


def candles(closes, start=datetime(2026, 10, 20, 4, 0, tzinfo=timezone.utc)):
    return [Candle(start + timedelta(minutes=i), c, c, c, c) for i, c in enumerate(closes)]


def simulate(strategy=EveryBar, closes=(100, 101, 102, 103, 104, 105), capital=250, size_pct=100, **dep_fields):
    """₹250 at ~₹100 a unit: 2 units a trade."""
    dep = Deployment(**{"key": "t", "strategy": strategy, "symbol": SYM, "quantity": 1} | dep_fields)
    sim = Simulation(dep, SYM, "1m", daily=[], capital=capital, size_pct=size_pct)
    asyncio.run(sim.run(candles(closes)))
    return sim


def test_fills_at_the_triggering_price_and_closes_at_the_end():
    sim = simulate()
    # Each bar closes when the next minute's first tick arrives: the order fills at that price.
    assert [(t.entry_price, t.exit_price, t.quantity) for t in sim.trades] == [
        (101, 102, 2), (103, 104, 2), (105, 105, 2)]
    assert sim.trades[-1].exit_reason == "end of backtest"
    assert sim.position == 0


def test_ema5_replays_both_premiums_for_the_selected_expiry(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_CROSSOVER_ARCHIVE", str(tmp_path))
    spot = "NSE:NIFTY50-INDEX"
    dep = replace(next(item for item in DEPLOYMENTS if item.key == "5-ema"), symbol=spot)
    client = deploy(dep)
    broker = client.app.state.accounts.get(ACCOUNT).service.require()
    first = date(2026, 12, 18)
    second = date(2026, 12, 21)
    expiry = date(2026, 12, 22)
    call = OptionContract("NFO:NIFTY25100CE", "CE", 25100, expiry, 65)
    put = OptionContract("NFO:NIFTY25500PE", "PE", 25500, expiry, 65)

    async def contracts(symbol):
        assert symbol == spot
        return [call, put]

    def at(day, minute, opened, high, low, closed):
        return Candle(datetime.combine(day, time(9, minute), IST), opened, high, low, closed)

    async def history(symbol, resolution, start, end):
        if symbol == spot:
            return [at(day, 20, 25320, 25320, 25320, 25320) for day in (first, second)]
        assert symbol in (call.symbol, put.symbol)
        premium = 100 if symbol == call.symbol else 150
        if symbol == put.symbol:
            return [
                *[at(first, minute, premium, premium, premium, premium) for minute in range(15, 21)],
                at(first, 21, 144, 158 + EMA5_TARGET, 140, 158 + EMA5_TARGET),
            ]
        return [
            row for day in (first, second) for row in (
                *[at(day, minute, premium, premium, premium, premium) for minute in range(15, 20)],
                at(day, 20, premium, premium, premium - 8, premium - 3),
                at(day, 21, premium - 3, premium + 8 + EMA5_TARGET, premium - 3, premium + 8 + EMA5_TARGET),
            )
        ]

    monkeypatch.setattr(broker, "get_option_contracts", contracts)
    monkeypatch.setattr(broker, "get_history", history)
    catalog = client.get(f"/api/strategies/catalog/{dep.key}", headers=AUTH).json()
    assert catalog["backtest_weekly_options"] and catalog["backtest_option_symbol"] == spot
    url = f"/api/strategies/catalog/{dep.key}/performance"
    query = {"account_id": ACCOUNT, "symbol": call.symbol, "timeframe": "1m",
             "start": first, "end": second, "option_expiry": expiry, "option_lots": 2}
    response = client.get(url, params=query, headers=AUTH)
    assert response.is_success, response.text
    report = response.json()
    assert report["symbol"] == spot
    assert report["option_expiry"] == expiry.isoformat() and report["option_lots"] == 2
    assert [(row["option"]["kind"], row["quantity"], row["entry_price"], row["exit_price"])
            for row in report["trades"]] == [("CE", 130, 98, 99 + EMA5_TARGET), ("PE", 130, 144, 150 + EMA5_TARGET)]
    assert report["trades"][1]["entry_at"].endswith("09:21:00+05:30")
    assert any("1 without both premium histories" in item for item in report["assumptions"])

    contract_query = {key: value for key, value in query.items() if not key.startswith("option_")}
    contract_query["end"] = first
    direct = client.get(url, params=contract_query, headers=AUTH)
    assert direct.is_success, direct.text
    direct_report = direct.json()
    assert direct_report["symbol"] == call.symbol and direct_report["option_expiry"] is None
    assert [(row["entry_price"], row["exit_price"]) for row in direct_report["trades"]] == [(98, 99 + EMA5_TARGET)]


def test_ema5_rolls_weekly_expiries_and_supports_a_fixed_expiry(deploy, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_CROSSOVER_ARCHIVE", str(tmp_path))
    start, expiry, current_expiry = date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 29)
    second, second_expiry = date(2026, 12, 21), date(2026, 12, 22)
    call, put = "NSE:NIFTY26D1525700CE", "NSE:NIFTY26D1526100PE"
    second_call, second_put = "NSE:NIFTY26D2225400CE", "NSE:NIFTY26D2225800PE"
    with (tmp_path / "daily_contracts.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("date", "expiry", "spot_open_0920", "lot", "ce_symbol", "pe_symbol"))
        writer.writerow((start, expiry, 25926.6, 65, call, put))
        writer.writerow((second, second_expiry, 25628.8, 65, second_call, second_put))
    for day in (start, second):
        for side, base in (("CE", 100), ("PE", 150)):
            with (tmp_path / f"{day}_{side}.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(("timestamp", "open", "high", "low", "close", "volume"))
                for minute in range(15, 22):
                    for offset in range(0, 60, 5):
                        price = base
                        if minute == 20 and offset:
                            price -= 6
                        if minute == 21:
                            price += 8 + EMA5_TARGET
                        at = datetime.combine(day, time(9, minute, offset), IST)
                        writer.writerow((int(at.timestamp()), price, price, price, price, 1))

    spot = "NSE:NIFTY50-INDEX"
    dep = replace(next(item for item in DEPLOYMENTS if item.key == "5-ema"), symbol=spot)
    client = deploy(dep)
    broker = client.app.state.accounts.get(ACCOUNT).service.require()

    async def contracts(symbol):
        return [OptionContract("NSE:CURRENTCE", "CE", 25700, current_expiry, 65),
                OptionContract("NSE:CURRENTPE", "PE", 26100, current_expiry, 65)]

    async def history(*args):
        raise AssertionError("An archived session should not query the current broker for candles")

    monkeypatch.setattr(broker, "get_option_contracts", contracts)
    monkeypatch.setattr(broker, "get_history", history)
    query = {"account_id": ACCOUNT, "symbol": spot, "as_of": start}
    expiries = client.get("/api/strategies/option-expiries", params=query, headers=AUTH).json()
    assert expiries == [expiry.isoformat(), second_expiry.isoformat(), current_expiry.isoformat()]
    url = f"/api/strategies/catalog/{dep.key}/performance"
    params = {"account_id": ACCOUNT, "symbol": spot, "timeframe": "1m", "start": start, "end": second, "option_lots": 1}
    response = client.get(url, headers=AUTH, params=params)
    assert response.is_success, response.text
    rolled = response.json()
    assert rolled["option_expiry"] is None
    assert {(row["entry_at"][:10], row["option"]["expiry"], row["option"]["symbol"])
            for row in rolled["trades"]} == {
        (start.isoformat(), expiry.isoformat(), call), (start.isoformat(), expiry.isoformat(), put),
        (second.isoformat(), second_expiry.isoformat(), second_call),
        (second.isoformat(), second_expiry.isoformat(), second_put),
    }

    assert {(row["option"]["kind"], row["entry_price"], row["exit_price"]) for row in rolled["trades"]} == {
        ("CE", 94, 98 + EMA5_TARGET), ("PE", 144, 148 + EMA5_TARGET),
    }
    assert all(row["entry_at"].endswith("09:20:05+05:30") and row["exit_at"].endswith("09:21:00+05:30")
               for row in rolled["trades"])

    response = client.get(url, headers=AUTH, params={**params, "option_expiry": expiries[0]})
    assert response.is_success, response.text
    report = response.json()
    assert report["option_expiry"] == expiry.isoformat()
    assert {row["option"]["symbol"] for row in report["trades"]} == {call, put}
    assert all(row["quantity"] == 65 and row["option"]["expiry"] == expiry.isoformat() for row in report["trades"])


@pytest.mark.parametrize("first_cutoff_minute", [15, 16, None])
def test_ema5_squares_off_each_session_and_blocks_late_entries(first_cutoff_minute):
    dep = next(item for item in DEPLOYMENTS if item.key == "5-ema")
    start = datetime(2026, 12, 17, 15, 9, tzinfo=IST)
    bars = []
    for day, cutoff_minute in enumerate((first_cutoff_minute, 15)):
        opened = start + timedelta(days=day)
        bars.extend(candles((100,) * 5, opened))
        entry = opened.replace(minute=14)
        bars.append(Candle(entry, 100, 100, 94, 99))
        if cutoff_minute is not None:
            cutoff = opened.replace(minute=cutoff_minute)
            bars.append(Candle(cutoff, 92, 120, 90, 100))
            bars.append(Candle(opened.replace(minute=17), 90, 120, 80, 100))

    sim = Simulation(dep, SYM, "1m", daily=[], capital=1000, size_pct=100, tick_size=0.05)
    asyncio.run(sim.run(bars))
    first, second = sim.trades
    assert first.exit_reason == second.exit_reason == "15:15 IST square-off"
    if first_cutoff_minute is None:
        assert (first.exit_at, first.exit_price) == (start.replace(minute=14, second=59), 98.95)
    else:
        assert (first.exit_at, first.exit_price) == (start.replace(minute=first_cutoff_minute), 91.95)
    assert (second.exit_at, second.exit_price) == (start.replace(minute=15) + timedelta(days=1), 91.95)
    assert sim.position == 0


@pytest.mark.parametrize("move", ["entry candle", "touch", "gap"])
def test_ema5_stop_fills_from_entry_price(move):
    dep = next(item for item in DEPLOYMENTS if item.key == "5-ema")
    start = datetime(2026, 12, 17, 10, tzinfo=IST)
    bars = candles([100] * 5, start)
    entry_at = start + timedelta(minutes=5)
    bars.append(Candle(entry_at, 100, 101, 75 if move == "entry candle" else 95, 100))
    if move == "gap":
        bars.append(Candle(entry_at + timedelta(minutes=1), 75, 100, 75, 100))
    elif move == "touch":
        bars.append(Candle(entry_at + timedelta(minutes=1), 100, 101, 78, 100))

    sim = Simulation(dep, SYM, "1m", daily=[], capital=1000, size_pct=100, tick_size=0.05)
    asyncio.run(sim.run(bars))
    trade = sim.trades[0]
    assert trade.entry_price == 98
    assert trade.exit_price == (74.95 if move == "gap" else 77.95)
    assert trade.exit_reason == "20-point stop-loss"
    if move == "gap":
        assert trade.exit_at == entry_at + timedelta(minutes=1)


def test_size_comes_from_equity_and_compounds():
    sim = simulate(closes=(100, 100, 200, 100, 100), capital=1000)
    # 1000 buys 10 at 100; sold at 200 (+1000). The next entry at 100 has 2000: 20 units.
    assert [t.quantity for t in sim.trades][:2] == [10, 20]
    half = simulate(closes=(100, 100, 200, 200), capital=1000, size_pct=50)
    assert half.trades[0].quantity == 5
    broke = simulate(capital=50)  # can't pay for one unit
    assert broke.trades == [] and broke.blocked > 0


@pytest.mark.parametrize("complete_seconds", [True, False])
def test_backtester_uses_five_second_fills_or_minute_fallback(monkeypatch, complete_seconds):
    start = datetime(2026, 10, 20, 4, 0, tzinfo=timezone.utc)
    minute = candles((100, 100, 110), start)
    entry = minute[1].start
    exit = minute[2].start
    fine = (
        Candle(entry, 100, 100, 100, 100),
        Candle(entry + timedelta(seconds=5), 101, 101, 101, 101),
        Candle(exit, 110, 110, 110, 110),
        Candle(exit + timedelta(seconds=5), 109, 109, 109, 109),
    )
    deployment = Deployment(key="new", strategy=EveryBar, symbol=SYM, quantity=1)
    tester = Backtester()

    class Broker:
        async def get_backtest_execution_history(self, symbol, first, last):
            assert (symbol, first, last) == (SYM, start.date(), start.date())
            return fine if complete_seconds else fine[1::2]

    async def history(*args):
        return History(minute, daily=[], since=start.date(), tick_size=0.05)

    monkeypatch.setattr(tester, "_history", history)
    report = asyncio.run(tester.run(1, Broker(), deployment, SYM, "1m", start.date(), start.date(), capital=1000))
    trade, = report.trades
    if complete_seconds:
        assert (trade.entry_at, trade.entry_price, trade.quantity) == (fine[1].start, 101.05, 9)
        assert (trade.exit_at, trade.exit_price) == (fine[3].start, 108.95)
        assert "covers 2 of 3" in report.assumptions[-1]
    else:
        assert (trade.entry_at, trade.entry_price, trade.quantity) == (entry, 100.05, 9)
        assert (trade.exit_at, trade.exit_price) == (exit, 109.95)
        assert "covers 0 of 3" in report.assumptions[-1]


def test_tick_reversal_can_close_and_open_on_the_same_five_second_quote():
    class Flip(EveryBar):
        async def on_bar(self, bar):
            if self.ctx.position > 0:
                await self.ctx.exit()
                if self.ctx.position == 0:
                    await self.ctx.sell()
            else:
                await self.ctx.buy()

    start = datetime(2026, 10, 20, 4, 0, tzinfo=timezone.utc)
    minute = candles((100, 101, 102), start)
    fine = tuple(
        Candle(at, row.open, row.open, row.open, row.open)
        for row in minute
        for at in (row.start, row.start + timedelta(seconds=5))
    )
    dep = Deployment(key="flip", strategy=Flip, symbol=SYM, quantity=1)
    sim = Simulation(dep, SYM, "1m", daily=[], fixed_quantity=1, tick_size=0.05)
    asyncio.run(sim.run(minute, fine))
    long, short = sim.trades
    assert long.direction == "LONG" and short.direction == "SHORT"
    assert (long.exit_at, long.exit_price) == (short.entry_at, short.entry_price)
    assert short.entry_at == minute[2].start + timedelta(seconds=5)


def test_candle_strategy_uses_shared_crossing_and_resting_limit_fills():
    class CandleOrders(EveryBar):
        async def on_backtest_candle(self, candle):
            if self.ctx.position:
                await self.ctx.exit_at(104, candle.start, limit=True)
            else:
                await self.ctx.buy_at(101, candle.start)

    start = datetime(2026, 10, 20, 4, 0, tzinfo=timezone.utc)
    next_minute = start + timedelta(minutes=1)
    minutes = [Candle(start, 100, 103, 100, 103), Candle(next_minute, 103, 105, 103, 105)]
    fine = (
        Candle(start, 100, 100, 100, 100),
        Candle(start + timedelta(seconds=5), 100, 102, 100, 102),
        Candle(start + timedelta(seconds=10), 103, 103, 103, 103),
        Candle(next_minute, 103, 103, 103, 103),
        Candle(next_minute + timedelta(seconds=5), 103, 105, 103, 105),
    )
    deployment = Deployment(key="candle", strategy=CandleOrders, symbol=SYM, quantity=1)
    sim = Simulation(deployment, SYM, "1m", daily=[], fixed_quantity=1, tick_size=0.05)
    asyncio.run(sim.run(minutes, fine))
    trade, = sim.trades
    assert (trade.entry_at, trade.entry_price) == (fine[2].start, 103.05)
    assert (trade.exit_at, trade.exit_price) == (fine[4].start, 104)


def test_candle_reversal_shares_one_execution_quote_between_both_legs():
    class Reverse(EveryBar):
        async def on_backtest_candle(self, candle):
            if self.ctx.position:
                await self.ctx.exit_at(98, candle.start)
                await self.ctx.sell_at(98, candle.start)
            else:
                await self.ctx.buy_at(candle.open, candle.start, observed=True)

    start = datetime(2026, 10, 20, 4, 0, tzinfo=timezone.utc)
    at = start + timedelta(minutes=1)
    minutes = [Candle(start, 100, 100, 100, 100), Candle(at, 100, 100, 96, 96)]
    fine = (
        Candle(at, 100, 100, 100, 100),
        Candle(at + timedelta(seconds=5), 100, 100, 98, 98),
        Candle(at + timedelta(seconds=10), 97, 97, 97, 97),
        Candle(at + timedelta(seconds=15), 96, 96, 96, 96),
    )
    dep = Deployment(key="reverse", strategy=Reverse, symbol=SYM, quantity=1)
    sim = Simulation(dep, SYM, "1m", daily=[], fixed_quantity=1, tick_size=0.05)
    asyncio.run(sim.run(minutes, fine))
    closing, opening = sim.trades
    assert (closing.exit_at, closing.exit_price) == (opening.entry_at, opening.entry_price)
    assert (opening.entry_at, opening.entry_price) == (fine[2].start, 96.95)
    assert opening.exit_at >= opening.entry_at


def test_risk_limits_apply_but_never_block_exits():
    sim = simulate(closes=range(100, 120), max_orders_per_day=3)
    assert len(sim.trades) == 2  # buy, sell, buy (3 orders), then the exit at the end
    assert sim.blocked > 0


def test_summary():
    sim = simulate(closes=(100, 101, 103, 104, 101))
    s = summarize(sim.trades, capital=1000)
    # Trades: 101 -> 103 (+4), 104 -> 101 (-6)
    assert (s["trades"], s["wins"], s["losses"], s["net_pnl"]) == (2, 1, 1, -2)
    assert s["win_rate"] == 50 and s["net_pnl_pct"] == -0.2
    assert s["max_drawdown"] == 6 and s["max_drawdown_pct"] == round(6 / 1004 * 100, 2)
    assert s["profit_factor"] == round(4 / 6, 2)


def test_realized_drawdown_resets_each_year():
    trades = [
        SimTrade("LONG", 65, start, 25_050, None, start + timedelta(minutes=1), 25_001, low=25_000)
        for start in (datetime(2026, 12, 31, 9, 17, tzinfo=IST), datetime(2027, 1, 4, 9, 17, tzinfo=IST))
    ]
    stats = summarize(trades, capital=500_000, realized_drawdown=True)
    assert stats["net_pnl"] == -98 * 65
    assert stats["max_drawdown"] == 49 * 65


def test_trade_excursions():
    # Long at the second candle's open (101); that candle dips to 95 and spikes to 110.
    c = candles((100, 101, 101, 101))
    c[1] = Candle(c[1].start, 101, 110, 95, 101)
    dep = Deployment(key="t", strategy=EveryBar, symbol=SYM, quantity=1)
    sim = Simulation(dep, SYM, "1m", daily=[], capital=250)
    asyncio.run(sim.run(c))
    first = sim.trades[0]
    assert (first.entry_price, first.run_up, first.drawdown) == (101, 18, 12)


def test_minute_candles_aggregate_to_selected_timeframe():
    source = candles(range(100, 116), start=datetime(2026, 10, 20, 4, 0, tzinfo=timezone.utc))
    grouped = _aggregate(source, 15 * 60)
    assert len(grouped) == 2
    assert (grouped[0].open, grouped[0].high, grouped[0].low, grouped[0].close) == (100, 114, 100, 114)
    assert (grouped[1].open, grouped[1].close) == (115, 115)


def test_trade_log_reports_gross_short_loss_and_break_even():
    dep = Deployment(key="gross", strategy=EveryBar, symbol=SYM, quantity=65)
    sim = Simulation(dep, SYM, "1m", daily=[], fixed_quantity=65)
    sim.mark(25_578.60, sim.now)
    sim.request(-65, "Cross below")
    sim.mark(25_578.70, sim.now)
    sim.request(65, "Reverse")
    sim.request(65, "Buy")
    sim.request(-65, "Exit at entry")

    assert [(row["pnl"], row["cum_pnl"], row["commission"]) for row in trade_rows(sim.trades)] == [
        (-6.50, -6.50, 0.0), (0.0, -6.50, 0.0),
    ]
    stats = summarize(sim.trades)
    assert (stats["trades"], stats["losses"], stats["net_pnl"]) == (2, 1, -6.50)


def test_catalog_and_performance(deploy):
    c = deploy(Deployment(key="sma", strategy=SmaCrossover, symbol=SYM, quantity=1,
                          params={"fast": 3, "slow": 8, "allow_short": True}))
    catalog = c.get("/api/strategies/catalog", headers=AUTH).json()
    [item] = catalog["strategies"]
    assert catalog["pagination"] == {"page": 1, "page_size": 5, "total": 1, "total_pages": 1}
    assert item["key"] == "sma" and item["tags"]
    assert {r["kind"] for r in item["rules"]} >= {"entry_long", "entry_short", "exit"}
    assert {p["name"]: p["value"] for p in item["params"]} == {"fast": 3, "slow": 8, "allow_short": True}
    assert c.get("/api/strategies/catalog/nope", headers=AUTH).status_code == 404

    today = datetime.now(IST).date()
    q = f"account_id={ACCOUNT}&symbol={SYM}&start={today - timedelta(days=30)}&end={today}"
    r = c.get(f"/api/strategies/catalog/sma/performance?{q}&timeframe=15m&capital=100000", headers=AUTH)
    assert r.status_code == 200, r.text
    body = r.json()
    s = body["summary"]
    assert s["all"]["trades"] == len(body["trades"]) == s["long"]["trades"] + s["short"]["trades"] > 0
    assert body["trades"][-1]["cum_pnl"] == s["all"]["net_pnl"]
    assert body["capital"] == 100000 and body["size_pct"] == 100 and body["buy_hold"][0]["pnl"] == 0
    # Sized from the capital, not the deployment's quantity of 1.
    assert body["trades"][0]["quantity"] == int(100000 // body["trades"][0]["entry_price"])

    fixed = c.get(f"/api/strategies/catalog/sma/performance?{q}&timeframe=15m&size_mode=fixed&quantity=7", headers=AUTH)
    assert fixed.status_code == 200, fixed.text
    assert fixed.json()["fixed_quantity"] == 7 and {t["quantity"] for t in fixed.json()["trades"]} == {7}
    assert c.get(f"/api/strategies/catalog/sma/performance?{q}&timeframe=15m&size_mode=fixed", headers=AUTH).status_code == 422
    assert all(t["entry_at"] >= body["start"] for t in body["trades"])

    m = c.get(f"/api/strategies/catalog/sma/performance/matrix?{q}&capital=100000", headers=AUTH).json()
    assert set(m["timeframes"]) == set(item["timeframes"])
    assert m["timeframes"]["15m"] == s["all"]

    def status(query):
        return c.get(f"/api/strategies/catalog/sma/performance?{query}", headers=AUTH).status_code

    assert status(f"account_id={ACCOUNT}&symbol=NSE:NOPE&timeframe=1m") == 422
    assert status(f"account_id={ACCOUNT}&symbol={SYM}&timeframe=1m&start={today}&end={today - timedelta(days=1)}") == 422
    assert status(f"account_id={ACCOUNT}&symbol={SYM}&timeframe=1m&start={today - timedelta(days=900)}") == 422
    assert status(f"account_id=999&symbol={SYM}&timeframe=1m") == 404


def test_fixed_symbol_tester_uses_spot_even_with_a_stale_option_symbol(deploy):
    class FixedSpot(EveryBar):
        backtest_symbol = "NSE:NIFTY50-INDEX"

    key = "fixed-spot-test"
    client = deploy(Deployment(
        key=key, strategy=FixedSpot, symbol=FixedSpot.backtest_symbol, timeframe="1m", quantity=1,
    ))
    path = f"/api/strategies/catalog/{key}"
    catalog = client.get(path, headers=AUTH).json()
    assert catalog["backtest_symbol"] == "NSE:NIFTY50-INDEX"

    today = datetime.now(IST).date()
    params = {
        "account_id": ACCOUNT, "symbol": "NSE:NIFTY26D1525500CE", "timeframe": "1m",
        "start": today - timedelta(days=7), "end": today,
    }
    report = client.get(f"{path}/performance", params=params, headers=AUTH)
    assert report.status_code == 200, report.text
    assert report.json()["symbol"] == "NSE:NIFTY50-INDEX"
    matrix = client.get(f"{path}/performance/matrix", params=params, headers=AUTH)
    assert matrix.status_code == 200, matrix.text
    assert matrix.json()["symbol"] == report.json()["symbol"]
    assert matrix.json()["timeframes"]["1m"] == report.json()["summary"]["all"]


@pytest.mark.parametrize(("reentry_time", "reenters"), [((12, 59), True), ((13, 0), False)])
def test_crossover_arm_tester_replays_spot_or_the_two_option_charts(deploy, monkeypatch, reentry_time, reenters):
    parent = "nifty-open-reference-futures-1pt-tp50"
    spot, call, put = "NSE:NIFTY50-INDEX", "NFO:CALL", "NFO:PUT"
    client = deploy(*(
        replace(dep, symbol=spot) for dep in DEPLOYMENTS if dep.key in {parent, "nifty-open-reference-auto-ce-tp50"}
    ))
    broker = client.app.state.accounts.get(ACCOUNT).service.broker
    day, expiry = date(2026, 10, 26), date(2026, 10, 29)
    other_expiry = expiry + timedelta(days=7)
    prices = {
        spot: [(9, 15, 25_010), (9, 16, 25_011), (13, 1, 25_200), (15, 0, 25_015)],
        call: [(9, 15, 100), (9, 16, 101), (9, 17, 94), (9, 18, 98),
               (*reentry_time, 101), (13, 1, 302), (13, 2, 98), (13, 3, 102), (15, 0, 103)],
        put: [(9, 15, 200), (9, 16, 201), (9, 17, 280), (9, 18, 250), (9, 19, 211), (15, 0, 210)],
    }

    async def history(instrument, resolution, start, end):
        if resolution == "D" or not start <= day <= end:
            return []
        return [
            Candle(datetime.combine(day, time(hour, minute), IST), price, price,
                   price - 10 if minute == 15 else price, price)
            for hour, minute, price in prices[instrument]
        ]

    async def execution_history(instrument, start, end):
        opened = prices[instrument][0][2]
        at = datetime.combine(day, time(9, 15, 30), IST)
        if instrument == spot:
            return [Candle(at, 25_000, opened, 25_000, opened)]
        return [Candle(at, opened, opened, opened - 10, opened - 10)]

    async def contracts(underlying):
        assert underlying == spot
        return [
            OptionContract("NFO:LATER", "CE", 24_800, other_expiry, 65),
            OptionContract("NFO:ATM_CALL", "CE", 25_000, expiry, 65),
            OptionContract(call, "CE", 24_800, expiry, 65),
            OptionContract(put, "PE", 25_200, expiry, 65),
        ]

    monkeypatch.setattr(broker, "get_history", history)
    monkeypatch.setattr(broker, "get_option_contracts", contracts)
    monkeypatch.setattr(broker, "get_backtest_execution_history", execution_history)
    detail = client.get(f"/api/strategies/catalog/{parent}", headers=AUTH).json()
    assert detail["strategy"] == "nifty_open_reference_futures_tp50"
    tester = detail["opening_option_details"]["tester"]
    assert tester["backtest_option_pair"] and tester["backtest_symbol"] == spot
    assert tester["backtest_fixed_quantity"] == 65
    listing = client.get("/api/strategies/catalog", headers=AUTH).json()["strategies"]
    listed_parent = next(item for item in listing if item["key"] == parent)
    assert listed_parent["opening_option_details"]["tester"] == tester
    url = f"/api/strategies/catalog/{tester['key']}/performance"
    query = {"account_id": ACCOUNT, "symbol": spot, "timeframe": "1m", "start": day, "end": day}
    spot_response = client.get(url, params=query, headers=AUTH)
    assert spot_response.is_success, spot_response.text
    spot_report = spot_response.json()
    assert spot_report["option_expiry"] is None and spot_report["buy_hold"]
    assert spot_report["fixed_quantity"] == 65
    trade, = spot_report["trades"]
    assert trade["direction"] == "LONG" and trade["quantity"] == 65 and trade["entry_price"] > 25_010
    assert trade["exit_reason"] == "80-point breakout target"
    assert trade["pnl"] == 80 * 65

    options_query = {**query, "option_expiry": expiry, "option_lots": 2}
    response = client.get(url, params=options_query, headers=AUTH)
    assert response.is_success, response.text
    report = response.json()
    assert report["option_expiry"] == expiry.isoformat() and report["option_lots"] == 2
    assert not report["buy_hold"]
    expected = [(call, "LONG", 130, "Opening option body high minus 5-point stop")]
    if reenters:
        expected.append((call, "LONG", 130, "80-point breakout target"))
    expected.append((put, "LONG", 130, "Session square-off"))
    assert [
        (trade["option"]["symbol"], trade["direction"], trade["quantity"], trade["exit_reason"])
        for trade in report["trades"]
    ] == expected
    if reenters:
        target_trade = report["trades"][1]
        assert target_trade["exit_price"] - target_trade["entry_price"] == pytest.approx(80)
        assert target_trade["pnl"] == 80 * 130
    matrix = client.get(f"{url}/matrix", params=options_query, headers=AUTH)
    assert matrix.is_success, matrix.text
    assert matrix.json()["timeframes"]["1m"] == report["summary"]["all"]


def test_breakout_options_reports_premium_fills_through_the_tester(deploy, monkeypatch):
    deployments = [dep for dep in DEPLOYMENTS if dep.key == "nifty-second-candle-breakout-options"]
    client = deploy(*deployments)
    broker = client.app.state.accounts.get(ACCOUNT).service.broker
    symbol = deployments[0].symbol
    first, last, expiry = date(2026, 10, 26), date(2026, 10, 27), date(2026, 10, 29)
    put = OptionContract("NFO:PUT", "PE", 1300, expiry, 65)
    call = OptionContract("NFO:CALL", "CE", 700, expiry, 65)
    missing_exit = False

    def bar(day, minute, price, *, high=None, low=None):
        return Candle(datetime.combine(day, minute, IST), price, high or price, low or price, price)

    async def contracts(underlying):
        assert underlying == symbol
        return [
            OptionContract("NFO:NEARER_PUT", "PE", 1250, expiry, 65),
            OptionContract("NFO:NEARER_CALL", "CE", 750, expiry, 65),
            OptionContract("NFO:LATER_PUT", "PE", 1300, expiry + timedelta(days=7), 65),
            call, put,
        ]

    async def history(instrument, resolution, start, end):
        if resolution == "D":
            return []
        if instrument == symbol:
            return [
                candle for day, price in ((first, 1002), (last, 998))
                for candle in (
                    bar(day, time(9, 16), 1000, high=1001, low=999),
                    bar(day, time(9, 17), price),
                    bar(day, time(9, 22), 1000, high=1001, low=999),
                    bar(day, time(9, 23), price),
                    bar(day, time(15, 9), price),
                )
                if start <= day <= end
            ]
        assert (instrument, start, end) in {(put.symbol, first, first), (call.symbol, last, last)}
        day, sell, buy = (first, 320, 300) if instrument == put.symbol else (last, 290, 300)
        premiums = [bar(day, time(9, 17), sell), bar(day, time(9, 23), sell)]
        return premiums if missing_exit else [*premiums, bar(day, time(15, 9), buy)]

    monkeypatch.setattr(broker, "get_option_contracts", contracts)
    monkeypatch.setattr(broker, "get_history", history)
    query = {"account_id": ACCOUNT, "symbol": symbol}
    expiries = client.get("/api/strategies/option-expiries", params=query, headers=AUTH)
    assert expiries.json() == [expiry.isoformat()]
    assert client.get("/api/strategies/option-expiries", params={**query, "account_id": 999}, headers=AUTH).status_code == 404
    query.update(start=first, end=last, timeframe="1m", option_expiry=expiry, option_lots=2)

    for dep in deployments:
        url = f"/api/strategies/catalog/{dep.key}/performance"
        response = client.get(url, params=query, headers=AUTH)
        assert response.is_success, response.text
        report = response.json()
        assert report["option_expiry"] == expiry.isoformat() and report["option_lots"] == 2
        assert report["summary"]["short"]["net_pnl"] == 1300
        assert report["buy_hold"] == []
        assert [
            (row["option"]["symbol"], row["quantity"], row["entry_price"], row["exit_price"], row["pnl"])
            for row in report["trades"]
        ] == [(put.symbol, 130, 320, 300, 2600), (call.symbol, 130, 290, 300, -1300)]
        matrix = client.get(f"{url}/matrix", params=query, headers=AUTH)
        assert matrix.json()["timeframes"]["1m"] == report["summary"]["all"]
        spot = client.get(url, params={k: v for k, v in query.items() if not k.startswith("option_")}, headers=AUTH)
        assert spot.json()["option_expiry"] is None and spot.json()["buy_hold"]

    missing_exit = True
    response = client.get(url, params={**query, "option_lots": 1}, headers=AUTH)
    assert response.status_code == 422
    assert "Missing premium candle for NFO:PUT at 2026-10-26 15:09 IST" in response.json()["detail"]


@pytest.mark.parametrize("symbol", ["NSE:NIFTY50-INDEX", "NSE:NIFTY 50", "NFO:NIFTY26OCT26000PE"])
@pytest.mark.parametrize("conflicting_reference", [False, True])
def test_0922_tester_handles_duplicate_chart_candles(deploy, monkeypatch, symbol, conflicting_reference):
    dep = next(dep for dep in DEPLOYMENTS if dep.key == "nifty-0922-range-breakout-options")
    client = deploy(replace(dep, symbol=symbol))
    broker = client.app.state.accounts.get(ACCOUNT).service.broker
    day = date(2026, 10, 26)

    async def history(instrument, resolution, start, end):
        assert instrument == symbol
        if resolution == "D":
            return []
        bars = [
            Candle(datetime.combine(day, time(9, minute), IST), opened, high, low, closed)
            for minute, opened, high, low, closed in (
                (22, 100, 105, 95, 100),
                (23, 94, 99, 90, 96),
                (24, 100, 110, 99, 109),
                (25, 109, 114, 99, 102),
            )
        ]
        reference_copy = replace(bars[0], close=101) if conflicting_reference else replace(bars[0], volume=10)
        return [*bars, reference_copy, *bars[1:]]

    async def contracts(*args):
        pytest.fail("A chart replay must not request an option chain")

    monkeypatch.setattr(broker, "get_history", history)
    monkeypatch.setattr(broker, "get_option_contracts", contracts)
    response = client.get(f"/api/strategies/catalog/{dep.key}/performance", params={
        "account_id": ACCOUNT, "symbol": symbol, "timeframe": "1m", "start": day, "end": day,
    }, headers=AUTH)

    assert response.is_success, response.text
    report = response.json()
    assert report["symbol"] == symbol
    exits = [(trade["direction"], trade["exit_reason"]) for trade in report["trades"]]
    assert exits == ([] if conflicting_reference else [("LONG", "initial SL")])
    rejected = client.get(f"/api/strategies/catalog/{dep.key}/performance", params={
        "account_id": ACCOUNT, "symbol": "NSE:SBIN-EQ", "timeframe": "1m", "start": day, "end": day,
    }, headers=AUTH)
    assert rejected.status_code == 422
    assert "Select a NIFTY CE or PE" in rejected.json()["detail"]


@pytest.mark.parametrize("symbol", [
    "NSE:NIFTY26OCT26000CE", "NFO:NIFTY26OCT26000PE", "NSE:NIFTY26OCTFUT", "NFO:NIFTY26OCTFUT",
])
def test_tester_loads_the_selected_contract_candles(deploy, monkeypatch, symbol):
    key = "selected-contract-test"
    client = deploy(Deployment(
        key=key, strategy=EveryBar, symbol=SYM, timeframe="1m", quantity=1, backtest_fixed_quantity=1,
    ))
    broker = client.app.state.accounts.get(ACCOUNT).service.broker
    day = date(2026, 10, 26)

    async def history(instrument, resolution, start, end):
        assert instrument == symbol
        # The tester fills its history cache through today. This fixture only
        # has candles for the selected replay date.
        if resolution == "D" or not start <= day <= end:
            return []
        return [
            Candle(datetime.combine(day, at, IST), opening, high, low, close)
            for at, opening, high, low, close in [
                (time(9, 15), 100, 105, 95, 101),
                (time(9, 16), 102, 103, 94, 95),
                (time(15, 15), 90, 91, 89, 90),
            ]
        ]

    async def contracts(_underlying):
        pytest.fail("A direct contract backtest should only load the selected instrument's history")

    monkeypatch.setattr(broker, "get_history", history)
    monkeypatch.setattr(broker, "get_option_contracts", contracts)
    response = client.get(f"/api/strategies/catalog/{key}/performance", headers=AUTH, params={
        "account_id": ACCOUNT, "symbol": symbol, "timeframe": "1m",
        "start": day, "end": day,
    })
    assert response.is_success, response.text
    report = response.json()
    assert report["symbol"] == symbol and report["option_expiry"] is None
    trade, = report["trades"]
    assert (trade["direction"], trade["entry_price"], trade["exit_price"]) == ("LONG", 102, 90)
