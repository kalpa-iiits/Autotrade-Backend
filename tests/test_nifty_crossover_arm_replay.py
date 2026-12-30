import asyncio
import csv
from datetime import date, datetime, time
from types import SimpleNamespace

import pytest

from app.brokers.base import Candle, OptionContract
from app.strategies.backtest import IST, Backtester
from app.strategies.builtin.nifty_crossover_arm_replay import CROSSOVER_ARM_REPLAY

DEP = CROSSOVER_ARM_REPLAY
DEC_1 = date(2026, 12, 1)
DEC_2 = date(2026, 12, 2)
DEC_8 = date(2026, 12, 8)
HISTORY = ((time(9, 15, 30), 100), (time(9, 16), 101), (time(9, 17), 182), (time(15), 103))


def test_options_use_archived_contracts_and_roll_to_the_next_broker_expiry(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOTRADE_NIFTY_CROSSOVER_ARCHIVE", str(tmp_path))
    with (tmp_path / "daily_contracts.csv").open("w", newline="") as source:
        writer = csv.writer(source)
        writer.writerow(["date", "expiry", "spot_open_0920", "lot", "ce_symbol", "pe_symbol"])
        writer.writerow([DEC_1, DEC_1, 25340, 65, "ARCH25100CE", "ARCH25500PE"])
    for kind in ("CE", "PE"):
        with (tmp_path / f"{DEC_1}_{kind}.csv").open("w", newline="") as source:
            writer = csv.writer(source)
            writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
            for clock, price in HISTORY:
                writer.writerow([int(datetime.combine(DEC_1, clock, IST).timestamp()), *([price] * 4), 1])

    chain = [
        OptionContract("BROKER25200CE", "CE", 25200, DEC_8, 60),
        OptionContract("BROKER25600PE", "PE", 25600, DEC_8, 60),
    ]

    async def get_option_contracts(symbol):
        assert symbol == DEP.symbol
        return chain

    async def get_contract_history(symbol, resolution, start, end):
        assert resolution == "1"
        assert (start, end) == (DEC_2, DEC_2)
        assert symbol in {c.symbol for c in chain}
        return [Candle(datetime.combine(DEC_2, clock, IST), price, price, price, price)
                for clock, price in HISTORY[1:]]

    async def get_backtest_execution_history(symbol, start, end):
        if symbol == DEP.symbol:
            return [Candle(datetime.combine(day, time(9, 15, 30), IST), price, price, price, price)
                    for day, price in ((DEC_1, 25340), (DEC_2, 25360))]
        return [Candle(datetime.combine(DEC_2, time(9, 15, 30), IST), 100, 150, 90, 99)]

    async def get_tick_size(symbol):
        return 0.05

    broker = SimpleNamespace(name="arrow", get_option_contracts=get_option_contracts,
                             get_contract_history=get_contract_history,
                             get_backtest_execution_history=get_backtest_execution_history,
                             get_tick_size=get_tick_size)
    run = asyncio.run(Backtester().run(1, broker, DEP, DEP.symbol, "1m", DEC_1, DEC_2, option_lots=2))

    assert run.option_expiry is None
    assert run.option_lots == 2
    assert {(trade.option.symbol, trade.option.expiry, trade.quantity) for trade in run.trades} == {
        ("ARCH25100CE", DEC_1, 130), ("ARCH25500PE", DEC_1, 130),
        ("BROKER25200CE", DEC_8, 120), ("BROKER25600PE", DEC_8, 120),
    }
    for trade in run.trades:
        assert trade.entry_at.astimezone(IST).time() == time(9, 16)
        assert trade.exit_price - trade.entry_price == pytest.approx(80)
        assert trade.exit_reason == "80-point breakout target"
