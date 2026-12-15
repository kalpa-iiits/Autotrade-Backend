from datetime import date, datetime, time
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.brokers.base import Candle, OptionContract
from app.brokers.fyers import FyersBroker
from app.core.config import Settings
from app.core.market import IST
from app.orders.schemas import Order, OrderStatus, OrderType, Side
from app.strategies.base import Tick
from app.strategies.builtin.nifty_1100_ce_pe_breakout import (
    CE_BANDS,
    PE_BANDS,
    Leg,
    Nifty1100CEPEBreakout,
)
from app.strategies.models import StrategyInstance
from app.strategies.runner import RunningInstance, StrategyContext, StrategyRunner

DAY = date(2026, 12, 8)
CE = "NSE:NIFTY26D0826000CE"
PE = "NSE:NIFTY26D0825900PE"


@pytest.fixture
def anyio_backend():
    return "asyncio"


def at(hour, minute):
    return datetime.combine(DAY, time(hour, minute), IST)


class Context:
    symbol = "NSE:NIFTY50-INDEX"
    entry_orders_available = True

    def __init__(self):
        self.positions = {}
        self.pending_order_symbols = set()
        self.external_long_options = set()
        self.fills = {}
        self.strategy_state = {}
        self.buy = AsyncMock()
        self.sell = AsyncMock()
        self.close_position = AsyncMock()
        self.cancel_symbol_entry = AsyncMock()
        self.preselect_option_symbols = AsyncMock(return_value=True)
        self.save_strategy_state = AsyncMock()
        self.filled_entry_counts = AsyncMock(return_value={CE: 2})

    @property
    def order_pending(self):
        return bool(self.pending_order_symbols)

    def symbol_position(self, symbol):
        return self.positions.get(symbol, 0)

    def symbol_order_pending(self, symbol):
        return symbol in self.pending_order_symbols

    def symbol_entry_fill(self, symbol):
        return self.fills.get(symbol)

    def option_quantity(self, lot):
        return lot

    def start_execution_trace(self, phase):
        pass

    def log(self, *args, **kwargs):
        pass


def prepared_leg(kind, high, low, close):
    symbol = CE if kind == "CE" else PE
    leg = Leg(OptionContract(symbol, kind, 26000, DAY, 65), 65, 0)
    leg.set_reference(Candle(at(11, 0), close, high, low, close))
    return leg


@pytest.mark.parametrize(("kind", "high", "low", "close", "band"), [
    ("CE", 150.05, 146.05, 148, CE_BANDS[0]),
    ("CE", 150.10, 146.05, 148, CE_BANDS[1]),
    ("CE", 153.55, 146.05, 148, CE_BANDS[1]),
    ("CE", 153.60, 146.05, 148, CE_BANDS[2]),
    ("PE", 200, 100, 110, PE_BANDS[0]),
    ("PE", 200, 100, 110.05, PE_BANDS[1]),
    ("PE", 200, 100, 190, PE_BANDS[1]),
    ("PE", 200, 100, 190.05, PE_BANDS[2]),
])
def test_reference_band_boundaries(kind, high, low, close, band):
    leg = prepared_leg(kind, high, low, close)
    assert leg.reference is band
    assert leg.buy_at / 20 == round(high + band.buy.buffer + 0.05, 2)
    assert leg.sell_at / 20 == round(low - band.sell.buffer - 0.05, 2)


@pytest.mark.anyio
async def test_manual_hedge_blocks_only_entries_on_its_contract():
    ctx = Context()
    ctx.external_long_options.add(CE)
    strategy = Nifty1100CEPEBreakout(Nifty1100CEPEBreakout.Params(), ctx)
    await strategy.on_start()
    strategy.day = DAY
    strategy.legs = {
        CE: prepared_leg("CE", 151, 147, 150),
        PE: prepared_leg("PE", 150, 140, 145),
    }

    async def tick(symbol, price):
        await strategy.on_tick(Tick(symbol, price, at(11, 1), monotonic_ns()))

    await tick(CE, 154)
    await tick(CE, 154.05)
    await tick(CE, 144)
    await tick(CE, 143.95)
    ctx.buy.assert_not_awaited()
    ctx.sell.assert_not_awaited()
    await tick(PE, 153)
    await tick(PE, 153.05)
    ctx.buy.assert_awaited_once()
    assert ctx.buy.call_args.kwargs["symbol"] == PE

    ctx.external_long_options.clear()
    await tick(CE, 143.90)
    ctx.sell.assert_not_awaited()
    await tick(CE, 144)
    await tick(CE, 143.95)
    ctx.sell.assert_awaited_once()
    assert ctx.sell.call_args.kwargs["symbol"] == CE


@pytest.mark.anyio
async def test_contracts_use_independent_openings_same_day_expiry_and_lower_strike():
    ctx = Context()
    ce_tie = OptionContract("NSE:NIFTY26D0826050CE", "CE", 26050, DAY, 65)
    late = OptionContract("NSE:NIFTY26D0825850PE", "PE", 25850, DAY, 65)
    later_expiry = OptionContract("NSE:NIFTY26D1526000CE", "CE", 26000, date(2026, 12, 15), 65)
    ctx.option_contracts = AsyncMock(return_value=[
        ce_tie, later_expiry, late, OptionContract(CE, "CE", 26000, DAY, 65),
        OptionContract(PE, "PE", 25900, DAY, 65),
    ])
    opens = {CE: 149.95, ce_tie.symbol: 150.05, PE: 148, late.symbol: 150}
    ctx.option_session_opens = AsyncMock(return_value=opens)

    async def history(resolution, days, *, symbol):
        price = opens[symbol]
        minute = 16 if symbol == late.symbol else 15
        return [Candle(at(9, minute), price, price, price, price, volume=65)]

    ctx.history = history
    strategy = Nifty1100CEPEBreakout(Nifty1100CEPEBreakout.Params(), ctx)
    await strategy.on_start()
    legs = await strategy._pin(DAY)
    assert later_expiry.symbol not in ctx.option_session_opens.call_args.args[0]
    assert list(legs) == [CE, PE]
    assert legs[CE].entries == 2
    assert legs[PE].entries == 0
    ctx.preselect_option_symbols.assert_awaited_once_with({CE, PE})
    assert ctx.save_strategy_state.call_args.args[0]["day"] == DAY.isoformat()


@pytest.mark.anyio
async def test_fresh_crossings_independent_positions_lock_and_combined_cap():
    ctx = Context()
    strategy = Nifty1100CEPEBreakout(Nifty1100CEPEBreakout.Params(), ctx)
    await strategy.on_start()
    strategy.day = DAY
    ce = prepared_leg("CE", 151, 147, 150)
    pe = prepared_leg("PE", 150, 140, 145)
    strategy.legs = {CE: ce, PE: pe}
    ce.entries = ce.reference.cap - 1

    async def tick(symbol, price, hour=11, minute=1):
        await strategy.on_tick(Tick(symbol, price, at(hour, minute), monotonic_ns()))

    # Start outside the CE sell trigger, then rearm at the exact buffered price.
    await tick(CE, 143.95)
    await tick(CE, 143.90)
    ctx.sell.assert_not_awaited()
    await tick(CE, 144)
    await tick(CE, 143.95)
    ctx.sell.assert_awaited_once()
    assert ctx.sell.call_args.kwargs["option_entry_limits"].submit_before == at(14, 30)
    ctx.pending_order_symbols.add(CE)
    await tick(PE, 153)
    await tick(PE, 153.05)
    ctx.buy.assert_awaited_once()
    assert ctx.buy.call_args.kwargs["symbol"] == PE
    assert ctx.buy.call_args.kwargs["option_entry_limits"].stream_only

    ctx.pending_order_symbols.clear()
    ctx.positions[CE] = -65
    ctx.fills[CE] = (143.85, monotonic_ns())
    await tick(CE, 133.85)
    assert ce.locked
    await tick(CE, 138.85)
    ctx.close_position.assert_awaited_once_with(CE, -65, "11:00 option profit lock")
    del ctx.positions[CE]
    await tick(CE, 154)
    await tick(CE, 154.05)
    assert ce.entries == ce.reference.cap
    assert ctx.buy.await_count == 1


@pytest.mark.anyio
async def test_cutoff_and_square_off_from_clock_without_market_ticks():
    ctx = Context()
    strategy = Nifty1100CEPEBreakout(Nifty1100CEPEBreakout.Params(), ctx)
    await strategy.on_start()
    strategy.day = DAY
    strategy.legs = {CE: prepared_leg("CE", 151, 147, 150)}
    await strategy.on_tick(Tick(CE, 144, at(14, 29), monotonic_ns()))
    await strategy.on_tick(Tick(CE, 143.95, at(14, 30), monotonic_ns()))
    ctx.sell.assert_not_awaited()

    ctx.positions[CE] = 65
    ctx.pending_order_symbols.add(PE)
    await strategy.on_clock(at(15, 19))
    ctx.close_position.assert_awaited_once_with(CE, 65, "11:00 option live square-off")
    ctx.cancel_symbol_entry.assert_awaited_once_with(PE, "11:00 option live square-off")


@pytest.mark.anyio
async def test_runner_routes_preselected_ticks_and_tracks_independent_fills(monkeypatch):
    runner = StrategyRunner(None, Settings())
    monkeypatch.setattr(runner, "service", lambda _: SimpleNamespace(
        connected=True, records_reliable=lambda: True,
    ))
    instance = RunningInstance(StrategyInstance(
        id=1, account_id=7, symbol=Context.symbol, quantity=65, max_order_qty=65,
        max_position=65, max_orders_per_day=40,
    ))
    ctx = StrategyContext(runner, instance)
    instance.strategy = Nifty1100CEPEBreakout(Nifty1100CEPEBreakout.Params(), ctx)
    runner.running[instance.id] = instance
    instance.preselected_option_symbols = {CE, PE}
    await runner.on_tick(7, CE, 155)
    await runner.on_tick(7, "NSE:NIFTY26D0825800CE", 155)
    assert instance.ticks.qsize() == 1
    assert instance.ticks.get_nowait().symbol == CE

    instance.pending_order_ids.add("ce")
    runner._order_symbols[7, "ce"] = CE
    assert runner._check(instance, Side.BUY, 65, CE)
    assert runner._check(instance, Side.SELL, 65, PE) is None
    for symbol, side, price in [(CE, Side.BUY, 154.05), (PE, Side.SELL, 140.25)]:
        runner._apply_order(instance, Order(
            id=symbol, symbol=symbol, side=side, quantity=65, order_type=OrderType.LIMIT,
            status=OrderStatus.FILLED, filled_quantity=65, filled_price=price,
        ))
    assert instance.position == 0
    assert ctx.symbol_position(CE) == 65
    assert ctx.symbol_position(PE) == -65
    assert ctx.symbol_entry_fill(CE)[0] == 154.05
    assert ctx.symbol_entry_fill(PE)[0] == 140.25


@pytest.mark.anyio
async def test_fyers_ranks_from_opening_quotes_in_standard_plan_batches():
    batches = []

    def quotes(request):
        batch = request["symbols"].split(",")
        batches.append(batch)
        return {"s": "ok", "d": [
            {"s": "ok", "n": symbol, "v": {"open_price": 150.05, "lp": 99, "volume": int(symbol != "option0")}}
            for symbol in batch
        ]}

    model = SimpleNamespace(_model=SimpleNamespace(quotes=quotes), _acquire_data_read=AsyncMock())
    prices = await FyersBroker.get_session_opens(model, [f"option{i}" for i in range(51)])
    assert [len(batch) for batch in batches] == [50, 1]
    assert model._acquire_data_read.await_count == len(batches)
    assert len(prices) == 50
    assert prices["option50"] == 150.05
    assert "option0" not in prices
