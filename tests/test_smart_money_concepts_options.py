import asyncio
from datetime import date, datetime, timezone

from app.brokers.base import OptionContract
from app.orders.schemas import Product
from app.strategies.base import Bar
from app.strategies.builtin.smart_money_concepts_options import (
    InternalChoch3RCalls,
    _Bracket,
    _Pivot,
)
from app.strategies.deployments import DEPLOYMENTS


AT = datetime(2026, 11, 18, 5, 0, tzinfo=timezone.utc)
EXPIRY = date(2026, 11, 24)


def chain():
    return [
        OptionContract(f"NSE:NIFTY{strike}{kind}", kind, float(strike), EXPIRY, 65)
        for strike in range(24_000, 26_001, 100)
        for kind in ("CE", "PE")
    ]


class LiveContext:
    symbol = "NSE:NIFTY50-INDEX"
    quantity = 130
    tick_size = 0.05
    held_symbol = None
    order_pending = False
    strategy_state = {}

    def __init__(self):
        self.position = 0
        self.last_price = 25_000
        self.orders = []
        self.logs = []

    async def option_contracts(self):
        return chain()

    async def buy(self, quantity=None, reason=None, symbol=None, product=None):
        self.orders.append(("BUY", quantity, symbol, product))
        self.position += quantity

    async def sell(self, quantity=None, reason=None, symbol=None, product=None):
        self.orders.append(("SELL", quantity, symbol, product))
        self.position -= quantity

    async def save_strategy_state(self, state):
        self.strategy_state = state

    def log(self, message):
        self.logs.append(message)


def make():
    ctx = LiveContext()
    strategy = InternalChoch3RCalls(InternalChoch3RCalls.Params(), ctx, 300)
    asyncio.run(strategy.on_start())
    return strategy, ctx


def test_call_enters_at_500_itm_and_exits_at_the_target():
    calls, call_ctx = make()
    calls._pending = [_Bracket(25_000, 24_900, 25_300, 1)]

    asyncio.run(calls._check_entry(25_000, AT))

    assert call_ctx.position == calls._position == 130
    assert call_ctx.orders == [
        ("BUY", 130, "NSE:NIFTY24500CE", Product.DELIVERY)]

    asyncio.run(calls._check_exit(25_300, AT))
    assert call_ctx.position == 0
    assert call_ctx.orders[-1] == (
        "SELL", 130, "NSE:NIFTY24500CE", Product.DELIVERY)


def test_only_internal_choch_creates_25_percent_3r_bracket():
    strategy, _ = make()
    strategy._bar_index = 20
    strategy._trend = -1
    strategy._previous_close = 99
    strategy._high = _Pivot(100, 10, False, 90)
    # The limit is one point below the high of the four-point signal candle.
    bar = Bar("NSE:NIFTY50-INDEX", AT, 300, 100, 102, 98, 101, 4)

    asyncio.run(strategy._process_bar(bar))

    assert len(strategy._pending) == 1
    order = strategy._pending[0]
    assert (order.entry, order.stop, order.target) == (101, 90, 134)


def test_call_deployment_uses_500_itm_options():
    calls = next(value for value in DEPLOYMENTS if value.key == "smart-money-concepts")
    assert calls.strategy is InternalChoch3RCalls
    assert calls.params.itm_points == 500
    assert calls.symbol == "NSE:NIFTY50-INDEX"
    assert calls.strategy.name.endswith("_options")
