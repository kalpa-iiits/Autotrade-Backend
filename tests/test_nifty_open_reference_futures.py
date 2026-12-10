import asyncio
from datetime import datetime, time, timedelta
from time import monotonic_ns
from unittest.mock import AsyncMock

import pytest

from app.brokers import base as broker_base
from app.core import broker_service
from app.orders.schemas import OrderType, Product, Side
from app.strategies import runner as runner_module
from app.strategies.base import Tick
from app.strategies.builtin import nifty_open_reference_futures as opening
from app.strategies.deployment import Deployment
from tests.conftest import run, runtime
from tests.test_strategies import deploy, start_strategy


DAY = datetime(2026, 12, 10, tzinfo=opening.IST)


class Context:
    symbol = "NSE:NIFTY26DECFUT"
    broker_name = "fyers"
    quantity = lot_size = 65
    dropped_ticks = 0
    entry_orders_available = True
    reconciliation_error = None

    def __init__(self):
        self.position = 0
        self.entry_fill_at = None
        self.order_pending = False
        self.fill = None
        self.hold_close = False
        self.orders = []
        self.pending_order_symbols = set()

    @property
    def positions(self):
        return {self.symbol: self.position} if self.position else {}

    def log(self, *args, **kwargs):
        pass

    def start_execution_trace(self, *args, **kwargs):
        pass

    def symbol_entry_fill(self, symbol):
        return self.fill

    async def buy(self, quantity, reason, *, product, submit_before):
        await self._open(quantity, product, submit_before)

    async def sell(self, quantity, reason, *, product, submit_before):
        await self._open(-quantity, product, submit_before)

    async def _open(self, quantity, product, deadline):
        assert not self.position and not self.order_pending
        assert product == Product.DELIVERY and deadline.time() == time(9, 19)
        self.orders.append(("entry", quantity))
        self.position = quantity
        self.fill = (25_001.10 if quantity > 0 else 24_999.00, 0)

    async def close_position(self, symbol, quantity, reason, *, product):
        assert symbol == self.symbol and quantity == self.position and product == Product.DELIVERY
        self.orders.append(("close", reason))
        if self.hold_close:
            self.order_pending = True
        else:
            self.position = 0
            self.fill = None

    async def cancel_symbol_entry(self, symbol, reason):
        self.orders.append(("cancel", reason))


def tick(price, minute=15, second=0, *, traded=None):
    at = DAY.replace(hour=9, minute=minute, second=second)
    return Tick(Context.symbol, price, at, traded_epoch=int((traded or at).timestamp()))


def strategy(monkeypatch, ctx, start=None):
    monkeypatch.setattr(opening, "utcnow", lambda: start or DAY.replace(hour=9, minute=14))
    return opening.NiftyOpenReferenceFutures(opening.NiftyOpenReferenceFutures.Params(), ctx)


def test_actual_fill_stop_and_confirmed_reversal(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        preopen = DAY.replace(hour=9, minute=14, second=59)
        await rule.on_tick(tick(24_980, traded=preopen))
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(25_000.20, second=2))
        assert ctx.position == 65  # The actual long fill was 25001.10.
        ctx.hold_close = True
        await rule.on_tick(tick(24_999.50, second=3))
        assert ctx.orders == [("entry", 65), ("close", "1-point stop")]
        ctx.order_pending = False
        ctx.position = 0
        ctx.fill = None
        await rule.on_clock(DAY.replace(hour=9, minute=15, second=3))
        assert ctx.orders[-1] == ("entry", -65)

    asyncio.run(run())


def test_target_rearms_only_at_reference_and_cutoff_keeps_position(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(25_633.10, second=2))
        await rule.on_tick(tick(25_010, second=3))
        assert ctx.orders == [("entry", 65), ("close", "632-point target")]
        await rule.on_tick(tick(25_000, second=4))
        await rule.on_tick(tick(25_000.50, second=5))
        await rule.on_clock(DAY.replace(hour=9, minute=19))
        assert ctx.position == 65
        await rule.on_clock(DAY.replace(hour=15, minute=29, second=55))
        assert ctx.orders[-1] == ("close", "15:29:55 IST square-off")
        assert ctx.position == 0

    asyncio.run(run())


def test_same_side_stop_and_delayed_flat_across_entry_cutoff(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        await rule.on_tick(tick(25_000.10, second=2))
        await rule.on_tick(tick(25_001, second=3))
        assert ctx.orders == [("entry", 65), ("close", "1-point stop")]
        await rule.on_tick(tick(25_000, minute=18, second=57))
        await rule.on_tick(tick(25_000.50, minute=18, second=58))
        ctx.hold_close = True
        await rule.on_tick(tick(24_999.50, minute=18, second=59))
        ctx.position = 0
        ctx.order_pending = False
        await rule.on_clock(DAY.replace(hour=9, minute=19))
        await rule.on_tick(tick(24_999, minute=19))
        assert ctx.orders == [
            ("entry", 65), ("close", "1-point stop"),
            ("entry", 65), ("close", "1-point stop"),
        ]

    asyncio.run(run())


def test_cold_start_protects_reconciled_position(monkeypatch):
    ctx = Context()
    ctx.position = -65
    ctx.fill = (25_000, 0)
    now = DAY.replace(hour=9, minute=17)
    ctx.entry_fill_at = now - timedelta(minutes=1)
    rule = strategy(monkeypatch, ctx, now)

    async def run():
        await rule.on_start()
        await rule.on_tick(tick(25_001, minute=17))
        await rule.on_tick(tick(24_999, minute=17, second=1))
        assert ctx.orders == [("close", "1-point stop")]

    asyncio.run(run())


def test_stop_trigger_is_retained_but_cannot_submit_during_reconciliation(monkeypatch):
    ctx = Context()
    rule = strategy(monkeypatch, ctx)

    async def run():
        await rule.on_start()
        await rule.on_tick(tick(25_000))
        await rule.on_tick(tick(25_000.50, second=1))
        ctx.reconciliation_error = "Broker positions disagree"
        await rule.on_tick(tick(25_000.10, second=2))
        await rule.on_clock(DAY.replace(hour=9, minute=15, second=3))
        assert ctx.position == 65 and ctx.orders == [("entry", 65)]
        ctx.reconciliation_error = None
        await rule.on_clock(DAY.replace(hour=9, minute=15, second=4))
        assert ctx.orders[-1] == ("close", "1-point stop")
        assert ctx.position == 0

    asyncio.run(run())


@pytest.mark.parametrize(("symbol", "lot", "reference", "order_type", "stream_book"), [
    ("NSE:NIFTY26DECFUT", 1, 25_000, OrderType.MARKET, False),
    ("NSE:BANKNIFTY26DEC49000PE", 30, 100, OrderType.LIMIT, False),
    ("NSE:IDEA26DEC10CE", 50, 10.01, OrderType.LIMIT, True),
])
def test_stream_dispatch_and_cutoff_through_runner(
    deploy, monkeypatch, symbol, lot, reference, order_type, stream_book,
):
    deployment = Deployment(
        key="reference-future-test", strategy=opening.NiftyOpenReferenceFutures,
        symbol=symbol, quantity=65, max_order_qty=100, max_position=100, max_orders_per_day=100,
    )
    client = deploy(deployment)
    service = runtime(client).service
    broker = service.broker
    broker.prices[symbol] = reference
    monkeypatch.setattr(broker, "get_lot_size", AsyncMock(return_value=lot))
    if stream_book:
        monkeypatch.setattr(service, "name", "fyers")
        monkeypatch.setattr(broker, "get_tick_size", AsyncMock(return_value=0.01))

        async def book(symbol, **kwargs):
            price = broker.prices[symbol]
            return broker_base.Depth(bid=price - 0.01, ask=price, source="stream", age_ms=0)

        monkeypatch.setattr(broker, "get_stream_depth", book)
    current = [DAY.replace(hour=9, minute=14)]
    observed = list(current)
    for module in (opening, runner_module, broker_service):
        monkeypatch.setattr(module, "utcnow", lambda: current[0])
    monkeypatch.setattr(broker_base, "_now", lambda: observed[0])
    instance = start_strategy(client, deployment.key)
    runner = client.app.state.strategy_runner
    inst = runner.running[instance["id"]]
    placements = []
    real_place = broker.place_order

    async def place(req):
        placements.append((
            req.side, req.product, req.order_type, req.quantity,
            inst.execution_trace.snapshot(), req.limit_price,
        ))
        return await real_place(req)

    monkeypatch.setattr(broker, "place_order", place)

    async def stream(price, at, now=None):
        current[0] = now or at
        observed[0] = at
        broker.prices[symbol] = price
        await broker._emit_tick(
            symbol, price, received_ns=monotonic_ns(), traded_epoch=int(at.timestamp()),
        )
        await runner.drain()

    opening_at = DAY.replace(hour=9, minute=15)
    run(client, stream, reference, opening_at)
    run(client, stream, reference + 0.50, opening_at + timedelta(seconds=1))
    assert inst.position == lot
    assert inst.symbol_entry_fills[symbol][0] == reference + 0.50
    assert placements[0][4]["dispatch_target_ms"] == 2.0
    assert placements[0][4]["signal_to_broker_dispatch_ms"] >= 0
    if stream_book:
        assert placements[0][5] == 10.51
        assert placements[0][4]["initial_price_source"] == "stream"

    run(client, stream, reference - 1.00, DAY.replace(hour=9, minute=18, second=59),
        DAY.replace(hour=9, minute=19))
    assert inst.position == 0
    assert [p[:4] for p in placements] == [
        (Side.BUY, Product.DELIVERY, order_type, lot), (Side.SELL, Product.DELIVERY, order_type, lot),
    ]


def test_fyers_option_entry_uses_selected_premium_and_streamed_book(monkeypatch):
    ctx = Context()
    ctx.symbol = "NSE:NIFTY26DEC26000PE"
    ctx.sell = AsyncMock()
    ctx.buy = AsyncMock()
    rule = strategy(monkeypatch, ctx)
    at = DAY.replace(hour=9, minute=15)

    async def run():
        await rule.on_start()
        await rule.on_tick(Tick("NSE:NIFTY26DECFUT", 25_000, at, traded_epoch=int(at.timestamp())))
        await rule.on_tick(Tick(ctx.symbol, 100, at, traded_epoch=int(at.timestamp())))
        await rule.on_tick(Tick(ctx.symbol, 99.50, at, traded_epoch=int(at.timestamp())))

    asyncio.run(run())
    ctx.buy.assert_not_called()
    ctx.sell.assert_awaited_once()
    assert ctx.sell.call_args.args[0] == 65
    limits = ctx.sell.call_args.kwargs["option_entry_limits"]
    assert limits.stream_only and limits.max_quote_age_ms == 250
    assert limits.submit_before.time() == time(9, 19)
    assert rule.best_option_quote_age_ms == 250
