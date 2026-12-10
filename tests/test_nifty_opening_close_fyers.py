import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select

from app.accounts import registry
from app.brokers import base as broker_base
from app.brokers.base import Broker, Depth, OptionContract
from app.core import broker_service, db
from app.core.config import Settings
from app.orders.models import OrderRecord
from app.orders.schemas import Order, OrderStatus, OrderType, Position, Product, Side
from app.strategies import runner as strategy_runner
from app.strategies.builtin import nifty_opening_close_reversal_atm_options as opening_close
from app.trades.models import Fill, Position as LedgerPosition, PositionFill
from tests.conftest import TOKEN, add_user, run, runtime


NIFTY = "NSE:NIFTY50-INDEX"
OPENING = datetime(2026, 12, 8, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
CLOSING = OPENING.replace(hour=15, minute=19)
CE = "NSE:NIFTY26D0825800CE"
PE = "NSE:NIFTY26D0825800PE"


def test_spot_feed_recovery_checks_only_matching_opening_close_peers():
    regular = "nifty-opening-close-reversal-atm-options"
    immediate = "nifty-immediate-100-reversal-atm-options"
    runner = strategy_runner.StrategyRunner(SimpleNamespace(), Settings(_env_file=None))

    def instance(instance_id, deployment_key, account_id=4, symbol=NIFTY):
        return strategy_runner.RunningInstance(SimpleNamespace(
            id=instance_id, account_id=account_id, symbol=symbol,
            deployment_key=deployment_key, strategy_state={},
        ))

    recovering = instance(11, regular)
    sibling = instance(12, immediate)
    unrelated = [
        instance(13, immediate, account_id=5),
        instance(14, "other"),
        instance(15, regular, symbol="NSE:BANKNIFTY-INDEX"),
    ]
    for peer in unrelated:
        peer.position = 65
    runner.running = {peer.id: peer for peer in [sibling, *unrelated]}
    ctx = strategy_runner.StrategyContext(runner, recovering)
    assert ctx.spot_feed_recovery_is_flat()

    recovering.position = 65
    assert not ctx.spot_feed_recovery_is_flat()
    recovering.position = 0

    sibling.positions[CE] = 65
    assert not ctx.spot_feed_recovery_is_flat()
    sibling.positions.clear()
    sibling.pending_order_ids.add("pending")
    assert not ctx.spot_feed_recovery_is_flat()
    sibling.pending_order_ids.clear()

    del runner.running[sibling.id]
    runner._stopping[sibling.id] = sibling
    sibling.unknown_submission_ids.add("unknown")
    assert not ctx.spot_feed_recovery_is_flat()
    sibling.unknown_submission_ids.clear()
    del runner._stopping[sibling.id]

    runner._pending_submissions[(4, "in-flight")] = SimpleNamespace(instance=sibling)
    assert not ctx.spot_feed_recovery_is_flat()
    runner._pending_submissions.clear()
    runner._order_instances[(4, "retained")] = sibling
    sibling.pending_order_ids.add("retained")
    assert not ctx.spot_feed_recovery_is_flat()
    sibling.pending_order_ids.clear()
    assert ctx.spot_feed_recovery_is_flat()


class FakeFyersBroker(Broker):
    """In-memory test broker with a FYERS option chain and separate product buckets."""

    def __init__(self):
        super().__init__()
        self.positions = {}
        self.book = Depth(89.95, 90.05, source="test_fyers_stream", age_ms=0)
        self.subscribed = set()
        self.option_subscription_batches = []
        self.option_unsubscriptions = set()

    async def get_history(self, symbol, resolution, start, end):
        assert symbol == NIFTY
        return []

    async def get_option_contracts(self, underlying):
        assert underlying == NIFTY
        next_expiry = OPENING.date() + timedelta(days=7)
        return [
            OptionContract(CE, "CE", 25_800.0, OPENING.date(), 65),
            OptionContract(PE, "PE", 25_800.0, OPENING.date(), 65),
            *(
                OptionContract(f"NSE:NIFTY26D08{strike}{kind}", kind, strike, OPENING.date(), 65)
                for strike in (25_500, 25_550, 25_750, 25_850, 26_100, 26_150)
                for kind in ("CE", "PE")
            ),
            OptionContract("NSE:NIFTY26D1525800CE", "CE", 25_800.0, next_expiry, 65),
            OptionContract("NSE:NIFTY26D1525800PE", "PE", 25_800.0, next_expiry, 65),
        ]

    async def subscribe(self, symbols):
        added = set(symbols) - self.subscribed
        self.subscribed.update(added)
        if options := {symbol for symbol in added if symbol.endswith(("CE", "PE"))}:
            self.option_subscription_batches.append(options)

    async def unsubscribe(self, symbols):
        self.option_unsubscriptions.update(
            symbol for symbol in symbols if symbol.endswith(("CE", "PE"))
        )
        self.subscribed.difference_update(symbols)

    async def get_stream_depth(self, symbol, *, max_age=None):
        return self.book if symbol in self.subscribed else None

    async def get_depth(self, symbol, *, stream_max_age=None):
        return Depth(self.book.bid, self.book.ask, source="test_fyers_rest", age_ms=0)

    async def place_order(self, req):
        assert req.product is Product.INTRADAY
        assert req.order_type is OrderType.LIMIT
        bucket = (req.symbol, req.product)
        if req.side is Side.BUY:
            assert req.limit_price >= self.book.ask
            price, delta = self.book.ask, req.quantity
        else:
            assert req.limit_price <= self.book.bid
            price, delta = self.book.bid, -req.quantity
        self.positions[bucket] = self.positions.get(bucket, 0) + delta
        assert self.positions[bucket] >= 0
        return await self._record(Order(
            client_order_id=req.client_order_id, symbol=req.symbol, side=req.side,
            quantity=req.quantity, order_type=req.order_type, product=req.product,
            limit_price=req.limit_price, status=OrderStatus.FILLED,
            filled_quantity=req.quantity, filled_price=price,
        ))

    async def cancel_order(self, order_id):
        raise AssertionError(f"No open order to cancel: {order_id}")

    async def get_position_quantity(self, symbol, product):
        return self.positions.get((symbol, product), 0)

    async def get_orders(self):
        return list(self._orders.values())

    async def get_positions(self):
        return [Position(symbol=symbol, quantity=quantity, avg_price=self.book.ask)
                for (symbol, _), quantity in self.positions.items() if quantity]

    async def get_funds(self):
        return {"cash": 1_000_000.0}


@pytest.fixture
def opening_close_fyers_session(empty_client, monkeypatch):
    clock = OPENING
    broker = FakeFyersBroker()

    def create_broker(_settings, name, *_args, **_kwargs):
        assert name == "fyers"
        return broker

    def utcnow():
        return clock.astimezone(timezone.utc)

    monkeypatch.setattr(registry, "create_broker", create_broker)
    monkeypatch.setattr(strategy_runner, "utcnow", utcnow)
    monkeypatch.setattr(broker_service, "utcnow", utcnow)
    monkeypatch.setattr(broker_base, "_now", utcnow)
    auth, _ = add_user(empty_client, "fyers-options-test", token=TOKEN, paper=False)
    response = empty_client.post("/api/accounts", headers=auth, json={
        "broker": "fyers", "label": "Offline FYERS test",
        "credentials": {"client_id": "OFFLINE-200", "secret_key": "unused-fake-secret"},
    })
    assert response.status_code == 201, response.text
    account_id = response.json()["id"]
    response = empty_client.post("/api/strategies", headers=auth, json={
        "deployment_key": "nifty-opening-close-reversal-atm-options",
        "account_id": account_id,
        "symbol": NIFTY,
        "timeframe": "1m",
    })
    assert response.status_code == 201, response.text
    instance_id = response.json()["id"]
    response = empty_client.post(f"/api/strategies/{instance_id}/start", headers=auth)
    assert response.status_code == 200, response.text

    assert runtime(empty_client, account_id).service.broker is broker
    runner = empty_client.app.state.strategy_runner

    async def market_tick(at, price=None):
        nonlocal clock
        clock = at
        if price is None:
            runner.running[instance_id].enqueue(strategy_runner.Clock(utcnow()))
        else:
            await broker._emit_tick(NIFTY, price)
        await runner.drain()

    async def warm_open(reference, *, early_price=None, opening_minutes=2, later_price=None):
        at = OPENING
        ready = OPENING + timedelta(minutes=opening_minutes)
        while at < ready:
            price = reference
            if early_price is not None and at < ready - timedelta(seconds=4):
                price = early_price
            if later_price is not None and at >= OPENING + timedelta(minutes=2):
                price = later_price
            await market_tick(at, price)
            at += timedelta(seconds=4)
        return at

    async def market_close():
        await market_tick(CLOSING)

    return auth, instance_id, broker, CLOSING, market_tick, warm_open, market_close


def test_opening_close_strategy_routes_and_flattens_fyers_intraday_options(
    empty_client, opening_close_fyers_session,
):
    auth, instance_id, broker, closing, market_tick, warm_open, market_close = opening_close_fyers_session

    async def session():
        reference = 25_800.0
        at = await warm_open(reference)
        assert await broker.get_orders() == []

        await market_tick(at, reference + 3.05)
        order, = await broker.get_orders()
        assert order.symbol == CE and order.side == Side.BUY
        assert order.status == OrderStatus.FILLED and order.quantity == 65
        assert order.order_type == OrderType.LIMIT

        await market_tick(at + timedelta(seconds=1), reference + 83.05)
        assert await broker.get_orders() == [order]
        await market_tick(at + timedelta(seconds=2), reference + 53.05)
        assert await broker.get_positions() == []
        at += timedelta(seconds=3)
        while at < closing - timedelta(seconds=1):
            await market_tick(at, reference + 3.05)
            at += timedelta(seconds=4)
        await market_tick(closing - timedelta(seconds=1), reference - 0.05)
        held, = await broker.get_positions()
        assert held.symbol == PE and held.quantity == 65

        await market_close()
        assert await broker.get_positions() == []
        await market_tick(closing + timedelta(seconds=1), reference + 3.05)
        orders = await broker.get_orders()
        assert [(order.side, order.status) for order in orders] == [
            (Side.BUY, OrderStatus.FILLED), (Side.SELL, OrderStatus.FILLED),
            (Side.BUY, OrderStatus.FILLED), (Side.SELL, OrderStatus.FILLED),
        ]
        assert not any(order.fast_flat_reversal for order in orders)
        return {order.id: order.limit_price for order in orders}

    sent_limits = run(empty_client, session)
    response = empty_client.get(f"/api/strategies/{instance_id}/signals", headers=auth)
    assert response.status_code == 200, response.text
    signals = response.json()
    entries = [signal for signal in signals if signal["side"] == Side.BUY]
    assert len(entries) == 2
    for entry in entries:
        timing = entry["timings"]
        assert timing["initial_price_source"] == "test_fyers_stream"
        assert timing["initial_bid"] < timing["initial_ask"]
        assert sent_limits[entry["order_id"]] == timing["initial_ask"]
        assert 0 <= timing["tick_to_broker_dispatch_ms"] <= 50
        assert timing["initial_bbo_age_ms"] <= timing["dispatch_bbo_age_ms"] <= 50
    for exit_signal in (signal for signal in signals if signal["side"] == Side.SELL):
        timing = exit_signal["timings"]
        assert timing["initial_price_source"] == "test_fyers_stream"
        assert timing["initial_bid"] < timing["initial_ask"]
        assert sent_limits[exit_signal["order_id"]] == timing["initial_bid"]
        assert 0 <= timing["signal_to_broker_dispatch_ms"] <= timing["decision_to_broker_dispatch_ms"]
        assert timing["dispatch_target_ms"] == 2.0
        assert isinstance(timing["dispatch_target_met"], bool)
    assert {s["reason"] for s in signals if s["side"] == Side.SELL} == {
        "NIFTY spot trailing stop", "15:19 IST FYERS intraday square-off",
    }


@pytest.mark.parametrize("capture_on_clock", [True, False], ids=["clock", "first-gap-tick"])
def test_opening_close_pins_one_pair_from_the_reference_for_every_entry(
    empty_client, monkeypatch, opening_close_fyers_session, capture_on_clock, fixed_dispatch_clock,
):
    auth, instance_id, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    runner = empty_client.app.state.strategy_runner
    account_id = runner.running[instance_id].account_id
    original_stream = broker.get_stream_depth
    subscribed_call_reads = 0

    async def streamed_book(symbol, *, max_age=None):
        nonlocal subscribed_call_reads
        depth = await original_stream(symbol, max_age=max_age)
        if not capture_on_clock and symbol == CE and depth is not None:
            subscribed_call_reads += 1
            if subscribed_call_reads == 1:
                return None  # The first book may arrive just after the subscription.
        return depth

    monkeypatch.setattr(broker, "get_stream_depth", streamed_book)

    async def session():
        reference = 25_825.0  # Equidistant from 25,800 and 25,850. Keep the lower strike.
        at = await warm_open(reference, early_price=25_510.0)
        assert broker.option_subscription_batches == []

        if capture_on_clock:
            await market_tick(at)
            assert broker.option_subscription_batches == [{CE, PE}]
            assert await broker.get_orders() == []
            at += timedelta(seconds=1)

        await market_tick(at, 26_120.0)
        assert broker.option_subscription_batches == [{CE, PE}]
        assert [(order.side, order.symbol) for order in await broker.get_orders()] == [(Side.BUY, CE)]
        await market_tick(at + timedelta(seconds=1), 25_520.0)
        # These simulated ticks arrive back-to-back. Allow the preceding CE close to
        # finish its background ledger proof before the next tick asks to buy CE again.
        if (proof := runner._intent_persistence_tails.get((account_id, CE))) is not None:
            await asyncio.wait_for(asyncio.shield(proof), timeout=2)
        await market_tick(at + timedelta(seconds=2), 26_130.0)
        assert [(order.side, order.symbol) for order in await broker.get_orders()] == [
            (Side.BUY, CE), (Side.SELL, CE), (Side.BUY, PE), (Side.SELL, PE), (Side.BUY, CE),
        ]
        assert broker.option_subscription_batches == [{CE, PE}]
        assert broker.option_unsubscriptions == set()
        assert {CE, PE} <= broker.subscribed

    run(empty_client, session)
    response = empty_client.get(f"/api/strategies/{instance_id}/signals", headers=auth)
    assert response.status_code == 200, response.text
    entries = [signal["timings"] for signal in response.json() if signal["side"] == Side.BUY]
    assert len(entries) == 3
    initial_ms, = [entry["tick_to_broker_dispatch_ms"] for entry in entries
                   if "tick_to_broker_dispatch_ms" in entry]
    reversal_ms = [entry["flat_to_broker_dispatch_ms"] for entry in entries
                   if "flat_to_broker_dispatch_ms" in entry]
    assert 0 <= initial_ms <= 50
    assert len(reversal_ms) == 2 and all(0 <= elapsed <= 50 for elapsed in reversal_ms)
    assert all(0 <= entry["dispatch_bbo_age_ms"] <= 50 for entry in entries)


@pytest.mark.parametrize("book", [
    None,
    Depth(bid=89.95, ask=90.05, age_ms=1_000),
    Depth(bid=88.00, ask=92.00, age_ms=0),
    Depth(bid=90.10, ask=90.05, age_ms=0),
    Depth(bid=0, ask=90.05, age_ms=0),
    Depth(bid=90.05, ask=float("nan"), age_ms=0),
], ids=["missing", "stale", "wide", "crossed", "one-sided", "nonfinite"])
def test_opening_close_skips_unusable_stream_book_and_trades_the_next_cross(
    empty_client, monkeypatch, opening_close_fyers_session, book, fixed_dispatch_clock,
):
    auth, instance_id, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    fallbacks = []
    stream_book = book

    async def streamed_book(*args, **kwargs):
        return stream_book

    async def fallback(*args, **kwargs):
        fallbacks.append(args)
        return None

    monkeypatch.setattr(broker, "get_stream_depth", streamed_book)
    monkeypatch.setattr(broker, "get_depth", fallback)
    monkeypatch.setattr(broker, "get_quotes", fallback)

    async def session():
        nonlocal stream_book
        reference = 25_800.0
        at = await warm_open(reference)
        await market_tick(at, reference + 3.05)
        assert await broker.get_orders() == []
        assert await broker.get_positions() == []

        stream_book = broker.book
        await market_tick(at + timedelta(seconds=1), reference + 3.10)
        assert await broker.get_orders() == []
        await market_tick(at + timedelta(seconds=2), reference - 0.05)
        order, = await broker.get_orders()
        assert order.side == Side.BUY and order.symbol == PE

    run(empty_client, session)
    assert fallbacks == []
    response = empty_client.get(f"/api/strategies/{instance_id}/signals", headers=auth)
    assert response.status_code == 200, response.text
    signals = {signal["symbol"]: signal for signal in response.json()}
    assert len(response.json()) == 2
    assert signals[CE]["side"] == Side.BUY
    assert signals[CE]["outcome"] in {"rejected", "blocked"}
    assert signals[CE]["order_id"] is None
    assert signals[PE]["outcome"] == "placed"


def test_opening_close_flattens_when_a_fresh_streamed_bid_is_unavailable(
    empty_client, monkeypatch, opening_close_fyers_session,
):
    _, _, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    original_stream = broker.get_stream_depth
    original_depth = broker.get_depth
    stream_available = True
    depth_requests = []

    async def streamed_book(symbol, *, max_age=None):
        if stream_available:
            return await original_stream(symbol, max_age=max_age)
        return None

    async def fallback_depth(symbol, *, stream_max_age=None):
        depth_requests.append(symbol)
        return await original_depth(symbol, stream_max_age=stream_max_age)

    monkeypatch.setattr(broker, "get_stream_depth", streamed_book)
    monkeypatch.setattr(broker, "get_depth", fallback_depth)

    async def session():
        nonlocal stream_available
        reference = 25_800.0
        at = await warm_open(reference)
        await market_tick(at, reference + 3.05)
        (entry,) = await broker.get_orders()
        assert entry.status == OrderStatus.FILLED

        stream_available = False
        await market_tick(at + timedelta(seconds=1), reference + 23.05)
        await market_tick(at + timedelta(seconds=2), reference + 3.05)
        _, exit_order = await broker.get_orders()
        assert exit_order.side == Side.SELL and exit_order.symbol == entry.symbol
        assert exit_order.status == OrderStatus.FILLED
        assert depth_requests == [entry.symbol]
        assert await broker.get_positions() == []

    run(empty_client, session)


def test_opening_close_never_sells_a_position_converted_out_of_intraday(
    empty_client, opening_close_fyers_session,
):
    _, _, broker, _, market_tick, warm_open, _ = opening_close_fyers_session

    async def session():
        reference = 25_800.0
        at = await warm_open(reference)
        await market_tick(at, reference + 3.05)
        (entry,) = await broker.get_orders()
        assert entry.symbol == CE

        broker.positions[(CE, Product.DELIVERY)] = broker.positions.pop((CE, Product.INTRADAY))
        await market_tick(at + timedelta(seconds=1), reference + 23.05)
        await market_tick(at + timedelta(seconds=2), reference + 3.05)
        assert await broker.get_orders() == [entry]
        assert await broker.get_position_quantity(CE, Product.DELIVERY) == entry.quantity

    run(empty_client, session)


@pytest.mark.parametrize(("quote_age_ms", "permit_delay_ms"), [
    (0, 51),
    (49, 2),
], ids=["entry-deadline", "quote-expires"])
def test_opening_close_checks_entry_and_bbo_deadlines_at_broker_dispatch(
    empty_client, monkeypatch, opening_close_fyers_session, quote_age_ms, permit_delay_ms,
):
    auth, instance_id, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    service = runtime(empty_client).service
    permits = []
    current_ns = 1_000_000_000

    def clock_ns():
        return current_ns

    async def acquire(priority=False):
        nonlocal current_ns
        permits.append(priority)
        current_ns += permit_delay_ms * 1_000_000

    async def streamed_book(symbol, *, max_age=None):
        return Depth(bid=89.95, ask=90.05, source="test_stream", age_ms=quote_age_ms)

    monkeypatch.setattr(strategy_runner, "monotonic_ns", clock_ns)
    monkeypatch.setattr(broker_service, "monotonic_ns", clock_ns)
    monkeypatch.setattr(broker_base, "monotonic_ns", clock_ns)
    monkeypatch.setattr(opening_close, "monotonic_ns", clock_ns)
    monkeypatch.setattr(service._orders_limit, "acquire", acquire)
    monkeypatch.setattr(broker, "get_stream_depth", streamed_book)

    async def session():
        reference = 25_800.0
        at = await warm_open(reference)
        await market_tick(at, reference + 3.05)
        assert await broker.get_orders() == []

    run(empty_client, session)
    assert permits == [False]
    response = empty_client.get(f"/api/strategies/{instance_id}/signals", headers=auth)
    assert response.status_code == 200, response.text
    (signal,) = response.json()
    assert signal["outcome"] in {"rejected", "blocked"}
    assert "dispatch deadline" in signal["message"].lower()
    assert signal["timings"]["initial_bbo_age_ms"] == quote_age_ms
    assert "tick_to_broker_dispatch_ms" not in signal["timings"]


@pytest.mark.parametrize(("permit_delay_ns", "target_met"), [
    (1_999_000, True),
    (2_000_000, True),
    (2_000_001, False),
    (2_001_000, False),
], ids=["under-target", "at-target", "rounded-to-target", "over-target-within-deadline"])
def test_opening_close_measures_two_ms_target_at_broker_handoff(
    empty_client, monkeypatch, opening_close_fyers_session, permit_delay_ns, target_met,
):
    auth, instance_id, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    service = runtime(empty_client).service
    current_ns = 1_000_000_000

    def clock_ns():
        return current_ns

    async def acquire(priority=False):
        nonlocal current_ns
        if not priority:
            current_ns += permit_delay_ns

    monkeypatch.setattr(strategy_runner, "monotonic_ns", clock_ns)
    monkeypatch.setattr(broker_service, "monotonic_ns", clock_ns)
    monkeypatch.setattr(broker_base, "monotonic_ns", clock_ns)
    monkeypatch.setattr(opening_close, "monotonic_ns", clock_ns)
    monkeypatch.setattr(service._orders_limit, "acquire", acquire)

    async def session():
        reference = 25_800.0
        at = await warm_open(reference)
        await market_tick(at)
        assert {CE, PE} <= broker.subscribed
        await market_tick(at + timedelta(seconds=1), reference + 3.05)
        order, = await broker.get_orders()
        assert order.symbol == CE and order.status == OrderStatus.FILLED

    run(empty_client, session)
    response = empty_client.get(f"/api/strategies/{instance_id}/signals", headers=auth)
    assert response.status_code == 200, response.text
    signal, = response.json()
    assert signal["outcome"] == "placed"
    timing = signal["timings"]
    elapsed_ms = round(permit_delay_ns / 1_000_000, 3)
    assert timing["tick_to_broker_dispatch_ms"] == elapsed_ms
    assert timing["signal_to_broker_dispatch_ms"] == elapsed_ms
    assert timing["dispatch_target_ms"] == 2.0
    assert timing["dispatch_target_met"] is target_met


@pytest.fixture
def fixed_dispatch_clock(monkeypatch):
    def clock_ns():
        return 1_000_000_000

    for module in (strategy_runner, broker_service, broker_base, opening_close):
        monkeypatch.setattr(module, "monotonic_ns", clock_ns)


def test_opening_close_commits_flat_reversal_before_new_leg_handoff(
    empty_client, monkeypatch, opening_close_fyers_session, fixed_dispatch_clock,
):
    _, _, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    account = runtime(empty_client)
    original_fast_save = account.ledger._save_fast_flat_reversal
    original_place = broker.place_order
    fast_attempts = []
    verified_before_dispatch = []

    async def observe_fast_save(order):
        assert order.fast_flat_reversal and order.side is Side.SELL and order.symbol == CE
        assert order.status is OrderStatus.FILLED and order.filled_quantity == order.quantity == 65
        fast_attempts.append(order.id)
        return await original_fast_save(order)

    async def verify_reversal_buy(request):
        if request.side is Side.BUY and request.symbol == PE:
            original_buy, closing_sell = await broker.get_orders()
            assert not original_buy.fast_flat_reversal
            assert fast_attempts == [closing_sell.id]
            async with db.session() as session:
                record = await session.get(OrderRecord, (account.id, closing_sell.id))
                fill, position_link, position = (await session.execute(
                    select(Fill, PositionFill, LedgerPosition)
                    .join(PositionFill, PositionFill.fill_id == Fill.id)
                    .join(LedgerPosition, LedgerPosition.id == PositionFill.position_id)
                    .where(Fill.account_id == account.id, Fill.order_id == closing_sell.id),
                )).one()
                assert (record.status, record.side, record.filled_quantity) == ("FILLED", "SELL", 65)
                assert (fill.symbol, fill.side, fill.quantity) == (CE, "SELL", 65)
                assert (position_link.role, position_link.quantity) == ("exit", 65)
                assert (position.symbol, position.status, position.quantity, position.exit_quantity) == (
                    CE, "CLOSED", 0, 65,
                )
                assert (fill.price, position.avg_exit_price, position.realized_pnl) == (
                    Decimal("89.95"), Decimal("89.95"), Decimal("-6.50"),
                )
            verified_before_dispatch.append(closing_sell.id)
        return await original_place(request)

    monkeypatch.setattr(account.ledger, "_save_fast_flat_reversal", observe_fast_save)
    monkeypatch.setattr(broker, "place_order", verify_reversal_buy)

    async def session():
        reference = 25_800.0
        at = await warm_open(reference)
        await market_tick(at)
        await market_tick(at + timedelta(seconds=1), reference + 3.05)
        await market_tick(at + timedelta(seconds=2), reference - 0.05)
        assert [(order.side, order.symbol) for order in await broker.get_orders()] == [
            (Side.BUY, CE), (Side.SELL, CE), (Side.BUY, PE),
        ]

    run(empty_client, session)
    assert len(verified_before_dispatch) == 1


def test_opening_close_blocks_new_leg_when_flat_reversal_cannot_commit(
    empty_client, monkeypatch, opening_close_fyers_session, fixed_dispatch_clock,
):
    auth, instance_id, broker, _, market_tick, warm_open, _ = opening_close_fyers_session
    account = runtime(empty_client)
    original_apply_order = account.ledger._apply_order
    fast_attempts = []
    ordinary_attempts = []

    async def fail_fast_save(order):
        assert order.fast_flat_reversal and order.side is Side.SELL
        fast_attempts.append(order.id)
        return False

    async def fail_ordinary_save(session, order):
        if order.fast_flat_reversal:
            ordinary_attempts.append(order.id)
            raise RuntimeError("offline test could not persist reversal")
        await original_apply_order(session, order)

    monkeypatch.setattr(account.ledger, "_save_fast_flat_reversal", fail_fast_save)
    monkeypatch.setattr(account.ledger, "_apply_order", fail_ordinary_save)

    async def session():
        reference = 25_800.0
        at = await warm_open(reference)
        await market_tick(at)
        await market_tick(at + timedelta(seconds=1), reference + 3.05)
        await market_tick(at + timedelta(seconds=2), reference - 0.05)
        original_buy, closing_sell = await broker.get_orders()
        assert (original_buy.side, original_buy.symbol) == (Side.BUY, CE)
        assert (closing_sell.side, closing_sell.symbol) == (Side.SELL, CE)
        assert closing_sell.status is OrderStatus.FILLED and closing_sell.fast_flat_reversal
        assert set(fast_attempts) == set(ordinary_attempts) == {closing_sell.id}
        assert account.ledger.health()["unsaved_orders"] == 1
        async with db.session() as session:
            assert await session.get(OrderRecord, (account.id, closing_sell.id)) is None

    run(empty_client, session)
    response = empty_client.get(f"/api/strategies/{instance_id}/signals", headers=auth)
    assert response.status_code == 200, response.text
    attempted_pe, = [signal for signal in response.json() if signal["symbol"] == PE]
    assert attempted_pe["outcome"] == "blocked"
    assert attempted_pe["order_id"] is None
    assert "unsaved order updates" in attempted_pe["message"]
    assert "flat_to_broker_dispatch_ms" not in attempted_pe["timings"]
