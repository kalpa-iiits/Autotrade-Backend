"""FyersBroker tests with a fake REST model and fake sockets — no network, no real orders."""

import asyncio
import json
import threading
import time
from datetime import date, datetime, time as wall_time, timedelta

import httpx
import pytest

from app.brokers import MissingCredentials, OrderError, create_broker
from app.brokers.base import Depth, immediate_order_listener
from app.brokers.fyers import FyersBroker, parse_option_greeks
from app.core.broker_service import BrokerNotConnected, BrokerService
from app.core.config import Settings
from app.core.ratelimit import RateLimiter
from tests.conftest import AUTH, TOKEN
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Product, Side


class FakeModel:
    def __init__(self):
        self.placed = []
        self.baskets = []
        self.cancel_ok = True
        self.cancelled = []
        self.modified = []
        self.history_requests = []
        self.optionchain_requests = []

    def place_order(self, data):
        self.placed.append(data)
        if data["symbol"] == "NSE:BAD-EQ":
            return {"s": "error", "code": -50, "message": "Invalid symbol"}
        return {"s": "ok", "code": 1101, "id": "2410250001", "message": "Order submitted"}

    def place_basket_orders(self, data):
        self.baskets.append(data)
        return {"s": "ok", "code": 200, "message": "", "data": [
            {
                "statusCode": 200,
                "statusDescription": "HTTP OK",
                "body": {"s": "ok", "code": 1101, "id": f"basket-{index}"},
            }
            for index, _ in enumerate(data, 1)
        ]}

    def modify_order(self, data):
        self.modified.append(data)
        if data["id"] == "done":
            return {"s": "error", "message": "Order already executed"}
        return {"s": "ok", "id": data["id"]}

    def depth(self, data):
        if data["symbol"] == "NSE:EMPTY-EQ":
            return {"s": "ok", "d": {}}
        return {"s": "ok", "d": {data["symbol"]: {
            "bids": [{"price": 799.5, "volume": 10}, {"price": 799.0, "volume": 4}],
            "ask": [{"price": 0, "volume": 0}, {"price": 800.5, "volume": 7}],  # an empty level first
        }}}

    def cancel_order(self, data):
        self.cancelled.append(data)
        if self.cancel_ok:
            return {"s": "ok", "id": data["id"]}
        return {"s": "error", "message": "Order already executed"}

    def orderbook(self):
        return {"s": "ok", "orderBook": [{
            "id": "2410250001", "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
            "status": 6, "limitPrice": 800.0, "tradedPrice": 0, "message": "",
        }]}

    def positions(self):
        return {"s": "ok", "netPositions": [
            {"symbol": "NSE:SBIN-EQ", "netQty": 10, "netAvg": 801.5},
            {"symbol": "NSE:TCS-EQ", "netQty": 0, "netAvg": 0},
        ]}

    def funds(self):
        return {"s": "ok", "fund_limit": [
            {"title": "Total Balance", "equityAmount": 50000.0},
            {"title": "Available Balance", "equityAmount": 42000.0},
        ]}

    def history(self, data):
        self.history_requests.append(data)
        return {"s": "ok", "candles": []}

    def optionchain(self, data):
        self.optionchain_requests.append(data)
        if not data.get("timestamp"):
            return {"s": "ok", "data": {"expiryData": [
                {"date": "17-11-2026", "expiry": "1794918600", "expiry_flag": "W"},
                {"date": "24-11-2026", "expiry": "1795523400", "expiry_flag": "W"},
            ], "optionsChain": []}}
        return {"s": "ok", "data": {"optionsChain": [{
            "symbol": "NSE:NIFTY26N1724900CE", "option_type": "CE", "strike_price": 24900,
            "ltp": 569.75, "bid": 569.5, "ask": 570.0,
            "greeks": {"delta": 0.847, "gamma": 0.0004, "theta": -15.9,
                       "vega": 5.2, "iv": 18.17},
        }]}}


class FakeSocket:
    """Stands in for FyersDataSocket and FyersOrderSocket; records calls, fires callbacks."""

    instances: list["FakeSocket"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.order_mapper = {}
        self.subscribed = []
        self.unsubscribed = []
        self.closed = False
        FakeSocket.instances.append(self)

    def connect(self):
        self.kwargs["on_connect"]()

    def close_connection(self):
        self.closed = True

    def subscribe(self, **kwargs):
        self.subscribed.append(kwargs)

    def unsubscribe(self, **kwargs):
        self.unsubscribed.append(kwargs)

    def push(self, callback_name, message):
        # Real SDK callbacks arrive on a background thread.
        t = threading.Thread(target=self.kwargs[callback_name], args=(message,))
        t.start()
        t.join()


async def drain_socket_events(broker, timeout=0.2):
    # The SDK callback has returned, but call_soon_threadsafe can still be waiting
    # to enqueue the event. Give that callback a turn before joining the queue.
    await asyncio.sleep(0)
    await asyncio.wait_for(broker._events.join(), timeout)


def make_broker():
    FakeSocket.instances = []
    model = FakeModel()
    broker = FyersBroker(
        client_id="XB12345-100", access_token="tok", log_dir="/tmp/autotrade-test-logs",
        model=model, data_socket_factory=FakeSocket, order_socket_factory=FakeSocket,
    )
    return broker, model


def make_async_broker(http: httpx.AsyncClient, *, timeout: float = 0.1):
    FakeSocket.instances = []
    model = FakeModel()
    broker = FyersBroker(
        client_id="XB12345-100", access_token="tok",
        log_dir="/tmp/autotrade-test-logs", model=model,
        async_orders=True, async_order_timeout=timeout, async_http_client=http,
        data_socket_factory=FakeSocket, order_socket_factory=FakeSocket,
    )
    return broker, model


async def wait_for_async_action(broker: FyersBroker, fyers_id: str) -> None:
    for _ in range(100):
        if fyers_id in broker._async_order_waiters:
            return
        await asyncio.sleep(0.001)
    raise AssertionError(f"FYERS async waiter {fyers_id!r} was not registered")


def test_requires_credentials():
    with pytest.raises(MissingCredentials):
        FyersBroker(client_id="", access_token="", model=FakeModel())


def test_create_broker_enables_native_async_orders_by_default(monkeypatch, tmp_path):
    captured = {}

    def fake_broker(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("app.brokers.fyers.FyersBroker", fake_broker)
    value = Settings(_env_file=None, fyers_log_dir=str(tmp_path))
    create_broker(
        value, "fyers", {"client_id": "XB12345-100"}, {},
        access_token="tok", account_id=7,
    )

    assert value.fyers_async_orders is True
    assert captured["async_orders"] is True
    assert captured["async_order_timeout"] == 2.0


def test_existing_positional_socket_injection_signature_is_preserved(tmp_path):
    model = FakeModel()
    broker = FyersBroker(
        "XB12345-100", "tok", "INTRADAY", str(tmp_path), model,
        FakeSocket, FakeSocket, 0.25,
    )

    assert broker._model is model
    assert broker._data_socket_factory is FakeSocket
    assert broker._order_socket_factory is FakeSocket
    assert broker._watchdog_interval == 0.25
    assert broker._async_orders is False


def test_production_broker_builds_an_independent_action_model(monkeypatch, tmp_path):
    created = []

    def make_model(**kwargs):
        model = FakeModel()
        created.append((model, kwargs))
        return model

    monkeypatch.setattr("app.brokers.fyers.fyersModel.FyersModel", make_model)
    broker = FyersBroker(
        client_id="XB12345-100", access_token="tok", log_dir=str(tmp_path),
        data_socket_factory=FakeSocket, order_socket_factory=FakeSocket,
    )

    assert len(created) == 2
    assert broker._model is created[0][0]
    assert broker._action_model is created[1][0]
    assert broker._action_model is not broker._model
    assert created[0][1] == created[1][1]


def test_injected_action_model_handles_modify_and_cancel():
    async def run():
        FakeSocket.instances = []
        model, actions = FakeModel(), FakeModel()
        broker = FyersBroker(
            client_id="XB12345-100", access_token="tok",
            log_dir="/tmp/autotrade-test-logs", model=model, action_model=actions,
            data_socket_factory=FakeSocket, order_socket_factory=FakeSocket,
        )

        await broker.modify_order("2410250001", 801.0)
        await broker.cancel_order("2410250001")

        assert model.modified == [] and model.cancelled == []
        assert actions.modified == [
            {"id": "2410250001", "type": 1, "limitPrice": 801.0},
        ]
        assert actions.cancelled == [{"id": "2410250001"}]

    asyncio.run(run())


def test_option_chain_returns_live_greeks_for_requested_expiry():
    async def run():
        broker, model = make_broker()
        rows = await broker.get_option_greeks("NSE:NIFTY50-INDEX", date(2026, 11, 17))
        # The expiry lookup is cached, so a second selection only spends one data request.
        again = await broker.get_option_greeks("NSE:NIFTY50-INDEX", date(2026, 11, 17))
        return rows, again, model.optionchain_requests

    rows, again, requests = asyncio.run(run())
    assert rows == again and len(rows) == 1
    assert (rows[0].symbol, rows[0].delta, rows[0].theta, rows[0].iv) == (
        "NSE:NIFTY26N1724900CE", 0.847, -15.9, 18.17,
    )
    assert [request["greeks"] for request in requests] == ["1", "1", "1"]
    assert requests[1]["strikecount"] == 50


def test_parallel_expiries_share_discovery_and_permit_each_physical_request():
    async def run():
        broker, model = make_broker()
        permits = 0

        async def permit():
            nonlocal permits
            permits += 1

        expiries = (date(2026, 11, 17), date(2026, 11, 24))
        await asyncio.gather(*(
            broker.get_option_greeks(
                "NSE:NIFTY50-INDEX", expiry, request_permit=permit,
            )
            for expiry in expiries
        ))
        first_refresh = permits, list(model.optionchain_requests)
        await asyncio.gather(*(
            broker.get_option_greeks(
                "NSE:NIFTY50-INDEX", expiry, request_permit=permit,
            )
            for expiry in expiries
        ))
        return first_refresh, permits, model.optionchain_requests

    (first_permits, first_requests), total_permits, requests = asyncio.run(run())
    # One shared discovery plus one data request per expiry; later refreshes need data only.
    assert first_permits == len(first_requests) == 3
    assert sum(not request["timestamp"] for request in first_requests) == 1
    assert total_permits == len(requests) == 5


def test_option_greeks_parser_ignores_underlying_and_invalid_rows():
    rows = parse_option_greeks({"s": "ok", "data": {"optionsChain": [
        {"symbol": "NSE:NIFTY50-INDEX", "option_type": "", "strike_price": -1},
        {"symbol": "NSE:NIFTY26N1725800PE", "option_type": "PE", "strike_price": 25800,
         "delta": -0.86, "theta": -12.5, "iv": 17.2},
    ]}}, date(2026, 11, 17))
    assert len(rows) == 1 and rows[0].kind == "PE" and rows[0].delta == -0.86


def test_place_order_maps_payload_and_tracks_socket_updates():
    async def run():
        broker, model = make_broker()
        updates = []

        async def on_update(order):
            updates.append(order)

        broker.on_order_update(on_update)
        await broker.start()
        data_sock, order_sock = FakeSocket.instances
        assert data_sock.kwargs["access_token"] == "XB12345-100:tok"
        assert order_sock.subscribed == [{"data_type": "OnOrders"}]
        assert order_sock.order_mapper["report_type"] == "reportType"

        order = await broker.place_order(PlaceOrder(
            action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
            order_type=OrderType.LIMIT, limit_price=800.0,
        ))
        assert order.id == "2410250001" and order.status == OrderStatus.OPEN
        sent = model.placed[0]
        assert (sent["type"], sent["side"], sent["qty"], sent["limitPrice"]) == (1, 1, 10, 800.0)
        assert sent["productType"] == "INTRADAY"

        fill = {"s": "ok", "orders": {
            "id": "2410250001", "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
            "status": 2, "limitPrice": 800.0, "tradedPrice": 799.9, "message": "TRADE CONFIRMED",
        }}
        order_sock.push("on_orders", fill)
        order_sock.push("on_orders", fill)  # duplicate message must not re-broadcast
        await asyncio.sleep(0.05)

        assert [u.status for u in updates] == [OrderStatus.OPEN, OrderStatus.FILLED]
        assert updates[-1].filled_price == 799.9

        await broker.stop()
        assert data_sock.closed and order_sock.closed

    asyncio.run(run())


@pytest.mark.parametrize("tag_in_socket", [True, False])
def test_native_async_place_waits_for_matching_socket_outcome(tag_in_socket):
    async def run():
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"s": "ok", "id_fyers": "queue-place"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, model = make_async_broker(http)
            seen_tags = []

            async def record(order):
                seen_tags.append(order.client_order_id)

            broker.on_order_update(record)
            await broker.start()
            order_sock = FakeSocket.instances[1]
            placing = asyncio.create_task(broker.place_order(PlaceOrder(
                action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
                order_type=OrderType.LIMIT, limit_price=800.0, client_order_id="asyncplace",
            )))
            await wait_for_async_action(broker, "queue-place")
            assert not placing.done()  # HTTP 200 is only a queue acknowledgement.
            order_sock.push("on_orders", {"s": "ok", "orders": {
                "id": "2410250001", "id_fyers": "queue-place",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 6, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "1:asyncplace" if tag_in_socket else None, "message": "",
            }})
            order = await asyncio.wait_for(placing, timeout=0.2)

            assert (order.id, order.status, order.fyers_id) == (
                "2410250001", OrderStatus.OPEN, "queue-place",
            )
            assert order.client_order_id == "asyncplace"
            assert seen_tags == (["asyncplace"] if tag_in_socket else [None, "asyncplace"])
            assert order.broker_response_ns is not None
            assert order.broker_response_ns <= order.broker_update_ns
            assert model.placed == []
            assert [(request.method, request.url.path) for request in requests] == [
                ("POST", "/api/v3/orders/async"),
            ]
            assert json.loads(requests[0].content)["orderTag"] == "asyncplace"
            await broker.stop()
            assert not http.is_closed  # injected clients remain owned by their caller

    asyncio.run(run())


def test_fyers_reconnect_rejects_two_queued_sends_without_marking_either_unknown():
    async def run():
        queued, release = asyncio.Event(), asyncio.Event()
        preparing, persisted, dispatched, requests = [], [], [], []
        waiting = 0

        async def acquire(priority=False):
            nonlocal waiting
            waiting += 1
            if waiting == 2:
                queued.set()
            await release.wait()

        async def handler(request):
            payload = json.loads(request.content)
            requests.append(payload)
            if len(requests) > 1:
                raise httpx.ReadTimeout("HTTP acknowledgement lost after request was sent", request=request)
            await new._apply_order_update({
                "id": "new-order", "id_fyers": "new-action", "symbol": payload["symbol"],
                "qty": payload["qty"], "side": payload["side"], "type": payload["type"],
                "status": 6, "orderTag": payload["orderTag"], "limitPrice": payload["limitPrice"],
            })
            return httpx.Response(200, json={"s": "ok", "id_fyers": "new-action"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            old, _ = make_async_broker(http)
            new, _ = make_async_broker(http)
            brokers = iter((old, new))

            async def factory():
                return next(brokers)

            service = BrokerService(Settings(_env_file=None, resync_interval=0), factory, "fyers")
            service._orders_limit.acquire = acquire
            entry = PlaceOrder(action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
                               order_type=OrderType.LIMIT, limit_price=800)
            stop = PlaceOrder(action="place_order", symbol="NSE:SBIN-EQ", side=Side.SELL, quantity=10,
                              order_type=OrderType.SL, limit_price=790, trigger_price=795)
            await service.start(resync=False)
            try:
                def prepare(request):
                    preparing.append(request)

                    async def persist():
                        persisted.append(request.client_order_id)

                    return persist()

                async def place(request):
                    return await service.place_order(request, priority=request.side == Side.SELL,
                                                     dispatch_first=True, on_prepared=prepare,
                                                     on_dispatch=dispatched.append)

                pending = [asyncio.create_task(place(request)) for request in (entry, stop)]
                await asyncio.wait_for(queued.wait(), timeout=1)
                await service.stop()
                await service.start(resync=False)
                release.set()
                outcomes = await asyncio.gather(*pending, return_exceptions=True)
                assert all(isinstance(error, BrokerNotConnected) for error in outcomes)
                assert len(preparing) == 2 and len({req.client_order_id for req in preparing}) == 2
                assert not service._unknown_outcome and not persisted and not dispatched and not requests

                assert (await place(entry)).id == "new-order"
                assert len(requests) == len(dispatched) == 1
                assert requests[0]["orderTag"] == preparing[-1].client_order_id
                assert persisted == [preparing[-1].client_order_id]
                assert service.broker is new and not service._unknown_outcome

                with pytest.raises(ConnectionError, match="acknowledgement lost"):
                    await place(stop)
                assert len(requests) == len(dispatched) == 2
                assert service._unknown_outcome == {requests[1]["orderTag"]}
                assert persisted[-1] == requests[1]["orderTag"]
            finally:
                release.set()
                await service.stop()

    asyncio.run(run())


@pytest.mark.parametrize("matching", [True, False])
def test_native_async_placement_fallback_requires_exact_tag_and_order_shape(matching):
    async def run():
        async def handler(request):
            if request.method == "POST":
                return httpx.Response(200, json={"s": "ok", "id_fyers": "queued"})
            return httpx.Response(200, json={"s": "ok", "orderBook": [{
                "id": "orderbook-id", "orderTag": "1:placetag", "symbol": "NSE:SBIN-EQ",
                "status": 2, "qty": 10 if matching else 9, "type": 1, "side": 1,
                "limitPrice": 800, "filledQty": 10 if matching else 9, "tradedPrice": 800,
            }]})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http, timeout=0.02)
            request = PlaceOrder(action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
                                 order_type=OrderType.LIMIT, limit_price=800, client_order_id="placetag")
            if matching:
                order = await broker.place_order(request)
                assert (order.id, order.status, order.client_order_id) == (
                    "orderbook-id", OrderStatus.FILLED, "placetag",
                )
            else:
                with pytest.raises(ConnectionError, match="outcome unavailable"):
                    await broker.place_order(request)

    asyncio.run(run())


def test_native_async_fast_cancel_returns_while_other_order_ledger_is_pending():
    async def run():
        async def handler(request):
            assert request.method == "DELETE"
            return httpx.Response(200, json={"s": "ok", "id_fyers": "cancel-action"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            release_ledger = asyncio.Event()
            immediate, persisted = [], []

            async def track(order):
                immediate.append(order.id)

            async def persist(order):
                await release_ledger.wait()
                persisted.append(order.id)

            broker.on_order_update(immediate_order_listener(track))
            broker.on_order_update(persist)
            await broker._record(Order(id="peer", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1,
                                       order_type=OrderType.MARKET),
                                 wait_for_deferred=False)
            cancelling = asyncio.create_task(broker.cancel_order("own", wait_for_order_record=False))
            try:
                await wait_for_async_action(broker, "cancel-action")
                await broker._apply_order_update({
                    "id": "own", "id_fyers": "cancel-action", "symbol": "NSE:SBIN-EQ",
                    "qty": 10, "type": 1, "side": 2, "status": 1, "limitPrice": 800,
                })
                assert (await asyncio.wait_for(cancelling, 0.25)).status == OrderStatus.CANCELLED
                assert immediate == ["peer", "own"] and persisted == []
            finally:
                release_ledger.set()
                await broker._drain_order_updates()
            assert persisted == ["peer", "own"]

    asyncio.run(run())


def test_fyers_retry_after_holds_shared_transaction_capacity():
    async def run():
        now = 0.0

        async def advance(seconds):
            nonlocal now
            now += seconds

        limiter = RateLimiter(rate=8, clock=lambda: now, sleep=advance)

        async def handler(request):
            assert request.method == "GET"
            return httpx.Response(429, json={"message": "limited"}, headers={"X-Retry-After-Ms": "3500"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            broker.bind_account_api_limiter(limiter)
            with pytest.raises(OrderError, match="limited"):
                await broker.get_orders()
            assert limiter.snapshot()["acquisitions"] == 1
            await limiter.acquire(priority=True)
            assert now == 3.5

    asyncio.run(run())


def test_fyers_order_reconnect_recovery_does_not_block_live_data_or_orders():
    async def run():
        broker, _ = make_broker()
        started, release = asyncio.Event(), asyncio.Event()
        ticks, updates = [], []

        async def resync():
            started.set()
            await release.wait()

        async def tick(symbol, price):
            ticks.append(price)

        async def order(update):
            updates.append(update.id)

        broker.on_reconnect(resync)
        broker.on_tick(tick)
        broker.on_order_update(immediate_order_listener(order))
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_socket, order_socket = FakeSocket.instances
        try:
            order_socket.kwargs["on_connect"]()
            await asyncio.wait_for(started.wait(), 0.25)
            data_socket.push("on_message", {"symbol": "NSE:SBIN-EQ", "ltp": 800})
            order_socket.push("on_orders", {"s": "ok", "orders": {
                "id": "one", "symbol": "NSE:SBIN-EQ", "qty": 1, "side": 1, "type": 2, "status": 2,
                "filledQty": 1, "tradedPrice": 800,
            }})
            await drain_socket_events(broker, timeout=0.25)
            assert ticks == [800] and updates == ["one"]
            assert not broker._order_resync_task.done()
        finally:
            release.set()
            await broker.stop()

    asyncio.run(run())


def test_fyers_start_still_reconciles_when_a_watched_subscription_fails():
    async def run():
        methods = []

        async def handler(request):
            methods.append(request.method)
            return httpx.Response(200, json={"s": "ok", "orderBook": []})

        def failed_subscription_socket(**kwargs):
            socket = FakeSocket(**kwargs)
            socket.subscribe = lambda **_: kwargs["on_error"]({"message": "Conversion unavailable"})
            return socket

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            broker._data_socket_factory = failed_subscription_socket

            async def factory():
                return broker

            service = BrokerService(Settings(_env_file=None), factory, "fyers")
            service.add_watcher(lambda: {"NSE:NIFTY50-INDEX"})
            try:
                await service.start()
                assert service.connected and methods == ["GET"]
                assert service._resync_task is not None and not service._resync_task.done()
            finally:
                await service.stop()

    asyncio.run(run())


@pytest.mark.parametrize("fill_fields", [{}, {"filledQty": 0}])
def test_fyers_terminal_fill_without_filled_quantity_can_advance_a_partial(fill_fields):
    async def run():
        broker, model = make_broker()
        seen = []

        async def remember(order):
            seen.append((order.status, order.filled_quantity))

        original = {"id": "partial", "symbol": "NSE:SBIN-EQ", "side": 1, "type": 1, "qty": 10}
        terminal = original | {"status": 2, "tradedPrice": 800} | fill_fields
        model.orderbook = lambda: {"s": "ok", "orderBook": [terminal]}
        broker.on_order_update(immediate_order_listener(remember))
        await broker._apply_order_update(original | {"status": 6, "filledQty": 4, "tradedPrice": 799})
        await broker._apply_order_update(terminal)

        assert seen == [(OrderStatus.OPEN, 4), (OrderStatus.FILLED, 10)]
        snapshot, = await broker.get_orders()
        assert snapshot.status == OrderStatus.FILLED and snapshot.filled_quantity == 10

    asyncio.run(run())


def test_urgent_fyers_resync_preempts_an_ordinary_read_waiting_for_capacity():
    async def run():
        parked, released = asyncio.Event(), asyncio.Event()
        attempted, physical = [], []

        async def handler(request):
            physical.append(request.method)
            return httpx.Response(200, json={"s": "ok", "orderBook": []})

        async def acquire(*, priority=False):
            attempted.append(priority)
            if not priority:
                parked.set()
                try:
                    await asyncio.Future()
                finally:
                    released.set()

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)

            async def factory():
                return broker

            service = BrokerService(Settings(_env_file=None), factory, "fyers")
            service._orders_limit.acquire = acquire
            await service.start(resync=False)
            ordinary = asyncio.create_task(service.resync())
            queued = None
            try:
                await asyncio.wait_for(parked.wait(), 0.25)
                queued = asyncio.create_task(service.resync())
                await asyncio.sleep(0)
                assert await asyncio.wait_for(service.resync(recovery_priority=True), 0.25) == 0
                assert released.is_set() and await ordinary == await queued == 0
                assert attempted == [False, True] and physical == ["GET"]
            finally:
                reads = [task for task in (ordinary, queued) if task is not None]
                for task in reads:
                    task.cancel()
                await asyncio.gather(*reads, return_exceptions=True)
                await service.stop()

    asyncio.run(run())


@pytest.mark.parametrize(("transport_error", "ambiguous"), [(httpx.PoolTimeout, False), (httpx.ReadTimeout, True)])
def test_fyers_only_retains_unknown_submission_for_ambiguous_transport_error(transport_error, ambiguous):
    async def run():
        async def handler(request):
            raise transport_error("SDK timeout", request=request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)

            async def factory():
                return broker

            service = BrokerService(Settings(_env_file=None), factory, "fyers")
            prepared = []
            await service.start(resync=False)
            try:
                request = PlaceOrder(action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1)
                with pytest.raises(ConnectionError if ambiguous else OrderError, match="SDK timeout"):
                    await service.place_order(request, on_prepared=prepared.append)
                assert (prepared[0].client_order_id in service._unknown_outcome) == ambiguous
            finally:
                await service.stop()

    asyncio.run(run())


def test_fyers_cancel_fallback_reads_the_orderbook_from_protective_capacity():
    async def run():
        reads = []
        limiter = RateLimiter(8, priority_borrow=1, rolling_limits=((1.0, 10, 1),))

        async def handler(request):
            if request.method == "DELETE":
                return httpx.Response(200, json={"s": "ok", "id_fyers": "cancel-waiting"})
            reads.append(request.method)
            return httpx.Response(200, json={"s": "ok", "orderBook": [
                {"id": "exact", "status": 1, "symbol": "NSE:SBIN-EQ", "qty": 1, "side": 1, "type": 2},
            ]})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http, timeout=0.025)
            broker.bind_account_api_limiter(limiter)
            for _ in range(9):
                await limiter.acquire()
            assert (await broker.cancel_order("exact")).status == OrderStatus.CANCELLED
            assert reads == ["GET"] and limiter.snapshot()["priority_acquisitions"] == 1

    asyncio.run(run())


def test_fyers_market_data_pricing_uses_its_separate_reserved_budget():
    async def run():
        broker, model = make_broker()
        data_priorities = []
        orders = RateLimiter(8)
        data = RateLimiter(5)

        async def acquire_data(*, priority=False):
            data_priorities.append(priority)

        data.acquire = acquire_data
        broker.bind_account_api_limiter(orders, data_limiter=data)
        model.quotes = lambda _: {"s": "ok", "d": [
            {"n": "NSE:SBIN-EQ", "s": "ok", "v": {"lp": 800, "open_price": 799, "volume": 10}},
        ]}
        assert (await broker.get_depth("NSE:SBIN-EQ")).bid == 799.5
        assert await broker.get_quotes(["NSE:SBIN-EQ"]) == {"NSE:SBIN-EQ": 800}
        assert await broker.get_session_opens(["NSE:SBIN-EQ"]) == {"NSE:SBIN-EQ": 799}
        assert data_priorities == [True, True, False]
        assert orders.snapshot()["acquisitions"] == 0

    asyncio.run(run())


def test_fyers_symbol_conversion_http_calls_have_timeouts():
    from app.brokers.fyers import _BoundedSymbolRequests

    calls = []

    class SDKRequests:
        def get(self, url, *, timeout):
            calls.append(("GET", url, timeout))

        def post(self, url, *, timeout):
            calls.append(("POST", url, timeout))

    bounded = _BoundedSymbolRequests(SDKRequests())
    bounded.get("index-map", timeout=10)
    bounded.post("symbol-token")
    assert calls == [("GET", "index-map", 3), ("POST", "symbol-token", 3)]


def test_native_async_socket_before_http_race_preserves_ack_on_canonical_order():
    async def run():
        async def handler(request):
            return httpx.Response(200, json={"s": "ok", "id_fyers": "socket-first"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            await broker._apply_order_update({
                "id": "2410250001", "id_fyers": "socket-first",
                "symbol": "NSE:SBIN-EQ", "qty": 1, "type": 2, "side": 1,
                "status": 2, "filledQty": 1, "tradedPrice": 800.0,
                "orderTag": "socketfirst", "message": "",
            })
            assert broker._orders["2410250001"].broker_response_ns is None

            order = await broker.place_order(PlaceOrder(
                action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1,
                client_order_id="socketfirst",
            ))

            canonical = broker._orders["2410250001"]
            assert order.broker_response_ns is not None
            assert canonical.broker_response_ns == order.broker_response_ns
            assert canonical.broker_response_at == order.broker_response_at

    asyncio.run(run())


def test_native_async_modify_accepts_price_only_socket_update():
    async def run():
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"s": "ok", "id_fyers": "queue-modify"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, model = make_async_broker(http)
            await broker._record(Order(
                id="2410250001", client_order_id="modifytag", symbol="NSE:SBIN-EQ",
                side=Side.BUY, quantity=10, order_type=OrderType.LIMIT,
                limit_price=800.0, status=OrderStatus.OPEN,
            ))
            updates = []

            async def listener(order):
                updates.append(order)

            broker.on_order_update(listener)
            await broker.start()
            moving = asyncio.create_task(broker.modify_order("2410250001", 801.0))
            await wait_for_async_action(broker, "queue-modify")
            FakeSocket.instances[1].push("on_orders", {"s": "ok", "orders": {
                "id": "2410250001", "id_fyers": "queue-modify",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 6, "filledQty": 0, "limitPrice": 801.0,
                "tradedPrice": 0, "orderTag": "1:modifytag", "message": "",
            }})
            order = await asyncio.wait_for(moving, timeout=0.2)

            assert order.limit_price == 801.0 and order.client_order_id == "modifytag"
            assert [item.limit_price for item in updates] == [801.0]
            assert model.modified == []
            assert requests[0].method == "PATCH"
            assert json.loads(requests[0].content) == {
                "id": "2410250001", "type": 1, "limitPrice": 801.0,
            }
            await broker.stop()

    asyncio.run(run())


def test_native_async_action_id_replaces_prior_id_on_metadata_only_update():
    async def run():
        async def handler(request):
            return httpx.Response(200, json={
                "s": "ok", "id_fyers": "queue-same-price-modify",
            })

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            await broker._record(Order(
                id="2410250001", fyers_id="queue-place", symbol="NSE:SBIN-EQ",
                side=Side.BUY, quantity=10, order_type=OrderType.LIMIT,
                limit_price=800.0, status=OrderStatus.OPEN,
                broker_response_ns=1,
            ))
            prior_update_ns = broker._orders["2410250001"].broker_update_ns
            await broker.start()
            moving = asyncio.create_task(broker.modify_order("2410250001", 800.0))
            await wait_for_async_action(broker, "queue-same-price-modify")
            FakeSocket.instances[1].push("on_orders", {"s": "ok", "orders": {
                "id": "2410250001", "id_fyers": "queue-same-price-modify",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 6, "filledQty": 0, "limitPrice": 800.0, "tradedPrice": 0,
            }})
            order = await asyncio.wait_for(moving, timeout=0.2)

            canonical = broker._orders["2410250001"]
            assert order.fyers_id == canonical.fyers_id == "queue-same-price-modify"
            assert order.broker_response_ns != 1
            assert canonical.broker_response_ns == order.broker_response_ns
            assert order.broker_update_ns > prior_update_ns
            await broker.stop()

    asyncio.run(run())


@pytest.mark.parametrize("terminal_action_id", [True, False])
def test_native_async_cancel_waits_for_terminal_socket_outcome(terminal_action_id):
    async def run():
        requests = []

        async def handler(request):
            requests.append(request)
            return httpx.Response(200, json={"s": "ok", "id_fyers": "queue-cancel"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, model = make_async_broker(http, timeout=1.0)
            await broker.start()
            order_sock = FakeSocket.instances[1]
            cancelling = asyncio.create_task(broker.cancel_order("2410250001"))
            await wait_for_async_action(broker, "queue-cancel")
            base = {
                "id": "2410250001", "id_fyers": "queue-cancel",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "filledQty": 0, "limitPrice": 800.0, "tradedPrice": 0,
                "orderTag": "canceltag", "message": "",
            }
            order_sock.push("on_orders", {"s": "ok", "orders": base | {"status": 6}})
            await asyncio.sleep(0.005)
            assert not cancelling.done()  # an OPEN update does not prove cancellation
            terminal = base | {"status": 1}
            if not terminal_action_id:
                del terminal["id_fyers"]
            order_sock.push("on_orders", {"s": "ok", "orders": terminal})
            order = await asyncio.wait_for(cancelling, timeout=0.2)

            assert order.status == OrderStatus.CANCELLED
            assert order.fyers_id == "queue-cancel"
            assert order.client_order_id == "canceltag"
            assert model.cancelled == []
            assert len(requests) == 1
            assert requests[0].method == "DELETE"
            assert json.loads(requests[0].content) == {"id": "2410250001"}
            await broker.stop()

    asyncio.run(run())


@pytest.mark.parametrize("lost_ack", [True, False])
@pytest.mark.parametrize(("status", "expected"), [(1, OrderStatus.CANCELLED), (2, OrderStatus.FILLED), (5, None)])
def test_native_async_cancel_uses_exact_terminal_orderbook_state_without_resending(lost_ack, status, expected):
    async def run():
        methods = []
        original = {"id": "own", "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1,
                    "side": 1, "limitPrice": 800, "orderTag": "owntag"}

        async def handler(request):
            methods.append(request.method)
            if request.method == "DELETE":
                if lost_ack:
                    raise httpx.ReadTimeout("queue acknowledgement lost", request=request)
                return httpx.Response(200, json={"s": "ok", "id_fyers": "queued"})
            return httpx.Response(200, json={"s": "ok", "orderBook": [
                original | {"id": "peer", "status": 1},
                original | {"status": status, "filledQty": 10 if status == 2 else 0},
            ]})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http, timeout=0.02)
            await broker._apply_order_update(original | {"status": 6, "id_fyers": "placed"})
            if expected is None:
                with pytest.raises(ConnectionError, match="outcome.*unavailable"):
                    await broker.cancel_order("own")
                assert broker._orders["own"].status == OrderStatus.OPEN
            else:
                order = await broker.cancel_order("own")
                assert (order.id, order.status, order.fyers_id) == ("own", expected, "placed")
                assert broker._orders["own"].status == expected
            assert methods == ["DELETE", "GET"]

    asyncio.run(run())


@pytest.mark.parametrize("already_filled", [True, False])
def test_native_async_cancel_already_completed_refusal_requires_exact_terminal_proof(already_filled):
    async def run():
        methods = []
        original = {"id": "own", "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1,
                    "side": 1, "limitPrice": 800, "orderTag": "owntag"}

        async def handler(request):
            methods.append(request.method)
            if request.method == "DELETE":
                return httpx.Response(400, json={"s": "error", "message": "Order already completed"})
            return httpx.Response(200, json={"s": "ok", "orderBook": [
                original | {"id": "peer", "status": 2, "filledQty": 10, "tradedPrice": 800},
                original | {"status": 2, "filledQty": 10, "tradedPrice": 800}
                if already_filled else original | {"status": 6, "filledQty": 0},
            ]})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            if already_filled:
                order = await broker.cancel_order("own")
                assert (order.id, order.status, order.filled_quantity) == ("own", OrderStatus.FILLED, 10)
            else:
                with pytest.raises(OrderError, match="already completed"):
                    await broker.cancel_order("own")
                assert "own" not in broker._orders
            assert methods == ["DELETE", "GET"]

    asyncio.run(run())


def test_native_async_modify_and_cancel_rejections_preserve_working_order():
    async def run():
        action_ids = {"PATCH": "reject-modify", "DELETE": "reject-cancel"}

        async def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json={"s": "ok", "orderBook": [{
                    "id": "2410250001", "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                    "status": 6, "limitPrice": 800.0,
                }]})
            return httpx.Response(200, json={
                "s": "ok", "id_fyers": action_ids[request.method],
            })

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            await broker._record(Order(
                id="2410250001", fyers_id="queue-place", client_order_id="workingtag",
                symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
                order_type=OrderType.LIMIT, limit_price=800.0, status=OrderStatus.OPEN,
            ))
            updates = []

            async def listener(order):
                updates.append(order)

            broker.on_order_update(listener)
            await broker.start()
            order_sock = FakeSocket.instances[1]

            for action_id, action in (
                ("reject-modify", broker.modify_order("2410250001", 801.0)),
                ("reject-cancel", broker.cancel_order("2410250001")),
            ):
                task = asyncio.create_task(action)
                await wait_for_async_action(broker, action_id)
                order_sock.push("on_orders", {"s": "ok", "orders": {
                    "id": "2410250001", "id_fyers": action_id,
                    "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                    "status": 5, "filledQty": 0, "limitPrice": 800.0,
                    "tradedPrice": 0, "orderTag": "workingtag",
                    "message": f"{action_id} rejected",
                }})
                with pytest.raises(OrderError, match="rejected"):
                    await asyncio.wait_for(task, timeout=0.2)

                canonical = broker._orders["2410250001"]
                assert canonical.status == OrderStatus.OPEN
                assert canonical.limit_price == 800.0
                assert canonical.fyers_id == "queue-place"

            # Rejected actions are returned to their callers, never emitted as terminal state
            # changes for the still-working exchange order.
            assert updates == []
            await broker.stop()

    asyncio.run(run())


@pytest.mark.parametrize("action", ["modify", "cancel"])
def test_native_async_late_action_rejection_after_lost_queue_ack_preserves_working_order(action):
    async def run():
        async def handler(request):
            raise httpx.ReadTimeout("queue acknowledgement lost", request=request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            await broker._record(Order(
                id="2410250001", fyers_id="queue-place", client_order_id="workingtag",
                symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
                order_type=OrderType.LIMIT, limit_price=800.0, status=OrderStatus.OPEN,
            ))

            with pytest.raises(ConnectionError, match="did not respond"):
                if action == "modify":
                    await broker.modify_order("2410250001", 801.0)
                else:
                    await broker.cancel_order("2410250001")
            assert not broker._async_existing_action_targets

            # The queue response carrying this id_fyers never reached us. Its distinct action id
            # still proves that status=5 rejects PATCH/DELETE, not the original working order.
            await broker._apply_order_update({
                "id": "2410250001", "id_fyers": f"late-reject-{action}",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 5, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "workingtag",
                "message": f"{action} rejected",
            })

            canonical = broker._orders["2410250001"]
            assert canonical.status == OrderStatus.OPEN
            assert canonical.limit_price == 800.0
            assert canonical.fyers_id == "queue-place"

    asyncio.run(run())


@pytest.mark.parametrize("action", ["modify", "cancel"])
def test_native_async_restart_lost_action_ack_does_not_poison_empty_canonical_cache(action):
    async def run():
        async def handler(request):
            raise httpx.ReadTimeout("queue acknowledgement lost", request=request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            # The first process sends PATCH/DELETE but dies with only an uncertain local marker.
            assert not broker._orders
            with pytest.raises(ConnectionError, match="did not respond"):
                if action == "modify":
                    await broker.modify_order("2410250001", 801.0)
                else:
                    await broker.cancel_order("2410250001")
            assert "2410250001" in broker._async_uncertain_existing_action_targets

            # A genuinely new broker object has none of process one's canonical/action caches.
            restarted, _ = make_async_broker(http)
            updates = []

            async def listener(order):
                updates.append(order)

            restarted.on_order_update(listener)
            assert not restarted._orders
            assert not restarted._async_uncertain_existing_action_targets

            await restarted._apply_order_update({
                "id": "2410250001", "id_fyers": f"late-restart-reject-{action}",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 5, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "workingtag",
                "productType": "INTRADAY", "message": f"{action} rejected",
                "reportType": f"{action.title()} Rej",
            })
            assert not restarted._orders
            assert updates == []

            # A later authoritative orderbook/socket OPEN must still become canonical; it cannot
            # be rejected as a terminal-to-open regression by the lost action's status=5 event.
            await restarted._apply_order_update({
                "id": "2410250001", "id_fyers": "queue-place",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 6, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "workingtag",
                "productType": "INTRADAY", "message": "",
            })
            await restarted._drain_order_updates()
            assert restarted._orders["2410250001"].status == OrderStatus.OPEN
            assert updates[-1].status == OrderStatus.OPEN

    asyncio.run(run())


def test_native_async_explicit_new_rejection_overrides_stale_uncertain_action_target():
    async def run():
        async def handler(request):
            raise AssertionError("no HTTP call expected")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            await broker._record(Order(
                id="2410250001", fyers_id="queue-place", symbol="NSE:SBIN-EQ",
                side=Side.BUY, quantity=10, order_type=OrderType.LIMIT,
                limit_price=800.0, status=OrderStatus.OPEN,
            ))
            broker._remember_uncertain_existing_action_target("2410250001")

            await broker._apply_order_update({
                "id": "2410250001", "id_fyers": "queue-place",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 5, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "workingtag",
                "productType": "INTRADAY", "message": "new order rejected",
                "reportType": "New Rej",
            })

            assert broker._orders["2410250001"].status == OrderStatus.REJECTED
            assert "2410250001" not in broker._async_uncertain_existing_action_targets

    asyncio.run(run())


def test_native_async_restart_missing_report_fails_closed_without_blocking_bbo_pump():
    async def run():
        requests = []

        async def handler(request):
            requests.append(request)
            raise AssertionError("socket rejection handling must not perform inline REST")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            # Both process-local action state and raw reportType are absent after restart. The
            # orderbook repeats the same action id, which is not independent New-Rej evidence.
            await broker._apply_order_update({
                "id": "2410250001", "id_fyers": "lost-modify-action",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 5, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "workingtag",
                "productType": "INTRADAY", "message": "modify rejected",
            })

            assert not broker._orders
            assert "lost-modify-action" in broker._async_existing_action_ids
            assert requests == []

    asyncio.run(run())


def test_native_async_missing_report_rejection_does_not_poison_working_canonical():
    async def run():
        async def handler(request):
            raise AssertionError("ambiguous socket rejection must not perform inline REST")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http)
            await broker._record(Order(
                id="2410250001", fyers_id="same-unknown-action",
                symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
                order_type=OrderType.LIMIT, limit_price=800.0, status=OrderStatus.OPEN,
            ))

            await broker._apply_order_update({
                "id": "2410250001", "id_fyers": "same-unknown-action",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 5, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "workingtag",
                "productType": "INTRADAY", "message": "unclassified rejection",
            })

            assert broker._orders["2410250001"].status == OrderStatus.OPEN
            assert "same-unknown-action" in broker._async_existing_action_ids

    asyncio.run(run())


def test_native_async_timeout_reconciles_exact_id_through_reused_orderbook_client():
    async def run():
        requests = []

        async def handler(request):
            requests.append(request)
            if request.method == "POST":
                return httpx.Response(200, json={"s": "ok", "id_fyers": "queue-fallback"})
            assert request.method == "GET" and request.url.path == "/api/v3/orders"
            return httpx.Response(200, json={"s": "ok", "orderBook": [{
                "id": "2410250001", "id_fyers": "queue-fallback",
                "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": 6, "filledQty": 0, "limitPrice": 800.0,
                "tradedPrice": 0, "orderTag": "1:fallbacktag", "message": "",
            }]})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, model = make_async_broker(http, timeout=0.01)
            model.orderbook = lambda: (_ for _ in ()).throw(
                AssertionError("native async get_orders must not use the sync SDK"),
            )
            order = await broker.place_order(PlaceOrder(
                action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
                order_type=OrderType.LIMIT, limit_price=800.0,
            ))

            assert order.fyers_id == "queue-fallback"
            assert order.client_order_id == "fallbacktag"
            assert [(request.method, request.url.path) for request in requests] == [
                ("POST", "/api/v3/orders/async"),
                ("GET", "/api/v3/orders"),
            ]

    asyncio.run(run())


def test_native_async_timeout_keeps_socket_outcome_that_arrives_during_failed_fallback():
    async def run():
        broker = None

        async def handler(request):
            if request.method == "POST":
                return httpx.Response(200, json={
                    "s": "ok", "id_fyers": "socket-during-failed-get",
                })
            assert broker is not None
            await broker._apply_order_update({
                "id": "2410250001", "id_fyers": "socket-during-failed-get",
                "symbol": "NSE:SBIN-EQ", "qty": 1, "type": 2, "side": 1,
                "status": 2, "filledQty": 1, "tradedPrice": 800.0,
                "orderTag": "timeoutedge", "message": "",
            })
            raise httpx.ReadTimeout("orderbook fallback failed", request=request)

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http, timeout=0.01)
            order = await broker.place_order(PlaceOrder(
                action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1,
                client_order_id="timeoutedge",
            ))

            assert order.status == OrderStatus.FILLED
            assert order.fyers_id == "socket-during-failed-get"
            assert order.client_order_id == "timeoutedge"

    asyncio.run(run())


def test_native_async_http_ack_without_socket_or_exact_orderbook_row_is_not_success():
    async def run():
        async def handler(request):
            if request.method == "POST":
                return httpx.Response(200, json={"s": "ok", "id_fyers": "missing-outcome"})
            return httpx.Response(200, json={"s": "ok", "orderBook": [{
                "id": "other", "id_fyers": "different-action",
                "symbol": "NSE:SBIN-EQ", "qty": 1, "type": 2, "side": 1, "status": 2,
            }]})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as http:
            broker, _ = make_async_broker(http, timeout=0.01)
            with pytest.raises(ConnectionError, match="outcome unavailable"):
                await broker.place_order(PlaceOrder(
                    action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1,
                ))

    asyncio.run(run())


def test_socket_order_bookkeeping_does_not_block_ticks_and_stays_ordered():
    async def run():
        broker, _ = make_broker()
        release = asyncio.Event()
        applied, persisted, ticks = [], [], []

        async def apply_now(order):
            applied.append((order.id, order.status))

        async def persist_in_order(order):
            if not persisted:
                await release.wait()
            persisted.append((order.id, order.status))

        async def on_tick(symbol, price):
            ticks.append((symbol, price))

        broker.on_order_update(immediate_order_listener(apply_now))
        broker.on_order_update(persist_in_order)
        broker.on_tick(on_tick)
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_sock, order_sock = FakeSocket.instances

        def update(oid, status):
            return {"s": "ok", "orders": {
                "id": oid, "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 1, "side": 1,
                "status": status, "limitPrice": 800.0, "tradedPrice": 799.9, "message": "",
            }}

        order_sock.push("on_orders", update("one", 6))
        order_sock.push("on_orders", update("two", 2))
        data_sock.push("on_message", {"symbol": "NSE:SBIN-EQ", "ltp": 812.35})

        for _ in range(100):
            if len(applied) == 2 and ticks:
                break
            await asyncio.sleep(0.001)
        assert [oid for oid, _ in applied] == ["one", "two"]
        assert ticks == [("NSE:SBIN-EQ", 812.35)]
        assert persisted == []  # the deliberately stuck listener did not hold the feed pump
        assert broker.health()["order_updates_pending"] is True

        release.set()
        await broker._drain_order_updates()
        assert [oid for oid, _ in persisted] == ["one", "two"]
        assert broker.health()["order_updates_pending"] is False
        await broker.stop()

    asyncio.run(run())


def test_direct_order_waits_for_deferred_durability_listener():
    async def run():
        broker, model = make_broker()
        release = asyncio.Event()

        async def persist(order):
            await release.wait()

        broker.on_order_update(persist)
        placing = asyncio.create_task(broker.place_order(PlaceOrder(
            action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1,
        )))
        for _ in range(100):
            if model.placed:
                break
            await asyncio.sleep(0.001)
        assert model.placed and not placing.done()
        release.set()
        assert (await placing).id == "2410250001"

    asyncio.run(run())


def test_stale_rest_reply_waits_for_earlier_socket_update_to_persist():
    async def run():
        broker, _ = make_broker()
        release = asyncio.Event()

        async def persist(order):
            await release.wait()

        broker.on_order_update(persist)
        filled = Order(
            id="race", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1,
            order_type=OrderType.MARKET, status=OrderStatus.FILLED,
            filled_quantity=1, filled_price=800,
        )
        opened = filled.model_copy(update={
            "status": OrderStatus.OPEN, "filled_quantity": 0, "filled_price": None,
        })
        await broker._record(filled, wait_for_deferred=False)
        stale_reply = asyncio.create_task(broker._record(opened))
        await asyncio.sleep(0)
        assert not stale_reply.done()
        release.set()
        assert await stale_reply == filled

    asyncio.run(run())


def test_stop_drains_socket_events_and_deferred_order_updates():
    async def run():
        broker, _ = make_broker()
        release = asyncio.Event()
        persisted = []

        async def persist(order):
            await release.wait()
            persisted.append(order.id)

        broker.on_order_update(persist)
        await broker.start()
        order_sock = FakeSocket.instances[1]
        order_sock.push("on_orders", {"s": "ok", "orders": {
            "id": "before-stop", "symbol": "NSE:SBIN-EQ", "qty": 1,
            "type": 2, "side": 1, "status": 2, "limitPrice": 0,
            "tradedPrice": 800, "message": "",
        }})
        stopping = asyncio.create_task(broker.stop())
        await asyncio.sleep(0.01)
        assert not stopping.done() and persisted == []
        release.set()
        await stopping
        assert persisted == ["before-stop"]

    asyncio.run(run())


def test_stop_fails_pending_native_async_waiter_and_closes_only_owned_http_client():
    async def run():
        async def handler(request):
            return httpx.Response(200, json={"s": "ok", "id_fyers": "pending-stop"})

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="https://api-t1.fyers.in/api/v3",
        ) as injected:
            broker, _ = make_async_broker(injected, timeout=10)
            await broker.start()
            placing = asyncio.create_task(broker.place_order(PlaceOrder(
                action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=1,
            )))
            await wait_for_async_action(broker, "pending-stop")
            await broker.stop()
            with pytest.raises(ConnectionError, match="broker stopped"):
                await placing
            assert not injected.is_closed

        owned_broker = FyersBroker(
            client_id="XB12345-100", access_token="tok",
            log_dir="/tmp/autotrade-test-logs", model=FakeModel(), async_orders=True,
            data_socket_factory=FakeSocket, order_socket_factory=FakeSocket,
        )
        owned = owned_broker._async_http
        assert owned is not None and not owned.is_closed
        await owned_broker.stop()
        assert owned.is_closed

    asyncio.run(run())


def test_place_orders_uses_fyers_native_multi_order_and_preserves_leg_results():
    async def run():
        broker, model = make_broker()
        orders = await broker.place_orders([
            PlaceOrder(
                action="place_order", symbol="NSE:NIFTY26N2425000CE",
                side=Side.BUY, quantity=65, order_type=OrderType.LIMIT,
                limit_price=210, client_order_id="basketleg1",
            ),
            PlaceOrder(
                action="place_order", symbol="NSE:NIFTY26N2425000PE",
                side=Side.SELL, quantity=65, order_type=OrderType.LIMIT,
                limit_price=205, client_order_id="basketleg2",
            ),
        ])
        return orders, model

    orders, model = asyncio.run(run())

    assert [order.id for order in orders] == ["basket-1", "basket-2"]
    assert len(model.baskets) == 1 and len(model.baskets[0]) == 2
    assert [leg["side"] for leg in model.baskets[0]] == [1, -1]
    assert [leg["orderTag"] for leg in model.baskets[0]] == ["basketleg1", "basketleg2"]


def test_place_orders_reports_a_rejected_fyers_basket_leg_independently():
    broker, model = make_broker()

    def partial(data):
        return {"s": "ok", "data": [
            {"statusCode": 200, "body": {"s": "ok", "id": "accepted"}},
            {"statusCode": 400, "statusDescription": "400 Bad Request",
             "body": {"s": "error", "message": "insufficient margin"}},
        ]}

    model.place_basket_orders = partial
    requests = [
        PlaceOrder(action="place_order", symbol="NSE:A-EQ", side=Side.BUY, quantity=1),
        PlaceOrder(action="place_order", symbol="NSE:B-EQ", side=Side.SELL, quantity=1),
    ]

    orders = asyncio.run(broker.place_orders(requests))

    assert orders[0].id == "accepted" and orders[0].status == OrderStatus.OPEN
    assert orders[1].status == OrderStatus.REJECTED
    assert orders[1].reason == "insufficient margin"


def test_rejected_and_cancel():
    async def run():
        broker, model = make_broker()
        await broker.start()

        bad = await broker.place_order(PlaceOrder(
            action="place_order", symbol="NSE:BAD-EQ", side=Side.SELL, quantity=1,
        ))
        assert bad.status == OrderStatus.REJECTED and bad.reason == "Invalid symbol"

        cancelled = await broker.cancel_order("2410250001")  # found via orderbook
        assert cancelled.status == OrderStatus.CANCELLED

        model.cancel_ok = False
        with pytest.raises(OrderError, match="already executed"):
            await broker.cancel_order("2410250001")

    asyncio.run(run())


def test_ticks_subscriptions_and_account_data():
    async def run():
        broker, _ = make_broker()
        ticks = []

        async def on_tick(symbol, price):
            ticks.append((symbol, price))

        broker.on_tick(on_tick)
        await broker.start()
        data_sock = FakeSocket.instances[0]
        assert data_sock.kwargs["litemode"] is False

        await broker.subscribe(["NSE:SBIN-EQ"])
        await broker.subscribe(["NSE:SBIN-EQ"])  # already subscribed: no second call
        assert data_sock.subscribed == [{"symbols": ["NSE:SBIN-EQ"], "data_type": "SymbolUpdate"}]

        data_sock.push("on_message", {"symbol": "NSE:SBIN-EQ", "ltp": 812.35, "type": "sf"})
        data_sock.push("on_message", {"type": "cn", "message": "Authentication done"})
        for bad in (None, 0, "812", float("nan")):  # no usable price: dropped, not passed on
            data_sock.push("on_message", {"symbol": "NSE:SBIN-EQ", "ltp": bad, "type": "sf"})
        await asyncio.sleep(0.05)
        assert ticks == [("NSE:SBIN-EQ", 812.35)]

        await broker.unsubscribe(["NSE:SBIN-EQ"])
        assert data_sock.unsubscribed[0]["symbols"] == ["NSE:SBIN-EQ"]

        positions = await broker.get_positions()
        assert [(p.symbol, p.quantity) for p in positions] == [("NSE:SBIN-EQ", 10)]
        assert (await broker.get_funds())["cash"] == 42000.0

    asyncio.run(run())


def test_failed_fyers_subscription_is_retried_by_a_concurrent_watcher():
    async def run():
        broker, _ = make_broker()
        await broker.start()
        started, release = threading.Event(), threading.Event()
        calls = []
        data_sock = FakeSocket.instances[0]

        def subscribe(**kwargs):
            calls.append(kwargs["symbols"])
            if len(calls) == 1:
                started.set()
                assert release.wait(2)
                raise OSError("conversion unavailable")

        data_sock.subscribe = subscribe
        symbol = "NSE:NIFTY50-INDEX"
        try:
            first = asyncio.create_task(broker.subscribe([symbol]))
            assert await asyncio.to_thread(started.wait, 1)
            second = asyncio.create_task(broker.subscribe([symbol]))
            await asyncio.sleep(0)
            assert not second.done()
            release.set()
            with pytest.raises(OSError, match="conversion unavailable"):
                await first
            await second
            await broker.subscribe([symbol])
            assert calls == [[symbol], [symbol]]
        finally:
            release.set()
            await broker.stop()

    asyncio.run(run())


def test_fyers_subscription_callback_failure_does_not_claim_upstream_subscription():
    async def run():
        broker, _ = make_broker()
        await broker.start()
        socket = FakeSocket.instances[0]
        calls = []

        def subscribe(**kwargs):
            calls.append(kwargs["symbols"])
            if len(calls) == 1:
                socket.kwargs["on_error"]({"message": "Symbol conversion unavailable", "s": "error"})

        socket.subscribe = subscribe
        symbol = "NSE:NIFTY50-INDEX"
        try:
            with pytest.raises(OrderError, match="Symbol conversion unavailable"):
                await broker.subscribe([symbol])
            await broker.subscribe([symbol])
            assert calls == [[symbol], [symbol]]
        finally:
            await broker.stop()

    asyncio.run(run())


def test_fyers_unsubscribe_waits_for_cancelled_callers_sdk_subscription():
    async def run():
        broker, _ = make_broker()
        await broker.start()
        socket = FakeSocket.instances[0]
        started, release = threading.Event(), threading.Event()
        original_subscribe = socket.subscribe

        def subscribe(**kwargs):
            started.set()
            assert release.wait(2)
            original_subscribe(**kwargs)

        socket.subscribe = subscribe
        symbol = "NSE:NIFTY50-INDEX"
        try:
            adding = asyncio.create_task(broker.subscribe([symbol]))
            assert await asyncio.to_thread(started.wait, 1)
            adding.cancel()
            with pytest.raises(asyncio.CancelledError):
                await adding
            queued = asyncio.create_task(broker.subscribe(["NSE:OTHER-EQ"]))
            await asyncio.sleep(0)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            removing = asyncio.create_task(broker.unsubscribe([symbol]))
            await asyncio.sleep(0)
            assert not removing.done() and not socket.unsubscribed
            release.set()
            await removing
            await broker.subscribe([symbol])
            assert len(socket.subscribed) == 2 and len(socket.unsubscribed) == 1
            assert all(call["symbols"] == [symbol] for call in socket.subscribed)
        finally:
            release.set()
            await broker.stop()

    asyncio.run(run())


def test_position_quantity_checks_the_exact_fyers_product_bucket():
    async def run():
        broker, model = make_broker()
        symbol = "NSE:NIFTY26D0825000CE"
        rows = [
            {"symbol": symbol, "productType": "MARGIN", "netQty": 130},
            {"symbol": symbol, "productType": "INTRADAY", "netQty": 65},
        ]
        model.positions = lambda: {"s": "ok", "netPositions": rows}
        assert await broker.get_position_quantity(symbol, Product.INTRADAY) == 65
        rows.pop()
        assert await broker.get_position_quantity(symbol, Product.INTRADAY) == 0
        rows.extend([{"symbol": symbol, "productType": "INTRADAY", "netQty": 65}] * 2)
        with pytest.raises(OrderError, match="Ambiguous FYERS INTRADAY position"):
            await broker.get_position_quantity(symbol, Product.INTRADAY)

    asyncio.run(run())


def test_fresh_full_mode_bbo_serves_depth_without_rest():
    async def run():
        broker, model = make_broker()

        def unexpected_depth(_data):
            raise AssertionError("fresh streamed BBO should avoid a depth REST request")

        model.depth = unexpected_depth
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_sock = FakeSocket.instances[0]
        data_sock.push("on_message", {
            "symbol": "NSE:SBIN-EQ", "ltp": 800.0,
            "bid_price": 799.5, "ask_price": 800.5, "type": "sf",
        })
        await drain_socket_events(broker)

        assert await broker.get_depth("NSE:SBIN-EQ") == Depth(bid=799.5, ask=800.5)

        data_sock.push("on_message", {
            "symbol": "NSE:SBIN-EQ", "ltp": 799.5,
            "bid_price": 799.25, "ask_price": 0, "type": "sf",
        })
        await drain_socket_events(broker)
        assert await broker.get_depth("NSE:SBIN-EQ") == Depth(bid=799.25, ask=0)

    asyncio.run(run())


def test_exit_bbo_age_limit_falls_back_without_evicting_entry_quote(monkeypatch):
    import app.brokers.fyers as fyers_module

    now = [100.0]
    monkeypatch.setattr(fyers_module, "monotonic", lambda: now[0])

    async def run():
        broker, model = make_broker()
        calls = []
        original_depth = model.depth

        def counted_depth(data):
            calls.append(data)
            return original_depth(data)

        model.depth = counted_depth
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_sock = FakeSocket.instances[0]
        data_sock.push("on_message", {
            "symbol": "NSE:SBIN-EQ", "ltp": 800.0,
            "bid_price": 799.5, "ask_price": 800.5, "type": "sf",
        })
        await drain_socket_events(broker)

        now[0] += 0.249
        fresh = await broker.get_depth("NSE:SBIN-EQ", stream_max_age=0.25)
        assert fresh == Depth(bid=799.5, ask=800.5)
        assert fresh.source == "stream"
        assert fresh.age_ms == pytest.approx(249.0)
        assert calls == []

        now[0] += 0.002
        exit_depth = await broker.get_depth("NSE:SBIN-EQ", stream_max_age=0.25)
        assert exit_depth == Depth(bid=799.5, ask=800.5)
        assert exit_depth.source == "rest"
        assert calls == [{"symbol": "NSE:SBIN-EQ", "ohlcv_flag": 1}]

        # Rejecting the quote for a latency-sensitive exit must not discard it for ordinary
        # callers, whose existing one-second freshness budget is deliberately unchanged.
        ordinary = await broker.get_stream_depth("NSE:SBIN-EQ")
        assert ordinary == Depth(bid=799.5, ask=800.5)
        assert ordinary.source == "stream"
        assert ordinary.age_ms == pytest.approx(251.0)

    asyncio.run(run())


def test_stale_or_missing_streamed_bbo_falls_back_to_rest(monkeypatch):
    import app.brokers.fyers as fyers_module

    now = [100.0]
    monkeypatch.setattr(fyers_module, "monotonic", lambda: now[0])

    async def run():
        broker, model = make_broker()
        calls = []
        original_depth = model.depth

        def counted_depth(data):
            calls.append(data)
            return original_depth(data)

        model.depth = counted_depth
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_sock = FakeSocket.instances[0]
        data_sock.push("on_message", {
            "symbol": "NSE:SBIN-EQ", "ltp": 800.0,
            "bid_price": 799.5, "ask_price": 800.5, "type": "sf",
        })
        await drain_socket_events(broker)

        now[0] += fyers_module.LIVE_BBO_MAX_AGE + 0.001
        assert await broker.get_depth("NSE:SBIN-EQ") == Depth(bid=799.5, ask=800.5)
        assert await broker.get_depth("NSE:EMPTY-EQ") is None
        assert calls == [
            {"symbol": "NSE:SBIN-EQ", "ohlcv_flag": 1},
            {"symbol": "NSE:EMPTY-EQ", "ohlcv_flag": 1},
        ]

    asyncio.run(run())


def test_queued_pre_reconnect_market_update_is_discarded():
    async def run():
        broker, _ = make_broker()
        ticks = []
        blocked, release = asyncio.Event(), asyncio.Event()

        async def hold_event_pump():
            blocked.set()
            await release.wait()

        async def on_tick(symbol, price):
            ticks.append((symbol, price))

        broker.on_tick(on_tick)
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_sock = FakeSocket.instances[0]
        broker._schedule(hold_event_pump())
        await blocked.wait()

        data_sock.push("on_message", {
            "symbol": "NSE:SBIN-EQ", "ltp": 800.0,
            "bid_price": 799.5, "ask_price": 800.5, "type": "sf",
        })
        generation = broker._data_generation
        reconnect = threading.Thread(target=data_sock.kwargs["on_connect"])
        reconnect.start()
        reconnect.join()
        assert broker._data_generation == generation + 1

        release.set()
        await drain_socket_events(broker)
        assert ticks == []
        assert "NSE:SBIN-EQ" not in broker._live_depth

    asyncio.run(run())


def test_queued_pre_unsubscribe_market_update_is_discarded():
    async def run():
        broker, _ = make_broker()
        ticks = []
        blocked, release = asyncio.Event(), asyncio.Event()

        async def hold_event_pump():
            blocked.set()
            await release.wait()

        async def on_tick(symbol, price):
            ticks.append((symbol, price))

        broker.on_tick(on_tick)
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_sock = FakeSocket.instances[0]
        broker._schedule(hold_event_pump())
        await blocked.wait()

        data_sock.push("on_message", {
            "symbol": "NSE:SBIN-EQ", "ltp": 800.0,
            "bid_price": 799.5, "ask_price": 800.5, "type": "sf",
        })
        await broker.unsubscribe(["NSE:SBIN-EQ"])
        release.set()
        await drain_socket_events(broker)
        assert ticks == []
        assert "NSE:SBIN-EQ" not in broker._live_depth

    asyncio.run(run())


def test_queue_delay_drops_the_whole_stale_market_update(monkeypatch):
    import app.brokers.fyers as fyers_module

    now = [100.0]
    monkeypatch.setattr(fyers_module, "monotonic", lambda: now[0])

    async def run():
        broker, model = make_broker()
        ticks, rest_calls = [], []
        blocked, release = asyncio.Event(), asyncio.Event()
        original_depth = model.depth

        async def hold_event_pump():
            blocked.set()
            await release.wait()

        async def on_tick(symbol, price):
            ticks.append((symbol, price))

        def counted_depth(data):
            rest_calls.append(data)
            return original_depth(data)

        model.depth = counted_depth
        broker.on_tick(on_tick)
        await broker.start()
        await broker.subscribe(["NSE:SBIN-EQ"])
        data_sock = FakeSocket.instances[0]
        broker._schedule(hold_event_pump())
        await blocked.wait()
        data_sock.push("on_message", {
            "symbol": "NSE:SBIN-EQ", "ltp": 800.0,
            "bid_price": 799.5, "ask_price": 800.5, "type": "sf",
        })

        now[0] += fyers_module.LIVE_BBO_MAX_AGE + 0.001
        release.set()
        await drain_socket_events(broker)
        assert ticks == []
        assert "NSE:SBIN-EQ" not in broker._live_depth
        assert await broker.get_depth("NSE:SBIN-EQ") == Depth(bid=799.5, ask=800.5)
        assert rest_calls == [{"symbol": "NSE:SBIN-EQ", "ohlcv_flag": 1}]

    asyncio.run(run())


def test_long_history_ranges_are_chunked_for_fyers_limit():
    async def run():
        broker, model = make_broker()
        assert await broker.get_history("NSE:NIFTY50-INDEX", "D", date(2023, 1, 1), date(2025, 1, 5)) == []
        assert len(model.history_requests) == 3
        ranges = [(date.fromisoformat(r["range_from"]), date.fromisoformat(r["range_to"]))
                  for r in model.history_requests]
        assert ranges[0][0] == date(2023, 1, 1) and ranges[-1][1] == date(2025, 1, 5)
        assert all((end - start).days <= 365 for start, end in ranges)
        assert all(ranges[i][1] + timedelta(days=1) == ranges[i + 1][0]
                   for i in range(len(ranges) - 1))

    asyncio.run(run())


def test_fyers_lists_futures_and_loads_only_the_selected_expiry(monkeypatch):
    from app.brokers import fyers

    today = datetime.now(fyers.IST).date()
    expiry = today + timedelta(days=10)
    symbol = "NSE:NIFTY26DECFUT"
    option = "NSE:NIFTY26DEC26000CE"
    downloads = []

    def row(contract, expires, strike="", kind=""):
        epoch = int(datetime.combine(expires, wall_time(15, 30), fyers.IST).timestamp())
        return f"201,contract,11,65,0.05,,x,listing,{epoch},{contract},10,11,61471,NIFTY,0,{strike},{kind}"

    async def download(url):
        downloads.append(url)
        return "\n".join((
            row("NSE:NIFTY26NOVFUT", today - timedelta(days=1)),
            row(symbol, expiry),
            row(option, expiry, "26000", "CE"),
        ))

    monkeypatch.setattr(fyers, "_download_master", download)
    monkeypatch.setattr(fyers, "_derivatives", None)

    async def run():
        broker, model = make_broker()
        futures = await broker.get_future_instruments()
        assert [(future.symbol, future.kind) for future in futures] == [(symbol, "future")]
        assert [contract.symbol for contract in (await broker.get_option_catalogue())["NIFTY"]] == [option]
        assert downloads == [fyers.FYERS_NSE_FO_MASTER]

        def history(request):
            model.history_requests.append(request)
            return {"s": "no_data"} if len(model.history_requests) == 1 else {
                "s": "ok", "candles": [[1_800_000_000, 100, 102, 99, 101, 1]],
            }

        monkeypatch.setattr(model, "history", history)
        candles = await broker.get_contract_history(symbol, "D", today - timedelta(days=400), today)
        assert [candle.close for candle in candles] == [101]
        assert all(r["symbol"] == symbol and r["cont_flag"] == "0" for r in model.history_requests)

    asyncio.run(run())


def add_fyers_account(client):
    r = client.post("/api/accounts", json={"broker": "fyers", "label": "Fyers", "credentials": {
        "client_id": "XB12345-100", "secret_key": "secret"}}, headers=AUTH)
    assert r.status_code == 201, r.text
    return r.json()["id"]


def test_apps_share_the_accounts_fyers_broker(client, monkeypatch):
    monkeypatch.setattr("app.accounts.registry.create_broker", lambda *a, **kw: make_broker()[0])
    acct = add_fyers_account(client)
    base = f"/api/accounts/{acct}/ws"
    with client.websocket_connect(f"{base}/tickers?token={TOKEN}") as tickers, \
         client.websocket_connect(f"{base}/orders?token={TOKEN}") as orders:
        assert tickers.receive_json()["broker"] == "fyers"
        orders.receive_json()

        tickers.send_json({"action": "subscribe", "symbols": ["NSE:SBIN-EQ"]})
        assert tickers.receive_json()["symbols"] == ["NSE:SBIN-EQ"]

        orders.send_json({"action": "place_order", "symbol": "NSE:SBIN-EQ", "side": "BUY",
                          "quantity": 1})
        msgs = [orders.receive_json(), orders.receive_json()]
        assert {m["type"] for m in msgs} == {"order_update", "ack"}

        # Last ticker client leaves, so the upstream Fyers subscription is dropped.
        tickers.close()
        data_sock = FakeSocket.instances[0]
        deadline = time.monotonic() + 2
        while not data_sock.unsubscribed and time.monotonic() < deadline:
            time.sleep(0.01)  # server-side cleanup runs on the app's loop
        assert data_sock.unsubscribed[0]["symbols"] == ["NSE:SBIN-EQ"]


def test_orders_report_not_logged_in(client, monkeypatch):
    from app.brokers import create_broker

    monkeypatch.setattr("app.accounts.registry.create_broker", create_broker)  # no token: no network
    acct = add_fyers_account(client)
    assert client.get(f"/api/accounts/{acct}", headers=AUTH).json()["connection"]["broker"]["connected"] is False
    with client.websocket_connect(f"/api/accounts/{acct}/ws/orders?token={TOKEN}") as ws:
        ws.receive_json()
        ws.send_json({"action": "get_funds"})
        assert "broker-login" in ws.receive_json()["error"]


class SDKOrderSocket(FakeSocket):
    """Like the real FyersOrderSocket: close_connection closes the socket, then joins a
    thread that only exists if keep_running() was called."""

    def close_connection(self):
        self.closed = True
        None.join()  # AttributeError, as in the SDK


def test_stop_survives_sdk_close_error():
    async def run():
        FakeSocket.instances = []
        broker = FyersBroker(client_id="XB12345-100", access_token="tok", log_dir="/tmp/autotrade-test-logs",
                             model=FakeModel(), data_socket_factory=FakeSocket,
                             order_socket_factory=SDKOrderSocket)
        await broker.start()
        await broker.stop()  # must not raise
        data_sock, order_sock = FakeSocket.instances
        assert data_sock.closed and order_sock.closed

    asyncio.run(run())


def test_login_callback_restarts_running_fyers_broker(client, monkeypatch):
    """Regression: logging in again while the account's Fyers broker runs gave a 500."""
    import app.auth.router as auth_router

    def fake_create(_settings, broker, credentials, options, access_token=None, account_id=None):
        FakeSocket.instances = []
        return FyersBroker(client_id=credentials["client_id"], access_token=access_token or "old",
                           log_dir="/tmp/autotrade-test-logs", model=FakeModel(),
                           data_socket_factory=FakeSocket, order_socket_factory=SDKOrderSocket)

    class FakeSession:
        def __init__(self, **kw): pass
        def generate_authcode(self): return "https://fyers.example/login"
        def set_token(self, code): pass
        def generate_token(self): return {"s": "ok", "access_token": "new-token"}

    monkeypatch.setattr("app.accounts.registry.create_broker", fake_create)
    monkeypatch.setattr(auth_router, "SessionModel", FakeSession)
    acct = add_fyers_account(client)
    service = client.app.state.accounts.get(acct).service
    old = service.broker
    assert old is not None  # running, like the real server after an earlier login

    login = client.get(f"/api/accounts/{acct}/broker-login", headers=AUTH, follow_redirects=False)
    assert login.status_code == 307
    state = next(iter(client.app.state.login_states))  # FakeSession doesn't put it in the URL
    r = client.get(f"/api/auth/fyers/callback?s=ok&code=200&auth_code=abc&state={state}")
    assert r.status_code == 200, r.text
    assert service.broker is not old and service.connected
    assert service.broker._socket_token.endswith(":new-token")


def test_fill_reported_before_place_order_returns_is_not_undone():
    """A market order can fill (order socket) before Fyers answers the REST call. The reply's
    "OPEN, nothing filled" is older news and must not overwrite the fill."""
    async def run():
        broker, model = make_broker()
        updates = []

        async def on_update(order):
            updates.append(order)

        broker.on_order_update(on_update)
        await broker.start()
        order_sock = FakeSocket.instances[1]
        place = model.place_order

        def place_and_fill_first(data):
            order_sock.kwargs["on_orders"]({"s": "ok", "orders": {
                "id": "2410250001", "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 2, "side": 1,
                "status": 2, "filledQty": 10, "tradedPrice": 801.0, "orderTag": "1:abc123",
            }})
            time.sleep(0.05)  # let the event loop handle the socket message first
            return place(data)

        model.place_order = place_and_fill_first
        order = await broker.place_order(PlaceOrder(
            action="place_order", symbol="NSE:SBIN-EQ", side=Side.BUY, quantity=10,
            client_order_id="abc123",
        ))
        assert (order.status, order.filled_quantity, order.client_order_id) == (OrderStatus.FILLED, 10, "abc123")
        assert [(u.status, u.filled_quantity) for u in updates] == [(OrderStatus.FILLED, 10)]
        assert model.placed[0]["orderTag"] == "abc123"

        # Once finished, an order never goes back to open.
        order_sock.push("on_orders", {"s": "ok", "orders": {
            "id": "2410250001", "symbol": "NSE:SBIN-EQ", "qty": 10, "type": 2, "side": 1,
            "status": 6, "filledQty": 0,
        }})
        await asyncio.sleep(0.05)
        assert len(updates) == 1
        await broker.stop()

    asyncio.run(run())


def test_order_tag_maps_to_client_order_id():
    from app.brokers.fyers import _order_from_fyers

    row = {"id": "1", "symbol": "NSE:SBIN-EQ", "qty": 1, "side": 1, "status": 6}
    assert _order_from_fyers(row | {"orderTag": "1:abc123"}).client_order_id == "abc123"
    assert _order_from_fyers(row | {"orderTag": "abc123"}).client_order_id == "abc123"
    assert _order_from_fyers(row | {"orderTag": "2:Untagged"}).client_order_id is None
    assert _order_from_fyers(row).client_order_id is None
    timed = _order_from_fyers(row | {
        "orderDateTime": "03-Dec-2026 14:53:57", "exchOrdId": "1200000196713924",
        "id_fyers": "25120300000042",
    })
    assert timed.broker_event_at.isoformat() == "2026-12-03T09:23:57+00:00"
    assert timed.exchange_order_id == "1200000196713924"
    assert timed.fyers_id == "25120300000042"
    assert _order_from_fyers(row | {"status": 7}).status == OrderStatus.CANCELLED


def test_stop_orders_and_product_map_to_fyers():
    from app.brokers.fyers import _order_from_fyers
    from app.orders.schemas import Product

    async def run():
        broker, model = make_broker()
        await broker.place_order(PlaceOrder(
            action="place_order", symbol="NSE:NIFTY26NOVFUT", side=Side.SELL, quantity=75,
            order_type=OrderType.SL, trigger_price=25388.0, limit_price=25380.0, product=Product.DELIVERY,
        ))
        await broker.place_order(PlaceOrder(
            action="place_order", symbol="NSE:SBIN-EQ", side=Side.SELL, quantity=1,
            order_type=OrderType.SL_M, trigger_price=790.0, product=Product.DELIVERY,
        ))
        sl, slm = model.placed
        assert (sl["type"], sl["stopPrice"], sl["limitPrice"], sl["productType"]) == (4, 25388.0, 25380.0, "MARGIN")
        assert (slm["type"], slm["stopPrice"], slm["limitPrice"], slm["productType"]) == (3, 790.0, 0, "CNC")

    asyncio.run(run())
    order = _order_from_fyers({"id": "1", "symbol": "NSE:SBIN-EQ", "qty": 1, "type": 3, "side": -1,
                               "status": 6, "limitPrice": 0, "stopPrice": 790.0})
    assert (order.order_type, order.trigger_price, order.limit_price) == (OrderType.SL_M, 790.0, None)
    assert _order_from_fyers({
        "id": "2", "symbol": "NSE:SBIN-EQ", "qty": 1, "type": 1, "side": 1,
        "status": 6, "productType": "INTRADAY",
    }).product == Product.INTRADAY
    assert _order_from_fyers({
        "id": "3", "symbol": "NSE:SBIN-EQ", "qty": 1, "type": 1, "side": 1,
        "status": 6, "productType": "CNC",
    }).product == Product.DELIVERY
    assert _order_from_fyers({
        "id": "4", "symbol": "NSE:NIFTY26NOVFUT", "qty": 75, "type": 1, "side": -1,
        "status": 6, "productType": "MARGIN",
    }).product == Product.DELIVERY


def test_market_depth_and_modify():
    async def run():
        broker, model = make_broker()
        await broker.start()
        depth = await broker.get_depth("NSE:SBIN-EQ")
        assert (depth.bid, depth.ask) == (799.5, 800.5)  # best of each side, skipping empty levels
        assert await broker.get_depth("NSE:EMPTY-EQ") is None

        moved = []

        async def listener(order):
            moved.append(order)

        broker.on_order_update(listener)
        order = await broker.modify_order("2410250001", 801.0)  # found via orderbook
        assert model.modified == [{"id": "2410250001", "type": 1, "limitPrice": 801.0}]
        assert order.limit_price == 801.0 and order.status == OrderStatus.OPEN
        assert [o.limit_price for o in moved] == [801.0]  # broadcast, so the history records it
        with pytest.raises(OrderError, match="already executed"):
            await broker.modify_order("done", 801.0)

    asyncio.run(run())


def test_order_socket_closes_without_sdk_attribute_error(tmp_path):
    """The SDK's close joins threads that don't exist unless keep_running() was called."""
    import pytest
    from fyers_apiv3.FyersWebsocket.order_ws import FyersOrderSocket

    from app.brokers._fyers_compat import prepare_order_socket_close

    class FakeWs:
        closed = False

        def close(self):
            self.closed = True

    def opened_socket():
        sock = FyersOrderSocket(access_token="test-app:test-token", write_to_file=False, log_path=str(tmp_path))
        ws = FakeWs()
        sock._FyersOrderSocket__ws_object = ws  # as if connected; no real network
        return sock, ws

    sock, _ = opened_socket()
    with pytest.raises(AttributeError):  # the bug, as the SDK ships it
        sock.close_connection()

    sock, ws = opened_socket()
    prepare_order_socket_close(sock)
    sock.close_connection()
    assert ws.closed and sock._FyersOrderSocket__ws_object is None


def test_socket_error_clears_when_that_socket_reconnects():
    """A transient drop (common off-hours) must not leave a stale banner after the SDK reconnects,
    and one socket coming back must not hide the other's still-open error."""
    async def run():
        broker, _ = make_broker()
        await broker.start()
        data_sock, order_sock = FakeSocket.instances

        order_sock.kwargs["on_error"]("Connection to remote host was lost.")
        data_sock.kwargs["on_error"]("Connection to remote host was lost.")
        assert "order socket" in broker.stream_error and "data socket" in broker.stream_error

        data_sock.kwargs["on_connect"]()  # data came back; order still down
        assert broker.stream_error == "Fyers order socket: Connection to remote host was lost."

        order_sock.kwargs["on_connect"]()  # the SDK reconnected the order socket
        assert broker.stream_error is None
        await broker.stop()

    asyncio.run(run())


class FlakySocket(FakeSocket):
    """FakeSocket with the SDK's connection state: starts up, can be dropped, and can be
    put in the state the SDK leaves it in after it has used up its retries."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.up = True
        self.connects = 0
        self.reconnect_attempts = 0
        self.reconnect_delay = 0
        self.max_reconnect_attempts = kwargs.get("reconnect_retry", 5)
        self.restart_flag = True

    def is_connected(self):
        return self.up

    def connect(self):
        self.connects += 1
        if self.connects > 1:
            self.up = True  # this attempt succeeds
        super().connect()


def make_flaky_broker():
    FakeSocket.instances = []
    return FyersBroker(
        client_id="XB12345-100", access_token="tok", log_dir="/tmp/autotrade-test-logs",
        model=FakeModel(), data_socket_factory=FlakySocket, order_socket_factory=FlakySocket,
        watchdog_interval=0.01,
    )


def test_sockets_ask_sdk_for_max_retries():
    async def run():
        broker = make_flaky_broker()
        await broker.start()
        assert all(s.kwargs["reconnect_retry"] == 50 for s in FakeSocket.instances)
        await broker.stop()

    asyncio.run(run())


def test_connect_callback_on_a_failed_attempt_keeps_the_error():
    async def run():
        broker = make_flaky_broker()
        broker._watchdog_interval = 3600  # keep the watchdog out of this one
        await broker.start()
        _, order_sock = FakeSocket.instances
        order_sock.up = False
        order_sock.kwargs["on_error"]("Connection to remote host was lost.")
        order_sock.kwargs["on_connect"]()  # SDK fires this ~2s into a retry that is failing
        assert broker.stream_error == "Fyers order socket: Connection to remote host was lost."
        await broker.stop()

    asyncio.run(run())


def test_watchdog_restarts_a_socket_the_sdk_gave_up_on():
    async def run():
        broker = make_flaky_broker()
        await broker.start()
        data_sock, order_sock = FakeSocket.instances
        order_sock.up = False
        order_sock.reconnect_attempts = order_sock.max_reconnect_attempts  # SDK abandoned it
        order_sock.reconnect_delay = 50

        for _ in range(200):
            await asyncio.sleep(0.01)
            if order_sock.connects > 1:
                break
        assert order_sock.connects == 2 and order_sock.reconnect_attempts == 0
        assert order_sock.reconnect_delay == 0
        assert data_sock.connects == 1  # the healthy socket is left alone

        for _ in range(100):
            await asyncio.sleep(0.01)
            if broker.stream_error is None:
                break
        assert broker.stream_error is None
        await broker.stop()

    asyncio.run(run())


def test_watchdog_reports_a_socket_still_retrying_without_restarting_it():
    async def run():
        broker = make_flaky_broker()
        await broker.start()
        _, order_sock = FakeSocket.instances
        order_sock.up = False  # down, but the SDK still has retries left
        for _ in range(100):
            await asyncio.sleep(0.01)
            if broker.stream_error:
                break
        assert broker.stream_error == "Fyers order socket: disconnected, reconnecting"
        assert order_sock.connects == 1
        await broker.stop()

    asyncio.run(run())


def test_rejected_login_stops_retrying_and_says_log_in_again():
    async def run():
        broker = make_flaky_broker()
        await broker.start()
        _, order_sock = FakeSocket.instances
        order_sock.up = False
        order_sock.kwargs["on_error"]("Handshake status 403 Forbidden -+-+- {'content-length': '0'}")
        assert order_sock.restart_flag is False  # the SDK will not retry this token
        assert "log in again" in broker.stream_error

        order_sock.reconnect_attempts = order_sock.max_reconnect_attempts  # SDK done
        await asyncio.sleep(0.1)  # many watchdog checks
        assert order_sock.connects == 1  # nor does the watchdog
        assert "log in again" in broker.stream_error
        await broker.stop()

    asyncio.run(run())


def test_order_book_checked_once_per_real_reconnect_not_per_attempt():
    async def run():
        broker = make_flaky_broker()
        broker._watchdog_interval = 3600  # keep the watchdog out of this one
        resyncs = []

        async def on_reconnect():
            resyncs.append(1)

        broker.on_reconnect(on_reconnect)
        await broker.start()
        _, order_sock = FakeSocket.instances
        order_sock.up = False
        for _ in range(5):  # failed SDK attempts each fire on_connect
            order_sock.kwargs["on_connect"]()
        await asyncio.sleep(0.05)
        assert resyncs == []

        order_sock.up = True
        order_sock.kwargs["on_connect"]()  # this attempt worked
        await asyncio.sleep(0.05)
        assert resyncs == [1]
        await broker.stop()

    asyncio.run(run())


def test_order_book_checked_often_while_order_socket_is_down_then_backs_off(monkeypatch):
    import app.brokers.fyers as fyers_mod
    monkeypatch.setattr(fyers_mod, "SOCKET_FAST_RESYNC_CHECKS", 3)

    async def run():
        broker = make_flaky_broker()
        resyncs = []

        async def on_reconnect():
            resyncs.append(1)

        broker.on_reconnect(on_reconnect)
        await broker.start()
        _, order_sock = FakeSocket.instances
        order_sock.up = False
        await asyncio.sleep(0.2)  # ~20 watchdog checks, SDK still retrying
        assert len(resyncs) == 3  # only the first few checks of the outage

        order_sock.up = True
        await asyncio.sleep(0.05)
        assert len(resyncs) == 4  # plus one when it is really back
        await broker.stop()

    asyncio.run(run())


def test_no_fast_order_book_checks_after_market_hours(monkeypatch):
    import app.brokers.fyers as fyers_mod
    monkeypatch.setattr(fyers_mod, "in_market_hours", lambda: False)

    async def run():
        broker = make_flaky_broker()
        resyncs = []

        async def on_reconnect():
            resyncs.append(1)

        broker.on_reconnect(on_reconnect)
        await broker.start()
        _, order_sock = FakeSocket.instances
        order_sock.up = False  # Fyers dropped the socket overnight
        await asyncio.sleep(0.2)
        assert resyncs == []
        await broker.stop()

    asyncio.run(run())
