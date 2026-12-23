import asyncio
import hashlib
from contextlib import nullcontext
from datetime import datetime, timedelta
from threading import Event, current_thread
from time import monotonic_ns
from unittest.mock import AsyncMock

import pytest

from app.accounts import registry, store
from app.brokers import create_broker
from app.brokers import arrow
from app.brokers.arrow import TICKS_PER_TURN, ArrowBroker, ArrowOrderSocket, parse_contracts
from app.core.config import settings
from tests.conftest import run, runtime, sign_in

CATALOGUE = """Exchange,Segment,ExchSeg,Token,FullName,Symbol,TradingSymbol,Series,ISIN,LotSize,TickSize,PricePrecision,OptionType,Underlying,UnderlyingToken,StrikePrice,Expiry,FreezeQty,Lower Band,Upper Band,SurCodes,Events,ExchangeID,Multiplier,SettlementType
NSE,CM,NSECM,3045,STATE BANK OF INDIA,SBIN,SBIN-EQ,EQ,INE002,1,0.05,2,,,0,0.00,,100,0,0,,,3045,1,
NSE,FO,NSEFO,48704,NIFTY,NIFTY,NIFTY29DEC26C24000,XX,,65,0.05,2,CE,NIFTY,26000,24000,29-Dec-2026,3510,0,0,,,48704,1,C
NSE,INDEX,NSEIDX,26000,,Nifty 50,,,,,1,,,,,,,,,,,,26000,,
BSE,CM,BSECM,1499112,STATE BANK OF INDIA,SBIN,SBIN,EQ:A,INE002,1,0.05,2,,,0,0.00,,100,0,0,,,500112,1,
"""

CREDENTIALS = {
    "app_id": "arrow-app",
    "app_secret": "local-test-secret",
    "checksum_id": "local-checksum",
    "arrow_user_id": "TRADER1",
}


# This is a test
class FakeArrow:
    def __init__(self):
        self.req_session = nullcontext()
        self.req_session.close = lambda: None
        self.orders = []
        self.calls = []
        self.exchanges = 0
        self.token = ""

    def login_url(self):
        return "https://app.arrow.trade/app/login?appID=arrow-app"

    def login(self, request_token, *, app_secret):
        assert (request_token, app_secret) == ("request-1", CREDENTIALS["app_secret"])
        self.exchanges += 1
        self.token = "arrow-access-token"
        return {"userID": "TRADER1"}

    def get_token(self):
        return self.token

    def get_user_details(self):
        return {"id": "TRADER1"}

    def get_instruments(self):
        return CATALOGUE.encode()

    def get_order_book(self):
        return list(self.orders)

    def place_order(self, **kwargs):
        self.calls.append(kwargs)
        self.orders.append(
            {
                "id": "20261217001",
                "symbol": kwargs["symbol"],
                "exchange": str(kwargs["exchange"]),
                "orderStatus": "OPEN",
                "transactionType": "B",
                "order": str(kwargs["order_type"]),
                "quantity": str(kwargs["quantity"]),
                "price": str(kwargs["price"]),
                "product": str(kwargs["product"]),
                "cumulativeFillQty": "0",
                "averagePrice": "0",
                "remarks": kwargs["remarks"],
                "validity": "DAY",
                # The SDK turns exchangeUpdateTime into a datetime on REST reads and
                # leaves it as a string on the order WebSocket.
                "exchangeUpdateTime": datetime(2026, 12, 17, 10, 5, 30),
            }
        )
        return self.orders[-1]["id"]

    def get_order_details(self, order_id):
        assert order_id == self.orders[-1]["id"]
        return [self.orders[-1], self.orders[-1] | {"orderStatus": "PENDING"}]

    def cancel_order(self, order_id):
        assert order_id == self.orders[-1]["id"]
        self.orders[-1] |= {"orderStatus": "CANCELLED"}


def test_arrow_warms_placement_and_protective_cancel_workers_with_cpu_affinity(monkeypatch):
    workers = {}
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *_: FakeArrow())
    monkeypatch.setattr("app.brokers.arrow.pin_arrow_placement_worker",
                        lambda cpu: workers.update({current_thread().name: cpu}))
    monkeypatch.setattr(ArrowOrderSocket, "connect", lambda _: None)
    monkeypatch.setattr(ArrowOrderSocket, "disconnect", lambda _: None)

    async def scenario():
        broker = ArrowBroker("app", "token", "TRADER1", placement_cpu=1)
        await broker.start()
        try:
            assert workers == {
                "arrow-placement_0": 1, "arrow-placement_1": 1,
                "arrow-protective-cancel_0": 1, "arrow-protective-cancel_1": 1,
            }
        finally:
            await broker.stop()

    asyncio.run(scenario())


@pytest.mark.parametrize("filled", [0, 25])
@pytest.mark.parametrize("stream_update", [False, True])
def test_protective_arrow_cancel_confirms_from_stream_or_rest_and_preserves_fill_barrier(
    monkeypatch, filled, stream_update,
):
    sdk = FakeArrow()
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *_: sdk)
    broker = ArrowBroker("app", "token", "TRADER1")
    workers = []
    ack_release = Event()
    use_stream = stream_update and not filled

    def cancel(order_id):
        workers.append(current_thread().name)
        assert order_id == "target"
        if stream_update:
            broker._socket.on_order_update(order_row(order_id))
            if filled:
                # An out-of-order zero-fill update cannot erase a fill already seen.
                broker._socket.on_order_update(order_row(order_id) | {"cumulativeFillQty": 0})
            elif use_stream:
                assert ack_release.wait(5)

    def order_row(order_id):
        return {
            "id": order_id, "exchange": "NFO", "symbol": "NIFTY29DEC26C24000",
            "orderStatus": "CANCELLED", "transactionType": "S", "order": "LMT",
            "quantity": 65, "price": 300, "product": "I",
            "cumulativeFillQty": filled, "averagePrice": 300 if filled else 0,
        }

    def details(order_id):
        workers.append(current_thread().name)
        return [order_row(order_id)]

    monkeypatch.setattr(sdk, "cancel_order", cancel)
    monkeypatch.setattr(sdk, "get_order_details", details)
    record = AsyncMock(side_effect=lambda order, **_: order)
    monkeypatch.setattr(broker, "_record", record)

    async def scenario():
        broker._loop = asyncio.get_running_loop()
        return await asyncio.wait_for(
            broker.cancel_order("target", protective=True, on_confirmation_path=paths.append), timeout=2,
        )

    paths = []
    try:
        order = asyncio.run(scenario())
    finally:
        ack_release.set()
        broker._protective_cancel_executor.shutdown()
        broker._placement_executor.shutdown()

    assert order.filled_quantity == filled
    assert paths == ["stream" if use_stream else "rest"]
    assert len(workers) == (1 if use_stream else 2)
    assert all(name.startswith("arrow-protective-cancel_") for name in workers)
    assert not broker._protective_cancel_updates
    record.assert_awaited_once_with(order, wait_for_deferred=bool(filled))


def test_arrow_catalogue_warm_reads_skip_lock_but_new_session_refreshes(monkeypatch):
    sdk = FakeArrow()
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *_: sdk)
    broker = ArrowBroker("app", "token", "TRADER1")
    now = datetime(2026, 12, 21, 10)

    class SessionClock:
        @staticmethod
        def now(tz):
            return now.replace(tzinfo=tz)

    monkeypatch.setattr("app.brokers.arrow.datetime", SessionClock)
    monkeypatch.setattr("app.brokers.arrow.parse_contracts", lambda raw: {"raw": raw})

    async def scenario():
        nonlocal now
        warm = await broker._contracts()
        async with broker._catalogue_lock:
            assert await asyncio.wait_for(broker._contracts(), 1) is warm

        now += timedelta(days=1)
        monkeypatch.setattr(sdk, "get_instruments", lambda: b"next session")
        assert await broker._contracts() == {"raw": b"next session"}

    asyncio.run(scenario())


def test_arrow_tick_burst_yields_without_reordering_ticks(monkeypatch):
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *_: FakeArrow())
    broker = ArrowBroker("app", "token", "TRADER1")
    prices = []

    async def emit(symbol, price, **_):
        prices.append(price)

    monkeypatch.setattr(broker, "_emit_tick", emit)

    async def scenario():
        broker._loop = asyncio.get_running_loop()
        symbol = "NFO:NIFTY29DEC26C24000"
        broker._symbols.add(symbol)
        incoming = list(range(1, TICKS_PER_TURN * 2 + 1))
        for price in incoming:
            broker._dispatch_tick(symbol, price, monotonic_ns(), None)

        consumer = asyncio.create_task(broker._consume_ticks())
        try:
            await asyncio.sleep(0)
            assert prices == incoming[:TICKS_PER_TURN]
            await broker._ticks.join()
            assert prices == incoming
            assert broker._dropped_ticks == 0
        finally:
            consumer.cancel()
            await asyncio.gather(consumer, return_exceptions=True)

    asyncio.run(scenario())


def test_arrow_order_book_yields_to_a_cancel_stream_update(monkeypatch):
    monkeypatch.setattr(arrow, "new_client", lambda *_: FakeArrow())
    broker = ArrowBroker("app", "token", "TRADER1")
    parsed = []
    parse_order = arrow.parse_order
    row = {
        "id": "target", "exchange": "NFO", "symbol": "NIFTY29DEC26C24000",
        "orderStatus": "CANCELLED", "transactionType": "S", "order": "LMT",
        "quantity": 65, "price": 300, "product": "I", "cumulativeFillQty": 0,
    }
    rows = [row | {"id": str(i)} for i in range(arrow.ORDER_BOOK_ROWS_PER_TURN + 1)]

    def inspect_parse(item):
        parsed.append(item["id"])
        return parse_order(item)

    async def read(_method):
        broker._socket.on_order_update(row)
        return rows

    async def scenario():
        broker._loop = asyncio.get_running_loop()
        receive = broker._receive_order_update
        parsed_at_confirmation = []

        def inspect_receive(update):
            parsed_at_confirmation.append(len(parsed))
            receive(update)

        monkeypatch.setattr(broker, "_receive_order_update", inspect_receive)
        monkeypatch.setattr(broker, "_read", read)
        monkeypatch.setattr(arrow, "parse_order", inspect_parse)
        orders = await broker.get_orders()
        assert [order.id for order in orders] == [item["id"] for item in rows]
        assert parsed_at_confirmation == [arrow.ORDER_BOOK_ROWS_PER_TURN]
        assert broker._updates.get_nowait()["id"] == "target"

    asyncio.run(scenario())


def test_standalone_arrow_login_and_orders(client, monkeypatch):
    sdk = FakeArrow()
    guarded = registry.create_broker
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *args: sdk)
    monkeypatch.setattr(
        registry,
        "create_broker",
        lambda settings_, broker, *args, **kwargs: (
            create_broker if broker == "arrow" else guarded
        )(settings_, broker, *args, **kwargs),
    )
    monkeypatch.setattr(ArrowOrderSocket, "connect", lambda socket: socket.on_connect())
    monkeypatch.setattr(ArrowOrderSocket, "disconnect", lambda socket: None)
    assert sign_in(client).status_code == 303
    catalogue = client.get("/api/accounts/brokers").json()
    assert set(catalogue["arrow"]["credentials"]) == set(CREDENTIALS) | {
        "arrow_password",
        "totp_secret",
    }
    assert set(catalogue["arrow"]["optional_credentials"]) == {
        "arrow_password",
        "totp_secret",
    }
    response = client.post(
        "/api/accounts",
        json={"broker": "arrow", "label": "Arrow", "credentials": CREDENTIALS},
    )
    assert response.status_code == 201, response.text
    account_id = response.json()["id"]
    endpoint = f"/api/accounts/{account_id}"
    assert CREDENTIALS["app_secret"] not in response.text
    assert (
        client.get(endpoint + "/broker-login?redirect=false").json()["url"]
        == sdk.login_url()
    )
    callback = "/auth/arrow/callback"
    assert (
        client.get(
            callback, params={"request-token": "request-1", "checksum": "bad"}
        ).status_code
        == 400
    )
    assert sdk.exchanges == 0
    client.get(endpoint + "/broker-login?redirect=false")
    proof = hashlib.sha256(b"local-checksum:arrow-app:request-1").hexdigest()
    params = {"request-token": "request-1", "checksum": proof}
    assert client.get(callback, params=params).status_code == 200
    assert client.get(callback, params=params).status_code == 400
    assert sdk.exchanges == 1
    row = run(client, store.get_account, account_id)
    assert sdk.token not in row.access_token
    assert client.get(endpoint).json()["connection"]["broker"]["connected"]
    assert isinstance(runtime(client, account_id).service.broker, ArrowBroker)

    order = {
        "symbol": "NFO:NIFTY29DEC26C24000",
        "side": "BUY",
        "quantity": 65,
        "order_type": "LIMIT",
        "limit_price": 100.25,
        "product": "DELIVERY",
    }
    placed = client.post(endpoint + "/orders", json=order)
    assert placed.status_code == 201, placed.text
    placed = placed.json()
    assert len(placed["client_order_id"]) == 16
    assert sdk.calls[0]["price"] == 100.25
    assert str(sdk.calls[0]["exchange"]) == "NFO"
    assert str(sdk.calls[0]["product"]) == "M"
    assert sdk.calls[0]["remarks"] == placed["client_order_id"]
    duplicate = client.post(
        endpoint + "/orders",
        json=order | {"client_order_id": placed["client_order_id"]},
    )
    assert duplicate.json()["id"] == placed["id"]
    assert len(sdk.calls) == 1
    assert (
        client.post(endpoint + "/orders", json=order | {"quantity": 1}).status_code
        == 422
    )
    cancelled = client.delete(endpoint + f"/orders/{placed['id']}")
    assert cancelled.json()["status"] == "CANCELLED"

    async def read_postbacks():
        accounts = client.app.state.accounts
        if accounts._arrow_postbacks:
            await asyncio.wait_for(wakeup.wait(), timeout=3)
        return checks

    async def resync():
        checks.append(account_id)
        wakeup.set()

    wakeup = asyncio.Event()
    checks = []
    monkeypatch.setattr(runtime(client, account_id).service, "resync", resync)
    path = catalogue["arrow"]["postback_path"]
    assert client.get(path).status_code == 200
    assert client.head(path).status_code == 200
    assert client.post(path + "bad", json=order).status_code == 404
    assert checks == []
    for _ in range(2):
        assert (
            client.post(
                path, json={"orderNo": "forged", "orderStatus": "COMPLETE"}
            ).status_code
            == 200
        )
    assert run(client, read_postbacks) == [account_id]
    assert len(sdk.calls) == 1


def test_arrow_hft_resolves_its_own_exchange_ids(monkeypatch):
    sdk = FakeArrow()
    monkeypatch.setattr("app.brokers.arrow.new_client", lambda *args: sdk)
    broker = ArrowBroker("app", "token", "TRADER1")
    symbols = {"NSE:SBIN-EQ", "NFO:NIFTY29DEC26C24000", "NSE:NIFTY50-INDEX", "BSE:SBIN"}
    assert asyncio.run(broker._resolve(symbols)) == {
        "NSE:SBIN-EQ": (0, 3045),
        "NFO:NIFTY29DEC26C24000": (1, 48704),
        "NSE:NIFTY50-INDEX": (1, 26000),
        "BSE:SBIN": (2, 500112),
    }
    assert parse_contracts(CATALOGUE)["NFO:NIFTY29DEC26C24000"].strike == 24_000
