"""Standalone Arrow brokerage through the official Python SDK."""

import asyncio
import csv
import io
import logging
import re
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import partial
from math import isfinite
from threading import Barrier, current_thread
from time import monotonic_ns
from zoneinfo import ZoneInfo

from pyarrow_client import (
    ArrowClient, ConnectionConfig, Exchange, OrderStream, OrderType as ArrowOrderType,
    ProductType, QuoteMode, Retention, TransactionType, Variety,
)
from pyarrow_client.exceptions import DataException, GeneralException

from app.brokers.arrow_depth import ArrowDepthFeed, VerifiedArrowSocket
from app.brokers.base import (
    Broker, Candle, Depth, Instrument, MissingCredentials, OptionContract, OptionGreeks, OrderError, RequestPermit, Resolution,
)
from app.core.execution_affinity import pin_arrow_placement_worker
from app.core.ratelimit import RateLimiter
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Position, Product, Side, _now, moves_backwards

log = logging.getLogger(__name__)
PLACEMENT_WORKERS = 2
TICKS_PER_TURN = 8
ORDER_BOOK_ROWS_PER_TURN = 32
IST = ZoneInfo("Asia/Kolkata")
SEGMENTS = {
    "NSECM": (Exchange.NSE, 0),
    "NSEFO": (Exchange.NFO, 1),
    "BSECM": (Exchange.BSE, 2),
    "BSEFO": (Exchange.BFO, 3),
    "MCXFO": (Exchange.MCXFO, None),
    "NSEIDX": (Exchange.INDEX, 1),
    "BSEIDX": (Exchange.INDEX, 2),
}
ORDER_TYPES = {
    OrderType.MARKET: ArrowOrderType.MARKET,
    OrderType.LIMIT: ArrowOrderType.LIMIT,
    OrderType.SL: ArrowOrderType.STOP_LOSS_LIMIT,
    OrderType.SL_M: ArrowOrderType.STOP_LOSS_MARKET,
}
ORDER_TYPES_FROM_ARROW = {str(value): key for key, value in ORDER_TYPES.items()}
PRODUCTS = {"I": Product.INTRADAY, "C": Product.DELIVERY, "M": Product.DELIVERY}
STATUSES = {
    "PENDING": OrderStatus.OPEN, "OPEN": OrderStatus.OPEN,
    "TRIGGER_PENDING": OrderStatus.OPEN, "PARTIALLY_FILLED": OrderStatus.OPEN,
    "COMPLETE": OrderStatus.FILLED, "FILLED": OrderStatus.FILLED,
    "CANCELLED": OrderStatus.CANCELLED, "CANCELED": OrderStatus.CANCELLED,
    "REJECTED": OrderStatus.REJECTED, "EXPIRED": OrderStatus.CANCELLED,
}


class ArrowOrderSocket(VerifiedArrowSocket, OrderStream):
    pass


@dataclass
class ProtectiveCancel:
    ready: asyncio.Future[None]
    observed: Order | None = None

    def wake(self) -> None:
        if not self.ready.done():
            self.ready.set_result(None)

    def request_finished(self, pending: asyncio.Future) -> None:
        if not pending.cancelled():
            pending.exception()  # The stream can have confirmed the cancel before this reply.
        self.wake()


@dataclass(frozen=True)
class Contract:
    instrument: Instrument
    exchange: Exchange
    segment: str
    hft_segment: int | None
    exchange_id: int
    root: str
    lot: int
    tick: float
    expiry: date | None
    option_type: str
    strike: float


def parse_contracts(raw: bytes | str) -> dict[str, Contract]:
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw.lstrip("\ufeff")
    result = {}
    for row in csv.DictReader(io.StringIO(text)):
        segment = row["ExchSeg"]
        if segment not in SEGMENTS:
            continue
        exchange, hft_segment = SEGMENTS[segment]
        native = row["TradingSymbol"] or row["Symbol"]
        option_type = row["OptionType"]
        kind = ("index" if exchange == Exchange.INDEX else "option" if option_type in {"CE", "PE"}
                else "future" if row["Segment"] == "FO" else "stock")
        if not native:
            continue
        # Keep the app's existing NIFTY spot symbol usable on Arrow accounts.
        if segment == "NSEIDX" and native.upper() == "NIFTY 50":
            symbol = "NSE:NIFTY50-INDEX"
        elif kind == "index":
            symbol = f"{row['Exchange']}:{native.upper().replace(' ', '')}-INDEX"
        else:
            symbol = f"{exchange}:{native}"
        root = row["Underlying"] or ("NIFTY" if symbol == "NSE:NIFTY50-INDEX" else row["Symbol"])
        try:
            expiry = datetime.strptime(row["Expiry"], "%d-%b-%Y").date() if row["Expiry"] else None
            name = f"{root} Futures {expiry:%d %b %Y}" if kind == "future" and expiry else row["FullName"] or native
            result[symbol] = Contract(
                Instrument(symbol, native, name, kind),
                exchange, segment, hft_segment, int(row["ExchangeID"]), root,
                int(row["LotSize"] or 0), float(row["TickSize"] or 0),
                expiry,
                option_type, float(row["StrikePrice"] or 0),
            )
        except (TypeError, ValueError):
            continue
    if not result:
        raise OrderError("Arrow returned an empty instrument catalogue")
    return result


def new_client(app_id: str, token: str = "") -> ArrowClient:
    client = ArrowClient(app_id=app_id, pool_config={"max_retries": 0})
    if token:
        client.set_token(token)
    return client


def check_identity(client: ArrowClient, user_id: str) -> None:
    profile = client.get_user_details()
    if str(profile.get("id") or profile.get("userID") or "").upper() != user_id.upper():
        raise MissingCredentials("This Arrow login belongs to a different user ID")


def timestamp(value) -> datetime | None:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=IST)
    if not value:
        return None
    dt = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=IST)


def parse_order(row: dict) -> Order:
    status = STATUSES[str(row["orderStatus"]).upper().replace(" ", "_")]
    kind = ORDER_TYPES_FROM_ARROW[row["order"]]
    filled = int(row["cumulativeFillQty"])
    price = float(row.get("price") or 0)
    trigger = float(row.get("orderTriggerPrice") or 0)
    stamp = timestamp(row.get("requestTime") or row.get("timeStamp") or row.get("orderTime"))
    if filled and not float(row.get("averagePrice") or 0) > 0:
        raise ValueError("Arrow reported a fill without an average price")
    return Order(
        id=str(row["id"]), client_order_id=row.get("remarks") or None,
        symbol=f"{row['exchange']}:{row['symbol']}",
        side={"B": Side.BUY, "S": Side.SELL}[row["transactionType"]], quantity=int(row["quantity"]),
        status=status, order_type=kind, limit_price=(price or None) if kind in {OrderType.LIMIT, OrderType.SL} else None,
        trigger_price=(trigger or None) if kind in {OrderType.SL, OrderType.SL_M} else None,
        product=PRODUCTS[row["product"]], filled_quantity=filled,
        filled_price=float(row["averagePrice"]) if filled else None, reason=row.get("rejectReason") or None,
        created_at=stamp or _now(), broker_event_at=timestamp(row.get("exchangeUpdateTime")),
        exchange_order_id=row.get("exchangeOrderID") or None,
    )


class ArrowBroker(Broker):
    reports_position_products = True
    client_order_id_length = 16
    check_broker_order_tags = True

    def __init__(
        self, app_id: str, token: str, user_id: str, *, default_product: str = "INTRADAY",
        placement_cpu: int | None = None,
    ) -> None:
        super().__init__()
        if not token:
            raise MissingCredentials("Log in to Arrow for this account")
        self._client = new_client(app_id, token)
        self._user_id = user_id
        self._default_product = Product(default_product)
        self._catalogue: dict[str, Contract] = {}
        self._catalogue_session = None
        self._catalogue_lock = asyncio.Lock()
        self._market_limit = RateLimiter(8, rolling_limits=((1, 10, 0),))
        self._history_limit = RateLimiter(4, rolling_limits=((1, 5, 0),))
        # Leave room for two order actions (e.g. simultaneous CE and PE exits) when
        # order-book polling is busy. All requests still share Arrow's 10/s ceiling.
        self._order_limit = RateLimiter(10, rolling_limits=((1, 10, 2),))
        self._placement_executor = ThreadPoolExecutor(
            max_workers=PLACEMENT_WORKERS, thread_name_prefix="arrow-placement",
            initializer=pin_arrow_placement_worker if placement_cpu is not None else None,
            initargs=(placement_cpu,),
        )
        # A confirmed target can release its stop while the cancel HTTP reply
        # is still pending. Keep those requests out of the placement pool.
        self._protective_cancel_executor = ThreadPoolExecutor(
            max_workers=PLACEMENT_WORKERS, thread_name_prefix="arrow-protective-cancel",
            initializer=pin_arrow_placement_worker if placement_cpu is not None else None,
            initargs=(placement_cpu,),
        )
        self._symbols: set[str] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._updates: asyncio.Queue[dict] = asyncio.Queue()
        self._ticks: asyncio.Queue[tuple[str, float, int, int | None, int | None]] = asyncio.Queue(maxsize=2048)
        self._dropped_ticks = 0
        self._tasks: list[asyncio.Task] = []
        self._order_connected = False
        self._depth = ArrowDepthFeed(app_id, token, self._resolve, self._on_tick)
        self._socket = ArrowOrderSocket(ConnectionConfig(appID=app_id, token=token))
        self._protective_cancel_updates: dict[str, ProtectiveCancel] = {}
        self._socket.on_order_update = lambda row: self._schedule(self._receive_order_update, row)
        self._socket.on_connect = lambda: self._schedule(self._order_connection, True)
        self._socket.on_disconnect = lambda: self._schedule(self._order_connection, False)
        self._socket.on_error = lambda _: self._schedule(self._order_connection, False)
        self._ever_connected = False
        self._resync_task: asyncio.Task | None = None
        self._unknown_tags: set[str] = set()

    def _schedule(self, callback, *args) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(callback, *args)

    async def _read(self, method, *args, executor: ThreadPoolExecutor | None = None, **kwargs):
        try:
            if executor is not None:
                return await asyncio.get_running_loop().run_in_executor(
                    executor, copy_context().run, partial(method, *args, **kwargs),
                )
            return await asyncio.to_thread(method, *args, **kwargs)
        except Exception:
            raise OrderError("Arrow could not complete this lookup") from None

    async def _queue_write(
        self, method, *, executor: ThreadPoolExecutor | None = None,
        on_request_started: Callable[[str, int], None] | None = None,
        before_queue: Callable[[], None] | None = None, **kwargs,
    ) -> asyncio.Future:
        await self._order_limit.acquire(priority=True)
        if before_queue is not None:
            before_queue()

        def send():
            if on_request_started is not None:
                on_request_started(current_thread().name, monotonic_ns())
            return method(**kwargs)

        return asyncio.get_running_loop().run_in_executor(executor, copy_context().run, send)

    async def _write_result(self, pending: asyncio.Future):
        try:
            return await pending
        except GeneralException as error:
            if getattr(error, "code", 0) in {400, 401, 403, 404, 422, 429}:
                if "unregistered ip" in error.message.lower():
                    raise OrderError("Arrow requires the backend's outbound static IP on your developer app") from None
                raise OrderError("Arrow refused the order request. Check its fields and your session.") from None
            raise ConnectionError("Arrow order outcome is unknown. Check the order book before retrying.") from None
        except Exception:
            raise ConnectionError("Arrow order outcome is unknown. Check the order book before retrying.") from None

    async def _write(self, method, **kwargs):
        return await self._write_result(await self._queue_write(method, **kwargs))

    async def start(self) -> None:
        try:
            await asyncio.to_thread(check_identity, self._client, self._user_id)
        except MissingCredentials:
            self._client.req_session.close()
            raise
        except Exception:
            self._client.req_session.close()
            raise MissingCredentials("Arrow could not validate your session. Log in again.") from None
        self._loop = asyncio.get_running_loop()
        # Start every placement thread before this account can accept a signal.
        executors = (self._placement_executor, self._protective_cancel_executor)
        ready = Barrier(PLACEMENT_WORKERS * len(executors), timeout=5)
        try:
            await asyncio.gather(*(
                self._loop.run_in_executor(executor, ready.wait)
                for executor in executors
                for _ in range(PLACEMENT_WORKERS)
            ))
        except BaseException:
            for executor in executors:
                executor.shutdown(wait=False, cancel_futures=True)
            self._client.req_session.close()
            raise
        self._tasks = [asyncio.create_task(self._consume_orders()), asyncio.create_task(self._consume_ticks())]
        self._socket.connect()

    async def stop(self) -> None:
        # Let placement calls finish before closing the SDK session or draining updates.
        executors = (self._placement_executor, self._protective_cancel_executor)
        for executor in executors:
            executor.shutdown(wait=False)
        await asyncio.gather(*(asyncio.to_thread(executor.shutdown) for executor in executors))
        self._loop = None
        self._symbols.clear()
        await self._depth.stop()
        await asyncio.to_thread(self._socket.disconnect)
        # Apply received order updates before surrendering this account's ledger.
        await self._drain_order_updates(timeout=5)
        try:
            await asyncio.wait_for(self._updates.join(), timeout=5)
        except TimeoutError:
            log.warning("Timed out draining Arrow order updates")
        tasks = self._tasks + ([self._resync_task] if self._resync_task is not None else [])
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.to_thread(self._client.req_session.close)

    def _order_connection(self, connected: bool) -> None:
        if self._loop is None:
            return
        self._order_connected = connected
        self.stream_error = None if connected else "Arrow order updates disconnected"
        if connected:
            if self._ever_connected and (self._resync_task is None or self._resync_task.done()):
                self._resync_task = asyncio.create_task(self._emit_reconnect())
            self._ever_connected = True

    def _receive_order_update(self, row: dict) -> None:
        order_id = str(row.get("id", ""))
        if (cancel := self._protective_cancel_updates.get(order_id)) is not None:
            try:
                order = parse_order(row)
            except (KeyError, TypeError, ValueError):
                pass  # The regular stream consumer reports invalid updates.
            else:
                previous = cancel.observed or self._orders.get(order_id)
                if previous is None or not moves_backwards(
                    previous.status, previous.filled_quantity, order.status, order.filled_quantity,
                ):
                    cancel.observed = order
                    if order.status == OrderStatus.CANCELLED and order.filled_quantity == 0:
                        cancel.wake()
        self._updates.put_nowait(row)

    async def _consume_orders(self) -> None:
        while True:
            row = await self._updates.get()
            try:
                await self._record(parse_order(row))
            except (KeyError, TypeError, ValueError):
                log.warning("Arrow order update could not be interpreted; order book reconciliation required")
            except Exception:
                log.exception("Could not apply an Arrow order update")
            finally:
                self._updates.task_done()

    def _on_tick(self, symbol: str, price: float, received: int, traded: int | None, volume: int | None = None) -> None:
        self._schedule(self._dispatch_tick, symbol, price, received, traded, volume)

    def _dispatch_tick(self, symbol: str, price: float, received: int, traded: int | None, volume: int | None = None) -> None:
        if self._loop is None or symbol not in self._symbols:
            return
        if self._ticks.full():
            self._ticks.get_nowait()
            self._ticks.task_done()
            self._dropped_ticks += 1
        self._ticks.put_nowait((symbol, price, received, traded, volume))

    async def _consume_ticks(self) -> None:
        processed = 0
        while True:
            symbol, price, received, traded, volume = await self._ticks.get()
            try:
                if symbol in self._symbols and monotonic_ns() - received <= 1_000_000_000:
                    await self._emit_tick(symbol, price, received_ns=received, traded_epoch=traded, traded_volume=volume)
            except Exception:
                log.exception("Could not dispatch Arrow tick")
            finally:
                self._ticks.task_done()
            if self._ticks.empty():
                processed = 0
            else:
                processed += 1
                if processed == TICKS_PER_TURN:
                    # A nonempty queue can otherwise keep the ready strategy tasks waiting.
                    processed = 0
                    await asyncio.sleep(0)

    async def subscribe(self, symbols: list[str]) -> None:
        self._symbols.update(symbols)
        self._depth.watch(self._symbols)

    async def unsubscribe(self, symbols: list[str]) -> None:
        self._symbols.difference_update(symbols)
        self._depth.watch(self._symbols)

    def health(self) -> dict:
        return super().health() | {"arrow_depth": self._depth.health(), "order_stream_connected": self._order_connected,
                                   "dropped_ticks": self._dropped_ticks}

    def _download_catalogue(self):
        try:
            return self._client.get_instruments()
        except DataException as error:
            if not error.message.startswith("Unknown Content-Type (text/"):
                raise
            # SDK 1.10.0 rejects CSV served with a text content type.
            response = self._client.req_session.get(
                "https://edge.arrow.trade/all", timeout=self._client.timeout, allow_redirects=False,
                headers={"appID": self._client.app_id, "token": self._client.get_token()},
            )
            response.raise_for_status()
            return response.content

    async def _contracts(self) -> dict[str, Contract]:
        session = (datetime.now(IST) - timedelta(hours=8)).date()
        if self._catalogue_session == session:
            return self._catalogue
        async with self._catalogue_lock:
            if self._catalogue_session != session:
                raw = await self._read(self._download_catalogue)
                self._catalogue = await asyncio.to_thread(parse_contracts, raw)
                self._catalogue_session = session
            return self._catalogue

    async def _resolve(self, symbols: set[str]) -> dict[str, tuple[int, int]]:
        if not symbols:
            return {}
        contracts = await self._contracts()
        return {
            symbol: (contract.hft_segment, contract.exchange_id)
            for symbol in symbols if (contract := contracts.get(symbol)) is not None
            and contract.hft_segment is not None and contract.exchange_id > 0
        }

    async def _instrument(self, symbol: str) -> Contract:
        contract = (await self._contracts()).get(symbol)
        if contract is None:
            raise OrderError(f"Unknown Arrow instrument {symbol}")
        return contract

    async def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        return [row.instrument for row in (await self._contracts()).values()
                if (row.segment.startswith(exchange.upper()) or exchange == "NSE" and row.segment.startswith("BSE"))
                and row.instrument.kind in {"stock", "index"}]

    async def get_future_instruments(self) -> list[Instrument]:
        return [row.instrument for row in (await self._contracts()).values() if row.instrument.kind == "future"]

    async def get_option_catalogue(self) -> dict[str, list[OptionContract]]:
        out: dict[str, list[OptionContract]] = {}
        for row in (await self._contracts()).values():
            if row.instrument.kind == "option" and row.expiry is not None:
                out.setdefault(row.root, []).append(
                    OptionContract(row.instrument.symbol, row.option_type, row.strike, row.expiry, row.lot))
        return out

    async def get_option_contracts(self, underlying: str) -> list[OptionContract]:
        row = await self._instrument(underlying)
        return (await self.get_option_catalogue()).get(row.root, [])

    async def get_option_greeks(
        self, underlying: str, expiry: date, strike_count: int = 50,
        *, request_permit: RequestPermit | None = None,
    ) -> list[OptionGreeks]:
        root = await self._instrument(underlying)
        name = root.root if root.exchange == Exchange.INDEX else root.instrument.ticker
        params = {"underlying": name, "exchange": str(root.exchange), "count": str(strike_count),
                  "expiry": expiry.strftime("%d-%b-%Y").upper(), "greeks": True}
        contracts = await self._contracts()
        await self._market_limit.acquire()
        if request_permit is not None:
            await request_permit()
        # SDK 1.10.0 does not expose the documented greeks flag on get_option_chain().
        rows = await self._read(self._client._post, self._client._routes.OPTION_CHAIN, params=params)
        result = []
        for row in rows:
            segment = SEGMENTS.get(row.get("segment"))
            if segment is None:
                continue
            symbol = f"{segment[0]}:{row.get('symbol')}"
            contract = contracts.get(symbol)
            if contract is None or contract.expiry != expiry or contract.option_type not in {"CE", "PE"}:
                continue
            values = row.get("greeks") or {}
            delta = float(values.get("delta") or 0)
            if not 0 < abs(delta) <= 1:
                continue
            result.append(OptionGreeks(
                symbol, contract.option_type, contract.strike, expiry, delta,
                gamma=float(values["gamma"]) if values.get("gamma") else None,
                vega=float(values["vega"]) if values.get("vega") else None,
                theta=float(values["theta"]) if values.get("theta") else None,
                iv=float(values["iv"]) * 100 if values.get("iv") else None,
            ))
        return result

    async def get_tick_size(self, symbol: str) -> float | None:
        return (await self._instrument(symbol)).tick or None

    async def get_lot_size(self, symbol: str) -> int | None:
        return (await self._instrument(symbol)).lot or None

    def stream_depth_snapshot(self, symbol: str, *, max_age: float | None = None) -> Depth | None:
        return self._depth.snapshot(symbol, min(1.0, max_age) if max_age is not None else 1.0)

    def stream_index_snapshot(self, symbol: str) -> tuple[float, int] | None:
        return self._depth.index_snapshot(symbol)

    async def _quote(self, contract: Contract, mode: QuoteMode) -> dict:
        await self._market_limit.acquire()
        return await self._read(self._client.get_quote, mode, contract.instrument.ticker, contract.exchange)

    async def get_depth(self, symbol: str, *, stream_max_age: float | None = None) -> Depth | None:
        if depth := self.stream_depth_snapshot(symbol, max_age=stream_max_age):
            return depth
        quote = await self._quote(await self._instrument(symbol), QuoteMode.FULL)
        bid = next((level for level in quote.get("bids", []) if float(level["price"]) > 0), {})
        ask = next((level for level in quote.get("asks", []) if float(level["price"]) > 0), {})
        if not bid and not ask:
            return None
        return Depth(float(bid.get("price", 0)) / 100, float(ask.get("price", 0)) / 100, source="rest",
                     bid_quantity=bid.get("quantity"), ask_quantity=ask.get("quantity"))

    async def _prices(self, symbols: list[str], *, key: str, mode: QuoteMode) -> dict[str, float]:
        contracts = await self._contracts()
        found = {}
        for symbol in dict.fromkeys(symbols):
            if contract := contracts.get(symbol):
                quote = await self._quote(contract, mode)
                if price := float(quote.get(key) or 0):
                    found[symbol] = price / 100
        return found

    async def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        return await self._prices(symbols, key="ltp", mode=QuoteMode.LTP)

    async def get_session_opens(self, symbols: list[str]) -> dict[str, float]:
        return await self._prices(symbols, key="open", mode=QuoteMode.OHLCV)

    async def get_history(self, symbol: str, resolution: Resolution, start: date, end: date) -> list[Candle]:
        row = await self._instrument(symbol)
        query = {"symbol": row.instrument.ticker if row.exchange == Exchange.INDEX else row.root}
        if row.expiry is not None:
            query = {"underlying": row.root, "expiry": row.expiry.strftime("%d-%b-%Y"),
                     "option_type": row.option_type or "XX"}
            if row.instrument.kind == "option":
                query["strike"] = round(row.strike * 100)
        await self._history_limit.acquire()
        rows = await self._read(
            self._client.historical_data, row.segment, "day" if resolution == "D" else "min",
            f"{start}T00:00:00", f"{end}T23:59:59", **query,
        )
        candles = rows.get("candles", []) if isinstance(rows, dict) else rows
        return sorted(
            (Candle(timestamp(t), o / 100, h / 100, l / 100, c / 100, v)
             for t, o, h, l, c, v, *_ in candles),
            key=lambda candle: candle.start,
        )

    async def place_order(
        self, req: PlaceOrder, *, on_request_started: Callable[[str, int], None] | None = None,
        wait_for_order_record: bool = True,
    ) -> Order:
        result = await self.queue_placement(
            req, on_request_started=on_request_started, wait_for_order_record=wait_for_order_record,
        )
        return await result

    async def queue_placement(
        self, req: PlaceOrder, *, on_request_started: Callable[[str, int], None] | None = None,
        before_queue: Callable[[], None] | None = None, wait_for_order_record: bool = True,
    ) -> Awaitable[Order]:
        """Run adapter admission and enqueue the SDK call before returning its completion."""
        contract = await self._instrument(req.symbol)
        if contract.exchange == Exchange.INDEX:
            raise OrderError("Arrow indices cannot be traded")
        if contract.lot < 1 or req.quantity % contract.lot:
            raise OrderError(f"Arrow requires a quantity in multiples of {contract.lot} for {req.symbol}")
        tag = req.client_order_id
        if tag is not None and len(tag) > self.client_order_id_length:
            raise OrderError("Arrow client order IDs can contain up to 16 letters or digits")
        if tag and tag in self._unknown_tags:
            raise ConnectionError("A previous Arrow submission with this ID is still unconfirmed")
        product = req.product or self._default_product
        arrow_product = (ProductType.MIS if product == Product.INTRADAY else
                         ProductType.NRML if contract.expiry is not None else ProductType.CNC)
        if tag:
            self._unknown_tags.add(tag)
        try:
            pending = await self._queue_write(
                self._client.place_order, exchange=contract.exchange, symbol=contract.instrument.ticker,
                quantity=req.quantity, disclosed_quantity=0, product=arrow_product,
                order_type=ORDER_TYPES[req.order_type], variety=Variety.REGULAR,
                transaction_type=TransactionType.BUY if req.side == Side.BUY else TransactionType.SELL,
                price=req.limit_price or 0, trigger_price=req.trigger_price, validity=Retention.DAY,
                remarks=tag, mpp=req.order_type == OrderType.MARKET,
                executor=self._placement_executor, on_request_started=on_request_started,
                before_queue=before_queue,
            )
        except (OrderError, asyncio.CancelledError):
            self._unknown_tags.discard(tag)
            raise

        return self._complete_placement(req, pending, product, wait_for_order_record)

    async def _complete_placement(
        self, req: PlaceOrder, pending: asyncio.Future, product: Product, wait_for_order_record: bool,
    ) -> Order:
        tag = req.client_order_id
        try:
            order_id = await self._write_result(pending)
        except OrderError:
            self._unknown_tags.discard(tag)
            raise
        if not order_id:
            raise ConnectionError("Arrow acknowledged the request without an order ID. Check the order book.")
        self._unknown_tags.discard(tag)
        return await self._record(Order(
            id=str(order_id), client_order_id=tag, symbol=req.symbol, side=req.side, quantity=req.quantity,
            order_type=req.order_type, product=product, limit_price=req.limit_price, trigger_price=req.trigger_price,
            broker_response_at=_now(), broker_response_ns=monotonic_ns(),
        ), wait_for_deferred=wait_for_order_record)

    @staticmethod
    def _validate_order_id(order_id: str) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", order_id):
            raise OrderError("Invalid Arrow order ID")

    async def _order_row(self, order_id: str, *, executor: ThreadPoolExecutor | None = None) -> dict:
        self._validate_order_id(order_id)
        await self._order_limit.acquire(priority=True)
        rows = await self._read(self._client.get_order_details, order_id, executor=executor)
        if not rows:
            raise OrderError("Arrow order not found")
        # Arrow returns the order's event history newest first.
        return rows[0]

    async def cancel_order(
        self, order_id: str, *, protective: bool = False,
        on_confirmation_path: Callable[[str], None] | None = None,
    ) -> Order:
        self._validate_order_id(order_id)
        executor = self._protective_cancel_executor if protective else None
        cancel = None
        if protective and order_id not in self._protective_cancel_updates:
            cancel = ProtectiveCancel(asyncio.get_running_loop().create_future())
            self._protective_cancel_updates[order_id] = cancel
        try:
            pending = await self._queue_write(self._client.cancel_order, order_id=order_id, executor=executor)
            if cancel is not None:
                pending.add_done_callback(cancel.request_finished)
                await cancel.ready
            streamed = cancel.observed if cancel is not None else None
            known = self._orders.get(order_id)
            if (streamed is not None and streamed.status == OrderStatus.CANCELLED and streamed.filled_quantity == 0
                    and (known is None or known.filled_quantity == 0)):
                # The stream confirms the exact target is terminal. The HTTP reply adds
                # no protection here and may still be waiting on the SDK or the event loop.
                order = streamed
                if on_confirmation_path is not None:
                    on_confirmation_path("stream")
            else:
                await self._write_result(pending)
                if on_confirmation_path is not None:
                    on_confirmation_path("rest")
                order = parse_order(await self._order_row(order_id, executor=executor))
                known = self._orders.get(order_id)
        finally:
            if cancel is not None:
                self._protective_cancel_updates.pop(order_id)
        # Only a confirmed zero-fill cancellation can release the target before ledger delivery.
        # A fill racing the cancel retains the ordinary durability barrier.
        defer_record = (protective and order.id == order_id
                        and order.status == OrderStatus.CANCELLED and order.filled_quantity == 0
                        and (known is None or known.filled_quantity == 0))
        return await self._record(order, wait_for_deferred=not defer_record)

    async def modify_order(self, order_id: str, limit_price: float) -> Order:
        row = await self._order_row(order_id)
        order = parse_order(row)
        if order.order_type not in {OrderType.LIMIT, OrderType.SL} or order.status != OrderStatus.OPEN:
            raise OrderError("Only an open Arrow limit or stop-limit order can be repriced")
        await self._write(
            self._client.modify_order, order_id=order_id, exchange=Exchange(row["exchange"]),
            quantity=order.quantity, symbol=row["symbol"], price=limit_price,
            disclosed_qty=int(row.get("disclosedQty") or 0), product=ProductType(row["product"]),
            transaction_type=TransactionType(row["transactionType"]), order_type=ORDER_TYPES[order.order_type],
            validity=Retention(row["validity"]), remarks=order.client_order_id, trigger_price=order.trigger_price,
        )
        return await self._record(parse_order(await self._order_row(order_id)))

    async def get_orders(self) -> list[Order]:
        await self._order_limit.acquire()
        rows = await self._read(self._client.get_order_book)
        orders = []
        try:
            for index, row in enumerate(rows):
                if index and index % ORDER_BOOK_ROWS_PER_TURN == 0:
                    # A large background snapshot can arrive alongside a stop confirmation.
                    await asyncio.sleep(0)
                orders.append(parse_order(row))
        except (KeyError, TypeError, ValueError):
            raise OrderError("Arrow sent an unrecognized order book response") from None
        self._unknown_tags.difference_update(order.client_order_id for order in orders)
        return orders

    async def get_positions(self) -> list[Position]:
        rows = await self._read(self._client.get_positions)
        return [Position(symbol=f"{row['exchange']}:{row['symbol']}", quantity=int(row["qty"]),
                         avg_price=float(row["avgPrice"] or 0), product=PRODUCTS[row["product"]])
                for row in rows if int(row["qty"])]

    async def get_position_quantity(self, symbol: str, product: Product) -> int:
        rows = await self._read(self._client.get_positions)
        matches = [row for row in rows if f"{row['exchange']}:{row['symbol']}" == symbol]
        if any(int(row["qty"]) and row["product"] not in PRODUCTS for row in matches):
            raise OrderError(f"Arrow position product is unknown for {symbol}")
        quantities = [int(row["qty"]) for row in matches if PRODUCTS.get(row["product"]) == product]
        if len(quantities) > 1:
            raise OrderError(f"Ambiguous Arrow {product.value} position for {symbol}")
        return quantities[0] if quantities else 0

    async def get_funds(self) -> dict:
        result = await self._read(self._client.get_user_limits)
        margin = result.get("margin", {})
        limits = {}
        # Arrow also includes structured margin breakdowns. This endpoint exposes scalar totals.
        for key, value in margin.items():
            if type(value) not in (int, float, str) or value == "":
                continue
            try:
                amount = float(value)
            except (ValueError, OverflowError):
                continue
            if isfinite(amount):
                limits[key] = amount
        return {"cash": limits.get("usableMargin"), "limits": limits}
