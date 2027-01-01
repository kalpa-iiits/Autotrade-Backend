"""Zerodha Kite Connect broker: orders via the Kite REST API, ticks and order updates via the
Kite WebSocket.

REST calls use the official kiteconnect SDK (synchronous, so they go through
asyncio.to_thread). The SDK's KiteTicker runs on Twisted, whose reactor cannot be
restarted after the daily re-login, so the WebSocket is a small asyncio client here
speaking the same protocol: JSON text frames for control and order updates, binary
frames for ticks.
"""

import asyncio
import json
import logging
import re
import struct
from collections.abc import Iterator
from dataclasses import replace
from datetime import date, datetime, time
from time import monotonic, monotonic_ns
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from kiteconnect import KiteConnect, KiteTicker
from kiteconnect.exceptions import KiteException
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from app.brokers.base import Broker, Candle, Depth, Instrument, MissingCredentials, OptionContract, OrderError, Resolution
from app.core.db import utcnow
from app.orders.schemas import Order, OrderStatus, OrderType, PlaceOrder, Position, Product, Side

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
KITE_WS_URL = "wss://ws.kite.trade"
RECONNECT_DELAY = 1.0  # pause after a dropped connection before reconnecting
VARIETY = "regular"
LIVE_BBO_MAX_AGE = 1.0

KITE_STATUS = {
    "COMPLETE": OrderStatus.FILLED,
    "CANCELLED": OrderStatus.CANCELLED,
    "CANCELLED AMO": OrderStatus.CANCELLED,
    "REJECTED": OrderStatus.REJECTED,
}  # everything else (OPEN, TRIGGER PENDING, ... PENDING) is still open
KITE_PRODUCTS = {"MIS": Product.INTRADAY, "CNC": Product.DELIVERY, "NRML": Product.DELIVERY}

_SEGMENT = KiteTicker.EXCHANGE_MAP


# Kite index names whose options trade under a shorter name.
KITE_INDEX_OPTIONS = {"NIFTY 50": "NIFTY", "NIFTY BANK": "BANKNIFTY", "NIFTY FIN SERVICE": "FINNIFTY",
                      "NIFTY MID SELECT": "MIDCPNIFTY"}


def split_symbol(symbol: str) -> tuple[str, str]:
    """"NSE:SBIN" -> ("NSE", "SBIN")."""
    exchange, sep, tradingsymbol = symbol.partition(":")
    if not sep or not exchange or not tradingsymbol:
        raise OrderError(f"Zerodha symbols look like EXCHANGE:TRADINGSYMBOL, e.g. NSE:SBIN (got {symbol!r})")
    return exchange.upper(), tradingsymbol


def _product(req: PlaceOrder, exchange: str, default: str) -> str:
    if req.product == Product.INTRADAY:
        return "MIS"
    if req.product == Product.DELIVERY:
        return "NRML" if exchange in ("NFO", "BFO", "MCX", "CDS") else "CNC"
    return default


def _market_ticks(frame: bytes) -> Iterator[tuple[int, float, Depth | None, int | None]]:
    """Decode Kite packets, including the first bid and offer in full-mode packets."""
    if len(frame) < 2:  # 1-byte heartbeat
        return
    (count,) = struct.unpack_from(">H", frame)
    pos = 2
    for _ in range(count):
        if pos + 2 > len(frame):
            break
        (length,) = struct.unpack_from(">H", frame, pos)
        pos += 2
        if pos + length > len(frame):
            break
        packet = pos
        pos += length
        if length < 8:
            continue
        token, raw_price = struct.unpack_from(">II", frame, packet)
        segment = token & 0xFF
        if segment == _SEGMENT["cds"]:
            divisor = 10_000_000.0
        elif segment in (_SEGMENT["bcd"], _SEGMENT["nco"]):
            divisor = 10_000.0
        else:
            divisor = 100.0
        depth = None
        traded_epoch = None
        if length == 184:
            # The full packet holds five 12-byte bids followed by five 12-byte offers.
            bid_qty, bid = struct.unpack_from(">II", frame, packet + 64)
            ask_qty, ask = struct.unpack_from(">II", frame, packet + 124)
            (traded_epoch,) = struct.unpack_from(">I", frame, packet + 44)
            depth = Depth(
                bid=bid / divisor, ask=ask / divisor, source="stream",
                bid_quantity=bid_qty or None, ask_quantity=ask_qty or None,
            )
        yield token, raw_price / divisor, depth, traded_epoch or None


def parse_ticks(frame: bytes) -> list[tuple[int, float]]:
    """Decode prices from a Kite binary tick frame."""
    return [(token, price) for token, price, _, _ in _market_ticks(frame)]


def _order_from_kite(data: dict) -> Order:
    """Build an Order from an orders() row or a WebSocket order update (same fields)."""
    try:
        order_type = OrderType(data.get("order_type"))
    except ValueError:
        order_type = OrderType.MARKET
    return Order(
        id=str(data["order_id"]),
        client_order_id=data.get("tag") or None,
        symbol=f"{data['exchange']}:{data['tradingsymbol']}",
        side=Side.BUY if data.get("transaction_type") == "BUY" else Side.SELL,
        quantity=int(data.get("quantity", 0)),
        order_type=order_type,
        limit_price=data.get("price") if order_type in (OrderType.LIMIT, OrderType.SL) else None,
        trigger_price=data.get("trigger_price") if order_type in (OrderType.SL, OrderType.SL_M) else None,
        status=KITE_STATUS.get(data.get("status"), OrderStatus.OPEN),
        filled_quantity=int(data.get("filled_quantity") or 0),
        filled_price=data.get("average_price") or None,
        reason=data.get("status_message") or None,
        product=KITE_PRODUCTS.get(data.get("product")),
    )


class ZerodhaBroker(Broker):
    def __init__(
        self,
        api_key: str,
        access_token: str,
        product: str = "MIS",
        kite=None,
        connect=ws_connect,
        ws_url: str = KITE_WS_URL,
    ) -> None:
        super().__init__()
        if not api_key or not access_token:
            raise MissingCredentials(
                "Not logged in to Zerodha today: log in to the broker for this account "
                "(broker-login) or paste today's access token"
            )
        self.product = product
        self._kite = kite or KiteConnect(api_key=api_key, access_token=access_token)
        self._connect = connect
        self._ws_url = f"{ws_url}?{urlencode({'api_key': api_key, 'access_token': access_token})}"

        self._ws = None
        self._task: asyncio.Task | None = None
        # Kite streams by numeric instrument token; keep both directions of the mapping.
        self._token_of: dict[str, int] = {}
        self._symbol_of: dict[int, str] = {}
        self._subscribed: set[int] = set()
        self._instrument_cache: dict[str, tuple[date, list[Instrument]]] = {}
        self._derivatives_cache: tuple[date, dict[str, list[OptionContract]], list[Instrument]] | None = None
        self._derivatives_lock = asyncio.Lock()
        self._spec_cache: dict[str, tuple[date, dict[str, tuple[float, int]]]] = {}  # exchange -> symbol -> (tick, lot)
        self._quote_lock = asyncio.Lock()
        self._next_quote_at = 0.0
        self._quote_cache: dict[str, dict] = {}
        self._stream_books: dict[str, tuple[float, Depth]] = {}

    # ---------- lifecycle ----------

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run_socket())

    async def stop(self) -> None:
        if self._ws is not None:
            await self._ws.close()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run_socket(self) -> None:
        # Iterating connect() reconnects, with backoff when connecting fails.
        connects = 0
        try:
            async for ws in self._connect(self._ws_url):
                self._ws = ws
                self.stream_error = None
                connects += 1
                try:
                    if self._subscribed:
                        await self._send_subscribe(sorted(self._subscribed))
                    if connects > 1:
                        # Order updates sent while we were disconnected are lost: reconcile.
                        await self._emit_reconnect()
                    async for frame in ws:
                        await self._handle_frame(frame)
                except ConnectionClosed as e:
                    self.stream_error = f"Kite WebSocket dropped: {e}"
                    log.warning("%s; reconnecting", self.stream_error)
                finally:
                    self._ws = None
                    self._stream_books.clear()
                # connect() only backs off on failed attempts, so pace reconnects after drops.
                await asyncio.sleep(RECONNECT_DELAY)
        except InvalidStatus as e:
            # 403 = expired/invalid access token; retrying won't help until a new login.
            self.stream_error = f"Kite WebSocket refused the connection: {e}"
            log.error("%s", self.stream_error)

    async def _handle_frame(self, frame) -> None:
        if isinstance(frame, bytes):
            received_ns = monotonic_ns()
            for token, price, depth, traded_epoch in _market_ticks(frame):
                symbol = self._symbol_of.get(token)
                if symbol is None or token not in self._subscribed:
                    continue
                if depth is not None:
                    if depth.bid or depth.ask:
                        self._stream_books[symbol] = (received_ns / 1_000_000_000, depth)
                    else:
                        self._stream_books.pop(symbol, None)
                await self._emit_tick(symbol, price, received_ns=received_ns, traded_epoch=traded_epoch)
            return
        try:
            message = json.loads(frame)
        except ValueError:
            return
        if message.get("type") == "order" and message.get("data"):
            await self._record(_order_from_kite(message["data"]))

    # ---------- market data ----------

    async def _send_subscribe(self, tokens: list[int]) -> None:
        ws = self._ws
        if ws is None:
            return
        await ws.send(json.dumps({"a": "subscribe", "v": tokens}))
        # Keep full mode on equity options so a prepared strategy retains BBO after the chart closes.
        modes: dict[str, list[int]] = {"ltp": [], "full": []}
        for token in tokens:
            symbol = self._symbol_of[token]
            full = symbol.startswith(("NFO:", "BFO:")) and symbol.endswith(("CE", "PE"))
            modes["full" if full else "ltp"].append(token)
        for mode, selected in modes.items():
            if selected:
                await ws.send(json.dumps({"a": "mode", "v": [mode, selected]}))

    async def _resolve(self, symbols: list[str]) -> list[int]:
        missing = [s for s in symbols if s not in self._token_of]
        if missing:
            for s in missing:
                split_symbol(s)
            try:
                quotes = await asyncio.to_thread(self._kite.ltp, missing)
            except KiteException as e:
                raise OrderError(str(e))
            for s in missing:
                if s not in quotes:
                    raise OrderError(f"Unknown symbol {s!r}")
                token = int(quotes[s]["instrument_token"])
                self._token_of[s] = token
                self._symbol_of[token] = s
        return [self._token_of[s] for s in symbols]

    async def subscribe(self, symbols: list[str]) -> None:
        new = [t for t in await self._resolve(symbols) if t not in self._subscribed]
        if new:
            self._subscribed.update(new)
            await self._send_subscribe(new)

    async def unsubscribe(self, symbols: list[str]) -> None:
        tokens = [self._token_of[s] for s in symbols if self._token_of.get(s) in self._subscribed]
        if tokens:
            self._subscribed.difference_update(tokens)
            for token in tokens:
                self._stream_books.pop(self._symbol_of[token], None)
            if self._ws is not None:
                await self._ws.send(json.dumps({"a": "unsubscribe", "v": tokens}))

    async def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        exchange = exchange.upper()
        today = datetime.now().date()
        cached = self._instrument_cache.get(exchange)
        if cached is not None and cached[0] == today:
            return cached[1]
        try:
            rows = await asyncio.to_thread(self._kite.instruments, exchange)
        except KiteException as e:
            raise OrderError(str(e)) from e
        instruments: list[Instrument] = []
        for row in rows:
            segment = str(row.get("segment", "")).upper()
            instrument_type = str(row.get("instrument_type", "")).upper()
            if row.get("exchange") != exchange or (instrument_type != "EQ" and segment != "INDICES"):
                continue
            ticker = str(row.get("tradingsymbol", "")).strip()
            if not ticker:
                continue
            kind = "index" if segment == "INDICES" else "stock"
            instruments.append(Instrument(
                symbol=f"{exchange}:{ticker}", ticker=ticker,
                name=str(row.get("name") or ticker).strip(), kind=kind,
            ))
        instruments.sort(key=lambda item: (item.kind != "index", item.ticker))
        self._instrument_cache[exchange] = today, instruments
        return instruments

    async def _symbol_spec(self, symbol: str) -> tuple[float, int] | None:
        exchange, tradingsymbol = split_symbol(symbol)
        today = datetime.now().date()
        cached = self._spec_cache.get(exchange)
        if cached is None or cached[0] != today:
            try:
                rows = await asyncio.to_thread(self._kite.instruments, exchange)
            except KiteException as e:
                log.warning("symbol details for %s unavailable: %s", exchange, e)
                return None
            cached = self._spec_cache[exchange] = today, {
                str(row.get("tradingsymbol")): (float(row["tick_size"]), max(int(row.get("lot_size") or 1), 1))
                for row in rows if row.get("tick_size")
            }
        return cached[1].get(tradingsymbol)

    async def get_tick_size(self, symbol: str) -> float | None:
        spec = await self._symbol_spec(symbol)
        return spec[0] if spec else None

    async def get_lot_size(self, symbol: str) -> int | None:
        spec = await self._symbol_spec(symbol)
        return spec[1] if spec else None

    async def get_option_contracts(self, underlying: str) -> list[OptionContract]:
        _, tradingsymbol = split_symbol(underlying)
        name = KITE_INDEX_OPTIONS.get(tradingsymbol, tradingsymbol)  # "NIFTY 50" trades as "NIFTY"
        future = re.fullmatch(r"(NIFTY|BANKNIFTY|FINNIFTY)\d{2}[A-Z]{3}FUT", tradingsymbol)
        if future:
            name = future.group(1)
        catalogue = await self.get_option_catalogue()
        today = datetime.now().date()
        return [contract for contract in catalogue.get(name, []) if contract.expiry >= today]

    async def get_option_catalogue(self) -> dict[str, list[OptionContract]]:
        options, _ = await self._get_derivative_instruments()
        return options

    async def get_future_instruments(self) -> list[Instrument]:
        _, futures = await self._get_derivative_instruments()
        return futures

    async def _get_derivative_instruments(self) -> tuple[dict[str, list[OptionContract]], list[Instrument]]:
        today = datetime.now(IST).date()
        async with self._derivatives_lock:
            if self._derivatives_cache is None or self._derivatives_cache[0] != today:
                try:
                    rows = await asyncio.to_thread(self._kite.instruments, "NFO")
                except KiteException as e:
                    log.warning("derivative contracts unavailable: %s", e)
                    return {}, []
                options: dict[str, list[OptionContract]] = {}
                futures: list[Instrument] = []
                for row in rows:
                    ticker, expiry, kind = row.get("name"), row.get("expiry"), row.get("instrument_type")
                    if not ticker or not expiry:
                        continue
                    if kind == "FUT" and expiry >= today:
                        futures.append(Instrument(f"NFO:{row['tradingsymbol']}", ticker,
                                                  f"{ticker} Futures {expiry:%d %b %Y}", "future"))
                    elif kind in ("CE", "PE"):
                        contract = OptionContract(
                            f"NFO:{row['tradingsymbol']}", kind, float(row["strike"]),
                            expiry, max(int(row.get("lot_size") or 1), 1),
                        )
                        options.setdefault(ticker, []).append(contract)
                self._derivatives_cache = today, options, futures
            return self._derivatives_cache[1], self._derivatives_cache[2]

    # ---------- orders ----------

    async def place_order(self, req: PlaceOrder) -> Order:
        exchange, tradingsymbol = split_symbol(req.symbol)
        params = dict(
            variety=VARIETY,
            exchange=exchange,
            tradingsymbol=tradingsymbol,
            transaction_type=req.side.value,
            quantity=req.quantity,
            product=_product(req, exchange, self.product),
            order_type=req.order_type.value,
            validity="DAY",
        )
        if req.client_order_id:
            params["tag"] = req.client_order_id
        if req.order_type in (OrderType.LIMIT, OrderType.SL):
            params["price"] = req.limit_price
        else:
            params["market_protection"] = -1  # let Kite apply its automatic price band
        if req.order_type in (OrderType.SL, OrderType.SL_M):
            params["trigger_price"] = req.trigger_price

        order = Order(
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            trigger_price=req.trigger_price,
            product=req.product,
        )
        try:
            order.id = str(await asyncio.to_thread(self._kite.place_order, **params))
            order.broker_response_ns = monotonic_ns()
            order.broker_response_at = utcnow()
        except KiteException as e:
            order.status = OrderStatus.REJECTED
            order.reason = str(e)
        # Fills and later state changes arrive through the WebSocket, possibly before this
        # reply: then the socket's state is newer and is what we return.
        return await self._record(order)

    async def cancel_order(self, order_id: str) -> Order:
        try:
            await asyncio.to_thread(self._kite.cancel_order, VARIETY, order_id)
        except KiteException as e:
            raise OrderError(str(e))

        order = self._orders.get(order_id)
        if order is None:
            order = next((o for o in await self.get_orders() if o.id == order_id), None)
        if order is None:
            raise OrderError(f"Order {order_id!r} cancelled but not found in orderbook")
        return await self._record(order.model_copy(update={"status": OrderStatus.CANCELLED}))

    async def modify_order(self, order_id: str, limit_price: float) -> Order:
        try:
            await asyncio.to_thread(self._kite.modify_order, VARIETY, order_id, price=limit_price)
        except KiteException as e:
            raise OrderError(str(e))
        return await self._record_price(order_id, limit_price)

    async def _call(self, fn, *args):
        try:
            return await asyncio.to_thread(fn, *args)
        except KiteException as e:
            raise OrderError(str(e))

    async def get_orders(self) -> list[Order]:
        return [_order_from_kite(row) for row in await self._call(self._kite.orders)]

    async def get_positions(self) -> list[Position]:
        positions = await self._call(self._kite.positions)
        return [
            Position(
                symbol=f"{p['exchange']}:{p['tradingsymbol']}",
                quantity=p["quantity"],
                avg_price=p["average_price"],
            )
            for p in positions.get("net", [])
            if p.get("quantity")
        ]

    async def get_funds(self) -> dict:
        equity = await self._call(self._kite.margins, "equity")
        return {"cash": equity.get("net"), "limits": equity.get("available", {})}

    async def get_history(
        self, symbol: str, resolution: Resolution, start: date, end: date
    ) -> list[Candle]:
        [token] = await self._resolve([symbol])
        interval = "day" if resolution == "D" else "minute"
        rows = await self._call(
            self._kite.historical_data, token,
            datetime.combine(start, time.min), datetime.combine(end, time.max), interval,
        )
        return [Candle(r["date"], r["open"], r["high"], r["low"], r["close"], r.get("volume", 0))
                for r in rows]


    def stream_depth_snapshot(self, symbol: str, *, max_age: float | None = None) -> Depth | None:
        if book := self._stream_books.get(symbol):
            observed, depth = book
            age = monotonic() - observed
            limit = LIVE_BBO_MAX_AGE if max_age is None else min(LIVE_BBO_MAX_AGE, max_age)
            if 0 <= age <= limit:
                return replace(depth, age_ms=age * 1000)
        return None

    async def get_depth(
        self, symbol: str, *, stream_max_age: float | None = None,
    ) -> Depth | None:
        if depth := self.stream_depth_snapshot(symbol, max_age=stream_max_age):
            return depth
        depth = ((await self.get_quote_snapshots([symbol], refresh=True)).get(symbol) or {}).get("depth")
        if not depth:
            return None
        # Kite: "buy" is the bid side, "sell" the ask side; empty levels have price 0.
        best = lambda side: next((r for r in depth.get(side) or [] if r.get("price")), {})
        bid, ask = best("buy"), best("sell")
        return Depth(
            bid=float(bid.get("price") or 0), ask=float(ask.get("price") or 0),
            source="rest", age_ms=0.0,
            bid_quantity=int(bid.get("quantity") or 0) or None,
            ask_quantity=int(ask.get("quantity") or 0) or None,
        )

    async def get_quote_snapshots(self, symbols: list[str], *, refresh: bool = False) -> dict[str, dict]:
        """Share Kite's one-per-second full-quote budget across callers on this account."""
        wanted = list(dict.fromkeys(symbols))
        for symbol in wanted:
            split_symbol(symbol)
        async with self._quote_lock:
            if refresh or monotonic() >= self._next_quote_at:
                self._quote_cache.clear()
            result = {symbol: self._quote_cache[symbol] for symbol in wanted if symbol in self._quote_cache}
            missing = [symbol for symbol in wanted if symbol not in result]
            for offset in range(0, len(missing), 500):
                await asyncio.sleep(max(0.0, self._next_quote_at - monotonic()))
                self._next_quote_at = monotonic() + 1
                batch = missing[offset:offset + 500]
                rows = await self._call(self._kite.quote, batch)
                self._quote_cache = {symbol: rows.get(symbol, {}) for symbol in batch}
                result.update(self._quote_cache)
            return {symbol: row for symbol, row in result.items() if row}

    async def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        for s in symbols:
            split_symbol(s)
        quotes = await self._call(self._kite.ltp, symbols)
        return {s: q["last_price"] for s, q in quotes.items()}
