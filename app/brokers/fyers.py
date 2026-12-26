"""Fyers API v3 broker: native-async orders plus live WebSocket market/order updates.

Production single-order actions use FYERS' asynchronous HTTP queue and reconcile the exact
``id_fyers`` outcome on the General WebSocket (or a bounded orderbook fallback). Remaining SDK
calls are synchronous and run through ``asyncio.to_thread``. Socket callbacks hop from SDK
threads onto the event loop through one queue; durable bookkeeping continues on Broker's own
ordered chain so it cannot hold up later ticks.
"""

import asyncio
import csv
import io
import logging
import math
import re
from collections import OrderedDict
from collections.abc import Coroutine
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import local
from time import monotonic, monotonic_ns
from typing import TYPE_CHECKING, Callable, Literal
from zoneinfo import ZoneInfo

import httpx

from app.brokers._fyers_compat import install_pkg_resources_bridge, prepare_order_socket_close

install_pkg_resources_bridge()

from fyers_apiv3 import fyersModel
from fyers_apiv3.FyersWebsocket import data_ws, order_ws

from app.brokers.base import (
    Broker,
    Candle,
    Depth,
    Instrument,
    MissingCredentials,
    OptionContract,
    OptionGreeks,
    OrderError,
    RequestPermit,
    Resolution,
)
from app.core.market import in_market_hours
from app.core.ratelimit import RateLimiter
from app.orders.schemas import (
    Order,
    OrderStatus,
    OrderType,
    PlaceOrder,
    Position,
    Product,
    Side,
)

if TYPE_CHECKING:
    from app.brokers.arrow_depth import ArrowDepthFeed, Token

log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
FYERS_NSE_MASTER = "https://public.fyers.in/sym_details/NSE_CM.csv"
FYERS_NSE_FO_MASTER = "https://public.fyers.in/sym_details/NSE_FO.csv"
_nse_instruments: tuple[date, list[Instrument]] | None = None
_nse_instruments_lock = asyncio.Lock()
_derivatives: tuple[date, dict[str, list[OptionContract]], list[Instrument]] | None = None
_derivatives_lock = asyncio.Lock()
# The SDK's ceiling. Its backoff grows 5s every 5 tries, so this is ~20 minutes of retrying.
SOCKET_RECONNECT_RETRIES = 50
SOCKET_WATCHDOG_INTERVAL = 10.0  # seconds between liveness checks
SOCKET_DOWN_CHECKS = 3  # ~30s down before we report a socket or restart it
SOCKET_FAST_RESYNC_CHECKS = 60  # check the order book every 10s for the first ~10 min of an outage
SHUTDOWN_DRAIN_TIMEOUT = 10.0
FYERS_API_BASE_URL = "https://api-t1.fyers.in/api/v3"
ASYNC_ORDER_RESULT_CACHE_SIZE = 500
DATA_SUBSCRIPTION_TIMEOUT = 8.0
# Full-mode SymbolUpdate carries exchange top-of-book bid/ask. Reuse it only briefly; stale
# or missing streamed depth falls back to FYERS REST in ``get_depth``.
LIVE_BBO_MAX_AGE = 1.0
# A refused handshake or token: retrying with the same token can never succeed.
_AUTH_REJECTED = re.compile(r"Handshake status 40[13]\b|valid token", re.IGNORECASE)


def _socket_alive(sock) -> bool:
    """Whether the SDK socket really has an open connection. is_connected() alone only says a
    WebSocketApp object exists, so also look at the underlying socket when we can reach it."""
    is_connected = getattr(sock, "is_connected", None)
    if is_connected is None:
        return True  # not an SDK socket (tests): nothing to judge by
    if not is_connected():
        return False
    ws = getattr(sock, f"_{type(sock).__name__}__ws_object", None)
    if ws is None:
        return True
    inner = getattr(ws, "sock", None)
    return inner is not None and bool(getattr(inner, "connected", False))


def _sdk_gave_up(sock) -> bool:
    return getattr(sock, "reconnect_attempts", 0) >= getattr(sock, "max_reconnect_attempts", float("inf"))


class _BoundedSymbolRequests:
    """Supply timeouts to FYERS' SDK symbol conversion without patching requests globally."""

    def __init__(self, requests):
        self._requests = requests

    def get(self, *args, **kwargs):
        kwargs["timeout"] = 3
        return self._requests.get(*args, **kwargs)

    def post(self, *args, **kwargs):
        kwargs["timeout"] = 3
        return self._requests.post(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._requests, name)


# The installed SDK's symbol-token request does not set a timeout. This module-local facade
# covers its POST and index mapping GET while leaving all other SDK modules untouched.
if not isinstance(data_ws.requests, _BoundedSymbolRequests):
    data_ws.requests = _BoundedSymbolRequests(data_ws.requests)


_specs: dict[str, tuple[date, dict[str, tuple[float, int]]]] = {}  # master URL -> (day, symbol -> (tick, lot))
_specs_lock = asyncio.Lock()
_exchange_tokens: dict[str, tuple[date, dict[str, int]]] = {}
_exchange_tokens_lock = asyncio.Lock()

# Fyers numeric codes -> our enums.
FYERS_STATUS = {
    1: OrderStatus.CANCELLED,
    2: OrderStatus.FILLED,
    4: OrderStatus.OPEN,  # transit
    5: OrderStatus.REJECTED,
    6: OrderStatus.OPEN,  # pending
    # FYERS reports an expired DAY/trigger order as status 7. Our broker-neutral model has no
    # EXPIRED state; CANCELLED is the equivalent terminal, unfilled outcome.
    7: OrderStatus.CANCELLED,
}
FYERS_ORDER_TYPE = {OrderType.LIMIT: 1, OrderType.MARKET: 2, OrderType.SL_M: 3, OrderType.SL: 4}
FYERS_ORDER_TYPE_OF = {code: t for t, code in FYERS_ORDER_TYPE.items()}
CANCEL_TERMINAL_STATUSES = {OrderStatus.CANCELLED, OrderStatus.FILLED}


class FyersRateLimited(OrderError):
    pass


def parse_nse_instruments(text: str) -> list[Instrument]:
    """Parse the FYERS NSE cash-market master.

    Security type 0 is equity (including the exchange's active EQ/BE/SM/ST series) and
    type 10 is an index. Other cash-market products such as ETFs are intentionally omitted.
    """
    instruments: dict[str, Instrument] = {}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 14 or row[2] not in {"0", "10"}:
            continue
        symbol = row[9].strip()
        if not symbol.startswith("NSE:"):
            continue
        ticker = row[13].strip() or symbol.removeprefix("NSE:").rsplit("-", 1)[0]
        name = row[1].strip() or ticker
        kind = "index" if row[2] == "10" else "stock"
        instruments[symbol] = Instrument(symbol=symbol, ticker=ticker, name=name, kind=kind)
    return sorted(instruments.values(), key=lambda item: (item.kind != "index", item.ticker))


def parse_symbol_specs(text: str) -> dict[str, tuple[float, int]]:
    """Symbol -> (minimum price step, lot size) from a FYERS symbol master (columns 4 and 3).
    Indexes list a lot of 0: they trade in units of 1."""
    specs: dict[str, tuple[float, int]] = {}
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 10:
            continue
        try:
            tick, lot = float(row[4]), int(float(row[3]))
        except ValueError:
            continue
        if tick > 0:
            specs[row[9].strip()] = tick, max(lot, 1)
    return specs


def parse_derivative_instruments(
    text: str, today: date,
) -> tuple[dict[str, list[OptionContract]], list[Instrument]]:
    """Parse options by underlying and unexpired futures from the F&O master."""
    options: dict[str, list[OptionContract]] = {}
    futures: list[Instrument] = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 14:
            continue
        symbol, ticker = row[9].strip(), row[13].strip()
        try:
            expiry = datetime.fromtimestamp(int(row[8]), tz=IST).date()
            if symbol.startswith("NSE:") and symbol.endswith("FUT") and ticker and expiry >= today:
                futures.append(Instrument(symbol, ticker, f"{ticker} Futures {expiry:%d %b %Y}", "future"))
            elif len(row) >= 17 and row[16] in ("CE", "PE"):
                contract = OptionContract(symbol, row[16], float(row[15]), expiry, max(int(float(row[3])), 1))
                options.setdefault(ticker, []).append(contract)
        except ValueError:
            continue
    return options, futures


def parse_option_greeks(response: dict, expiry: date) -> list[OptionGreeks]:
    """Parse FYERS' options-chain-v3 response, ignoring the underlying/VIX rows."""
    data = response.get("data") if isinstance(response.get("data"), dict) else response
    rows = data.get("optionsChain") or []
    out: list[OptionGreeks] = []
    for row in rows:
        kind = row.get("option_type")
        greek = row.get("greeks") or {}
        try:
            delta = float(greek.get("delta", row.get("delta")))
            strike = float(row["strike_price"])
        except (KeyError, TypeError, ValueError):
            continue
        if kind not in ("CE", "PE") or not 0 < abs(delta) <= 1:
            continue

        def optional(name: str) -> float | None:
            value = greek.get(name, row.get(name))
            try:
                return float(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        symbol = str(row.get("symbol") or row.get("ex_symbol") or "").strip()
        if not symbol:
            continue
        out.append(OptionGreeks(
            symbol=symbol, kind=kind, strike=strike, expiry=expiry, delta=delta,
            gamma=optional("gamma"), theta=optional("theta"), vega=optional("vega"),
            iv=optional("iv"), ltp=optional("ltp"), bid=optional("bid"), ask=optional("ask"),
        ))
    return out


async def _download_master(url: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
    except httpx.HTTPError as e:
        raise RuntimeError(f"Could not load the FYERS symbol master {url}: {e}") from e
    return response.text


def _parse_exchange_tokens(text: str) -> dict[str, int]:
    tokens = {}
    for row in csv.reader(io.StringIO(text)):
        if len(row) > 12 and row[12].strip().isdigit():
            token = int(row[12])
            if token:
                tokens[row[9].strip()] = token
    return tokens


async def _load_exchange_tokens(url: str) -> dict[str, int]:
    today = datetime.now(IST).date()
    async with _exchange_tokens_lock:
        cached = _exchange_tokens.get(url)
        if cached is not None and cached[0] == today:
            return cached[1]
        tokens = await asyncio.to_thread(_parse_exchange_tokens, await _download_master(url))
        if not tokens:
            raise RuntimeError("FYERS returned an empty exchange token master")
        _exchange_tokens[url] = today, tokens
        return tokens


async def resolve_arrow_tokens(symbols: set[str]) -> dict[str, "Token"]:
    """Use the current exchange ID and segment for each FYERS symbol."""
    resolved = {}
    for segment, url in enumerate((FYERS_NSE_MASTER, FYERS_NSE_FO_MASTER)):
        wanted = {symbol for symbol in symbols if _is_derivative(symbol) == bool(segment)}
        if wanted:
            tokens = await _load_exchange_tokens(url)
            resolved.update((symbol, (segment, tokens[symbol])) for symbol in wanted & tokens.keys())
    return resolved


async def _load_nse_instruments() -> list[Instrument]:
    global _nse_instruments
    today = datetime.now(timezone.utc).date()
    if _nse_instruments is not None and _nse_instruments[0] == today:
        return _nse_instruments[1]
    async with _nse_instruments_lock:
        if _nse_instruments is not None and _nse_instruments[0] == today:
            return _nse_instruments[1]
        master = await _download_master(FYERS_NSE_MASTER)
        instruments = await asyncio.to_thread(parse_nse_instruments, master)
        if not instruments:
            raise RuntimeError("FYERS returned an empty NSE instrument list")
        _nse_instruments = today, instruments
        return instruments


async def _load_specs(url: str) -> dict[str, tuple[float, int]]:
    today = datetime.now(timezone.utc).date()
    cached = _specs.get(url)
    if cached is not None and cached[0] == today:
        return cached[1]
    async with _specs_lock:
        cached = _specs.get(url)
        if cached is not None and cached[0] == today:
            return cached[1]
        specs = parse_symbol_specs(await _download_master(url))
        _specs[url] = today, specs
        return specs


async def _symbol_spec(symbol: str) -> tuple[float, int] | None:
    if not symbol.startswith("NSE:"):
        return None
    url = FYERS_NSE_FO_MASTER if _is_derivative(symbol) else FYERS_NSE_MASTER
    try:
        return (await _load_specs(url)).get(symbol)
    except RuntimeError as e:
        log.warning("symbol details for %s unavailable: %s", symbol, e)
        return None


def _is_derivative(symbol: str) -> bool:
    """F&O contracts ("NSE:NIFTY26NOVFUT", "NSE:NIFTY26N0425000CE"): delivery is MARGIN, not CNC."""
    return symbol.upper().endswith(("FUT", "CE", "PE"))


def _product_type(req: PlaceOrder, default: str) -> str:
    if req.product == Product.INTRADAY:
        return "INTRADAY"
    if req.product == Product.DELIVERY:
        return "MARGIN" if _is_derivative(req.symbol) else "CNC"
    return default


def _product_from_fyers(value) -> Product | None:
    """Map FYERS orderbook/socket productType back to broker-neutral position ownership."""
    product = str(value or "").upper()
    if product == "INTRADAY":
        return Product.INTRADAY
    if product in {"CNC", "MARGIN"}:
        return Product.DELIVERY
    return None


FYERS_SIDE = {Side.BUY: 1, Side.SELL: -1}


def _client_order_id(tag) -> str | None:
    """Our client order id from a Fyers orderTag ("abc123", or with a "1:" style prefix)."""
    tag = str(tag or "").rsplit(":", 1)[-1]
    return tag if tag and tag != "Untagged" else None


def _broker_event_at(value) -> datetime | None:
    """FYERS OMS/trade time, normalized from IST to UTC when present."""
    if not value:
        return None
    text = str(value).strip()
    for pattern in ("%d-%b-%Y %H:%M:%S", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(text, pattern).replace(tzinfo=IST).astimezone(timezone.utc)
        except ValueError:
            continue
    return None


def _normalized_report_type(data: dict) -> str:
    """FYERS action kind retained from the raw General Socket payload."""
    value = data.get("reportType") or data.get("report_type") or ""
    return re.sub(r"[^a-z]+", " ", str(value).lower()).strip()


def _order_from_fyers(data: dict) -> Order:
    """Build an Order from an orderbook row or an order-socket update (same field names)."""
    order_type = FYERS_ORDER_TYPE_OF.get(data.get("type"), OrderType.MARKET)
    quantity = int(data.get("qty", 0))
    status = FYERS_STATUS.get(data.get("status"), OrderStatus.OPEN)
    filled = int(data.get("filledQty") or 0)
    # Normalize before stale-update comparisons so a partial followed by a terminal
    # snapshot without filledQty progresses to a full fill on both transports.
    if status == OrderStatus.FILLED and not filled:
        filled = quantity
    return Order(
        id=str(data["id"]),
        client_order_id=_client_order_id(data.get("orderTag")),
        symbol=data["symbol"],
        side=Side.BUY if data.get("side") == 1 else Side.SELL,
        quantity=quantity,
        order_type=order_type,
        limit_price=data.get("limitPrice") if order_type in (OrderType.LIMIT, OrderType.SL) else None,
        trigger_price=data.get("stopPrice") if order_type in (OrderType.SL, OrderType.SL_M) else None,
        product=_product_from_fyers(data.get("productType")),
        status=status,
        filled_quantity=filled,
        filled_price=data.get("tradedPrice") or None,
        reason=data.get("message") or None,
        broker_event_at=_broker_event_at(data.get("orderDateTime")),
        exchange_order_id=str(data.get("exchOrdId") or "") or None,
        fyers_id=str(data.get("id_fyers") or "") or None,
    )


class FyersBroker(Broker):
    reports_position_products = True

    def __init__(
        self,
        client_id: str,
        access_token: str,
        product_type: str = "INTRADAY",
        log_dir: str = "logs",
        model=None,
        data_socket_factory=None,
        order_socket_factory=None,
        watchdog_interval: float = SOCKET_WATCHDOG_INTERVAL,
        action_model=None,
        async_orders: bool = False,
        async_order_timeout: float = 2.0,
        async_http_client: httpx.AsyncClient | None = None,
        arrow_depth: "ArrowDepthFeed | None" = None,
    ) -> None:
        super().__init__()
        if not client_id or not access_token:
            raise MissingCredentials(
                "Not logged in to Fyers today: log in to the broker for this account "
                "(broker-login) or paste today's access token"
            )
        # Accept either the raw token or the "CLIENT_ID:token" form the sockets want.
        if ":" in access_token:
            access_token = access_token.split(":", 1)[1]

        self.product_type = product_type
        self._socket_token = f"{client_id}:{access_token}"
        self._log_dir = str(Path(log_dir).resolve())
        Path(self._log_dir).mkdir(parents=True, exist_ok=True)

        def new_model():
            return fyersModel.FyersModel(
                client_id=client_id, token=access_token, is_async=False, log_path=self._log_dir,
            )

        self._model = model or new_model()
        # An early order-socket OPEN can start a protective reprice before the synchronous
        # placement request returns. Keep modify/cancel on a separate SDK client in production:
        # the FYERS SDK's shared requests session is not documented as thread-safe. Tests and
        # callers that inject one fake model retain the historical single-model behavior unless
        # they explicitly inject a second action model.
        self._action_model = (
            action_model
            if action_model is not None
            else (self._model if model is not None else new_model())
        )
        if async_order_timeout <= 0:
            raise ValueError("async_order_timeout must be positive")
        self._async_orders = async_orders
        self._async_order_timeout = async_order_timeout
        self._account_api_limiter: RateLimiter | None = None
        self._data_api_limiter: RateLimiter | None = None
        self._owns_async_http = bool(async_orders and async_http_client is None)
        self._async_http = async_http_client
        if async_orders and self._async_http is None:
            self._async_http = httpx.AsyncClient(
                base_url=FYERS_API_BASE_URL,
                headers={
                    "Authorization": self._socket_token,
                    "Content-Type": "application/json",
                    "version": "3",
                },
                timeout=async_order_timeout,
            )
        # The WebSocket can beat the HTTP coroutine back onto the event loop. Keep a bounded
        # result cache so an exact id_fyers update is never lost in that small race window.
        self._async_order_waiters: dict[
            str, tuple[asyncio.Future[Order], Callable[[Order], bool], int, datetime]
        ] = {}
        self._async_cancel_waiters: dict[str, set[asyncio.Future[Order]]] = {}
        self._async_order_results: OrderedDict[str, Order] = OrderedDict()
        # A rejected modify/cancel describes that action, not necessarily the state of the
        # original working order. Track both the in-flight target (covers socket-before-HTTP)
        # and the returned action id (covers late socket/fallback events) so such a rejection is
        # resolved to its caller without poisoning the canonical order cache as terminal.
        self._async_existing_action_targets: dict[str, int] = {}
        self._async_existing_action_ids: OrderedDict[str, None] = OrderedDict()
        # A transport failure can hide a PATCH/DELETE id_fyers. Retain the exchange order target
        # for missing-report fallbacks in this process; raw report_type is the crash-safe primary
        # discriminator after restart, when every process-local cache is necessarily empty.
        self._async_uncertain_existing_action_targets: OrderedDict[str, None] = OrderedDict()
        self._stopped = False
        self._data_socket_factory = data_socket_factory or data_ws.FyersDataSocket
        self._order_socket_factory = order_socket_factory or order_ws.FyersOrderSocket

        self._loop: asyncio.AbstractEventLoop | None = None
        self._events: asyncio.Queue | None = None
        self._pump: asyncio.Task | None = None
        self._data_socket = None
        self._order_socket = None
        self._symbols: set[str] = set()
        self._arrow_depth = arrow_depth
        self._subscribed: set[str] = set()
        self._subscription_generation = 0
        self._subscription_lock = asyncio.Lock()
        self._subscription_thread = local()
        self._subscription_restore_task: asyncio.Task[None] | None = None
        self._live_depth: dict[str, tuple[float, Depth]] = {}
        self._index_snapshots: dict[str, tuple[float, int]] = {}
        self._data_generation = 0
        self._order_connects = 0
        self._socket_errors: dict[str, str] = {}  # "data"/"order" -> last error, until it reconnects
        self._auth_rejected: set[str] = set()  # sockets Fyers refused the token on
        self._order_resync_due = False  # order socket was down; check the order book once it is back
        self._order_resync_requested = False
        self._order_resync_task: asyncio.Task[None] | None = None
        self._watchdog_interval = watchdog_interval
        self._watchdog: asyncio.Task | None = None
        self._option_expiries: dict[tuple[str, date], str] = {}
        # A discovery response lists every expiry. Single-flight it per underlying and cache all
        # rows so concurrent CE/PE expiry loads spend one discovery request, not one each.
        self._option_expiry_locks: dict[str, asyncio.Lock] = {}

    # ---------- lifecycle ----------

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._events = asyncio.Queue()
        self._pump = asyncio.create_task(self._run_events())
        self._data_socket = self._data_socket_factory(
            access_token=self._socket_token,
            log_path=self._log_dir,
            # Full SymbolUpdate includes exchange top-of-book bid/ask as well as LTP. This lets
            # a held option exit use actual BBO without a REST round trip when the feed is fresh.
            litemode=False,
            write_to_file=False,
            reconnect=True,
            reconnect_retry=SOCKET_RECONNECT_RETRIES,
            on_connect=self._on_data_connect,
            on_message=self._on_tick_message,
            on_error=lambda msg: self._on_socket_error("data", msg),
            on_close=lambda msg: log.info("Fyers data socket closed: %s", msg),
        )
        self._order_socket = self._order_socket_factory(
            access_token=self._socket_token,
            log_path=self._log_dir,
            write_to_file=False,
            reconnect=True,
            reconnect_retry=SOCKET_RECONNECT_RETRIES,
            on_connect=self._on_order_connect,
            on_orders=self._on_order_message,
            on_general=lambda msg: None,  # otherwise the SDK print()s these
            on_error=lambda msg: self._on_socket_error("order", msg),
            on_close=lambda msg: log.info("Fyers order socket closed: %s", msg),
        )
        # FYERS' SDK currently drops raw `report_type`, the only process-restart-safe way to
        # distinguish New Rej from Modify/Cancel Rej for the same exchange order. Extend its
        # instance mapper before connect without patching site-packages globally.
        order_mapper = getattr(self._order_socket, "order_mapper", None)
        if isinstance(order_mapper, dict):
            order_mapper.setdefault("report_type", "reportType")
        await asyncio.to_thread(self._data_socket.connect)
        await asyncio.to_thread(self._order_socket.connect)
        self._watchdog = asyncio.create_task(self._run_watchdog())

    async def stop(self) -> None:
        self._stopped = True
        # Do this before potentially slow SDK socket shutdown so callers never remain stuck on
        # an outcome which can no longer arrive through this broker instance.
        for future, *_ in self._async_order_waiters.values():
            if not future.done():
                future.set_exception(ConnectionError(
                    "FYERS broker stopped before the async order outcome arrived",
                ))
        self._async_order_waiters.clear()
        if self._order_resync_task is not None:
            self._order_resync_task.cancel()
            await asyncio.wait((self._order_resync_task,), timeout=1)
        if self._watchdog is not None:
            self._watchdog.cancel()
            try:
                await self._watchdog
            except asyncio.CancelledError:
                pass
            self._watchdog = None
        # Refuse callbacks before closing sockets. Messages already handed to the asyncio queue
        # are drained below; callbacks racing shutdown close their never-scheduled coroutine.
        self._loop = None
        if self._arrow_depth is not None:
            await self._arrow_depth.stop()
        # Close each socket on its own: an SDK error on one must not leave the other running.
        if self._order_socket is not None:
            prepare_order_socket_close(self._order_socket)
        for sock in (self._data_socket, self._order_socket):
            if sock is None:
                continue
            try:
                # Bounded: a stuck SDK thread must never hang server shutdown.
                await asyncio.wait_for(asyncio.to_thread(sock.close_connection), timeout=10)
            except Exception:
                log.warning("Error while closing %s", type(sock).__name__, exc_info=True)
        self._data_socket = self._order_socket = None
        self._live_depth.clear()
        self._index_snapshots.clear()
        events = self._events
        if events is not None and self._pump is not None:
            try:
                await asyncio.wait_for(events.join(), timeout=SHUTDOWN_DRAIN_TIMEOUT)
            except asyncio.TimeoutError:
                log.error("Timed out draining Fyers socket events during shutdown")
        if self._pump is not None:
            self._pump.cancel()
            try:
                await self._pump
            except asyncio.CancelledError:
                pass
            self._pump = None
        while events is not None and not events.empty():
            events.get_nowait().close()  # never-run coroutines: no "never awaited" warning
            events.task_done()
        self._events = None
        # A market update already queued before shutdown may have repopulated the cache while
        # the event pump drained. A stopped broker must expose no stale streamed book.
        self._live_depth.clear()
        self._index_snapshots.clear()
        await self._drain_order_updates(timeout=SHUTDOWN_DRAIN_TIMEOUT)
        self._async_order_results.clear()
        self._async_existing_action_targets.clear()
        self._async_existing_action_ids.clear()
        self._async_uncertain_existing_action_targets.clear()
        if self._owns_async_http and self._async_http is not None:
            try:
                await self._async_http.aclose()
            except Exception:
                log.warning("Error while closing FYERS async HTTP client", exc_info=True)

    async def _run_watchdog(self) -> None:
        """The SDK retries a dropped socket on its own, then gives up for good. Keep the banner
        honest while it retries, start it over once it has given up, and while the order socket
        is down, catch fills from the order book so strategies are not left waiting."""
        down = {"data": 0, "order": 0}
        while True:
            await asyncio.sleep(self._watchdog_interval)
            for which, sock in (("data", self._data_socket), ("order", self._order_socket)):
                if sock is None or which in self._auth_rejected:
                    continue  # retrying cannot fix a rejected login; wait for a new one
                if _socket_alive(sock):
                    down[which] = 0
                    self._socket_up(which)
                    if which == "data" and self._symbols and (
                        self._subscription_generation != self._data_generation or self._symbols - self._subscribed
                    ):
                        self._schedule_resubscribe(self._data_generation)
                    continue
                down[which] += 1
                if which == "order":
                    self._order_resync_due = True
                    if down[which] <= SOCKET_FAST_RESYNC_CHECKS and in_market_hours():
                        self._schedule_order_resync()
                if down[which] < SOCKET_DOWN_CHECKS:
                    continue  # a short miss can be an SDK retry still in flight
                if which not in self._socket_errors:
                    self._socket_errors[which] = f"Fyers {which} socket: disconnected, reconnecting"
                    self._refresh_stream_error()
                if _sdk_gave_up(sock):
                    log.warning("Fyers %s socket: SDK stopped retrying; starting over", which)
                    sock.reconnect_attempts = 0
                    sock.reconnect_delay = 0
                    try:
                        await asyncio.to_thread(sock.connect)
                    except Exception:
                        log.warning("Fyers %s socket: reconnect failed", which, exc_info=True)

    async def _run_events(self) -> None:
        while True:
            coro = await self._events.get()
            try:
                await coro
            except Exception:
                log.exception("Error handling a Fyers socket message")
            finally:
                self._events.task_done()

    # ---------- socket callbacks (run on SDK threads) ----------

    def _on_data_connect(self) -> None:
        # Also fires after a reconnect, so re-subscribe everything we were watching.
        # Invalidate both cached quotes and callbacks already queued from the older connection.
        # Increment before clearing/re-subscribing so the first new-generation message is valid.
        self._data_generation += 1
        self._live_depth.clear()
        self._index_snapshots.clear()
        loop = self._loop
        if self._symbols and loop is not None:
            try:
                loop.call_soon_threadsafe(self._schedule_resubscribe, self._data_generation)
            except RuntimeError:  # shutdown closed the loop during the SDK callback
                pass
        # The SDK calls this ~2s into every attempt, even a failing one: only a live socket counts.
        if _socket_alive(self._data_socket):
            self._socket_up("data")

    def _on_order_connect(self) -> None:
        self._order_socket.subscribe(data_type="OnOrders")
        self._order_connects += 1
        if self._order_connects > 1:
            self._order_resync_due = True  # updates sent while it was down are lost
        if _socket_alive(self._order_socket):
            self._socket_up("order")

    def _socket_up(self, which: str) -> None:
        """A socket is really connected (seen by the connect callback or the watchdog)."""
        self._auth_rejected.discard(which)
        self._clear_socket_error(which)
        if which == "order" and self._order_resync_due:
            # One order-book check per real reconnect, not one per failed attempt.
            self._order_resync_due = False
            self._schedule_order_resync()

    def _schedule_order_resync(self) -> None:
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._start_order_resync)
        except RuntimeError:  # the socket callback raced with application shutdown
            pass

    def _start_order_resync(self) -> None:
        if self._stopped:
            return
        self._order_resync_requested = True
        if self._order_resync_task is not None and not self._order_resync_task.done():
            return

        async def recover() -> None:
            # Order-book capacity and the ledger must never stall the live socket event pump.
            # Keep one pending pass if a new reconnect arrives during an existing pass.
            while self._order_resync_requested and not self._stopped:
                self._order_resync_requested = False
                try:
                    await self._emit_reconnect()
                except Exception:
                    log.exception("FYERS order socket recovery failed")

        self._order_resync_task = asyncio.create_task(recover())

    def _on_socket_error(self, which: str, message) -> None:
        if which == "data" and hasattr(self._subscription_thread, "error"):
            # The SDK reports symbol-conversion failures through this callback on the
            # subscribing thread, and otherwise returns the same value as a successful call.
            self._subscription_thread.error = str(message)
        if _AUTH_REJECTED.search(str(message)):
            # An expired or revoked token: every retry would be refused the same way.
            sock = self._data_socket if which == "data" else self._order_socket
            if sock is not None:
                sock.restart_flag = False
            self._auth_rejected.add(which)
            self._socket_errors[which] = (
                f"Fyers {which} socket: Fyers rejected the login (token expired?); log in again"
            )
            log.error("%s (%s)", self._socket_errors[which], message)
        else:
            self._socket_errors[which] = f"Fyers {which} socket: {message}"
            log.warning("%s", self._socket_errors[which])
        self._refresh_stream_error()

    def _clear_socket_error(self, which: str) -> None:
        # The SDK reconnects on its own; once a socket is back, its earlier drop is no longer news.
        if self._socket_errors.pop(which, None) is not None:
            log.info("Fyers %s socket reconnected", which)
        self._refresh_stream_error()

    def _refresh_stream_error(self) -> None:
        errors = self._socket_errors.copy()  # SDK threads may change it while we read
        self.stream_error = "; ".join(v for _, v in sorted(errors.items())) or None

    def _on_tick_message(self, message) -> None:
        if isinstance(message, dict) and "ltp" in message and "symbol" in message:
            # Capture on the SDK callback thread. Queue delay must not make an old BBO look
            # freshly observed, and a reconnect can invalidate it before the event loop runs it.
            self._schedule(self._apply_market_update(
                dict(message), self._data_generation, monotonic(),
            ))

    async def _apply_market_update(
        self, message: dict, generation: int, received_at: float,
    ) -> None:
        """Cache a valid full-mode top of book, then publish the message's LTP."""
        symbol = message["symbol"]
        # Do not publish a queued tick after its subscription was removed. Besides being stale
        # to consumers, it could repopulate the runner's fast LTP cache after an option exit.
        if generation != self._data_generation or symbol not in self._symbols:
            return
        age = monotonic() - received_at
        if not 0 <= age <= LIVE_BBO_MAX_AGE:
            # Queue backpressure made the whole market observation stale. Publishing only its
            # LTP would make downstream code timestamp an old price as fresh and could trigger
            # a strategy or price an emergency fallback from delayed data.
            return

        def positive_price(value) -> float:
            try:
                price = float(value)
            except (TypeError, ValueError):
                return 0.0
            return price if math.isfinite(price) and price > 0 else 0.0

        if symbol.endswith("-INDEX"):
            epoch = message.get("exch_feed_time")
            price = positive_price(message["ltp"])
            if type(epoch) is int and epoch > 0 and price:
                previous = self._index_snapshots.get(symbol)
                if previous is None or previous[1] <= epoch:
                    self._index_snapshots[symbol] = (price, epoch)

        bid = positive_price(message.get("bid_price"))
        ask = positive_price(message.get("ask_price"))
        if bid or ask:
            def positive_quantity(*names: str) -> int | None:
                for name in names:
                    try:
                        quantity = int(message.get(name) or 0)
                    except (TypeError, ValueError):
                        continue
                    if quantity > 0:
                        return quantity
                return None

            self._live_depth[symbol] = (received_at, Depth(
                bid=bid,
                ask=ask,
                source="stream",
                bid_quantity=positive_quantity("bid_size", "bid_qty", "bid_quantity"),
                ask_quantity=positive_quantity("ask_size", "ask_qty", "ask_quantity"),
            ))
        elif "bid_price" in message or "ask_price" in message:
            # An explicitly empty book must not leave an older quote looking current.
            self._live_depth.pop(symbol, None)
        traded_epoch = message.get("last_traded_time")
        traded_volume = message.get("vol_traded_today")
        await self._emit_tick(
            symbol, message["ltp"], received_ns=round(received_at * 1_000_000_000),
            traded_epoch=traded_epoch if type(traded_epoch) is int and traded_epoch > 0 else None,
            traded_volume=traded_volume if type(traded_volume) is int and traded_volume > 0 else None,
        )

    def _on_order_message(self, message) -> None:
        data = message.get("orders") if isinstance(message, dict) else None
        if data and "id" in data:
            # Apply runner state now, but let durable/UI listeners finish on Broker's ordered
            # background chain so an SQLite commit cannot hold up later market-data ticks.
            self._schedule(self._apply_order_update(dict(data)))

    async def _apply_order_update(self, data: dict) -> None:
        incoming = _order_from_fyers(data)
        report_type = _normalized_report_type(data)
        explicit_action_rejection = bool(
            incoming.status == OrderStatus.REJECTED
            and report_type.startswith(("modify rej", "cancel rej"))
        )
        explicit_new_rejection = bool(
            incoming.status == OrderStatus.REJECTED
            and report_type.startswith("new rej")
        )
        fyers_id = incoming.fyers_id
        waiter = self._async_order_waiters.get(fyers_id or "")
        if waiter is not None:
            incoming.broker_response_ns = waiter[2]
            incoming.broker_response_at = waiter[3]
        canonical = self._orders.get(incoming.id)
        rejected_new_action_on_working_order = bool(
            canonical is not None
            and canonical.status not in {
                OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED,
            }
            and canonical.fyers_id
            and fyers_id
            and canonical.fyers_id != fyers_id
        )
        known_action_rejection = bool(
            incoming.status == OrderStatus.REJECTED
            and (
                incoming.id in self._async_existing_action_targets
                or (fyers_id and fyers_id in self._async_existing_action_ids)
                # Covers a lost async PATCH/DELETE queue acknowledgement: its action id was
                # never available to remember, but it is distinct from the placement action on
                # the still-working canonical order.
                or rejected_new_action_on_working_order
            )
        )
        action_rejection = bool(
            explicit_action_rejection
            or (not explicit_new_rejection and known_action_rejection)
        )
        if (
            incoming.status == OrderStatus.REJECTED
            and not explicit_action_rejection
            and not explicit_new_rejection
            and not known_action_rejection
            and waiter is None
        ):
            # Missing report_type is intrinsically ambiguous after a crash. Fail closed without
            # awaiting REST on the single socket/BBO event pump; later background resync supplies
            # canonical truth. An explicit New Rej is the only safe socket-side terminal proof.
            action_rejection = True
            log.warning(
                "Ignoring ambiguous FYERS rejection for working order %s (action %s)",
                incoming.id,
                fyers_id or "unknown",
            )
        if action_rejection and fyers_id:
            # Once identified, the action id is the bounded process-local tombstone for duplicate
            # events; the broader uncertain target can be removed safely.
            self._remember_existing_action_id(fyers_id)
        if (
            report_type.startswith(("modify ", "cancel "))
            or explicit_new_rejection
            or incoming.status in {OrderStatus.CANCELLED, OrderStatus.FILLED}
            or action_rejection
        ):
            self._async_uncertain_existing_action_targets.pop(incoming.id, None)
        if action_rejection:
            # Do not emit/store this as the exchange order's terminal state. The original order
            # may still be OPEN (and its protective chaser must stay alive); the caller below
            # receives this separate rejected-action snapshot and performs a throttled resync.
            order = incoming
        else:
            order = await self._record(incoming, wait_for_deferred=False)
            if order.status in CANCEL_TERMINAL_STATUSES:
                for future in self._async_cancel_waiters.get(order.id, ()):
                    if not future.done():
                        future.set_result(order)
        if not fyers_id:
            return
        # A single exchange order receives a new id_fyers for every modify/cancel. Cache an
        # action-specific snapshot so a later update cannot mutate an earlier correlation.
        outcome_updates = {
            "fyers_id": fyers_id,
            # _record can deliberately dedupe a same-state action update. Its action snapshot
            # still needs the receipt/event timing of this exact General Socket message.
            "broker_update_ns": incoming.broker_update_ns,
            "broker_event_at": incoming.broker_event_at or order.broker_event_at,
            "updated_at": incoming.updated_at,
        }
        if waiter is not None:
            # broker_response_* is per action. A same-price modify may reuse the canonical
            # placement Order, but its returned snapshot must carry the modify queue ack.
            outcome_updates.update({
                "broker_response_ns": waiter[2], "broker_response_at": waiter[3],
            })
        outcome = order.model_copy(update=outcome_updates)
        self._async_order_results.pop(fyers_id, None)
        self._async_order_results[fyers_id] = outcome
        while len(self._async_order_results) > ASYNC_ORDER_RESULT_CACHE_SIZE:
            self._async_order_results.popitem(last=False)
        waiter = self._async_order_waiters.get(fyers_id)
        if waiter is not None:
            future, accepts, _, _ = waiter
            if not future.done() and accepts(outcome):
                future.set_result(outcome)

    def _schedule(self, coro) -> None:
        loop, events = self._loop, self._events
        if loop is None or events is None:
            coro.close()
            return

        def enqueue() -> None:
            # stop() gates producers before draining. A callback already crossing from an SDK
            # thread must not append behind the drain after its queue was declared empty.
            if self._loop is loop and self._events is events:
                events.put_nowait(coro)
            else:
                coro.close()

        try:
            loop.call_soon_threadsafe(enqueue)
        except RuntimeError:  # loop already closed (shutdown)
            coro.close()

    # ---------- market data ----------

    @staticmethod
    def _observe_subscription_task(task: asyncio.Task) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            log.warning("FYERS data subscription change did not complete: %s", error)

    async def _wait_subscription_change(self, operation: Callable[[], Coroutine[object, object, None]]) -> None:
        async with asyncio.timeout(DATA_SUBSCRIPTION_TIMEOUT):
            # A cancelled waiter never issues its queued operation. Once the non-cancellable
            # SDK thread is active, release the gate only when it actually finishes.
            await self._subscription_lock.acquire()
            task = asyncio.create_task(operation())
            task.add_done_callback(lambda _: self._subscription_lock.release())
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                task.add_done_callback(self._observe_subscription_task)
                raise

    def _schedule_resubscribe(self, generation: int) -> None:
        if (self._stopped or generation != self._data_generation or
                (self._subscription_restore_task is not None and not self._subscription_restore_task.done())):
            return

        async def restore() -> None:
            if not self._stopped and generation == self._data_generation:
                await self._subscribe_current(set(self._symbols))

        self._subscription_restore_task = asyncio.create_task(self._wait_subscription_change(restore))

        def finished(task: asyncio.Task) -> None:
            self._observe_subscription_task(task)
            if generation != self._data_generation and self._symbols:
                self._schedule_resubscribe(self._data_generation)

        self._subscription_restore_task.add_done_callback(finished)

    def _reset_subscription_generation(self) -> None:
        if self._subscription_generation != self._data_generation:
            self._subscribed.clear()
            self._subscription_generation = self._data_generation

    def _change_sdk_subscription(self, socket, symbols: set[str], *, subscribe: bool) -> None:
        self._subscription_thread.error = None
        try:
            operation = socket.subscribe if subscribe else socket.unsubscribe
            operation(symbols=sorted(symbols), data_type="SymbolUpdate")
            if error := self._subscription_thread.error:
                raise OrderError(error)
            # The SDK can also catch a conversion exception without invoking on_error.
            # A missing token still tells us that it did not convert that symbol.
            tokens = getattr(socket, "symbol_token", None)
            if subscribe and isinstance(tokens, dict) and (missing := symbols.difference(tokens.values())):
                raise OrderError(f"FYERS did not register market data symbols: {sorted(missing)}")
        finally:
            del self._subscription_thread.error

    async def _subscribe_current(self, symbols: set[str]) -> None:
        self._reset_subscription_generation()
        new = symbols - self._subscribed
        if not new:
            return
        socket, generation = self._data_socket, self._subscription_generation
        if socket is None or self._stopped:
            raise ConnectionError("FYERS data socket is not available for subscription")
        await asyncio.to_thread(self._change_sdk_subscription, socket, new, subscribe=True)
        if self._stopped or generation != self._data_generation or socket is not self._data_socket:
            raise ConnectionError("FYERS data socket changed during subscription")
        self._subscribed.update(new)

    async def subscribe(self, symbols: list[str]) -> None:
        async def change() -> None:
            wanted = set(symbols)
            # Re-submit if an earlier unsubscribe was uncertain, even if it left the
            # symbol in the old generation's locally accepted set.
            self._subscribed.difference_update(wanted - self._symbols)
            self._symbols.update(wanted)
            if self._arrow_depth is not None and not self._stopped:
                self._arrow_depth.watch(self._symbols)
            await self._subscribe_current(wanted)

        await self._wait_subscription_change(change)

    def unconfirmed_subscriptions(self, symbols: set[str]) -> set[str]:
        if self._subscription_generation != self._data_generation:
            return set(symbols)
        return symbols - (self._symbols & self._subscribed)

    async def unsubscribe(self, symbols: list[str]) -> None:
        async def change() -> None:
            self._reset_subscription_generation()
            gone = set(symbols) & (self._symbols | self._subscribed)
            if not gone:
                return
            self._symbols.difference_update(gone)
            if self._arrow_depth is not None and not self._stopped:
                self._arrow_depth.watch(self._symbols)
            for symbol in gone:
                self._live_depth.pop(symbol, None)
                self._index_snapshots.pop(symbol, None)
            socket = self._data_socket
            if socket is None or self._stopped:
                return  # releasing an old watcher after the socket closed needs no SDK work
            await asyncio.to_thread(self._change_sdk_subscription, socket, gone, subscribe=False)
            self._subscribed.difference_update(gone)

        await self._wait_subscription_change(change)

    async def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        if exchange.upper() != "NSE":
            raise OrderError(f"Fyers instrument search does not support {exchange!r}")
        return await _load_nse_instruments()

    async def get_tick_size(self, symbol: str) -> float | None:
        spec = await _symbol_spec(symbol)
        return spec[0] if spec else None

    async def get_lot_size(self, symbol: str) -> int | None:
        spec = await _symbol_spec(symbol)
        return spec[1] if spec else None

    async def get_option_contracts(self, underlying: str) -> list[OptionContract]:
        # The underlying's name in the masters: an instrument's ticker ("NIFTY" for NIFTY50-INDEX).
        name = next((i.ticker for i in await _load_nse_instruments() if i.symbol == underlying), None)
        if name is None:
            future = re.fullmatch(r"(?:NSE:)?(NIFTY|BANKNIFTY|FINNIFTY)\d{2}[A-Z]{3}FUT", underlying)
            name = future.group(1) if future else None
        if name is None:
            return []
        catalogue = await self.get_option_catalogue()
        today = datetime.now(IST).date()
        return [contract for contract in catalogue.get(name, []) if contract.expiry >= today]

    async def get_option_catalogue(self) -> dict[str, list[OptionContract]]:
        options, _ = await self._get_derivative_instruments()
        return options

    async def get_future_instruments(self) -> list[Instrument]:
        _, futures = await self._get_derivative_instruments()
        return futures

    async def _get_derivative_instruments(self) -> tuple[dict[str, list[OptionContract]], list[Instrument]]:
        global _derivatives
        today = datetime.now(IST).date()
        async with _derivatives_lock:
            if _derivatives is None or _derivatives[0] != today:
                master = await _download_master(FYERS_NSE_FO_MASTER)
                options, futures = await asyncio.to_thread(parse_derivative_instruments, master, today)
                _derivatives = today, options, futures
            return _derivatives[1], _derivatives[2]

    async def get_option_greeks(
        self, underlying: str, expiry: date, strike_count: int = 50,
        *, request_permit: RequestPermit | None = None,
    ) -> list[OptionGreeks]:
        """Fetch FYERS live delta/gamma/theta/vega/IV for a selected expiry."""
        key = (underlying, expiry)
        timestamp = self._option_expiries.get(key)
        if timestamp is None:
            lock = self._option_expiry_locks.setdefault(underlying, asyncio.Lock())
            async with lock:
                timestamp = self._option_expiries.get(key)
                if timestamp is None:
                    first = await self._option_chain_request({
                        "symbol": underlying, "strikecount": 1,
                        "timestamp": "", "greeks": "1",
                    }, request_permit)
                    if first.get("s") != "ok":
                        raise OrderError(
                            first.get(
                                "message", f"Could not fetch option expiries for {underlying}",
                            )
                        )
                    data = first.get("data") if isinstance(first.get("data"), dict) else first
                    for row in data.get("expiryData") or []:
                        raw_day, raw_timestamp = row.get("date"), row.get("expiry")
                        if not raw_day or raw_timestamp is None:
                            continue
                        try:
                            listed_day = datetime.strptime(str(raw_day), "%d-%m-%Y").date()
                        except ValueError:
                            continue
                        self._option_expiries[(underlying, listed_day)] = str(raw_timestamp)
                    timestamp = self._option_expiries.get(key)
                    if timestamp is None:
                        raise OrderError(
                            f"FYERS option chain has no expiry {expiry:%d-%m-%Y} for {underlying}"
                        )
        response = await self._option_chain_request({
            "symbol": underlying,
            "strikecount": min(max(int(strike_count), 1), 50),
            "timestamp": timestamp,
            "greeks": "1",
        }, request_permit)
        if response.get("s") != "ok":
            raise OrderError(response.get("message", f"Could not fetch option Greeks for {underlying}"))
        return parse_option_greeks(response, expiry)

    async def _option_chain_request(
        self, payload: dict, request_permit: RequestPermit | None,
    ) -> dict:
        """Make exactly one physical optionchain call after its optional durable permit."""
        await self._acquire_data_read()
        if request_permit is not None:
            await request_permit()
        return await asyncio.to_thread(self._model.optionchain, payload)

    # ---------- orders ----------

    def bind_account_api_limiter(self, limiter: RateLimiter, *, data_limiter: RateLimiter | None = None) -> None:
        self._account_api_limiter = limiter
        self._data_api_limiter = data_limiter

    async def _acquire_data_read(self, *, pricing_priority: bool = False) -> None:
        if self._data_api_limiter is not None:
            await self._data_api_limiter.acquire(priority=pricing_priority)
        if self._stopped:
            raise ConnectionError("FYERS broker stopped before the market-data request")

    async def _read_pricing(self, reader: Callable, payload: dict) -> dict:
        async with asyncio.timeout(self._async_order_timeout):
            await self._acquire_data_read(pricing_priority=True)
            return await asyncio.to_thread(reader, payload)

    async def _acquire_account_read(self, *, recovery_priority: bool = False) -> None:
        if self._account_api_limiter is not None:
            await self._account_api_limiter.acquire(priority=recovery_priority)

    def _apply_retry_after(self, response: httpx.Response, now: datetime) -> None:
        limiter = self._account_api_limiter
        if limiter is None:
            return
        delays = []
        retry_after = response.headers.get("Retry-After", "")
        try:
            delays.append(float(retry_after))
        except ValueError:
            try:
                parsed = parsedate_to_datetime(retry_after)
                if parsed.tzinfo is not None:
                    delays.append((parsed - now).total_seconds())
            except (TypeError, ValueError, OverflowError):
                pass
        try:
            delays.append(float(response.headers.get("X-Retry-After-Ms", "")) / 1000)
        except ValueError:
            pass
        limiter.defer_for(max((delay for delay in delays if math.isfinite(delay) and delay >= 0), default=1.0))

    async def _async_api_json(
        self, method: str, path: str, payload: dict | None = None, *, recovery_priority: bool = False,
    ) -> tuple[dict, int, datetime]:
        """Call FYERS on the reusable async connection and capture queue-ack timing."""
        if self._async_http is None:
            raise RuntimeError("FYERS native async orders are not enabled")
        if self._stopped:
            if method != "GET":
                raise OrderError("FYERS broker stopped before the order request was sent")
            raise ConnectionError("FYERS broker is stopped")
        if method == "GET" and path in {"/orders", "/positions"}:
            await self._acquire_account_read(recovery_priority=recovery_priority)
            if self._stopped:
                raise ConnectionError("FYERS broker stopped while waiting for account read capacity")
        kwargs = {"json": payload} if payload is not None else {}
        try:
            response = await self._async_http.request(method, path, **kwargs)
        except (httpx.PoolTimeout, httpx.ConnectTimeout, httpx.ConnectError) as error:
            # These occur before HTTPX can send the order. A write/read failure remains
            # ambiguous because some or all of the operation may have reached the broker.
            raise OrderError(f"FYERS {method} {path} did not send: {error}") from error
        except (httpx.HTTPError, RuntimeError) as error:
            raise ConnectionError(f"FYERS {method} {path} did not respond: {error}") from error
        if self._stopped:
            raise ConnectionError("FYERS broker stopped while the request was in flight")
        response_ns = monotonic_ns()
        response_at = datetime.now(timezone.utc)
        try:
            body = response.json()
        except ValueError as error:
            if response.status_code == 429:
                self._apply_retry_after(response, response_at)
                raise FyersRateLimited("FYERS rate limit exceeded") from error
            raise ConnectionError(
                f"FYERS {method} {path} returned an invalid response",
            ) from error
        if response.status_code == 429 or (isinstance(body, dict) and str(body.get("code")) in {"-429", "429"}):
            self._apply_retry_after(response, response_at)
            raise FyersRateLimited((body.get("message") if isinstance(body, dict) else None) or
                                   "FYERS rate limit exceeded")
        if not isinstance(body, dict):
            raise ConnectionError(f"FYERS {method} {path} returned an invalid response")
        if response.status_code >= 500:
            raise ConnectionError(
                body.get("message") or f"FYERS {method} {path} failed with HTTP {response.status_code}",
            )
        if response.status_code >= 400:
            raise OrderError(
                body.get("message") or f"FYERS {method} {path} failed with HTTP {response.status_code}",
            )
        if not 200 <= response.status_code < 300:
            raise ConnectionError(
                body.get("message") or f"FYERS {method} {path} returned HTTP {response.status_code}",
            )
        return body, response_ns, response_at

    async def _queue_async_order(
        self, method: str, payload: dict,
    ) -> tuple[str, int, datetime]:
        response, response_ns, response_at = await self._async_api_json(
            method, "/orders/async", payload,
        )
        if response.get("s") != "ok":
            raise OrderError(response.get("message") or "FYERS rejected the async order request")
        fyers_id = str(response.get("id_fyers") or "")
        if not fyers_id:
            # A 2xx without the documented queue id is not proof that the action was rejected
            # or accepted. Force the caller's normal unknown-outcome reconciliation path.
            raise ConnectionError("FYERS async order acknowledgement had no id_fyers")
        return fyers_id, response_ns, response_at

    async def _await_async_order(
        self,
        fyers_id: str,
        accepts: Callable[[Order], bool],
        response_ns: int,
        response_at: datetime,
        *,
        wait_for_order_record: bool = True,
        placement: PlaceOrder | None = None,
        cancel_order_id: str | None = None,
        recovery_priority: bool = False,
    ) -> Order:
        """Wait for an exact WebSocket action id, then make one bounded orderbook fallback."""
        if self._stopped:
            raise ConnectionError("FYERS broker stopped before the async order outcome arrived")
        cached = self._known_cancel_outcome(cancel_order_id) or self._async_order_results.get(fyers_id)
        if cached is not None and accepts(cached):
            cached.broker_response_ns = response_ns
            cached.broker_response_at = response_at
            # The socket can be processed before the HTTP coroutine resumes. Its result cache
            # is an action snapshot, so also enrich the canonical object retained by Broker;
            # deferred telemetry listeners receive that object while the drain below completes.
            canonical = self._orders.get(cached.id)
            if canonical is not None and canonical.fyers_id == fyers_id:
                canonical.broker_response_ns = response_ns
                canonical.broker_response_at = response_at
            if wait_for_order_record:
                await self._drain_order_updates()
            return cached

        future: asyncio.Future[Order] = asyncio.get_running_loop().create_future()
        waiter = (future, accepts, response_ns, response_at)
        self._async_order_waiters[fyers_id] = waiter
        if cancel_order_id is not None:
            self._async_cancel_waiters.setdefault(cancel_order_id, set()).add(future)
        # No await occurs between the cache check and registration, but checking again keeps
        # this correct if a custom callback inserted a result synchronously in a test/client.
        cached = self._async_order_results.get(fyers_id)
        if cached is not None and accepts(cached) and not future.done():
            future.set_result(cached)
        try:
            order = await asyncio.wait_for(
                asyncio.shield(future), timeout=self._async_order_timeout,
            )
        except asyncio.TimeoutError:
            # The General Socket can drop during a reconnect. One exact-id orderbook lookup is
            # the bounded safety net; never infer success merely from the HTTP 200 queue ack.
            current = self._async_order_waiters.get(fyers_id)
            if current is waiter:
                self._async_order_waiters.pop(fyers_id, None)
            if not future.done():
                future.cancel()
            try:
                orders = await asyncio.wait_for(
                    self.get_orders(recovery_priority=True) if recovery_priority or cancel_order_id is not None
                    else self.get_orders(), timeout=self._async_order_timeout,
                )
            except (asyncio.TimeoutError, OrderError, ConnectionError) as error:
                # The exact socket outcome can arrive while a simultaneous order-book fallback
                # is failing. It is stronger evidence than that failed snapshot; do not discard
                # it merely because GET /orders timed out.
                cached = self._known_cancel_outcome(cancel_order_id) or self._async_order_results.get(fyers_id)
                if cached is None or not accepts(cached):
                    raise ConnectionError(
                        f"FYERS async order {fyers_id} outcome unavailable",
                    ) from error
                orders = []
            # The exact socket event may have landed while GET /orders was in flight. Prefer that
            # newer action snapshot over a slightly stale order-book response at the timeout edge.
            cached = self._known_cancel_outcome(cancel_order_id) or self._async_order_results.get(fyers_id)
            candidate = cached if cached is not None and accepts(cached) else next(
                (item for item in orders if item.fyers_id == fyers_id), None,
            )
            if cancel_order_id is not None and (candidate is None or candidate.status not in CANCEL_TERMINAL_STATUSES):
                candidate = self._cancel_outcome_from_book(cancel_order_id, orders) or candidate
            if candidate is None and placement is not None and placement.client_order_id:
                # A placement has a unique account-local tag. Modifies and cancels reuse it,
                # so only placements can fall back to matching by tag and order shape.
                tagged = [item for item in orders if item.client_order_id == placement.client_order_id]
                if len(tagged) == 1:
                    item = tagged[0]
                    if (
                        item.symbol == placement.symbol and item.side == placement.side
                        and item.quantity == placement.quantity
                        and (placement.product is None or item.product == placement.product)
                        and (
                            item.order_type == placement.order_type
                            or (placement.order_type == OrderType.SL and item.order_type == OrderType.LIMIT)
                        )
                    ):
                        candidate = item
            if candidate is None:
                raise ConnectionError(f"FYERS async order {fyers_id} outcome unavailable")
            candidate.broker_response_ns = response_ns
            candidate.broker_response_at = response_at
            action_rejection = bool(
                candidate.status == OrderStatus.REJECTED
                and fyers_id in self._async_existing_action_ids
            )
            order = (candidate if action_rejection else
                     await self._record(candidate, wait_for_deferred=wait_for_order_record))
            if not accepts(order):
                raise ConnectionError(
                    f"FYERS async order {fyers_id} did not confirm the requested outcome",
                )
        finally:
            current = self._async_order_waiters.get(fyers_id)
            if current is waiter:
                self._async_order_waiters.pop(fyers_id, None)
            if not future.done():
                future.cancel()
            if cancel_order_id is not None:
                cancel_waiters = self._async_cancel_waiters[cancel_order_id]
                cancel_waiters.discard(future)
                if not cancel_waiters:
                    del self._async_cancel_waiters[cancel_order_id]

        canonical = self._orders.get(order.id)
        if canonical is not None and canonical.fyers_id == fyers_id:
            canonical.broker_response_ns = response_ns
            canonical.broker_response_at = response_at
        order = order.model_copy(update={
            "fyers_id": order.fyers_id if cancel_order_id is not None else fyers_id,
            "broker_response_ns": response_ns,
            "broker_response_at": response_at,
        })
        if wait_for_order_record:
            await self._drain_order_updates()
        return order

    def _begin_existing_order_action(self, order_id: str) -> None:
        self._async_existing_action_targets[order_id] = (
            self._async_existing_action_targets.get(order_id, 0) + 1
        )

    def _end_existing_order_action(self, order_id: str) -> None:
        remaining = self._async_existing_action_targets.get(order_id, 0) - 1
        if remaining > 0:
            self._async_existing_action_targets[order_id] = remaining
        else:
            self._async_existing_action_targets.pop(order_id, None)

    def _remember_existing_action_id(self, fyers_id: str) -> None:
        self._async_existing_action_ids.pop(fyers_id, None)
        self._async_existing_action_ids[fyers_id] = None
        while len(self._async_existing_action_ids) > ASYNC_ORDER_RESULT_CACHE_SIZE:
            self._async_existing_action_ids.popitem(last=False)

    def _remember_uncertain_existing_action_target(self, order_id: str) -> None:
        self._async_uncertain_existing_action_targets.pop(order_id, None)
        self._async_uncertain_existing_action_targets[order_id] = None
        while (
            len(self._async_uncertain_existing_action_targets)
            > ASYNC_ORDER_RESULT_CACHE_SIZE
        ):
            self._async_uncertain_existing_action_targets.popitem(last=False)

    def _known_cancel_outcome(self, order_id: str | None) -> Order | None:
        order = self._orders.get(order_id) if order_id is not None else None
        return order if order is not None and order.status in CANCEL_TERMINAL_STATUSES else None

    @staticmethod
    def _cancel_outcome_from_book(order_id: str, orders: list[Order]) -> Order | None:
        return next((order for order in orders
                     if order.id == order_id and order.status in CANCEL_TERMINAL_STATUSES), None)

    async def _recover_async_cancel(self, order_id: str, *, wait_for_order_record: bool) -> Order:
        """Read the original order's state once after the HTTP cancel outcome is lost."""
        if self._stopped:
            raise ConnectionError("FYERS broker stopped before the async order outcome arrived")
        order = self._known_cancel_outcome(order_id)
        if order is None:
            try:
                orders = await asyncio.wait_for(self.get_orders(recovery_priority=True),
                                                timeout=self._async_order_timeout)
            except (asyncio.TimeoutError, OrderError, ConnectionError) as error:
                order = self._known_cancel_outcome(order_id)
                if order is None:
                    raise ConnectionError(f"FYERS cancellation outcome for {order_id} unavailable") from error
            else:
                order = self._known_cancel_outcome(order_id) or self._cancel_outcome_from_book(order_id, orders)
        if order is not None:
            recorded = await self._record(order, wait_for_deferred=wait_for_order_record)
            if recorded.status in CANCEL_TERMINAL_STATUSES:
                return recorded
        raise ConnectionError(f"FYERS cancellation outcome for {order_id} unavailable")

    async def place_order(
        self, req: PlaceOrder, *, wait_for_order_record: bool = True, recovery_priority: bool = False,
    ) -> Order:
        payload = {
            "symbol": req.symbol,
            "qty": req.quantity,
            "type": FYERS_ORDER_TYPE[req.order_type],
            "side": FYERS_SIDE[req.side],
            "productType": _product_type(req, self.product_type),
            "limitPrice": req.limit_price or 0,
            "stopPrice": req.trigger_price or 0,
            "validity": "DAY",
            "disclosedQty": 0,
            "offlineOrder": False,
        }
        if req.client_order_id:
            payload["orderTag"] = req.client_order_id
        if self._async_orders:
            fyers_id, response_ns, response_at = await self._queue_async_order("POST", payload)
            order = await self._await_async_order(
                fyers_id, lambda order: True, response_ns, response_at,
                wait_for_order_record=wait_for_order_record, placement=req, recovery_priority=recovery_priority,
            )
            if (req.client_order_id and not order.client_order_id and order.symbol == req.symbol
                    and order.side == req.side and order.quantity in (0, req.quantity)):
                canonical = self._orders.get(order.id)
                if canonical is not None and canonical.client_order_id not in (None, req.client_order_id):
                    return order  # do not replace a conflicting broker-supplied tag
                order = order.model_copy(update={"client_order_id": req.client_order_id})
                if canonical is None:
                    await self._record(order, wait_for_deferred=wait_for_order_record)
                elif not canonical.client_order_id:
                    # An exact placement action establishes the tag even when the socket omitted
                    # it. Publish the latest canonical state, not the earlier action snapshot.
                    canonical = canonical.model_copy(update={"client_order_id": req.client_order_id})
                    self._orders[order.id] = canonical
                    await self._emit_order(canonical, wait_for_deferred=wait_for_order_record)
            return order
        resp = await asyncio.to_thread(self._model.place_order, payload)
        response_ns = monotonic_ns()
        response_at = datetime.now(timezone.utc)

        order = Order(
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            quantity=req.quantity,
            order_type=req.order_type,
            limit_price=req.limit_price,
            trigger_price=req.trigger_price,
            product=req.product,
            broker_response_at=response_at,
            broker_response_ns=response_ns,
        )
        if resp.get("s") == "ok" and resp.get("id"):
            order.id = str(resp["id"])
        else:
            order.status = OrderStatus.REJECTED
            order.reason = resp.get("message", "Order rejected by Fyers")
        # Fills and later state changes arrive through the order socket, possibly before this
        # reply: then the socket's state is newer and is what we return.
        return await self._record(order)

    async def place_orders(self, requests: list[PlaceOrder]) -> list[Order]:
        """Use FYERS Multi Order so related legs share one API round trip.

        FYERS still validates every leg independently, so the returned orders deliberately keep
        each leg's accepted/rejected state instead of treating the basket as atomic.
        """
        if not requests:
            return []
        payloads = []
        for req in requests:
            payload = {
                "symbol": req.symbol,
                "qty": req.quantity,
                "type": FYERS_ORDER_TYPE[req.order_type],
                "side": FYERS_SIDE[req.side],
                "productType": _product_type(req, self.product_type),
                "limitPrice": req.limit_price or 0,
                "stopPrice": req.trigger_price or 0,
                "validity": "DAY",
                "disclosedQty": 0,
                "offlineOrder": False,
            }
            if req.client_order_id:
                payload["orderTag"] = req.client_order_id
            payloads.append(payload)
        response = await asyncio.to_thread(self._model.place_basket_orders, payloads)
        results = response.get("data") if isinstance(response, dict) else None
        if not isinstance(results, list) or len(results) != len(requests):
            message = (response.get("message") if isinstance(response, dict) else None)
            raise OrderError(message or "FYERS Multi Order returned an invalid response")
        if any(
            isinstance(result, dict)
            and isinstance(result.get("body"), dict)
            and result["body"].get("code") == 201
            and not result["body"].get("id")
            for result in results
        ):
            # FYERS documents code 201 as submitted without acknowledgement. Treat the entire
            # request as unknown so BrokerService checks every orderTag before any retry.
            raise ConnectionError("FYERS Multi Order acknowledgement unavailable")

        orders = []
        for req, result in zip(requests, results, strict=True):
            body = result.get("body") if isinstance(result, dict) else None
            body = body if isinstance(body, dict) else {}
            description = result.get("statusDescription") if isinstance(result, dict) else None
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
            if body.get("s") == "ok" and body.get("id"):
                order.id = str(body["id"])
            else:
                order.status = OrderStatus.REJECTED
                order.reason = body.get("message") or description or "Order rejected by Fyers"
            orders.append(await self._record(order))
        return orders

    async def cancel_order(self, order_id: str, *, wait_for_order_record: bool = True) -> Order:
        if self._async_orders:
            self._begin_existing_order_action(order_id)
            try:
                try:
                    fyers_id, response_ns, response_at = await self._queue_async_order(
                        "DELETE", {"id": order_id},
                    )
                except ConnectionError as lost_ack:
                    self._remember_uncertain_existing_action_target(order_id)
                    try:
                        return await self._recover_async_cancel(order_id, wait_for_order_record=wait_for_order_record)
                    except ConnectionError as recovery_error:
                        raise ConnectionError(f"{lost_ack}; {recovery_error}") from recovery_error
                except asyncio.CancelledError:
                    self._remember_uncertain_existing_action_target(order_id)
                    raise
                self._remember_existing_action_id(fyers_id)
                order = await self._await_async_order(
                    fyers_id,
                    lambda item: item.id == order_id and item.status in {
                        OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED,
                    },
                    response_ns,
                    response_at,
                    wait_for_order_record=wait_for_order_record,
                    cancel_order_id=order_id,
                )
                if order.status == OrderStatus.REJECTED:
                    raise OrderError(order.reason or f"Could not cancel order {order_id!r}")
                return order
            except OrderError as refusal:
                if self._known_cancel_outcome(order_id) is None and (
                    self._stopped or isinstance(refusal, FyersRateLimited)
                ):
                    raise
                # A refusal can race a fill or cancellation. Only the terminal snapshot of
                # the original order can tell its owner it is safe to submit a replacement.
                try:
                    return await self._recover_async_cancel(order_id, wait_for_order_record=wait_for_order_record)
                except ConnectionError as recovery_error:
                    raise refusal from recovery_error
            finally:
                self._end_existing_order_action(order_id)
        resp = await asyncio.to_thread(self._action_model.cancel_order, {"id": order_id})
        if resp.get("s") != "ok":
            raise OrderError(resp.get("message", f"Could not cancel order {order_id!r}"))

        order = self._orders.get(order_id)
        if order is None:
            order = next((o for o in await self.get_orders() if o.id == order_id), None)
        if order is None:
            raise OrderError(f"Order {order_id!r} cancelled but not found in orderbook")
        return await self._record(order.model_copy(update={"status": OrderStatus.CANCELLED}))

    async def modify_order(
        self, order_id: str, limit_price: float, *, wait_for_order_record: bool = True,
        recovery_priority: bool = False,
    ) -> Order:
        if self._async_orders:
            self._begin_existing_order_action(order_id)
            try:
                try:
                    fyers_id, response_ns, response_at = await self._queue_async_order(
                        "PATCH",
                        {"id": order_id, "type": FYERS_ORDER_TYPE[OrderType.LIMIT],
                         "limitPrice": limit_price},
                    )
                except (ConnectionError, asyncio.CancelledError):
                    self._remember_uncertain_existing_action_target(order_id)
                    raise
                self._remember_existing_action_id(fyers_id)
                order = await self._await_async_order(
                    fyers_id,
                    lambda item: item.id == order_id and (
                        item.status in {
                            OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED,
                        }
                        or (
                            item.limit_price is not None
                            and math.isclose(item.limit_price, limit_price, rel_tol=0, abs_tol=1e-9)
                        )
                    ),
                    response_ns,
                    response_at,
                    wait_for_order_record=wait_for_order_record,
                    recovery_priority=recovery_priority,
                )
            finally:
                self._end_existing_order_action(order_id)
            if order.status == OrderStatus.REJECTED:
                raise OrderError(order.reason or f"Could not modify order {order_id!r}")
            return order
        resp = await asyncio.to_thread(self._action_model.modify_order,
                                       {"id": order_id, "type": FYERS_ORDER_TYPE[OrderType.LIMIT],
                                        "limitPrice": limit_price})
        if resp.get("s") != "ok":
            raise OrderError(resp.get("message", f"Could not modify order {order_id!r}"))
        return await self._record_price(order_id, limit_price)

    async def get_orders(self, *, recovery_priority: bool = False) -> list[Order]:
        if self._async_orders:
            resp, _, _ = await self._async_api_json("GET", "/orders", recovery_priority=recovery_priority)
        else:
            await self._acquire_account_read(recovery_priority=recovery_priority)
            resp = await asyncio.to_thread(self._model.orderbook)
        if resp.get("s") != "ok":
            raise OrderError(resp.get("message", "Could not fetch orderbook"))
        return [_order_from_fyers(row) for row in resp.get("orderBook", [])]

    async def get_positions(self) -> list[Position]:
        if self._async_orders:
            resp, _, _ = await self._async_api_json("GET", "/positions")
        else:
            await self._acquire_account_read()
            resp = await asyncio.to_thread(self._model.positions)
        rows = resp.get("netPositions")
        if resp.get("s") != "ok" or not isinstance(rows, list):
            raise OrderError(resp.get("message", "Could not fetch positions"))
        return [
            Position(symbol=p["symbol"], quantity=p["netQty"], avg_price=p["netAvg"],
                     product=_product_from_fyers(p.get("productType")))
            for p in rows
            if p.get("netQty")
        ]

    async def get_position_quantity(self, symbol: str, product: Product) -> int:
        """Look up the exact FYERS symbol/product bucket, including a closed position."""
        if self._async_orders:
            resp, _, _ = await self._async_api_json("GET", "/positions")
        else:
            await self._acquire_account_read()
            resp = await asyncio.to_thread(self._model.positions)
        rows = resp.get("netPositions")
        if resp.get("s") != "ok" or not isinstance(rows, list):
            raise OrderError(resp.get("message") or "Could not verify FYERS position quantity")
        if any(row.get("symbol") == symbol and row.get("netQty")
               and _product_from_fyers(row.get("productType")) is None for row in rows):
            raise OrderError(f"FYERS position product is unknown for {symbol}")
        matches = [
            row.get("netQty") for row in rows
            if row.get("symbol") == symbol and _product_from_fyers(row.get("productType")) == product
        ]
        if not matches:
            return 0
        if len(matches) != 1 or type(matches[0]) is not int:
            raise OrderError(f"Ambiguous FYERS {product.value} position for {symbol}")
        return matches[0]

    async def get_funds(self) -> dict:
        await self._acquire_account_read()
        resp = await asyncio.to_thread(self._model.funds)
        if resp.get("s") != "ok":
            raise OrderError(resp.get("message", "Could not fetch funds"))
        limits = {row["title"]: row.get("equityAmount") for row in resp.get("fund_limit", [])}
        return {"cash": limits.get("Available Balance"), "limits": limits}

    async def get_history(
        self, symbol: str, resolution: Resolution, start: date, end: date
    ) -> list[Candle]:
        return await self._get_history_range(symbol, resolution, start, end, continuous=True)

    async def get_contract_history(
        self, symbol: str, resolution: Resolution, start: date, end: date
    ) -> list[Candle]:
        return await self._get_history_range(symbol, resolution, start, end, continuous=False)

    async def get_backtest_execution_history(
        self, symbol: str, start: date, end: date,
    ) -> list[Candle]:
        # Seconds history is limited to recent dates and eligible FYERS plans.
        start = max(start, datetime.now(IST).date() - timedelta(days=29))
        if start > end:
            return []
        return await self._get_history_chunk(symbol, "5S", start, end, continuous=False)

    async def _get_history_range(
        self, symbol: str, resolution: Resolution, start: date, end: date, *, continuous: bool
    ) -> list[Candle]:
        # Fyers rejects daily/weekly/monthly history windows longer than 366 calendar days.
        # The strategy tester asks for extra daily warm-up data, so split it transparently.
        chunks: list[Candle] = []
        chunk_start = start
        while chunk_start <= end:
            chunk_end = min(end, chunk_start + timedelta(days=365))
            chunks.extend(await self._get_history_chunk(
                symbol, resolution, chunk_start, chunk_end, continuous=continuous,
            ))
            chunk_start = chunk_end + timedelta(days=1)
        return chunks

    async def _get_history_chunk(
        self, symbol: str, resolution: Resolution | Literal["5S"], start: date, end: date, *, continuous: bool
    ) -> list[Candle]:
        await self._acquire_data_read()
        resp = await asyncio.to_thread(self._model.history, {
            "symbol": symbol, "resolution": resolution, "date_format": "1",
            "range_from": start.isoformat(), "range_to": end.isoformat(),
            "cont_flag": "1" if continuous else "0",
        })
        if resp.get("s") == "no_data":
            return []
        if resp.get("s") != "ok":
            raise OrderError(resp.get("message", f"Could not fetch history for {symbol}"))
        return [
            Candle(datetime.fromtimestamp(ts, tz=timezone.utc), o, h, low, c, v)
            for ts, o, h, low, c, v in resp.get("candles", [])
        ]


    async def get_depth(
        self, symbol: str, *, stream_max_age: float | None = None,
    ) -> Depth | None:
        cached = (
            await self.get_stream_depth(symbol)
            if stream_max_age is None
            else await self.get_stream_depth(symbol, max_age=stream_max_age)
        )
        if cached:
            return cached
        resp = await self._read_pricing(self._model.depth, {"symbol": symbol, "ohlcv_flag": 1})
        if resp.get("s") != "ok":
            raise OrderError(resp.get("message", f"Could not fetch market depth for {symbol}"))
        book = (resp.get("d") or {}).get(symbol)
        if not book:
            return None
        best = lambda side: next((r for r in book.get(side) or [] if r.get("price")), {})
        bid, ask = best("bids"), best("ask")
        quantity = lambda row: int(row.get("volume") or row.get("qty") or row.get("quantity") or 0) or None
        return Depth(
            bid=float(bid.get("price") or 0), ask=float(ask.get("price") or 0),
            source="rest", age_ms=0.0,
            bid_quantity=quantity(bid), ask_quantity=quantity(ask),
        )

    def stream_depth_snapshot(
        self, symbol: str, *, max_age: float | None = None,
    ) -> Depth | None:
        """Fresh full-mode WebSocket BBO only."""
        accepted_age = LIVE_BBO_MAX_AGE if max_age is None else min(max_age, LIVE_BBO_MAX_AGE)
        if self._arrow_depth is not None:
            if depth := self._arrow_depth.snapshot(symbol, accepted_age):
                return depth
        cached = self._live_depth.get(symbol)
        if cached is not None:
            observed, depth = cached
            age = monotonic() - observed
            if 0 <= age <= accepted_age:
                return replace(depth, source="stream", age_ms=age * 1000)
            # An exit can require a tighter age without invalidating a quote still fresh enough
            # for ordinary entry pricing and other consumers.
            if age < 0 or age > LIVE_BBO_MAX_AGE:
                self._live_depth.pop(symbol, None)
        return None

    def health(self) -> dict:
        health = super().health()
        if self._arrow_depth is not None:
            health["arrow_depth"] = self._arrow_depth.health()
        return health

    def stream_index_snapshot(self, symbol: str) -> tuple[float, int] | None:
        return self._index_snapshots.get(symbol)

    async def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        resp = await self._read_pricing(self._model.quotes, {"symbols": ",".join(symbols)})
        if resp.get("s") != "ok":
            raise OrderError(resp.get("message", "Could not fetch quotes"))
        return {d["n"]: d["v"]["lp"] for d in resp.get("d", [])
                if d.get("s") == "ok" and isinstance(d.get("v"), dict) and "lp" in d["v"]}

    async def get_session_opens(self, symbols: list[str]) -> dict[str, float]:
        prices: dict[str, float] = {}
        # Standard-plan quotes are limited to 50 symbols per request.
        for offset in range(0, len(symbols), 50):
            batch = set(symbols[offset:offset + 50])
            await self._acquire_data_read()
            resp = await asyncio.to_thread(self._model.quotes, {"symbols": ",".join(sorted(batch))})
            if resp.get("s") != "ok":
                raise OrderError(resp.get("message", "Could not fetch session opens"))
            rows = {row.get("n"): row for row in resp.get("d", []) if row.get("s") == "ok"}
            if not batch <= rows.keys():
                raise OrderError("FYERS did not return quotes for all listed contracts")
            for symbol in batch:
                try:
                    quote = rows[symbol]["v"]
                    opening, volume = float(quote["open_price"]), float(quote["volume"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise OrderError(f"Invalid FYERS opening quote for {symbol}") from exc
                if math.isfinite(opening) and opening > 0 and volume > 0:
                    prices[symbol] = opening
        return prices
