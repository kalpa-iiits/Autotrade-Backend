"""Arrow HFT market depth for the FYERS account's watched instruments."""

import asyncio
import json
import logging
import ssl
from collections.abc import Awaitable, Callable
from dataclasses import replace
from threading import Lock, RLock
from time import monotonic, time_ns

from pyarrow_client import ConnectionConfig, HFTDataStream

from app.brokers.base import Depth

log = logging.getLogger(__name__)
Token = tuple[int, int]  # exchange segment, exchange instrument ID
INTERVAL_MS = 50
REQUEST_LIMIT = 512
CONNECTION_LIMIT = 1024
SUBSCRIPTION_RETRY_SECONDS = 1.0
SUBSCRIPTION_ERROR = "Arrow HFT subscription request rejected in whole or in part"
NANOSECONDS_PER_SECOND = 1_000_000_000
UNIX_2000 = 946_684_800


class VerifiedArrowSocket:
    def __init__(self, config: ConnectionConfig) -> None:
        super().__init__(config)
        self.subscription_lock = RLock()
        self._stopping = False

    def connect(self):
        with self.subscription_lock:
            if not self._stopping:
                super().connect()

    def _on_open(self, ws):
        with self.subscription_lock:
            if not self._stopping:
                super()._on_open(ws)
                return
        ws.close()

    def _run_forever_kwargs(self, url: str) -> dict:
        # SDK 1.10.0 disables certificate validation in its base WebSocket class.
        options = super()._run_forever_kwargs(url)
        options["sslopt"] = {"cert_reqs": ssl.CERT_REQUIRED, "check_hostname": True}
        return options

    def _on_error(self, ws, error):
        # SDK error logging formats the exception, which can contain the authenticated URL.
        super()._on_error(ws, type(error).__name__)

    def disconnect(self):
        with self.subscription_lock:
            self._stopping = True
            self.config.enable_reconnect = False
            self._clear_timers()
        super().disconnect()


class ArrowSocket(VerifiedArrowSocket, HFTDataStream):
    def _on_open(self, ws):
        # The SDK's built-in replay interprets segmented token keys as symbol names.
        # Serialize with sends so only our explicit 50 ms subscriptions are restored.
        with self.subscription_lock:
            self.subscriptions["full"].clear()
            super()._on_open(ws)

    def _send_message(self, message: dict) -> None:
        # The SDK logs and swallows send failures. Let the feed retry failed subscriptions.
        self.ws.send(json.dumps(message))


class ArrowDepthFeed:
    def __init__(
        self, app_id: str, access_token: str,
        resolve: Callable[[set[str]], Awaitable[dict[str, Token]]],
        on_tick: Callable[[str, float, int, int | None, int | None], None] | None = None,
    ) -> None:
        self._app_id = app_id
        self._access_token = access_token
        self._resolve = resolve
        self._publish_tick = on_tick
        self._wanted: set[str] = set()
        self._task: asyncio.Task | None = None
        self._changed = asyncio.Event()
        self._lock = Lock()  # Shared by the event loop and SDK callback thread.
        self._generation = 0
        self._connected = False
        self._error: str | None = None
        self._quotes_received = 0
        self._active: dict[Token, str] = {}
        self._confirmed: set[Token] = set()
        self._retry_subscribe = False
        self._books: dict[str, tuple[float, Depth]] = {}
        self._indices: dict[str, tuple[float, int]] = {}
        self._last_trades: dict[str, tuple[int, int]] = {}

    def watch(self, symbols: set[str]) -> None:
        wanted = set(symbols) if self._publish_tick else {
            symbol for symbol in symbols if symbol.startswith("NSE:") and not symbol.endswith("-INDEX")
        }
        if wanted == self._wanted:
            return
        with self._lock:
            for symbol in self._wanted - wanted:
                self._books.pop(symbol, None)
                self._indices.pop(symbol, None)
                self._last_trades.pop(symbol, None)
            self._wanted = wanted
        self._changed.set()
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        with self._lock:
            self._wanted.clear()
            self._books.clear()
            self._indices.clear()
            self._last_trades.clear()
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def health(self) -> dict:
        with self._lock:
            return {
                "interval_ms": INTERVAL_MS,
                "connected": self._connected,
                "quotes_received": self._quotes_received,
                "error": self._error,
            }

    def snapshot(self, symbol: str, max_age: float) -> Depth | None:
        with self._lock:
            cached = self._books.get(symbol)
        if cached is not None:
            observed, depth = cached
            age = monotonic() - observed
            if 0 <= age <= max_age:
                return replace(depth, age_ms=age * 1000)
        return None

    def index_snapshot(self, symbol: str) -> tuple[float, int] | None:
        with self._lock:
            if snapshot := self._indices.get(symbol):
                price, timestamp_ns = snapshot
                return price, timestamp_ns // NANOSECONDS_PER_SECOND
        return None

    def _on_tick(self, tick: dict) -> None:
        received = monotonic()
        server_ns = tick.get("ts") or 0
        token = tick["exch_seg"], tick["token"]
        bid = max(tick["bid_px"][0], 0) / 100
        ask = max(tick["ask_px"][0], 0) / 100
        price = tick["ltp"] / 100
        traded = tick.get("ltt") or 0
        volume = tick.get("volume") or 0
        with self._lock:
            symbol = self._active.get(token)
            if not self._connected or symbol not in self._wanted:
                return
            is_index = symbol.endswith("-INDEX")
            if is_index:
                # Arrow NSE spot packets can carry a non-epoch clock in ts while ltt
                # holds the actual quote time in Unix seconds. Never use arrival time.
                if server_ns < UNIX_2000 * NANOSECONDS_PER_SECOND:
                    server_ns = traded * NANOSECONDS_PER_SECOND
                if server_ns < UNIX_2000 * NANOSECONDS_PER_SECOND or price <= 0:
                    return
                previous_index = self._indices.get(symbol)
                if previous_index is not None and server_ns < previous_index[1]:
                    return
                self._indices[symbol] = (price, server_ns)
            # Account for buffered packets using the exchange timestamp.
            if server_ns:
                received -= max(0, time_ns() - server_ns) / NANOSECONDS_PER_SECOND
            previous = self._books.get(symbol)
            if previous is not None and received < previous[0]:
                return
            self._confirmed.add(token)
            if not (bid or ask) or (ask and bid > ask):
                self._books.pop(symbol, None)
            else:
                self._books[symbol] = (received, Depth(
                    bid, ask, source="stream",
                    bid_quantity=(max(0, tick["bid_size"][0]) or None) if bid else None,
                    ask_quantity=(max(0, tick["ask_size"][0]) or None) if ask else None,
                ))
                self._quotes_received += 1
            publish = is_index
            if self._publish_tick is not None and not publish and traded > 0 and price > 0 and volume > 0:
                previous_trade = self._last_trades.get(symbol)
                # Full packets include the last trade even when only the book changed.
                # Seed the first snapshot. Volume distinguishes trades in the same second.
                new_session = previous_trade is not None and traded // 86_400 > previous_trade[0] // 86_400
                if previous_trade is None or new_session or (
                    traded >= previous_trade[0] and volume > previous_trade[1]
                ):
                    self._last_trades[symbol] = traded, volume
                    publish = previous_trade is not None and not new_session
        if publish and self._publish_tick is not None and monotonic() - received <= 1:
            self._publish_tick(symbol, price, round(received * 1e9), traded or None,
                               volume if type(volume) is int and volume > 0 else None)

    @staticmethod
    def _send(socket: ArrowSocket, changed: set[Token], *, subscribe: bool) -> None:
        tokens = sorted(changed)
        for start in range(0, len(tokens), REQUEST_LIMIT):
            segments: dict[int, list[int]] = {}
            for segment, token in tokens[start:start + REQUEST_LIMIT]:
                segments.setdefault(segment, []).append(token)
            if subscribe:
                socket.subscribe_by_segment("full", segments, latency=INTERVAL_MS)
            else:
                socket.unsubscribe_by_segment("full", segments)

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        socket = ArrowSocket(ConnectionConfig(appID=self._app_id, token=self._access_token))

        def connection(connected: bool, error: str | None = None) -> None:
            with self._lock:
                self._generation += 1
                self._connected = connected
                self._error = error
                self._active.clear()
                self._confirmed.clear()
                self._retry_subscribe = False
                self._books.clear()
                self._indices.clear()
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._changed.set)

        def response(result: dict) -> None:
            with self._lock:
                if not self._connected or result.get("request_type") != 0:
                    return
                if not result.get("error_count") and result.get("error_code") == "SUCCESS":
                    if not self._retry_subscribe and self._error == SUBSCRIPTION_ERROR:
                        self._error = None
                    return
                self._error = SUBSCRIPTION_ERROR
                self._retry_subscribe = True
            loop.call_soon_threadsafe(self._changed.set)

        socket.on_connect = lambda: connection(True)
        socket.on_disconnect = lambda: connection(False, "Arrow HFT disconnected")
        socket.on_error = lambda _: connection(False, "Arrow HFT connection error")
        socket.on_full_tick = self._on_tick
        socket.on_response = response
        sent: set[Token] = set()
        generation = -1
        try:
            socket.connect()
            while True:
                await self._changed.wait()
                self._changed.clear()
                with self._lock:
                    retry = self._retry_subscribe
                if retry:
                    await asyncio.sleep(SUBSCRIPTION_RETRY_SECONDS)
                wanted = set(self._wanted)
                try:
                    resolved = await self._resolve(wanted)
                except Exception:
                    log.warning("Could not resolve NSE instruments for Arrow HFT")
                    with self._lock:
                        self._error = "Could not load instrument tokens"
                    try:
                        await asyncio.wait_for(self._changed.wait(), timeout=30)
                    except TimeoutError:
                        self._changed.set()
                    continue

                with self._lock:
                    if not self._connected:
                        continue
                    if generation != self._generation:
                        generation = self._generation
                        sent.clear()
                    supported = sorted(wanted & self._wanted & resolved.keys())
                    active = {resolved[symbol]: symbol for symbol in supported[:CONNECTION_LIMIT]}
                    for token, symbol in self._active.items():
                        if active.get(token) != symbol:
                            self._books.pop(symbol, None)
                            self._indices.pop(symbol, None)
                    self._active = active
                    target = set(self._active)
                    self._confirmed.intersection_update(target)
                    retry_tokens = target - self._confirmed if self._retry_subscribe else set()
                    self._retry_subscribe = False
                    if not retry_tokens and self._error == SUBSCRIPTION_ERROR:
                        self._error = None
                # Run SDK sends off the event loop. Wait out cancellation before closing the
                # socket so an old send cannot race a reconnect or shutdown on this worker.
                send = asyncio.create_task(asyncio.to_thread(
                    self._update_subscriptions, socket, generation, sent - target, (target - sent) | retry_tokens,
                ))
                try:
                    await asyncio.shield(send)
                except asyncio.CancelledError:
                    await send
                    raise
                except Exception:
                    log.warning("Arrow HFT subscription send failed, retrying")
                    with self._lock:
                        if generation == self._generation:
                            self._error = SUBSCRIPTION_ERROR
                            self._retry_subscribe = True
                    self._changed.set()
                    continue
                sent = target
        finally:
            await asyncio.to_thread(socket.disconnect)
            with self._lock:
                self._connected = False
                self._active.clear()
                self._confirmed.clear()
                self._books.clear()
                self._indices.clear()

    def _update_subscriptions(
        self, socket: ArrowSocket, generation: int, gone: set[Token], new: set[Token],
    ) -> None:
        with socket.subscription_lock:
            with self._lock:
                if not self._connected or generation != self._generation:
                    return
            if not socket.connected():
                raise ConnectionError("Arrow HFT socket is unavailable")
            self._send(socket, gone, subscribe=False)
            self._send(socket, new, subscribe=True)
