import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime
from time import monotonic_ns
from typing import Awaitable, Callable, Literal

from app.orders.schemas import Order, PlaceOrder, Position, _now, moves_backwards

log = logging.getLogger(__name__)

# Called whenever an order changes state (filled, cancelled, ...).
OrderListener = Callable[[Order], Awaitable[None]]
# Called on every price tick: (symbol, price).
TickListener = Callable[[str, float], Awaitable[None]]
# Strategy listeners can keep the broker's original receipt and trade timestamps.
StrategyTickListener = Callable[
    [str, float, datetime, int, int | None, int | None], Awaitable[None]
]
# Called after a stream reconnected (not on the first connect): updates may have been missed.
ReconnectListener = Callable[[], Awaitable[None]]
# Called immediately before one physical broker API request. The callback may durably reserve
# quota or raise OrderError; trigger-time calls omit it entirely.
RequestPermit = Callable[[], Awaitable[None]]


def immediate_order_listener(listener: OrderListener) -> OrderListener:
    """Mark a quick in-memory listener that must run before deferred order bookkeeping.

    A broker may release its market-data event pump after these listeners have applied an
    update, while slower listeners continue on the broker's ordered background chain.
    """
    setattr(listener, "_immediate_order_listener", True)
    return listener


# Candle sizes every broker supports: daily and 1-minute.
Resolution = Literal["D", "1"]


@dataclass(frozen=True)
class Candle:
    start: datetime  # timezone-aware
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class Instrument:
    """One broker-native instrument shown by symbol search."""

    symbol: str
    ticker: str
    name: str
    kind: Literal["stock", "index", "option", "future"]


@dataclass(frozen=True)
class Depth:
    """The best bid and ask: the prices an order can trade at right now (0 when a side is empty)."""

    bid: float
    ask: float
    # Optional execution telemetry. Excluded from equality so existing broker-neutral callers
    # and tests can continue comparing only the executable prices.
    source: str | None = field(default=None, compare=False)
    age_ms: float | None = field(default=None, compare=False)
    bid_quantity: int | None = field(default=None, compare=False)
    ask_quantity: int | None = field(default=None, compare=False)


@dataclass(frozen=True)
class OptionContract:
    """One listed option on an underlying, in the broker's own symbol spelling."""

    symbol: str
    kind: Literal["CE", "PE"]
    strike: float
    expiry: date  # IST trading day it expires
    lot: int


@dataclass(frozen=True)
class OptionGreeks:
    """Live option-chain values used to choose a contract before an entry."""

    symbol: str
    kind: Literal["CE", "PE"]
    strike: float
    expiry: date
    delta: float
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None
    iv: float | None = None
    ltp: float | None = None
    bid: float | None = None
    ask: float | None = None


class OrderError(Exception):
    """An order request the broker refused (unknown symbol, cannot cancel, ...)."""


class MissingCredentials(ValueError):
    """The broker cannot start until the user logs in / configures credentials."""


class Broker(ABC):
    """Interface every broker (paper, Fyers, Zerodha, ...) implements."""

    client_order_id_length = 20
    check_broker_order_tags = False

    def __init__(self) -> None:
        self._order_listeners: list[OrderListener] = []
        self._tick_listeners: list[TickListener] = []
        self._strategy_tick_listeners: list[StrategyTickListener] = []
        self._reconnect_listeners: list[ReconnectListener] = []
        # Last known state per order id, for brokers that report orders via _record.
        self._orders: dict[str, Order] = {}
        # Slow order listeners (ledger, UI fan-out) retain their order without holding a broker's
        # market-data pump. Ordinary order methods still await this chain before returning.
        self._deferred_order_tail: asyncio.Task[None] | None = None
        self.ticks_received = 0
        self.last_tick_at: datetime | None = None
        # Latest problem with the streaming connection (shown on /health); None when fine.
        self.stream_error: str | None = None

    def on_order_update(self, listener: OrderListener) -> None:
        self._order_listeners.append(listener)

    def on_tick(self, listener: TickListener) -> None:
        self._tick_listeners.append(listener)

    def on_strategy_tick(self, listener: StrategyTickListener) -> None:
        self._strategy_tick_listeners.append(listener)

    def on_reconnect(self, listener: ReconnectListener) -> None:
        self._reconnect_listeners.append(listener)

    async def _emit_reconnect(self) -> None:
        for listener in self._reconnect_listeners:
            await listener()

    def health(self) -> dict:
        return {
            "ticks_received": self.ticks_received,
            "last_tick_at": self.last_tick_at.isoformat() if self.last_tick_at else None,
            "stream_error": self.stream_error,
            "order_updates_pending": self._deferred_order_tail is not None,
        }

    @property
    def order_updates_pending(self) -> bool:
        """Whether an order update is still waiting for durable/UI listeners."""
        return self._deferred_order_tail is not None

    async def _emit_order(self, order: Order, *, wait_for_deferred: bool = True) -> None:
        immediate = [
            listener for listener in self._order_listeners
            if getattr(listener, "_immediate_order_listener", False)
        ]
        deferred = [
            listener for listener in self._order_listeners
            if not getattr(listener, "_immediate_order_listener", False)
        ]

        immediate_error: BaseException | None = None
        try:
            for listener in immediate:
                await listener(order)
        except BaseException as error:
            # Bookkeeping must still receive the broker update if an in-memory consumer fails.
            immediate_error = error

        if deferred:
            previous = self._deferred_order_tail

            async def dispatch() -> None:
                if previous is not None:
                    try:
                        await previous
                    except (Exception, asyncio.CancelledError):
                        # Its failure was logged by its own callback. Preserve ordering, then keep
                        # later broker updates moving instead of poisoning the whole chain.
                        pass
                for listener in deferred:
                    await listener(order)

            task = asyncio.create_task(dispatch())
            self._deferred_order_tail = task

            def finished(done: asyncio.Task[None]) -> None:
                if self._deferred_order_tail is done:
                    self._deferred_order_tail = None
                try:
                    done.result()
                except asyncio.CancelledError:
                    pass
                except Exception:
                    log.exception("Error handling deferred broker order update %s", order.id)

            task.add_done_callback(finished)
            if wait_for_deferred:
                await asyncio.shield(task)

        if immediate_error is not None:
            raise immediate_error

    async def _drain_order_updates(self, timeout: float | None = None) -> None:
        """Wait for deferred order listeners, including work appended while draining.

        A timeout is used by shutdown paths so an unavailable database cannot hang process
        termination forever. Normal order methods use no timeout and retain their durability
        barrier before returning to the caller.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout if timeout is not None else None
        while (tail := self._deferred_order_tail) is not None:
            try:
                if deadline is None:
                    await asyncio.shield(tail)
                else:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    await asyncio.wait_for(asyncio.shield(tail), timeout=remaining)
            except asyncio.TimeoutError:
                log.error("Timed out draining deferred broker order updates")
                return
            except (Exception, asyncio.CancelledError):
                # The task's callback records the error. A later tail may still need draining.
                pass
            if self._deferred_order_tail is tail:
                self._deferred_order_tail = None

    async def _record(self, order: Order, *, wait_for_deferred: bool = True) -> Order:
        """Store the latest state of an order and broadcast it if anything changed. Repeated
        updates, and stale ones that would move the order backwards, are dropped.
        Returns the order's latest state."""
        order.broker_update_ns = order.broker_update_ns or monotonic_ns()
        prev = self._orders.get(order.id)
        if prev is not None:
            # A socket update can race ahead of the REST acknowledgement. Preserve the exact
            # response timing on whichever order state wins that race.
            if order.broker_response_ns is not None and prev.broker_response_ns is None:
                prev.broker_response_ns = order.broker_response_ns
                prev.broker_response_at = order.broker_response_at
            order.broker_response_ns = order.broker_response_ns or prev.broker_response_ns
            order.broker_response_at = order.broker_response_at or prev.broker_response_at
            # Metadata-only socket updates are not broadcast, but must still enrich the
            # retained order so a later native-async waiter can correlate by broker action id.
            prev.client_order_id = prev.client_order_id or order.client_order_id
            # id_fyers identifies the action, not the exchange order. A later modify/cancel on
            # the same order must replace the placement action id even when state is unchanged.
            prev.fyers_id = order.fyers_id or prev.fyers_id
            prev.exchange_order_id = prev.exchange_order_id or order.exchange_order_id
            prev.broker_event_at = order.broker_event_at or prev.broker_event_at
            if (
                prev.status, prev.filled_quantity, prev.filled_price,
                prev.limit_price, prev.trigger_price, prev.order_type,
            ) == (
                order.status, order.filled_quantity, order.filled_price,
                order.limit_price, order.trigger_price, order.order_type,
            ) or moves_backwards(prev.status, prev.filled_quantity, order.status, order.filled_quantity):
                if wait_for_deferred:
                    await self._drain_order_updates()
                return prev
            order.created_at = prev.created_at
            order.client_order_id = order.client_order_id or prev.client_order_id
            order.product = order.product or prev.product
            order.fyers_id = order.fyers_id or prev.fyers_id
            order.exchange_order_id = order.exchange_order_id or prev.exchange_order_id
            order.broker_event_at = order.broker_event_at or prev.broker_event_at
        order.updated_at = _now()
        self._orders[order.id] = order
        await self._emit_order(order, wait_for_deferred=wait_for_deferred)
        return order

    async def _emit_tick(
        self, symbol: str, price: float, *, received_ns: int | None = None,
        traded_epoch: int | None = None, traded_volume: int | None = None,
    ) -> None:
        # A tick without a usable price (Fyers sends "ltp": null, e.g. around reconnects) is
        # dropped here, for every broker: charts and strategies can't do anything with it.
        if isinstance(price, bool) or not isinstance(price, (int, float)) or not price > 0:
            log.debug("Dropping tick for %s without a price: %r", symbol, price)
            return
        # Listeners must be quick (record, enqueue): slow work runs on their own tasks.
        self.ticks_received += 1
        self.last_tick_at = _now()
        if self._strategy_tick_listeners:
            observed_ns = monotonic_ns() if received_ns is None else received_ns
            for strategy_listener in self._strategy_tick_listeners:
                await strategy_listener(symbol, price, self.last_tick_at, observed_ns, traded_epoch, traded_volume)
        for listener in self._tick_listeners:
            await listener(symbol, price)

    async def start(self) -> None:
        """Connect / start background tasks."""

    async def stop(self) -> None:
        """Disconnect / stop background tasks."""

    async def subscribe(self, symbols: list[str]) -> None:
        """Start streaming ticks for these symbols (no-op if the broker streams everything)."""

    async def unsubscribe(self, symbols: list[str]) -> None:
        """Stop streaming ticks for symbols no client wants any more."""

    async def get_stream_depth(
        self, symbol: str, *, max_age: float | None = None,
    ) -> Depth | None:
        """Return only a fresh streamed BBO, without making a REST request."""
        return self.stream_depth_snapshot(symbol, max_age=max_age)

    def stream_depth_snapshot(self, symbol: str, *, max_age: float | None = None) -> Depth | None:
        """Read the broker's local streaming book without I/O."""
        return None

    def stream_index_snapshot(self, symbol: str) -> tuple[float, int] | None:
        """Return the cached index price and its exchange feed timestamp, if supported."""
        return None

    @abstractmethod
    async def place_order(self, req: PlaceOrder) -> Order: ...

    async def place_orders(self, requests: list[PlaceOrder]) -> list[Order]:
        """Place related orders together when supported, otherwise preserve their sequence."""
        return [await self.place_order(request) for request in requests]

    @abstractmethod
    async def cancel_order(self, order_id: str) -> Order: ...

    @abstractmethod
    async def get_orders(self) -> list[Order]: ...

    @abstractmethod
    async def get_positions(self) -> list[Position]: ...

    @abstractmethod
    async def get_funds(self) -> dict: ...

    async def get_quotes(self, symbols: list[str]) -> dict[str, float]:
        """Last traded price per symbol. Unknown symbols are left out."""
        raise OrderError(f"{type(self).__name__} does not provide quotes")

    async def get_session_opens(self, symbols: list[str]) -> dict[str, float]:
        """Current session opening prices for symbols that have traded."""
        raise OrderError(f"{type(self).__name__} does not provide session opening quotes")

    async def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        """Tradable cash-market instruments, using this broker's exact symbol spelling."""
        raise OrderError(f"{type(self).__name__} does not provide an instrument catalogue")

    async def get_depth(
        self, symbol: str, *, stream_max_age: float | None = None,
    ) -> Depth | None:
        """Best bid and ask for `symbol`, or None if this broker doesn't provide market depth."""
        return None

    async def modify_order(self, order_id: str, limit_price: float) -> Order:
        """Move an open limit order to a new price (quantity unchanged)."""
        raise OrderError(f"{type(self).__name__} can't modify orders")

    async def _record_price(self, order_id: str, limit_price: float) -> Order:
        """Store and broadcast an order's new limit price after a modify. Not via _record: it
        drops updates whose status and fills haven't changed, which a price change doesn't."""
        order = self._orders.get(order_id)
        if order is None:
            order = next((o for o in await self.get_orders() if o.id == order_id), None)
        if order is None:
            raise OrderError(f"Order {order_id!r} modified but not found in orderbook")
        order = order.model_copy(update={"limit_price": limit_price, "updated_at": _now()})
        self._orders[order_id] = order
        await self._emit_order(order)
        return order

    async def get_tick_size(self, symbol: str) -> float | None:
        """The exchange's minimum price step for `symbol`, or None if unknown."""
        return None

    async def get_lot_size(self, symbol: str) -> int | None:
        """The exchange's trading lot for `symbol` (1 for cash equities), or None if unknown."""
        return None

    async def get_option_contracts(self, underlying: str) -> list[OptionContract]:
        """Every unexpired CE/PE listed on `underlying` (e.g. the NIFTY 50 index); empty if the
        broker lists none or can't say."""
        return []

    async def get_option_catalogue(self) -> dict[str, list[OptionContract]]:
        """Listed options grouped by the broker's underlying ticker."""
        return {}

    async def get_future_instruments(self) -> list[Instrument]:
        """Listed futures in the broker's own symbol format."""
        return []

    async def get_option_greeks(
        self, underlying: str, expiry: date, strike_count: int = 50,
        *, request_permit: RequestPermit | None = None,
    ) -> list[OptionGreeks]:
        """Live Greeks for one expiry. Brokers without a Greeks API return an empty list."""
        return []

    async def get_history(
        self, symbol: str, resolution: Resolution, start: date, end: date
    ) -> list[Candle]:
        """Candles from `start` to `end` (inclusive), oldest first. May include today's
        unfinished candle."""
        raise OrderError(f"{type(self).__name__} does not provide price history")

    async def get_contract_history(
        self, symbol: str, resolution: Resolution, start: date, end: date
    ) -> list[Candle]:
        """History for the exact symbol, with no rollover into other expiries."""
        return await self.get_history(symbol, resolution, start, end)

    async def get_backtest_execution_history(
        self, symbol: str, start: date, end: date,
    ) -> list[Candle]:
        """Optional five-second history for the exact contract."""
        return []
