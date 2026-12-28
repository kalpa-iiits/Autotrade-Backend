"""Owns one broker account's live connection, so its apps (orders, tickers, strategies) share
it and a broker login can reconnect it. There is one per broker account."""

import asyncio
import inspect
import logging
from datetime import date, datetime
from decimal import Decimal
from time import monotonic_ns
from typing import TYPE_CHECKING, Awaitable, Callable
from zoneinfo import ZoneInfo

from app.accounts.models import BrokerApiUsage
from app.brokers import Broker, MissingCredentials, OrderError
from app.brokers.base import OrderListener, StrategyTickListener, TickListener
from app.brokers.paper import PaperBroker
from app.core import db
from app.core.config import Settings
from app.core.db import utcnow
from app.core.market import in_market_hours
from app.core.ratelimit import RateLimiter
from app.orders.history import find_by_client_order_id, recorded_states
from app.orders.schemas import Order, OrderStatus, PlaceOrder, moves_backwards, new_client_order_id


log = logging.getLogger(__name__)
IST = ZoneInfo("Asia/Kolkata")
OPTION_CHAIN_RESOURCE = "option_chain_warm"

if TYPE_CHECKING:
    from app.brokers.arrow import ArrowBroker
    from app.brokers.fyers import FyersBroker


class BrokerNotConnected(OrderError):
    pass


class DailyApiQuotaExceeded(OrderError):
    pass


def _today_ist() -> date:
    return datetime.now(IST).date()


def _money(value: float | Decimal | None) -> Decimal | None:
    return Decimal(str(value)).quantize(Decimal("0.0001")) if value is not None else None


def _state(order: Order) -> tuple[str, int, Decimal | None, Decimal | None, str]:
    """What the ledger records about an order, normalised the way the ledger stores it."""
    filled = order.filled_quantity
    if order.status == OrderStatus.FILLED and not filled:
        filled = order.quantity
    return (
        order.status.value,
        filled,
        _money(order.filled_price) if order.filled_price else None,
        _money(order.limit_price),
        order.order_type.value,
    )


class BrokerService:
    def __init__(
        self,
        settings: Settings,
        broker_factory: Callable[[], Awaitable[Broker]],
        name: str,
        account_id: int | None = None,
        records_reliable: Callable[[], bool] = lambda: True,
    ) -> None:
        self.settings = settings
        self.name = name  # paper / fyers / zerodha
        self.account_id = account_id
        # Builds the account's broker from its stored credentials and today's token; raises
        # MissingCredentials while it can't (no credentials, not logged in today ...).
        self._broker_factory = broker_factory
        # False while the trade ledger has updates it could not save: then the database can't
        # be trusted to say whether an order was already placed, so the broker is asked.
        self.records_reliable = records_reliable
        self.broker: Broker | None = None
        self._managed_fyers: FyersBroker | None = None
        self.not_connected_reason = "Broker not started"
        self._order_listeners: list[OrderListener] = []
        self._tick_listeners: list[TickListener] = []
        self._strategy_tick_listeners: list[StrategyTickListener] = []
        # Each returns symbols someone still needs (ticker clients, running strategies...).
        self._watchers: list[Callable[[], set[str]]] = []
        # client order id -> the placement in progress, so a concurrent retry joins it.
        self._placing: dict[str, asyncio.Future[Order]] = {}
        # Dispatch-first persistence is deliberately not on the broker-response critical path.
        # Retain and observe every task so caller cancellation cannot abandon it and a later
        # exception is never reported merely as an un-retrieved background-task failure.
        self._deferred_prepared_tasks: set[asyncio.Future[None]] = set()
        # Client order ids whose placement failed without an answer: it may have gone through.
        self._unknown_outcome: set[str] = set()
        # FYERS applies these ceilings jointly to transactions and user-info calls. Use the
        # Standard account limits and keep capacity for protective orders in both windows.
        reserve = int(settings.broker_exit_priority_borrow > 0)
        fyers_limits = ((1.0, 10, reserve), (60.0, 200, 12 * reserve))
        limits = {"fyers": fyers_limits, "arrow": ((1.0, 10, reserve),)}
        self._orders_limit = RateLimiter(
            settings.broker_orders_per_second,
            priority_borrow=(
                settings.broker_exit_priority_borrow
                if settings.broker_orders_per_second < 10 else 0
            ),
            rolling_limits=limits.get(name, ()),
        )
        # The Standard data budget is separate. Reserve room for depth/quote pricing while an
        # option-chain warm-up or historical query is using the account's data APIs.
        self._fyers_data_limit = (RateLimiter(5, rolling_limits=((1.0, 5, 1), (60.0, 50, 5)))
                                  if name == "fyers" else None)
        # Background option-chain permits are serialized per account service. Each permitted
        # physical request is committed before it is sent, so restart cannot reset the budget.
        self._api_usage_lock = asyncio.Lock()
        self._api_usage_counts: dict[tuple[date, str], int] = {}
        self._resync_lock = asyncio.Lock()
        self._resync_task: asyncio.Task | None = None
        self._ordinary_fyers_orderbook_read: asyncio.Task[list[Order]] | None = None
        self._priority_fyers_resyncs = 0
        self.last_resync_at: datetime | None = None
        self.last_resync_error: str | None = None
        self.resynced_orders = 0  # updates replayed because a socket never delivered them

    def on_order_update(self, listener: OrderListener) -> None:
        self._order_listeners.append(listener)

    def on_tick(self, listener: TickListener) -> None:
        self._tick_listeners.append(listener)

    def on_strategy_tick(self, listener: StrategyTickListener) -> None:
        self._strategy_tick_listeners.append(listener)

    def add_watcher(self, watcher: Callable[[], set[str]]) -> None:
        self._watchers.append(watcher)

    def watched_symbols(self) -> set[str]:
        """Symbols to keep subscribed; re-subscribed whenever the broker (re)connects."""
        return set().union(*(w() for w in self._watchers))

    def option_chain_warm_available(self, daily_limit: int) -> bool:
        """Fast local gate after today's durable limit has been observed as exhausted."""
        count = self._api_usage_counts.get((_today_ist(), OPTION_CHAIN_RESOURCE))
        return count is None or count < daily_limit

    async def reserve_option_chain_request(self, daily_limit: int) -> None:
        """Durably reserve one physical background option-chain request for today.

        The trigger path never calls this method. A committed reservation is deliberately not
        rolled back after a broker error because the API request still consumed broker quota.
        """
        if self.account_id is None:
            raise DailyApiQuotaExceeded("Option-chain quota requires a broker account")
        if daily_limit <= 0:
            raise DailyApiQuotaExceeded("Daily option-chain warm-up quota is disabled")
        day = _today_ist()
        key = (day, OPTION_CHAIN_RESOURCE)
        async with self._api_usage_lock:
            cached = self._api_usage_counts.get(key)
            if cached is not None and cached >= daily_limit:
                raise DailyApiQuotaExceeded(
                    f"Daily option-chain warm-up quota exhausted ({daily_limit})"
                )
            async with db.session() as session, session.begin():
                identity = (self.account_id, day, OPTION_CHAIN_RESOURCE)
                usage = await session.get(BrokerApiUsage, identity)
                count = usage.count if usage is not None else 0
                if count >= daily_limit:
                    self._api_usage_counts[key] = count
                    raise DailyApiQuotaExceeded(
                        f"Daily option-chain warm-up quota exhausted ({daily_limit})"
                    )
                count += 1
                if usage is None:
                    session.add(BrokerApiUsage(
                        account_id=self.account_id,
                        trading_day=day,
                        resource=OPTION_CHAIN_RESOURCE,
                        count=count,
                    ))
                else:
                    usage.count = count
            self._api_usage_counts[key] = count

    @property
    def connected(self) -> bool:
        return self.broker is not None

    def require(self) -> Broker:
        if self.broker is None:
            raise BrokerNotConnected(self.not_connected_reason)
        return self.broker

    def _require_same_broker(self, broker: Broker) -> None:
        if self.broker is not broker:
            raise BrokerNotConnected("Broker connection changed before order dispatch")

    async def start(self, resync: bool = True) -> None:
        try:
            broker = await self._broker_factory()
        except MissingCredentials as e:
            self.not_connected_reason = str(e)
            return
        if self.name == "fyers":
            from app.brokers.fyers import FyersBroker

            if isinstance(broker, FyersBroker):
                broker.bind_account_api_limiter(self._orders_limit, data_limiter=self._fyers_data_limit)
                self._managed_fyers = broker
        for listener in self._order_listeners:
            broker.on_order_update(listener)
        for listener in self._tick_listeners:
            broker.on_tick(listener)
        for strategy_listener in self._strategy_tick_listeners:
            if hasattr(broker, "on_strategy_tick"):
                broker.on_strategy_tick(strategy_listener)
            else:
                broker.on_tick(lambda symbol, price, listener=strategy_listener: listener(
                    symbol, price, utcnow(), monotonic_ns(), None, None,
                ))
        if hasattr(broker, "on_reconnect"):
            broker.on_reconnect(self._resync_after_reconnect)
        await broker.start()
        self.broker = broker
        if symbols := self.watched_symbols():
            try:
                async with asyncio.timeout(5):
                    await broker.subscribe(sorted(symbols))
            except Exception:
                # A failed market-data subscription must not leave order recovery disabled.
                log.warning("Could not restore subscriptions on account %s (%s)", self.account_id, self.name,
                            exc_info=True)
        if self.settings.resync_interval > 0 and self._resync_task is None:
            self._resync_task = asyncio.create_task(self._resync_loop())
        if resync:
            try:
                async with asyncio.timeout(5):
                    await self.resync(recovery_priority=True)
            except TimeoutError:
                self.last_resync_error = "Initial broker orderbook reconciliation timed out"

    async def stop(self, reason: str = "Broker stopped") -> None:
        broker, self.broker = self.broker, None
        self._managed_fyers = None
        self.not_connected_reason = reason
        if self._resync_task is not None:
            self._resync_task.cancel()
            self._resync_task = None
        if broker is not None:
            # Drop it first: even if shutting down fails, a restart must still bring up a
            # fresh broker rather than keep a half-closed one.
            try:
                await broker.stop()
            except Exception:
                log.warning("Error while stopping %s", type(broker).__name__, exc_info=True)

    async def restart(self) -> None:
        await self.stop()
        await self.start()

    # ---------- reconciliation ----------

    async def recovery_orderbook(self) -> list[Order]:
        """Read a fresh snapshot for exact order verification without replaying listeners."""
        broker = self.require()
        fyers = self._managed_fyers
        orders = (await fyers.get_orders(recovery_priority=True)
                  if fyers is not None and broker is fyers else await broker.get_orders())
        if self.broker is not broker:
            raise BrokerNotConnected("Broker connection changed during orderbook lookup")
        return orders

    async def _resync_after_reconnect(self) -> None:
        try:
            async with asyncio.timeout(5):
                await self.resync(recovery_priority=True)
        except TimeoutError:
            self.last_resync_error = "Broker orderbook reconciliation after reconnect timed out"

    async def resync(self, *, recovery_priority: bool = False) -> int:
        """Compare the broker's order book with what we recorded and replay every order whose
        state we missed (a socket down, an update dropped) to the order listeners: ledger,
        running strategies, clients. Runs after every (re)connect and every resync_interval.
        Returns how many orders were replayed. Never raises."""
        broker = self.broker
        if broker is None:
            return 0
        fyers = self._managed_fyers
        priority_fyers_read = recovery_priority and fyers is not None and broker is fyers
        if priority_fyers_read:
            self._priority_fyers_resyncs += 1
            # A periodic read can be parked holding the resync lock while waiting for normal
            # account capacity. Only preempt its orderbook GET, never its ledger/listener work.
            if self._ordinary_fyers_orderbook_read is not None:
                self._ordinary_fyers_orderbook_read.cancel()
        try:
            return await self._replay_orderbook(broker, recovery_priority=recovery_priority)
        finally:
            if priority_fyers_read:
                self._priority_fyers_resyncs -= 1

    async def _replay_orderbook(self, broker: Broker, *, recovery_priority: bool) -> int:
        async with self._resync_lock:
            try:
                if self.broker is not broker:
                    return 0
                fyers = self._managed_fyers
                if fyers is not None and broker is fyers:
                    if recovery_priority:
                        orders = await fyers.get_orders(recovery_priority=True)
                    else:
                        if self._priority_fyers_resyncs:
                            return 0
                        read = self._ordinary_fyers_orderbook_read = asyncio.create_task(fyers.get_orders())
                        try:
                            orders = await read
                        except asyncio.CancelledError:
                            if asyncio.current_task().cancelling():
                                raise
                            return 0  # an urgent resync preempted just this GET
                        finally:
                            self._ordinary_fyers_orderbook_read = None
                else:
                    orders = await broker.get_orders()
                known = await recorded_states(self.account_id, [o.id for o in orders])
                replayed = 0
                for index, order in enumerate(orders):
                    if self.name == "arrow" and index and index % 32 == 0:
                        # Comparisons that skip an unchanged order do not otherwise yield.
                        await asyncio.sleep(0)
                    if self.broker is not broker:
                        return replayed
                    state = _state(order)
                    prev = known.get(order.id)
                    adds_tag = prev is not None and not prev[-1] and bool(order.client_order_id)
                    if (prev is not None and prev[:-1] == state and not adds_tag
                            and order.client_order_id not in self._unknown_outcome):
                        continue
                    if prev is not None and moves_backwards(OrderStatus(prev[0]), prev[1],
                                                            order.status, state[1]):
                        continue  # our record is newer than the order book row
                    replayed += 1
                    for listener in self._order_listeners:
                        await listener(order)
            except Exception as e:
                self.last_resync_error = f"{type(e).__name__}: {e}"
                log.warning("Order resync with account %s (%s) failed: %s", self.account_id, self.name,
                            self.last_resync_error)
                return 0
            self.last_resync_at, self.last_resync_error = utcnow(), None
            self.resynced_orders += replayed
            if replayed:
                log.warning("Resync: %d order update(s) on account %s (%s) had been missed; applied now",
                            replayed, self.account_id, self.name)
            return replayed

    async def _resync_loop(self) -> None:
        was_open = in_market_hours()
        while True:
            await asyncio.sleep(self.settings.resync_interval)
            is_open = in_market_hours()
            # Outside market hours nothing changes at the broker; check once more just after
            # the close to pick up the broker's end-of-day square-offs, then wait.
            if is_open or was_open:
                await self.resync()
            was_open = is_open

    def health(self) -> dict:
        return {
            "name": self.name,
            "connected": self.connected,
            "reason": None if self.connected else self.not_connected_reason,
            "order_rate_limiter": self._orders_limit.snapshot(),
            "last_resync_at": self.last_resync_at.isoformat() if self.last_resync_at else None,
            "last_resync_error": self.last_resync_error,
            "resynced_orders": self.resynced_orders,
            **(self.broker.health() if self.broker is not None and hasattr(self.broker, "health") else {}),
        }

    # ---------- orders ----------

    async def accept_paper_order(
        self, broker: PaperBroker, req: PlaceOrder, *, priority: bool,
        on_dispatch: Callable[[], None],
    ) -> Order:
        """Admit a new local order inline. The caller binds ownership before publishing it."""
        if self.name != "paper" or req.client_order_id is not None:
            raise OrderError("Cached placement requires a new paper order")
        self._require_same_broker(broker)
        req = req.model_copy(update={"client_order_id": new_client_order_id()[:broker.client_order_id_length]})
        await self._orders_limit.acquire(priority=priority)

        def before_submit() -> None:
            self._require_same_broker(broker)
            on_dispatch()

        return await broker.submit_cached_order(req, before_submit)

    async def place_order(
        self,
        req: PlaceOrder,
        *,
        priority: bool = False,
        on_prepared: Callable[[PlaceOrder], Awaitable[None] | None] | None = None,
        submit_before: datetime | None = None,
        dispatch_before_ns: int | None = None,
        on_dispatch: Callable[[int], None] | None = None,
        on_arrow_sdk_start: Callable[[str, int], None] | None = None,
        dispatch_first: bool = False,
        wait_for_order_record: bool = True,
        on_cancelled_result: Callable[[asyncio.Future[Order]], None] | None = None,
        early_ack: asyncio.Future[Order] | None = None,
        inline_arrow_dispatch: bool = False,
    ) -> Order:
        """Place an order at most once per client order id (one is made up if missing).
        Placing again with the same id, also while the first call is still running, returns
        that order instead of sending a second one. Every order placement goes through here.
        If ``submit_before`` is set, reject an expired request after waiting for rate capacity.
        ``dispatch_before_ns`` also bounds that wait on the local monotonic clock.
        ``on_dispatch`` observes the boundary immediately before invoking the broker adapter.
        ``wait_for_order_record=False`` lets native FYERS strategy orders return once the
        exact broker result has reached immediate listeners, with ledger work retained.
        ``early_ack`` may resolve the caller sooner using an exactly matched broker update.
        The physical placement continues, with its final result delivered to the same
        callback used for a cancelled caller.

        ``on_prepared`` runs synchronously for a new, generated client order id before the
        physical request starts, so StrategyRunner can register in-memory ownership for a
        WebSocket update that beats the HTTP acknowledgement. By default an awaitable returned
        by that callback is completed before the request starts, preserving durable-before-send
        behavior. With ``dispatch_first=True``, the cold awaitable is instead started only after
        rate limiting/cutoff checks and once the adapter begins submission. This gives the
        broker request execution priority without losing the
        callback's synchronous ownership registration. Its completion does not delay the broker
        result, but it remains retained and observed in the background. Explicit ids are recovery
        calls and keep their existing ownership record instead of invoking this callback again.
        """
        broker = self.require()
        generated = req.client_order_id is None
        if generated:
            tag = new_client_order_id()[:getattr(broker, "client_order_id_length", 20)]
            req = req.model_copy(update={"client_order_id": tag})
        cid = req.client_order_id
        deferred_prepared: Awaitable[None] | None = None
        # Only a brand-new generated id represents a physical first submission.  Explicit ids
        # are retries/recovery calls; invoking the hot-path callback for those could replace the
        # runner's original ownership record while it is reconciling an uncertain outcome.
        if generated and on_prepared is not None:
            prepared = on_prepared(req)
            if inspect.isawaitable(prepared):
                if dispatch_first:
                    deferred_prepared = prepared
                else:
                    await prepared
        task = self._placing.get(cid)
        if task is None:
            arrow = None
            if inline_arrow_dispatch and deferred_prepared is not None and self.name == "arrow":
                from app.brokers.arrow import ArrowBroker

                if isinstance(broker, ArrowBroker):
                    arrow = broker
            # A locally generated id cannot already be in the ledger. Avoid a database round
            # trip on the latency-critical first attempt; explicit ids still take the durable
            # de-duplication path because callers may be retrying an earlier request.
            if deferred_prepared is None:
                task = asyncio.ensure_future(self._place_once(
                    broker, req, check_history=not generated, priority=priority,
                    submit_before=submit_before, dispatch_before_ns=dispatch_before_ns,
                    on_dispatch=on_dispatch, wait_for_order_record=wait_for_order_record,
                ))
            else:
                loop = asyncio.get_running_loop()
                dispatch_started = loop.create_future()
                reservation = None
                if arrow is None:
                    placement = asyncio.ensure_future(self._place_once(
                        broker, req, check_history=not generated, priority=priority,
                        submit_before=submit_before, dispatch_started=dispatch_started,
                        dispatch_before_ns=dispatch_before_ns, on_dispatch=on_dispatch,
                        on_arrow_sdk_start=on_arrow_sdk_start,
                        wait_for_order_record=wait_for_order_record,
                    ))
                else:
                    # Claim the tag before any rate-limit or catalogue wait. Once the SDK has
                    # been queued, the shielded completion owns the result as on the normal path.
                    reservation = loop.create_future()
                    self._placing[cid] = reservation
                    try:
                        result = await self._queue_arrow_placement(
                            arrow, req, priority=priority, submit_before=submit_before,
                            dispatch_before_ns=dispatch_before_ns, on_dispatch=on_dispatch,
                            dispatch_started=dispatch_started, on_arrow_sdk_start=on_arrow_sdk_start,
                            wait_for_order_record=wait_for_order_record,
                        )
                    except (Exception, asyncio.CancelledError) as exc:
                        self._placing.pop(cid, None)
                        self._discard_deferred_prepared(deferred_prepared)
                        if isinstance(exc, asyncio.CancelledError):
                            if on_cancelled_result is not None:
                                reservation.add_done_callback(on_cancelled_result)
                            exc = OrderError("Arrow placement cancelled before SDK queue")
                        reservation.set_exception(exc)
                        reservation.exception()
                        raise
                    placement = asyncio.ensure_future(result)
                placement.add_done_callback(
                    lambda _: (
                        dispatch_started.set_result(False)
                        if not dispatch_started.done() else None
                    )
                )
                task = asyncio.ensure_future(self._complete_dispatch_first(
                    placement, dispatch_started, deferred_prepared,
                ))
                if reservation is not None:
                    def settle_reservation(done: asyncio.Future[Order]) -> None:
                        if done.cancelled():
                            reservation.cancel()
                        elif (error := done.exception()) is not None:
                            reservation.set_exception(error)
                            reservation.exception()
                        else:
                            reservation.set_result(done.result())

                    task.add_done_callback(settle_reservation)
            self._placing[cid] = task

            def placement_finished(done: asyncio.Future[Order]) -> None:
                self._placing.pop(cid, None)
                # A shielded placement can outlive its caller. Observe every final exception;
                # StrategyRunner may additionally attach a result handler when its caller was
                # cancelled, but retrieving it here is harmless and avoids orphan-task warnings.
                if not done.cancelled():
                    done.exception()

            task.add_done_callback(placement_finished)
        elif deferred_prepared is not None:
            # Generated ids are unique in normal operation. If an injected/custom generator
            # collides with an in-flight id, the existing placement owns it and this callback
            # must not be leaked or run against the wrong request.
            self._discard_deferred_prepared(deferred_prepared)
        # Shielded: a caller that goes away (closed request) doesn't abandon a half-sent order.
        try:
            if early_ack is not None:
                await asyncio.wait((task, early_ack), return_when=asyncio.FIRST_COMPLETED)
                if early_ack.done() and not early_ack.cancelled() and (
                    not task.done() or task.cancelled() or task.exception() is not None
                ):
                    if on_cancelled_result is not None:
                        task.add_done_callback(on_cancelled_result)
                    return early_ack.result()
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if on_cancelled_result is not None:
                # Preserve the exact task, even if it completed in the same loop turn. Its final
                # success/definite rejection must reach the in-memory owner after the caller is
                # gone; only ambiguous transport failures remain unknown.
                task.add_done_callback(on_cancelled_result)
            raise

    @staticmethod
    def _discard_deferred_prepared(prepared: Awaitable[None]) -> None:
        """Dispose of a cold deferred callback which will never be started."""
        if inspect.iscoroutine(prepared):
            prepared.close()
        elif isinstance(prepared, asyncio.Future) and not prepared.done():
            prepared.cancel()

    async def _complete_dispatch_first(
        self,
        placement: asyncio.Future[Order],
        dispatch_started: asyncio.Future[bool],
        prepared: Awaitable[None],
    ) -> Order:
        """Run deferred preparation only after a physical broker attempt has begun.

        Arrow signals from the SDK worker after adapter admission checks. For other brokers,
        the direct await advances the broker coroutine before this coordinator can resume.
        The deferred work is retained and observed independently: it cannot delay the broker
        result, and cancelling the caller cannot abandon either operation.
        """
        dispatched = await dispatch_started
        if not dispatched:
            self._discard_deferred_prepared(prepared)
            return await asyncio.shield(placement)

        prepared_task = asyncio.ensure_future(prepared)
        self._deferred_prepared_tasks.add(prepared_task)

        def prepared_finished(done: asyncio.Future[None]) -> None:
            self._deferred_prepared_tasks.discard(done)
            try:
                done.result()
            except asyncio.CancelledError:
                log.warning("Post-dispatch preparation was cancelled")
            except Exception:
                log.exception("Post-dispatch preparation failed")

        prepared_task.add_done_callback(prepared_finished)
        # A broker implementation may return or reject without ever yielding. Give the newly
        # scheduled persistence coroutine one turn so ownership work has actually begun before
        # exposing that immediate result to the caller; do not wait for the work to finish.
        await asyncio.sleep(0)
        return await asyncio.shield(placement)

    async def place_orders(self, requests: list[PlaceOrder]) -> list[Order]:
        """Place a related basket with per-leg idempotency and rate accounting."""
        if not requests:
            return []
        broker = self.require()
        if getattr(broker, "check_broker_order_tags", False):
            # Apply the same recovery and tag checks to each independently submitted leg.
            return [await self.place_order(request) for request in requests]
        id_length = getattr(broker, "client_order_id_length", 20)
        generated = [request.client_order_id is None for request in requests]
        prepared = [
            request if not made_id else request.model_copy(
                update={"client_order_id": new_client_order_id()[:id_length]},
            )
            for request, made_id in zip(requests, generated, strict=True)
        ]
        # Mixed retries are safer through the mature single-order recovery path: each known or
        # unknown client id is checked against the ledger/orderbook before anything is resent.
        existing = [
            None if made_id else await find_by_client_order_id(
                self.account_id, request.client_order_id,
            )
            for request, made_id in zip(prepared, generated, strict=True)
        ]
        if any(existing) or any(
            request.client_order_id in self._unknown_outcome for request in prepared
        ):
            return [await self.place_order(request) for request in prepared]
        for _ in prepared:
            await self._orders_limit.acquire()
        self._require_same_broker(broker)
        try:
            orders = await broker.place_orders(prepared)
        except OrderError:
            raise
        except Exception:
            self._unknown_outcome.update(request.client_order_id for request in prepared)
            raise
        if len(orders) != len(prepared):
            self._unknown_outcome.update(request.client_order_id for request in prepared)
            raise OrderError("Broker basket response did not contain every submitted leg")
        for request in prepared:
            self._unknown_outcome.discard(request.client_order_id)
        return orders

    def confirm_client_order_id(self, client_order_id: str) -> None:
        """A broker socket/order-book update resolved a previously unknown placement."""
        self._unknown_outcome.discard(client_order_id)

    async def _admit_placement(
        self, broker: Broker, req: PlaceOrder, *, check_history: bool = True,
        priority: bool = False, submit_before: datetime | None = None,
        dispatch_before_ns: int | None = None,
        on_dispatch: Callable[[int], None] | None = None,
    ) -> Order | None:
        cid = req.client_order_id
        # Already placed: the trade ledger recorded it when the broker reported it.
        if check_history:
            if (order := await find_by_client_order_id(self.account_id, cid)) is not None:
                return order
        if cid in self._unknown_outcome or (
            check_history and (getattr(broker, "check_broker_order_tags", False) or not self.records_reliable())
        ):
            # The last try got no answer (or the ledger missed updates), so it may have
            # reached the broker: look for it there.
            if found := next((o for o in await broker.get_orders() if o.client_order_id == cid), None):
                return found
        if dispatch_before_ns is None:
            await self._orders_limit.acquire(priority=priority)
        else:
            remaining = (dispatch_before_ns - monotonic_ns()) / 1_000_000_000
            if remaining <= 0:
                raise OrderError("Order dispatch deadline reached")
            try:
                async with asyncio.timeout(remaining):
                    await self._orders_limit.acquire(priority=priority)
            except TimeoutError as exc:
                raise OrderError("Order dispatch deadline reached while waiting for rate capacity") from exc
        if submit_before is not None and utcnow() >= submit_before:
            raise OrderError("Order submission cutoff reached")
        self._require_same_broker(broker)
        if dispatch_before_ns is not None or on_dispatch is not None:
            dispatched_ns = monotonic_ns()
            if dispatch_before_ns is not None and dispatched_ns >= dispatch_before_ns:
                raise OrderError("Order dispatch deadline reached")
            if on_dispatch is not None:
                on_dispatch(dispatched_ns)
        return None

    async def _queue_arrow_placement(
        self, broker: "ArrowBroker", req: PlaceOrder, *, priority: bool,
        submit_before: datetime | None, dispatch_before_ns: int | None,
        on_dispatch: Callable[[int], None] | None, dispatch_started: asyncio.Future[bool],
        on_arrow_sdk_start: Callable[[str, int], None] | None, wait_for_order_record: bool,
    ) -> Awaitable[Order]:
        existing = await self._admit_placement(
            broker, req, check_history=False, priority=priority, submit_before=submit_before,
            dispatch_before_ns=dispatch_before_ns, on_dispatch=on_dispatch,
        )
        if existing is not None:
            done = asyncio.get_running_loop().create_future()
            done.set_result(existing)
            return done
        loop = asyncio.get_running_loop()

        def mark_started(worker: str, started_ns: int) -> None:
            if not dispatch_started.done():
                dispatch_started.set_result(True)
            if on_arrow_sdk_start is not None:
                on_arrow_sdk_start(worker, started_ns)

        def check_cutoffs() -> None:
            self._require_same_broker(broker)
            if submit_before is not None and utcnow() >= submit_before:
                raise OrderError("Order submission cutoff reached")
            if dispatch_before_ns is not None and monotonic_ns() >= dispatch_before_ns:
                raise OrderError("Order dispatch deadline reached")

        result = await broker.queue_placement(
            req, on_request_started=lambda worker, started_ns: loop.call_soon_threadsafe(
                mark_started, worker, started_ns,
            ), before_queue=check_cutoffs, wait_for_order_record=wait_for_order_record,
        )

        async def settle() -> Order:
            try:
                order = await result
            except OrderError:
                raise
            except Exception:
                self._unknown_outcome.add(req.client_order_id)
                raise
            self._unknown_outcome.discard(req.client_order_id)
            return order

        return settle()

    async def _place_once(
        self, broker: Broker, req: PlaceOrder, *, check_history: bool = True,
        priority: bool = False, submit_before: datetime | None = None,
        dispatch_started: asyncio.Future[bool] | None = None,
        dispatch_before_ns: int | None = None,
        on_dispatch: Callable[[int], None] | None = None,
        on_arrow_sdk_start: Callable[[str, int], None] | None = None,
        wait_for_order_record: bool = True,
    ) -> Order:
        existing = await self._admit_placement(
            broker, req, check_history=check_history, priority=priority, submit_before=submit_before,
            dispatch_before_ns=dispatch_before_ns, on_dispatch=on_dispatch,
        )
        if existing is not None:
            return existing
        cid = req.client_order_id

        def mark_request_started() -> None:
            if dispatch_started is not None and not dispatch_started.done():
                dispatch_started.set_result(True)

        try:
            if dispatch_started is not None and self.name == "arrow":
                from app.brokers.arrow import ArrowBroker

                if isinstance(broker, ArrowBroker):
                    # The Arrow adapter still has its own rate limiter and SDK executor.
                    # Start persistence from that worker, after both have admitted the order.
                    loop = asyncio.get_running_loop()

                    def mark_arrow_sdk_start(worker: str, started_ns: int) -> None:
                        mark_request_started()
                        if on_arrow_sdk_start is not None:
                            on_arrow_sdk_start(worker, started_ns)

                    order = await broker.place_order(
                        req, on_request_started=lambda worker, started_ns: loop.call_soon_threadsafe(
                            mark_arrow_sdk_start, worker, started_ns,
                        ),
                        wait_for_order_record=wait_for_order_record,
                    )
                    self._unknown_outcome.discard(cid)
                    return order
            # No await occurs between this signal and the direct broker await below. The broker
            # coroutine therefore runs until its first suspension before the coordinator starts
            # the deferred persistence callback.
            mark_request_started()
            fyers = self._managed_fyers
            order = (await fyers.place_order(req, wait_for_order_record=wait_for_order_record,
                                             recovery_priority=priority)
                     if fyers is not None and broker is fyers and (not wait_for_order_record or priority)
                     else await broker.place_order(req))
        except OrderError:
            raise  # refused before anything was sent (bad symbol ...): a retry may try again
        except Exception:
            self._unknown_outcome.add(cid)
            raise
        self._unknown_outcome.discard(cid)
        return order

    async def cancel_order(
        self, order_id: str, *, priority: bool = True, wait_for_order_record: bool = True,
        on_dispatch: Callable[[], None] | None = None, protective_arrow_cancel: bool = False,
        on_arrow_confirmation_path: Callable[[str], None] | None = None,
    ) -> Order:
        """Every cancel goes through here (rate-limited like placements)."""
        broker = self.require()
        await self._orders_limit.acquire(priority=priority)
        self._require_same_broker(broker)
        if on_dispatch is not None:
            on_dispatch()
        fyers = self._managed_fyers
        if fyers is not None and broker is fyers and not wait_for_order_record:
            return await fyers.cancel_order(order_id, wait_for_order_record=False)
        if protective_arrow_cancel and self.name == "arrow":
            from app.brokers.arrow import ArrowBroker

            if isinstance(broker, ArrowBroker):
                return await broker.cancel_order(
                    order_id, protective=True, on_confirmation_path=on_arrow_confirmation_path,
                )
        return await broker.cancel_order(order_id)

    async def modify_order(
        self, order_id: str, limit_price: float, *, priority: bool = False,
        wait_for_order_record: bool = True,
        on_dispatch: Callable[[], None] | None = None,
    ) -> Order:
        """Every modify goes through here (rate-limited like placements)."""
        broker = self.require()
        await self._orders_limit.acquire(priority=priority)
        self._require_same_broker(broker)
        if on_dispatch is not None:
            on_dispatch()
        fyers = self._managed_fyers
        if fyers is not None and broker is fyers and (not wait_for_order_record or priority):
            return await fyers.modify_order(order_id, limit_price, wait_for_order_record=wait_for_order_record,
                                            recovery_priority=priority)
        return await broker.modify_order(order_id, limit_price)
