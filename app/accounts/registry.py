"""Every active broker account's live pieces, kept apart from every other account's.

Per account (AccountRuntime): its broker connection (BrokerService: order de-duplication,
rate limit, resync), its trade ledger, and its own WebSocket channels for order updates and
ticks. One account's slow broker, failing ledger or disconnected socket never touches another.
The strategy runner is shared; each instance runs on one account.
"""

import asyncio
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from sqlalchemy import select

from app.accounts import store
from app.accounts.models import BrokerAccount
from app.accounts.vault import VaultError
from app.brokers import Broker, MissingCredentials, OrderError, create_broker
from app.brokers.base import immediate_order_listener
from app.core import db
from app.core.broker_service import BrokerNotConnected, BrokerService
from app.core.config import Settings
from app.core.connections import ConnectionManager
from app.orders.models import OrderRecord
from app.orders.schemas import Order, Side
from app.trades.ledger import TradeLedger
from app.trades.models import Fill

if TYPE_CHECKING:
    from app.brokers.zerodha import ZerodhaBroker
    from app.brokers.zerodha_paper import ZerodhaPaperBroker
    from app.strategies.runner import StrategyRunner

log = logging.getLogger(__name__)


class AccountRuntime:
    def __init__(
        self, account: BrokerAccount, settings: Settings, runner: "StrategyRunner | None",
        paper_market_data: Callable[[], "ZerodhaBroker"] | None = None,
    ) -> None:
        self.id = account.id
        self.user_id = account.user_id
        self.broker = account.broker
        self.orders_ws = ConnectionManager(settings.ws_queue_size)
        self.tickers_ws = ConnectionManager(settings.ws_queue_size)
        self.ledger = TradeLedger(account.id, account.broker)
        self.service = BrokerService(settings, self._build_broker, name=account.broker, account_id=account.id,
                                     records_reliable=self._records_reliable)
        self._settings = settings
        self._paper_market_data = paper_market_data

        s = self.service
        if runner is not None:
            # Fills affect strategy safety before durable/UI listeners are allowed to yield.
            # Keep the wrapper alive in BrokerService and mark it for Broker's fast dispatch.
            runner_order = lambda order: runner.on_order(self.id, order)
            s.on_order_update(immediate_order_listener(runner_order))
        s.on_order_update(self.ledger.on_order)  # orders, order_events, fills, positions tables
        s.on_order_update(self._publish_order)
        s.on_tick(self.ledger.on_tick)
        s.on_tick(self._publish_tick)
        s.add_watcher(self.tickers_ws.watched)
        if runner is not None:
            s.add_watcher(lambda: runner.symbols(self.id))
            s.on_strategy_tick(lambda symbol, price, at, received_ns, traded_epoch, traded_volume: runner.on_tick(
                self.id, symbol, price, at=at, received_ns=received_ns, traded_epoch=traded_epoch,
                traded_volume=traded_volume,
            ))

    def _records_reliable(self) -> bool:
        broker = self.service.broker
        return self.ledger.healthy and not (
            broker is not None and broker.order_updates_pending
        )

    async def _build_broker(self) -> Broker:
        """Fresh from the database every (re)connect: new credentials or a new login apply."""
        account = await store.get_account(self.id)
        if account is None or account.status != "active":
            raise MissingCredentials("This account was deleted")
        try:
            credentials, token = store.credentials_of(account), store.token_of(account)
        except VaultError as e:
            raise MissingCredentials(str(e)) from None
        options = {"paper_market_data": self._paper_market_data} if account.broker == "paper" else {}
        broker = create_broker(self._settings, account.broker, credentials, account.options, **options,
                               access_token=token, account_id=account.id)
        if account.broker == "paper" and self._paper_market_data is not None:
            from app.brokers.zerodha_paper import ZerodhaPaperBroker

            if isinstance(broker, ZerodhaPaperBroker):
                await self._restore_paper(broker)
        return broker

    async def _restore_paper(self, broker: "ZerodhaPaperBroker") -> None:
        """Rebuild the simulation before a resumed strategy can submit against its position."""
        async with db.session() as session:
            fills = await session.scalars(select(Fill).where(Fill.account_id == self.id).order_by(Fill.filled_at, Fill.id))
            for fill in fills:
                quantity = fill.quantity if fill.side == Side.BUY.value else -fill.quantity
                broker.apply_fill(fill.symbol, quantity, float(fill.price))
            orders = await session.scalars(select(OrderRecord).where(OrderRecord.account_id == self.id))
            for row in orders:
                broker.orders[row.id] = Order.model_validate(row, from_attributes=True)

    async def _publish_order(self, order: Order) -> None:
        await self.orders_ws.broadcast({"type": "order_update", "account_id": self.id,
                                        "order": order.model_dump(mode="json")})

    async def _publish_tick(self, symbol: str, price: float) -> None:
        if not self.tickers_ws:
            return
        message = {"type": "tick", "account_id": self.id, "symbol": symbol, "ltp": price}
        if self.broker == "arrow":
            message["depth"] = self.streamed_bbo(symbol)
        await self.tickers_ws.publish(symbol, message)

    def streamed_bbo(self, symbol: str) -> dict | None:
        broker = self.service.broker
        if broker is None or self.broker not in ("arrow", "fyers", "zerodha"):
            return None
        depth = broker.stream_depth_snapshot(symbol)
        if depth is None:
            return None
        return {
            "bid": depth.bid, "ask": depth.ask, "bid_quantity": depth.bid_quantity,
            "ask_quantity": depth.ask_quantity, "age_ms": depth.age_ms,
        }

    async def start(self, resync: bool = True) -> None:
        await self.ledger.start()
        try:
            await self.service.start(resync=resync)
        except Exception as e:
            # One account's broker failing to connect must not stop the server or other accounts.
            self.service.not_connected_reason = f"Could not connect: {type(e).__name__}: {e}"
            log.warning("Account %s (%s): %s", self.id, self.broker, self.service.not_connected_reason)

    async def stop(self) -> None:
        broker = self.service.broker
        await self.service.stop("Account stopped")
        # Socket callbacks may have released the feed pump before their ledger/UI work finished.
        if broker is not None:
            await broker._drain_order_updates(timeout=10)
        await self.ledger.stop()

    def health(self) -> dict:
        return {"broker": self.service.health(), "ledger": self.ledger.health(),
                "websockets": {"orders": len(self.orders_ws), "tickers": len(self.tickers_ws)}}


class AccountRegistry:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.runner: "StrategyRunner | None" = None
        self._runtimes: dict[int, AccountRuntime] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self._arrow_postbacks: dict[int, asyncio.Task] = {}
        self._arrow_pending: set[int] = set()

    def get(self, account_id: int) -> AccountRuntime | None:
        return self._runtimes.get(account_id)

    def __iter__(self):
        return iter(list(self._runtimes.values()))

    def five_second_history_broker(self, account_id: int) -> Broker:
        runtime = self.get(account_id)
        if runtime is not None:
            if runtime.broker == "fyers" and runtime.service.connected:
                return runtime.service.require()
            for source in self:
                if source.user_id == runtime.user_id and source.broker == "fyers" and source.service.connected:
                    return source.service.require()
        raise OrderError("Connect a FYERS account with five-second history to use this strategy.")

    def _lock(self, account_id: int) -> asyncio.Lock:
        return self._locks.setdefault(account_id, asyncio.Lock())

    def _paper_market_data(self, user_id: int) -> "ZerodhaBroker":
        from app.brokers.zerodha import ZerodhaBroker

        for runtime in sorted(self, key=lambda runtime: runtime.id):
            if runtime.user_id == user_id and runtime.broker == "zerodha":
                broker = runtime.service.broker
                if isinstance(broker, ZerodhaBroker):
                    return broker
        raise BrokerNotConnected("Log in to a Zerodha account to use live prices for paper trading.")

    async def start_all(self, resync: bool = True) -> None:
        """At startup: bring up every active account (in parallel; failures stay per account)."""
        accounts = await store.list_accounts()
        await asyncio.gather(*(self.add(a, resync=resync) for a in accounts))

    async def add(self, account: BrokerAccount, resync: bool = True) -> AccountRuntime:
        async with self._lock(account.id):
            if (existing := self._runtimes.get(account.id)) is not None:
                return existing
            source = (lambda: self._paper_market_data(account.user_id)) if account.broker == "paper" else None
            runtime = AccountRuntime(account, self.settings, self.runner, paper_market_data=source)
            self._runtimes[account.id] = runtime
            await runtime.start(resync=resync)
            return runtime

    async def reconnect(self, account_id: int) -> AccountRuntime | None:
        """After new credentials or a broker login: reconnect with what's stored now."""
        runtime = self._runtimes.get(account_id)
        if runtime is None:
            account = await store.get_account(account_id)
            return await self.add(account) if account and account.status == "active" else None
        async with self._lock(account_id):
            await runtime.service.restart()
        if self.runner is not None:
            # Startup may have skipped durable stopped/archived intents while this broker lacked
            # credentials. Re-run the serialized safety recovery immediately after login, before
            # ordinary retryable strategies are woken.
            await self.runner._recover_stopped_unknown_submissions()
            self.runner.retry_now()  # strategies stopped while it was down can resume now
        return runtime

    async def disconnect(self, account_id: int, reason: str) -> None:
        if (runtime := self._runtimes.get(account_id)) is not None:
            async with self._lock(account_id):
                await runtime.service.stop(reason)

    async def remove(self, account_id: int) -> None:
        runtime = self._runtimes.pop(account_id, None)
        if runtime is not None:
            async with self._lock(account_id):
                await runtime.stop()

    async def resync_all(self) -> None:
        await asyncio.gather(*(r.service.resync() for r in self))

    def notify_arrow_postback(self, user_id: int) -> None:
        if not self._connected_arrow_accounts(user_id):
            return
        self._arrow_pending.add(user_id)
        if user_id not in self._arrow_postbacks:
            self._arrow_postbacks[user_id] = asyncio.create_task(self._reconcile_arrow_postbacks(user_id))

    def _connected_arrow_accounts(self, user_id: int) -> list[AccountRuntime]:
        return [r for r in self if r.user_id == user_id and r.broker == "arrow" and r.service.connected]

    async def _reconcile_arrow_postbacks(self, user_id: int) -> None:
        try:
            while user_id in self._arrow_pending:
                # Let closely spaced callbacks coalesce and give the order book time to catch up.
                await asyncio.sleep(1)
                self._arrow_pending.discard(user_id)
                await asyncio.gather(*(r.service.resync() for r in self._connected_arrow_accounts(user_id)))
                await asyncio.sleep(5)
        finally:
            self._arrow_pending.discard(user_id)
            self._arrow_postbacks.pop(user_id, None)

    async def stop_all(self) -> None:
        tasks = list(self._arrow_postbacks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(*(r.stop() for r in self), return_exceptions=True)
        self._runtimes.clear()

    async def publish(self, account_id: int, message: dict) -> None:
        """Push to the account's /ws/orders clients (strategy signals and status changes)."""
        if (runtime := self._runtimes.get(account_id)) is not None:
            await runtime.orders_ws.broadcast({"account_id": account_id, **message})

    def summary(self) -> dict:
        """Counts only: safe for the public /health."""
        runtimes = list(self)
        return {
            "active": len(runtimes),
            "connected": sum(r.service.connected for r in runtimes),
            "ledger_unhealthy": sum(not r.ledger.healthy for r in runtimes),
            "stream_errors": sum(bool(getattr(r.service.broker, "stream_error", None)) for r in runtimes),
            "websocket_clients": sum(len(r.orders_ws) + len(r.tickers_ws) for r in runtimes),
            "evicted_slow_clients": sum(r.orders_ws.evicted + r.tickers_ws.evicted for r in runtimes),
        }
