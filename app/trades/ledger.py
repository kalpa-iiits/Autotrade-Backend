"""Turns broker order updates into order events, fills and open/closed positions.

Brokers report each order's cumulative filled quantity and average fill price. A fill is
the difference between two updates, so partial fills work and a repeated update adds nothing.
All money is Decimal (stored exactly, see app.core.db.Money).

An update that can't be saved (database error) is kept and retried, newest state per order,
until it is: since fills are derived from the cumulative state, saving the latest state later
records every fill in between. While anything is pending the ledger reports itself unhealthy:
order placement then double-checks with the broker, and live strategies are paused.
"""

import asyncio
import logging
from decimal import Decimal
from pathlib import Path

from sqlalchemy import func, select, type_coerce
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import db
from app.core.db import to_decimal
from app.orders.models import OrderEvent, OrderRecord
from app.orders.schemas import Order, OrderStatus, Side, moves_backwards
from app.trades.fast_flat_postgres import FastFlatPostgres
from app.trades.models import Fill, Position, PositionFill
from app.trades.fast_flat_sqlite import FastFlatSQLite

log = logging.getLogger(__name__)

LONG, SHORT = "LONG", "SHORT"
OPEN, CLOSED = "OPEN", "CLOSED"
RETRY_INTERVAL = 5.0  # seconds between retries of updates that could not be saved


def _weighted(avg: Decimal | None, qty: int, price: Decimal, add_qty: int) -> Decimal:
    total = qty + add_qty
    return to_decimal(((avg or Decimal(0)) * qty + price * add_qty) / total)


class TradeLedger:
    """One per broker account: records that account's orders, fills and positions."""

    def __init__(self, account_id: int, broker: str) -> None:
        self.account_id = account_id
        self.broker = broker
        self.last_prices: dict[str, float] = {}  # from ticks; used for unrealized P&L
        # Updates are applied one at a time so two can't both read the same previous state.
        self._lock = asyncio.Lock()
        # order id -> latest update not saved yet (database error).
        self._pending: dict[str, Order] = {}
        self.last_error: str | None = None
        self._retry_task: asyncio.Task | None = None
        self._fast_flat_sqlite: FastFlatSQLite | None = None
        self._fast_flat_postgres: FastFlatPostgres | None = None

    @property
    def healthy(self) -> bool:
        return not self._pending

    def health(self) -> dict:
        return {"healthy": self.healthy, "unsaved_orders": len(self._pending), "last_error": self.last_error}

    async def start(self) -> None:
        self._retry_task = asyncio.create_task(self._retry_loop())

    async def stop(self) -> None:
        if self._retry_task is not None:
            self._retry_task.cancel()
            try:
                await self._retry_task
            except asyncio.CancelledError:
                pass
            self._retry_task = None
        if self._fast_flat_sqlite is not None:
            await self._fast_flat_sqlite.close()
            self._fast_flat_sqlite = None
        if self._fast_flat_postgres is not None:
            await self._fast_flat_postgres.close()
            self._fast_flat_postgres = None

    async def prepare_fast_flat_reversal(self) -> None:
        """Prepare an optional writer for the opening-close strategy's verified flat exits."""
        async with self._lock:
            engine = db.engine()
            if self._fast_flat_postgres is None and engine.dialect.name == "postgresql":
                writer = FastFlatPostgres(engine.url)
                try:
                    await writer.warm()
                    self._fast_flat_postgres = writer
                except Exception:
                    log.warning("Could not warm PostgreSQL reversal writer for account %s", self.account_id, exc_info=True)
                finally:
                    if self._fast_flat_postgres is not writer:
                        await writer.close()
            elif self._fast_flat_sqlite is None and engine.dialect.name == "sqlite":
                database = engine.url.database
                if not database or database == ":memory:" or engine.url.query:
                    return
                writer = FastFlatSQLite(Path(database).resolve())
                try:
                    if await writer.warm():
                        self._fast_flat_sqlite = writer
                except Exception:
                    log.warning("Could not warm SQLite reversal writer for account %s", self.account_id, exc_info=True)
                finally:
                    if self._fast_flat_sqlite is not writer:
                        await writer.close()

    async def on_tick(self, symbol: str, price: float) -> None:
        self.last_prices[symbol] = price

    async def on_order(self, order: Order) -> None:
        # Called from broker callbacks: a bookkeeping error must not break order handling,
        # but it is never dropped either.
        pending = self._pending.pop(order.id, None)
        if pending is not None and moves_backwards(pending.status, pending.filled_quantity,
                                                   order.status, order.filled_quantity):
            order = pending  # this update is older than the unsaved one
        await self._save(order)
        if self._pending:
            await self.retry()

    async def retry(self) -> None:
        for order in list(self._pending.values()):
            if self._pending.get(order.id) is order:
                del self._pending[order.id]
                await self._save(order)

    async def _save(self, order: Order) -> None:
        try:
            async with self._lock:
                if not order.fast_flat_reversal or not await self._save_fast_flat_reversal(order):
                    async with db.observe_order_writes(
                        self.account_id, "ledger", enabled=self.broker == "arrow",
                        client_order_id=order.client_order_id, order_id=order.id,
                    ), db.session() as s, s.begin():
                        await self._apply_order(s, order)
        except Exception as e:
            self._pending[order.id] = order
            self.last_error = f"{type(e).__name__}: {e}"
            log.exception("Could not record order update %s; will retry", order.id)
        else:
            if not self._pending:
                self.last_error = None

    async def _save_fast_flat_reversal(self, order: Order) -> bool:
        if self._fast_flat_sqlite is not None:
            return await self._fast_flat_sqlite.record_full_close(self.account_id, self.broker, order)
        if self._fast_flat_postgres is not None:
            return await self._fast_flat_postgres.record_full_close(self.account_id, self.broker, order)
        return False

    async def _retry_loop(self) -> None:
        while True:
            await asyncio.sleep(RETRY_INTERVAL)
            if self._pending:
                await self.retry()

    async def _apply_order(self, s: AsyncSession, order: Order) -> None:
        prev = await s.get(OrderRecord, (self.account_id, order.id))
        filled_qty = order.filled_quantity
        if order.status == OrderStatus.FILLED and not filled_qty:
            filled_qty = order.quantity  # broker said filled but didn't send a quantity
        prev_qty = prev.filled_quantity if prev else 0
        prev_avg = prev.filled_price if prev else None
        if prev is not None and moves_backwards(OrderStatus(prev.status), prev_qty, order.status, filled_qty):
            log.info("Ignoring stale update for order %s: %s %d after %s %d", order.id,
                     order.status.value, filled_qty, prev.status, prev_qty)
            return

        avg = to_decimal(order.filled_price) if order.filled_price else None
        if avg is None and filled_qty == prev_qty:
            avg = prev_avg
        state = (order.status.value, filled_qty, avg)
        if prev is None or (prev.status, prev.filled_quantity, prev.filled_price) != state:
            s.add(OrderEvent(
                account_id=self.account_id, broker=self.broker, order_id=order.id,
                status=order.status.value,
                filled_quantity=filled_qty, filled_price=avg,
                reason=order.reason, at=order.updated_at,
            ))

        if filled_qty > prev_qty and avg is None:
            log.warning("Order %s reported %d fills without a price; awaiting a priced update",
                        order.id, filled_qty)
        elif filled_qty > 0 and avg is not None:
            booked_qty = prev_qty
            booked_cost = prev_qty * (prev_avg or Decimal(0))
            if prev_qty and (prev_avg is None or filled_qty == prev_qty):
                # An earlier update may have advanced the order quantity without a price.
                # Recover from the actual ledger, even if this update repeats the quantity.
                booked_qty, booked_cost = (await s.execute(select(
                    func.coalesce(func.sum(Fill.quantity), 0),
                    type_coerce(func.coalesce(func.sum(Fill.price * Fill.quantity), 0), db.Money()),
                ).where(Fill.account_id == self.account_id, Fill.order_id == order.id))).one()
            new_qty = filled_qty - booked_qty
            if new_qty > 0:
                price = to_decimal((avg * filled_qty - booked_cost) / new_qty)
                fill_id = f"{self.account_id}:{order.id}:{filled_qty}"
                if booked_qty < prev_qty and await s.get(Fill, fill_id) is not None:
                    # A legacy row can already have used the cumulative ID for a later slice.
                    fill_id += ":repair"
                fill = Fill(
                    id=fill_id, account_id=self.account_id,
                    broker=self.broker,
                    order_id=order.id, symbol=order.symbol, side=order.side.value,
                    quantity=new_qty, price=price, filled_at=order.updated_at,
                )
                s.add(fill)
                await s.flush()
                await self._apply_fill(s, fill)

        await s.merge(OrderRecord(
            account_id=self.account_id, id=order.id, broker=self.broker,
            # Later updates may not carry it (e.g. orderbook rows): keep the one we placed with.
            client_order_id=order.client_order_id or (prev.client_order_id if prev else None),
            symbol=order.symbol, side=order.side.value,
            quantity=order.quantity, order_type=order.order_type.value,
            limit_price=order.limit_price,
            trigger_price=order.trigger_price or (prev.trigger_price if prev else None),
            status=order.status.value,
            filled_quantity=filled_qty, filled_price=avg, reason=order.reason,
            created_at=prev.created_at if prev else order.created_at, updated_at=order.updated_at,
        ))

    async def _apply_fill(self, s: AsyncSession, fill: Fill) -> None:
        direction = LONG if fill.side == Side.BUY.value else SHORT
        remaining = fill.quantity
        pos = await s.scalar(select(Position).where(
            Position.account_id == fill.account_id, Position.symbol == fill.symbol, Position.status == OPEN,
        ))

        if pos is not None and pos.direction != direction:
            # Opposite side: reduce or close the open position.
            closing = min(remaining, pos.quantity)
            sign = 1 if pos.direction == LONG else -1
            pos.realized_pnl = to_decimal(
                pos.realized_pnl + sign * (fill.price - pos.avg_entry_price) * closing
            )
            pos.avg_exit_price = _weighted(pos.avg_exit_price, pos.exit_quantity, fill.price, closing)
            pos.exit_quantity += closing
            pos.quantity -= closing
            s.add(PositionFill(position_id=pos.id, fill_id=fill.id, quantity=closing, role="exit"))
            remaining -= closing
            if pos.quantity == 0:
                pos.status = CLOSED
                pos.closed_at = fill.filled_at
                pos = None

        if remaining <= 0:
            return
        if pos is None:
            # Nothing open (or the fill just closed one and has quantity left): open a new one.
            pos = Position(
                account_id=fill.account_id, broker=fill.broker, symbol=fill.symbol,
                direction=direction, status=OPEN,
                quantity=remaining, entry_quantity=remaining, avg_entry_price=fill.price,
                exit_quantity=0, realized_pnl=Decimal(0), opened_at=fill.filled_at,
            )
            s.add(pos)
            await s.flush()
        else:
            # Same side: add to the open position.
            pos.avg_entry_price = _weighted(pos.avg_entry_price, pos.quantity, fill.price, remaining)
            pos.quantity += remaining
            pos.entry_quantity += remaining
        s.add(PositionFill(position_id=pos.id, fill_id=fill.id, quantity=remaining, role="entry"))
