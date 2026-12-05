"""Atomic PostgreSQL ledger path for a first fill that closes one whole long."""

from math import isfinite

from sqlalchemy import Boolean, Integer, String, bindparam, text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from app.core.db import Money, UTCDateTime
from app.orders.schemas import Order, OrderStatus, OrderType, Product, Side


_CLOSE_POSITION = text("""
WITH open_positions AS MATERIALIZED (
    SELECT id, broker, direction, quantity, entry_quantity, exit_quantity,
           avg_exit_price, realized_pnl
    FROM positions
    WHERE :apply_order AND account_id = :account_id AND symbol = :symbol AND status = 'OPEN'
    FOR UPDATE
), eligible AS MATERIALIZED (
    SELECT id FROM open_positions
    WHERE (SELECT count(*) FROM open_positions) = 1
      AND broker = :broker AND direction = 'LONG'
      AND quantity = :quantity AND entry_quantity = :quantity
      AND exit_quantity = 0 AND avg_exit_price IS NULL AND realized_pnl = 0
      AND current_setting('synchronous_commit') <> 'off'
      AND current_setting('fsync') = 'on'
      AND NOT EXISTS (SELECT 1 FROM fills WHERE id = :fill_id)
), saved_order AS (
    INSERT INTO orders (account_id, id, broker, client_order_id, symbol, side,
                        quantity, order_type, limit_price, trigger_price, status,
                        filled_quantity, filled_price, reason, created_at, updated_at)
    SELECT :account_id, :order_id, :broker, :client_order_id, :symbol, 'SELL',
           :quantity, 'LIMIT', :limit_price, :trigger_price, 'FILLED',
           :quantity, :price, :reason, :created_at, :updated_at
    FROM eligible
    ON CONFLICT (account_id, id) DO UPDATE
    SET client_order_id = coalesce(excluded.client_order_id, orders.client_order_id),
        quantity = excluded.quantity,
        limit_price = excluded.limit_price,
        trigger_price = coalesce(excluded.trigger_price, orders.trigger_price),
        status = excluded.status, filled_quantity = excluded.filled_quantity,
        filled_price = excluded.filled_price, reason = excluded.reason,
        updated_at = excluded.updated_at
    WHERE orders.broker = excluded.broker AND orders.symbol = excluded.symbol
      AND orders.side = excluded.side AND orders.order_type = excluded.order_type
      AND orders.quantity = excluded.quantity
      AND (orders.client_order_id IS NULL OR orders.client_order_id = excluded.client_order_id)
      AND orders.status = 'OPEN' AND orders.filled_quantity = 0
    RETURNING id
), saved_event AS (
    INSERT INTO order_events (account_id, broker, order_id, status, filled_quantity,
                              filled_price, reason, at)
    SELECT :account_id, :broker, id, 'FILLED', :quantity, :price, :reason, :updated_at
    FROM saved_order
), saved_fill AS (
    INSERT INTO fills (id, account_id, broker, order_id, symbol, side,
                       quantity, price, filled_at)
    SELECT :fill_id, :account_id, :broker, id, :symbol, 'SELL',
           :quantity, :price, :updated_at
    FROM saved_order
    RETURNING id, quantity, price, filled_at
), closed_position AS (
    UPDATE positions AS pos
    SET status = 'CLOSED', quantity = 0, exit_quantity = fill.quantity,
        avg_exit_price = fill.price, closed_at = fill.filled_at,
        realized_pnl = (fill.price - pos.avg_entry_price) * fill.quantity
    FROM eligible CROSS JOIN saved_fill AS fill
    WHERE pos.id = eligible.id
    RETURNING pos.id
), link AS (
    INSERT INTO position_fills (position_id, fill_id, quantity, role)
    SELECT pos.id, fill.id, fill.quantity, 'exit'
    FROM closed_position AS pos CROSS JOIN saved_fill AS fill
    RETURNING position_id
)
SELECT EXISTS (SELECT 1 FROM link)
""").bindparams(
    bindparam("apply_order", type_=Boolean),
    bindparam("account_id", type_=Integer),
    bindparam("order_id", type_=String(64)),
    bindparam("broker", type_=String(32)),
    bindparam("client_order_id", type_=String(32)),
    bindparam("symbol", type_=String(64)),
    bindparam("quantity", type_=Integer),
    bindparam("limit_price", type_=Money),
    bindparam("trigger_price", type_=Money),
    bindparam("price", type_=Money),
    bindparam("reason", type_=String(512)),
    bindparam("created_at", type_=UTCDateTime),
    bindparam("updated_at", type_=UTCDateTime),
    bindparam("fill_id", type_=String(160)),
)


def is_fast_flat_order(order: Order) -> bool:
    """Check the broker update shape before allocating a database connection."""
    return (
        order.status == OrderStatus.FILLED
        and order.side == Side.SELL
        and order.order_type == OrderType.LIMIT
        and order.product == Product.INTRADAY
        and bool(order.client_order_id)
        and order.quantity > 0
        and order.filled_quantity in (0, order.quantity)
        and order.filled_price is not None
        and isfinite(order.filled_price)
        and order.filled_price > 0
    )


async def try_fast_flat_order(
    conn: AsyncConnection, account_id: int, broker: str, order: Order,
) -> bool:
    """Apply the full ledger update and await its commit on an AUTOCOMMIT connection.

    The caller holds the account ledger lock and opts in only for an owned exit.
    False means no rows changed. Database errors, including uncertain outcomes,
    propagate for the caller's normal idempotent ledger recovery.
    """
    if (
        broker != "fyers" or conn.dialect.name != "postgresql" or not is_fast_flat_order(order)
        or conn.sync_connection.get_execution_options().get("isolation_level") != "AUTOCOMMIT"
    ):
        return False
    result = await conn.execute(_CLOSE_POSITION, _parameters(account_id, broker, order))
    return result.scalar_one()


def _parameters(account_id: int, broker: str, order: Order, *, apply_order: bool = True) -> dict:
    return {
        "apply_order": apply_order,
        "account_id": account_id,
        "order_id": order.id,
        "broker": broker,
        "client_order_id": order.client_order_id or None,
        "symbol": order.symbol,
        "quantity": order.quantity,
        "limit_price": order.limit_price,
        "trigger_price": order.trigger_price or None,
        "price": order.filled_price,
        "reason": order.reason,
        "created_at": order.created_at,
        "updated_at": order.updated_at,
        "fill_id": f"{account_id}:{order.id}:{order.quantity}",
    }


class FastFlatPostgres:
    """Reuse a prepared autocommit connection without occupying the application's pool."""

    def __init__(self, url: URL) -> None:
        self._engine = create_async_engine(url, pool_size=1, max_overflow=0).execution_options(
            isolation_level="AUTOCOMMIT",
        )
        self._connection: AsyncConnection | None = None

    async def warm(self) -> None:
        if self._connection is not None:
            return
        conn = await self._engine.connect()
        try:
            sample = Order(
                id="flat-ledger-warmup", symbol="", side=Side.SELL, quantity=1,
                order_type=OrderType.LIMIT,
            )
            # Prepare the exact bound statement. The false guard prevents every write CTE.
            await conn.execute(_CLOSE_POSITION, _parameters(0, "fyers", sample, apply_order=False))
        except BaseException:
            await conn.close()
            raise
        self._connection = conn

    async def record_full_close(self, account_id: int, broker: str, order: Order) -> bool:
        if not is_fast_flat_order(order):
            return False
        await self.warm()
        assert self._connection is not None
        try:
            return await try_fast_flat_order(self._connection, account_id, broker, order)
        except BaseException:
            # Discard failed/uncertain connections. The next attempt still performs
            # the same idempotent durable write under the caller's ledger lock.
            await self._close_connection()
            raise

    async def _close_connection(self) -> None:
        conn, self._connection = self._connection, None
        if conn is not None:
            await conn.close()

    async def close(self) -> None:
        await self._close_connection()
        await self._engine.dispose()
