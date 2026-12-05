"""Low-overhead SQLite settlement of a fully closing FYERS option sell.

The caller must have attributed the order to the strategy and hold the trade ledger's
account lock. A successful result means the same ledger rows have been committed as in
the ordinary handler. All other cases go through that handler.
"""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import InvalidOperation
from pathlib import Path

from app.core.db import Money, to_decimal
from app.orders.schemas import Order, OrderStatus, OrderType, Product, Side


_PRIOR_ORDER = """
    SELECT broker, symbol, side, quantity, order_type, status, filled_quantity,
           created_at, client_order_id, trigger_price
    FROM orders WHERE account_id = ? AND id = ?
"""
_OPEN_POSITIONS = """
    SELECT id, broker, direction, quantity, entry_quantity, avg_entry_price,
           exit_quantity, avg_exit_price, realized_pnl
    FROM positions WHERE account_id = ? AND symbol = ? AND status = 'OPEN'
    LIMIT 2
"""
_SAVE_ORDER = """
    INSERT INTO orders (account_id, id, broker, client_order_id, symbol, side, quantity,
        order_type, limit_price, trigger_price, status, filled_quantity, filled_price,
        reason, created_at, updated_at)
    VALUES (:account, :order_id, :broker, :client_id, :symbol, 'SELL', :qty, 'LIMIT',
        :limit_price, :trigger_price, 'FILLED', :qty, :price, :reason, :created_at, :at)
    ON CONFLICT (account_id, id) DO UPDATE SET client_order_id = excluded.client_order_id,
        limit_price = excluded.limit_price, trigger_price = excluded.trigger_price,
        status = excluded.status, filled_quantity = excluded.filled_quantity,
        filled_price = excluded.filled_price, reason = excluded.reason, updated_at = excluded.updated_at
"""
_SAVE_EVENT = """
    INSERT INTO order_events (account_id, broker, order_id, status, filled_quantity,
        filled_price, reason, at)
    VALUES (:account, :broker, :order_id, 'FILLED', :qty, :price, :reason, :at)
"""
_SAVE_FILL = """
    INSERT INTO fills (id, account_id, broker, order_id, symbol, side, quantity, price, filled_at)
    VALUES (:fill_id, :account, :broker, :order_id, :symbol, 'SELL', :qty, :price, :at)
"""
_CLOSE_POSITION = """
    UPDATE positions SET status = 'CLOSED', quantity = 0, exit_quantity = :qty,
        avg_exit_price = :price, realized_pnl = :pnl, closed_at = :at
    WHERE id = :position_id
"""
_LINK_FILL = """
    INSERT INTO position_fills (position_id, fill_id, quantity, role)
    VALUES (:position_id, :fill_id, :qty, 'exit')
"""


def _money_units(value: float | None) -> int | None:
    return int(to_decimal(value) / Money.SCALE) if value is not None else None


def _sqlite_time(value: datetime) -> str:
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.isoformat(sep=" ", timespec="microseconds")


class FastFlatSQLite:
    """Own one warm connection and perform each settlement in one worker call."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path).resolve()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flat-ledger")
        self._connection: sqlite3.Connection | None = None
        self._closed = False

    def _connect(self) -> sqlite3.Connection | None:
        if self._connection is not None:
            return self._connection
        if not self._path.is_file():
            return None
        connection = sqlite3.connect(self._path, timeout=0, isolation_level=None)
        try:
            if connection.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                connection.close()
                return None
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA synchronous = FULL")
            connection.row_factory = sqlite3.Row
            # Prepare the two lookup statements before trading when possible.
            connection.execute(_PRIOR_ORDER, (0, "")).fetchone()
            connection.execute(_OPEN_POSITIONS, (0, "")).fetchall()
        except BaseException:
            connection.close()
            raise
        self._connection = connection
        return connection

    async def warm(self) -> bool:
        if self._closed:
            return False
        try:
            return await asyncio.get_running_loop().run_in_executor(self._worker, self._connect) is not None
        except sqlite3.Error:
            return False

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await asyncio.get_running_loop().run_in_executor(self._worker, self._close_connection)
        finally:
            self._worker.shutdown(wait=False)

    def _close_connection(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    async def record_full_close(self, account_id: int, broker: str, order: Order) -> bool:
        if (
            self._closed or broker != "fyers" or order.side is not Side.SELL
            or order.product is not Product.INTRADAY or order.order_type is not OrderType.LIMIT
            or order.status is not OrderStatus.FILLED or not order.client_order_id
            or not order.symbol.endswith(("CE", "PE"))
            or order.quantity <= 0 or order.filled_quantity not in (0, order.quantity)
            or not order.filled_price or order.filled_price <= 0
        ):
            return False
        settlement = asyncio.get_running_loop().run_in_executor(
            self._worker, self._settle, account_id, broker, order.model_copy(),
        )
        try:
            return await asyncio.shield(settlement)
        except asyncio.CancelledError:
            # A running sqlite call cannot be interrupted by cancelling its asyncio
            # future. Keep the caller's ledger lock until the transaction has settled.
            try:
                await asyncio.shield(settlement)
            except (sqlite3.Error, InvalidOperation, OverflowError):
                pass
            raise
        except (sqlite3.Error, InvalidOperation, OverflowError):
            # Busy, unsupported or failed commits go through the normal ledger. Its
            # cumulative fill check also handles a commit whose outcome was uncertain.
            return False

    def _settle(self, account_id: int, broker: str, order: Order) -> bool:
        connection = self._connect()
        if connection is None:
            return False
        price = _money_units(order.filled_price)
        if price is None or price <= 0:
            return False
        at = _sqlite_time(order.updated_at)
        connection.execute("BEGIN IMMEDIATE")
        try:
            previous = connection.execute(_PRIOR_ORDER, (account_id, order.id)).fetchone()
            if previous is not None and (
                previous["status"] != OrderStatus.OPEN.value or previous["filled_quantity"] != 0
                or previous["broker"] != broker or previous["symbol"] != order.symbol
                or previous["side"] != Side.SELL.value or previous["quantity"] != order.quantity
                or previous["order_type"] != OrderType.LIMIT.value
                or previous["client_order_id"] not in (None, order.client_order_id)
            ):
                return False
            positions = connection.execute(_OPEN_POSITIONS, (account_id, order.symbol)).fetchall()
            if len(positions) != 1:
                return False
            position = positions[0]
            if (
                position["broker"] != broker or position["direction"] != "LONG"
                or position["quantity"] != order.quantity or position["entry_quantity"] != order.quantity
                or position["exit_quantity"] != 0 or position["avg_exit_price"] is not None
                or position["realized_pnl"] != 0 or type(position["avg_entry_price"]) is not int
            ):
                return False
            values = {
                "account": account_id, "broker": broker, "order_id": order.id,
                "client_id": order.client_order_id, "symbol": order.symbol,
                "qty": order.quantity, "price": price, "reason": order.reason, "at": at,
                "limit_price": _money_units(order.limit_price),
                "trigger_price": _money_units(order.trigger_price) if order.trigger_price else (
                    previous["trigger_price"] if previous is not None else None
                ),
                "created_at": previous["created_at"] if previous is not None else _sqlite_time(order.created_at),
                "fill_id": f"{account_id}:{order.id}:{order.quantity}",
                "position_id": position["id"],
                # All prices already have the Money scale. An integer difference times
                # an integer quantity has exactly the same scale and rounding as P&L.
                "pnl": (price - position["avg_entry_price"]) * order.quantity,
            }
            connection.execute(_SAVE_ORDER, values)
            connection.execute(_SAVE_EVENT, values)
            connection.execute(_SAVE_FILL, values)
            if connection.execute(_CLOSE_POSITION, values).rowcount != 1:
                return False
            connection.execute(_LINK_FILL, values)
            connection.commit()
            return True
        finally:
            if connection.in_transaction:
                connection.rollback()
