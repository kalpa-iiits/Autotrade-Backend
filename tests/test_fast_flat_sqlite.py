import asyncio
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from app.accounts.models import BrokerAccount
from app.auth.models import User
from app.core import db
from app.core.config import settings
from app.orders.schemas import Order, OrderStatus, OrderType, Product, Side
from app.trades.fast_flat_sqlite import FastFlatSQLite
from app.trades.ledger import TradeLedger


@pytest.mark.parametrize("prior_open", [False, True], ids=["first-update", "after-open"])
def test_fast_flat_sqlite_matches_the_normal_ledger(tmp_path, prior_open):
    path = tmp_path / "test.db"
    ist = timezone(timedelta(hours=5, minutes=30))
    placed_at = datetime(2026, 12, 8, 9, 21, 0, 123456, tzinfo=ist)
    filled_at = placed_at + timedelta(seconds=1)

    def option_order(order_id, side, status, price=None):
        return Order(
            id=order_id, client_order_id=order_id, symbol="NSE:NIFTY26D0825800CE",
            side=side, quantity=65, order_type=OrderType.LIMIT, product=Product.INTRADAY,
            limit_price=91.25, status=status, filled_quantity=65 if price is not None else 0,
            filled_price=price, created_at=placed_at, updated_at=filled_at if price is not None else placed_at,
        )

    async def scenario():
        await db.init(settings.database_url)
        fast = FastFlatSQLite(path)
        try:
            assert await fast.warm()
            async with db.session() as session, session.begin():
                session.add(User(id=1, username="isolated", password_hash="unused"))
                await session.flush()
                session.add_all([
                    BrokerAccount(id=1, user_id=1, broker="fyers", label="Normal"),
                    BrokerAccount(id=2, user_id=1, broker="fyers", label="Accelerated"),
                ])

            regular, accelerated = [TradeLedger(account, "fyers") for account in (1, 2)]
            entry = option_order("entry", Side.BUY, OrderStatus.FILLED, 90.01235)
            for ledger in (regular, accelerated):
                await ledger.on_order(entry)
                if prior_open:
                    await ledger.on_order(option_order("exit", Side.SELL, OrderStatus.OPEN))

            close = option_order("exit", Side.SELL, OrderStatus.FILLED, 91.01725)
            partial = close.model_copy(update={"filled_quantity": 64})
            assert not await fast.record_full_close(2, "fyers", partial)
            await regular.on_order(close)
            assert await fast.record_full_close(2, "fyers", close)
            assert not await fast.record_full_close(2, "fyers", close)

            checks = (
                "SELECT id, status, filled_quantity, filled_price, created_at, updated_at "
                "FROM orders WHERE account_id = ? ORDER BY id",
                "SELECT order_id, status, filled_quantity, filled_price, at "
                "FROM order_events WHERE account_id = ? ORDER BY id",
                "SELECT order_id, quantity, price, filled_at "
                "FROM fills WHERE account_id = ? ORDER BY filled_at, order_id",
                "SELECT symbol, direction, status, quantity, exit_quantity, avg_exit_price, realized_pnl, closed_at "
                "FROM positions WHERE account_id = ?",
                "SELECT f.order_id, pf.quantity, pf.role FROM position_fills pf "
                "JOIN fills f ON f.id = pf.fill_id WHERE f.account_id = ? ORDER BY pf.role",
            )
            with sqlite3.connect(path) as connection:
                for sql in checks:
                    expected = connection.execute(sql, (1,)).fetchall()
                    assert expected
                    assert connection.execute(sql, (2,)).fetchall() == expected
        finally:
            await fast.close()
            await db.close()

    asyncio.run(scenario())
