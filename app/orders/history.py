"""Order history reads. Writes happen in app.trades.ledger on every order update."""

from sqlalchemy import select

from app.core import db
from app.orders.models import OrderEvent, OrderRecord
from app.orders.schemas import Order
from app.strategies.models import StrategyInstance, StrategySignal


def _to_order(r: OrderRecord) -> Order:
    return Order(
        id=r.id, client_order_id=r.client_order_id, symbol=r.symbol, side=r.side,
        quantity=r.quantity, order_type=r.order_type, limit_price=r.limit_price,
        trigger_price=r.trigger_price, status=r.status,
        filled_quantity=r.filled_quantity, filled_price=r.filled_price, reason=r.reason,
        created_at=r.created_at, updated_at=r.updated_at,
    )


async def list_history(
    account_id: int, symbol: str | None = None, limit: int = 100
) -> list[dict]:
    query = (select(OrderRecord).where(OrderRecord.account_id == account_id)
             .order_by(OrderRecord.updated_at.desc()).limit(limit))
    if symbol:
        query = query.where(OrderRecord.symbol == symbol)
    async with db.session() as s:
        rows = list(await s.scalars(query))
        strategies = await strategies_of(s, account_id, [r.id for r in rows])
    return [{"account_id": r.account_id, "broker": r.broker, "strategy": strategies.get(r.id),
             **_to_order(r).model_dump(mode="json")} for r in rows]


async def strategies_of(s, account_id: int, order_ids: list[str]) -> dict[str, str]:
    """order id -> label of the strategy instance that placed it (orders placed by hand are left out)."""
    if not order_ids:
        return {}
    rows = await s.execute(
        select(StrategySignal.order_id, StrategyInstance.label)
        .join(StrategyInstance, StrategyInstance.id == StrategySignal.instance_id)
        .where(StrategyInstance.account_id == account_id, StrategySignal.order_id.in_(order_ids))
    )
    return {order_id: label for order_id, label in rows}


async def find_by_client_order_id(account_id: int, client_order_id: str) -> Order | None:
    """Latest recorded state of the order placed with this client order id, if any."""
    async with db.session() as s:
        row = await s.scalar(select(OrderRecord).where(
            OrderRecord.account_id == account_id, OrderRecord.client_order_id == client_order_id,
        ).limit(1))
    return _to_order(row) if row is not None else None


async def recorded_states(account_id: int, order_ids: list[str]) -> dict[str, tuple]:
    """Order id -> recorded execution state and client tag, for the given ids."""
    if not order_ids:
        return {}
    async with db.session() as s:
        rows = await s.execute(
            select(
                OrderRecord.id,
                OrderRecord.status,
                OrderRecord.filled_quantity,
                OrderRecord.filled_price,
                OrderRecord.limit_price,
                OrderRecord.order_type,
                OrderRecord.client_order_id,
            )
            .where(OrderRecord.account_id == account_id, OrderRecord.id.in_(order_ids))
        )
        return {
            oid: (status, filled, price, limit_price, order_type, client_order_id)
            for oid, status, filled, price, limit_price, order_type, client_order_id in rows
        }


async def list_events(account_id: int, order_id: str) -> list[dict]:
    query = (select(OrderEvent).where(OrderEvent.account_id == account_id, OrderEvent.order_id == order_id)
             .order_by(OrderEvent.id))
    async with db.session() as s:
        return [
            {"account_id": e.account_id, "broker": e.broker, "order_id": e.order_id, "status": e.status,
             "filled_quantity": e.filled_quantity, "filled_price": e.filled_price,
             "reason": e.reason, "at": e.at.isoformat()}
            for e in await s.scalars(query)
        ]
