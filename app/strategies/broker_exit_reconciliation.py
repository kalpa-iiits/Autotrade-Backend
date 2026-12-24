"""Attribute broker-confirmed exits using the account ledger's fill allocations."""

from collections import defaultdict

from sqlalchemy import case, or_, select

from app.core import db
from app.core.db import utcnow
from app.orders.models import OrderRecord
from app.orders.schemas import Order, OrderStatus, Side
from app.strategies.builtin.previous_body_breakout import PREVIOUS_BODY_SINGLE_OPTION_KEY
from app.strategies.models import StrategyInstance, StrategySignal
from app.trades.models import Fill, Position, PositionFill


EXIT_RECONCILIATION_SOURCE = "broker_exit_reconciliation"


def strategy_filled_quantity():
    """A broker exit can include units owned outside this strategy."""
    return case(
        (StrategySignal.timings["source"].as_string() == EXIT_RECONCILIATION_SOURCE, StrategySignal.quantity),
        else_=OrderRecord.filled_quantity,
    )


async def attribute_broker_exits(
    config: StrategyInstance, quantities: dict[str, int], orders: list[Order],
) -> bool:
    """Link existing fills for all mismatches in one transaction, or leave the ledger alone."""
    orders_by_id = {order.id: order for order in orders}
    recovered = []
    async with db.session() as session, session.begin():
        for symbol, quantity in sorted(quantities.items()):
            signals = await _exit_signals(session, config, symbol, quantity, orders_by_id)
            if not signals:
                return False
            recovered.extend(signals)
        session.add_all(recovered)
    return True


async def _exit_signals(session, config, symbol, quantity, orders):
    position = await session.scalar(
        select(Position).where(Position.account_id == config.account_id, Position.symbol == symbol)
        .order_by(Position.id.desc()).limit(1)
    )
    side = Side.SELL if quantity > 0 else Side.BUY
    if (
        position is None or position.status != "CLOSED" or position.quantity != 0
        or position.direction != ("LONG" if quantity > 0 else "SHORT")
    ):
        return []

    allocations = (await session.execute(
        select(PositionFill.role, PositionFill.quantity, Fill)
        .join(Fill, Fill.id == PositionFill.fill_id)
        .where(PositionFill.position_id == position.id)
        .order_by(Fill.filled_at, Fill.id)
    )).all()
    order_ids = {fill.order_id for _, _, fill in allocations}
    records = {
        record.id: record for record in await session.scalars(
            select(OrderRecord).where(
                OrderRecord.account_id == config.account_id, OrderRecord.id.in_(order_ids),
            ).order_by(OrderRecord.id).with_for_update()
        )
    }
    tags = {record.client_order_id for record in records.values() if record.client_order_id}
    tags.update(orders[key].client_order_id for key in order_ids & orders.keys()
                if orders[key].client_order_id)
    signals = await session.scalars(
        select(StrategySignal).join(StrategyInstance, StrategyInstance.id == StrategySignal.instance_id)
        .where(StrategyInstance.account_id == config.account_id, or_(
            StrategySignal.symbol == symbol, StrategySignal.order_id.in_(order_ids),
            StrategySignal.timings["unknown_client_order_id"].as_string().in_(tags),
            StrategySignal.timings["client_order_id"].as_string().in_(tags),
        ))
    )
    owners = {}
    claimed_tags = set()
    for signal in signals:
        timings = signal.timings or {}
        unknown = timings.get("unknown_client_order_id")
        if timings.get("recovery_manual_required") or (unknown and not signal.order_id):
            return []
        claimed_tags.update(tag for tag in (unknown, timings.get("client_order_id")) if tag)
        if signal.order_id in order_ids:
            if signal.outcome != "placed" or signal.order_id in owners:
                return []
            owners[signal.order_id] = signal.instance_id

    # The opt-in is limited to a fully closed Single Option position with one
    # combined exit, exactly one strategy owner, and separate manual entry fills.
    entry_side = Side.BUY if side == Side.SELL else Side.SELL
    manual_units = 0
    owned_units = 0
    owned_exit = False
    exits = defaultdict(list)
    for role, allocated, fill in allocations:
        if fill.account_id != config.account_id or fill.symbol != symbol:
            return []
        owner = owners.get(fill.order_id)
        if owner == config.id:
            if role == "entry" and allocated == fill.quantity and fill.side == entry_side.value:
                owned_units += allocated
            else:
                owned_exit = True
            continue
        if owner is not None or allocated != fill.quantity:
            return []
        if (config.deployment_key == PREVIOUS_BODY_SINGLE_OPTION_KEY and
                role == "entry" and fill.side == entry_side.value):
            manual_units += allocated
            continue
        if role != "exit" or fill.side != side.value:
            return []
        exits[fill.order_id].append(fill)
    if sum(fill.quantity for fills in exits.values() for fill in fills) != abs(quantity) + manual_units:
        return []
    if manual_units and (owned_exit or owned_units != abs(quantity) or len(exits) != 1):
        return []

    recovered = []
    for order_id, fills in exits.items():
        order = orders.get(order_id)
        record = records.get(order_id)
        filled = sum(fill.quantity for fill in fills)
        if (
            order is None or record is None or order.symbol != symbol or order.side != side
            or order.status != OrderStatus.FILLED or record.status != OrderStatus.FILLED.value
            or order.filled_quantity != filled or record.filled_quantity != filled
            or record.side != side.value or record.symbol != symbol
            or order.client_order_id in claimed_tags or record.client_order_id in claimed_tags
        ):
            return []
        recovered.append(StrategySignal(
            instance_id=config.id, symbol=symbol, side=side.value, quantity=filled - manual_units,
            at=max(fill.filled_at for fill in fills), broker=record.broker, order_id=order_id,
            outcome="placed", reason="Reconciled broker exit",
            message="Existing broker exit fill attributed from the account ledger",
            timings={"source": EXIT_RECONCILIATION_SOURCE, "reconciled_at": utcnow().isoformat()},
        ))
    return recovered
