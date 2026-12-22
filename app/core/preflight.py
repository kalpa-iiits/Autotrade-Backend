"""Fail-closed validation used both at startup and by the deployment pipeline."""

import asyncio
from datetime import datetime, time

from sqlalchemy import and_, case, func, or_, select

from app.core.config import production_config_errors, settings
from app.core.execution_affinity import validate_execution_affinity
from app.core.database_credentials import create_database_engine
from app.core.market import IST
from app.orders.models import OrderRecord
from app.orders.schemas import OrderStatus
from app.strategies.models import StrategyInstance, StrategySignal
from app.strategies.opening_option_pairs import AUTO_OPTION_SIDES
from app.trades.models import Position


async def _opening_close_recovery_blockers() -> list[str]:
    timings = StrategySignal.timings
    statement = select(
        select(Position.id).where(Position.status == "OPEN").exists(),
        select(OrderRecord.id).where(OrderRecord.status == OrderStatus.OPEN.value).exists(),
        select(StrategySignal.id).where(
            StrategySignal.outcome == "blocked",
            or_(
                timings["unknown_client_order_id"].as_string() != "",
                timings["stopped_open_recovery_at"].as_string() != "",
                timings["recovery_manual_required"].as_boolean().is_(True),
            ),
        ).exists(),
    )
    engine = create_database_engine(hide_parameters=True)
    try:
        async with asyncio.timeout(10), engine.connect() as connection:
            flags = (await connection.execute(statement)).one()
    finally:
        await engine.dispose()
    names = ("open positions", "open orders", "unresolved order submissions")
    return [name for name, found in zip(names, flags) if found]


async def _check_managed_database() -> None:
    engine = create_database_engine(hide_parameters=True)
    try:
        async with asyncio.timeout(15), engine.connect() as connection:
            await connection.exec_driver_sql("SELECT 1")
    finally:
        await engine.dispose()


async def check_opening_strategy_restart(now: datetime | None = None) -> None:
    """Keep armed opening strategies online from pre-open selection through the last close."""
    now = (now or datetime.now(IST)).astimezone(IST)
    if now.weekday() >= 5 or not time(9, 13) <= now.time() < time(15, 45):
        return
    engine = create_database_engine(hide_parameters=True)
    try:
        async with asyncio.timeout(10), engine.connect() as connection:
            active = await connection.scalar(select(select(StrategyInstance.id).where(
                StrategyInstance.deployment_key.in_(AUTO_OPTION_SIDES),
                or_(StrategyInstance.auto_armed.is_(True), StrategyInstance.status == "running"),
            ).exists()))
    finally:
        await engine.dispose()
    if active:
        raise RuntimeError("Release staged. Restart after 15:45 IST while an opening option pair is armed or running.")


async def check_0922_option_chart_migration(now: datetime | None = None) -> None:
    """Keep the spot-driven release available to manage outstanding shorts during the cutover."""
    now = (now or datetime.now(IST)).astimezone(IST)
    legacy = (
        StrategyInstance.deployment_key == "nifty-0922-range-breakout-options",
        StrategyInstance.label.endswith("200+ ITM Shorts"),
    )
    checkpoint = StrategyInstance.strategy_state
    # Archived or stopped strategies can retain a stale checkpoint after their ledger is flat.
    active = and_(
        StrategyInstance.status.in_(("running", "error")),
        or_(
            checkpoint["direction"].as_integer() != 0,
            checkpoint["entry_pending_direction"].as_integer() != 0,
            checkpoint["cancel_only"].as_boolean().is_(True),
        ),
    )
    if now.weekday() < 5 and time(9, 23) <= now.time() < time(15, 10):
        active = or_(active, StrategyInstance.status == "running")
    orders = (
        select(OrderRecord.account_id, OrderRecord.id, OrderRecord.symbol,
               OrderRecord.side, OrderRecord.status, OrderRecord.filled_quantity)
        .join(StrategySignal, StrategySignal.order_id == OrderRecord.id)
        .join(StrategyInstance, and_(
            StrategyInstance.id == StrategySignal.instance_id,
            StrategyInstance.account_id == OrderRecord.account_id,
        ))
        .where(*legacy).distinct().subquery()
    )
    net_units = func.sum(case(
        (orders.c.side == "BUY", orders.c.filled_quantity),
        else_=-orders.c.filled_quantity,
    ))
    unsettled = select(orders.c.symbol).group_by(orders.c.account_id, orders.c.symbol).having(net_units != 0)
    unknown = (
        select(StrategySignal.id).join(StrategyInstance)
        .where(
            *legacy, StrategySignal.outcome == "blocked", StrategySignal.order_id.is_(None),
            StrategySignal.timings["unknown_client_order_id"].as_string() != "",
        )
    )
    statement = select(or_(
        select(StrategyInstance.id).where(*legacy, active).exists(),
        select(orders.c.id).where(orders.c.status == OrderStatus.OPEN.value).exists(),
        unsettled.exists(),
        unknown.exists(),
    ))
    engine = create_database_engine(hide_parameters=True)
    try:
        async with asyncio.timeout(10), engine.connect() as connection:
            if await connection.scalar(statement):
                raise RuntimeError("09:22 option chart release blocked by active legacy trading or unsettled orders")
    finally:
        await engine.dispose()


def validate_production() -> None:
    errors = production_config_errors(settings)
    if settings.environment != "production":
        errors.insert(0, "AUTOTRADE_ENVIRONMENT must be production")
    if errors:
        raise RuntimeError("Unsafe production configuration:\n- " + "\n- ".join(errors))
    validate_execution_affinity(settings)
    if settings.database_secret_arn:
        try:
            asyncio.run(_check_managed_database())
        except Exception as exc:
            raise RuntimeError(f"Could not verify managed database access ({type(exc).__name__})") from None
    if settings.opening_close_recoveries:
        try:
            blockers = asyncio.run(_opening_close_recovery_blockers())
        except Exception:
            raise RuntimeError("Could not verify the production ledger is flat for opening-close recovery") from None
        if blockers:
            raise RuntimeError("Opening-close recovery deployment blocked by " + ", ".join(blockers))


if __name__ == "__main__":
    validate_production()
    asyncio.run(check_0922_option_chart_migration())
    print("Production configuration is valid")
