"""Fail-closed validation used both at startup and by the deployment pipeline."""

import asyncio
from datetime import datetime, time

from sqlalchemy import or_, select

from app.core.config import production_config_errors, settings
from app.core.database_credentials import create_database_engine
from app.core.market import IST
from app.orders.models import OrderRecord
from app.orders.schemas import OrderStatus
from app.strategies.models import StrategyInstance, StrategySignal
from app.strategies.opening_option_pairs import SIDES, WARM_UP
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
    if now.weekday() >= 5 or not WARM_UP <= now.time() < time(15, 45):
        return
    engine = create_database_engine(hide_parameters=True)
    try:
        async with asyncio.timeout(10), engine.connect() as connection:
            active = await connection.scalar(select(select(StrategyInstance.id).where(
                StrategyInstance.deployment_key.in_(SIDES),
                or_(StrategyInstance.auto_armed.is_(True), StrategyInstance.status == "running"),
            ).exists()))
    finally:
        await engine.dispose()
    if active:
        raise RuntimeError("Release staged. Restart after 15:45 IST while TP50 or TP100 is armed or running.")


def validate_production() -> None:
    errors = production_config_errors(settings)
    if settings.environment != "production":
        errors.insert(0, "AUTOTRADE_ENVIRONMENT must be production")
    if errors:
        raise RuntimeError("Unsafe production configuration:\n- " + "\n- ".join(errors))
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
    print("Production configuration is valid")
