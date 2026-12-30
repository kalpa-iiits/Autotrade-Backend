from datetime import datetime
from decimal import Decimal

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Index, Integer, String, UniqueConstraint, false
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base, Money, UTCDateTime, utcnow


class StrategyInstance(Base):
    """One run of a deployment from app/strategies/deployments.py on one broker account,
    symbol and timeframe.

    Account, symbol, timeframe and position sizing are chosen in the app by the account's owner.
    Everything else (strategy, params, default size, limits, mode) is copied from code at startup. Status and history
    live here.
    """

    __tablename__ = "strategy_instances"
    __table_args__ = (
        UniqueConstraint(
            "account_id", "deployment_key", "symbol", "timeframe", "launch_key",
            name="uq_strategy_instance_target",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    account_id: Mapped[int] = mapped_column(ForeignKey("broker_accounts.id"), index=True)
    deployment_key: Mapped[str] = mapped_column(String(64), index=True)  # Deployment.key
    strategy: Mapped[str] = mapped_column(String(64))  # Strategy.name
    label: Mapped[str] = mapped_column(String(128))
    symbol: Mapped[str] = mapped_column(String(64))
    timeframe: Mapped[str] = mapped_column(String(8))  # key of TIMEFRAMES, e.g. "1m"
    # Manual instances use an empty key. Children of an automatic launch share its key.
    launch_key: Mapped[str] = mapped_column(String(64), default="", server_default="")
    params: Mapped[dict] = mapped_column(JSON, default=dict)
    # Durable, strategy-owned checkpoint. Strategies update this only when decision state
    # changes (for example a trailing stop ratchets), never for ordinary market ticks.
    strategy_state: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    auto_armed: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # stopped / running / error / removed (deployment no longer in code) / archived (removed in app)
    status: Mapped[str] = mapped_column(String(8), default="stopped")
    quantity: Mapped[int] = mapped_column(Integer)  # default size of buy()/sell()
    # Position sizing, chosen by the user: "fixed" trades `fixed_quantity` units (None = the
    # code's quantity); "capital" buys as many units as `capital_per_trade` pays for at entry.
    # Either way max_order_qty and max_position (from code) cap it.
    size_mode: Mapped[str] = mapped_column(String(8), default="fixed", server_default="fixed")
    fixed_quantity: Mapped[int | None] = mapped_column(Integer, nullable=True)
    opening_option_lots: Mapped[int | None] = mapped_column(Integer, nullable=True)
    capital_per_trade: Mapped[Decimal | None] = mapped_column(Money, nullable=True)
    max_order_qty: Mapped[int] = mapped_column(Integer)
    max_position: Mapped[int] = mapped_column(Integer)  # absolute net quantity
    max_orders_per_day: Mapped[int] = mapped_column(Integer)
    last_error: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)


class StrategySignal(Base):
    """Every trade a strategy asked for, and what happened to it."""

    __tablename__ = "strategy_signals"
    __table_args__ = (Index("ix_strategy_signals_instance", "instance_id", "id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    instance_id: Mapped[int] = mapped_column(ForeignKey("strategy_instances.id", ondelete="CASCADE"))
    at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    symbol: Mapped[str] = mapped_column(String(64))
    side: Mapped[str] = mapped_column(String(4))
    quantity: Mapped[int] = mapped_column(Integer)
    price: Mapped[float | None] = mapped_column(Float, nullable=True)  # last price when signalled
    reason: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # placed / rejected (by broker) / blocked (by a risk check); signal_only = recorded by the
    # dry-run mode that no longer exists (old history)
    outcome: Mapped[str] = mapped_column(String(12))
    message: Mapped[str | None] = mapped_column(String(512), nullable=True)
    broker: Mapped[str | None] = mapped_column(String(32), nullable=True)
    order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # The generated client order id is committed here around a physical broker send. Most
    # strategies use a pre-send outbox; explicitly latency-first strategies bind it in memory,
    # dispatch first, and persist it in a background retry task.
    timings: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
