from datetime import date, datetime

from sqlalchemy import JSON, Date, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base, UTCDateTime, utcnow


class BrokerAccount(Base):
    """One user's account at one broker. Every order, fill, position and strategy instance
    belongs to exactly one of these.

    `credentials` and `access_token` hold ciphertext only (app.accounts.vault), bound to this
    row's id. `options` is not secret (product type, paper starting cash).
    """

    __tablename__ = "broker_accounts"
    __table_args__ = (UniqueConstraint("user_id", "label", name="uq_broker_accounts_user_label"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    broker: Mapped[str] = mapped_column(String(16))  # paper / fyers / zerodha
    label: Mapped[str] = mapped_column(String(64))
    credentials: Mapped[str | None] = mapped_column(Text, nullable=True)  # encrypted JSON
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    access_token: Mapped[str | None] = mapped_column(Text, nullable=True)  # encrypted
    token_date: Mapped[date | None] = mapped_column(Date, nullable=True)  # IST trading day
    # active / deleted (credentials wiped, history kept)
    status: Mapped[str] = mapped_column(String(8), default="active")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)


class BrokerApiUsage(Base):
    """Durable per-account daily reservations for broker API resources.

    A reservation is committed immediately before the physical request. This may conservatively
    over-count a request if the process dies between the commit and the broker call, but it can
    never forget spent quota after a restart.
    """

    __tablename__ = "broker_api_usage"

    account_id: Mapped[int] = mapped_column(
        ForeignKey("broker_accounts.id", ondelete="CASCADE"), primary_key=True,
    )
    trading_day: Mapped[date] = mapped_column(Date, primary_key=True)
    resource: Mapped[str] = mapped_column(String(32), primary_key=True)
    count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
