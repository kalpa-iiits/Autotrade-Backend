"""broker API usage

Revision ID: c4d2f8a1b7e9
Revises: a91f24e8c6b0
Create Date: 2026-12-01 12:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "c4d2f8a1b7e9"
down_revision: Union[str, Sequence[str], None] = "a91f24e8c6b0"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "broker_api_usage",
        sa.Column("account_id", sa.Integer(), nullable=False),
        sa.Column("trading_day", sa.Date(), nullable=False),
        sa.Column("resource", sa.String(length=32), nullable=False),
        sa.Column("count", sa.Integer(), server_default="0", nullable=False),
        sa.ForeignKeyConstraint(
            ["account_id"], ["broker_accounts.id"], ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("account_id", "trading_day", "resource"),
    )


def downgrade() -> None:
    op.drop_table("broker_api_usage")
