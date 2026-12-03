"""strategy signal execution timings

Revision ID: e7b4c2d9a6f1
Revises: c4d2f8a1b7e9
Create Date: 2026-12-03 13:00:00.000000
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e7b4c2d9a6f1"
down_revision: Union[str, Sequence[str], None] = "c4d2f8a1b7e9"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "strategy_signals",
        sa.Column("timings", sa.JSON(), server_default="{}", nullable=False),
    )


def downgrade() -> None:
    op.drop_column("strategy_signals", "timings")
