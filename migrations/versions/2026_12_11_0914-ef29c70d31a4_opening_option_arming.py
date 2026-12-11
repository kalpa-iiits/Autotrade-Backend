"""Persist arming for the daily 09:14 option selector."""

import sqlalchemy as sa
from alembic import op

revision = "ef29c70d31a4"
down_revision = "e7b4c2d9a6f1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("strategy_instances", sa.Column(
        "auto_armed", sa.Boolean(), nullable=False, server_default=sa.false(),
    ))


def downgrade() -> None:
    op.drop_column("strategy_instances", "auto_armed")
