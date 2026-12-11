"""Store a lot count for the dynamically selected Opening Reference options."""

import sqlalchemy as sa
from alembic import op

revision = "d5b6278a987a"
down_revision = "ef29c70d31a4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("strategy_instances", sa.Column("opening_option_lots", sa.Integer(), nullable=True))


def downgrade() -> None:
    op.drop_column("strategy_instances", "opening_option_lots")
