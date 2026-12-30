"""Allow multiple automatic launches on the same strategy instrument."""

import sqlalchemy as sa
from alembic import op

revision = "b74fb264ed6c"
down_revision = "d5b6278a987a"
branch_labels = None
depends_on = None

TARGET = ("account_id", "deployment_key", "symbol", "timeframe")
CONSTRAINT = "uq_strategy_instance_target"


def _change_target(*, upgrade: bool) -> None:
    sqlite = op.get_context().dialect.name == "sqlite"
    if sqlite:
        # SQLite rebuilds strategy_instances to change its unique constraint. With foreign
        # keys enabled the temporary drop cascades into strategy_signals.
        op.execute("CREATE TEMP TABLE strategy_signals_launch_backup AS SELECT * FROM strategy_signals")

    with op.batch_alter_table("strategy_instances") as batch:
        batch.drop_constraint(CONSTRAINT, type_="unique")
        if upgrade:
            batch.add_column(sa.Column("launch_key", sa.String(64), nullable=False, server_default=""))
            batch.create_unique_constraint(CONSTRAINT, (*TARGET, "launch_key"))
        else:
            batch.drop_column("launch_key")
            batch.create_unique_constraint(CONSTRAINT, TARGET)

    if sqlite:
        op.execute(
            "INSERT INTO strategy_signals SELECT saved.* FROM strategy_signals_launch_backup AS saved "
            "WHERE NOT EXISTS (SELECT 1 FROM strategy_signals WHERE id = saved.id)"
        )
        op.execute("DROP TABLE strategy_signals_launch_backup")


def upgrade() -> None:
    _change_target(upgrade=True)


def downgrade() -> None:
    if not op.get_context().as_sql and op.get_bind().execute(sa.text(
        "SELECT 1 FROM strategy_instances GROUP BY account_id, deployment_key, symbol, timeframe "
        "HAVING COUNT(*) > 1 LIMIT 1"
    )).first() is not None:
        raise RuntimeError("The previous schema cannot store multiple launches for the same strategy instrument")
    _change_target(upgrade=False)
