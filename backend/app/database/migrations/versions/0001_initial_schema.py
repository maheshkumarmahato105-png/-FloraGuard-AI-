"""Initial prediction_history schema supporting SQLite, PostgreSQL, and artifact object keys.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-09
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not inspector.has_table("prediction_history"):
        op.create_table(
            "prediction_history",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("request_id", sa.String(length=64), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("status", sa.String(length=32), nullable=False),
            sa.Column("predicted_class", sa.String(length=200), nullable=True),
            sa.Column("is_healthy", sa.Boolean(), nullable=True),
            sa.Column("confidence", sa.Float(), nullable=True),
            sa.Column("top_predictions_json", sa.Text(), nullable=True),
            sa.Column("entropy", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("margin", sa.Float(), nullable=False, server_default="0.0"),
            sa.Column("is_uncertain", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("rejection_reason", sa.Text(), nullable=True),
            sa.Column("model_name", sa.String(length=120), nullable=False),
            sa.Column("checkpoint_id", sa.String(length=128), nullable=False),
            sa.Column("image_id", sa.String(length=64), nullable=False),
            sa.Column("image_retained", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("explanation_available", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("explanation_method", sa.String(length=64), nullable=True),
            sa.Column("heatmap_filename", sa.String(length=255), nullable=True),
            sa.Column("overlay_filename", sa.String(length=255), nullable=True),
            sa.Column("storage_backend", sa.String(length=32), nullable=True),
            sa.Column("heatmap_object_key", sa.String(length=512), nullable=True),
            sa.Column("overlay_object_key", sa.String(length=512), nullable=True),
        )
        op.create_index("ix_prediction_history_request_id", "prediction_history", ["request_id"], unique=True)
        op.create_index("ix_prediction_history_created_at", "prediction_history", ["created_at"], unique=False)
        op.create_index("ix_prediction_history_status", "prediction_history", ["status"], unique=False)
        op.create_index("ix_prediction_history_predicted_class", "prediction_history", ["predicted_class"], unique=False)
    else:
        existing = {col["name"] for col in inspector.get_columns("prediction_history")}
        for col_name, col_type in (
            ("storage_backend", sa.String(length=32)),
            ("heatmap_object_key", sa.String(length=512)),
            ("overlay_object_key", sa.String(length=512)),
        ):
            if col_name not in existing:
                op.add_column("prediction_history", sa.Column(col_name, col_type, nullable=True))


def downgrade() -> None:
    # Non-destructive by policy: preserve prediction history unless explicitly dropped manually.
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if inspector.has_table("prediction_history"):
        for col_name in ("overlay_object_key", "heatmap_object_key", "storage_backend"):
            existing = {col["name"] for col in inspector.get_columns("prediction_history")}
            if col_name in existing:
                op.drop_column("prediction_history", col_name)
