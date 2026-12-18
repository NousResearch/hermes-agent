"""state_meta: per-profile bookkeeping keys.

Revision ID: 0001
Revises:
Create Date: 2026-12-07

Revisions spell their tables out instead of importing ``persistence.sqla.schema``: a revision is history and must
keep producing the schema it produced when it was written.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "state_meta",
        sa.Column("id", sa.BigInteger().with_variant(sa.Integer(), "sqlite"), sa.Identity(), nullable=False),
        sa.Column("profile_key", sa.Text(), nullable=False),
        sa.Column("key", sa.Text(), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_state_meta"),
        sa.UniqueConstraint("profile_key", "key", name="uq_state_meta_profile_key_key"),
    )


def downgrade() -> None:
    op.drop_table("state_meta")
