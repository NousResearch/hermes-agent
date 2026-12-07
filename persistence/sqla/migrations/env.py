"""Alembic environment: online mode only, over the connection ``persistence.sqla.migrate`` passes in."""

from __future__ import annotations

from alembic import context

from persistence.sqla.schema import metadata

connection = context.config.attributes.get("connection")
if connection is None:
    raise RuntimeError("run migrations through persistence.sqla.migrate.upgrade(engine), not the alembic CLI")

context.configure(
    connection=connection,
    target_metadata=metadata,
    # Makes autogenerate emit batch operations on SQLite, which cannot ALTER most constraints in place. Hand-written
    # revisions call op.batch_alter_table themselves; its table rebuild runs inside the outer write transaction,
    # where PRAGMA foreign_keys cannot be switched off, so a rebuild of a referenced table needs its FKs planned.
    render_as_batch=connection.dialect.name == "sqlite",
)
with context.begin_transaction():
    context.run_migrations()
