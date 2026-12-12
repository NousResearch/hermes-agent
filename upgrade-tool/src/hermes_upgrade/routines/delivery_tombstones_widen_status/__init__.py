"""Widen the tombstone disposition CHECK."""

import sqlite3

from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.deliveries_open_memory import State, attempted, narrow, widen
from hermes_upgrade.passes.executions_open_memory import FK_REBUILD


# Original: identify this table independently of deliveries.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return "delivery_tombstones" not in attempted(state) and narrow(db, "delivery_tombstones")


# Copied from hermes-agent v2026.9.21 cron/delivery_queue.py:92-105; changes: one slot per table.
def run(db: sqlite3.Connection, state: State) -> None:
    if pending(db, state):
        widen(db, "delivery_tombstones")
        attempted(state).add("delivery_tombstones")


VARIANTS = (Variant("delivery-tombstones-widen-status", "0.21.4", pending, run, deviations=(FK_REBUILD,)),)
