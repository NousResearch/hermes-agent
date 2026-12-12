"""New ledgers declare the wider CHECK directly; existing ledgers rebuild separately."""

import sqlite3

from hermes_upgrade.passes.executions_open_memory import State

from . import since_0_21_1 as handoff
from . import since_0_21_6 as progress

ROUTINE = progress.ROUTINE
SINCE = "0.22.6"

# Copied from hermes-agent v0.22.6 cron/executions.py:40-40; changes: reuse otherwise unchanged SQL.
DDL = handoff.DDL.replace("'unknown')", "'unknown','cancelled','missed')", 1)


# Copied from hermes-agent v0.22.6 cron/executions.py:65-82; changes: staged connection.
def base(db: sqlite3.Connection, state: State) -> None:
    db.execute(DDL)


PENDING = progress.PENDING
PHASES = progress.PHASES | {"base": base}
