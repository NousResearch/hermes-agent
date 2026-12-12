"""Read-only inspection of deferred Bot Chat records and receipts."""

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.api import PassState

QUEUE = "cron/deliveries.db"

ROOT = "cron/bot_chat_pending"
EXEC = "cron/executions.db"
JOBS = "cron/jobs.json"


@dataclass(frozen=True, slots=True)
class Record:
    data: dict[str, Any] | None
    damaged: bool = False


type State = PassState[None]


def read_record(home: HomeView, key: str, *, bom: bool) -> Record:
    try:
        data = json.loads(home.read_bytes(key).decode("utf-8-sig" if bom else "utf-8"))
    except OSError, ValueError:
        return Record(None, True)
    return Record(data if isinstance(data, dict) else None, not isinstance(data, dict))


def paths(home: HomeView) -> Iterator[str]:
    if home.is_dir(ROOT):
        yield from (path for path in home.iterdir(ROOT) if path.endswith(".json"))


def queue_row(db: sqlite3.Connection, eid: str):
    result = db.execute("SELECT status,error FROM deliveries WHERE execution_id=?", (eid,)).fetchone()
    return (
        result
        or db.execute(
            "SELECT terminal_status,NULL FROM delivery_tombstones WHERE execution_id=?", (eid,)
        ).fetchone()
    )
