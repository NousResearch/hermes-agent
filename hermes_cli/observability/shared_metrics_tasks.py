"""hermes.task_reconciliation.count: task runs a dead process left open.

A SIGKILL, OOM kill or hard crash ends a process before any task it was running records
``hermes.task_run.finished``. Each runtime keeps a tiny per-process ledger under its OWN profile's
store dir while (and only while) it has open task runs: ``{pid, start_time, state: running,
open: {"<execution_surface>|<entrypoint>": n}}``. Graceful exits close their sessions (and so their
tasks) first, which empties and unlinks the ledger. The next Hermes start in that profile reports a
leftover ledger ONLY on positive proof its owner is dead (the pid is gone, or its start time no longer
matches: pid reuse), one ``event=interrupted`` row per open task, through the shared claim/settle path
(rename-claim, delete only after the rows are saved). A live owner, or one whose start time cannot be
read, keeps its ledger. ``opened``/``closed`` stay unemitted: task_run.started/finished already count them.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TASK_RECONCILIATION_MARK = TASK_RECONCILIATION_METRIC = "hermes.task_reconciliation.count"
TASK_RECONCILIATION_EVENTS = frozenset({"opened", "closed", "interrupted", "unresolved"})
LEDGER_DIRNAME = "task_ledger"
#: Bounds on one start's reporting pass: ledgers read, rows recovered from one ledger.
MAX_LEDGERS_PER_START = 32
MAX_ROWS_PER_LEDGER = 64


def ledger_dir(home: Path) -> Path:
    return Path(home) / "telemetry" / "shared_metrics" / LEDGER_DIRNAME


def purge_task_ledgers(home: Path) -> None:
    """Collection is off: no open-task ledger survives to be counted after a later opt-in."""
    import shutil

    shutil.rmtree(ledger_dir(home), ignore_errors=True)


class TaskLedger:
    """This process's open task runs in one profile home. Every method is guarded and never raises."""

    def __init__(self, home: str | Path) -> None:
        self._home = Path(home)
        self._open: dict[int, str] = {}  # Local object identities never leave memory.
        self._lock = threading.Lock()  # leaf lock: file I/O only, nothing acquired under it
        self._start_time: Any = None

    @staticmethod
    def _key(fields: dict[str, str]) -> str:
        return f"{fields.get('execution_surface', 'unknown')}|{fields.get('entrypoint', 'unknown')}"

    def opened(self, start_fields: dict[str, str]) -> None:
        self._update(id(start_fields), self._key(start_fields))

    def closed(self, start_fields: dict[str, str]) -> None:
        self._update(id(start_fields), None)

    def discard(self) -> None:
        """Consent revoked: forget this process's open tasks and drop its file."""
        with self._lock:
            self._open.clear()
            self._unlink()

    def _path(self) -> Path:
        return ledger_dir(self._home) / f"{os.getpid()}.json"

    def _unlink(self) -> None:
        try:
            self._path().unlink(missing_ok=True)
        except OSError:
            logger.debug("Task ledger not removed", exc_info=True)

    def _update(self, identity: int, key: str | None) -> None:
        try:
            with self._lock:
                # A consent purge can come from a different process. Never recreate its counts,
                # or let a pre-purge close decrement a new task on the same surface.
                if self._open and not self._path().exists():
                    self._open.clear()
                if key is not None:
                    self._open[identity] = key
                elif self._open.pop(identity, None) is None:
                    return
                if not self._open:
                    self._unlink()
                    return
                if self._start_time is None:
                    from gateway.status import get_process_start_time

                    self._start_time = get_process_start_time(os.getpid())
                path = self._path()
                path.parent.mkdir(parents=True, exist_ok=True)
                record = {"pid": os.getpid(), "start_time": self._start_time, "state": "running", "open": Counter(self._open.values())}
                tmp = path.with_name(f".{path.name}.tmp")
                tmp.write_text(json.dumps(record), encoding="utf-8")
                os.replace(tmp, path)
        except Exception:
            logger.debug("Task ledger not updated", exc_info=True)


def _interrupted_rows(record: Any) -> list[tuple[str, dict[str, str]]]:
    from .shared_metrics_contract import EXECUTION_SURFACES, TASK_ENTRYPOINTS

    rows: list[tuple[str, dict[str, str]]] = []
    opened = record.get("open") if isinstance(record, dict) else None
    for key, count in sorted(opened.items()) if isinstance(opened, dict) else ():
        surface, _, entrypoint = str(key).partition("|")
        fields = {
            "entrypoint": entrypoint if entrypoint in TASK_ENTRYPOINTS else "unknown",
            "event": "interrupted",
            "execution_surface": surface if surface in EXECUTION_SURFACES else "unknown",
        }
        n = count if isinstance(count, int) and not isinstance(count, bool) else 0
        rows.extend((TASK_RECONCILIATION_MARK, dict(fields)) for _ in range(max(0, min(n, MAX_ROWS_PER_LEDGER - len(rows)))))
    return rows


def report_dead_task_ledgers(home: Path) -> None:
    """Count the open tasks of every ledger whose owner is provably dead (caller binds ``home``)."""
    from .shared_metrics_events import emit_saved
    from .shared_metrics_process import _claim, settle_claim

    try:
        directory = ledger_dir(home)
        if not directory.is_dir():
            return
        own = f"{os.getpid()}.json"
        candidates = [
            p for p in sorted(directory.iterdir())
            if not p.name.startswith(".") and ".json" in p.name and p.name != own
        ][:MAX_LEDGERS_PER_START]
        for path in candidates:
            claimed = _claim(path)  # None while its owner (or a live claimer) is alive
            if claimed is None:
                continue
            try:
                record = json.loads(claimed.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                record = None
            rows = _interrupted_rows(record)
            original = path if not path.name.endswith(".reporting") else path.with_name(path.name.split(".json")[0] + ".json")
            settle_claim(claimed, original, emit_saved(rows) == len(rows))
    except Exception:
        logger.debug("Dead task ledgers not reported", exc_info=True)
