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

One ledger is applied exactly once: its counted totals (``amount=n``, never one row per task) and a
once-only claim keyed by the ledger's identity commit in ONE non-deferred store transaction, before the
file is deleted. A busy store raises and hands the ledger back intact; a replay of an applied ledger
finds the claim and only deletes the file. Every profile runtime triggers its own scan once per process.
"""

from __future__ import annotations

import hashlib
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
#: Bounds on one reporting pass: dead ledgers applied, and directory entries inspected. Live owners'
#: files never consume the applied budget, and the inspected window rotates so they cannot starve it.
MAX_LEDGERS_PER_START = 32
MAX_FILES_INSPECTED_PER_START = 512
#: A ledger's per-key count is bounded only against a corrupt file (a real process never has this many).
MAX_OPEN_PER_KEY = 1 << 31
#: Once-only claims (telemetry_state keys) for applied ledgers; pruned after the local history.
APPLIED_STATE_PREFIX = "task_ledger_applied:"

_SCANNED_HOMES: set[str] = set()
_SCANNED_LOCK = threading.Lock()
#: One reporting pass at a time per process: a runtime's background pass and a process-start pass
#: never race on the same claims (the second sees the first's settled result).
_PASS_LOCK = threading.Lock()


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


def interrupted_counts(record: Any) -> list[tuple[dict[str, str], int]]:
    """``(dimensions, open task count)`` per surface/entrypoint a dead ledger left open: totals, never
    one row per task, so a large ledger loses nothing."""
    from ..shared_metrics_contract import EXECUTION_SURFACES, TASK_ENTRYPOINTS

    totals: Counter[tuple[str, str]] = Counter()
    opened = record.get("open") if isinstance(record, dict) else None
    for key, count in opened.items() if isinstance(opened, dict) else ():
        surface, _, entrypoint = str(key).partition("|")
        n = count if isinstance(count, int) and not isinstance(count, bool) else 0
        if n > 0:
            dims = (
                surface if surface in EXECUTION_SURFACES else "unknown",
                entrypoint if entrypoint in TASK_ENTRYPOINTS else "unknown",
            )
            totals[dims] = min(MAX_OPEN_PER_KEY, totals[dims] + n)
    return [
        ({"entrypoint": entrypoint, "event": "interrupted", "execution_surface": surface}, n)
        for (surface, entrypoint), n in sorted(totals.items())
    ]


def ledger_identity(name: str, record: Any) -> str:
    """Stable once-only key for one ledger: its pid file name plus the owner's start time and counts
    (a reused pid writes a different start time, so its own ledger is a different identity)."""
    base = name.split(".json")[0]
    payload = json.dumps(
        {"name": base, "start_time": record.get("start_time"), "open": record.get("open")}
        if isinstance(record, dict) else {"name": base}, sort_keys=True, default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def apply_ledger_in_store(
    store: Any, resource: dict[str, str], identity: str, counts: list[tuple[dict[str, str], int]],
) -> bool:
    """Record ``counts`` and the ledger's once-only claim in ONE non-deferred write transaction.

    True when the ledger is settled (applied now, or already applied by an earlier pass). A busy or
    failing store raises, so nothing commits and the caller keeps the ledger for the next pass."""
    from datetime import UTC, datetime, timedelta

    for dimensions, _ in counts:
        store._validate_counter(TASK_RECONCILIATION_METRIC, dimensions, resource)
    now = datetime.now(UTC)
    cutoff = (now - timedelta(days=30)).date().isoformat()
    with store._write() as connection:
        connection.execute(
            "DELETE FROM telemetry_state WHERE key > ? AND key < ? AND value < ?",
            (APPLIED_STATE_PREFIX, f"{APPLIED_STATE_PREFIX}\uffff", cutoff),
        )
        inserted = connection.execute(
            "INSERT INTO telemetry_state(key, value) VALUES (?, ?) ON CONFLICT(key) DO NOTHING",
            (f"{APPLIED_STATE_PREFIX}{identity}", now.date().isoformat()),
        ).rowcount
        if not inserted:
            return True
        if counts:
            store._install_id(connection)
        for dimensions, n in counts:
            store._record_counter_in_transaction(
                connection, TASK_RECONCILIATION_METRIC, dimensions, resource, now.date().isoformat(), n,
            )
    return True


def _scan_window(directory: Path) -> list[Path]:
    """Every other process's ledger, rotated past the last pass's window and capped, so files of
    long-lived owners at the front of the listing cannot keep dead ledgers after them unread."""
    own = f"{os.getpid()}.json"
    names = sorted(
        p for p in directory.iterdir()
        if not p.name.startswith(".") and ".json" in p.name and p.name != own
    )
    if len(names) <= MAX_FILES_INSPECTED_PER_START:
        return names
    # A profile normally scans once per process, so an in-memory cursor never advances
    # across starts. Persist only an offset inside the directory purged on opt-out.
    cursor = directory / ".scan-offset"
    try:
        start = int(cursor.read_text(encoding="ascii")) % len(names)
    except (OSError, ValueError):
        start = 0
    window = (names[start:] + names[:start])[:MAX_FILES_INSPECTED_PER_START]
    try:
        cursor.write_text(str(start + len(window)), encoding="ascii")
    except OSError:
        logger.debug("Could not advance task ledger scan", exc_info=True)
    return window


def report_dead_task_ledgers(home: Path) -> None:
    """Count the open tasks of every ledger whose owner is provably dead (caller binds ``home``)."""
    from ..relay_shared_metrics import record_task_reconciliation_saved
    from ..shared_metrics_process import _claim, settle_claim

    try:
        with _PASS_LOCK:
            _report_pass(home, record_task_reconciliation_saved, _claim, settle_claim)
    except Exception:
        logger.debug("Dead task ledgers not reported", exc_info=True)


def _report_pass(home: Path, record_saved: Any, claim: Any, settle: Any) -> None:
    directory = ledger_dir(home)
    if not directory.is_dir():
        return
    applied = 0
    for path in _scan_window(directory):
        if applied >= MAX_LEDGERS_PER_START:
            break
        try:
            claimed = claim(path)  # None while its owner (or a live claimer) is alive
        except Exception:  # one unreadable owner never stops the rest of the pass
            logger.debug("Task ledger owner not checked", exc_info=True)
            continue
        if claimed is None:
            continue
        applied += 1
        try:
            record = json.loads(claimed.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            record = None
        original = path if not path.name.endswith(".reporting") else path.with_name(path.name.split(".json")[0] + ".json")
        saved = record_saved(ledger_identity(original.name, record), interrupted_counts(record))
        settle(claimed, original, saved)


def report_dead_task_ledgers_once(home: str | Path) -> None:
    """Scan ``home``'s ledgers once per process, under ``home``'s own profile binding (a thread or a
    secondary multiplexed profile does not inherit it). Never raises."""
    try:
        key = str(Path(home))
        with _SCANNED_LOCK:
            if key in _SCANNED_HOMES:
                return
            _SCANNED_HOMES.add(key)
        from agent.runtime_scope import bind_profile_scope

        with bind_profile_scope(home, hydrate_secrets=False):
            report_dead_task_ledgers(Path(home))
    except Exception:
        logger.debug("Dead task ledgers not scanned", exc_info=True)


def start_ledger_recovery(home: str | Path) -> None:
    """Off-thread ``report_dead_task_ledgers_once``: a runtime's construction never waits on it."""
    if str(Path(home)) in _SCANNED_HOMES:
        return
    from agent.memory_provider import spawn_context_thread

    spawn_context_thread(report_dead_task_ledgers_once, args=(home,), name="hermes-task-ledger-recovery").start()


def _reset_for_tests() -> None:
    with _SCANNED_LOCK:
        _SCANNED_HOMES.clear()
