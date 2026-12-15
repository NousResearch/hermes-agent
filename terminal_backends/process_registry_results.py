"""Completion delivery and bounded, profile-local receipts for terminal processes.

Receipts are read through process_manage, never replayed as notifications or
adopted as live PIDs. Each producer writes its own file so independent one-shot
parents cannot overwrite each other's results in the running-PID checkpoint.
"""

from dataclasses import dataclass, field
import json
import logging
import re
import time
from typing import Required, TypedDict
import uuid
from hermes_dir_acl import make_user_dir

from agent.completion_notices.ownership import ProcessSink, take_process_completion
from hermes_constants import get_hermes_home
from persistence import STORE_FAILURES
from utils import atomic_json_write
from utils.text import strip_ansi

logger = logging.getLogger("terminal_backends.process_registry")

RESULT_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_RETAINED_RESULTS = 64
_RESULT_FIELDS = (
    "id", "command", "cwd", "task_id", "owner_task_id", "session_key",
    "parent_session_id", "started_at", "exit_code", "completion_reason",
    "termination_source", "notify_on_complete",
)


@dataclass(kw_only=True)
class ProcessCompletionRoute:
    # The in-memory sink is not restored. The checkpoint still remembers its
    # ownership so only the ledger can provide the outcome after restart.
    completion_owned: bool = False
    completion_sink: ProcessSink | None = field(default=None, repr=False, compare=False)


class _ProcessIdentity(TypedDict, total=False):
    id: Required[str]
    notify_on_complete: bool
    completion_owned: bool
    completion_sink: ProcessSink
    completion_output_chars: int


def new_process_id() -> str:
    return f"proc_{uuid.uuid4().hex[:12]}"


def process_identity() -> _ProcessIdentity:
    completion = take_process_completion()
    if completion is None:
        return {"id": new_process_id()}
    return {"id": completion.process_id, "notify_on_complete": True, "completion_owned": True,
            "completion_sink": completion.sink, "completion_output_chars": completion.output_chars}


def publish_completion(session, target, notification, *, redact):
    if session.completion_owned:
        if session.completion_sink is not None:
            session.completion_sink(notification)
        return
    redact(notification)
    target.put(notification)


def output_tail(session, n: int) -> str:
    """Last *n* chars of a session's output with ANSI sequences stripped. The buffer is masked as it
    fills (``ProcessSession._append_locked``), so this cut cannot split a registered secret."""
    return strip_ansi(session.output_buffer[-n:])


def _result_paths():
    """Prune by completion time, not start time (jobs can take days)."""
    directory = get_hermes_home() / "logs" / "process-results"
    cutoff = time.time() - RESULT_RETENTION_SECONDS
    retained = []
    for path in directory.glob("proc_*.json"):
        try:
            modified = path.stat().st_mtime
            if modified < cutoff:
                path.unlink(missing_ok=True)
            else:
                retained.append((modified, path))
        except FileNotFoundError:
            continue  # Another producer pruned it.
    retained.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    for _, path in retained[MAX_RETAINED_RESULTS:]:
        path.unlink(missing_ok=True)
    return [path for _, path in retained[:MAX_RETAINED_RESULTS]]


def save_completed_result(session) -> None:
    """Retain *session*'s completion receipt under this profile's logs. A hosted agent's process
    has none on this host: its command and output are the tenant's, kept in the live registry only."""
    if session.sandbox_key:
        return
    from agent.redact import redact_sensitive_text, redact_terminal_output
    from terminal_backends.process_registry import MAX_OUTPUT_CHARS

    with session._lock:
        record = {key: getattr(session, key) for key in _RESULT_FIELDS}
        record["output"] = session.output_buffer[-MAX_OUTPUT_CHARS:]
    # Live-output opt-out must not persist raw credentials in durable receipts.
    record["output"] = redact_terminal_output(record["output"], record["command"], force=True)
    record["command"] = redact_sensitive_text(record["command"], code_file=True, force=True)
    directory = get_hermes_home() / "logs" / "process-results"
    try:
        from hermes_constants import assert_named_profile_home_live
        assert_named_profile_home_live(directory)
        make_user_dir(directory, mode=0o700, parents=True, exist_ok=True)
        atomic_json_write(directory / f"{session.id}.json", record, mode=0o600)
        _result_paths()
    except OSError:
        # Preserve live delivery on disk failure, but never silently claim durability.
        logger.warning("Could not retain completed process result %s", session.id, exc_info=True)


def _owns_result(owner: str, parent: str | None) -> bool:
    if not parent:
        return False
    if owner == parent:
        return True
    from persistence_assembly import open_persistence_reader, profile_scope

    # Pure lineage read on the hot path of every retained-result load; a writable open here
    # was one more writer handle per call inside the gateway (#100896).
    with open_persistence_reader(profile_scope().profile_dir) as persistence:
        return persistence.lineage.tip(parent) == owner


def load_completed_results(prefix: str = "") -> dict:
    """Restore read-only snapshots; no process handles, watchers, or queue events."""
    from terminal_backends.process_registry import ProcessSession

    from gateway.session_context import get_session_env
    from terminal_backends.hosted_scope import hosted_scope

    owner = get_session_env("HERMES_SESSION_ID", "")
    # A hosted agent's processes leave no receipt here and it sees no local one: never read or prune them.
    if not owner or hosted_scope() is not None:
        return {}
    results = {}
    try:
        paths = _result_paths()
    except OSError:
        logger.warning("Could not read retained process results", exc_info=True)
        return results
    for path in paths:
        if not path.stem.startswith(prefix):
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if record["id"] != path.stem or not re.fullmatch(r"proc_[\w]+", record["id"]):
                continue
            if not _owns_result(owner, record.get("parent_session_id")):
                continue
            session = ProcessSession(
                **{key: record[key] for key in _RESULT_FIELDS},
                # Receipts written before processes carried a sandbox are a local activity's.
                sandbox_key=record.get("sandbox_key", ""), exited=True, output_buffer=record["output"],
            )
            session._completion_event.set()
            results[session.id] = session
        except (OSError, ValueError, KeyError, TypeError, *STORE_FAILURES):
            logger.debug("Skipping unreadable process result %s", path.name, exc_info=True)
    return results
