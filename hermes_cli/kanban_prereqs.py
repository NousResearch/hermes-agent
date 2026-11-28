"""Card prerequisite preflight for the Kanban board.

A card declares what must exist before it may queue, in a fenced block inside
its own body::

    ```kanban-prerequisites
    secret: ~/keys/prod-service-account.json
    approval: prod-sql-apply
    policy: completion_contract == local-only
    hardware: /Volumes/Backup
    ```

The gate runs on every transition into ``ready`` (create, manual promote,
unblock, parent-completion promotion, review reopen) and again at claim time, so
a prerequisite that disappears after promotion still never spawns a worker.
A failed preflight parks the card ``blocked`` with ``block_kind='capability'``
(no worker ran, no retry budget spent) and records a comment naming every
missing prerequisite plus how to satisfy it.

Kinds:

- ``secret``: path to a key file that must exist and be readable.
- ``approval``: name recorded for THIS card by ``hermes kanban approve``.
- ``hardware``: path to a device or mount that must be present.
- ``policy``: a self-declared constraint ``<field> <op> <value>`` over the
  card's own configuration (workspace kind, completion contract, tenant, ...),
  so an intent that the card config contradicts is caught before a worker runs.

Unknown kinds, unparseable lines and unknown policy fields fail closed: a typo
in the block must not silently disarm the gate.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Fence info string. Cards are markdown, so the declarations ride in the body
# instead of a new column: every surface that shows a body (board, show,
# worker context) shows the prerequisites with it.
BLOCK_LANGUAGE = "kanban-prerequisites"
KINDS = ("secret", "approval", "policy", "hardware")

# Card configuration a ``policy:`` line may constrain, and its comparison type.
POLICY_FIELDS: dict[str, str] = {
    "workspace_kind": "text",
    "completion_contract": "text",
    "tenant": "text",
    "assignee": "text",
    "project_id": "text",
    "branch_name": "text",
    "priority": "int",
    "max_runtime_seconds": "int",
    "goal_max_turns": "int",
}

_OPS = ("==", "!=", "<=", ">=", "<", ">")
_POLICY_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(==|!=|<=|>=|<|>)\s*(.+)$")
_APPROVAL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
_FENCE_OPEN_RE = re.compile(
    rf"^(`{{3,}}|~{{3,}})[ \t]*{re.escape(BLOCK_LANGUAGE)}[ \t]*$", re.IGNORECASE,
)
_FENCE_CLOSE_RE = re.compile(r"^(`{3,}|~{3,})[ \t]*$")


# Table owned by this module rather than SCHEMA_SQL: ``kanban_db_connect`` runs
# it on every board init, and ``kanban_db.py`` (a god file under a no-growth
# ratchet) stays unchanged. Same ``IF NOT EXISTS`` idempotence either way.
APPROVALS_DDL = """
CREATE TABLE IF NOT EXISTS kanban_approvals (
    task_id    TEXT NOT NULL,
    name       TEXT NOT NULL,
    granted_by TEXT NOT NULL,
    granted_at INTEGER NOT NULL,
    note       TEXT,
    PRIMARY KEY (task_id, name)
);
"""


@dataclass(frozen=True)
class Prerequisite:
    """One parsed ``kind: value`` line."""

    kind: str
    value: str


@dataclass(frozen=True)
class PrereqFailure:
    """One unsatisfied (or unparseable) prerequisite, with the remedy in ``error``."""

    kind: str
    value: str
    error: str

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "value": self.value, "error": self.error}


# ---------------------------------------------------------------------------
# Declaration parsing
# ---------------------------------------------------------------------------

def _card_value(card: Any, name: str, default: Any = None) -> Any:
    """Read one card field from a ``Task`` (attribute) or a mapping row."""
    if isinstance(card, Mapping):
        return card.get(name, default)
    return getattr(card, name, default)


def _is_dispatch_contract_label(kind: str) -> bool:
    """The dispatch-contract preflight shares this fence; its labels are not typos.

    A lost contract module must not break prerequisite parsing: the label then reads as
    unknown, which fails closed on its own line instead of raising for the whole block.
    """
    try:
        from hermes_cli.kanban_dispatch_contract import is_contract_label
    except (ImportError, SyntaxError):  # conflict markers raise SyntaxError, not ImportError
        return False

    return is_contract_label(kind)


def _block_lines(body: Optional[str]) -> list[str]:
    """Lines inside every fenced ``kanban-prerequisites`` block, in order.

    An unterminated final block still counts: refusing to read the rest of a
    body because a fence was forgotten would disarm the gate.
    """
    lines: list[str] = []
    inside = False
    for raw in (body or "").splitlines():
        stripped = raw.strip()
        if not inside:
            if _FENCE_OPEN_RE.match(stripped):
                inside = True
            continue
        if _FENCE_CLOSE_RE.match(stripped):
            inside = False
            continue
        lines.append(raw)
    return lines


def parse_prerequisites(
    body: Optional[str],
) -> tuple[list[Prerequisite], list[PrereqFailure]]:
    """Split a body into ``(declarations, syntax failures)``; never raises."""
    declarations: list[Prerequisite] = []
    failures: list[PrereqFailure] = []
    for raw in _block_lines(body):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if text[:2] in ("- ", "* "):
            text = text[2:].strip()
        kind, sep, value = text.partition(":")
        kind = kind.strip().lower()
        value = value.strip()
        if not sep or not value:
            if sep and _is_dispatch_contract_label(kind):
                continue
            failures.append(PrereqFailure(
                "syntax", text,
                f"cannot read this line; write `<kind>: <value>` with one of "
                f"{', '.join(KINDS)}",
            ))
            continue
        if kind not in KINDS:
            if _is_dispatch_contract_label(kind):
                continue
            failures.append(PrereqFailure(
                "syntax", text,
                f"unknown prerequisite kind {kind!r}; expected one of {', '.join(KINDS)}",
            ))
            continue
        declarations.append(Prerequisite(kind=kind, value=value))
    return declarations, failures


# ---------------------------------------------------------------------------
# Checks (dispatch table: kind -> checker)
# ---------------------------------------------------------------------------

def _expand_path(value: str) -> Path:
    return Path(os.path.expanduser(value.strip()))


def _check_secret(
    conn: sqlite3.Connection, card: Any, declaration: Prerequisite,
) -> Optional[PrereqFailure]:
    path = _expand_path(declaration.value)
    if not path.is_absolute():
        return PrereqFailure(
            "secret", declaration.value,
            f"secret path must be absolute or start with ~, got {declaration.value!r}",
        )
    if not path.exists():
        return PrereqFailure(
            "secret", declaration.value,
            f"required key file is missing: {path} (place the key there, or drop "
            f"this prerequisite from the card)",
        )
    if not path.is_file():
        return PrereqFailure(
            "secret", declaration.value,
            f"required secret path is not a regular file: {path}",
        )
    try:
        if not os.access(path, os.R_OK):
            raise PermissionError(13, "Permission denied")
        with open(path, "rb") as handle:
            handle.read(1)
    except OSError as exc:
        return PrereqFailure(
            "secret", declaration.value,
            f"required key file is not readable: {path} ({exc.strerror or exc})",
        )
    return None


def _check_hardware(
    conn: sqlite3.Connection, card: Any, declaration: Prerequisite,
) -> Optional[PrereqFailure]:
    path = _expand_path(declaration.value)
    if not path.is_absolute():
        return PrereqFailure(
            "hardware", declaration.value,
            f"hardware path must be absolute or start with ~, got {declaration.value!r}",
        )
    if not path.exists():
        return PrereqFailure(
            "hardware", declaration.value,
            f"required hardware is not present: {path} (attach the device or mount "
            f"the volume, then unblock the card)",
        )
    return None


def _check_approval(
    conn: sqlite3.Connection, card: Any, declaration: Prerequisite,
) -> Optional[PrereqFailure]:
    task_id = _card_value(card, "id")
    if not task_id:
        return PrereqFailure(
            "approval", declaration.value,
            "card id is unavailable, so a per-card approval cannot be resolved",
        )
    row = conn.execute(
        "SELECT 1 FROM kanban_approvals WHERE task_id = ? AND name = ?",
        (str(task_id), declaration.value),
    ).fetchone()
    if row is not None:
        return None
    return PrereqFailure(
        "approval", declaration.value,
        f"approval {declaration.value!r} is not recorded for this card; once a human "
        f"has approved the protected action, run `hermes kanban approve {task_id} "
        f"{declaration.value} --note \"why\"` and unblock the card",
    )


def _check_policy(
    conn: sqlite3.Connection, card: Any, declaration: Prerequisite,
) -> Optional[PrereqFailure]:
    match = _POLICY_RE.match(declaration.value.strip())
    if match is None:
        return PrereqFailure(
            "policy", declaration.value,
            "cannot parse this policy; write `<card field> <op> <value>` with op one "
            f"of {', '.join(_OPS)} and field one of {', '.join(sorted(POLICY_FIELDS))}",
        )
    field, op, expected = match.group(1), match.group(2), match.group(3).strip()
    kind = POLICY_FIELDS.get(field)
    if kind is None:
        return PrereqFailure(
            "policy", declaration.value,
            f"unknown card field {field!r}; known fields: "
            f"{', '.join(sorted(POLICY_FIELDS))}",
        )
    actual = _card_value(card, field)
    if kind == "int":
        try:
            expected_int = int(expected)
        except ValueError:
            return PrereqFailure(
                "policy", declaration.value,
                f"value {expected!r} is not an integer, and {field!r} is numeric",
            )
        if actual is None:
            return PrereqFailure(
                "policy", declaration.value,
                f"policy is violated: card {field} is unset (needs {op} {expected_int})",
            )
        try:
            actual_int = int(actual)
        except (TypeError, ValueError):
            return PrereqFailure(
                "policy", declaration.value,
                f"policy is violated: card {field}={actual!r} is not an integer "
                f"(needs {op} {expected_int})",
            )
        satisfied = {
            "==": actual_int == expected_int,
            "!=": actual_int != expected_int,
            "<=": actual_int <= expected_int,
            ">=": actual_int >= expected_int,
            "<": actual_int < expected_int,
            ">": actual_int > expected_int,
        }[op]
        actual_text, expected_text = str(actual_int), str(expected_int)
    else:
        if op not in ("==", "!="):
            return PrereqFailure(
                "policy", declaration.value,
                f"operator {op!r} needs a numeric field; {field!r} is text "
                f"(use == or !=)",
            )
        actual_text = "" if actual is None else str(actual)
        expected_text = expected
        satisfied = (actual_text == expected_text) if op == "==" else (actual_text != expected_text)
    if satisfied:
        return None
    shown_actual = actual_text if actual_text else "(unset)"
    return PrereqFailure(
        "policy", declaration.value,
        f"policy is violated: card {field}={shown_actual!r} (declared {op} "
        f"{expected_text!r})",
    )


_CHECKERS = {
    "secret": _check_secret,
    "approval": _check_approval,
    "policy": _check_policy,
    "hardware": _check_hardware,
}


def evaluate_prerequisites(conn: sqlite3.Connection, card: Any) -> list[PrereqFailure]:
    """Every unsatisfied prerequisite of ``card``; ``[]`` when it declares none.

    ``card`` is a ``kanban_db.Task`` or a mapping with the same field names
    (``body`` plus the policy fields this module reads). Read-only.
    """
    declarations, failures = parse_prerequisites(_card_value(card, "body"))
    for declaration in declarations:
        failure = _CHECKERS[declaration.kind](conn, card, declaration)
        if failure is not None:
            failures.append(failure)
    return failures


def preflight_error_text(task_id: str, failures: list[PrereqFailure]) -> str:
    """Actionable, human-readable refusal naming every missing prerequisite."""
    lines = [
        f"Kanban preflight blocked card {task_id}: required prerequisites are not satisfied.",
    ]
    for failure in failures:
        lines.append(f"- [{failure.kind}] {failure.value}: {failure.error}")
    lines.append(
        "No worker was started. Satisfy each item above, then run "
        f"`hermes kanban unblock {task_id}`; the preflight re-runs on unblock."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The gate (every writer of 'ready' calls one of these)
# ---------------------------------------------------------------------------

def failures_for_task(conn: sqlite3.Connection, task_id: str) -> list[PrereqFailure]:
    """Evaluate the persisted card; ``[]`` when it declares no prerequisites."""
    from hermes_cli.kanban_db import get_task

    task = get_task(conn, task_id)
    return evaluate_prerequisites(conn, task) if task is not None else []


def _record_block(
    conn: sqlite3.Connection, task_id: str, failures: list[PrereqFailure],
    *, now: Optional[int] = None,
) -> None:
    """Append the actionable comment + typed block event. Caller owns the txn."""
    from hermes_cli.kanban_db import _append_event, _insert_comment

    now = int(time.time()) if now is None else now
    _insert_comment(conn, task_id, "preflight", preflight_error_text(task_id, failures), now)
    _append_event(conn, task_id, "blocked", {
        "kind": "capability",
        "status": "blocked",
        "reason": "prerequisite_preflight",
        "failures": [failure.as_dict() for failure in failures],
    })


def _park(
    conn: sqlite3.Connection, task_id: str, failures: list[PrereqFailure],
    *, now: Optional[int] = None,
) -> None:
    """Park the card ``blocked`` (kind ``capability``) and record why.

    ``capability`` is sticky: ``recompute_ready`` will not promote it back until
    an operator unblocks, and unblock re-runs the preflight. Caller owns the txn.
    """
    conn.execute(
        "UPDATE tasks SET status = 'blocked', block_kind = 'capability', "
        "claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, "
        "worker_started_at = NULL, last_heartbeat_at = NULL "
        "WHERE id = ? AND status IN ('ready', 'todo', 'blocked', 'scheduled', 'review')",
        (task_id,),
    )
    _record_block(conn, task_id, failures, now=now)


def gate_status(
    conn: sqlite3.Connection, task_id: str, proposed: str, *, now: Optional[int] = None,
) -> str:
    """``proposed`` when its prerequisites hold, else ``blocked`` (card parked).

    Every transition that is about to enter ``ready`` calls this instead of
    writing the status directly, so no writer can queue a card whose declared
    secret, approval, policy or hardware is missing.
    """
    if proposed != "ready":
        return proposed
    failures = failures_for_task(conn, task_id)
    if not failures:
        return proposed
    _park(conn, task_id, failures, now=now)
    return "blocked"


def gate_initial_status(
    conn: sqlite3.Connection, task_id: str, proposed: str,
) -> tuple[str, list[PrereqFailure]]:
    """Gate a just-inserted card; returns ``(status, failures)`` for the caller's events.

    The card row must already exist: the preflight reads the persisted body and
    fields, so the INSERT's values (resolved tenant, project worktree, ...) are
    exactly what gets checked. The caller records the block, keeping the
    ``created``/``blocked`` event order.
    """
    if proposed != "ready":
        return proposed, []
    failures = failures_for_task(conn, task_id)
    if not failures:
        return proposed, []
    conn.execute(
        "UPDATE tasks SET status = 'blocked', block_kind = 'capability' WHERE id = ?",
        (task_id,),
    )
    return "blocked", failures


def record_creation_block(
    conn: sqlite3.Connection, task_id: str, *, initial_status: str, actor: str,
    failures: list[PrereqFailure], now: Optional[int] = None,
) -> None:
    """Write the creation-time ``blocked`` event (and preflight comment) exactly once."""
    if failures:
        _record_block(conn, task_id, failures, now=now)
        return
    from hermes_cli.kanban_db import _append_event

    _append_event(conn, task_id, "blocked", {
        "reason": "initial_status", "status": "blocked", "actor": actor,
    })


def park_ready_card(conn: sqlite3.Connection, task_id: str, *, now: Optional[int] = None) -> bool:
    """Claim-time hard stop: park a ``ready`` card whose prerequisites fail.

    Returns True when the card was parked. A claim is the last point before a
    spawn, and every writer of ``ready`` funnels through it, so a prerequisite
    that disappeared after promotion still never reaches a worker.
    """
    row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    if row is None or row["status"] != "ready":
        return False
    failures = failures_for_task(conn, task_id)
    if not failures:
        return False
    _park(conn, task_id, failures, now=now)
    return True


def prerequisite_refusal(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """The actionable refusal text for a manual promotion, or ``None``."""
    failures = failures_for_task(conn, task_id)
    if not failures:
        return None
    return preflight_error_text(task_id, failures)


def latest_failures(conn: sqlite3.Connection, task_id: str) -> list[PrereqFailure]:
    """The failures recorded by the card's newest preflight block, or ``[]``.

    Reads the ``blocked`` event (not the comment) so a later worker block or a
    successful unblock does not inherit a stale prerequisite list.
    """
    from hermes_cli.kanban_db import _json_dict, _latest_event, _row_get

    payload = _json_dict(_row_get(_latest_event(conn, task_id, "blocked"), "payload"))
    if payload.get("reason") != "prerequisite_preflight":
        return []
    failures: list[PrereqFailure] = []
    for item in payload.get("failures") or []:
        if isinstance(item, dict) and item.get("kind"):
            failures.append(PrereqFailure(
                str(item.get("kind")), str(item.get("value") or ""), str(item.get("error") or ""),
            ))
    return failures


# ---------------------------------------------------------------------------
# Per-card approval ledger (``approval: <name>``)
# ---------------------------------------------------------------------------

def grant_approval(
    conn: sqlite3.Connection, task_id: str, name: str, *,
    actor: str, note: Optional[str] = None,
) -> bool:
    """Record (or refresh) ``name`` as approved for one card; returns True.

    Re-granting refreshes the actor/note: the newest statement wins.
    """
    from hermes_cli.kanban_db import write_txn

    task_id = (task_id or "").strip()
    name = (name or "").strip()
    actor = (actor or "").strip() or "user"
    if not task_id:
        raise ValueError("task id is required")
    if not _APPROVAL_NAME_RE.match(name):
        raise ValueError(
            "approval name must start alphanumeric and contain only letters, digits, "
            "'.', '_', ':' or '-'"
        )
    with write_txn(conn):
        conn.execute(
            "INSERT INTO kanban_approvals (task_id, name, granted_by, granted_at, note) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(task_id, name) DO UPDATE SET "
            "granted_by = excluded.granted_by, granted_at = excluded.granted_at, "
            "note = excluded.note",
            (task_id, name, actor, int(time.time()), (note or "").strip() or None),
        )
    return True


def revoke_approval(conn: sqlite3.Connection, task_id: str, name: str) -> bool:
    """Drop a recorded approval; True when one existed."""
    from hermes_cli.kanban_db import write_txn

    with write_txn(conn):
        cur = conn.execute(
            "DELETE FROM kanban_approvals WHERE task_id = ? AND name = ?",
            ((task_id or "").strip(), (name or "").strip()),
        )
        return cur.rowcount == 1


def _approvals_table_exists(conn: sqlite3.Connection) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='kanban_approvals'"
    ).fetchone() is not None


def scrub_approvals(conn: sqlite3.Connection) -> None:
    """Drop every recorded approval; a board transfer must not carry grants.

    Caller owns the transaction. A pre-feature board (no ledger table) is a no-op.
    """
    if _approvals_table_exists(conn):
        conn.execute("DELETE FROM kanban_approvals")


def list_approvals(
    conn: sqlite3.Connection, task_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Recorded approvals, newest first, optionally for one card."""
    # A delegated child reads its lineage's board through a read-only connection
    # that never runs the init pass, so a pre-feature board has no ledger table.
    if not _approvals_table_exists(conn):
        return []
    sql = "SELECT task_id, name, granted_by, granted_at, note FROM kanban_approvals"
    params: tuple[Any, ...] = ()
    if task_id:
        sql += " WHERE task_id = ?"
        params = ((task_id or "").strip(),)
    sql += " ORDER BY granted_at DESC, name ASC"
    return [
        {
            "task_id": row["task_id"],
            "name": row["name"],
            "granted_by": row["granted_by"],
            "granted_at": row["granted_at"],
            "note": row["note"],
        }
        for row in conn.execute(sql, params)
    ]


class LostDispatchContract:
    """Stand-in for a ``kanban_dispatch_contract`` module a parked stash or a conflict dropped.

    Dispatch must survive without the gate: ``hermes_cli.kanban`` imports the dispatcher at load,
    so a missing file would take out every ``hermes kanban`` command, not just the gate. The gate
    degrades to "not enforced" with one log line, so the loss is visible but not fatal. It lives
    here, beside the gate's own semantics, so the dispatcher only imports it.
    """

    _warned = False

    @classmethod
    def refuse_dispatch(cls, conn, task_id, *, board=None, dry_run=False) -> bool:
        if not cls._warned:
            cls._warned = True
            logger.warning(
                "kanban_dispatch_contract is unavailable: the dispatch contract gate is NOT "
                "enforced in this process; restore the module or run `hermes update`"
            )
        return False
