"""Narrow read-only Kanban feed for the separately hosted HomeLab portal."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request

from hermes_cli import kanban_db

MAX_TASKS = 500
MAX_RELATIONS_PER_TASK = 12
MAX_RELATION_QUERY_BATCHES = 64
MAX_TITLE_CHARS = 160
MAX_PROJECT_ID_CHARS = 128
MAX_EVIDENCE_CHECKS = 20
MAX_EVIDENCE_PAYLOAD_BYTES = 64 * 1024
MAX_PR_URL_CHARS = 512
MAX_TASK_ID_CHARS = 128
_FEED_SCHEMA_VERSION = 1
_PR_URL = re.compile(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/pull/[1-9][0-9]*\Z")
_SHA = re.compile(r"[0-9a-fA-F]{40}\Z")
_TASK_ID = re.compile(r"[A-Za-z0-9_.:-]{1,128}\Z")
_EVIDENCE_CLASSES = frozenset({"success", "pending", "failure", "stale", "infra", "auth", "missing", "unverifiable_app"})
_CHECK_CLASSES = frozenset({"success", "pending", "failure", "stale", "infra", "missing", "unverifiable_app"})


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open an existing initialized database read-only, without creating WAL sidecars.

    Live WAL databases are accepted only while both existing sidecars are present;
    otherwise the reader fails closed rather than allowing SQLite to create them.
    SQLite may update transient lock/read-mark bytes in the existing ``-shm`` file
    while opening a read-only WAL connection; the database and WAL remain unchanged.
    """
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError("Kanban database is unavailable")
    try:
        with path.open("rb") as stream:
            stream.seek(18)
            journal_header = stream.read(2)
    except OSError as exc:
        raise PermissionError("Kanban database cannot be inspected safely") from exc
    if journal_header == b"\x02\x02" and not (
        Path(f"{path}-wal").is_file() and Path(f"{path}-shm").is_file()
    ):
        raise PermissionError("WAL sidecars are missing; refusing a potentially mutating read-only open")
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    if conn.execute("PRAGMA query_only").fetchone()[0] != 1:
        conn.close()
        raise PermissionError("SQLite query-only mode could not be enabled")
    return conn


def _batches(items: list[str], conn: sqlite3.Connection) -> Iterator[list[str]]:
    try:
        variables = int(conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
    except (AttributeError, sqlite3.Error):
        variables = 900
    if variables < 5:
        raise sqlite3.OperationalError("SQLite variable limit is too low for bounded graph queries")
    size = min(400, (variables - 1) // 4)
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _safe_text(value: Any, limit: int) -> str:
    text = str(value or "")
    text = "".join(ch for ch in text if ch >= " " and ch != "\x7f").strip()
    return text[:limit]


def _valid_pr_url(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > MAX_PR_URL_CHARS or not _PR_URL.fullmatch(value):
        return None
    parts = urlsplit(value)
    if parts.scheme != "https" or parts.netloc != "github.com" or parts.query or parts.fragment:
        return None
    return value


def _safe_evidence(payload: Any, created_at: Any) -> dict | None:
    if not isinstance(payload, str) or len(payload.encode("utf-8", errors="replace")) > MAX_EVIDENCE_PAYLOAD_BYTES:
        return None
    try:
        receipt = json.loads(payload)
    except (TypeError, ValueError):
        return None
    if not isinstance(receipt, dict):
        return None
    pr_url = _valid_pr_url(receipt.get("pr_url"))
    head_sha = receipt.get("head_sha")
    if not pr_url and not (isinstance(head_sha, str) and _SHA.fullmatch(head_sha)):
        return None
    classification = receipt.get("classification")
    classification = (
        classification if isinstance(classification, str) and classification in _EVIDENCE_CLASSES else "unknown"
    )
    checks: list[dict[str, str]] = []
    raw_checks = receipt.get("checks")
    if isinstance(raw_checks, list):
        for check in raw_checks[:MAX_EVIDENCE_CHECKS]:
            if not isinstance(check, dict):
                continue
            check_class = check.get("classification")
            checks.append({
                "name": _safe_text(check.get("name"), 80),
                "classification": (
                    check_class if isinstance(check_class, str) and check_class in _CHECK_CLASSES else "unknown"
                ),
            })
    try:
        observed_at = int(created_at)
    except (TypeError, ValueError, OverflowError):
        observed_at = None
    return {
        "state": classification,
        "pr_url": pr_url,
        "head_sha": head_sha.lower() if isinstance(head_sha, str) and _SHA.fullmatch(head_sha) else None,
        "observed_at": observed_at,
        "source": "recorded Kanban PR acceptance",
        "checks": checks,
    }


def build_snapshot(conn: sqlite3.Connection, *, generated_at: int | None = None) -> dict[str, Any]:
    """Build a bounded, explicit-field snapshot from the active board connection."""
    rows = conn.execute(
        "SELECT id, title, status, priority, created_at, completed_at, project_id "
        "FROM tasks WHERE status != 'archived' ORDER BY created_at DESC, id DESC LIMIT ?",
        (MAX_TASKS + 1,),
    ).fetchall()
    valid_rows = [row for row in rows if isinstance(row["id"], str) and _TASK_ID.fullmatch(row["id"])]
    truncated = len(rows) > MAX_TASKS or len(valid_rows) != len(rows)
    rows = valid_rows[:MAX_TASKS]
    if len(valid_rows) > MAX_TASKS:
        truncated = True
    task_ids = [row["id"] for row in rows]
    tasks = {
        task_id: {
            "id": task_id,
            "title": _safe_text(row["title"], MAX_TITLE_CHARS),
            "status": _safe_text(row["status"], 32),
            "priority": _safe_priority(row["priority"]),
            "created_at": _safe_timestamp(row["created_at"]),
            "completed_at": _safe_timestamp(row["completed_at"]),
            "project_id": _safe_optional_text(row["project_id"], MAX_PROJECT_ID_CHARS),
            "parents": [],
            "children": [],
            "evidence": None,
        }
        for row in rows
        for task_id in [str(row["id"])]
    }

    relation_values: dict[tuple[str, str], set[str]] = {}
    batches = list(_batches(task_ids, conn))
    if len(batches) * len(batches) > MAX_RELATION_QUERY_BATCHES:
        raise sqlite3.OperationalError("SQLite relation batch limit exceeded")
    for owners in batches:
        owner_placeholders = ",".join("?" for _ in owners)
        for related in batches:
            related_placeholders = ",".join("?" for _ in related)
            rows = conn.execute(
                "WITH candidates AS ("
                " SELECT DISTINCT l.child_id AS owner_id, l.parent_id AS related_id, 'parents' AS direction "
                f" FROM task_links l WHERE l.child_id IN ({owner_placeholders}) AND l.parent_id IN ({related_placeholders})"
                " UNION ALL "
                " SELECT DISTINCT l.parent_id AS owner_id, l.child_id AS related_id, 'children' AS direction "
                f" FROM task_links l WHERE l.parent_id IN ({owner_placeholders}) AND l.child_id IN ({related_placeholders})"
                "), ranked AS ("
                " SELECT owner_id, related_id, direction, "
                " ROW_NUMBER() OVER (PARTITION BY owner_id, direction ORDER BY related_id) AS rank FROM candidates"
                ") SELECT owner_id, related_id, direction FROM ranked "
                "WHERE rank <= ? ORDER BY owner_id, direction, related_id",
                (*owners, *related, *owners, *related, MAX_RELATIONS_PER_TASK + 1),
            ).fetchall()
            for row in rows:
                key = (str(row["owner_id"]), str(row["direction"]))
                relation_values.setdefault(key, set()).add(str(row["related_id"]))

    for (task_id, direction), related_ids in relation_values.items():
        ordered = sorted(related_ids)
        if len(ordered) > MAX_RELATIONS_PER_TASK:
            truncated = True
        tasks[task_id][direction] = ordered[:MAX_RELATIONS_PER_TASK]

    for batch in batches:
        placeholders = ",".join("?" for _ in batch)
        rows = conn.execute(
            "SELECT task_id, payload, created_at FROM ("
            " SELECT task_id, CASE WHEN length(CAST(payload AS BLOB)) <= ? THEN payload ELSE NULL END AS payload, created_at, "
            " ROW_NUMBER() OVER (PARTITION BY task_id ORDER BY id DESC) AS rank "
            f" FROM task_events WHERE kind='pr_acceptance' AND task_id IN ({placeholders})"
            ") WHERE rank = 1",
            (MAX_EVIDENCE_PAYLOAD_BYTES, *batch),
        ).fetchall()
        for row in rows:
            task_id = str(row["task_id"])
            if task_id in tasks:
                tasks[task_id]["evidence"] = _safe_evidence(row["payload"], row["created_at"])

    try:
        stamp = int(time.time()) if generated_at is None else int(generated_at)
        generated_at_iso = datetime.fromtimestamp(stamp, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError) as exc:
        raise ValueError("generated_at is outside the supported timestamp range") from exc
    return {
        "schema_version": _FEED_SCHEMA_VERSION,
        "generated_at": stamp,
        "generated_at_iso": generated_at_iso,
        "truncated": truncated,
        "tasks": list(tasks.values()),
    }


def _safe_priority(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0


def _safe_timestamp(value: Any) -> int | None:
    try:
        stamp = int(value) if value is not None else None
        if stamp is not None:
            datetime.fromtimestamp(stamp, tz=timezone.utc)
        return stamp
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def _safe_optional_text(value: Any, limit: int) -> str | None:
    return _safe_text(value, limit) or None if value is not None else None


def read_snapshot() -> dict[str, Any]:
    """Open only the active existing board read-only; never initialize or migrate it."""
    board = kanban_db.get_current_board()
    path = kanban_db.kanban_db_path(board=board)
    with closing(connect_readonly(path)) as conn:
        return build_snapshot(conn)


router = APIRouter()


@router.get("/api/kanban-portal/feed")
def get_kanban_portal_feed(request: Request):
    """The external portal's sole feed, restricted to its fixed internal-network peer."""
    configured_ip = os.environ.get("KANBAN_PORTAL_READER_IP", "").strip()
    client = request.client
    if not configured_ip or client is None:
        raise HTTPException(status_code=503, detail="Portal reader network is not configured")
    try:
        allowed = ipaddress.ip_address(configured_ip)
        peer = ipaddress.ip_address(client.host)
    except ValueError:
        raise HTTPException(status_code=503, detail="Portal reader network is misconfigured") from None
    private_reader_networks = (
        ipaddress.ip_network("10.0.0.0/8"),
        ipaddress.ip_network("172.16.0.0/12"),
        ipaddress.ip_network("192.168.0.0/16"),
    )
    if not isinstance(allowed, ipaddress.IPv4Address) or not any(
        allowed in network for network in private_reader_networks
    ):
        raise HTTPException(status_code=503, detail="Portal reader network must use a private IPv4 address")
    if peer != allowed:
        raise HTTPException(status_code=403, detail="Forbidden")
    try:
        return read_snapshot()
    except (FileNotFoundError, PermissionError, sqlite3.Error, OSError) as exc:
        # No DB path or filesystem detail is returned to the caller.
        raise HTTPException(status_code=503, detail=f"Kanban feed unavailable ({type(exc).__name__})") from None
