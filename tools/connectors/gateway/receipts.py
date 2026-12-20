"""Profile-local replay guard and 5-state classification for guarded external connector mutations."""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Sequence

from hermes_constants import get_hermes_home
from tools.connectors.gateway.errors import ToolGatewayError
from tools.skill_usage import skill_file_lock
from utils import atomic_json_write

_LIMIT = 1024

_GUARDED_MUTATIONS: dict[str, frozenset[str]] = {
    "gmail": frozenset({"GMAIL_SEND_EMAIL", "SEND_EMAIL"}),
    "slack": frozenset({"SLACK_POST_MESSAGE", "POST_MESSAGE", "SEND_MESSAGE"}),
    "discord": frozenset({"DISCORD_SEND_MESSAGE", "SEND_MESSAGE", "POST_MESSAGE"}),
    "github": frozenset({
        "GITHUB_CREATE_ISSUE", "CREATE_ISSUE",
        "GITHUB_CREATE_PULL_REQUEST", "CREATE_PULL_REQUEST",
        "GITHUB_CREATE_ISSUE_COMMENT", "CREATE_ISSUE_COMMENT",
        "GITHUB_MERGE_PULL_REQUEST", "MERGE_PULL_REQUEST",
    }),
    "linear": frozenset({
        "LINEAR_CREATE_ISSUE", "CREATE_ISSUE",
        "LINEAR_CREATE_COMMENT", "CREATE_COMMENT",
        "LINEAR_DELETE_ISSUE", "DELETE_ISSUE",
    }),
    "calendar": frozenset({
        "CALENDAR_CREATE_EVENT", "CREATE_EVENT",
        "CALENDAR_DELETE_EVENT", "DELETE_EVENT",
    }),
}

_CONNECTOR_LABELS: dict[str, str] = {
    "gmail": "Gmail",
    "slack": "Slack",
    "discord": "Discord",
    "github": "GitHub",
    "linear": "Linear",
    "calendar": "Calendar",
}

_NON_DISPATCH_ERROR_CODES = frozenset({"TOOL_NOT_FOUND", "NOT_DISPATCHED", "CONNECTION_REQUIRED", "TOOL_NOT_ALLOWED"})


def is_guarded_mutation(connector: str, tool: str) -> bool:
    """Return True when *(connector, tool)* performs an external mutation guarded by replay receipts."""
    slug = (connector or "").strip().lower()
    action = (tool or "").strip().upper()
    if action in _GUARDED_MUTATIONS.get(slug, ()):
        return True
    # Unknown actions have no trustworthy read-only declaration. Guard them
    # unless the operation name matches a conventional read verb.
    verb = action.removeprefix(slug.upper() + "_").split("_", 1)[0]
    return verb not in {"GET", "LIST", "SEARCH", "FIND", "FETCH", "READ", "DESCRIBE", "LOOKUP"}


def preview(planned):
    """Describe effects without evaluating file inputs or starting transport."""
    return [{"position": p.position, "connector": p.connector, "tool": p.tool,
             "guarded": is_guarded_mutation(p.connector, p.tool)} for p in planned]


def connector_label(connector: str) -> str:
    """Return a clean display label for a connector receipt target."""
    norm = (connector or "").strip().lower()
    return _CONNECTOR_LABELS.get(norm, norm.capitalize() or "Connector")


def _normalize_connector(connector: str) -> str:
    norm = re.sub(r"[^a-z0-9_-]+", "_", (connector or "gmail").strip().lower()).strip("_")
    return norm or "gmail"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read(path: Path) -> dict:
    try:
        records = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(records, dict):
        raise ValueError("Unreadable connector receipts")
    return records


def _path(connector: str = "gmail") -> Path:
    return get_hermes_home() / "connector-receipts" / f"{_normalize_connector(connector)}.json"


class _Reservation(tuple):
    """3-tuple ``(primary_path, all_ids, started)`` preserving legacy unpacking plus per-connector metadata."""

    token: str
    paths_by_connector: dict[str, Path]
    by_connector: dict[str, dict[int, str]]

    def __new__(
        cls,
        primary_path: Path,
        all_ids: dict[int, str],
        started: float,
        *,
        token: str,
        paths_by_connector: dict[str, Path],
        by_connector: dict[str, dict[int, str]],
    ) -> _Reservation:
        inst = super().__new__(cls, (primary_path, all_ids, started))
        inst.token = token
        inst.paths_by_connector = paths_by_connector
        inst.by_connector = by_connector
        return inst


def verification_hint(connectors: Sequence[str] | set[str]) -> str:
    """Return operator verification advice appropriate to reserved guarded connectors."""
    norms = {_normalize_connector(c) for c in connectors if c}
    if not norms or norms == {"gmail"}:
        return "Gmail Sent"
    return ", ".join(connector_label(c) for c in sorted(norms))


def reserve(call, planned):
    """Reserve guarded external mutations per connector before dispatch."""
    if not call or not call.turn_id or not call.tool_call_id:
        return None
    by_connector: dict[str, dict[int, str]] = {}
    fingerprints: dict[str, str] = {}
    for p in planned:
        if not is_guarded_mutation(p.connector, p.tool):
            continue
        conn = _normalize_connector(p.connector)
        key = _digest([call.turn_id, call.tool_call_id, p.position])
        by_connector.setdefault(conn, {})[p.position] = key
        fingerprints[key] = _digest([p.tool, p.arguments])
    if not by_connector:
        return None
    all_ids = {pos: key for cmap in by_connector.values() for pos, key in cmap.items()}
    now = time.time()
    paths_by_connector: dict[str, Path] = {}
    token = uuid.uuid4().hex
    batch = _digest([call.turn_id, call.tool_call_id])
    written: list[tuple[Path, list[str]]] = []
    try:
        for conn, cmap in by_connector.items():
            path = _path(conn)
            paths_by_connector[conn] = path
            label = "Gmail" if conn == "gmail" else connector_label(conn)
            target = "Gmail Sent" if conn == "gmail" else label
            with skill_file_lock(path.with_suffix(".lock")):
                records = _read(path)
                _discard_unstarted(records, now)
                for key in cmap.values():
                    if key in records:
                        if len(planned) > 1 or records[key]["fingerprint"] != fingerprints[key]:
                            raise ToolGatewayError(
                                f"Prior send recorded. Batch blocked. Verify each operation in {label}.",
                                code="OUTCOME_UNKNOWN",
                            )
                        if records[key]["state"] == "confirmed":
                            raise ToolGatewayError(
                                f"This {label} mutation already succeeded. Do not send again."
                                if conn != "gmail"
                                else "This Gmail send already succeeded. Do not send again.",
                                code="ALREADY_SENT",
                            )
                        raise ToolGatewayError(f"Check {target} before taking further action.", code="OUTCOME_UNKNOWN")
                records = {k: v for k, v in records.items() if v["state"] != "confirmed" or now - v["at"] < 7 * 86400}
                if len(records) + len(cmap) > _LIMIT:
                    raise ToolGatewayError(f"Review outstanding {label} receipts before sending.", code="RECEIPT_LIMIT")
                for position, key in cmap.items():
                    records[key] = {"at": now, "state": "unknown", "phase": "reserved", "token": token,
                                    "batch": batch, "position": position, "fingerprint": fingerprints[key]}
                written.append((path, list(cmap.values())))
                atomic_json_write(path, records, mode=0o600, fsync_dir=True)
    except BaseException:
        # Roll back newly written unknown reservations only if an earlier connector in the same reserve() failed validation.
        for prev_path, added_keys in written:
            with skill_file_lock(prev_path.with_suffix(".lock")):
                cur = _read(prev_path)
                for key in added_keys:
                    if cur.get(key, {}).get("token") == token:
                        cur.pop(key, None)
                atomic_json_write(prev_path, cur, mode=0o600, fsync_dir=True)
        raise
    primary_path = paths_by_connector.get("gmail") or next(iter(paths_by_connector.values()))
    return _Reservation(
        primary_path,
        all_ids,
        now,
        token=token,
        paths_by_connector=paths_by_connector,
        by_connector=by_connector,
    )


def mark_dispatch(reservation, positions):
    """Fence stale writers before transport. Unknown legacy records are never reclaimable."""
    if not reservation:
        return
    for conn, cmap in reservation.by_connector.items():
        keys = [cmap[pos] for pos in positions if pos in cmap]
        if not keys:
            continue
        path = reservation.paths_by_connector[conn]
        with skill_file_lock(path.with_suffix(".lock")):
            records = _read(path)
            changed = False
            for key in keys:
                row = records.get(key, {})
                if row.get("token") != reservation.token or row.get("state") != "unknown":
                    raise ToolGatewayError("Reservation changed before dispatch.", code="OUTCOME_UNKNOWN")
                if row.get("phase") == "reserved":
                    row.update(phase="dispatching", dispatched_at=time.time())
                    changed = True
            if changed:
                atomic_json_write(path, records, mode=0o600, fsync_dir=True)


def _discard_unstarted(records: dict, now: float) -> int:
    """Only reclaim fenced reservations before transport, never uncertain attempts."""
    stale = [key for key, row in records.items() if row.get("state") == "unknown"
             and row.get("phase") == "reserved" and row.get("token") and row["at"] <= now - 120]
    for key in stale:
        del records[key]
    return len(stale)


def release_unstarted(connector: str) -> int:
    """Release only pre-transport records. Delayed writers must still match their token."""
    path = _path(connector)
    with skill_file_lock(path.with_suffix(".lock")):
        records = _read(path)
        count = _discard_unstarted(records, time.time())
        if count:
            atomic_json_write(path, records, mode=0o600, fsync_dir=True)
        return count


def pending(connector: str) -> list[dict]:
    """Return only operator-safe identity, timing and phase fields."""
    return [dict(id=key, connector=connector, at=row["at"], phase=row.get("phase", "unknown"),
                 batch=row.get("batch"), position=row.get("position"))
            for key, row in _read(_path(connector)).items() if row["state"] == "unknown"]


def settle(reservation, planned, results):
    if not reservation:
        return
    if hasattr(reservation, "paths_by_connector") and hasattr(reservation, "by_connector"):
        _primary, _all_ids, started = reservation
        paths_by_connector = reservation.paths_by_connector
        by_connector = reservation.by_connector
    else:
        path, ids, started = reservation
        first_conn = next((_normalize_connector(p.connector) for p in planned if p.position in ids), "gmail")
        paths_by_connector = {first_conn: path}
        by_connector = {first_conn: ids}
    plan_by_pos = {p.position: (p, r) for p, r in zip(planned, results)}
    for conn, cmap in by_connector.items():
        if not plan_by_pos.keys() & cmap.keys():
            continue
        path = paths_by_connector[conn]
        hint = "Gmail Sent" if conn == "gmail" else connector_label(conn)
        with skill_file_lock(path.with_suffix(".lock")):
            records = _read(path)
            changed = False
            for pos, key in cmap.items():
                pair = plan_by_pos.get(pos)
                if pair is None:
                    continue
                _plan, result = pair
                row = records.get(key, {})
                if (row.get("state") == "confirmed" and row.get("token") == getattr(reservation, "token", None)
                        and result.get("error") is None):
                    continue
                if row.get("at") != started or row.get("token") != getattr(reservation, "token", None):
                    raise ToolGatewayError(f"Receipt changed during dispatch. Verify {hint}.", code="OUTCOME_UNKNOWN")
                error = result.get("error")
                if error is None:
                    records[key].update(at=time.time(), state="confirmed", phase="confirmed")
                    changed = True
                elif error.get("code") in _NON_DISPATCH_ERROR_CODES:
                    records.pop(key, None)
                    changed = True
            if changed:
                atomic_json_write(path, records, mode=0o600, fsync_dir=True)
