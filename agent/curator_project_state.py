"""Bounded, dated project snapshots outside the skill library."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Iterable

from agent.curator_evaluation import json_object
from agent.curator_receipt import revision_directory
from agent.redact import redact_derived_text
from hermes_constants import mkdir_under_hermes_home
from tools.skill_usage import STATE_ARCHIVED, _parse_iso_timestamp, skill_file_lock
from utils import atomic_json_write

_RETENTION = timedelta(days=30)
_MAX_SNAPSHOTS = 128
_FILE_LIMIT = 64_000
_EVIDENCE_LIMIT = 240_000
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_METRIC = re.compile(
    r"(score|accuracy|pass rate|benchmark result)\s*(?:[:=]|\bis\b|\bwas\b)\s*"
    r"(-?[0-9]{1,8}(?:\.[0-9]{1,8})?(?:%|/[1-9][0-9]{0,7})?)\.?",
    re.IGNORECASE,
)
_INCUMBENT = re.compile(r"incumbent\s*[:=]\s*([a-z0-9][a-z0-9_-]*(?:\.[a-z0-9_-]+)*)\.?", re.IGNORECASE)
_STATUS = re.compile(
    r"(?:status\s*[:=]\s*|work\s+(?:(?:is|has)\s+)?)"
    r"(active|paused|stopped|blocked|complete|completed)\.?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProjectSnapshot:
    skill: str
    field: str
    value: str
    source: str
    as_of: str
    expires_at: str


def snapshot_path() -> Path:
    return revision_directory() / "project-state.json"


def _snapshot_lock_path(path: Path) -> Path | None:
    lock = path.with_suffix(".lock")
    return None if path.parent.is_symlink() or path.is_symlink() or lock.is_symlink() else lock


def _parse_snapshot(line: str) -> tuple[str, str] | None:
    if match := _METRIC.fullmatch(line):
        return match[1].lower().replace(" ", "_"), match[2]
    if (match := _INCUMBENT.fullmatch(line)) and len(match[1]) <= 48:
        return "incumbent", match[1]
    if match := _STATUS.fullmatch(line):
        return "status", match[1].lower()
    return None


def _tool_output(text: str) -> str:
    result = json_object(text, _EVIDENCE_LIMIT)
    code = result.get("exit_code")
    success = result.get("success")
    accepted = (type(code) is int and code == 0) if "exit_code" in result else success is True
    if result.get("error") or success is False or not accepted:
        return ""
    output = result.get("output")
    return output if isinstance(output, str) else ""


def _latest_source(line: str, evidence: Iterable[tuple[object, str]]) -> str | None:
    source = None
    has_user = False
    for role, text in evidence:
        if role == "user":
            has_user = True
            source = "user" if len(text) <= _EVIDENCE_LIMIT and any(part.strip() == line for part in text.splitlines()) else None
        elif role == "tool" and has_user and source is None:
            if any(part.strip() == line for part in _tool_output(text).splitlines()):
                source = "tool"
    return source


def _read_snapshots(path: Path) -> list[ProjectSnapshot]:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("invalid curator state path")
    try:
        with path.open(encoding="utf-8") as stream:
            text = stream.read(_FILE_LIMIT + 1)
    except FileNotFoundError:
        return []
    data = json_object(text, _FILE_LIMIT)
    if set(data) != {"snapshots"} or not isinstance(rows := data.get("snapshots"), list) or len(rows) > _MAX_SNAPSHOTS:
        raise ValueError("invalid curator snapshots")
    snapshots = []
    for row in rows:
        try:
            item = ProjectSnapshot(**row)
            dates = datetime.fromisoformat(item.as_of), datetime.fromisoformat(item.expires_at)
        except (TypeError, ValueError, OverflowError):
            raise ValueError("invalid curator snapshot") from None
        if not all(isinstance(value, str) for value in row.values()) or not _NAME.fullmatch(item.skill):
            raise ValueError("invalid curator snapshot")
        label = item.field.replace("_", " ")
        if item.source not in {"user", "tool"} or _parse_snapshot(f"{label}: {item.value}") != (item.field, item.value):
            raise ValueError("invalid curator snapshot value")
        if any(date.utcoffset() != timedelta() for date in dates) or dates[1] - dates[0] != _RETENTION:
            raise ValueError("invalid curator snapshot lifetime")
        snapshots.append(item)
    return snapshots


def _active(snapshots: list[ProjectSnapshot], now: datetime) -> list[ProjectSnapshot]:
    return [item for item in snapshots if datetime.fromisoformat(item.as_of) <= now < datetime.fromisoformat(item.expires_at)]


def _save(path: Path, rows: list[ProjectSnapshot]) -> None:
    atomic_json_write(path, {"snapshots": [asdict(item) for item in rows]}, mode=0o600)


def record_snapshot(skill: str, statement: object, evidence: Iterable[tuple[object, str]]) -> bool:
    """Store the parsed value only when a current source contains the exact state line."""
    if not isinstance(statement, str) or len(statement) > 120 or not _NAME.fullmatch(skill):
        return False
    line = statement.strip()
    parsed = _parse_snapshot(line)
    if parsed is None or redact_derived_text(line) != line:
        return False
    source = _latest_source(line, evidence)
    if source is None:
        return False
    path = snapshot_path()
    lock = _snapshot_lock_path(path)
    if lock is None:
        return False
    mkdir_under_hermes_home(path.parent)
    with skill_file_lock(lock):
        now = datetime.now(UTC)
        field, value = parsed
        try:
            rows = _active(_read_snapshots(path), now)
        except (OSError, ValueError):
            return False
        latest = next((row for row in rows if (row.skill, row.field) == (skill, field)), None)
        if latest is not None and latest.value == value and (latest.source == "user" or source == "tool"):
            return False
        item = ProjectSnapshot(skill, field, value, source, now.isoformat(), (now + _RETENTION).isoformat())
        _save(path, [item, *rows[:_MAX_SNAPSHOTS - 1]])
    return True


def project_snapshot_status(rows: Iterable[dict]) -> tuple[int, tuple[str, ...]]:
    """Report current snapshots and live skills with a user-confirmed work closure."""
    try:
        active = _active(_read_snapshots(snapshot_path()), datetime.now(UTC))
    except (OSError, ValueError):
        return 0, ()
    eligible = {
        row["name"]: row for row in rows if row.get("created_by") == "agent"
        and row.get("state") != STATE_ARCHIVED and not row.get("pinned") and not row.get("locked")
    }
    closures = set()
    for item in active:
        row = eligible.get(item.skill)
        if row is None or item.field != "status" or item.value not in {"stopped", "complete", "completed"}:
            continue
        if item.source != "user":
            continue
        as_of = datetime.fromisoformat(item.as_of)
        starts = (_parse_iso_timestamp(row.get(field)) for field in ("created_at", "restored_at"))
        if all(start is None or start <= as_of for start in starts):
            closures.add(item.skill)
    return len(active), tuple(sorted(closures))


def prune_snapshots() -> None:
    path = snapshot_path()
    lock = _snapshot_lock_path(path)
    if lock is None or not path.is_file():
        return
    with skill_file_lock(lock):
        previous = _read_snapshots(path)
        current = _active(previous, datetime.now(UTC))
        if current != previous:
            _save(path, current)
