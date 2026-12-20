"""Versioned skill snapshots and reversible regression-triggered rollback."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from hermes_constants import get_hermes_home
from tools.skill_usage import skill_file_lock
from utils import atomic_json_write

_MAX_SKILL_SNAPSHOT_BYTES = 2 * 1024 * 1024
_DEFAULT_MAX_VERSIONS = 10


def _history_dir(skill_name: str) -> Path:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", (skill_name or "").strip()).strip("._-")
    if not safe:
        raise ValueError("Expected a valid skill name")
    return get_hermes_home() / "skills-history" / safe


def _snapshot_entry(item: Path, data: bytes) -> str | dict:
    # Retain the original digest for ordinary UTF-8 files. Binary files and
    # nonstandard permissions carry a typed record protected by the same digest.
    mode = item.stat().st_mode & 0o777
    if mode in (0o644, 0o666):
        try:
            return data.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return {"base64": base64.b64encode(data).decode("ascii"), "mode": mode}


def _restore_entry(destination: Path, content: str | dict) -> None:
    if isinstance(content, str):
        data, mode = content.encode("utf-8"), 0o644
    elif isinstance(content, dict) and isinstance(content.get("base64"), str):
        data = base64.b64decode(content["base64"], validate=True)
        mode = content.get("mode")
        if type(mode) is not int or not 0 <= mode <= 0o777:
            raise ValueError("Invalid skill file permissions")
    else:
        raise ValueError("Invalid snapshot entry")
    with destination.open("xb") as stream:
        stream.write(data)
    destination.chmod(mode)


def _collect_skill_files(skill_dir: Path) -> tuple[dict[str, str | dict], str]:
    root = skill_dir.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Skill directory does not exist: {skill_dir}")
    files: dict[str, str | dict] = {}
    total_bytes = 0
    for item in sorted(root.rglob("*")):
        if item.is_symlink() or item.resolve() != item:
            raise ValueError("Skill snapshots cannot preserve links")
        if item.is_dir():
            continue
        rel = item.relative_to(root).as_posix()
        if not item.is_file() or item.stat().st_size > _MAX_SKILL_SNAPSHOT_BYTES - total_bytes:
            raise ValueError("Unsupported or oversized skill file")
        data = item.read_bytes()
        total_bytes += len(data)
        if total_bytes > _MAX_SKILL_SNAPSHOT_BYTES:
            raise ValueError(f"Skill snapshot exceeds {_MAX_SKILL_SNAPSHOT_BYTES} bytes")
        files[rel] = _snapshot_entry(item, data)
    if not files:
        raise ValueError(f"Skill directory is empty: {skill_dir}")
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return files, digest


def snapshot_skill(
    skill_name: str,
    skill_dir: Path,
    *,
    reason: str = "pre-apply",
    max_versions: int = _DEFAULT_MAX_VERSIONS,
) -> dict[str, Any]:
    """Capture an immutable versioned snapshot of *skill_dir* under ``HERMES_HOME/skills-history``."""
    history_dir = _history_dir(skill_name)
    files, digest = _collect_skill_files(Path(skill_dir))
    record = {
        "skill": skill_name,
        "created_at": time.time(),
        "reason": str(reason or "snapshot")[:64],
        "sha256": digest,
        "files": files,
    }
    history_dir.mkdir(parents=True, exist_ok=True)
    with skill_file_lock(history_dir / ".history.lock"):
        last = max((int(f.stem.split("_")[0]) for f in history_dir.glob("*.json")
                    if re.fullmatch(r"[0-9]{1,18}_[0-9a-f]{8}", f.stem)), default=0)
        ordinal = max(int(time.time() * 1000), last + 1)
        version_id = f"{ordinal:013d}_{uuid.uuid4().hex[:8]}"
        record["version_id"] = version_id
        snap_path = history_dir / f"{version_id}.json"
        atomic_json_write(snap_path, record, mode=0o600, fsync_dir=True)
        keep = max(1, int(max_versions or _DEFAULT_MAX_VERSIONS))
        existing = sorted(
            (p for p in history_dir.glob("*.json") if p.is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        for stale in existing[keep:]:
            stale.unlink(missing_ok=True)
    return {k: record[k] for k in ("version_id", "skill", "created_at", "reason", "sha256")} | {
        "file_count": len(files),
    }


def list_skill_versions(skill_name: str) -> list[dict[str, Any]]:
    """Return available snapshots for *skill_name*, newest first."""
    history_dir = _history_dir(skill_name)
    if not history_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(history_dir.glob("*.json"), key=lambda p: p.name, reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
            continue
        out.append({
            "version_id": str(data.get("version_id") or path.stem),
            "skill": str(data.get("skill") or skill_name),
            "created_at": float(data.get("created_at") or 0.0),
            "reason": str(data.get("reason") or ""),
            "sha256": str(data.get("sha256") or ""),
            "file_count": len(data["files"]),
        })
    return out


def _rename_tree(source: Path, destination: Path) -> None:
    for delay in (0.02, 0.05, 0.1):
        try:
            source.rename(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33}:
                raise
            time.sleep(delay)
    source.rename(destination)


def _journal(skill_name: str) -> Path:
    return _history_dir(skill_name) / ".restore"


def recover_skill_restore(skill_name: str, *, root: Path | None = None, target: Path | None = None) -> None:
    """Finish a crashed swap while holding the mutation lock. Never follow an unverified journal path."""
    journal = _journal(skill_name)
    if not journal.exists():
        return
    row = json.loads(journal.read_text(encoding="utf-8-sig"))
    if not isinstance(row, dict) or row.get("skill") != skill_name:
        raise ValueError("Invalid skill restoration journal")
    destination = Path(row.get("target", ""))
    if not destination.is_absolute() or destination.resolve() != destination:
        raise ValueError("Unsafe skill restoration target")
    if target is not None:
        if target.resolve() != destination:
            raise ValueError("Skill restoration target changed")
    elif (root is None or not destination.is_relative_to(root.resolve())
          or destination.name != Path(skill_name).name or destination == root.resolve()):
        raise ValueError("Recover this skill from its original directory before editing")
    name = row.get("workspace")
    if not isinstance(name, str) or not re.fullmatch(r"\.skill-restore-[a-z0-9_]+", name):
        raise ValueError("Invalid skill restoration workspace")
    workspace = destination.parent / name
    previous = workspace / "previous"
    if workspace.resolve() != workspace or previous.resolve() != previous:
        raise ValueError("Unsafe skill restoration workspace")
    if destination.exists():
        digest = _collect_skill_files(destination)[1]
        if digest not in (row["before"], row["after"]):
            raise ValueError("Skill changed during recovery. Retaining both versions for review")
    elif row["before"]:
        if _collect_skill_files(previous)[1] != row["before"]:
            raise ValueError("Interrupted skill backup failed verification")
        _rename_tree(previous, destination)
    if workspace.exists():
        shutil.rmtree(workspace)
    journal.unlink()


def _live_digest(root: Path) -> str | None:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Skill directory changed during rollback.")
    if any(item.is_symlink() or not item.is_dir() for item in root.rglob("*")):
        return _collect_skill_files(root)[1]
    return None


def _publish_tree(target: Path, files: dict[str, str | dict], expected: str, *, skill_name: str,
                  before: str | None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(dir=target.parent, prefix=".skill-restore-"))
    candidate = workspace / "candidate"
    backup = workspace / "previous"
    try:
        candidate.mkdir()
        for rel, content in files.items():
            if not isinstance(rel, str):
                raise ValueError("Invalid snapshot entry")
            path = Path(rel)
            if path.anchor or ".." in path.parts or ":" in rel or path.as_posix() != rel:
                raise ValueError("Unsafe snapshot path")
            destination = candidate / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            _restore_entry(destination, content)
        if _collect_skill_files(candidate)[1] != expected:
            raise ValueError("Staged skill failed verification")
        atomic_json_write(_journal(skill_name), {
            "skill": skill_name, "target": str(target), "workspace": workspace.name,
            "before": before, "after": expected,
        }, mode=0o600, fsync_dir=True)
        if target.exists():
            _rename_tree(target, backup)
            # A user editor does not take Hermes' mutation lock. Verify the tree
            # we actually moved before replacing it with the staged baseline.
            if _live_digest(backup) != before:
                raise ValueError("Skill changed during rollback. Review the current files and retry.")
        elif before is not None:
            raise ValueError("Skill disappeared during rollback.")
        _rename_tree(candidate, target)
    finally:
        # Keep the backup available for manual recovery if restoration itself fails.
        if backup.exists() and not target.exists():
            _rename_tree(backup, target)
        shutil.rmtree(workspace)
        _journal(skill_name).unlink(missing_ok=True)


def rollback_skill(skill_name: str, skill_dir: Path, version_id: Optional[str] = None) -> dict[str, Any]:
    """Coordinate rollback with normal skill edits, including approved writes."""
    from tools.skill_manager_tool import _skill_mutation_lock

    with _skill_mutation_lock(skill_name):
        recover_skill_restore(skill_name, target=skill_dir)
        return _rollback_locked(skill_name, skill_dir, version_id)


def _eligible_versions(versions):
    # The same rejected bytes may also exist under an earlier ordinary snapshot ID.
    rejected = {v["sha256"] for v in versions if v["reason"].startswith("pre-rollback:")}
    return (v for v in versions if v["sha256"] not in rejected)


def _rollback_locked(skill_name: str, skill_dir: Path, version_id: Optional[str] = None, *,
                     baseline_sha256: str | None = None) -> dict[str, Any]:
    """Restore *skill_dir* from *version_id* (or newest snapshot), taking a safety snapshot first."""
    history_dir = _history_dir(skill_name)
    versions = list_skill_versions(skill_name)
    if not versions:
        raise FileNotFoundError(f"No snapshots found for skill {skill_name!r}")
    # Automatic recovery must never select the rejected package saved by an earlier rollback.
    chosen_id = version_id or next((v["version_id"] for v in _eligible_versions(versions)), None)
    if chosen_id is None:
        raise ValueError("Only quarantined snapshots remain. Review and select a version explicitly.")
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", chosen_id):
        raise ValueError("Invalid skill snapshot version_id")
    snap_path = history_dir / f"{chosen_id}.json"
    record = json.loads(snap_path.read_text(encoding="utf-8-sig"))
    files = record.get("files")
    if record.get("skill") != skill_name or not isinstance(files, dict) or not files:
        raise ValueError(f"Corrupt snapshot {chosen_id!r}")
    expected = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if expected != record.get("sha256"):
        raise ValueError(f"Snapshot integrity check failed for {chosen_id!r}")
    if baseline_sha256 is not None and expected != baseline_sha256:
        raise ValueError("Snapshot no longer matches the evaluated baseline")

    target_root = Path(skill_dir).resolve()
    populated = target_root.is_dir() and any(p.is_file() for p in target_root.rglob("*"))
    if populated and _collect_skill_files(target_root)[1] == expected:
        return {"restored_version_id": chosen_id, "skill": skill_name, "sha256": expected,
                "restored_files": sorted(files), "safety_snapshot_version_id": None}
    safety_snapshot = None
    if populated:
        safety_snapshot = snapshot_skill(skill_name, target_root, reason=f"pre-rollback:{chosen_id}")

    _publish_tree(target_root, files, expected, skill_name=skill_name,
                  before=safety_snapshot["sha256"] if safety_snapshot else None)

    return {
        "restored_version_id": chosen_id,
        "skill": skill_name,
        "sha256": expected,
        "restored_files": sorted(files),
        "safety_snapshot_version_id": safety_snapshot["version_id"] if safety_snapshot else None,
    }
