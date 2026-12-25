"""Preserve local workorder verification windows during skill curation."""

import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)
_SKIP_LOG_LIMIT = 5 * 1024 * 1024


class FreezeSnapshot(NamedTuple):
    paths: frozenset[str]
    window_ids: tuple[str, ...]
    read_failed: bool = False


def _canonical(path: str | Path) -> str:
    return os.path.normcase(os.path.realpath(path)).replace(os.sep, "/").rstrip("/")


def _warn(where: str, error: Exception) -> None:
    logger.warning("Workorder freeze %s failed: %s", where, error)
    try:
        path = get_hermes_home() / "dispatch" / "frozen_guard_warnings.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            record = {"ts": datetime.now(UTC).isoformat(), "where": where, "err": str(error)}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def active_freezes() -> FreezeSnapshot:
    """Read the existing registry once per phase, using its original closed-at semantics."""
    registry = get_hermes_home() / "dispatch" / "verify_windows.json"
    paths: set[str] = set()
    ids: dict[str, None] = {}
    try:
        data = json.loads(registry.read_text(encoding="utf-8-sig"))
        windows = data.get("windows") if isinstance(data, dict) else None
        if not isinstance(windows, list):
            raise ValueError("expected a windows list")
        for window in windows:
            if not isinstance(window, dict):
                raise ValueError("expected a window record")
            closed_at = window.get("closed_at")
            if closed_at is not None and (
                not isinstance(closed_at, str) or closed_at.strip().lower() not in ("", "none", "null")
            ):
                continue
            objects = window.get("objects")
            if not isinstance(objects, dict):
                raise ValueError("expected a path map for an active window")
            for path in objects:
                if path.strip():
                    paths.add(_canonical(path))
                    if window.get("id") is not None:
                        ids.setdefault(str(window["id"]), None)
    except FileNotFoundError:
        return FreezeSnapshot(frozenset(), ())
    except (OSError, ValueError) as error:
        _warn("registry read", error)
        return FreezeSnapshot(frozenset(), (), read_failed=True)
    return FreezeSnapshot(frozenset(paths), tuple(ids))


def frozen_skill_dir(name: str, snapshot: FreezeSnapshot) -> Path | None:
    """Match the skill directory against registered paths: the same directory, a descendant, or a parent."""
    if not snapshot.paths:
        return None
    from tools import skill_usage

    directory = skill_usage._find_skill_dir(name)
    if directory is None:
        return None
    canonical = _canonical(directory)
    if any(
        canonical == path or path.startswith(canonical + "/") or canonical.startswith(path + "/")
        for path in snapshot.paths
    ):
        return directory
    return None


def record_skip(kind: str, name: str, directory: Path, snapshot: FreezeSnapshot) -> None:
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "kind": kind,
        "skill": name,
        "path": _canonical(directory / "SKILL.md"),
        "windows": snapshot.window_ids,
    }
    log = get_hermes_home() / "dispatch" / "curator_frozen_skips.jsonl"
    try:
        if log.exists() and log.stat().st_size > _SKIP_LOG_LIMIT:
            log.replace(log.with_suffix(".jsonl.1"))
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as error:
        _warn("skip audit", error)


def review_note(snapshot: FreezeSnapshot) -> str:
    """Keep registry IDs and absolute file paths out of the review prompt."""
    if not snapshot.paths:
        return ""
    root = Path(_canonical(get_hermes_home() / "skills"))
    directories: set[str] = set()
    for frozen in snapshot.paths:
        path = Path(frozen)
        if not path.is_relative_to(root):
            continue
        for ancestor in (path, *path.parents):
            if ancestor == root:
                break
            if (ancestor / "SKILL.md").is_file():
                directories.add(ancestor.relative_to(root).as_posix())
                break
    instructions = (
        "## FROZEN WORKORDER WINDOWS\n\n"
        "Do not inspect or modify skills protected by an active verification window. "
        "Skip those skills even when another candidate refers to them, and wait until "
        "the verification window closes before doing any work in those directories."
    )
    if directories:
        instructions += "\n\nProtected directories relative to the skills root:\n"
        instructions += "\n".join(f"- {directory}" for directory in sorted(directories))
    return "\n\n" + instructions
