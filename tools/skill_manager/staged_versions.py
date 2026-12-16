"""Versions a staged skill write pins, and the approval-time check that they still hold.

Staging records the version of every target a skill write touches (``base_versions``); approving
replays the write only while each target still has that version, so approval never overwrites a
newer edit. Skill lookup and path validation (``_find_skill``, ``_validate_name``,
``_resolve_supporting_file``) are reached lazily via ``tools.skill_manager_tool``, which owns them
and imports this module, so test patches keep working.
"""

import hashlib
import os
import stat
from pathlib import Path
from typing import Any, Optional

from approval import write_approval as _wa
from tools.skill_manager_guards import (
    _background_review_read_before_write_guard, _is_background_review, _refusal as _err,
    background_review_read_version)


class NonRegularEntry(OSError):
    """A skill entry that is neither a regular file, a directory nor a symlink (a named pipe,
    socket or device): it has no content to pin, and opening one can block."""

    def __init__(self, rel: str) -> None:
        super().__init__(f"'{rel}' is not a regular file (named pipe, socket or device)")


# Non-blocking open: a FIFO swapped in after the type check opens at once instead of waiting
# for a writer, and fstat then refuses it.
_READ_FLAGS = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)


def _read_regular(path: Path, rel: str) -> bytes:
    """Bytes of the regular file at ``path`` (a link followed), else ``NonRegularEntry``."""
    fd = os.open(path, _READ_FLAGS)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise NonRegularEntry(rel)
        with os.fdopen(fd, "rb", closefd=False) as f:
            return f.read()
    finally:
        os.close(fd)


def _tree_digest(skill_dir: Path) -> str:
    """Digest of a whole skill tree: every entry's relative path, kind, and bytes (symlinks by
    their target, never followed), so a delete pins supporting files as well as SKILL.md. Any
    other entry kind raises ``NonRegularEntry`` without being opened."""
    h = hashlib.sha256()

    def walk(d: Path, rel: str) -> None:
        with os.scandir(d) as it:
            entries = sorted(it, key=lambda e: e.name)
        for e in entries:
            path = f"{rel}{e.name}"
            if e.is_symlink():
                h.update(b"L\0" + os.fsencode(path) + b"\0" + os.fsencode(os.readlink(e.path)) + b"\0")
            elif e.is_dir():
                h.update(b"D\0" + os.fsencode(path) + b"\0")
                walk(Path(e.path), path + "/")
            elif e.is_file(follow_symlinks=False):
                data = _read_regular(Path(e.path), path)
                h.update(b"F\0" + os.fsencode(path) + b"\0" + hashlib.sha256(data).digest())
            else:
                raise NonRegularEntry(path)

    walk(skill_dir, "")
    return "tree:sha256:" + h.hexdigest()


def _staged_target(name: str, file: str) -> tuple[Optional[Path], Optional[str]]:
    """``(path, None)`` for a write to ``file`` of skill ``name``, resolved through the same
    validated lookup the write runs, else ``(None, version)``: ``absent``/``invalid``, or the
    ``tree:sha256:`` digest for the whole tree (``file == ""``)."""
    # health: allow PLC0415 -- skill_manager_tool owns skill lookup and imports this module at its top
    from tools import skill_manager_tool as _smt
    if _smt._validate_name(Path(name).name):
        return None, "invalid"
    found = _smt._find_skill(name)
    if not found:
        return None, "absent"
    skill_dir = Path(found["path"])
    if not file:
        return None, _tree_digest(skill_dir)
    if file == "SKILL.md":
        # The root file as edit and a default patch write it: in place, following a link out of
        # the skill. Supporting files keep the containment check their handlers apply.
        return skill_dir / "SKILL.md", None
    target, err = _smt._resolve_supporting_file(skill_dir, file)
    return (None, "invalid") if err else (target, None)


def _target_version(name: str, file: str) -> tuple[str, Optional[str]]:
    """``(version, why unreadable)``; the reason is set only for a non-regular entry."""
    try:
        target, version = _staged_target(name, file)
        if target is None:
            return version or "invalid", None
        try:
            data = _read_regular(target, file)
        except FileNotFoundError:
            return "absent", None
    except NonRegularEntry as e:
        return "unreadable", str(e)
    except (OSError, ValueError, RuntimeError):
        return "unreadable", None
    return "sha256:" + hashlib.sha256(data).hexdigest(), None


def staged_target_version(name: str, file: str) -> str:
    """Version of what a staged write to ``file`` of skill ``name`` touches (``""`` = the whole
    tree), reading nothing outside the skill but the root SKILL.md's link target, which its write
    also follows: ``sha256:``/``tree:sha256:`` digest, ``absent``, ``invalid`` or ``unreadable``."""
    return _target_version(name, file)[0]


def _review_base_version(name: str, file: str) -> tuple[str, Optional[dict[str, Any]]]:
    """``(base version, refusal)`` for one target a background review stages. An existing file is
    pinned to the version the review READ (skill_view/read_file), not to what is on disk at staging,
    so an edit another session made in between (Desktop, a foreground turn) is never approved away
    (LIFE-054). Unread existing files are refused like a direct write; new files and whole-tree
    deletes keep the staging-time version, but a file the review read that is now gone (moved or
    removed by another session) is refused rather than staged as a new file at the old path."""
    current = staged_target_version(name, file)
    if current == "absent" and file:
        target, _ = _staged_target(name, file)
        if target is not None and (
                refusal := _background_review_read_before_write_guard(name, target, "write", file)) is not None:
            return current, refusal
    if not file or current in ("absent", "invalid"):
        return current, None
    if current == "unreadable":
        return current, _err(f"Skill '{name}/{file}' could not be read; nothing was staged.")
    target, _ = _staged_target(name, file)
    if target is None:
        return "invalid", _err(f"Skill target '{name}/{file}' changed; nothing was staged.")
    if (refusal := _background_review_read_before_write_guard(name, target, "write", file)) is not None:
        return current, refusal  # unread, or changed since the review read it
    version = background_review_read_version(target)
    if version is None:
        return "unreadable", _err(f"No read version for '{name}/{file}'; nothing was staged.")
    return version, None


# Target versions that never match: approving against them would be a blind overwrite.
_UNVERIFIED_VERSIONS = frozenset({"unreadable", "invalid"})


def skill_base_versions(payload: dict[str, Any]) -> tuple[list[dict[str, str]], Optional[dict[str, Any]]]:
    """``(base_versions, refusal)``: the version of every target a staged skill write touches.
    Structured entries, so a ``category/name`` skill or a nested file never splits wrongly. A
    background review pins what it read (see ``_review_base_version``); a target holding a named
    pipe, socket or device is refused for every origin. A refusal stages nothing."""
    base = []
    for name, file in _wa.skill_write_targets(payload):
        version, why = _target_version(name, file)
        if why is not None:  # never staged: it cannot be pinned
            return [], _err(f"Skill '{name}' was not staged: {why}. Remove or replace it first.")
        if _is_background_review():
            version, refusal = _review_base_version(name, file)
            if refusal is not None:
                return [], refusal
        base.append({"name": name, "file": file, "version": version})
    return base, None


def stale_skill_bases(payload: dict[str, Any]) -> list[str]:
    """Targets changed since the payload was staged, or that cannot be verified (fail closed).
    A record staged before pinning carries no ``base_versions`` and replays as before."""
    base = payload.get("base_versions")
    if base is None:
        return []
    if not isinstance(base, list) or not all(
            isinstance(e, dict) and all(isinstance(e.get(k), str) for k in ("name", "file", "version"))
            for e in base):
        return ["base_versions (unrecognised record, cannot verify)"]
    stale = []
    for entry in base:
        name, file = entry["name"], entry["file"]
        label = f"{name}/{file}" if file else f"{name} (whole skill directory)"
        current = staged_target_version(name, file)
        if _UNVERIFIED_VERSIONS & {current, entry["version"]}:
            stale.append(f"{label} (unreadable, cannot verify)")
        elif current != entry["version"]:
            stale.append(label)
    return stale
