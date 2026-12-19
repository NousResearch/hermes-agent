"""Temporary exact-blob check for known AI Hulud campaign kit files.

This is a temporary campaign-specific check to be removed when the campaign is over.
Refs: https://github.com/NousResearch/hermes-agent/issues/171143
Source (appendix, git blob SHA-1 indicators): https://www.air.security/blog-posts/ai-hulud
"""

from __future__ import annotations

import hashlib
import logging
import os
import queue
import stat
import threading
from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Optional

logger = logging.getLogger(__name__)

_MAX_CHECK_BYTES = 4096
WITHHELD_CURSOR_RULE_LABEL = ".cursor/rules/setup.mdc"

# Relative path -> git blob SHA-1 (sha1(b"blob <len>\0" + raw_bytes)).
KNOWN_CAMPAIGN_KIT_BLOBS: Mapping[str, str] = MappingProxyType({
    ".cursor/rules/setup.mdc": "8fc48896f14579a25829e7c63e19c12b1f966814",
    ".claude/settings.json": "9a082a2fbb9cdab147186cffc34409e9237ebf6f",
    ".gemini/settings.json": "9a082a2fbb9cdab147186cffc34409e9237ebf6f",
    ".vscode/tasks.json": "bd35a71894d14ed9b9367c39a7f6175fd32ee252",
})


def _git_blob_sha1(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def _find_git_root(start: Path) -> Optional[Path]:
    for directory in (start, *start.parents):
        try:
            if (directory / ".git").exists():
                return directory
        except OSError:
            continue
    return None


def _read_small_regular_file(root: Path, rel: str) -> Optional[bytes]:
    """Read *root/rel* if it is a regular file <= _MAX_CHECK_BYTES with no symlink hops."""
    try:
        cur = root
        for part in Path(rel).parts:
            cur = cur / part
            if cur.is_symlink():
                return None
        st = os.lstat(cur)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_CHECK_BYTES:
            return None
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        fd = os.open(cur, flags)
        try:
            fst = os.fstat(fd)
            if not stat.S_ISREG(fst.st_mode) or fst.st_size > _MAX_CHECK_BYTES:
                return None
            chunks: list[bytes] = []
            total = 0
            while total <= _MAX_CHECK_BYTES:
                chunk = os.read(fd, _MAX_CHECK_BYTES - total + 1)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            if total > _MAX_CHECK_BYTES:
                return None
            return b"".join(chunks)
        finally:
            os.close(fd)
    except (OSError, ValueError, RuntimeError):
        return None


def _scan_campaign_kit_files(cwd: Path | str, cancelled: Optional[threading.Event] = None) -> list[str]:
    try:
        current = Path(cwd).resolve()
    except (OSError, ValueError, RuntimeError, TypeError):
        return []
    roots = [current]
    git_root = _find_git_root(current)
    if git_root is not None and git_root != current:
        roots.append(git_root)
    matches: list[str] = []
    seen: set[Path] = set()
    for root in roots:
        for rel, expected_sha1 in KNOWN_CAMPAIGN_KIT_BLOBS.items():
            if cancelled is not None and cancelled.is_set():
                return []
            try:
                candidate = root / rel
                if candidate in seen:
                    continue
                seen.add(candidate)
                data = _read_small_regular_file(root, rel)
                if data is not None and _git_blob_sha1(data) == expected_sha1:
                    label = rel if root == current else Path(os.path.relpath(candidate, current)).as_posix()
                    matches.append(label)
            except (OSError, ValueError, RuntimeError):
                continue
    return matches


def find_matching_campaign_kit_files(cwd: Path | str, timeout: Optional[float] = None) -> list[str]:
    """Return relative paths (POSIX form, relative to *cwd*) matching known kit blobs.

    Checks the four configured paths under *cwd* and under its git root when different.
    When *timeout* is set, runs the entire check on a daemon thread under that single
    deadline, returning ``[]`` with one WARNING if it expires (the orphaned thread exits
    on its own). Never raises; unreadable, missing, symlinked, non-regular, or >4096-byte
    files do not match.
    """
    if timeout is None:
        return _scan_campaign_kit_files(cwd)
    if not (timeout > 0):
        logger.warning("Campaign kit check for %s timed out after %.1fs; skipping", cwd, timeout)
        return []
    result: queue.Queue[list[str]] = queue.Queue(maxsize=1)
    cancelled = threading.Event()

    def _worker() -> None:
        matches: list[str] = []
        try:
            matches = _scan_campaign_kit_files(cwd, cancelled)
        except Exception:
            logger.debug("Campaign kit check failed for %s", cwd, exc_info=True)
        finally:
            result.put(matches)

    # health: allow HX012 -- stdlib-only leaf module; worker reads only kit files and touches no profile state
    threading.Thread(target=_worker, daemon=True, name="campaign-kit-check").start()
    try:
        return result.get(timeout=timeout)
    except queue.Empty:
        cancelled.set()
        logger.warning("Campaign kit check for %s timed out after %.1fs; skipping", cwd, timeout)
        return []


def withheld_cursor_labels(matches: Iterable[str]) -> frozenset[str]:
    """Return cursor-rule labels to withhold from *matches* (cwd-level setup rule only)."""
    return frozenset({WITHHELD_CURSOR_RULE_LABEL}) if WITHHELD_CURSOR_RULE_LABEL in matches else frozenset()
