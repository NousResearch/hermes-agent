"""Bounded text/JSON preview with symlink-safe disk spillover and explicit continuation notices.

Callers pass ``spill_dir`` and an optional ``display_path`` mapper; this module stays free of
Hermes product/config/session knowledge so any top-level package can share one truncation format.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from utils.spill_safety import ensure_spill_dir, write_text_exclusive

__all__ = ["SpillOutcome", "spill_and_preview", "spill_json_value"]

_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MIN_PREVIEW_CHARS = 64


@dataclass(frozen=True)
class SpillOutcome:
    """Result of bounding a text or JSON payload."""

    text: str
    spilled: bool
    spill_path: Optional[str]
    original_chars: int
    shown_chars: int
    omitted_chars: int


def _sanitize_label(label: str) -> str:
    cleaned = _SAFE_LABEL_RE.sub("-", (label or "output").strip()).strip("-.")
    return (cleaned or "output")[:64]


def _normalize_ext(ext: str) -> str:
    cleaned = (ext or ".txt").strip()
    if not cleaned.startswith("."):
        cleaned = f".{cleaned}"
    safe = _SAFE_LABEL_RE.sub("", cleaned[1:])[:16]
    return f".{safe}" if safe else ".txt"


def _write_spill_file(
    text: str,
    *,
    label: str,
    spill_dir: Optional[Path],
    ext: str,
    private: bool,
    display_path: Optional[Callable[[Path], str]],
) -> Optional[str]:
    if spill_dir is None:
        return None
    try:
        target_dir = ensure_spill_dir(Path(spill_dir), private=private)
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:16]
        filename = f"{_sanitize_label(label)}-{digest}{_normalize_ext(ext)}"
        spill_file = target_dir / filename
        payload = text if text.endswith("\n") else text + "\n"
        write_text_exclusive(spill_file, payload, private=private, overwrite=True)
        return display_path(spill_file) if display_path is not None else str(spill_file)
    except OSError:
        return None


def _snap_head(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    chunk = text[:limit]
    floor = int(limit * 0.7)
    nl = chunk.rfind("\n")
    return chunk[:nl] if nl >= floor else chunk


def _snap_tail(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    chunk = text[-limit:]
    ceil = int(limit * 0.3)
    nl = chunk.find("\n")
    return chunk[nl + 1 :] if 0 <= nl <= ceil else chunk


def _format_notice(
    *,
    label: str,
    shown_chars: int,
    original_chars: int,
    omitted_chars: int,
    spill_path: Optional[str],
    compact: bool = False,
) -> str:
    if compact:
        if spill_path:
            return f"[truncated: {shown_chars}/{original_chars} chars · full: {spill_path}]"
        return f"[truncated: {shown_chars}/{original_chars} chars · {omitted_chars} omitted]"
    if spill_path:
        return (
            f"[truncated: {label} · shown {shown_chars:,} of {original_chars:,} chars "
            f"({omitted_chars:,} omitted) · full output: {spill_path} (use read_file to inspect)]"
        )
    return (
        f"[truncated: {label} · shown {shown_chars:,} of {original_chars:,} chars "
        f"({omitted_chars:,} omitted) · full output not saved]"
    )


def spill_and_preview(
    text: str,
    *,
    label: str,
    max_chars: int,
    spill_dir: Optional[Path] = None,
    ext: str = ".txt",
    head_ratio: float = 0.65,
    display_path: Optional[Callable[[Path], str]] = None,
    private: bool = True,
) -> SpillOutcome:
    """Return ``text`` unchanged if it fits ``max_chars``, else spill full content and return a
    bounded head/tail preview carrying an explicit truncation notice and recovery path."""
    original_chars = len(text)
    if max_chars <= 0 or original_chars <= max_chars:
        return SpillOutcome(
            text=text,
            spilled=False,
            spill_path=None,
            original_chars=original_chars,
            shown_chars=original_chars,
            omitted_chars=0,
        )

    spill_path = _write_spill_file(
        text,
        label=label,
        spill_dir=spill_dir,
        ext=ext,
        private=private,
        display_path=display_path,
    )

    ratio = min(1.0, max(0.0, head_ratio))
    sep = "\n...\n"

    # Estimate notice overhead using worst-case char counts; switch to compact notice for small caps.
    probe_notice = _format_notice(
        label=label,
        shown_chars=max_chars,
        original_chars=original_chars,
        omitted_chars=original_chars,
        spill_path=spill_path,
        compact=False,
    )
    compact = (max_chars - len(probe_notice) - len(sep) - 2) < _MIN_PREVIEW_CHARS
    if compact:
        probe_notice = _format_notice(
            label=label,
            shown_chars=max_chars,
            original_chars=original_chars,
            omitted_chars=original_chars,
            spill_path=spill_path,
            compact=True,
        )

    preview_budget = max(0, max_chars - len(probe_notice) - len(sep) - 1)
    if preview_budget < _MIN_PREVIEW_CHARS:
        # Tiny cap (e.g. 400 chars with a long spill path): keep a clean head excerpt + notice.
        preview_budget = max(0, max_chars - len(probe_notice) - 1)
        head = _snap_head(text, preview_budget) if preview_budget > 0 else ""
        tail = ""
        body = head
    elif ratio >= 1.0:
        head = _snap_head(text, preview_budget)
        tail = ""
        body = head
    elif ratio <= 0.0:
        head = ""
        tail = _snap_tail(text, preview_budget)
        body = tail
    else:
        head_budget = int(preview_budget * ratio)
        tail_budget = max(0, preview_budget - head_budget)
        head = _snap_head(text, head_budget)
        tail = _snap_tail(text, tail_budget)
        body = f"{head}{sep}{tail}" if (head and tail) else (head or tail)

    shown_chars = len(head) + len(tail)
    omitted_chars = max(0, original_chars - shown_chars)
    notice = _format_notice(
        label=label,
        shown_chars=shown_chars,
        original_chars=original_chars,
        omitted_chars=omitted_chars,
        spill_path=spill_path,
        compact=compact,
    )
    rendered = f"{body}\n{notice}" if body else notice
    return SpillOutcome(
        text=rendered,
        spilled=True,
        spill_path=spill_path,
        original_chars=original_chars,
        shown_chars=shown_chars,
        omitted_chars=omitted_chars,
    )


def spill_json_value(
    value: Any,
    *,
    label: str,
    max_chars: int,
    spill_dir: Optional[Path] = None,
    indent: Optional[int] = 2,
    sort_keys: bool = False,
    display_path: Optional[Callable[[Path], str]] = None,
    private: bool = True,
) -> SpillOutcome:
    """Serialize ``value`` as JSON; if it exceeds ``max_chars``, spill the complete valid JSON to
    disk and return a bounded preview with an explicit truncation notice and recovery path."""
    serialized = json.dumps(value, indent=indent, sort_keys=sort_keys)
    return spill_and_preview(
        serialized,
        label=label,
        max_chars=max_chars,
        spill_dir=spill_dir,
        ext=".json",
        head_ratio=0.75,
        display_path=display_path,
        private=private,
    )
