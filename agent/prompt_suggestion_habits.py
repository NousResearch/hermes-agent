"""Cross-session user prompt habits for next-prompt suggestions.

Tracks recurring short follow-up phrases a user actually types across interactive composer sessions
in a bounded, owner-only (``0600``) per-profile JSON store under ``<hermes_home>``. A phrase is
only promoted into the prediction prompt once it has been seen at least twice (two-hit gate),
keeping one-off inputs out of the prompt. The promoted snippets are appended only to the trailing
uncached prediction user message, so the session's warm prompt cache stays intact.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_FILENAME = "prompt_suggestion_habits.json"
_SCHEMA_VERSION = 1
MAX_ENTRIES = 256
PROMOTE_MIN_COUNT = 2
DEFAULT_TOP_LIMIT = 8
_MIN_CHARS = 2
_MAX_CHARS = 80
_MAX_WORDS = 10
_HALF_LIFE_DAYS = 7.0

# Reject URLs, emails/at-refs, filesystem paths, assignments, and long token/secret-shaped runs.
_SECRET_PREFIX = re.compile(
    r"(?:^|[\s'\"`])(?:sk-|pk-|rk-|ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|xox[baprs]-|AIza|AKIA|glpat-|hf_)",
    re.IGNORECASE,
)
_PATH_LIKE = re.compile(r"(?:^|\s)(?:~/|/[\w.~-]+|\.\.?/[\w.~-]+|[A-Za-z]:\\)")
_LONG_OPAQUE_TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{24,}")

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def habits_path(hermes_home: Optional[Path] = None) -> Path:
    """Per-profile store path (uses the active/bound Hermes home when omitted)."""
    if hermes_home is not None:
        return Path(hermes_home) / _FILENAME
    from hermes_cli.config import get_hermes_home

    return get_hermes_home() / _FILENAME


def clean_habit_phrase(text: Optional[str]) -> Optional[str]:
    """Normalize a user message into a safe, short single-line habit candidate, or None."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped or "\n" in stripped or "\r" in stripped:
        return None
    phrase = " ".join(stripped.split())
    if len(phrase) < _MIN_CHARS or len(phrase) > _MAX_CHARS:
        return None
    if len(phrase.split()) > _MAX_WORDS:
        return None
    if phrase[0] in "/!":
        return None
    if "://" in phrase or "@" in phrase or "=" in phrase:
        return None
    if _PATH_LIKE.search(phrase) or _SECRET_PREFIX.search(phrase) or _LONG_OPAQUE_TOKEN.search(phrase):
        return None
    if not any(ch.isalpha() for ch in phrase):
        return None
    return phrase


def _load_entries(path: Path) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except Exception:
        logger.debug("prompt suggestion habits: unreadable store %s", path, exc_info=True)
        return {}
    entries = raw.get("entries") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return {}
    cleaned: dict[str, dict[str, Any]] = {}
    for key, row in entries.items():
        if not isinstance(key, str) or not isinstance(row, dict):
            continue
        text = clean_habit_phrase(row.get("text"))
        count = row.get("count")
        last_seen = row.get("last_seen")
        if text and isinstance(count, int) and count > 0 and isinstance(last_seen, (int, float)):
            cleaned[text.casefold()] = {"text": text, "count": count, "last_seen": float(last_seen)}
    return cleaned


def _prune(entries: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if len(entries) <= MAX_ENTRIES:
        return entries
    ranked = sorted(
        entries.items(),
        key=lambda item: (item[1]["count"] >= PROMOTE_MIN_COUNT, item[1]["last_seen"], item[1]["count"]),
        reverse=True,
    )
    return dict(ranked[:MAX_ENTRIES])


def _write_entries(path: Path, entries: dict[str, dict[str, Any]]) -> None:
    payload = json.dumps({"version": _SCHEMA_VERSION, "entries": entries}, ensure_ascii=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".prompt_habits_", suffix=".tmp", dir=str(path.parent))
    try:
        os.chmod(tmp_name, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def record_user_prompt(
    text: Optional[str], *, hermes_home: Optional[Path] = None, now: Optional[float] = None
) -> bool:
    """Record an eligible user prompt in the profile's habit store. Returns True when stored."""
    phrase = clean_habit_phrase(text)
    if phrase is None:
        return False
    ts = time.time() if now is None else float(now)
    path = habits_path(hermes_home)
    key = phrase.casefold()
    try:
        with _lock_for(path):
            entries = _load_entries(path)
            prev = entries.get(key)
            entries[key] = {
                "text": phrase,
                "count": (prev["count"] if prev is not None else 0) + 1,
                "last_seen": max(ts, prev["last_seen"]) if prev is not None else ts,
            }
            _write_entries(path, _prune(entries))
        return True
    except Exception:
        logger.debug("prompt suggestion habits: write failed for %s", path, exc_info=True)
        return False


def _score(entry: dict[str, Any], now: float) -> float:
    age_days = max(0.0, (now - float(entry["last_seen"])) / 86400.0)
    return float(entry["count"]) / (1.0 + age_days / _HALF_LIFE_DAYS)


def top_habits(
    limit: int = DEFAULT_TOP_LIMIT, *, hermes_home: Optional[Path] = None, now: Optional[float] = None
) -> list[str]:
    """Promoted (two-hit) habit phrases ranked by recency-weighted frequency."""
    if limit <= 0:
        return []
    ts = time.time() if now is None else float(now)
    path = habits_path(hermes_home)
    with _lock_for(path):
        entries = _load_entries(path)
    promoted = [row for row in entries.values() if row["count"] >= PROMOTE_MIN_COUNT]
    promoted.sort(key=lambda row: (_score(row, ts), row["last_seen"], row["count"]), reverse=True)
    return [row["text"] for row in promoted[:limit]]


def format_habit_context(habits: list[str]) -> str:
    """Compact one-line tail appended to the uncached prediction prompt, or '' when empty."""
    cleaned = [p for h in habits if (p := clean_habit_phrase(h))]
    if not cleaned:
        return ""
    joined = "; ".join(cleaned)
    return (
        f"\nRecurring short follow-ups this user often types across sessions "
        f"(match their shorthand when relevant, never force them): {joined}"
    )
