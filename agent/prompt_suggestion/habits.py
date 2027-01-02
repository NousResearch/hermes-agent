"""Cross-session self-learning user prompt habits for next-prompt suggestions.

Tracks recurring short follow-up phrases across interactive composer sessions in a bounded,
owner-only (``0600``) per-profile JSON store under ``<hermes_home>``.

Learning rules:
- **Two-hit promotion:** a phrase enters the uncached prediction tail once typed twice.
- **Fast negative feedback:** an explicit dismiss (``Esc``) or edit-after-accept immediately
  suppresses the phrase; repeated consecutive ignores auto-demote it.
- **Rehabilitation:** a suppressed phrase recovers after two fresh unprompted user sends.
- **Workspace scoping:** a phrase seen in one workspace stays local to that workspace (stored as a
  short hash, never a raw path) and becomes global once used across two distinct workspaces.
- **Durability:** unreadable/corrupt stores fail closed without overwriting disk, and a
  cross-process file lock serializes read-modify-write across concurrent sessions.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

_FILENAME = "prompt_suggestion_habits.json"
_LOCK_SUFFIX = ".lock"
_SCHEMA_VERSION = 2
MAX_ENTRIES = 256
MAX_PROMOTED = 192  # Reserves 64 slots for one-hit candidates and suppressed tombstones.
PROMOTE_MIN_COUNT = 2
IGNORE_SUPPRESS_THRESHOLD = 2
REHAB_MIN_COUNT = 2
DEFAULT_TOP_LIMIT = 8
_MIN_CHARS = 2
_MAX_CHARS = 80
_MAX_WORDS = 10
_HALF_LIFE_DAYS = 7.0
_SCOPE_HEX_LEN = 12

# Reject URLs, emails/at-refs, filesystem paths, assignments, bracketed notifications,
# and credential/token-shaped runs (in addition to the shared prompt-history classifier).
_SECRET_PREFIX = re.compile(
    r"(?:^|[\s'\"`(])(?:sk-|pk-|rk-|ghp_|gho_|ghu_|ghs_|ghr_|github_pat_|xox[baprs]-|AIza|AKIA|glpat-|hf_"
    r"|bearer\s+|basic\s+|(?:password|passwd|pwd|pass|secret|token|api[_\s-]?key)\s*:\s*\S)",
    re.IGNORECASE,
)
_PATH_LIKE = re.compile(r"(?:^|[\s'\"`(\[{])(?:~/|/[\w.~-]+|\.\.?/[\w.~-]+|[A-Za-z]:[\\/])")
_LONG_OPAQUE_TOKEN = re.compile(r"[A-Za-z0-9+/=_.-]{24,}")

# Low-entropy generic replies already obvious from the conversation; never consume habit slots.
_FILLER_PHRASES = frozenset({
    "yes", "no", "ok", "okay", "sure", "yep", "yup", "nope",
    "thanks", "thank you", "thx", "ty",
    "continue", "proceed", "go ahead",
    "looks good", "lgtm", "sounds good",
    "done", "nice", "cool", "great", "perfect", "got it", "understood",
})

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.Lock] = {}


def _nonneg_int(value: Any, default: int = 0) -> Optional[int]:
    if value is None:
        return default
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _parse_scopes(value: Any) -> Optional[tuple[str, ...]]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(s, str) and s for s in value):
        return None
    unique = tuple(dict.fromkeys(value))
    return () if len(unique) >= 2 else unique


def _merge_scopes(prev: Optional[HabitEntry], scope: Optional[str]) -> tuple[str, ...]:
    """One workspace stays local; two distinct workspaces (or any unscoped record) become global."""
    if not scope:
        return ()
    if prev is None:
        return (scope,)
    if not prev.scopes:
        return ()
    return prev.scopes if scope in prev.scopes else ()


@dataclass(frozen=True)
class HabitEntry:
    """Validated on-disk record for one recurring short user phrase."""

    text: str
    count: int
    last_seen: float
    accepts: int = 0
    dismisses: int = 0
    ignores: int = 0
    suppressed: bool = False
    rehab: int = 0
    scopes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "text": self.text,
            "count": self.count,
            "last_seen": self.last_seen,
        }
        if self.accepts:
            out["accepts"] = self.accepts
        if self.dismisses:
            out["dismisses"] = self.dismisses
        if self.ignores:
            out["ignores"] = self.ignores
        if self.suppressed:
            out["suppressed"] = True
        if self.rehab:
            out["rehab"] = self.rehab
        if self.scopes:
            out["scopes"] = list(self.scopes)
        return out

    @classmethod
    def parse(cls, row: Any) -> Optional[HabitEntry]:
        if not isinstance(row, dict):
            return None
        text = clean_habit_phrase(row.get("text"))
        count = _nonneg_int(row.get("count"), default=-1)
        last_seen = row.get("last_seen")
        accepts = _nonneg_int(row.get("accepts"), default=0)
        dismisses = _nonneg_int(row.get("dismisses"), default=0)
        ignores = _nonneg_int(row.get("ignores"), default=0)
        rehab = _nonneg_int(row.get("rehab"), default=0)
        suppressed = row.get("suppressed", False)
        scopes = _parse_scopes(row.get("scopes"))
        if (
            not text
            or count is None
            or accepts is None
            or dismisses is None
            or ignores is None
            or rehab is None
            or scopes is None
            or not isinstance(suppressed, bool)
            or not isinstance(last_seen, (int, float))
            or isinstance(last_seen, bool)
        ):
            return None
        if count == 0 and not suppressed:
            return None
        return cls(
            text=text,
            count=count,
            last_seen=float(last_seen),
            accepts=accepts,
            dismisses=dismisses,
            ignores=ignores,
            suppressed=suppressed,
            rehab=rehab,
            scopes=scopes,
        )


def workspace_scope(cwd: Optional[str | Path]) -> Optional[str]:
    """Opaque short hash for a workspace path (never stores raw filesystem paths on disk)."""
    if not cwd:
        return None
    try:
        resolved = str(Path(cwd).resolve())
    except OSError:
        resolved = str(cwd)
    if not resolved:
        return None
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:_SCOPE_HEX_LEN]


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def _acquire_file_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)


def _release_file_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def _locked_store(path: Path) -> Iterator[None]:
    """Serialize read-modify-write across both threads and separate processes."""
    lock_path = path.parent / f".{path.name}{_LOCK_SUFFIX}"
    with _lock_for(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(str(lock_path), flags, 0o600)
        try:
            _acquire_file_lock(fd)
            try:
                yield
            finally:
                _release_file_lock(fd)
        finally:
            os.close(fd)


def habits_path(hermes_home: Optional[Path] = None) -> Path:
    """Per-profile store path (uses the active/bound Hermes home when omitted)."""
    if hermes_home is not None:
        return Path(hermes_home) / _FILENAME
    from hermes_cli.config import get_hermes_home

    return get_hermes_home() / _FILENAME


def _has_credential_shape(phrase: str) -> bool:
    try:
        from gateway.session_prompt_history import _carries_credential
    except ImportError:
        logger.debug("prompt suggestion habits: credential classifier unavailable", exc_info=True)
        return False
    return bool(_carries_credential(phrase))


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
    if phrase[0] in "/![":
        return None
    if "://" in phrase or "@" in phrase or "=" in phrase:
        return None
    if _PATH_LIKE.search(phrase) or _SECRET_PREFIX.search(phrase) or _LONG_OPAQUE_TOKEN.search(phrase):
        return None
    if not any(ch.isalpha() for ch in phrase):
        return None
    if phrase.casefold().rstrip(".!?,") in _FILLER_PHRASES:
        return None
    if _has_credential_shape(phrase):
        return None
    return phrase


def _load_entries(path: Path) -> Optional[dict[str, HabitEntry]]:
    """Return ``{}`` when absent, parsed entries when readable, or ``None`` on read/parse error."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    except Exception:
        logger.debug("prompt suggestion habits: unreadable store %s", path, exc_info=True)
        return None
    entries = raw.get("entries") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return None
    cleaned: dict[str, HabitEntry] = {}
    for key, row in entries.items():
        if not isinstance(key, str):
            continue
        parsed = HabitEntry.parse(row)
        if parsed is not None:
            cleaned[parsed.text.casefold()] = parsed
    return cleaned


def _is_promoted(entry: HabitEntry) -> bool:
    return (
        entry.count >= PROMOTE_MIN_COUNT
        and not entry.suppressed
        and entry.ignores < IGNORE_SUPPRESS_THRESHOLD
    )


def _matches_scope(entry: HabitEntry, scope: Optional[str]) -> bool:
    return not entry.scopes or scope is None or scope in entry.scopes


def _score(entry: HabitEntry, now: float) -> float:
    age_days = max(0.0, (now - entry.last_seen) / 86400.0)
    weight = float(entry.count) + 0.5 * float(entry.accepts)
    return weight / (1.0 + age_days / _HALF_LIFE_DAYS)


def _prune(entries: dict[str, HabitEntry], now: float) -> dict[str, HabitEntry]:
    if len(entries) <= MAX_ENTRIES:
        return entries
    promoted = [(k, e) for k, e in entries.items() if _is_promoted(e)]
    others = [(k, e) for k, e in entries.items() if not _is_promoted(e)]
    promoted.sort(key=lambda item: (_score(item[1], now), item[1].last_seen, item[1].count), reverse=True)
    kept_promoted = promoted[:MAX_PROMOTED]
    other_budget = MAX_ENTRIES - len(kept_promoted)
    others.sort(key=lambda item: (item[1].suppressed, item[1].last_seen), reverse=True)
    kept_others = others[:other_budget]
    return dict(kept_promoted + kept_others)


def _write_entries(path: Path, entries: dict[str, HabitEntry]) -> None:
    payload = json.dumps(
        {"version": _SCHEMA_VERSION, "entries": {k: e.to_dict() for k, e in entries.items()}},
        ensure_ascii=False,
        separators=(",", ":"),
    )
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


def _mutate_store(
    mutator: Callable[[dict[str, HabitEntry], float], bool],
    *,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> bool:
    """Run ``mutator`` under the cross-process lock; fail closed if the store is unreadable."""
    ts = time.time() if now is None else float(now)
    path = habits_path(hermes_home)
    try:
        with _locked_store(path):
            entries = _load_entries(path)
            if entries is None:
                return False
            if not mutator(entries, ts):
                return False
            _write_entries(path, _prune(entries, ts))
        return True
    except Exception:
        logger.debug("prompt suggestion habits: write failed for %s", path, exc_info=True)
        return False


def _apply_user_send(entries: dict[str, HabitEntry], phrase: str, ts: float, scope: Optional[str]) -> bool:
    key = phrase.casefold()
    prev = entries.get(key)
    scopes = _merge_scopes(prev, scope)
    last_seen = max(ts, prev.last_seen) if prev is not None else ts
    if prev is not None and prev.suppressed:
        next_rehab = prev.rehab + 1
        rehabilitated = next_rehab >= REHAB_MIN_COUNT
        entries[key] = HabitEntry(
            text=phrase,
            count=max(prev.count + 1, PROMOTE_MIN_COUNT) if rehabilitated else prev.count + 1,
            last_seen=last_seen,
            accepts=prev.accepts,
            dismisses=0 if rehabilitated else prev.dismisses,
            ignores=0,
            suppressed=not rehabilitated,
            rehab=0 if rehabilitated else next_rehab,
            scopes=scopes,
        )
        return True
    entries[key] = HabitEntry(
        text=phrase,
        count=(prev.count if prev is not None else 0) + 1,
        last_seen=last_seen,
        accepts=prev.accepts if prev is not None else 0,
        dismisses=prev.dismisses if prev is not None else 0,
        ignores=0,
        suppressed=False,
        rehab=0,
        scopes=scopes,
    )
    return True


def _apply_accept(entries: dict[str, HabitEntry], phrase: str, ts: float, scope: Optional[str]) -> bool:
    key = phrase.casefold()
    prev = entries.get(key)
    scopes = _merge_scopes(prev, scope)
    if prev is None:
        entries[key] = HabitEntry(text=phrase, count=1, last_seen=ts, accepts=1, scopes=scopes)
        return True
    entries[key] = HabitEntry(
        text=prev.text,
        count=prev.count,
        last_seen=max(ts, prev.last_seen),
        accepts=prev.accepts + 1,
        dismisses=prev.dismisses,
        ignores=0,
        suppressed=prev.suppressed,
        rehab=prev.rehab,
        scopes=scopes,
    )
    return True


def _apply_ignore(entries: dict[str, HabitEntry], phrase: str, ts: float) -> bool:
    key = phrase.casefold()
    prev = entries.get(key)
    if prev is None or prev.suppressed:
        return False
    next_ignores = min(IGNORE_SUPPRESS_THRESHOLD, prev.ignores + 1)
    if next_ignores == prev.ignores:
        return False
    entries[key] = HabitEntry(
        text=prev.text,
        count=prev.count,
        last_seen=max(ts, prev.last_seen),
        accepts=prev.accepts,
        dismisses=prev.dismisses,
        ignores=next_ignores,
        suppressed=prev.suppressed,
        rehab=prev.rehab,
        scopes=prev.scopes,
    )
    return True


def _apply_dismiss(entries: dict[str, HabitEntry], phrase: str, ts: float) -> bool:
    key = phrase.casefold()
    prev = entries.get(key)
    entries[key] = HabitEntry(
        text=prev.text if prev is not None else phrase,
        count=prev.count if prev is not None else 0,
        last_seen=max(ts, prev.last_seen) if prev is not None else ts,
        accepts=prev.accepts if prev is not None else 0,
        dismisses=(prev.dismisses if prev is not None else 0) + 1,
        ignores=prev.ignores if prev is not None else 0,
        suppressed=True,
        rehab=0,
        scopes=prev.scopes if prev is not None else (),
    )
    return True


def _matches_offer(user_text: str, offered: str) -> bool:
    text, guess = user_text.casefold(), offered.casefold()
    return text == guess or (text.startswith(guess) and not text[len(guess)].isalnum())


def record_user_prompt(
    text: Optional[str],
    *,
    scope: Optional[str] = None,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> bool:
    """Record an eligible user-typed prompt in the profile's habit store."""
    phrase = clean_habit_phrase(text)
    if phrase is None:
        return False
    return _mutate_store(
        lambda entries, ts: _apply_user_send(entries, phrase, ts, scope),
        hermes_home=hermes_home,
        now=now,
    )


def record_suggestion_dismissed(
    text: Optional[str], *, hermes_home: Optional[Path] = None, now: Optional[float] = None
) -> bool:
    """Fast negative feedback (Esc / edit-away): immediately suppress ``text`` from top habits."""
    phrase = clean_habit_phrase(text)
    if phrase is None:
        return False
    return _mutate_store(
        lambda entries, ts: _apply_dismiss(entries, phrase, ts),
        hermes_home=hermes_home,
        now=now,
    )


def record_suggestion_ignored(
    text: Optional[str], *, hermes_home: Optional[Path] = None, now: Optional[float] = None
) -> bool:
    """Soft negative feedback: increment ignore streak on an existing habit entry."""
    phrase = clean_habit_phrase(text)
    if phrase is None:
        return False
    return _mutate_store(
        lambda entries, ts: _apply_ignore(entries, phrase, ts),
        hermes_home=hermes_home,
        now=now,
    )


def record_suggestion_accepted(
    text: Optional[str],
    *,
    scope: Optional[str] = None,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> bool:
    """Positive feedback: confirm an accepted suggestion without inflating raw typed count."""
    phrase = clean_habit_phrase(text)
    if phrase is None:
        return False
    return _mutate_store(
        lambda entries, ts: _apply_accept(entries, phrase, ts, scope),
        hermes_home=hermes_home,
        now=now,
    )


def record_turn_outcome(
    *,
    user_text: Optional[str],
    offered: Optional[str] = None,
    accepted: bool = False,
    scope: Optional[str] = None,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> bool:
    """Atomically settle one turn's user message against the prior suggestion (if any)."""
    sent = clean_habit_phrase(user_text)
    guess = clean_habit_phrase(offered)
    if sent is None and guess is None:
        return False

    def _mutate(entries: dict[str, HabitEntry], ts: float) -> bool:
        changed = False
        if guess is not None:
            raw_sent = (user_text or "").strip()
            taken = bool(raw_sent) and _matches_offer(raw_sent, guess)
            if taken:
                changed |= _apply_accept(entries, guess, ts, scope)
                if sent is not None and sent.casefold() != guess.casefold():
                    changed |= _apply_user_send(entries, sent, ts, scope)
                return changed
            if accepted:
                # Accepted with Tab/Right, then rewritten before sending: fast suppress + learn sent.
                changed |= _apply_dismiss(entries, guess, ts)
            else:
                changed |= _apply_ignore(entries, guess, ts)
        if sent is not None:
            changed |= _apply_user_send(entries, sent, ts, scope)
        return changed

    return _mutate_store(_mutate, hermes_home=hermes_home, now=now)


def top_habits(
    limit: int = DEFAULT_TOP_LIMIT,
    *,
    scope: Optional[str] = None,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> list[str]:
    """Promoted, non-suppressed habits matching ``scope``, ranked by recency-weighted score."""
    if limit <= 0:
        return []
    ts = time.time() if now is None else float(now)
    path = habits_path(hermes_home)
    with _locked_store(path):
        entries = _load_entries(path)
    if not entries:
        return []
    promoted = [row for row in entries.values() if _is_promoted(row) and _matches_scope(row, scope)]
    promoted.sort(key=lambda row: (_score(row, ts), row.last_seen, row.count), reverse=True)
    return [row.text for row in promoted[:limit]]


def list_habits(
    *,
    scope: Optional[str] = None,
    include_suppressed: bool = False,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> list[HabitEntry]:
    """Inspect stored habit entries (promoted first, optionally including suppressed entries)."""
    ts = time.time() if now is None else float(now)
    path = habits_path(hermes_home)
    with _locked_store(path):
        entries = _load_entries(path)
    if not entries:
        return []
    rows = [
        row for row in entries.values()
        if (include_suppressed or not row.suppressed) and _matches_scope(row, scope)
    ]
    rows.sort(key=lambda row: (_is_promoted(row), _score(row, ts), row.last_seen), reverse=True)
    return rows


def clear_habits(*, hermes_home: Optional[Path] = None) -> bool:
    """Explicitly reset the profile's habit store (also recovers from a corrupt file)."""
    path = habits_path(hermes_home)
    try:
        with _locked_store(path):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        return True
    except Exception:
        logger.debug("prompt suggestion habits: clear failed for %s", path, exc_info=True)
        return False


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
