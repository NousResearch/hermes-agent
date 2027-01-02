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
- **Durability:** unreadable/corrupt stores fail closed on writes without overwriting disk,
  read-only homes degrade cleanly to empty habit lists, and a bounded cross-process file lock
  serializes read-modify-write across concurrent sessions.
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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

_FILENAME = "prompt_suggestion_habits.json"
_LOCK_SUFFIX = ".lock"
_SCHEMA_VERSION = 2
MAX_ENTRIES = 256
MAX_PROMOTED = 192  # Up to 192 promoted habits; remaining 64 split between suppressed & candidates.
MAX_SUPPRESSED = 32  # Reserves at least 32 slots for one-hit candidates so learning never stalls.
PROMOTE_MIN_COUNT = 2
IGNORE_SUPPRESS_THRESHOLD = 2
REHAB_MIN_COUNT = 2
DEFAULT_TOP_LIMIT = 8
_MIN_CHARS = 2
_MAX_CHARS = 80
_MAX_WORDS = 10
_HALF_LIFE_DAYS = 7.0
_SCOPE_HEX_LEN = 12
_LOCK_TIMEOUT_SECONDS = 0.5
_LOCK_POLL_SECONDS = 0.01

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
    if prev is None or (prev.count == 0 and prev.accepts == 0):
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


def _try_lock_nonblocking(fd: int) -> bool:
    if os.name == "nt":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _acquire_file_lock(fd: int, *, timeout: float = _LOCK_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + max(0.0, timeout)
    while not _try_lock_nonblocking(fd):
        if time.monotonic() >= deadline:
            raise TimeoutError("prompt suggestion habits lock timed out")
        time.sleep(_LOCK_POLL_SECONDS)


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
    """Serialize read-modify-write across both threads and separate processes with a bounded wait."""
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


def _read_entries_locked(path: Path) -> Optional[dict[str, HabitEntry]]:
    """Read entries under the store lock; degrade cleanly to None when the lock/home is unwritable."""
    try:
        with _locked_store(path):
            return _load_entries(path)
    except (OSError, TimeoutError):
        logger.debug("prompt suggestion habits: lock/read unavailable for %s", path, exc_info=True)
        return None


def _is_promoted(entry: HabitEntry) -> bool:
    return (
        entry.count >= PROMOTE_MIN_COUNT
        and not entry.suppressed
        and entry.ignores < IGNORE_SUPPRESS_THRESHOLD
    )


def _matches_scope(entry: HabitEntry, scope: Optional[str], *, include_all_when_none: bool = False) -> bool:
    if not entry.scopes:
        return True
    if scope is None:
        return include_all_when_none
    return scope in entry.scopes


def _score(entry: HabitEntry, now: float) -> float:
    age_days = max(0.0, (now - entry.last_seen) / 86400.0)
    weight = float(entry.count) + 0.5 * float(entry.accepts)
    return weight / (1.0 + age_days / _HALF_LIFE_DAYS)


def _prune(entries: dict[str, HabitEntry], now: float) -> dict[str, HabitEntry]:
    if len(entries) <= MAX_ENTRIES:
        return entries
    promoted = [(k, e) for k, e in entries.items() if _is_promoted(e)]
    suppressed = [(k, e) for k, e in entries.items() if e.suppressed]
    candidates = [(k, e) for k, e in entries.items() if not _is_promoted(e) and not e.suppressed]
    promoted.sort(key=lambda item: (_score(item[1], now), item[1].last_seen, item[1].count), reverse=True)
    kept_promoted = promoted[:MAX_PROMOTED]
    suppressed.sort(key=lambda item: item[1].last_seen, reverse=True)
    kept_suppressed = suppressed[:MAX_SUPPRESSED]
    candidate_budget = MAX_ENTRIES - len(kept_promoted) - len(kept_suppressed)
    candidates.sort(key=lambda item: item[1].last_seen, reverse=True)
    kept_candidates = candidates[:candidate_budget]
    return dict(kept_promoted + kept_suppressed + kept_candidates)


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
    if prev is None:
        entries[key] = HabitEntry(text=phrase, count=1, last_seen=ts, scopes=scopes)
        return True
    last_seen = max(ts, prev.last_seen)
    if prev.suppressed:
        next_rehab = prev.rehab + 1
        rehabilitated = next_rehab >= REHAB_MIN_COUNT
        entries[key] = replace(
            prev,
            text=phrase,
            count=max(prev.count + 1, PROMOTE_MIN_COUNT) if rehabilitated else prev.count + 1,
            last_seen=last_seen,
            dismisses=0 if rehabilitated else prev.dismisses,
            ignores=0,
            suppressed=not rehabilitated,
            rehab=0 if rehabilitated else next_rehab,
            scopes=scopes,
        )
        return True
    entries[key] = replace(
        prev,
        text=phrase,
        count=prev.count + 1,
        last_seen=last_seen,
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
    entries[key] = replace(
        prev,
        last_seen=max(ts, prev.last_seen),
        accepts=prev.accepts + 1,
        ignores=0,
        scopes=scopes,
    )
    return True


def _apply_ignore(entries: dict[str, HabitEntry], phrase: str, scope: Optional[str]) -> bool:
    key = phrase.casefold()
    prev = entries.get(key)
    if prev is None or prev.suppressed:
        return False
    if scope is not None and prev.scopes and scope not in prev.scopes:
        return False
    next_ignores = min(IGNORE_SUPPRESS_THRESHOLD, prev.ignores + 1)
    if next_ignores == prev.ignores:
        return False
    # Keep prev.last_seen intact so ignoring an old habit never boosts its recency score.
    entries[key] = replace(prev, ignores=next_ignores)
    return True


def _apply_dismiss(entries: dict[str, HabitEntry], phrase: str, ts: float, scope: Optional[str]) -> bool:
    key = phrase.casefold()
    prev = entries.get(key)
    if prev is None:
        entries[key] = HabitEntry(text=phrase, count=0, last_seen=ts, dismisses=1, suppressed=True)
        return True
    if scope is not None and prev.scopes and scope not in prev.scopes:
        return False
    entries[key] = replace(
        prev,
        last_seen=max(ts, prev.last_seen),
        dismisses=prev.dismisses + 1,
        suppressed=True,
        rehab=0,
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
    text: Optional[str],
    *,
    scope: Optional[str] = None,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> bool:
    """Fast negative feedback (Esc / edit-away): immediately suppress ``text`` from top habits."""
    phrase = clean_habit_phrase(text)
    if phrase is None:
        return False
    return _mutate_store(
        lambda entries, ts: _apply_dismiss(entries, phrase, ts, scope),
        hermes_home=hermes_home,
        now=now,
    )


def record_suggestion_ignored(
    text: Optional[str],
    *,
    scope: Optional[str] = None,
    hermes_home: Optional[Path] = None,
    now: Optional[float] = None,
) -> bool:
    """Soft negative feedback: increment ignore streak on an existing habit entry."""
    phrase = clean_habit_phrase(text)
    if phrase is None:
        return False
    return _mutate_store(
        lambda entries, _ts: _apply_ignore(entries, phrase, scope),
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
    """Atomically settle one turn's user message against the prior suggestion (if any).

    ``accepted=True`` means a composer reported an explicit Tab/Right acceptance for ``offered``.
    When ``accepted=False``, even a hand-typed message matching ``offered`` is recorded as a genuine
    user send so typed phrases still gain count and can rehabilitate after dismissal.
    """
    sent = clean_habit_phrase(user_text)
    guess = clean_habit_phrase(offered)
    if sent is None and guess is None:
        return False

    def _mutate(entries: dict[str, HabitEntry], ts: float) -> bool:
        changed = False
        if guess is not None:
            raw_sent = (user_text or "").strip()
            taken = bool(raw_sent) and _matches_offer(raw_sent, guess)
            if accepted:
                if taken:
                    changed |= _apply_accept(entries, guess, ts, scope)
                    if sent is not None and sent.casefold() != guess.casefold():
                        changed |= _apply_user_send(entries, sent, ts, scope)
                    return changed
                # Accepted with Tab/Right, then rewritten before sending: suppress + learn sent.
                changed |= _apply_dismiss(entries, guess, ts, scope)
            elif not taken:
                changed |= _apply_ignore(entries, guess, scope)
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
    """Promoted, non-suppressed habits matching ``scope`` (or global-only when ``scope`` is None)."""
    if limit <= 0:
        return []
    ts = time.time() if now is None else float(now)
    entries = _read_entries_locked(habits_path(hermes_home))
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
    """Inspect stored habit entries (all scopes when ``scope`` is None)."""
    ts = time.time() if now is None else float(now)
    entries = _read_entries_locked(habits_path(hermes_home))
    if not entries:
        return []
    rows = [
        row for row in entries.values()
        if (include_suppressed or not row.suppressed)
        and _matches_scope(row, scope, include_all_when_none=True)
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
