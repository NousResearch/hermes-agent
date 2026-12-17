"""Which sources solved a repeated task: a profile-scoped history of verified and wrong outcomes.

Each record ties a normalized task label (``"weekly sales report"``) to a source (URL, dataset
path, repository) with one outcome:

* ``verified`` — the output built from this source was checked and held up;
* ``wrong`` — an explicit correction: the source gave obsolete or incorrect material;
* ``unavailable`` — a transient failure (timeout, 5xx). Kept for display, never scored, so an
  outage alone neither recommends nor blacklists a source.

Evidence decays with a half-life, so a source that was right a year ago does not outrank one
verified last week. Corrections weigh more than confirmations. A *revoked* source is never
suggested, and URL tools refuse it through :func:`revoked_url_rule` (wired into the website
policy), so revocation means "do not access", not just "do not recommend".
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

OUTCOMES = ("verified", "wrong", "unavailable")
HALF_LIFE_DAYS = 30.0
_OUTCOME_WEIGHT = {"verified": 1.0, "wrong": -2.0, "unavailable": 0.0}
_DB_NAME = "source_history.db"
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, task TEXT NOT NULL, "
    "source TEXT NOT NULL, outcome TEXT NOT NULL, note TEXT, ts REAL NOT NULL)",
    "CREATE INDEX IF NOT EXISTS events_task ON events(task)",
    "CREATE TABLE IF NOT EXISTS revoked (source TEXT PRIMARY KEY, note TEXT, ts REAL NOT NULL)",
)


def normalize_task(task: str) -> str:
    return re.sub(r"\s+", " ", (task or "").strip().lower())


def normalize_source(source: str) -> str:
    """Lowercase scheme/host, drop fragments and trailing slashes; paths and ids pass through."""
    value = (source or "").strip()
    if "://" not in value:
        return value.rstrip("/") or value
    parts = urlsplit(value)
    path = parts.path.rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def _db_path(home: Optional[Path] = None) -> Path:
    return Path(home or get_hermes_home()) / _DB_NAME


def _connect(home: Optional[Path] = None) -> sqlite3.Connection:
    path = _db_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10)
    for stmt in _SCHEMA:
        conn.execute(stmt)
    return conn


def record(task: str, source: str, outcome: str, note: str = "", *,
           now: Optional[float] = None, home: Optional[Path] = None) -> None:
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}")
    task_key, source_key = normalize_task(task), normalize_source(source)
    if not task_key or not source_key:
        raise ValueError("task and source are required")
    with closing(_connect(home)) as conn, conn:
        conn.execute("INSERT INTO events (task, source, outcome, note, ts) VALUES (?, ?, ?, ?, ?)",
                     (task_key, source_key, outcome, note or None, now or time.time()))


def revoke(source: str, note: str = "", *, now: Optional[float] = None,
           home: Optional[Path] = None) -> str:
    key = normalize_source(source)
    if not key:
        raise ValueError("source is required")
    with closing(_connect(home)) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO revoked (source, note, ts) VALUES (?, ?, ?)",
                     (key, note or None, now or time.time()))
    return key


def restore(source: str, *, home: Optional[Path] = None) -> bool:
    with closing(_connect(home)) as conn, conn:
        return conn.execute("DELETE FROM revoked WHERE source = ?",
                            (normalize_source(source),)).rowcount > 0


def revoked_sources(home: Optional[Path] = None) -> set[str]:
    if not _db_path(home).exists():
        return set()
    with closing(_connect(home)) as conn:
        return {row[0] for row in conn.execute("SELECT source FROM revoked")}


def _covers(rule: str, candidate: str) -> bool:
    """A revoked URL covers itself and everything beneath it; a bare host covers that host."""
    if "://" not in rule:
        host = (urlsplit(candidate).hostname or "") if "://" in candidate else ""
        return candidate == rule or (bool(host) and (host == rule or host.endswith("." + rule)))
    return candidate == rule or candidate.startswith((rule + "/", rule + "?"))


def revoked_rule_for(source: str, home: Optional[Path] = None) -> Optional[str]:
    candidate = normalize_source(source)
    return next((rule for rule in sorted(revoked_sources(home)) if _covers(rule, candidate)), None)


def revoked_url_rule(url: str) -> Optional[str]:
    """The revocation covering ``url`` in the active profile; an unreadable history fails open with a
    warning, matching the website policy's own config-error handling."""
    try:
        return revoked_rule_for(url)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Source history unreadable; revocations not applied: %s", exc)
        return None


@dataclass
class SourceStanding:
    source: str
    score: float = 0.0
    verified: int = 0
    wrong: int = 0
    unavailable: int = 0
    last_verified: Optional[float] = None
    revoked: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if self.revoked:
            return "revoked"
        if self.score > 0:
            return "reliable"
        if self.score < 0:
            return "avoid"
        return "transient" if self.unavailable and not (self.verified or self.wrong) else "no evidence"


def standings(task: str, *, now: Optional[float] = None,
              home: Optional[Path] = None) -> list[SourceStanding]:
    """Per-source standing for ``task``, best first. Revoked sources sort last."""
    task_key, now = normalize_task(task), now or time.time()
    if not _db_path(home).exists():
        return []
    with closing(_connect(home)) as conn:
        rows = conn.execute("SELECT source, outcome, note, ts FROM events WHERE task = ? ORDER BY ts",
                            (task_key,)).fetchall()
        revoked = {r[0] for r in conn.execute("SELECT source FROM revoked")}
    by_source: dict[str, SourceStanding] = {}
    for source, outcome, note, ts in rows:
        entry = by_source.setdefault(source, SourceStanding(source))
        age_days = max(0.0, (now - ts) / 86400.0)
        entry.score += _OUTCOME_WEIGHT.get(outcome, 0.0) * math.pow(0.5, age_days / HALF_LIFE_DAYS)
        setattr(entry, outcome, getattr(entry, outcome) + 1)
        if outcome == "verified":
            entry.last_verified = ts
        if note:
            entry.notes.append(note)
    for entry in by_source.values():
        entry.revoked = any(_covers(rule, entry.source) for rule in revoked)
    return sorted(by_source.values(),
                  key=lambda e: (e.revoked, -e.score, -(e.last_verified or 0.0)))


def suggest(task: str, *, now: Optional[float] = None,
            home: Optional[Path] = None) -> Optional[SourceStanding]:
    """The source to start from: positive decayed evidence, not revoked; None when nothing qualifies."""
    return next((s for s in standings(task, now=now, home=home) if s.verdict == "reliable"), None)
