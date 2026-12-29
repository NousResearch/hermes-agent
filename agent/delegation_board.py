"""Shared context board for one ``delegate_task`` batch.

Sibling children of the same delegate_task call only talk to the parent (and only
in their final summary). A batch that shares one JSONL board under
``<home>/delegation-boards/<batch>.jsonl`` lets every worker post findings,
read what the siblings posted, and claim a subject before working on it. ``home``
is the dispatching parent's profile home (pinned on the children at build time), so
every child of the batch reads the same file even when its own execution runs
under a routed profile scope.

Entries are numbered ``G<n>`` for the life of the board (numbers are never reused
after the oldest entries are dropped at the 1000-entry cap). Writes are guarded by
an advisory file lock so parallel children in one process do not lose each other's
entries.

Claims are advisory. A claim records intent and the receipt lists other siblings'
active claims on the same subject; it does not lock the subject, and two siblings
claiming at the same moment both succeed and both see the other as a conflict.
The active leases live in a bounded ``<batch>.claims.json`` register next to the
board: the register is the single authoritative store for claims, so one claim is
one atomic register replacement and the readable history projects those entries
from it (the JSONL file holds notes and findings only). The newest claim by an
author on a subject supersedes earlier generations even when its TTL is shorter.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Iterator, Optional

from hermes_constants import get_hermes_home

MAX_TEXT_CHARS = 500
MAX_ENTRIES = 1000
MAX_ACTIVE_CLAIMS = 1000
DEFAULT_CLAIM_TTL_MINUTES = 30
KINDS = ("note", "finding", "claim")

try:  # POSIX advisory locks; Windows falls back to the in-process lock only.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

_THREAD_LOCK = threading.Lock()


def _board_dir(home: Any = None) -> Path:
    base = Path(home) if home is not None else get_hermes_home()
    return base / "delegation-boards"


def _sanitize_batch_id(batch_id: Any) -> str:
    raw = str(batch_id or "").strip()
    clean = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in raw)
    if not clean or clean in (".", ".."):
        raise ValueError("delegation board batch id is required")
    return clean


def board_path(batch_id: Any, *, home: Any = None) -> Path:
    """Path of the JSONL board file for ``batch_id`` under ``home`` (default ambient)."""
    return _board_dir(home) / f"{_sanitize_batch_id(batch_id)}.jsonl"


def _claims_path(batch_id: Any, *, home: Any = None) -> Path:
    return _board_dir(home) / f"{_sanitize_batch_id(batch_id)}.claims.json"


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def _parse_ts(value: Any) -> Optional[datetime]:
    try:
        moment = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment


@contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Serialize read-modify-write access to one board file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    with _THREAD_LOCK:
        handle = open(lock_path, "a+", encoding="utf-8")
        try:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def _read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # corrupt line: keep the rest of the board readable
            if isinstance(entry, dict) and isinstance(entry.get("text"), str):
                entries.append(entry)
    return entries


def _write(path: Path, entries: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.writelines(
            json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries
        )
    os.replace(tmp, path)


def _read_claims(path: Path) -> list[dict[str, Any]]:
    """The claim register: one record per active lease (author, subject, ts, ttl).

    Only genuine absence means "no active claims". An existing register that cannot
    be read or parsed raises instead of projecting an empty occupancy, so a caller
    never overwrites live leases it could not see.
    """
    try:
        with open(path, encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise ValueError(f"delegate_board claim register is unreadable: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"delegate_board claim register is malformed: {exc}") from exc
    records = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(records, list):
        raise ValueError("delegate_board claim register is malformed: no claims list")
    return [record for record in records if isinstance(record, dict)]


def _write_claims(path: Path, claims: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(".claims.json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"claims": claims}, handle, ensure_ascii=False)
    os.replace(tmp, path)


def _next_n(entries: list[dict[str, Any]]) -> int:
    numbers = [entry["n"] for entry in entries if isinstance(entry.get("n"), int)]
    return (max(numbers) + 1) if numbers else 1


def _claim_entry(record: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The board entry a claim register record projects into history.

    Records written before claim numbers landed carry no ``n`` and project to
    ``None``; their lease still counts for occupancy and conflicts.
    """
    number = record.get("n")
    subject = record.get("subject")
    ts = record.get("ts")
    if (
        not isinstance(number, int)
        or isinstance(number, bool)
        or not isinstance(subject, str)
        or not subject.strip()
        or not isinstance(ts, str)
        or not ts
    ):
        return None
    return {
        "n": number,
        "ts": ts,
        "author": _normalize_author(record.get("author")),
        "kind": "claim",
        "text": subject,
        "ttl_minutes": int(_claim_ttl(record).total_seconds() // 60),
    }


def _merged_entries(path: Path, register_path: Path) -> list[dict[str, Any]]:
    """Readable history: JSONL entries plus the claims projected from the register.

    Claims are never written to the JSONL board, so this projection is the only
    way they appear in ``entries``/``search``; it reads the same register that
    ``active_claims`` does, which keeps readable history and live occupancy one
    truth even when a register write is the only write a claim performs.
    """
    board = _read(path)
    projected = [
        entry
        for entry in (_claim_entry(record) for record in _read_claims(register_path))
        if entry is not None
    ]
    if not projected:
        return board
    in_board = {entry.get("n") for entry in board if entry.get("kind") == "claim"}
    merged = board + [entry for entry in projected if entry["n"] not in in_board]
    return sorted(
        merged,
        key=lambda entry: entry["n"] if isinstance(entry.get("n"), int) else -1,
    )


def _normalize_text(text: Any, *, what: str = "text") -> str:
    body = str(text or "").strip()
    if not body:
        raise ValueError(f"delegate_board {what} is required")
    return body[:MAX_TEXT_CHARS]


def _normalize_author(author: Any) -> str:
    return str(author or "").strip()[:120]


def entry_label(entry: dict[str, Any]) -> str:
    """Render an entry's board id (``G<n>``)."""
    return f"G{entry.get('n', 0)}"


def _append(path: Path, entries: list[dict[str, Any]], entry: dict[str, Any]) -> None:
    entries.append(entry)
    _write(path, entries[-MAX_ENTRIES:])


def post(
    text: Any,
    *,
    batch_id: Any,
    author: Any = "",
    kind: str = "note",
    home: Any = None,
) -> dict[str, Any]:
    """Append a ``note``/``finding``/``claim`` entry; identical (kind, text) returns
    the existing entry instead of a duplicate. Text is capped at 500 characters."""
    if kind not in KINDS:
        raise ValueError(f"delegate_board kind must be one of {KINDS}, got {kind!r}")
    body = _normalize_text(text)
    path = board_path(batch_id, home=home)
    register_path = _claims_path(batch_id, home=home)
    with _locked(path):
        board = _read(path)
        for entry in board:
            if entry.get("kind") == kind and entry.get("text") == body:
                return entry
        records = _read_claims(register_path)
        entry = {
            "n": _next_n(board + records),
            "ts": _iso(_now()),
            "author": _normalize_author(author),
            "kind": kind,
            "text": body,
        }
        _append(path, board, entry)
        return entry


def entries(batch_id: Any, limit: int = 50, *, home: Any = None) -> list[dict[str, Any]]:
    """The last ``limit`` entries on the board, oldest first (newest last)."""
    if limit <= 0:
        return []
    merged = _merged_entries(
        board_path(batch_id, home=home), _claims_path(batch_id, home=home)
    )
    return merged[-min(int(limit), MAX_ENTRIES) :]


def search(
    batch_id: Any, query: Any, limit: int = 50, *, home: Any = None
) -> list[dict[str, Any]]:
    """Entries whose text contains every whitespace-separated ``query`` term
    (case-insensitive substring); the last ``limit`` matches, newest last."""
    terms = [term.casefold() for term in str(query or "").split() if term.strip()]
    if not terms or limit <= 0:
        return []
    merged = _merged_entries(
        board_path(batch_id, home=home), _claims_path(batch_id, home=home)
    )
    matches = [
        entry
        for entry in merged
        if all(term in entry.get("text", "").casefold() for term in terms)
    ]
    return matches[-min(int(limit), MAX_ENTRIES) :]


def _claim_ttl(record: dict[str, Any]) -> timedelta:
    value = record.get("ttl_minutes", DEFAULT_CLAIM_TTL_MINUTES)
    try:
        minutes = int(value)
    except (TypeError, ValueError):
        minutes = DEFAULT_CLAIM_TTL_MINUTES
    return timedelta(minutes=max(1, minutes))


def _claim_key(record: dict[str, Any]) -> tuple[str, str]:
    author = _normalize_author(record.get("author")).casefold()
    subject = str(record.get("subject", record.get("text", ""))).strip().casefold()
    return author, subject


def _claim_expires(record: dict[str, Any]) -> Optional[datetime]:
    posted = _parse_ts(record.get("ts"))
    if posted is None:
        return None
    return posted + _claim_ttl(record)


def active_claims(
    batch_id: Any, *, now: Optional[datetime] = None, home: Any = None
) -> list[dict[str, Any]]:
    """Claims still inside their TTL from the claim register, one per (author,
    subject) pair (latest generation wins, then expiry applies), as
    ``{"subject", "author", "expires"}`` dicts sorted by subject then author."""
    moment = now or _now()
    latest: dict[tuple[str, str], tuple[str, str, datetime]] = {}
    for record in _read_claims(_claims_path(batch_id, home=home)):
        subject = str(record.get("subject", "")).strip()
        author = _normalize_author(record.get("author"))
        expires = _claim_expires(record)
        key = _claim_key(record)
        if not subject or not key[0] or expires is None:
            continue
        latest[key] = (subject, author, expires)
    return sorted(
        (
            {"subject": subject, "author": author, "expires": _iso(expires)}
            for subject, author, expires in latest.values()
            if expires > moment
        ),
        key=lambda item: (item["subject"].casefold(), item["author"].casefold()),
    )


def claim(
    batch_id: Any,
    subject: Any,
    author: Any,
    ttl_minutes: int = DEFAULT_CLAIM_TTL_MINUTES,
    *,
    home: Any = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Record a claim on ``subject`` by ``author`` and return ``(entry, conflicts)``
    where ``conflicts`` lists the still-active claims on the same subject held by
    other authors. Claiming again supersedes the author's earlier claim on that
    subject (latest generation wins, even when the new TTL is shorter)."""
    if isinstance(ttl_minutes, bool):
        raise ValueError("delegate_board ttl_minutes must be a positive integer")
    try:
        ttl = int(ttl_minutes)
    except (TypeError, ValueError) as exc:
        raise ValueError("delegate_board ttl_minutes must be a positive integer") from exc
    if ttl <= 0:
        raise ValueError("delegate_board ttl_minutes must be a positive integer")
    holder = _normalize_author(author)
    if not holder:
        raise ValueError("delegate_board claim needs an author")
    body = _normalize_text(subject, what="subject")
    path = board_path(batch_id, home=home)
    register_path = _claims_path(batch_id, home=home)
    moment = _now()
    key = (holder.casefold(), body.casefold())
    with _locked(path):
        board = _read(path)
        records = _read_claims(register_path)
        kept: list[dict[str, Any]] = []
        for record in records:
            if _claim_key(record) == key:
                continue  # superseded by this claim generation
            expires = _claim_expires(record)
            if expires is not None and expires > moment:
                kept.append(record)
        if len(kept) >= MAX_ACTIVE_CLAIMS:
            raise ValueError(
                f"delegate_board claim register is full ({MAX_ACTIVE_CLAIMS} live claims); "
                "wait for a claim to expire before claiming another subject"
            )
        entry = {
            "n": _next_n(board + records),
            "ts": _iso(moment),
            "author": holder,
            "kind": "claim",
            "text": body,
            "ttl_minutes": ttl,
        }
        kept.append(
            {
                "n": entry["n"],
                "author": holder,
                "subject": body,
                "ts": entry["ts"],
                "ttl_minutes": ttl,
            }
        )
        # The register is the single authoritative store for a claim: this one
        # atomic replacement publishes both the lease and its history entry.
        _write_claims(register_path, kept)
    conflicts = [
        held
        for held in active_claims(batch_id, now=moment, home=home)
        if held["subject"].casefold() == body.casefold()
        and held["author"].casefold() != holder.casefold()
    ]
    return entry, conflicts


__all__ = [
    "DEFAULT_CLAIM_TTL_MINUTES",
    "KINDS",
    "MAX_ACTIVE_CLAIMS",
    "MAX_ENTRIES",
    "MAX_TEXT_CHARS",
    "active_claims",
    "board_path",
    "claim",
    "entries",
    "entry_label",
    "post",
    "search",
]
