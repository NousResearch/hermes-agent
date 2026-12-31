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
active claims on the same subject as observed under the board lock when the claim
is recorded; it does not lock the subject. Two siblings claiming the same subject
at the same moment serialize on that lock: the first receipt reports no conflict,
the second reports the first.
The active leases and their bounded claim history live in one ``<batch>.claims.json``
register next to the board: the register is the single authoritative store for claims,
so one claim is one atomic register replacement publishing both the live lease and its
history record (the JSONL file holds notes and findings only). The newest claim by an
author on a subject supersedes earlier generations even when its TTL is shorter; a
superseded or expired lease leaves occupancy but stays in the bounded history, and a
damaged lease record fails the whole register closed instead of projecting an empty
board or reissuing its existing ``G<n>`` number.
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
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

# The delegate child whose tool call is running: the tool executor binds the agent it is
# dispatching for, so the delegate_board handler reads the batch id stamped on the child
# instead of expecting a parent object the registry dispatcher never forwards.
_CALLING_CHILD: ContextVar[Any] = ContextVar("delegation_board_calling_child", default=None)


@contextmanager
def calling_child(agent: Any) -> Iterator[None]:
    """Bind *agent* as the delegate child whose tool call runs in this block (and the calls it makes).

    The binding carries no authority of its own: the handler still requires a batch id the
    batch builder stamped on the agent (``_delegation_board_id`` / ``_delegation_id``), so a
    parent or any session outside a delegation batch bound here is refused as before.
    """
    token = _CALLING_CHILD.set(agent)
    try:
        yield
    finally:
        _CALLING_CHILD.reset(token)


def bound_child() -> Any:
    """The delegate child bound to the running tool call, or None outside any binding."""
    return _CALLING_CHILD.get()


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


def _validate_claim_record(record: Any) -> dict[str, Any]:
    """Validate one lease record; a damaged record fails the register closed.

    A claim register with unknown authoritative state is not an empty board: the
    existing ``G<n>`` identity, the occupying author and the lease expiry all come
    from the record, so a record missing any of them must refuse the operation
    instead of being filtered out and letting the next number be allocated from
    the survivors.
    """
    if not isinstance(record, dict):
        raise ValueError(
            "delegate_board claim register is malformed: lease record is not an object"
        )
    number = record.get("n")
    if not isinstance(number, int) or isinstance(number, bool) or number < 1:
        raise ValueError(
            "delegate_board claim register is malformed: lease record has no valid number"
        )
    author = record.get("author")
    if not isinstance(author, str) or not author.strip():
        raise ValueError(
            "delegate_board claim register is malformed: lease record has no author"
        )
    subject = record.get("subject")
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError(
            "delegate_board claim register is malformed: lease record has no subject"
        )
    ts = record.get("ts")
    if not isinstance(ts, str) or _parse_ts(ts) is None:
        raise ValueError(
            "delegate_board claim register is malformed: lease record has no valid timestamp"
        )
    ttl = record.get("ttl_minutes", DEFAULT_CLAIM_TTL_MINUTES)
    if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 1:
        raise ValueError(
            "delegate_board claim register is malformed: lease record has an invalid ttl_minutes"
        )
    return record


def _claim_identity(record: dict[str, Any]) -> tuple[Any, ...]:
    """The identity a lease record carries: its board number plus the values
    that give the number meaning. Two projections naming the same number must
    agree, so the same ``G<n>`` can never refer to two different claims."""
    return (
        record["n"],
        _normalize_author(record["author"]),
        str(record["subject"]).strip(),
        _parse_ts(record["ts"]),
        _claim_ttl(record),
    )


def _read_claim_register(path: Path) -> dict[str, list[dict[str, Any]]]:
    """The claim register: live leases and bounded claim history in one object.

    ``claims`` is current occupancy (one record per lease kept at the last
    admission); ``history`` is the bounded record of every admitted claim, which
    is what readable history projects. Only genuine absence means "no claims".
    An existing register that cannot be read, parsed, or fully validated raises
    instead of projecting an empty occupancy or a partial history, so a caller
    never overwrites live leases or reissues a number it could not see. Row
    validation extends to register consistency: each projection keeps unique
    board numbers, records that overlap between ``claims`` and ``history`` must
    be identical, and a live lease missing from history is accepted only when
    the bounded window really evicted it. Registers written before ``history``
    existed fall back to projecting their leases.
    """
    try:
        with open(path, encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return {"claims": [], "history": []}
    except OSError as exc:
        raise ValueError(f"delegate_board claim register is unreadable: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"delegate_board claim register is malformed: {exc}") from exc
    records = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(records, list):
        raise ValueError("delegate_board claim register is malformed: no claims list")
    claims = [_validate_claim_record(record) for record in records]
    history_raw = data.get("history", records)
    if not isinstance(history_raw, list):
        raise ValueError(
            "delegate_board claim register is malformed: claim history is not a list"
        )
    history = [_validate_claim_record(record) for record in history_raw]
    claims_by_n: dict[int, dict[str, Any]] = {}
    for record in claims:
        if record["n"] in claims_by_n:
            raise ValueError(
                "delegate_board claim register is malformed: duplicate claim "
                f"number G{record['n']} in claims"
            )
        claims_by_n[record["n"]] = record
    history_by_n: dict[int, dict[str, Any]] = {}
    for record in history:
        if record["n"] in history_by_n:
            raise ValueError(
                "delegate_board claim register is malformed: duplicate claim "
                f"number G{record['n']} in claim history"
            )
        history_by_n[record["n"]] = record
    for number, record in claims_by_n.items():
        other = history_by_n.get(number)
        if other is not None:
            if _claim_identity(other) != _claim_identity(record):
                raise ValueError(
                    "delegate_board claim register is malformed: claim "
                    f"G{number} disagrees between claims and history"
                )
            continue
        # A live lease may only be absent from history when the bounded
        # retention window demonstrably trimmed it: history is full and every
        # surviving record is newer. A shorter (or explicitly empty) history
        # contradicting a live claim is not a migration case.
        if not (len(history) >= MAX_ENTRIES and number < min(history_by_n)):
            raise ValueError(
                "delegate_board claim register is malformed: live claim "
                f"G{number} is missing from claim history"
            )
    return {"claims": claims, "history": history}


def _write_claims(
    path: Path,
    claims: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> None:
    tmp = path.with_suffix(".claims.json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump({"claims": claims, "history": history}, handle, ensure_ascii=False)
    os.replace(tmp, path)


def _next_n(entries: list[dict[str, Any]]) -> int:
    numbers = [entry["n"] for entry in entries if isinstance(entry.get("n"), int)]
    return (max(numbers) + 1) if numbers else 1


def _claim_entry(record: dict[str, Any]) -> dict[str, Any]:
    """The board entry one validated claim register record projects into history."""
    return {
        "n": record["n"],
        "ts": record["ts"],
        "author": _normalize_author(record.get("author")),
        "kind": "claim",
        "text": str(record.get("subject", "")).strip(),
        "ttl_minutes": int(_claim_ttl(record).total_seconds() // 60),
    }


def _board_claim_identity(entry: dict[str, Any]) -> tuple[Any, ...]:
    """The identity of a claim-shaped JSONL entry in the normalized form
    ``_claim_identity`` uses for register rows, so a genuine legacy mirror
    compares equal to the register record that superseded it."""
    ttl = entry.get("ttl_minutes", DEFAULT_CLAIM_TTL_MINUTES)
    if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 1:
        raise ValueError(
            f"delegate_board is malformed: claim entry G{entry.get('n')} "
            "has an invalid ttl_minutes"
        )
    return (
        entry.get("n"),
        _normalize_author(entry.get("author")),
        str(entry.get("text", "")).strip(),
        _parse_ts(entry.get("ts")),
        timedelta(minutes=ttl),
    )


def _board_view(
    board: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    history: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """The board-wide logical view: JSONL entries plus the claim history
    projected from the register, sorted by board number and bounded to the
    newest ``MAX_ENTRIES`` entries.

    Board entries are never written for claims (the register is their only
    store), so this projection is the only way a claim appears in
    ``entries``/``search``. The retention boundary applies to the whole logical
    board rather than per store: the JSONL file and the claim history are each
    capped on write, so their union can hold up to twice the cap; list, search
    and post dedup all read this bounded window while number allocation still
    sees every authoritative retained identity state.

    One board number names one identity across both stores. The identity lookup
    is the union of live occupancy and claim history: a live lease the full
    history window legitimately evicted still owns its ``G<n>``, so a
    contradictory JSONL entry under that number fails closed. The lookup never
    widens the projection itself - only history entries are projected into the
    visible window. A legacy JSONL claim entry that mirrors its register row
    (same normalized author, text, timestamp and ttl) is admitted once, through
    the register projection. Any other overlap - a JSONL note or claim sharing
    a number with a register claim, a JSONL claim that disagrees with that row,
    or a duplicate number inside the JSONL file - is contradictory stored state
    and fails closed instead of projecting two ``G<n>`` identities or letting a
    writer rewrite the register over the conflict.
    """
    history_by_n = {record["n"]: record for record in history}
    identity_by_n = {record["n"]: record for record in claims}
    identity_by_n.update(history_by_n)
    seen_board_numbers: set[int] = set()
    for entry in board:
        number = entry.get("n")
        if isinstance(number, int) and not isinstance(number, bool):
            if number in seen_board_numbers:
                raise ValueError(
                    "delegate_board is malformed: duplicate board number "
                    f"G{number} in the board file"
                )
            seen_board_numbers.add(number)

    merged: list[dict[str, Any]] = []
    for entry in board:
        number = entry.get("n")
        record = (
            identity_by_n.get(number)
            if isinstance(number, int) and not isinstance(number, bool)
            else None
        )
        if record is None:
            merged.append(entry)
            continue
        if entry.get("kind") != "claim":
            raise ValueError(
                "delegate_board is malformed: board number "
                f"G{number} is a {entry.get('kind')!r} entry and a claim"
            )
        if _board_claim_identity(entry) != _claim_identity(record):
            raise ValueError(
                "delegate_board is malformed: claim "
                f"G{number} disagrees between the board file and the claim register"
            )
        merged.append(_claim_entry(record))  # genuine legacy mirror, admitted once
    for number, record in history_by_n.items():
        if number not in seen_board_numbers:
            merged.append(_claim_entry(record))
    merged.sort(
        key=lambda entry: entry["n"] if isinstance(entry.get("n"), int) else -1
    )
    return merged[-MAX_ENTRIES:]


def _merged_entries(path: Path, register_path: Path) -> list[dict[str, Any]]:
    """Read the JSONL board and the claim register under the same board lock the
    writers hold, so one list/search snapshot never mixes a board file from
    before a sibling's write with a register from after it."""
    with _locked(path):
        board = _read(path)
        register = _read_claim_register(register_path)
        return _board_view(board, register["claims"], register["history"])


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
        register = _read_claim_register(register_path)
        for entry in _board_view(board, register["claims"], register["history"]):
            if entry.get("kind") == kind and entry.get("text") == body:
                return entry
        issued = register["claims"] + register["history"]
        entry = {
            "n": _next_n(board + issued),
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


def _live_claims(
    records: list[dict[str, Any]], moment: datetime
) -> list[dict[str, Any]]:
    """Claims still inside their TTL, one per (author, subject) pair (latest
    generation wins, then expiry applies), as ``{"subject", "author", "expires"}``
    dicts sorted by subject then author."""
    latest: dict[tuple[str, str], tuple[str, str, datetime]] = {}
    for record in records:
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


def active_claims(
    batch_id: Any, *, now: Optional[datetime] = None, home: Any = None
) -> list[dict[str, Any]]:
    """Claims still inside their TTL from the claim register, one per (author,
    subject) pair (latest generation wins, then expiry applies), as
    ``{"subject", "author", "expires"}`` dicts sorted by subject then author."""
    moment = now or _now()
    return _live_claims(
        _read_claim_register(_claims_path(batch_id, home=home))["claims"], moment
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
        register = _read_claim_register(register_path)
        # Contradictory cross-store state fails closed before a number is
        # allocated or the register is replaced.
        _board_view(board, register["claims"], register["history"])
        records = register["claims"]
        history = register["history"]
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
            "n": _next_n(board + records + history),
            "ts": _iso(moment),
            "author": holder,
            "kind": "claim",
            "text": body,
            "ttl_minutes": ttl,
        }
        lease = {
            "n": entry["n"],
            "author": holder,
            "subject": body,
            "ts": entry["ts"],
            "ttl_minutes": ttl,
        }
        kept.append(lease)
        history.append(lease)
        # The register is the single authoritative store for a claim: this one
        # atomic replacement publishes the live lease, the bounded claim history
        # that readable entries/search project, and the entry's number together.
        _write_claims(register_path, kept, history[-MAX_ENTRIES:])
        # The receipt is an observation of the register this claim just wrote,
        # taken under the same lock: a sibling that claims later is not in it.
        conflicts = [
            held
            for held in _live_claims(kept, moment)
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
