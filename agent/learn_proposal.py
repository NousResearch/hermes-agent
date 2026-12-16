"""Proposal-only staging for learned lessons: exact diffs, approval bound to version + digest.

No tools. Nothing here ever writes a destination; approval hands an immutable change list to a
caller-supplied ``apply`` callback only after every target re-verified. With ``state_dir`` set,
the pending record is kept as a private file there so a slash command in another process (the CLI
talks to the gateway that ran the turn) can approve it; the digest covers the record's content,
so an edited record never approves.

Model JSON (parsed by the caller, validated here)::

    {"lessons": [{"kind": "rule|skill|memory|skip", "destination": "...", "evidence": "...",
                  "reason": "...", "before": "<exact full UTF-8 text, '' for new>",
                  "after": "<exact full UTF-8 text>"}]}

Trust model:

- ``destination`` is an opaque model string. The caller's ``reader(kind, destination)``
  resolves it with trusted logic and returns the current full text, ``None`` when the target
  does not exist yet, or raises (any exception) to refuse it. This module never opens paths.
- The pending record lives only inside :class:`ProposalStore`, keyed by
  :class:`ProposalScope` (session, profile, project). Approval inputs are only
  ``(scope, version, digest)``; the applied changes always come from the stored record.
- ``stage`` (first proposal or a revision) mints a fresh, never-reused version and digest,
  replacing any previous record, so an older digest can never approve, even for repeated
  identical content.
- ``approve`` holds the store lock across record check, re-reading EVERY target, and the
  ``apply`` call, so a concurrent revision cannot slip between verification and apply.
  The record is consumed one-shot; on any failure the user must re-stage.

Usage::

    store = ProposalStore()
    scope = ProposalScope(session_id="s1", profile="default", project="/repo")
    view = store.stage(scope, json.loads(model_text), reader)   # raises ProposalError
    show(view.diffs, view.version, view.digest)                 # exact unified diffs
    store.approve(scope, view.version, view.digest, reader, apply_changes)
    # apply_changes(changes: tuple[StagedChange, ...]) routes each change by kind to the
    # existing gated writer (skill_manage, memory tool, project-rule writer).
"""

from __future__ import annotations

import difflib
import enum
import hashlib
import itertools
import json
import secrets
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from utils import atomic_write_text

MAX_LESSONS = 32
MAX_TEXT_CHARS = 1_000_000
MAX_FIELD_CHARS = 4_000
_FIELDS = ("kind", "destination", "evidence", "reason", "before", "after")


class ProposalError(ValueError):
    """Any refusal: bad model JSON, untrusted/stale target, or a stale/mismatching approval."""


class LessonKind(str, enum.Enum):
    RULE = "rule"
    SKILL = "skill"
    MEMORY = "memory"
    SKIP = "skip"


@dataclass(frozen=True)
class ProposalScope:
    session_id: str
    profile: str
    project: str

    def __post_init__(self) -> None:
        for name in ("session_id", "profile", "project"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ProposalError(f"scope {name} must be a non-empty string")


@dataclass(frozen=True)
class Lesson:
    kind: LessonKind
    destination: str
    evidence: str
    reason: str
    before: str
    after: str


@dataclass(frozen=True)
class StagedChange:
    """One verified write the caller's gated writer may perform (never a ``skip``)."""

    kind: LessonKind
    destination: str
    before: str
    after: str
    creates: bool


@dataclass(frozen=True)
class ProposalView:
    scope: ProposalScope
    version: int
    digest: str
    lessons: tuple[Lesson, ...]
    diffs: tuple[str, ...]  # one exact unified diff per non-skip lesson, same order as changes
    changes: tuple[StagedChange, ...]


Reader = Callable[[LessonKind, str], "str | None"]
Applier = Callable[[tuple[StagedChange, ...]], object]


def _text(value: object, name: str, limit: int) -> str:
    if not isinstance(value, str):
        raise ProposalError(f"{name} must be a string")
    if len(value) > limit:
        raise ProposalError(f"{name} exceeds {limit} characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ProposalError(f"{name} is not valid UTF-8 text") from exc
    return value


def _parse_lesson(item: object, index: int) -> Lesson:
    if not isinstance(item, Mapping) or set(item) != set(_FIELDS):
        raise ProposalError(f"lesson {index} must have exactly the fields {list(_FIELDS)}")
    try:
        kind = LessonKind(item["kind"])
    except ValueError as exc:
        raise ProposalError(f"lesson {index} has an unknown kind") from exc
    destination = _text(item["destination"], f"lesson {index} destination", MAX_FIELD_CHARS)
    if kind is not LessonKind.SKIP and (not destination.strip() or "\x00" in destination):
        raise ProposalError(f"lesson {index} destination must be a non-empty plain string")
    return Lesson(
        kind=kind,
        destination=destination,
        evidence=_text(item["evidence"], f"lesson {index} evidence", MAX_FIELD_CHARS),
        reason=_text(item["reason"], f"lesson {index} reason", MAX_FIELD_CHARS),
        before=_text(item["before"], f"lesson {index} before", MAX_TEXT_CHARS),
        after=_text(item["after"], f"lesson {index} after", MAX_TEXT_CHARS),
    )


def parse_lessons(payload: object) -> tuple[Lesson, ...]:
    """Validate parsed model JSON into lessons; rejects unknown keys and duplicate targets."""
    if not isinstance(payload, Mapping) or set(payload) != {"lessons"}:
        raise ProposalError('payload must be an object with only a "lessons" list')
    items = payload["lessons"]
    if not isinstance(items, list) or len(items) > MAX_LESSONS:
        raise ProposalError(f'"lessons" must be a list of at most {MAX_LESSONS} items')
    lessons = tuple(_parse_lesson(item, i) for i, item in enumerate(items))
    targets = [(x.kind, x.destination) for x in lessons if x.kind is not LessonKind.SKIP]
    if len(targets) != len(set(targets)):
        raise ProposalError("a destination may appear only once per proposal")
    return lessons


def _read_current(reader: Reader, kind: LessonKind, destination: str) -> str | None:
    try:
        current = reader(kind, destination)
    except Exception as exc:  # the trusted resolver refused this destination
        raise ProposalError(f"destination refused: {kind.value} {destination!r}") from exc
    if current is not None and not isinstance(current, str):
        raise ProposalError(f"reader returned a non-text value for {destination!r}")
    return current


def _verify(change: StagedChange, reader: Reader) -> None:
    current = _read_current(reader, change.kind, change.destination)
    matches = current is None if change.creates else current == change.before
    if not matches:
        raise ProposalError(f"target changed since the proposal was made: {change.destination!r}")


def _to_change(lesson: Lesson, reader: Reader) -> StagedChange:
    current = _read_current(reader, lesson.kind, lesson.destination)
    if lesson.before == "" and current is None:
        creates = True
    elif current is not None and current == lesson.before:
        creates = False
    else:
        raise ProposalError(f"'before' is not the exact current text of {lesson.destination!r}")
    if lesson.after == lesson.before:
        raise ProposalError(f"lesson for {lesson.destination!r} changes nothing")
    return StagedChange(lesson.kind, lesson.destination, lesson.before, lesson.after, creates)


def exact_diff(change: StagedChange) -> str:
    """Unified diff of the full texts; marks missing final newlines so no byte is hidden."""
    label = f"{change.kind.value}:{change.destination}"
    lines = difflib.unified_diff(
        change.before.splitlines(keepends=True),
        change.after.splitlines(keepends=True),
        fromfile="/dev/null" if change.creates else f"a/{label}",
        tofile=f"b/{label}",
    )
    out = []
    for line in lines:
        out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def _digest(scope: ProposalScope, version: int, nonce: str, lessons: tuple[Lesson, ...]) -> str:
    body = {
        "scope": [scope.session_id, scope.profile, scope.project],
        "version": version,
        "nonce": nonce,
        "lessons": [[x.kind.value, x.destination, x.evidence, x.reason, x.before, x.after] for x in lessons],
    }
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _Record:
    view: ProposalView
    nonce: str


class ProposalStore:
    """Private per-scope pending proposals. One live proposal per scope; versions never reused."""

    def __init__(self, state_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._records: dict[ProposalScope, _Record] = {}
        self._versions = itertools.count(1)
        self._dir = state_dir

    # -- persistence (state_dir set): one private file per session, versions kept across consumes --
    def _file(self, session_id: str) -> Path:
        assert self._dir is not None
        return self._dir / (hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32] + ".json")

    def _read_file(self, session_id: str) -> dict:
        try:
            data = json.loads(self._file(session_id).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _load(self, scope: ProposalScope) -> _Record | None:
        if self._dir is None:
            return self._records.get(scope)
        data = self._read_file(scope.session_id).get("record")
        if not isinstance(data, dict) or data.get("scope") != [scope.session_id, scope.profile, scope.project]:
            return None
        try:
            lessons = parse_lessons({"lessons": data["lessons"]})
            changes = tuple(StagedChange(x.kind, x.destination, x.before, x.after, x.before == "")
                            for x in lessons if x.kind is not LessonKind.SKIP)
            view = ProposalView(scope, int(data["version"]), str(data["digest"]), lessons,
                                tuple(exact_diff(c) for c in changes), changes)
            return _Record(view, str(data["nonce"]))
        except (KeyError, TypeError, ValueError):
            return None

    def _store(self, scope: ProposalScope, record: _Record | None) -> None:
        if self._dir is None:
            if record is None:
                self._records.pop(scope, None)
            else:
                self._records[scope] = record
            return
        body: dict = {"last_version": self._read_file(scope.session_id).get("last_version", 0), "record": None}
        if record is not None:
            v = record.view
            body["last_version"] = v.version
            body["record"] = {"scope": [scope.session_id, scope.profile, scope.project], "version": v.version,
                              "digest": v.digest, "nonce": record.nonce,
                              "lessons": [{f: (x.kind.value if f == "kind" else getattr(x, f)) for f in _FIELDS}
                                          for x in v.lessons]}
        self._dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self._file(scope.session_id), json.dumps(body, ensure_ascii=False), mode=0o600)

    def _next_version(self, scope: ProposalScope) -> int:
        if self._dir is None:
            return next(self._versions)
        last = self._read_file(scope.session_id).get("last_version", 0)
        return (last if isinstance(last, int) else 0) + 1

    def scope_for_session(self, session_id: str) -> ProposalScope | None:
        """The scope of the session's pending proposal (persisted stores), for a slash command."""
        with self._lock:
            if self._dir is None:
                return next((s for s in self._records if s.session_id == session_id), None)
            data = self._read_file(session_id).get("record")
            raw = data.get("scope") if isinstance(data, dict) else None
            try:
                return ProposalScope(*raw) if isinstance(raw, list) and len(raw) == 3 else None
            except (TypeError, ProposalError):
                return None

    def stage(self, scope: ProposalScope, payload: object, reader: Reader) -> ProposalView:
        """Stage a new proposal or a revision; always invalidates the scope's previous one."""
        with self._lock:
            version = self._next_version(scope)
            self._store(scope, None)  # a failed revision still kills the old approval
            lessons = parse_lessons(payload)
            changes = tuple(_to_change(x, reader) for x in lessons if x.kind is not LessonKind.SKIP)
            nonce = secrets.token_hex(16)
            view = ProposalView(
                scope=scope,
                version=version,
                digest=_digest(scope, version, nonce, lessons),
                lessons=lessons,
                diffs=tuple(exact_diff(c) for c in changes),
                changes=changes,
            )
            self._store(scope, _Record(view, nonce))
            return view

    def pending(self, scope: ProposalScope) -> ProposalView | None:
        with self._lock:
            record = self._load(scope)
            return record.view if record else None

    def discard(self, scope: ProposalScope) -> bool:
        with self._lock:
            had = self._load(scope) is not None
            self._store(scope, None)
            return had

    def approve(self, scope: ProposalScope, version: int, digest: str, reader: Reader, apply: Applier) -> tuple[StagedChange, ...]:
        """Verify version, digest and every target, then call ``apply`` once, under the lock."""
        with self._lock:
            record = self._load(scope)
            if record is None:
                raise ProposalError("no pending proposal for this session/profile/project")
            view = record.view
            if version != view.version:
                raise ProposalError(f"stale approval: version {version} is not current ({view.version})")
            expected = _digest(scope, view.version, record.nonce, view.lessons)
            given = digest.encode("utf-8", "replace") if isinstance(digest, str) else b""
            if not secrets.compare_digest(given, view.digest.encode()) or view.digest != expected:
                raise ProposalError("approval digest does not match the reviewed proposal")
            for change in view.changes:
                _verify(change, reader)
            self._store(scope, None)  # one-shot: consumed before any write is attempted
            if view.changes:
                apply(view.changes)
            return view.changes
