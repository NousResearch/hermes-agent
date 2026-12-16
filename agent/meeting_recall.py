"""Durable meeting boundaries and the recall policy over them (WORK-043).

Recording a meeting is not consent to retrieve it from an unrelated chat. This module tags a session as
meeting-derived and answers whether its content may be recalled into another session. It owns policy and storage
only; its callers are ``tools.meeting_ingest`` (marks a session before a meeting tool serves it content),
``tools.session_search_tool`` (automatic discovery asks ``can_recall``) and ``agent.memory_manager`` /
``agent.background_review`` (automatic memory skips ``is_meeting`` sessions).

Storage. A tag is one ``state_meta`` row in the session's own profile store, keyed
``meeting_recall:v1:<sha256(session id)>:<sha256(tag)>`` with a JSON value of three SHA-256 digests (meeting id,
workspace, profile home key). No meeting id, workspace name, title or transcript text is stored. Rows are only ever
added: nothing here deletes or overwrites one, so a tag is monotonic. Two different tags on one lineage (a lost race,
or a copied store) never pick a winner: every read fails closed on them.

Lineage. A session inherits every tag of its ancestors through ``parent_session_id`` (compression continuations,
branches and delegated subagents), and a mark made after a branch still reaches it. A child row also receives
copies of its lineage's tag rows in the transaction that creates it (the store's ``carry_meeting_tags``), so a
child holding copied meeting content stays tagged after a supported delete or retire nulls its parent edge. A
``/new``-style reset child starts a new conversation: it copies nothing and stops the walk.

Profile. The tag carries the digest of the store's profile home key; ``can_recall`` requires it to equal the store
it reads from. A ``state.db`` copied into another profile (clone, restore elsewhere, moved home) therefore keeps its
sessions tagged but denies same-meeting recall until re-marked there. Two profiles using the same meeting id never
match: each store holds its own rows and its own profile digest.

Policy. ``meetings.recall`` in the store's profile ``config.yaml``: ``off`` (default) or ``same_meeting``. It is read
only for a tagged source; untagged sessions are unaffected by this module.

Facades. ``store`` is a ``persistence_assembly.Persistence`` handle (or the bound store it forwards to) or a
``hermes_state.SessionDB``. Lookups never write. ``mark_meeting`` and ``is_meeting`` raise on store failure;
``can_recall`` returns False on any failure (it is a gate).
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, NamedTuple, Optional

from persistence.conversation.sessions import meeting_tag_session_prefix

logger = logging.getLogger(__name__)

__all__ = [
    "RECALL_OFF",
    "RECALL_SAME_MEETING",
    "MeetingTagConflict",
    "can_recall",
    "inherit_meeting",
    "is_meeting",
    "mark_meeting",
]

RECALL_OFF = "off"
RECALL_SAME_MEETING = "same_meeting"

_MAX_ID_LEN = 512
# A compression chain is one row per segment; this bounds a corrupt (cyclic or absurd) lineage, never a real one.
_MAX_LINEAGE = 4096


class MeetingTagConflict(ValueError):
    """The session (or an ancestor) already carries a different meeting tag, or a racing mark left two."""


class _Tag(NamedTuple):
    meeting: str
    workspace: str
    profile: str


def _sha(kind: str, value: str) -> str:
    return hashlib.sha256(f"{kind}\0{value}".encode()).hexdigest()


def _checked_id(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > _MAX_ID_LEN:
        raise ValueError(f"{name} must be a non-empty string of at most {_MAX_ID_LEN} characters")
    if any(ch < " " or ch == "\x7f" for ch in value):
        raise ValueError(f"{name} must not contain control characters")
    return value


_session_prefix = meeting_tag_session_prefix


def _tag_key(session_id: str, tag: _Tag) -> str:
    return _session_prefix(session_id) + _sha("tag", "\0".join(tag))


# ── facade adapters ─────────────────────────────────────────────────────────


def _meta_rows(store: Any, prefix: str) -> list[tuple[str, str]]:
    meta = getattr(store, "state_meta", None)
    if meta is not None:
        return [(entry.key, entry.value) for entry in meta.list_prefix(prefix)]
    if callable(getattr(store, "list_meta_prefix", None)):
        return list(store.list_meta_prefix(prefix))
    raise TypeError(f"meeting_recall needs a persistence store or SessionDB, not {type(store).__name__}")


def _meta_set(store: Any, key: str, value: str) -> None:
    meta = getattr(store, "state_meta", None)
    if meta is not None:
        meta.set(key, value)
    elif callable(getattr(store, "set_meta", None)):
        store.set_meta(key, value)
    else:
        raise TypeError(f"meeting_recall needs a persistence store or SessionDB, not {type(store).__name__}")


def _session_link(store: Any, session_id: str) -> Optional[tuple[Optional[str], bool]]:
    """``(parent id, is reset child)`` for a stored session, ``None`` when there is no such row."""
    sessions = getattr(store, "sessions", None)
    if sessions is not None:
        record = sessions.get(session_id)
        if record is None:
            return None
        from persistence.conversation.sessions import SessionLineageKind

        parent = record.parent_session_id or record.branched_from
        return (str(parent) if parent else None), record.lineage_kind is SessionLineageKind.RESET
    if callable(getattr(store, "get_session", None)):
        row = store.get_session(session_id)
        if row is None:
            return None
        parent = row.get("parent_session_id") or row.get("_branched_from")
        return (str(parent) if parent else None), bool(row.get("_reset_from"))
    raise TypeError(f"meeting_recall needs a persistence store or SessionDB, not {type(store).__name__}")


def _profile_scope(store: Any) -> Any:
    scope = getattr(store, "scope", None)
    if scope is None:  # hermes_state.SessionDB keeps its Persistence handle privately
        scope = getattr(getattr(store, "_store", None), "scope", None)
    if scope is None or not getattr(scope, "hermes_home_key", None):
        raise TypeError(f"meeting_recall cannot resolve the profile of {type(store).__name__}")
    return scope


# ── tag reads ───────────────────────────────────────────────────────────────


def _own_tags(store: Any, session_id: str) -> set[_Tag]:
    tags: set[_Tag] = set()
    for _key, value in _meta_rows(store, _session_prefix(session_id)):
        try:
            cell = json.loads(value)
            tags.add(_Tag(str(cell["m"]), str(cell["w"]), str(cell["p"])))
        except (ValueError, TypeError, KeyError):
            # An unreadable tag row still marks the session: a sentinel no real tag equals keeps it denied.
            tags.add(_Tag("?", "?", "?"))
    return tags


def _ancestry(store: Any, session_id: str) -> list[str]:
    """*session_id* and its ancestors up to a reset boundary, nearest first. Raises ``LookupError`` for an
    unbounded lineage."""
    chain: list[str] = []
    current: Optional[str] = session_id
    while current and current not in chain:
        if len(chain) >= _MAX_LINEAGE:
            raise LookupError(f"session lineage longer than {_MAX_LINEAGE} rows")
        chain.append(current)
        link = _session_link(store, current)
        if link is None:
            break
        parent, reset = link
        current = None if reset else parent
    return chain


def _lineage_tags(store: Any, session_id: str) -> set[_Tag]:
    """Every tag on *session_id* and its ancestors up to a reset boundary."""
    tags: set[_Tag] = set()
    for sid in _ancestry(store, session_id):
        tags |= _own_tags(store, sid)
    return tags


# ── public API ──────────────────────────────────────────────────────────────


def mark_meeting(store: Any, session_id: str, *, meeting_id: str, workspace: str) -> None:
    """Tag *session_id* in *store* as content of meeting *meeting_id* in *workspace*, durably.

    Idempotent for the same meeting and workspace; raises ``MeetingTagConflict`` when the session or an ancestor is
    already tagged differently (tags are never replaced), ``ValueError`` for a bad id, ``LookupError`` for a session
    the store does not hold, and the store's own errors (read-only store, unavailable, ...) unchanged.
    """
    _checked_id("session_id", session_id)
    tag = _Tag(
        _sha("meeting", _checked_id("meeting_id", meeting_id)),
        _sha("workspace", _checked_id("workspace", workspace)),
        _sha("profile", _profile_scope(store).hermes_home_key),
    )
    if _session_link(store, session_id) is None:
        raise LookupError(f"no session {session_id!r} in this store")
    existing = _lineage_tags(store, session_id)
    if existing - {tag}:
        raise MeetingTagConflict("session is already tagged with a different meeting, workspace or profile")
    _meta_set(store, _tag_key(session_id, tag), json.dumps({"m": tag.meeting, "w": tag.workspace, "p": tag.profile}))
    if _lineage_tags(store, session_id) != {tag}:
        raise MeetingTagConflict("a concurrent mark left a different meeting tag on this session")


def is_meeting(store: Any, session_id: str) -> bool:
    """True when *session_id* or an ancestor (through compaction, branch or delegation) is meeting-tagged.
    Read-only; raises on store failure."""
    if not session_id:
        return False
    owner_lookup = getattr(store, "meeting_lineage_tagged", None)
    if callable(owner_lookup):  # a managed worker's store: its owner answers over the same lineage and tags
        return bool(owner_lookup(session_id))
    return bool(_lineage_tags(store, session_id))


def delegation_cleared(store: Any, parent_id: str, child_id: str | None) -> bool:
    """Require a successful restriction transfer before handing off a stored child result."""
    if not child_id or store is None or not parent_id:
        return True  # no persisted handoff
    try:
        inherit_meeting(store, parent_id, from_session_id=child_id)
    except Exception:
        logger.exception("Meeting restriction transfer failed; withholding child result")
        return False
    return True


def inherit_meeting(store: Any, session_id: str, *, from_session_id: str) -> bool:
    """Copy every tag of *from_session_id*'s lineage onto *session_id* itself, before *session_id* receives its
    content (a delegation parent reading a child's summary). Lineage runs child-to-parent, so without this a parent
    holding a meeting child's summary stays untagged; owning the rows keeps it tagged after the child is removed.

    Returns whether any tag was carried. Rows are only added, so a receiver tagged differently ends up with two
    tags, which every read treats as closed. A managed worker's store asks its owner (``inherit_meeting_tags``).
    Raises on any store failure: callers withhold the content rather than hand it over untagged.
    """
    if not from_session_id or from_session_id == session_id:
        return False
    _checked_id("session_id", session_id)
    owner_copy = getattr(store, "inherit_meeting_tags", None)
    if callable(owner_copy):
        return bool(owner_copy(session_id, from_session_id))
    tags = _lineage_tags(store, from_session_id)
    if tags and _session_link(store, session_id) is None:
        raise LookupError(f"no session {session_id!r} in this store")
    for tag in tags:
        _meta_set(store, _tag_key(session_id, tag), json.dumps({"m": tag.meeting, "w": tag.workspace, "p": tag.profile}))
    return bool(tags)


def recall_policy(store: Any) -> str:
    """``meetings.recall`` of *store*'s profile; ``off`` when unset, invalid or unreadable."""
    try:
        from gateway.config_loader import read_yaml_layers
        from hermes_cli.config_schema import MeetingsSection

        config = read_yaml_layers(_profile_scope(store).profile_dir, local_file=True)
        return MeetingsSection.from_config(config).recall
    except Exception:  # health: allow BLE001 -- any unreadable policy is the closed default
        logger.debug("meetings.recall unreadable; treating as off", exc_info=True)
        return RECALL_OFF


def can_recall(store: Any, session_id: str, *, current_session_id: Optional[str] = None) -> bool:
    """May content of source *session_id* surface in *current_session_id* (search snippets, automatic recall)?

    Untagged source: True. The current session itself or one of its own ancestors (a compression predecessor or
    the session it branched from, whose transcript it already carries): True under any policy, since that is the
    same conversation, not an unrelated chat. Other tagged sources: True only when the current session carries
    exactly the same single tag (meeting, workspace and this store's profile) AND the profile sets
    ``meetings.recall: same_meeting``. Any store failure, conflicting tags or missing current session: False.
    Read-only.
    """
    try:
        source = _lineage_tags(store, session_id) if session_id else set()
        if not source:
            return True
        if not current_session_id or len(source) != 1:
            return False
        (tag,) = source
        if tag.profile != _sha("profile", _profile_scope(store).hermes_home_key):
            return False
        if session_id in _ancestry(store, current_session_id):
            return True
        if _lineage_tags(store, current_session_id) != source:
            return False
    except Exception:  # health: allow BLE001 -- a recall gate fails closed on any store or shape error
        logger.debug("meeting recall check failed; denying", exc_info=True)
        return False
    return recall_policy(store) == RECALL_SAME_MEETING
