"""Session rows: lifecycle, titles, model config, flags, deletion and listings.

Every verb is one synchronous call on the store of the handle's profile; no verb takes a scope. Times are epoch-second floats as the store keeps them. Expected negatives stay typed returns (a missing row reads ``None``, empty or ``False``); ``ValueError`` is for input shape only. Deletion is retirement: a deleted id is never creatable again (``create`` raises :class:`persistence.RetiredSessionError`), and the delete verbs refuse a target with live ledger work (``AuthorityRefusal('session_busy')``) or unknown work (:class:`persistence.UnknownExecution`).

The delete and archive verbs return the ids they removed or newly archived; the caller runs the post-commit work (the ``on_session_delete`` hook, retired media, transcript files) through ``session_retention``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Protocol, Sequence, TypeAlias, runtime_checkable

from ..authority.vocabulary import OwnerRule
from ..core.errors import Conflict, TransientStoreError
from ..core.identity import JsonValue, SessionId
from .search import SenderScope

__all__ = [
    "ACTIVITY_DESCRIPTION_MAX",
    "ACTIVITY_PROVENANCES",
    "ACTIVITY_PROVENANCE_UNKNOWN",
    "AUTOMATIC_END_REASONS",
    "AUTO_LOAD_SCAFFOLD_PREFIX",
    "BOUNDARY_END_REASONS",
    "CANONICAL_BOT_CHAT_TITLE",
    "COMPACT_EXCLUDED_COLUMNS",
    "END_REASON_ADOPTED",
    "END_REASON_COMPRESSION",
    "END_REASON_ORPHANED_COMPRESSION",
    "END_REASON_SESSION_RESET",
    "ERROR_FINISH_REASONS",
    "INTERNAL_LISTING_SOURCES",
    "LOCAL_CHAT_PREFIX",
    "MAX_TITLE_LENGTH",
    "NO_RECENCY",
    "ONBOARDING_RUN_KEY",
    "PREVIEW_MAX_CHARS",
    "PROVIDER_OUTAGE_PREFIX",
    "RECENT_BROWSE_CANDIDATE_CAP",
    "RECENT_BROWSE_LINEAGE_CAP",
    "RECOVERABLE_END_REASONS",
    "RETAG_GATE_PREFIX",
    "RETAG_SOURCE_FROM",
    "RETAG_SOURCE_TO",
    "RUNTIME_LOCK_KEY",
    "SESSION_CHANGES_MAX_SPAN",
    "SESSION_ROW_COLUMNS",
    "SKILL_SCAFFOLD_PREFIX",
    "YOLO_KEY",
    "ArchiveChange",
    "BotChatHead",
    "CanonicalTitleLocked",
    "CronRunEntry",
    "CronRunIdentity",
    "DeclaredScopeIdentity",
    "DeleteManyOutcome",
    "LiveListingFacts",
    "LiveListingRow",
    "NewSession",
    "OnboardingAdvance",
    "OnboardingEvent",
    "OnboardingStep",
    "PendingAdmissionRef",
    "PickerFacts",
    "PickerRoot",
    "PickerSegment",
    "RecentBrowseQuery",
    "RecentBrowseTimeout",
    "RecentSessionEntry",
    "ReplaceSessionConfig",
    "RosterSession",
    "RosterSessions",
    "RosterWorker",
    "RuntimeLock",
    "SessionChangeMark",
    "SessionCountQuery",
    "SessionCwdUsage",
    "SessionEdge",
    "SessionExists",
    "SessionFacetEntry",
    "SessionLifecycleStatus",
    "SessionLineageKind",
    "SessionListChanges",
    "SessionListEntry",
    "SessionListKey",
    "SessionListPage",
    "SessionListRow",
    "SessionOrder",
    "SessionQuery",
    "SessionRecencyEntry",
    "SessionRecord",
    "SessionRepository",
    "SessionTitleRef",
    "SessionWindow",
    "SkillScaffoldedSession",
    "TitleConflict",
    "TitleSource",
    "bound_activity_description",
    "check_paged_query",
    "continues_by_compression",
    "is_automatic_end_reason",
    "is_corrupt_model_config",
    "is_explicit_close_reason",
    "normalize_activity_provenance",
    "parse_model_config",
    "path_text",
    "repo_root_text",
    "sanitize_title",
    "session_yolo_enabled",
    "workspace_key",
]

# ── vocabulary ─────────────────────────────────────────────────────────────

#: Accidental end reasons recovery treats as resumable; an intentional reset may overwrite them.
RECOVERABLE_END_REASONS: frozenset[str] = frozenset(
    {"agent_close", "ws_orphan_reap", "superseded_by_resume", "startup_orphan_reap"}
)

#: End stamps written by automatic cleanup; a writer that proves liveness may clear them.
AUTOMATIC_END_REASONS: frozenset[str] = RECOVERABLE_END_REASONS | frozenset(
    {"tui_shutdown", "ws_disconnect", "idle_timeout", "lru_evict"}
)

#: The end reason that makes a later child a compression continuation.
END_REASON_COMPRESSION = "compression"

#: The reason ``promote_to_reset`` stamps by default.
END_REASON_SESSION_RESET = "session_reset"

#: The reason a donor segment of a lineage adoption is ended with (outside the recoverable set).
END_REASON_ADOPTED = "adopted_by_profile"

#: The reason the orphaned-continuation repair ends a row with.
END_REASON_ORPHANED_COMPRESSION = "orphaned_compression"

#: Reset boundaries plus CLI ``new_session``: deliberate conversation boundaries no reopen clears.
BOUNDARY_END_REASONS: frozenset[str] = frozenset(
    {END_REASON_SESSION_RESET, "session_switch", "idle", "daily", "suspended", "resume_pending_expired", "new_session"}
)

#: Sources every human session picker leaves out (workers, tool integrations, one-shot runs).
INTERNAL_LISTING_SOURCES = ("kanban", "tool", "oneshot")

#: Maximum sanitized title length; a longer title is a ``ValueError``.
MAX_TITLE_LENGTH = 100

#: Bot Mode's canonical chat title: a hidden row holding it keeps it (its title is its identity).
CANONICAL_BOT_CHAT_TITLE = "Bot Chat"

#: The chat-id prefix of a locally created session.
LOCAL_CHAT_PREFIX = "local-"

#: State-meta key prefix of the once-per-root gate ``retag_worker_sessions`` records (prefix plus the normalized root).
RETAG_GATE_PREFIX = "kanban_worker_source_retagged:"

#: State-meta key prefix of a chat's provider-outage records (``agent/provider_outage_budget.py``): prefix, session id,
#: ``:``, then a colon-free route digest. A session delete drops the chat's records.
PROVIDER_OUTAGE_PREFIX = "provider_outage:"
RETAG_SOURCE_FROM = "cli"
RETAG_SOURCE_TO = "kanban"

#: The ``model_config`` key ``set_runtime_lock`` writes and ``update_model`` drops.
RUNTIME_LOCK_KEY = "browser_model_lock"

#: The ``sessions`` columns in table order: the leading keys of every session row dict the store serves.
SESSION_ROW_COLUMNS: tuple[str, ...] = (
    "id", "runtime_revision", "runtime_generation", "source", "created_source", "user_id", "session_key", "chat_id",
    "chat_type", "thread_id", "display_name", "origin_json", "expiry_finalized", "model", "model_config",
    "system_prompt", "system_prompt_hash", "parent_session_id", "started_at", "ended_at", "end_reason",
    "message_count", "tool_call_count", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
    "reasoning_tokens", "cwd", "git_branch", "git_repo_root", "git_metadata_generation", "billing_provider",
    "billing_base_url", "billing_mode", "estimated_cost_usd", "actual_cost_usd", "cost_status", "cost_source",
    "pricing_version", "title", "title_source", "last_activity_at", "last_activity_description",
    "last_activity_provenance", "turn_started_at", "api_call_count", "handoff_state", "handoff_platform", "handoff_error",
    "compression_failure_cooldown_until", "compression_failure_error", "compression_fallback_streak",
    "compression_ineffective_count", "compression_recovery_deadline", "compression_overload_streak", "compression_count",
    "profile_name",
    "transport_profile", "rewind_count", "archived", "auto_archived", "pinned", "hidden", "last_read_at",
    "tool_names", "transcript_revision", "prompt_cache_clock", "project_id",
)

#: The columns a ``compact_rows`` listing does not read.
COMPACT_EXCLUDED_COLUMNS: frozenset[str] = frozenset({"system_prompt", "system_prompt_hash", "git_metadata_generation"})

#: The ``model_config`` key of the YOLO flag.
YOLO_KEY = "yolo_mode"

#: The ``model_config`` key holding a chat's first-run onboarding run (``session_rules.onboarding_flow``'s record).
ONBOARDING_RUN_KEY = "onboarding_run"

#: Finish reasons of a last transcript row that classify the session ``ERROR``.
ERROR_FINISH_REASONS: frozenset[str] = frozenset({"error", "agent_error", "content_filter"})

#: Heads of a first user turn that was a ``/skill`` expansion or a gateway skill auto-load.
SKILL_SCAFFOLD_PREFIX = "[IMPORTANT: The user has invoked the "
AUTO_LOAD_SCAFFOLD_PREFIX = '[IMPORTANT: The "'

#: Maximum character length of a browse preview before the trailing ``...`` ellipsis.
PREVIEW_MAX_CHARS = 60

#: Ceilings of the bounded recent browse.
RECENT_BROWSE_CANDIDATE_CAP = 2048
RECENT_BROWSE_LINEAGE_CAP = 8192

#: Activity labels: the description cap and the provenance vocabulary (anything else stores as unknown).
ACTIVITY_DESCRIPTION_MAX = 120
ACTIVITY_PROVENANCE_UNKNOWN = "unknown"
ACTIVITY_PROVENANCES: frozenset[str] = frozenset(
    {
        ACTIVITY_PROVENANCE_UNKNOWN,
        "agent.compression",
        "agent.compression_timeout",
        "agent.compression_cooldown",
        "agent.compression_turnhold",
    }
)


def is_automatic_end_reason(reason: object) -> bool:
    """Whether ``reason`` is an automatic-cleanup end stamp."""
    return isinstance(reason, str) and reason in AUTOMATIC_END_REASONS


def is_explicit_close_reason(reason: Optional[str]) -> bool:
    """Whether the end stamp of an ended row is one ``reopen_if_explicitly_closed`` clears: not automatic, not compression, not a boundary (a ``None`` reason counts as explicit)."""
    return not is_automatic_end_reason(reason) and reason != END_REASON_COMPRESSION and reason not in BOUNDARY_END_REASONS


def bound_activity_description(description: Optional[str]) -> str:
    """The stored activity description: stripped and clamped to :data:`ACTIVITY_DESCRIPTION_MAX` with an ellipsis."""
    text = (description or "").strip()
    if len(text) <= ACTIVITY_DESCRIPTION_MAX:
        return text
    return text[: ACTIVITY_DESCRIPTION_MAX - 1] + "…"


def normalize_activity_provenance(provenance: Optional[str]) -> str:
    """The stored provenance: a member of :data:`ACTIVITY_PROVENANCES`, else unknown."""
    value = (provenance or "").strip()
    return value if value in ACTIVITY_PROVENANCES else ACTIVITY_PROVENANCE_UNKNOWN


def workspace_key(row: Mapping[str, Any]) -> Optional[str]:
    """Workspace grouping key of a session row: the git repo root, else the cwd, else ``None``."""
    return (row.get("git_repo_root") or "").strip() or (row.get("cwd") or "").strip() or None


def path_text(path: Any) -> Any:
    """A folder path as a ``sessions`` row stores it. A name that is not valid UTF-8 reaches Python as lone
    surrogates, which SQLite cannot bind: each becomes U+FFFD plus its code (``caf\\udce9`` -> ``caf\ufffdDCE9``), so
    two such folders never share one text (``-c`` and ``prune --cwd`` select by it). Any other path is unchanged."""
    if not isinstance(path, str) or path.isascii():
        return path
    return re.sub("[\ud800-\udfff]", lambda m: f"\ufffd{ord(m[0]):04X}", path)


def repo_root_text(cwd: str, root: Optional[str]) -> str:
    """The git root to record for *cwd*, or ``""``. Git probes decode with ``errors="replace"``, which merges
    folder names that are not valid UTF-8, so such a root identifies no single repo."""
    root = (root or "").strip()
    return "" if "\ufffd" in root and path_text(cwd) != cwd else root


def parse_model_config(raw: Any) -> dict[str, Any]:
    """Tolerant ``model_config`` decode: JSON text or a mapping becomes a dict copy; anything else ``{}``."""
    if isinstance(raw, str) and raw.strip():
        try:
            raw = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def is_corrupt_model_config(raw: Any) -> bool:
    """Whether a stored ``model_config`` cell is non-blank text that does not decode as JSON (a strict reader refuses it); ``None``, blank text and JSON that is not an object are not corrupt."""
    if not isinstance(raw, str) or not raw.strip():
        return False
    try:
        json.loads(raw)
    except (ValueError, RecursionError):
        return True
    return False


def session_yolo_enabled(model_config: Any) -> bool:
    """The persisted YOLO flag of a session's ``model_config``; ``False`` on any parse failure."""
    return bool(parse_model_config(model_config).get(YOLO_KEY))


_TITLE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_TITLE_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TITLE_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff\ufffc\ufff9-\ufffb]")


def sanitize_title(title: Optional[str]) -> Optional[str]:
    """The stored form of a title, or ``None`` when nothing printable remains.

    Lone surrogates become U+FFFD; ASCII controls (except tab, newline, return) and zero-width, bidi, object-replacement and interlinear code points are removed; whitespace runs collapse and the ends strip. A cleaned title longer than :data:`MAX_TITLE_LENGTH` raises ``ValueError``.
    """
    if not title:
        return None
    cleaned = _TITLE_INVISIBLE_RE.sub("", _TITLE_CONTROL_RE.sub("", _TITLE_SURROGATE_RE.sub("\ufffd", title)))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    if len(cleaned) > MAX_TITLE_LENGTH:
        raise ValueError(f"Title too long ({len(cleaned)} chars, max {MAX_TITLE_LENGTH})")
    return cleaned


# ── errors ─────────────────────────────────────────────────────────────────


class TitleConflict(Conflict, ValueError):
    """Another session holds the title; nothing written. ``holder`` is that session."""

    def __init__(self, title: str, holder: SessionId) -> None:
        self.title = title
        self.holder = holder
        super().__init__("session_title", title)
        self.args = (f"Title '{title}' is already in use by session {holder}",)


class CanonicalTitleLocked(Conflict, ValueError):
    """A user rename of the hidden canonical Bot Chat; nothing written."""

    def __init__(self, session_id: SessionId) -> None:
        self.session_id = session_id
        super().__init__("session", str(session_id))
        self.args = (
            "This is the bot's canonical Bot Chat — its name is its identity, and renaming it would orphan "
            "the conversation. To start fresh, create a new bot instead.",
        )


class SessionExists(Conflict):
    """``create_exclusive`` addressed an id that already has a row; nothing written. ``existing`` is that row."""

    code = "session_exists"

    def __init__(self, existing: SessionRecord) -> None:
        self.existing = existing
        super().__init__("session", str(existing.session_id))
        self.args = ("Session already exists",)


class RecentBrowseTimeout(TransientStoreError, TimeoutError):
    """``list_recent_sessions`` ran past its deadline; nothing returned. Classified by its text, like the store's ``TimeoutError``."""

    cause = "unknown"


# ── records ────────────────────────────────────────────────────────────────


class SessionLineageKind(Enum):
    """The fork marker a child carries in ``model_config`` (``_delegate_from``, ``_branched_from``, ``_reset_from``)."""

    NONE = "none"
    DELEGATE = "delegate"
    BRANCH = "branch"
    RESET = "reset"


class TitleSource(Enum):
    """Title provenance, lowest to highest authority."""

    DERIVED = "derived"
    LLM = "llm"
    USER = "user"


class SessionOrder(Enum):
    """Listing order: ``started_at`` or the lineage's last activity, newest first."""

    STARTED_AT = "started_at"
    LAST_ACTIVE = "last_active"


class SessionLifecycleStatus(Enum):
    """What a session's last transcript row says about its turn."""

    EMPTY = "empty"
    COMPLETE = "complete"
    INTERRUPTED = "interrupted"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class NewSession:
    """Creation command. ``lineage_kind`` writes its fork marker naming ``parent_session_id``; ``origin`` is the stored ``origin_json``; ``profile_name`` stamps the owner (``None`` stamps the store's own profile). There is no ``git_branch``: a row gets one only by inheriting its parent's, or later through ``update_cwd`` / ``publish_git_metadata``."""

    session_id: SessionId
    source: str
    model: Optional[str] = None
    cwd: Optional[str] = None
    parent_session_id: Optional[SessionId] = None
    lineage_kind: SessionLineageKind = SessionLineageKind.NONE
    session_key: Optional[str] = None
    chat_id: Optional[str] = None
    chat_type: Optional[str] = None
    thread_id: Optional[str] = None
    user_id: Optional[str] = None
    git_repo_root: Optional[str] = None
    model_config: Optional[Mapping[str, JsonValue]] = None
    system_prompt: Optional[str] = None
    display_name: Optional[str] = None
    origin: Optional[Mapping[str, JsonValue]] = None
    transport_profile: Optional[str] = None
    profile_name: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("NewSession.session_id must be non-empty")
        if not self.source:
            raise ValueError("NewSession.source must be non-empty")
        if self.lineage_kind is not SessionLineageKind.NONE and not self.parent_session_id:
            raise ValueError(f"lineage_kind {self.lineage_kind.value!r} requires parent_session_id")


@dataclass(frozen=True, slots=True)
class SessionRecord:
    """One full ``sessions`` row. ``system_prompt`` and ``tool_pin`` are the resolved snapshots, except that ``tool_pin`` is resolved only in ``get``: listing, cron and title reads carry its unresolved content hash, so ``tool_pin`` is ``None`` there; ``origin`` is the parsed ``origin_json``; ``lineage_kind``, ``reset_from`` and ``branched_from`` are read from the ``model_config`` markers; a stored ``model_config`` cell that does not decode reads ``{}`` with ``model_config_corrupt`` set. Counter columns (``int`` as every verb writes them) carry the stored cell as read, never coerced: a damaged row's text or real cell reads as stored. ``model_config_json``, ``origin_json`` and ``tool_names`` are the stored cells as the read returned them (``tool_names`` is the resolved pin text on ``get``, the content hash elsewhere).

    ``as_session_row()`` emits the store's session row dict: every column of :data:`SESSION_ROW_COLUMNS` in order with its stored cell (flags as ``0``/``1``, ``title_source`` as its stored string), then ``_reset_from`` and ``_branched_from`` when the config names them.
    """

    session_id: SessionId
    source: str
    created_source: Optional[str]
    user_id: Optional[str]
    session_key: Optional[str]
    chat_id: Optional[str]
    chat_type: Optional[str]
    thread_id: Optional[str]
    display_name: Optional[str]
    origin: Optional[Mapping[str, JsonValue]]
    expiry_finalized: bool
    model: Optional[str]
    model_config: Mapping[str, JsonValue]
    system_prompt: Optional[str]
    system_prompt_hash: Optional[str]
    parent_session_id: Optional[SessionId]
    lineage_kind: SessionLineageKind
    reset_from: Optional[SessionId]
    branched_from: Optional[SessionId]
    started_at: float
    ended_at: Optional[float]
    end_reason: Optional[str]
    message_count: int
    tool_call_count: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    api_call_count: int
    estimated_cost_usd: Optional[float]
    actual_cost_usd: Optional[float]
    billing_provider: Optional[str]
    billing_base_url: Optional[str]
    billing_mode: Optional[str]
    cost_status: Optional[str]
    cost_source: Optional[str]
    pricing_version: Optional[str]
    cwd: Optional[str]
    git_branch: Optional[str]
    git_repo_root: Optional[str]
    git_metadata_generation: int
    title: Optional[str]
    title_source: Optional[TitleSource]
    last_activity_at: Optional[float]
    last_activity_description: Optional[str]
    last_activity_provenance: Optional[str]
    handoff_state: Optional[str]
    handoff_platform: Optional[str]
    handoff_error: Optional[str]
    compression_failure_cooldown_until: Optional[float]
    compression_failure_error: Optional[str]
    compression_fallback_streak: int
    compression_ineffective_count: int
    compression_recovery_deadline: Optional[float]
    compression_overload_streak: int
    compression_count: int
    profile_name: Optional[str]
    transport_profile: Optional[str]
    rewind_count: int
    archived: bool
    auto_archived: bool
    pinned: bool
    hidden: bool
    last_read_at: Optional[float]
    tool_pin: Optional[JsonValue]
    transcript_revision: int
    runtime_revision: int
    runtime_generation: int
    #: The session the fork marker names (``None`` for ``SessionLineageKind.NONE``); a continuation that inherited a marker names the original origin.
    lineage_origin_id: Optional[SessionId] = None
    model_config_corrupt: bool = False
    model_config_json: Optional[str] = None
    origin_json: Optional[str] = None
    tool_names: Optional[str] = None
    #: The stored prompt-cache clock, the JSON text of the last applied usage delta that carried one (``None`` when none did).
    prompt_cache_clock: Optional[str] = None
    #: Explicit tri-state project membership: ``None`` (folder-infer), ``""`` (explicitly detached), or a project id.
    project_id: Optional[str] = None
    #: Durable message row id of the last inherited message copied when this branch was created (0 if empty).
    fork_after_row_id: Optional[int] = None
    #: Epoch seconds the running turn started; ``None`` while idle, on an ended row, and on a store without the column.
    turn_started_at: Optional[float] = None

    def as_session_row(self) -> dict[str, JsonValue]:
        return {**self._row_cells(), **self._marker_cells()}

    def _row_cells(self, *, compact: bool = False) -> dict[str, JsonValue]:
        """The stored cells in table order; ``compact`` leaves out :data:`COMPACT_EXCLUDED_COLUMNS`."""
        cells: dict[str, JsonValue] = {
            "id": str(self.session_id),
            "origin_json": self.origin_json,
            "expiry_finalized": int(self.expiry_finalized),
            "model_config": self.model_config_json,
            "title_source": None if self.title_source is None else self.title_source.value,
            "archived": int(self.archived),
            "auto_archived": int(self.auto_archived),
            "pinned": int(self.pinned),
            "hidden": int(self.hidden),
            "tool_names": self.tool_names,
        }
        return {
            column: cells[column] if column in cells else getattr(self, column)
            for column in SESSION_ROW_COLUMNS
            if not (compact and column in COMPACT_EXCLUDED_COLUMNS)
        }

    def _marker_cells(self) -> dict[str, JsonValue]:
        markers: dict[str, JsonValue] = {
            key: value for key, value in (("_reset_from", self.reset_from), ("_branched_from", self.branched_from)) if value
        }
        if self.fork_after_row_id is not None:
            markers["fork_after_row_id"] = self.fork_after_row_id
        # A voice-only chat lists with no message (the listing floor admits it); clients keep it on the same rule.
        if isinstance(self.model_config, Mapping) and self.model_config.get("_voice_chat") is True:
            markers["_voice_chat"] = True
        return markers


def continues_by_compression(child: SessionRecord, parent: SessionRecord) -> bool:
    """Whether ``child`` is the next segment of ``parent``'s conversation, as ``LineageRepository.lineage`` walks it: the parent ended by compression and the child is no tool session and no branch, subagent or /new child of it (a marker copied from an earlier segment names another parent). Start and end times say nothing: rotation writes the child before it ends the parent."""
    config, origin = child.model_config or {}, parent.model_config or {}
    if (child.created_source == "subagent" and not {"_reset_from", "_chat_adopted"} & config.keys()
            and ("_chat_adopted" in origin or not ("subagent" in (parent.created_source, parent.source) or origin.get("_delegate_from")))):
        return False  # a chat's subagent from before the marker existed; a subagent's own segments do continue each other
    return (parent.end_reason == END_REASON_COMPRESSION and child.source != "tool"
            and all(config.get(marker) != parent.session_id for marker in ("_branched_from", "_delegate_from", "_reset_from")))


@dataclass(frozen=True, slots=True)
class SessionQuery:
    """Filters of ``list_sessions`` with the listing's defaults: children (except branch and reset children) excluded, archived and hidden excluded, compression roots projected to their tips. ``id_query`` and ``search_text`` apply in ``LAST_ACTIVE`` order only; ``local_created_sources`` restricts ``source='local'`` rows to those creating surfaces."""

    sources: Optional[tuple[str, ...]] = None
    exclude_sources: tuple[str, ...] = ()
    #: Leave out one-shot runs the runtime started one turn for, unless a person pinned, titled or branched them.
    exclude_oneshot_runs: bool = False
    cwd_prefix: Optional[str] = None
    include_children: bool = False
    min_message_count: int = 0
    project_compression_tips: bool = True
    order: SessionOrder = SessionOrder.STARTED_AT
    include_archived: bool = False
    archived_only: bool = False
    id_query: Optional[str] = None
    search_text: Optional[str] = None
    include_pinned: bool = False
    session_key: Optional[str] = None
    include_hidden: bool = False
    include_subagents: bool = False
    local_created_sources: Optional[tuple[str, ...]] = None
    #: Only rows in this workspace (``hermes -c``'s rule): the git repo root equals it, or a row without one has its cwd at or under it.
    workspace_key: Optional[str] = None


@dataclass(frozen=True, slots=True)
class SessionCountQuery:
    """Counts include children and hidden sessions by default, unlike listings."""

    sources: Optional[tuple[str, ...]] = None
    exclude_sources: tuple[str, ...] = ()
    #: Leave out one-shot runs the runtime started one turn for, unless a person pinned, titled or branched them.
    exclude_oneshot_runs: bool = False
    cwd_prefix: Optional[str] = None
    min_message_count: int = 0
    include_archived: bool = False
    archived_only: bool = False
    exclude_children: bool = False
    include_subagents: bool = False
    local_created_sources: Optional[tuple[str, ...]] = None
    include_hidden: bool = True


@dataclass(frozen=True, slots=True)
class SessionWindow:
    """``LIMIT``/``OFFSET`` of a listing; both non-negative, ``limit=None`` for every row from ``offset`` on."""

    limit: Optional[int]
    offset: int = 0

    def __post_init__(self) -> None:
        if (self.limit is not None and self.limit < 0) or self.offset < 0:
            raise ValueError(f"SessionWindow needs limit >= 0 and offset >= 0, got {self.limit}, {self.offset}")


@dataclass(frozen=True, slots=True)
class SessionListEntry:
    """One listing row: the row (a projected compression root carries its tip's surfaced fields), its first-user-turn ``preview`` (``""`` when none), ``unread``, ``last_active`` (``None`` when no stamp is trusted, as for :class:`SessionRecencyEntry`), and for a projected root ``lineage_root_id``, the chain ``lineage_ids`` and ``continuation_kind="compression"``. ``compact`` marks a ``compact_rows`` row, whose ``system_prompt``, ``system_prompt_hash`` and ``git_metadata_generation`` are not read.

    ``as_list_row()`` emits the listing's row dict: the row's cells (a compact row without :data:`COMPACT_EXCLUDED_COLUMNS`), ``last_active``, the config markers, ``preview``, then for a projected root ``_lineage_root_id``, ``_lineage_ids`` and ``continuation_kind``, else a local lineage's ``_lineage_ids``, and ``unread`` last.
    """

    session: SessionRecord
    preview: str
    unread: bool
    last_active: Optional[float]
    lineage_root_id: Optional[SessionId] = None
    lineage_ids: tuple[SessionId, ...] = ()
    continuation_kind: Optional[str] = None
    compact: bool = False
    first_branch_message: Optional[str] = None

    def as_list_row(self) -> dict[str, JsonValue]:
        row = self._head_cells()
        if self.lineage_root_id is not None:
            row["_lineage_root_id"] = str(self.lineage_root_id)
            row["_lineage_ids"] = [str(sid) for sid in self.lineage_ids]
            row["continuation_kind"] = self.continuation_kind
        elif self.lineage_ids:
            row["_lineage_ids"] = [str(sid) for sid in self.lineage_ids]
        row["unread"] = self.unread
        return row

    def _head_cells(self, *extra: tuple[str, JsonValue]) -> dict[str, JsonValue]:
        """The cells, any ``extra`` cells, ``last_active``, the markers and ``preview``: the shape every listing read shares."""
        row = {
            **self.session._row_cells(compact=self.compact), **dict(extra), "last_active": self.last_active,
            **self.session._marker_cells(), "preview": self.preview,
        }
        if self.first_branch_message:
            row["first_branch_message"] = self.first_branch_message
        return row


#: The recency of a conversation none of whose stamps is trusted: below every trusted one.
NO_RECENCY = -1.0
#: The most recorded changes a mark may lie behind; further back the store cannot say what changed.
SESSION_CHANGES_MAX_SPAN = 2048


@dataclass(frozen=True, slots=True, order=True)
class SessionListKey:
    """A conversation's place in a listing, which runs from the greatest key down. ``recency`` is the chain's last
    activity (``started_at`` in ``STARTED_AT`` order); ``root_id`` is the listed root's id, which a compression keeps."""

    recency: float
    started_at: float
    root_id: str

    def __post_init__(self) -> None:
        if not (math.isfinite(self.recency) and math.isfinite(self.started_at)):
            raise ValueError("SessionListKey needs finite times")


@dataclass(frozen=True, slots=True)
class SessionListPage:
    """One keyset page. ``keys[i]`` places ``entries[i]``. ``pinned`` holds the pins the page missed, with their
    ``pinned_keys``. ``has_more``: rows follow the last key. ``total``: every row the filters admit, when counted."""

    entries: tuple[SessionListEntry, ...]
    keys: tuple[SessionListKey, ...]
    has_more: bool
    pinned: tuple[SessionListEntry, ...] = ()
    pinned_keys: tuple[SessionListKey, ...] = ()
    total: Optional[int] = None


@dataclass(frozen=True, slots=True)
class SessionChangeMark:
    """A point in one store's change history. ``store`` names the store and its generation, ``anchor`` proves the
    history up to ``revision`` is the one the mark was taken from."""

    store: str
    revision: int
    anchor: str


@dataclass(frozen=True, slots=True)
class SessionListChanges:
    """What changed in a listing after a mark: ``entries`` as they list now, greatest key first, and ``removed``, ids
    the listing no longer shows under that id. ``mark`` is where to go on from; ``has_more``: changes remain."""

    entries: tuple[SessionListEntry, ...]
    keys: tuple[SessionListKey, ...]
    removed: tuple[SessionId, ...]
    mark: SessionChangeMark
    has_more: bool = False


def check_paged_query(query: SessionQuery) -> None:
    """Refuse the listing shapes keyset pages and changes do not cover."""
    if query.include_children or not query.project_compression_tips or query.id_query or query.search_text:
        raise ValueError("keyset pages list conversations only: no children, search or unprojected roots")


@dataclass(frozen=True, slots=True)
class SessionListRow:
    """The picker and identity columns of one row, read without waiting for queued usage (no token column)."""

    session_id: SessionId
    source: str
    title: Optional[str]
    started_at: float
    ended_at: Optional[float]
    end_reason: Optional[str]
    parent_session_id: Optional[SessionId]
    message_count: int
    model: Optional[str]
    hidden: bool
    archived: bool


@dataclass(frozen=True, slots=True)
class SessionRecencyEntry:
    """One row with its ``last_active``: the newest of the activity stamp and the transcript's rows, else ``started_at``, each counted only inside the trusted epoch window; ``None`` when no cell is trusted."""

    session: SessionRecord
    last_active: Optional[float]


@dataclass(frozen=True, slots=True)
class CronRunEntry:
    """One run session of a cron job with its job and execution (``None`` for a pre-unified run). ``as_cron_row()`` emits the job-runs row dict: the row's cells, ``cron_execution_id``, ``last_active``, the config markers, ``preview`` and ``cron_job_id``."""

    entry: SessionListEntry
    cron_job_id: str
    cron_execution_id: Optional[str]

    def as_cron_row(self) -> dict[str, JsonValue]:
        return {**self.entry._head_cells(("cron_execution_id", self.cron_execution_id)), "cron_job_id": self.cron_job_id}


@dataclass(frozen=True, slots=True)
class CronRunIdentity:
    """The cron job and execution a run session belongs to."""

    cron_job_id: str
    cron_execution_id: Optional[str]


@dataclass(frozen=True, slots=True)
class DeclaredScopeIdentity:
    """Whether a session is a branch, delegate or tool child of its parent, and its stripped source."""

    is_fork_child: bool
    source: str


@dataclass(frozen=True, slots=True)
class SessionTitleRef:
    """A session's id and its stored title (``None`` when untitled)."""

    session_id: SessionId
    title: Optional[str]


@dataclass(frozen=True, slots=True)
class DeleteManyOutcome:
    """``deleted`` counts the requested ids that existed and went; ``skipped_guarded`` the requested ids kept by a live lease (sorted); ``removed_ids`` every row removed."""

    deleted: int
    skipped_guarded: tuple[SessionId, ...]
    removed_ids: tuple[SessionId, ...]


@dataclass(frozen=True, slots=True)
class ArchiveChange:
    """``changed`` is True when the lineage had rows; ``archived_ids`` is non-empty only for a real flip to archived with ``notify``."""

    changed: bool
    archived_ids: tuple[SessionId, ...] = ()


@dataclass(frozen=True, slots=True)
class SessionEdge:
    """One row of a continuation walk."""

    session_id: SessionId
    parent_session_id: Optional[SessionId]
    started_at: float


@dataclass(frozen=True, slots=True)
class BotChatHead:
    """The FIFO that owns the turn and the physical transcript producers pin.

    The title selects a member, not necessarily the owner. Only the receipt
    proves membership. Readers inside a transaction supply its own lookups.
    """

    owner: SessionId
    tip: SessionId

    @classmethod
    def resolve(cls, session_id, lineage_owner, current_segments) -> BotChatHead:
        owner = lineage_owner(session_id)
        return cls(owner, current_segments([owner]).get(owner, session_id))

    def matches(self, other: BotChatHead) -> bool:
        # Unbound legacy compression segments only share the tip.
        return self.owner == other.owner or self.tip == other.tip

    @staticmethod
    def display_title(root_title, end_reason, tip_title) -> str:
        # Legacy compression summaries expose the continuation's title.
        return (tip_title if end_reason == END_REASON_COMPRESSION else root_title) or ""


@dataclass(frozen=True, slots=True)
class RosterSession:
    """A roster conversation: the row, its compression tip (the receipt target for a bound Bot Chat, ``resolved_id``), the display title, the root's title, the tip's latest dialogue line (80 characters then ``...``), the tip's stamps and message count, for the Bot Chat every other id it was stored under, oldest first, and the tip's read state: its ``last_read_at`` watermark and ``unread`` by the listing's rule, which every client of the profile shares."""

    id: SessionId
    resolved_id: SessionId
    title: str
    root_title: str
    preview: str
    started_at: float
    last_active: float
    message_count: int
    earlier_ids: tuple[SessionId, ...] = ()
    unread: bool = False
    last_read_at: Optional[float] = None


@dataclass(frozen=True, slots=True)
class RosterWorker:
    """The freshest worker session of the profile."""

    id: SessionId
    source: str
    title: str
    last_active: float


@dataclass(frozen=True, slots=True)
class RosterSessions:
    """The Bots roster's session fields."""

    canonical_session: Optional[RosterSession]
    last_session: Optional[RosterSession]
    worker_session: Optional[RosterWorker]


@dataclass(frozen=True, slots=True)
class RecentSessionEntry:
    """One conversation of the recent browse, projected to its live tip: the tip's id and columns, ``COALESCE(tip.title, root.title)``, the root's ``started_at``, ``lineage_root_id`` when the tip is not the root."""

    session_id: SessionId
    source: str
    model: Optional[str]
    title: Optional[str]
    started_at: float
    ended_at: Optional[float]
    end_reason: Optional[str]
    message_count: int
    tool_call_count: int
    last_active: Optional[float]
    preview: str
    lineage_root_id: Optional[SessionId]
    unread: bool


@dataclass(frozen=True, slots=True)
class RecentBrowseQuery:
    """Bounds of ``list_recent_sessions``, clamped at construction as the store clamps them: ``limit`` at least 1, ``timeout_seconds`` at least 0, ``candidate_limit`` defaulting to ``max(128, limit * 8)`` within ``[limit, 2048]``, ``lineage_limit`` defaulting to ``min(8192, candidate_limit * 8)`` within ``[candidate_limit, 8192]``."""

    limit: int = 20
    exclude_sources: tuple[str, ...] = ()
    timeout_seconds: float = 3.0
    candidate_limit: Optional[int] = None
    lineage_limit: Optional[int] = None
    #: Only sessions this :class:`~persistence.conversation.search.SenderScope` admits; ``None`` = no limit.
    sender_scope: Optional[SenderScope] = None

    def __post_init__(self) -> None:
        limit = max(1, int(self.limit))
        candidate = self.candidate_limit if self.candidate_limit is not None else max(128, limit * 8)
        candidate = max(limit, min(int(candidate), RECENT_BROWSE_CANDIDATE_CAP))
        lineage = self.lineage_limit if self.lineage_limit is not None else min(RECENT_BROWSE_LINEAGE_CAP, candidate * 8)
        lineage = max(candidate, min(int(lineage), RECENT_BROWSE_LINEAGE_CAP))
        object.__setattr__(self, "limit", limit)
        object.__setattr__(self, "timeout_seconds", max(0.0, float(self.timeout_seconds)))
        object.__setattr__(self, "candidate_limit", candidate)
        object.__setattr__(self, "lineage_limit", lineage)


@dataclass(frozen=True, slots=True)
class SessionCwdUsage:
    """One distinct working directory: how many rows recorded it, and the newest ``ended_at``-else-``started_at`` among them."""

    cwd: str
    sessions: int
    last_active: float


@dataclass(frozen=True, slots=True)
class SkillScaffoldedSession:
    """A titled session whose first user turn was a skill scaffold, with that turn's content."""

    session_id: SessionId
    title: str
    content: str


@dataclass(frozen=True, slots=True)
class SessionFacetEntry:
    """One facet-listing row with its ``last_active`` and first-user-turn ``preview``."""

    session: SessionRecord
    last_active: Optional[float]
    preview: str


@dataclass(frozen=True, slots=True)
class RuntimeLock:
    """A Browser or API-client runtime model lock; the stored payload adds ``updated_at``."""

    model: Optional[str] = None
    provider: Optional[str] = None
    model_options: Optional[Mapping[str, JsonValue]] = None
    route_source: Optional[str] = None
    confirmed: bool = False

    def as_mapping(self) -> dict[str, JsonValue]:
        """The stored lock payload without ``updated_at``."""
        return {
            "provider": self.provider or "",
            "model": self.model or "",
            "model_options": dict(self.model_options or {}),
            "route_source": self.route_source or "",
            "confirmed": bool(self.confirmed),
        }


@dataclass(frozen=True, slots=True)
class ReplaceSessionConfig:
    """``replace_session_config``'s command: the whole ``model_config`` and a model that, when given, overwrites the stored one."""

    model_config: Mapping[str, JsonValue]
    model: Optional[str] = None

    def __post_init__(self) -> None:
        if self.model is not None and not self.model:
            raise ValueError("ReplaceSessionConfig.model must be None or non-empty")


@dataclass(frozen=True, slots=True)
class LiveListingRow:
    """The live listing's columns of one row, with the ``ended_at`` of its local receipt's current target."""

    id: SessionId
    source: str
    title: Optional[str]
    started_at: float
    ended_at: Optional[float]
    message_count: int
    model: Optional[str]
    hidden: bool
    archived: bool
    runtime_revision: int
    runtime_generation: int
    target_ended_at: Optional[float]


@dataclass(frozen=True, slots=True)
class PendingAdmissionRef:
    """One queued, started or unknown admission of a session."""

    admission_id: str
    seq: int
    status: str
    #: When the claim that started it committed; ``None`` while queued.
    started_at: Optional[float] = None


@dataclass(frozen=True, slots=True)
class LiveListingFacts:
    """``rows`` for the ids that exist; ``pending`` the non-terminal admissions per id, by ``seq``."""

    rows: Mapping[SessionId, LiveListingRow]
    pending: Mapping[SessionId, tuple[PendingAdmissionRef, ...]]


@dataclass(frozen=True, slots=True)
class PickerRoot:
    """Where a conversation's first row was opened: its ``cwd`` and ``git_repo_root``, as stored."""

    cwd: Optional[str]
    git_repo_root: Optional[str]


@dataclass(frozen=True, slots=True)
class PickerSegment:
    """A current segment's picker columns: its shaped first-prompt ``preview`` (``""`` when none), branch, pin, ``last_active`` (the listing's recency) and read state (the listing's ``unread``, and its watermark)."""

    preview: str
    git_branch: Optional[str]
    pinned: bool
    last_active: Optional[float]
    unread: bool
    last_read_at: Optional[float]


@dataclass(frozen=True, slots=True)
class PickerFacts:
    """What ``picker_session_facts`` read in one store read: ``roots`` and ``segments`` for the ids that exist, and per segment asked its ``last_reply``: the newest assistant reply (live, or archived by an in-place compaction, never hidden or a failed turn's notice) that shows text as a display read projects it, shaped as a preview, else ``None``."""

    roots: Mapping[SessionId, PickerRoot]
    segments: Mapping[SessionId, PickerSegment]
    last_replies: Mapping[SessionId, Optional[str]]


#: One of ``session_rules.onboarding_flow``'s event classes; ``advance_onboarding_run`` hands it to that module's ``apply`` without reading it.
OnboardingEvent: TypeAlias = Any

#: The ``Step`` that ``session_rules.onboarding_flow.apply`` returns; ``OnboardingAdvance`` carries it back without reading it.
OnboardingStep: TypeAlias = Any


@dataclass(frozen=True, slots=True)
class OnboardingAdvance:
    """The outcome of ``advance_onboarding_run``: the compression tip it wrote (``None`` without a row), whether the stored run was in progress before the event, and the step ``session_rules.onboarding_flow.apply`` returned (``None`` when the tip holds no run record)."""

    session_id: Optional[SessionId]
    was_active: bool
    step: Optional[OnboardingStep]


# ── protocol ───────────────────────────────────────────────────────────────


@runtime_checkable
class SessionRepository(Protocol):
    """Session rows of one store."""

    # ── writes ──

    def create(self, spec: NewSession) -> SessionId:
        """Upsert the row and return its id. An existing row keeps every column an earlier writer set (a placeholder ``unknown`` source takes the spec's; ``user_id`` is never filled later) and fills the unset ones; a config holding only a ``_reset_from`` marker takes the spec's config with the marker kept. A child fills unset cwd and git columns from its parent, and its owner within the same ``agent:<ns>:`` key namespace; a compression continuation (parent ended by compression, not a delegate or branch fork of it) also fills its routing and peer columns. A new branch child (``_branched_from`` naming its parent) also starts with the parent's ``ANTHROPIC_REJECTED_THINKING_MODEL_CONFIG_KEY`` value under its own config keys: it replays the parent's copied transcript, so the signed thinking the parent retired stays retired. A retired absent id raises ``RetiredSessionError('not_found')``."""
        ...

    def create_exclusive(
        self,
        session_id: SessionId,
        *,
        source: str,
        model: Optional[str] = None,
        model_config: Optional[Mapping[str, JsonValue]] = None,
        system_prompt: Optional[str] = None,
        title: Optional[str] = None,
    ) -> SessionRecord:
        """Insert a bare row only if the id is new and not retired, with the sanitized title (no title source; ``created_source`` and ``profile_name`` unset), in one transaction; returns the row. An existing row raises :class:`SessionExists`, a retired id ``RetiredSessionError('session_deleted')``, a held title :class:`TitleConflict` (nothing kept), an oversized title ``ValueError``."""
        ...

    def end(self, session_id: SessionId, reason: str) -> None:
        """Stamp ``ended_at`` and ``reason`` on a live row; the first end wins. An end that landed advances the peer's conversation generation."""
        ...

    def reopen(self, session_id: SessionId) -> None:
        """Retire never-drained queued prompt rows, freeze markerless legacy reset children as ``_reset_from`` children, clear the end stamp, and un-archive a lineage only the idle sweep archived."""
        ...

    def retire_undrained_queue_rows(self, session_id: SessionId) -> int:
        """Deactivate the session's still-active user rows marked as never-drained queued prompts; returns how many. ``ended_at`` is untouched."""
        ...

    def promote_to_reset(self, session_id: SessionId, reason: str = END_REASON_SESSION_RESET) -> bool:
        """End a live row, or overwrite a recoverable end, with ``reason``; True when written. An empty id or any store failure reads False."""
        ...

    def reopen_if_explicitly_closed(
        self, session_id: SessionId, *, provenance: str, patience_s: Optional[float] = None
    ) -> Optional[str]:
        """Clear an explicit-close stamp (:func:`is_explicit_close_reason`) from an ended row with no continuation child, as a compare-and-swap on the stamp read; returns the reason cleared, else ``None``. ``provenance`` labels the store's log line; ``patience_s`` bounds the write wait (exhausted: ``StoreContention``); zero or negative still makes one attempt."""
        ...

    def discard_unadmitted(self, session_id: SessionId, *, media_root: str) -> tuple[SessionId, ...]:
        """Remove a row nobody was admitted against, with its transcript and without retiring the id; returns the removed ids, ``(session_id,)`` when the row existed and empty when nothing was removed. A row with an admission or worker execution takes ``delete`` instead and returns its removed ids, so the caller runs ``after_sessions_removed`` for them as after a ``delete``; ``media_root`` goes to that ``delete``."""
        ...

    def set_title(self, session_id: SessionId, title: Optional[str]) -> bool:
        """Write a user title (empty clears it and its source); True when the row changed. A compression ancestor, a retired canonical Bot Chat (hidden or visible, by the rule ``get_by_title`` skips it under) or an empty ended ghost yields its title; any other holder raises :class:`TitleConflict`. Renaming the hidden canonical Bot Chat raises :class:`CanonicalTitleLocked`."""
        ...

    def set_auto_title(self, session_id: SessionId, title: str, *, source: TitleSource) -> bool:
        """Write a derived or llm title over an untitled row or a strictly lower provenance, or a nonempty derived title over another derived one; False otherwise and on the hidden canonical Bot Chat. ``TitleSource.USER`` raises ``ValueError``; a held title raises :class:`TitleConflict`."""
        ...

    def set_title_source(self, session_id: SessionId, source: TitleSource) -> bool:
        """Rewrite the provenance of a titled row; False when untitled or missing."""
        ...

    def retitle_canonical_bot_chat(self, session_id: SessionId, title: str) -> bool:
        """Move the canonical title off the row: set ``title`` with user provenance and unhide it, only while it is still titled :data:`CANONICAL_BOT_CHAT_TITLE`."""
        ...

    def replace_session_config(self, session_id: SessionId, command: ReplaceSessionConfig) -> None:
        """Replace ``model_config`` whole and the model when given."""
        ...

    def patch_model_config(self, session_id: SessionId, patch: Mapping[str, Optional[JsonValue]]) -> None:
        """Merge ``patch`` into ``model_config``; ``None`` removes a key. No-op for an empty id, an empty patch or a missing row."""
        ...

    def patch_model_config_at_tip(self, session_id: SessionId,
                                  patch: Mapping[str, Optional[JsonValue]]) -> SessionId:
        """Merge ``patch`` into the LIVE TIP's ``model_config`` and return that tip; ``None`` removes a key.

        A compression rotation carries the parent's keys to the continuation child, so a marker written
        on an ended segment points at a truncated transcript and, after a later rotation, exists on two
        rows. This resolves the tip inside its write transaction, the same rule the lineage-aware reads
        follow (``project_compression_tips``). No-op for an empty id, an empty patch or a missing row
        (the input id is returned). One transaction per key.
        """
        ...

    def advance_onboarding_run(self, session_id: SessionId, event: OnboardingEvent, *, now: float) -> OnboardingAdvance:
        """Apply one onboarding event to the run stored under :data:`ONBOARDING_RUN_KEY` at the session's compression tip and store the result, in one write: the update ``_transition`` in ``agent/onboarding_record.py`` makes.

        The tip is resolved inside the write. A stored run record (a dict) takes ``session_rules.onboarding_flow.apply(record, event, Facts.from_stored(record["facts"]), now=now)`` and the step's record is stored; the outcome carries the tip, ``was_active`` (``is_active`` of the record before the event) and the step. Any other stored value is left as it is and the outcome has no step. Without a tip row nothing is written and the outcome is ``session_id=None, was_active=False, step=None``. ``event`` is one of ``session_rules.onboarding_flow``'s event classes; an error ``apply`` raises propagates and leaves the row as it was.
        """
        ...

    def update_model(
        self,
        session_id: SessionId,
        model: str,
        provider: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        api_mode: Optional[str] = None,
    ) -> None:
        """Set the model, drop the runtime lock, and with a provider write the whole route at the top level and under ``gateway_runtime``, the nested copy stamped with the model so :func:`persistence.gateway.routing.resume_route` pairs them after a fallback rewrites the model column."""
        ...

    def set_runtime_lock(self, session_id: SessionId, lock: RuntimeLock) -> None:
        """Store the lock under :data:`RUNTIME_LOCK_KEY` with ``updated_at`` now; a lock model that is not ``None`` overwrites the model."""
        ...

    def set_yolo(self, session_id: SessionId, enabled: bool) -> None:
        """Store the YOLO flag in ``model_config``."""
        ...

    def update_system_prompt(self, session_id: SessionId, system_prompt: Optional[str]) -> None:
        """Store the system prompt snapshot byte for byte; ``None`` clears it."""
        ...

    def request_prompt_refresh(self, session_id: Optional[SessionId] = None) -> int:
        """Record an operator request that stored system prompts be rebuilt: for every session of the profile, or for ``session_id`` alone when given (the row need not exist). One counter orders both kinds: in one write the new epoch is one past the newest epoch recorded so far, profile-wide or for any session, and it is stored for the profile or the session. Returns the new epoch."""
        ...

    def update_tool_pin(self, session_id: SessionId, tool_pin: Optional[JsonValue]) -> None:
        """Store the ``tools[]`` pin whole; ``None`` clears it."""
        ...

    def update_cwd(
        self,
        session_id: SessionId,
        cwd: str,
        git_branch: Optional[str] = None,
        git_repo_root: Optional[str] = None,
        *,
        replace_git_meta: bool = False,
    ) -> Optional[int]:
        """Set the cwd and claim the next git metadata generation, returned. A new cwd or ``replace_git_meta`` replaces both git fields; the same cwd keeps a stored value unless a new one is given. ``None`` for an empty id or cwd or a missing row."""
        ...

    def publish_git_metadata(
        self,
        session_id: SessionId,
        cwd: str,
        generation: int,
        git_branch: Optional[str] = None,
        git_repo_root: Optional[str] = None,
    ) -> bool:
        """Write the non-empty git fields only while ``cwd`` and ``generation`` are still current."""
        ...

    def set_archived(self, session_id: SessionId, archived: bool, *, notify: bool = True) -> ArchiveChange:
        """Set ``archived`` across the compression lineage and clear ``auto_archived``. Archiving retires the canonical Bot Chat in the same write, whether or not the row was already archived: every lineage row titled :data:`CANONICAL_BOT_CHAT_TITLE` loses its title and title source, and when any does, the whole lineage is un-hidden and a recoverable ``end_reason`` (:data:`RECOVERABLE_END_REASONS`) on it is cleared, ``ended_at`` kept."""
        ...

    def set_pinned(self, session_id: SessionId, pinned: bool) -> bool:
        """Set ``pinned`` across the lineage; pinning also unhides it unless the row is the hidden canonical Bot Chat."""
        ...

    def set_hidden(self, session_id: SessionId, hidden: bool) -> bool:
        """Set ``hidden`` across the lineage."""
        ...

    def set_read(self, session_id: SessionId, read: bool = True) -> bool:
        """Set the lineage's read watermark to now, or zero for explicit unread. Only a newer
        message makes a read entry unread again. Activity heartbeats still affect ordering."""
        ...

    def unarchive_recoverable(self, session_id: SessionId) -> bool:
        """Un-archive an archived lineage whose tip ended for a recoverable reason, then clear the tip's end stamp. Any failure reads False."""
        ...

    def delete(
        self,
        session_id: SessionId,
        *,
        expected_ids: Optional[Sequence[SessionId]] = None,
        expected_display: Optional[Mapping[SessionId, Sequence[Mapping[str, JsonValue]]]] = None,
        refuse_guarded: bool = False,
        include_compression_chain: bool = False,
        media_root: str,
    ) -> tuple[SessionId, ...]:
        """Delete the session with its local lineage and recursive delegate children, retiring every id and orphaning other children, in one transaction; returns the removed ids (empty: nothing deleted). ``expected_ids`` and ``expected_display`` fence drift (a mismatch deletes nothing); ``refuse_guarded`` raises ``SessionWriteGuarded`` when a target holds a live lease; ``include_compression_chain`` deletes the whole compression chain as ``delete_many`` does. ``media_root`` is the profile's retained media root, resolved by the caller: a retired admission's media, with the hosted documents its prompt names under that root, become retired-media candidates."""
        ...

    def delete_many(
        self,
        session_ids: Sequence[SessionId],
        *,
        skip_guarded: bool = False,
        include_compression_chain: bool = False,
        media_root: str,
    ) -> DeleteManyOutcome:
        """Delete every existing id like ``delete``, in one transaction; unknown ids are skipped. ``skip_guarded`` keeps a root whose lineage or delegate cascade holds a live lease or live (queued, started or unknown) ledger work; ``include_compression_chain`` expands each id to its compression chain; ``media_root`` as for ``delete``."""
        ...

    def delete_if_empty(self, session_id: SessionId, *, media_root: str) -> tuple[SessionId, ...]:
        """Delete an untitled row with no messages and no children, not under a live lease and alone in its local lineage; the retirement expires. Returns the removed id (empty when not deleted); ``media_root`` as for ``delete``."""
        ...

    def delete_empty(self, *, media_root: str) -> tuple[SessionId, ...]:
        """Delete every ended, unarchived row with no messages whose ledger is idle, orphaning children; a pinned row and the continuations its pinned segment covers are kept (pinned is the durable keep flag every bulk sweep honours); returns the removed ids; ``media_root`` as for ``delete``."""
        ...

    def backfill_repo_roots(self, cwd_to_root: Mapping[str, str]) -> None:
        """Record a repo root on rows whose cwd is a key and whose root is unset."""
        ...

    def backfill_session_owners(self, *, stamp: Optional[str] = None) -> int:
        """Stamp an owner on rows whose owner is unset or blank; returns how many. ``stamp`` is the owner to write (stripped; blank stamps nothing); ``None`` stamps the store's own profile, so a store with no owner stamps nothing."""
        ...

    def retag_worker_sessions(self, workspaces_root: str) -> int:
        """Retag ``cli`` rows at or under the root as ``kanban`` once per root (state-meta gate); returns how many."""
        ...

    def touch_activity(
        self,
        session_id: SessionId,
        at: Optional[float] = None,
        *,
        description: Optional[str] = None,
        provenance: Optional[str] = None,
        turn_started_at: Optional[float] = None,
    ) -> None:
        """Stamp ``last_activity_at`` (default now) with its labels when it is newer than the stored stamp. ``turn_started_at`` is the start of the turn that sends the stamp: it lands as the row's turn clock unless a started admission of the conversation times the turn already; ``None`` (a stamp outside a turn) and an ended row leave no new clock. Waits at most the activity patience (``StoreContention``)."""
        ...

    def clear_activity_labels(self, session_id: SessionId) -> None:
        """Clear the activity labels and the turn clock and keep the stamp; the clock of a still-started admission stays. Skips the write when already clear."""
        ...

    # ── reads ──

    def get(self, session_id: SessionId) -> Optional[SessionRecord]:
        """The row, after queued usage is flushed; on a thread running an asyncio event loop the read does not wait for the usage writer and sees the committed totals."""
        ...

    def owns_session(self, session_id: SessionId) -> bool:
        """Whether the row exists and its owner is unset or the scope's profile."""
        ...

    def store_owner(self) -> Optional[str]:
        """The profile owning this store, from where the store lives: ``default`` for the store at the default Hermes root, the profile's name for one directly under ``<root>/profiles`` with a valid profile name, else ``None``. It is the owner a row created without ``profile_name`` is stamped with. Reads no row and never raises."""
        ...

    def resolve_id(self, id_or_prefix: str) -> Optional[SessionId]:
        """The exact id, else the one id the prefix matches."""
        ...

    def is_kanban_owned(self, session_id: SessionId) -> bool:
        """Whether any row of the session's resume lineage has ``source`` or ``created_source`` ``kanban``."""
        ...

    def declared_scope_identity(self, session_id: SessionId) -> DeclaredScopeIdentity:
        """``(is_fork_child, source)`` of the row; a missing row reads ``(False, "")``."""
        ...

    def get_title(self, session_id: SessionId) -> Optional[str]:
        """The title."""
        ...

    def get_title_source(self, session_id: SessionId) -> Optional[TitleSource]:
        """The title's provenance; ``None`` when untitled."""
        ...

    def get_by_title(self, title: str) -> Optional[SessionRecord]:
        """The row with exactly this title. An archived row titled :data:`CANONICAL_BOT_CHAT_TITLE` reads as absent when its archive is deliberate: not ``auto_archived`` and its compression tip's ``end_reason`` not recoverable (:data:`RECOVERABLE_END_REASONS`)."""
        ...

    def resolve_by_title(self, title: str) -> Optional[SessionId]:
        """The newest ``"<title> #N"`` row, else the exact title; the canonical Bot Chat title resolves exactly, through ``get_by_title``, never to a numbered row."""
        ...

    def next_title_in_lineage(self, base_title: str) -> str:
        """The base title when unused, else ``"<base> #N"`` past the highest number (the unnumbered title counts as #1)."""
        ...

    def title_holder(self, title: str, *, excluding: SessionId) -> Optional[SessionId]:
        """Another session holding exactly ``title``."""
        ...

    def title_by_id_or_key(self, *, session_id: Optional[SessionId] = None,
                           session_key: Optional[str] = None) -> Optional[SessionTitleRef]:
        """The row with ``session_id`` (titled or not), else the row carrying ``session_key`` with the newest ``last_activity_at`` (``started_at`` when unstamped), ties in no set order; an empty argument is not looked up. ``None`` when neither matches."""
        ...

    def get_model_config_value(self, session_id: SessionId, key: str, default: JsonValue = None) -> JsonValue:
        """One ``model_config`` key, else ``default``."""
        ...

    def session_ids_with_model_config_key(self, key: str) -> tuple[SessionId, ...]:
        """Ids whose ``model_config`` carries ``key``, newest ``started_at`` first."""
        ...

    def recent_model_config_key_ids(self, key: str, limit: int) -> tuple[SessionId, ...]:
        """The newest *limit* LIVE sessions whose ``model_config`` carries ``key``, newest first.

        Live excludes a compressed root: its continuation child holds the conversation (and carries the
        key forward), so a listing built on this cannot return the same item twice. A session the user
        archived is excluded too and takes none of *limit*; the idle sweep's ``auto_archived`` is not. The bounded form
        keeps a marker-backed listing from growing with history.
        """
        ...

    def prompt_refresh_epoch(self, session_id: SessionId) -> int:
        """The newest refresh epoch that applies to the session: the larger of the profile-wide epoch and the session's own, 0 when neither was requested."""
        ...

    def count_with_stored_prompt(self) -> int:
        """How many sessions hold a stored system prompt: the ones whose next turn a refresh rebuilds."""
        ...

    def delete_targets(self, session_id: SessionId) -> tuple[SessionId, ...]:
        """What ``delete`` would remove: the session, its local lineage (sorted), its recursive delegate children (sorted); empty when absent."""
        ...

    def is_empty_candidate(self, session_id: SessionId) -> bool:
        """Whether the row is untitled with no messages and no children."""
        ...

    def count_empty(self) -> int:
        """How many rows ``delete_empty`` selects before its ledger check."""
        ...

    def list_sessions(
        self,
        query: SessionQuery,
        window: SessionWindow = SessionWindow(limit=20),
        *,
        compact_rows: bool = False,
        include_preview: bool = True,
    ) -> tuple[SessionListEntry, ...]:
        """One window of the listing, ordered by ``started_at`` or by the chain's last activity, then the missed pins (archived pins included), then each compression root projected to its tip. Earlier segments of a local reset lineage are left out. Setting ``include_preview=False`` skips per-row message preview subqueries for bulk membership scans."""
        ...

    def list_sessions_page(
        self,
        query: SessionQuery,
        *,
        limit: Optional[int],
        after: Optional[SessionListKey] = None,
        inclusive: bool = False,
        count: bool = False,
        compact_rows: bool = False,
    ) -> SessionListPage:
        """The ``limit`` rows of ``list_sessions`` strictly after the key ``after`` (from the top when None; ``inclusive`` keeps the row at ``after`` itself), with their keys. With ``include_pinned`` the first page carries the pins it missed and every later page leaves pinned rows out. ``count`` fills ``total`` in the same pass. ``ValueError`` for a query :func:`check_paged_query` refuses or ``limit < 1``."""
        ...

    def session_change_mark(self) -> Optional[SessionChangeMark]:
        """Where the store's change history stands; None when it keeps none."""
        ...

    def session_list_changes(
        self, query: SessionQuery, since: SessionChangeMark, *, limit: int, compact_rows: bool = False,
    ) -> Optional[SessionListChanges]:
        """The conversations of ``list_sessions(query)`` (its pins included) that changed after ``since``, covering at most about ``limit`` of them. None when the store cannot tell: another or a restored store, or more than ``SESSION_CHANGES_MAX_SPAN`` changes back. Reads only the changed conversations."""
        ...

    def previews_for(self, session_ids: Sequence[SessionId]) -> dict[SessionId, str]:
        """Return ``{session_id: preview}`` for the requested ids only (one batched read, empty string when none)."""
        ...

    def search_sessions(
        self,
        *,
        sources: Optional[Sequence[str]] = None,
        workspace_key: Optional[str] = None,
        local_created_sources: Optional[Sequence[str]] = None,
        skip_launch_stubs: bool = False,
        window: SessionWindow = SessionWindow(limit=20),
    ) -> tuple[SessionRecencyEntry, ...]:
        """Every row, most recently active first, filtered by source and workspace; ``skip_launch_stubs`` drops rows with no messages and no admission."""
        ...

    def list_row(self, session_id: SessionId) -> Optional[SessionListRow]:
        """The picker and identity columns of one row; never waits on the usage writer, so a turn reads it on its critical path."""
        ...

    def summary(self, session_id: SessionId, *, compact_rows: bool = False) -> Optional[SessionListEntry]:
        """One row with the listing facets, unprojected."""
        ...

    def summaries_by_ids(
        self,
        session_ids: Sequence[SessionId],
        *,
        compact_rows: bool = False,
        include_preview: bool = True,
    ) -> dict[SessionId, SessionListEntry]:
        """Batch form of ``summary`` keyed by id; missing ids are omitted. ``include_preview=False`` skips message preview extraction and branch-first-message hydration."""
        ...

    def records_created_surface(self) -> bool:
        """Whether the store records the creating surface of its sessions (``created_source``); an older store opened read-only may not, and a listing then filters on the raw source (hermes_cli/gateway_session_store.py:404-410)."""
        ...

    def last_active(self, session_id: SessionId) -> Optional[float]:
        """The session's recency, read without the usage flush: the freshest of ``last_activity_at`` and its newest stored message timestamp, each counted only inside the trusted epoch window, else ``started_at`` inside it; None for a missing row or when no cell is trusted."""
        ...

    def search_by_id(
        self,
        text: str,
        *,
        limit: int = 20,
        include_archived: bool = True,
        sources: Optional[Sequence[str]] = None,
        exclude_sources: Sequence[str] = (),
    ) -> tuple[SessionListEntry, ...]:
        """Listed conversations whose id or chain matches ``text``, exact matches first, then prefixes, then substrings, each in recency order; empty for blank text or ``limit <= 0``."""
        ...

    def count_sessions(self, query: SessionCountQuery = SessionCountQuery()) -> int:
        """How many rows the filters admit."""
        ...

    def count_at_least(self, minimum: int = 1) -> bool:
        """Whether at least ``minimum`` rows exist, archived and hidden included."""
        ...

    def count_by_source(
        self, *, include_archived: bool = False, archived_only: bool = False, exclude_children: bool = False
    ) -> Mapping[str, int]:
        """Row counts per source (empty counts as ``cli``), largest first."""
        ...

    def lifecycle_statuses(self, session_ids: Sequence[SessionId]) -> Mapping[SessionId, SessionLifecycleStatus]:
        """Each non-empty id's status from its last transcript row."""
        ...

    def descendants(self, session_id: SessionId) -> tuple[SessionEdge, ...]:
        """The session and every row reachable over continuation edges (not delegate, branch, reset or tool children); empty when absent."""
        ...

    def roster_sessions(self, *, owner_user_id: Optional[str], owner: OwnerRule | None) -> RosterSessions:
        """In one read: the canonical Bot Chat (unarchived; unless ``owner_user_id`` is ``None``, its stored owner belongs to ``owner_user_id`` under ``owner``, ``session_rules.legacy_local.same_owner``, without a rule only the equal stamp), the newest visible local chat (stored owner equal to ``owner_user_id`` unless it is ``None``), and the freshest worker. A store force-closed under the handle (a profile delete's sweep, ``persistence_assembly.close_stores_under``) raises :class:`persistence.PermanentStoreError` instead of opening again."""
        ...

    def list_gateway_sessions(
        self, *, platform: Optional[str] = None, active_only: bool = True
    ) -> tuple[SessionRecencyEntry, ...]:
        """For every routing key the newest-started rows, filtered by platform (ASCII case-insensitive) and liveness, most recently active first."""
        ...

    def list_recent_sessions(self, query: RecentBrowseQuery) -> tuple[RecentSessionEntry, ...]:
        """The latency-bounded recent browse: the most recently active conversations, each projected to its freshest live tip. Past ``timeout_seconds`` raises :class:`RecentBrowseTimeout`."""
        ...

    def list_cron_job_runs(
        self, job_id: str, window: SessionWindow = SessionWindow(limit=20)
    ) -> tuple[CronRunEntry, ...]:
        """The job's run sessions (legacy ``cron_<job>_`` ids and runs its scheduler admissions name), newest first."""
        ...

    def cron_run_identity(self, session_id: SessionId) -> Optional[CronRunIdentity]:
        """The cron job and execution of a run session, else ``None``."""
        ...

    def list_skill_scaffolded_sessions(self, *, limit: int = 200) -> tuple[SkillScaffoldedSession, ...]:
        """Titled sessions whose first user row with content starts with a skill scaffold, newest first."""
        ...

    def list_unlinked_telegram_sessions(
        self, *, user_id: str, profile_name: Optional[str] = None, limit: int = 10
    ) -> tuple[SessionFacetEntry, ...]:
        """This user's Telegram sessions of one profile bound to no topic, most recently active first. ``profile_name`` names the profile, stripped, blank reading as ``default``; ``None`` takes the store's own profile (:meth:`store_owner`, ``default`` when it has none). A row's owner is compared with spaces trimmed, an unset or blank owner reading as ``default``. Before the topic tables exist (``prepare_topic_storage`` never ran) the query is unscoped: every Telegram row of the user, any owner."""
        ...

    def distinct_session_cwds(self, *, include_archived: bool = False) -> tuple[SessionCwdUsage, ...]:
        """Every non-blank cwd with its row count and newest stamp."""
        ...

    def live_listing_facts(self, session_ids: Sequence[SessionId]) -> LiveListingFacts:
        """The live listing's columns of the given rows and their non-terminal admissions, in one read."""
        ...

    def first_session_started_at(self) -> Optional[float]:
        """The earliest ``started_at``, ``None`` without rows."""
        ...

    def longest_session_id(self) -> Optional[SessionId]:
        """The session with the most transcript rows of any visibility; ``None`` only without rows. A store with no transcript names one of its sessions (zero messages); which one among equal counts is unspecified."""
        ...

    def sessions_in_workspace(self, session_ids: Sequence[SessionId], workspace: str) -> frozenset[SessionId]:
        """The ids among ``session_ids`` whose row is in ``workspace``, by the rule ``SessionQuery.workspace_key`` filters by."""
        ...

    def picker_session_facts(self, root_ids: Sequence[SessionId], segment_ids: Sequence[SessionId], reply_ids: Sequence[SessionId]) -> PickerFacts:
        """The picker's facts in one read: the ``roots`` of ``root_ids``, the picker columns of ``segment_ids`` and the last reply of each of ``reply_ids``."""
        ...

    def latest_outcomes(self, session_ids: Sequence[SessionId]) -> Mapping[SessionId, str]:
        """How each session's newest settled turn reads, shaped as a preview, in one read: its finished reply (never a row that calls tools, which ``PickerFacts.last_replies`` does show), or, when a failed or safety-refused turn is newer, the notice the transcript shows for it (never its error detail). Until the session's own segment has either, its nearest compression ancestor's stands. Ids with neither are absent."""
        ...

    def subagent_session_ids(self, subagent_id: str, marker_key: str) -> tuple[SessionId, ...]:
        """Ids of the ``subagent``-sourced sessions whose ``model_config`` holds ``subagent_id`` under ``marker_key``, newest ``started_at`` first (ties: id descending). Proves no ownership."""
        ...
