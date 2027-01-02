"""Session maintenance contract: prune, orphan and ghost sweeps, idle archive, logical export and import, foreign import, backend heartbeats and the worktree retention reads.

Every verb is one transaction (the worktree and change-watcher probes are read-only). Composite chores are not verbs: ``session_retention``'s ``run_auto_prune_and_vacuum``, ``run_auto_archive`` and ``archive_sessions``, ``hermes_cli.session_export.assert_exports_safe`` and lineage adoption are helpers outside the store that call these verbs; the plugin hook, retired-media collection and transcript-file removal after a delete run in ``after_sessions_removed`` over the ids a verb returns.

Prune selection: ``older_than_days`` becomes ``last_active_before = now - days * 86400`` unless the criteria set ``last_active_before`` or ``started_before``; a negative value is a ``ValueError``. Only ended rows match unless ``include_open``. Recency (``last_active``) is the freshest of ``last_activity_at`` and the newest stored message timestamp, and ``started_at`` only when the row has neither. ``last_active_before`` also requires an orphan-swept row (``end_reason == ORPHAN_REAP_END_REASON``) to have ended before the cutoff. ``*_like`` filters are case-insensitive substrings, ``provider`` is compared lower-cased, ``cwd_prefix`` is the exact cwd or a path below it, the message bounds read the stored ``message_count``, the token bounds input plus output tokens, the cost bounds the actual cost else the estimate else 0, the tool-call bounds the stored ``tool_call_count``; numeric bounds are inclusive and an empty text filter is unset. ``archived`` is tri-state. Pinned rows, and the unpinned continuations of a pinned segment, are excluded unless ``include_pinned``. ``lineage_tips_only`` drops compression-ended rows and rows titled :data:`~persistence.conversation.sessions.CANONICAL_BOT_CHAT_TITLE`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from datetime import timedelta
from typing import Any, Collection, Iterable, Mapping, Optional, Protocol, Sequence, runtime_checkable

from ..conversation.messages import TranscriptRow
from ..core.identity import JsonValue, SessionId

__all__ = [
    "AUTO_PRUNE_STALE_OPEN_SOURCES",
    "CRON_SUPPRESSED_END_REASON",
    "GHOST_SESSION_MIN_AGE",
    "GHOST_SESSION_SOURCE",
    "IMPORT_MAX_MESSAGES_PER_SESSION",
    "IMPORT_MAX_SESSIONS",
    "IMPORT_MAX_SESSION_BYTES",
    "IMPORT_MAX_TOTAL_BYTES",
    "IMPORT_MAX_TOTAL_MESSAGES",
    "ORPHAN_REAP_END_REASON",
    "PRUNE_FILTER_NAMES",
    "SESSIONS_LIST_REVISION_KEY",
    "SESSIONS_LIST_REVISION_TRIGGERS",
    "SESSION_CHANGE_JOURNAL",
    "SESSION_CHANGE_JOURNAL_ROWS",
    "SESSION_PLACEMENT_FIELDS",
    "SESSION_PROJECTION_FIELDS",
    "ExportedMessage",
    "ForeignImportResult",
    "ForeignOrigin",
    "ForeignTurn",
    "ImportResult",
    "PruneCandidate",
    "PruneCriteria",
    "PruneReclaimEstimate",
    "PruneResult",
    "SessionChangeWindow",
    "SessionExport",
    "SessionExportRow",
    "SessionFingerprint",
    "SessionLineageExport",
    "SessionMaintenance",
    "TreeServeFacts",
    "session_fingerprints",
]

#: ``end_reason`` stamped on rows the orphan sweep ends.
ORPHAN_REAP_END_REASON = "startup_orphan_reap"

#: The ghost prune's source: lazy TUI creation leaves untitled empty rows.
GHOST_SESSION_SOURCE = "tui"

#: A ghost row must have started at least this long ago.
GHOST_SESSION_MIN_AGE = timedelta(hours=24)

#: An open row of a state-owned source must have started at least this long ago for the stale
#: open-empty prune: an empty row holds nothing to resume, so it does not need the orphan sweep's
#: full retention window (a crashed fire's row would otherwise sit open, saturating live-session
#: iteration, for ``retention_days`` before the sweep even closes it).
STALE_OPEN_EMPTY_MIN_AGE = timedelta(hours=24)

#: The sources the stale open-empty prune reaps: the fire-driven lifecycles whose process can die
#: before the first turn. ``cli``, ``api_server`` and ``acp`` are excluded on purpose: a LIVE
#: process there owns an open empty row between turns (an eager ``/new``, a provisioned API
#: session) with no lease, lock or ledger to fence with, and retiring the id would break that
#: session's persistence. Those sources keep the orphan sweep's close-after-retention semantics.
STALE_OPEN_EMPTY_SOURCES: tuple[str, ...] = ("cron", "kanban", "subagent", "tool", "recovered")

#: ``end_reason`` the cron scheduler stamps on a fire whose script or monitor gate suppressed the
#: agent run. Such a row is ended and titled but holds nothing: ``prune_suppressed_cron_sessions``
#: deletes it (with its local creation receipt) once it ended more than ``RETRY_HORIZON_S`` ago.
CRON_SUPPRESSED_END_REASON = "cron_suppressed"

#: Sources whose stale open rows the automatic prune reaps.
AUTO_PRUNE_STALE_OPEN_SOURCES: tuple[str, ...] = ("cli", "cron", "kanban", "acp", "api_server", "subagent", "tool", "recovered")

#: Keyword names the prune filters accept.
PRUNE_FILTER_NAMES = frozenset({
    "last_active_before", "last_active_after", "started_before", "started_after", "source", "title_like", "end_reason", "cwd_prefix",
    "min_messages", "max_messages", "model_like", "provider", "user_id", "chat_id", "chat_type", "branch_like", "min_tokens", "max_tokens",
    "min_tool_calls", "max_tool_calls", "archived", "include_pinned", "lineage_tips_only",
})

#: Import payload limits.
IMPORT_MAX_SESSIONS = 500
IMPORT_MAX_MESSAGES_PER_SESSION = 10_000
IMPORT_MAX_TOTAL_MESSAGES = 50_000
IMPORT_MAX_SESSION_BYTES = 5 * 1024 * 1024
IMPORT_MAX_TOTAL_BYTES = 25 * 1024 * 1024

#: The ``sessions`` columns ``session_projection_digest`` hashes, in order (tui_gateway/change_watcher.py:193-198); the activity columns are left out because the heartbeat restamps them.
SESSION_PROJECTION_FIELDS: tuple[str, ...] = (
    "id", "source", "session_key", "display_name", "model", "parent_session_id", "started_at", "ended_at", "end_reason", "message_count",
    "tool_call_count", "cwd", "git_branch", "git_repo_root", "title", "title_source", "profile_name", "archived", "pinned", "hidden",
    "last_read_at", "handoff_state", "project_id",
)

#: ``state_meta`` key of the session-list revision: one bump per committed change to a projection field.
SESSIONS_LIST_REVISION_KEY = "sessions_list_revision"
#: The ``sessions`` triggers that bump it; a store missing any of them keeps no trustworthy revision.
SESSIONS_LIST_REVISION_TRIGGERS: tuple[str, ...] = (
    "sessions_list_revision_insert", "sessions_list_revision_delete", "sessions_list_revision_update",
)
#: ``(revision INTEGER PRIMARY KEY, session_id)``: the row each revision bump touched, written by the same trigger
#: and capped to the newest ``SESSION_CHANGE_JOURNAL_ROWS``, so a reader names every row a revision span changed.
SESSION_CHANGE_JOURNAL = "sessions_change_journal"
SESSION_CHANGE_JOURNAL_ROWS = 4096

#: The projection fields that place a session in the session tree; with whether it has messages, they make up a
#: fingerprint's ``placement``.
SESSION_PLACEMENT_FIELDS = frozenset({
    "archived", "cwd", "git_branch", "git_repo_root", "hidden", "parent_session_id", "project_id", "source",
})


@dataclass(frozen=True, slots=True)
class SessionFingerprint:
    """Compact digest of one session's projection fields: ``content`` over all of them, ``placement`` over the tree-placing ones."""

    content: bytes
    placement: bytes
    end_reason: str = ""
    parent_session_id: str = ""
    source: str = ""
    is_branch: bool = False
def _digest_values(values: tuple[Any, ...]) -> bytes:
    h = hashlib.blake2b(digest_size=12)
    h.update(repr(values).encode("utf-8", "backslashreplace"))
    return h.digest()


def session_fingerprints(
    rows: Iterable[Sequence[Any]], fields: Sequence[str], *, branch_idx: int | None = None
) -> dict[str, SessionFingerprint]:
    """Fingerprint ``rows`` of ``fields`` values (``fields`` holds ``"id"``) by session id; a row with an empty id is skipped."""
    id_idx = fields.index("id")
    placement_indices = tuple(i for i, col in enumerate(fields) if col in SESSION_PLACEMENT_FIELDS)
    msg_idx = fields.index("message_count") if "message_count" in fields else -1
    end_idx = fields.index("end_reason") if "end_reason" in fields else -1
    parent_idx = fields.index("parent_session_id") if "parent_session_id" in fields else -1
    source_idx = fields.index("source") if "source" in fields else -1
    field_count = len(fields)

    result: dict[str, SessionFingerprint] = {}
    for row in rows:
        row = tuple(row)
        sid = row[id_idx]
        if not sid:
            continue
        content_row = row[:field_count]
        placement_vals = tuple(content_row[i] for i in placement_indices)
        if msg_idx >= 0:
            placement_vals = (*placement_vals, bool((content_row[msg_idx] or 0) > 0))
        result[str(sid)] = SessionFingerprint(
            content=_digest_values(content_row),
            placement=_digest_values(placement_vals),
            end_reason=str(content_row[end_idx] or "") if end_idx >= 0 else "",
            parent_session_id=str(content_row[parent_idx] or "") if parent_idx >= 0 else "",
            source=str(content_row[source_idx] or "").strip().lower() if source_idx >= 0 else "",
            is_branch=bool(row[branch_idx]) if branch_idx is not None and branch_idx < len(row) else False,
        )
    return result

@dataclass(frozen=True, slots=True)
class SessionChangeWindow:
    """What ``session_change_window`` read in one snapshot.

    ``rows`` fingerprints the most recently active sessions (every session unless ``overflow``). ``outside`` holds the
    named or journaled sessions outside ``rows`` that still exist, or is None when more than the caller's cap of those
    ids fall outside ``rows`` (counted before their rows are looked up). ``revision`` is the session-list revision, None
    when the store keeps no change journal with all its revision triggers. ``touched`` is the sessions the journal names
    for revisions after the caller's ``since_revision``, None when the journal does not cover that whole span or the
    store fits the window and the caller did not ask ``touched_only``. ``partial`` means ``rows`` holds only the
    ``touched`` sessions that still exist: one in ``touched`` but not ``rows`` is gone, and every other session is
    unchanged since ``since_revision``.
    """

    rows: Mapping[str, SessionFingerprint]
    outside: Optional[Mapping[str, SessionFingerprint]]
    overflow: bool
    revision: Optional[int] = None
    touched: Optional[frozenset[str]] = None
    partial: bool = False

#: One exported transcript row: the stored row ``MessageRepository.read_transcript`` serves; ``as_wire_row()`` is its exported wire dict.
ExportedMessage = TranscriptRow


@dataclass(frozen=True, slots=True)
class PruneCriteria:
    """The prune filters, in evaluation order; ``source`` is the verbs' positional argument. Times are epoch seconds; an empty text filter is unset. ``include_open`` lifts the ended-session guard (archive only; ``prune_sessions`` refuses it)."""

    last_active_before: Optional[float] = None
    last_active_after: Optional[float] = None
    started_before: Optional[float] = None
    started_after: Optional[float] = None
    title_like: Optional[str] = None
    end_reason: Optional[str] = None
    cwd_prefix: Optional[str] = None
    min_messages: Optional[int] = None
    max_messages: Optional[int] = None
    model_like: Optional[str] = None
    provider: Optional[str] = None
    user_id: Optional[str] = None
    chat_id: Optional[str] = None
    chat_type: Optional[str] = None
    branch_like: Optional[str] = None
    min_tokens: Optional[int] = None
    max_tokens: Optional[int] = None
    min_tool_calls: Optional[int] = None
    max_tool_calls: Optional[int] = None
    archived: Optional[bool] = None
    include_pinned: bool = False
    lineage_tips_only: bool = False
    include_open: bool = False


@dataclass(frozen=True, slots=True)
class PruneCandidate:
    """One dry-run row: ``archived`` is the stored 0/1; ``ended_at`` is None only for an open row under ``include_open``."""

    session_id: SessionId
    source: str
    title: Optional[str]
    model: Optional[str]
    started_at: float
    last_active: Optional[float]
    ended_at: Optional[float]
    message_count: int
    archived: int


@dataclass(frozen=True, slots=True)
class PruneResult:
    """Outcome of ``prune_sessions``: committed deletes and completion state.

    ``incomplete`` means lock contention deferred a later batch or final cleanup.
    The next pass must retry even when there are no remaining candidates.
    """

    count: int
    deleted_ids: tuple[SessionId, ...] = ()
    incomplete: bool = False


@dataclass(frozen=True, slots=True)
class PruneReclaimEstimate:
    """Outcome of ``prune_reclaim_estimate``: the rows the prune selects, every row, the stored bytes of the selected rows' messages and of every message row. ``prunable_bytes`` is 0 and ``total_bytes`` None when nothing is selected; ``total_bytes`` is None when not measured."""

    prunable: int
    total: int
    prunable_bytes: int
    total_bytes: Optional[int]


@dataclass(frozen=True, slots=True)
class SessionExportRow:
    """One exported ``sessions`` row: the 67 columns as stored, in table order (``model_config`` and ``origin_json`` are the stored text, flags the stored 0/1). ``system_prompt`` is resolved through the prompt store; ``tool_names`` is resolved by ``export_session`` and the stored hash in ``export_all``. ``last_active`` is set by ``export_all`` only; ``reset_from`` and ``branched_from`` are the ``_reset_from`` / ``_branched_from`` markers lifted out of ``model_config``. ``as_dict()`` is the row dict: an unset extra has no key."""

    id: SessionId
    runtime_revision: int
    runtime_generation: int
    source: str
    created_source: Optional[str]
    user_id: Optional[str]
    session_key: Optional[str]
    chat_id: Optional[str]
    chat_type: Optional[str]
    thread_id: Optional[str]
    display_name: Optional[str]
    origin_json: Optional[str]
    expiry_finalized: int
    model: Optional[str]
    model_config: Optional[str]
    system_prompt: Optional[str]
    system_prompt_hash: Optional[str]
    parent_session_id: Optional[SessionId]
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
    cwd: Optional[str]
    git_branch: Optional[str]
    git_repo_root: Optional[str]
    git_metadata_generation: int
    billing_provider: Optional[str]
    billing_base_url: Optional[str]
    billing_mode: Optional[str]
    estimated_cost_usd: Optional[float]
    actual_cost_usd: Optional[float]
    cost_status: Optional[str]
    cost_source: Optional[str]
    pricing_version: Optional[str]
    title: Optional[str]
    title_source: Optional[str]
    last_activity_at: Optional[float]
    last_activity_description: Optional[str]
    last_activity_provenance: Optional[str]
    turn_started_at: Optional[float]
    api_call_count: int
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
    archived: int
    auto_archived: int
    pinned: int
    hidden: int
    last_read_at: Optional[float]
    tool_names: Optional[str]
    transcript_revision: int
    prompt_cache_clock: Optional[str]
    project_id: Optional[str]
    last_active: Optional[float] = None
    reset_from: Optional[SessionId] = None
    branched_from: Optional[SessionId] = None

    def as_dict(self) -> dict[str, JsonValue]:
        """The row dict: the columns, then ``last_active``, ``_reset_from`` and ``_branched_from`` when set."""
        out: dict[str, JsonValue] = {f.name: getattr(self, f.name) for f in fields(self)[:-3]}
        extras = (("last_active", self.last_active), ("_reset_from", self.reset_from), ("_branched_from", self.branched_from))
        out.update((key, value) for key, value in extras if value is not None)
        return out


@dataclass(frozen=True, slots=True)
class SessionExport:
    """One exported session: its row and its messages in storage order. Its dict adds ``messages`` (wire rows) and ``timings`` (``export_timings`` over them) to the row."""

    session: SessionExportRow
    messages: tuple[ExportedMessage, ...] = ()


@dataclass(frozen=True, slots=True)
class SessionLineageExport:
    """One compression lineage exported as one logical session: the segments root to tip, their ids, and the merged messages and their count. Its dict is the tip's dict with ``segments``, ``lineage_session_ids``, ``message_count``, ``messages`` and ``timings`` replaced."""

    segments: tuple[SessionExport, ...]
    lineage_session_ids: tuple[SessionId, ...]
    message_count: int
    messages: tuple[ExportedMessage, ...]


@dataclass(frozen=True, slots=True)
class ForeignOrigin:
    """Provenance of a foreign coding-agent snapshot (hermes_cli/foreign_sessions_browser.py): the tool (also the imported session's source), the snapshot path, and the tool's own session id when it has one. Identity is ``foreign_session_id`` when set, else ``path``."""

    tool: str
    path: str
    foreign_session_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.tool:
            raise ValueError("ForeignOrigin.tool must be non-empty")
        if not self.path:
            raise ValueError("ForeignOrigin.path must be non-empty")

    def as_dict(self) -> dict[str, JsonValue]:
        """The ``imported_from`` payload stored in ``origin_json``."""
        return {"tool": self.tool, "path": self.path, "foreign_session_id": self.foreign_session_id}


@dataclass(frozen=True, slots=True)
class ForeignTurn:
    """One imported turn: the foreign parsers yield role-alternating user and assistant text."""

    role: str
    content: str

    def __post_init__(self) -> None:
        if not self.role:
            raise ValueError("ForeignTurn.role must be non-empty")


@dataclass(frozen=True, slots=True)
class ForeignImportResult:
    """Outcome of ``import_foreign_history``: the session id and whether it was already imported."""

    session_id: SessionId
    already_imported: bool


@dataclass(frozen=True, slots=True)
class ImportResult:
    """Outcome of ``import_sessions``. A refused payload is ``ok=False`` with nothing written: ``errors`` holds one ``{"index", "error"[, "session_id"]}`` mapping per rejected entry, or one text per already-deleted id."""

    ok: bool
    imported: int
    skipped: int
    detached: int
    imported_ids: tuple[SessionId, ...] = ()
    skipped_ids: tuple[SessionId, ...] = ()
    errors: tuple[JsonValue, ...] = ()


@dataclass(frozen=True, slots=True)
class TreeServeFacts:
    """What the store says about a retained worktree (hermes_cli/worktree_ops.py:810-835): ``served`` when a session inside it is open or holds an active loop, heartbeat or goal; otherwise the local chat ids of its sessions, for the caller's cron check."""

    served: bool
    chat_ids: frozenset[str] = frozenset()


@runtime_checkable
class SessionMaintenance(Protocol):
    """Maintenance verbs on the handle's bound profile; see the module docstring for the prune selection."""

    def prune_sessions(self, older_than_days: Optional[float] = 90, source: Optional[str] = None, *, criteria: PruneCriteria = PruneCriteria(), exclude_active_write_guards: bool = False, keep_linked_subagents: bool = False, media_root: str) -> PruneResult:
        """Delete the ended rows the whole-lineage selection matches, in one write: a compression ancestor is kept while any continuation after it is not selected; with ``keep_linked_subagents`` (the automatic prune) so is every subagent row, at any depth, of a row that is not selected; with ``exclude_active_write_guards`` a row under a live turn lease or compression lock is skipped (expired guards are reclaimed); a row whose ledger holds work is skipped; deleted ids are retired. Children of deleted rows are detached, never cascaded. ``criteria.include_open`` raises ``ValueError``. ``media_root`` as for ``SessionRepository.delete``."""
        ...

    def prune_empty_ghost_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        """Delete every ended, untitled ``GHOST_SESSION_SOURCE`` row that started more than ``GHOST_SESSION_MIN_AGE`` ago and holds no message row, skipping rows whose ledger holds work, in one write; spared: pinned rows (and continuations of a pinned segment), as every bulk sweep keeps a pin. ``media_root`` as for ``SessionRepository.delete``."""
        ...

    def prune_stale_open_empty_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        """Delete every OPEN row of a ``STALE_OPEN_EMPTY_SOURCES`` source that started more than ``STALE_OPEN_EMPTY_MIN_AGE`` ago, has been equally idle, is untitled and holds no message row, in one write; return the deleted ids. Spared: pinned rows (and continuations of a pinned segment), rows a live turn lease or compression lock guards (expired guards are reclaimed), and rows whose ledger holds work; a local reset/compression conversation is swept only whole, as ``retire_prunable`` fences it. The sources are the fire-driven lifecycles only — a ``cli``/``api_server``/``acp`` row can be a live process's own empty session between turns, so those keep the orphan sweep's close-after-retention semantics. An empty row of a reaped source holds nothing to resume, so unlike the orphan sweep it is deleted outright rather than closed to age another retention window. ``media_root`` as for ``SessionRepository.delete``."""
        ...

    def prune_suppressed_cron_sessions(self, *, media_root: str) -> tuple[SessionId, ...]:
        """Delete every ENDED ``cron`` row whose ``end_reason`` is ``CRON_SUPPRESSED_END_REASON`` (titled or not) that ended more than ``RETRY_HORIZON_S`` ago, has no child rows, holds no message row and carries no ``cron_inbox`` marker, in bounded write batches; return the deleted ids. Such a row is the placeholder of a fire whose gate kept the agent from running, so it holds nothing to resume; a pre-agent failure ends ``cron_suppressed`` too, and the notice it filed into the Inbox lives on the row; until the retry horizon an exact cron submit retry, ``recover`` and startup ``reconcile_pending`` still need the row and its receipt. Each delete retires the row's receipts as any session delete does (its local creation receipt included). Spared: pinned rows (and continuations of a pinned segment), rows a live turn lease or compression lock guards (expired guards are reclaimed), and rows whose ledger holds work; a local reset/compression conversation is swept only whole, as ``retire_prunable`` fences it. Every pass, one that deletes nothing included, also reclaims the deletion tombstones retired more than ``RETRY_HORIZON_S`` ago in the cleanup write phase, as ``prune_sessions`` does; a user delete's marker stays. Independent of ``sessions.auto_prune``: the owner runs it on every install. ``media_root`` as for ``SessionRepository.delete``."""
        ...

    def sweep_orphaned_sessions(self, *, max_idle_seconds: float, sources: tuple[str, ...] = ('tui', 'desktop', 'subagent'), exclude_ids: tuple[str, ...] = (), exclude_pinned: bool = False, heartbeat_staleness_seconds: Optional[float] = None, heartbeat_ownership_grace_seconds: Optional[float] = None, respect_gateway_heartbeats: bool = True) -> tuple[SessionId, ...]:
        """End the open rows of ``sources`` whose ``started_at`` and recency are both older than ``max_idle_seconds``, with ``end_reason = ORPHAN_REAP_END_REASON``, and return their ids. ``max_idle_seconds <= 0`` or no non-empty source returns () without store access. Spared: ``exclude_ids``, pinned rows (and continuations of a pinned segment) under ``exclude_pinned``, rows under a live turn lease or compression lock, and, with ``respect_gateway_heartbeats``, rows a live backend could own (a heartbeat within the staleness window, default ``2 * max_idle_seconds``, whose ``started_at`` is at most the row's ``started_at`` plus the grace, default the staleness). Selection and update are one write."""
        ...

    def compact_settled_results(self) -> int:
        """Compact one bounded batch of the stored results of live sessions' admissions settled more than ``RETRY_HORIZON_S`` ago, as session retirement compacts a deleted session's, in one write: the final response, outcome flags and usage stay, the turn's transcript copies go. A result ages from the first call after its settlement and an admission that is not settled is never touched. Returns the number compacted; 0 without a write when nothing is due."""
        ...

    def auto_archive_lineage(self, session_id: SessionId) -> bool:
        """The idle sweep's archive of one match: archive the session's compression lineage in one write, stamping ``auto_archived`` only on rows this call archives. True when the lineage exists."""
        ...

    def import_foreign_history(self, origin: ForeignOrigin, messages: Sequence[ForeignTurn], *, title: str, cwd: Optional[str], profile: str) -> ForeignImportResult:
        """Adopt or mint the session for ``origin``. The id is minted and the payload validated by the ``import_sessions`` rules before the write (a refusal raises ``ValueError`` with the first error text); then one write re-checks the origin (already imported: its id with ``already_imported=True``), suffixes a title another row holds with `` (<last 12 id characters>)``, inserts the row and its messages as an import does, and stores ``{"imported_from": origin}`` as ``origin_json`` and ``profile`` as ``profile_name``."""
        ...

    def register_backend_heartbeat(self, *, backend_id: str, pid: int, started_at: float, last_heartbeat: Optional[float] = None, profile: str = '', host: str = '') -> None:
        """Upsert this backend's liveness row by ``backend_id``; ``last_heartbeat`` None stamps now. An empty ``backend_id`` writes nothing."""
        ...

    def clear_backend_heartbeat(self, backend_id: str) -> bool:
        """Delete the heartbeat row of ``backend_id``; True when a row was deleted. An empty id returns False without a write."""
        ...

    def import_sessions(self, sessions: Sequence[Mapping[str, JsonValue]]) -> ImportResult:
        """Import session dicts as ``export_session`` / ``export_all`` produce them. More than ``IMPORT_MAX_SESSIONS`` entries raises ``ValueError``. Every entry is validated first (an object with an id, no duplicate id, a message list within the per-session and total limits, typed text, JSON and number fields); any rejection returns ``ok=False`` with every error and writes nothing. In one write: an id deleted here refuses the whole payload by name; an existing id is skipped; each new row is inserted with ``source`` defaulting to ``import``, the flags kept (``auto_archived`` only on an archived row), the routing, handoff, rewind and activity columns reset, and its messages inserted (a message with a false ``active`` restored archived, compacted per its flag); the counters count live rows. A parent edge is kept when the parent exists in the store or the payload and closes no cycle, else the child is detached and counted."""
        ...

    def list_prune_candidates(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *, criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = False) -> tuple[PruneCandidate, ...]:
        """The matching rows ordered by recency then ``started_at``; ``whole_lineages`` applies the prune's ancestor rule."""
        ...

    def count_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *, criteria: PruneCriteria = PruneCriteria(), pinned_only: bool = False) -> int:
        """The number of rows ``list_prune_candidates`` would return without ``whole_lineages``; ``pinned_only`` counts only rows carrying the pin themselves, pinned rows included."""
        ...

    def count_open_prune_matches(self, older_than_days: Optional[float] = None, source: Optional[str] = None, *, criteria: PruneCriteria = PruneCriteria()) -> int:
        """The number of open rows the same selection would match with only the ended guard inverted; 0 without a read when ``criteria.include_open`` is set."""
        ...

    def prune_reclaim_estimate(self, older_than_days: Optional[float], source: Optional[str] = None, *, criteria: PruneCriteria = PruneCriteria(), whole_lineages: bool = True, keep_linked_subagents: bool = False, measure_total_bytes: bool = True) -> PruneReclaimEstimate:
        """The prune's selection counted against every row, then, only when it selects a row, the stored size of the selected rows' messages and, with ``measure_total_bytes``, of every message row (hermes_cli/prune_advisor.py:171-191). The selection and its cutoff are built once, as ``list_prune_candidates`` builds them, with ``keep_linked_subagents`` as ``prune_sessions`` does. A message row's size is the summed stored length of its text and binary fields; active and inactive rows both count. A negative ``older_than_days`` raises ``ValueError``."""
        ...

    def list_idle_archive_candidates(self, idle_days: float, *, exclude_pinned: bool = True) -> tuple[SessionId, ...]:
        """The unarchived lineage tips (``end_reason`` not ``compression``) whose recency is older than ``idle_days``, ordered by ``started_at``; pinned rows and continuations of a pinned segment are left out under ``exclude_pinned``, and the hidden canonical Bot Chat always. A negative ``idle_days`` returns ()."""
        ...

    def export_session(self, session_id: SessionId, include_compacted: bool = False, include_inactive: bool = False) -> Optional[SessionExport]:
        """The session's row and its messages, or None for an unknown id. Messages are the active rows; ``include_compacted`` reads the display projection (compaction-archived turns included, deduplicated); ``include_inactive`` every row in storage order with its flags. Queued usage is flushed before the row is read."""
        ...

    def export_session_lineage(self, session_id: SessionId, include_compacted: bool = False, include_inactive: bool = False) -> Optional[SessionLineageExport]:
        """The compression lineage of ``session_id`` exported root to tip: the lineage holds the later segments only when ``session_id`` itself is part of it; an explicit fork child is its own lineage. None for an unknown id."""
        ...

    def export_all(self, source: Optional[str] = None, include_compacted: bool = False, include_inactive: bool = False) -> tuple[SessionExport, ...]:
        """Every session (of ``source`` when given) with its messages, ordered by recency, ``started_at`` and id descending, at most 100000. Rows carry ``last_active`` and the stored ``tool_names``; no usage flush."""
        ...

    def assert_export_safe(self, session_id: SessionId, max_messages: int) -> int:
        """The session's stored message rows (every visibility) counted up to ``max_messages + 1``; above ``max_messages`` raises ``ExportTooLarge(session_id, message_count, limit)``. ``max_messages == 0`` returns 0 without a read; a negative value raises ``ValueError``."""
        ...

    def find_foreign_import(self, origin: ForeignOrigin) -> Optional[SessionId]:
        """The session imported from ``origin``: a row of source ``origin.tool`` whose ``origin_json.imported_from`` names the tool and the same foreign id, or, without one, the same path."""
        ...

    def session_projection_revision(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[int, int]]:
        """Opaque, comparable session-list revision and store generation stamp; None if the store keeps none (use ``session_projection_digest``)."""
        ...

    def session_projection_digest(self, *, busy_timeout_s: float = 0.05) -> Optional[tuple[tuple[str, ...], bytes]]:
        """The ``SESSION_PROJECTION_FIELDS`` the store has and a 16-byte digest over those columns of every row ordered by id (tui_gateway/change_watcher.py:205-262); None when the store has no sessions table. Contention past ``busy_timeout_s`` raises ``StoreContention``."""
        ...

    def session_change_window(self, *, max_rows: int, named_ids: Collection[str] = (), since_revision: Optional[int] = None, max_outside: int, touched_only: bool = False, busy_timeout_s: float = 0.05) -> Optional[SessionChangeWindow]:
        """One read, in one snapshot, of what the change watcher diffs (tui_gateway/change_notice_log.py): fingerprints over the ``SESSION_PROJECTION_FIELDS`` the store has, of every session, or, when there are more than ``max_rows``, of the newest ``max_rows`` by ``COALESCE(last_activity_at, started_at)`` then ``started_at``, both descending. With overflow, ``touched`` is read for ``(since_revision, revision]`` and ``outside`` fingerprints the sessions of ``named_ids`` and ``touched`` not in the window (None when more than ``max_outside`` of those ids are not in it). With ``touched_only``, a store of any size whose journal covers the whole ``(since_revision, revision]`` span and names at most ``max_outside`` sessions answers ``partial`` with the fingerprints of ``touched`` alone; otherwise the answer is the full one above. A negative ``max_rows`` or ``max_outside`` raises ``ValueError``. A backend that keeps no change journal answers ``revision`` and ``touched`` None, so its caller full-refreshes a store over ``max_rows`` on every change. None when the store has no ``sessions`` table with an ``id`` column, or overflows without both activity columns. Contention past ``busy_timeout_s`` on the verb's reads raises ``StoreContention``; opening the handle waits the handle's own patience (``open_persistence_reader(..., patience_s=...)``)."""
        ...

    def retained_tree_is_live(self, worktree_path: str, *, pending_only: bool = False) -> bool:
        """Whether a session whose cwd is the tree or below it has a non-terminal admission, or (without ``pending_only``) any message (hermes_cli/worktree_ops.py:886-907)."""
        ...

    def tree_served_sessions(self, worktree_path: str) -> TreeServeFacts:
        """Whether a session inside the tree is open or has an active ``loop:``, ``heartbeat:`` or ``goal:`` state row (a row that is not JSON, or has no status, counts as active); when not served, the chat ids of the sessions inside it (hermes_cli/worktree_ops.py:804-835)."""
        ...
