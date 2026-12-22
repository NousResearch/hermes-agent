"""ACP session manager — maps ACP sessions to Hermes AIAgent instances.

Sessions are persisted to the shared session store (``~/.hermes/state.db``) so they
survive process restarts and appear in ``session_search``; ``load_session`` /
``resume_session`` after an editor reconnect restore the full history from there.
"""
from __future__ import annotations

from hermes_constants import get_hermes_home, translate_cwd_for_wsl_backend, windows_path_to_wsl

import copy
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from datetime import datetime, timezone, UTC
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _same_origin(a: str, b: str) -> bool:
    from utils import base_url_origin
    origin = base_url_origin(a)
    return bool(origin[1]) and origin == base_url_origin(b)


def _translate_acp_cwd(cwd: str) -> str:
    """Translate Windows ACP cwd values (``E:\\Projects``, ``\\\\wsl.localhost\\``) to POSIX form
    when Hermes runs in WSL so agents, tools, and persisted sessions agree; no-op elsewhere."""
    return translate_cwd_for_wsl_backend(str(cwd))


def _normalize_cwd_for_compare(cwd: str | None) -> str:
    expanded = os.path.expanduser(str(cwd or ".").strip() or ".")

    # Windows drive paths -> WSL mount form so history filters match across hosts.
    translated = windows_path_to_wsl(expanded)
    if translated is not None:
        expanded = translated
    elif re.match(r"^/mnt/[A-Za-z]/", expanded):
        expanded = f"/mnt/{expanded[5].lower()}/{expanded[7:]}"

    # realpath resolves symlink aliases (macOS ``/var`` vs ``/private/var``, ``/tmp`` vs
    # ``/private/tmp``) that otherwise drop a workspace's own sessions; it is lexical
    # for missing paths (e.g. WSL-translated drives).
    try:
        # Resolve symlink aliases so equivalent spellings of the same directory compare equal — macOS
        # reports editor workspaces as ``/var/...`` while sessions get stored under ``/private/var/...``
        # (and ``/tmp`` vs ``/private/tmp``), which made ACP history filters silently drop a workspace's own
        # sessions. WSL-translated Windows drives — keep the previous normpath behavior. Ported from
        # PrimeIntellect-ai/prime-agent#628.
        return os.path.realpath(expanded)
    except OSError:
        return os.path.normpath(expanded)


def _build_session_title(title: Any, preview: Any, cwd: str | None) -> str:
    leaf = os.path.basename(str(cwd or "").rstrip("/\\"))
    return str(title or "").strip() or str(preview or "").strip() or leaf or "New thread"


def _format_updated_at(value: Any) -> str | None:
    if value is None or (isinstance(value, str) and value.strip()):
        return value
    try:
        return datetime.fromtimestamp(float(value), tz=UTC).isoformat()
    except Exception:
        return None


def _updated_at_sort_key(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip() if value is not None else ""
    if not raw:
        return float("-inf")
    for parse in (lambda s: datetime.fromisoformat(s).timestamp(), float):
        try:
            return parse(raw)
        except Exception:
            continue
    return float("-inf")


def _acp_stderr_print(*args, **kwargs) -> None:
    """Route incidental AIAgent output to stderr; ACP reserves stdout for JSON-RPC."""
    kwargs.setdefault("file", sys.stderr)
    print(*args, **kwargs)


def _register_task_cwd(task_id: str, cwd: str) -> None:
    """Bind a task/session id to the editor cwd for tools. Zed may send a Windows cwd while
    the ACP process runs in WSL; tools need the WSL mount or subprocess creation fails."""
    if not task_id:
        return
    try:
        from tools.terminal_tool import register_task_env_overrides
        register_task_env_overrides(task_id, {"cwd": _translate_acp_cwd(cwd)})
    except Exception:
        logger.debug("Failed to register ACP task cwd override", exc_info=True)


def _expand_acp_enabled_toolsets(toolsets: list[str] | None = None,
                                 mcp_server_names: list[str] | None = None) -> list[str]:
    """Return ACP toolsets plus explicit MCP server toolsets for this session."""
    names = [n for n in (["hermes-acp"] if toolsets is None else toolsets) if n]
    names += [f"mcp-{s}" for s in (mcp_server_names or []) if s]
    return list(dict.fromkeys(names))


def _parse_model_config(mc: Any) -> dict:
    """Decode a persisted model_config JSON blob; ``{}`` when absent/invalid/non-dict."""
    try:
        meta = json.loads(mc) if mc else None
    except (json.JSONDecodeError, TypeError):
        meta = None
    return meta if isinstance(meta, dict) else {}


def _session_info(sid: str, cwd: str, model: Any, history_len: int, title: Any, preview: Any,
                  updated_at: Any) -> dict[str, Any]:
    return {"session_id": sid, "cwd": cwd, "model": model, "history_len": history_len,
            "title": _build_session_title(title, preview, cwd), "updated_at": _format_updated_at(updated_at)}


def _first_user_preview(history: list[dict[str, Any]], default: str) -> str:
    return next((str(m.get("content") or "").strip() for m in history
                 if m.get("role") == "user" and str(m.get("content") or "").strip()), default)


def _store_handle(db: Any) -> Any:
    """The storage interface handle of ``db``: ``db`` itself when it is one, else None."""
    from persistence_assembly import Persistence
    return db if isinstance(db, Persistence) else None


# Message-dict key -> ``NewMessage`` field for the keys a transcript write persists.
_NEW_MESSAGE_FIELDS = (
    ("timestamp", "timestamp"), ("tool_calls", "tool_calls"), ("tool_name", "tool_name"),
    ("tool_call_id", "tool_call_id"), ("display_kind", "display_kind"), ("_compressed_summary", "compressed_summary"),
    ("api_content", "api_content"), ("display_metadata", "display_metadata"), ("observed", "observed"),
    ("effect_disposition", "effect_disposition"), ("finish_reason", "finish_reason"), ("reasoning", "reasoning"),
    ("reasoning_content", "reasoning_content"), ("reasoning_details", "reasoning_details"),
    ("codex_reasoning_items", "codex_reasoning_items"), ("codex_message_items", "codex_message_items"),
    ("message_uid", "message_uid"), ("_absorbed_message_uids", "absorbed_message_uids"),
    ("_tool_call_uids", "tool_call_uids"), ("_tool_call_uid", "tool_call_uid"), ("token_count", "token_count"),
    ("data_use", "data_use"),
)


def _new_message(msg: dict[str, Any]) -> Any:
    """One live message dict as the ``NewMessage`` a transcript write takes; ``message_id`` stands in for a missing
    ``platform_message_id``."""
    from persistence.conversation.messages import NewMessage
    fields = {name: msg[key] for key, name in _NEW_MESSAGE_FIELDS if msg.get(key) is not None}
    for name in ("tool_calls", "absorbed_message_uids", "data_use"):
        if isinstance(fields.get(name), list):
            fields[name] = tuple(fields[name])
    for name in ("compressed_summary", "observed"):
        if name in fields:
            fields[name] = bool(fields[name])
    platform_message_id = msg.get("platform_message_id") or msg.get("message_id")
    if platform_message_id:
        fields["platform_message_id"] = platform_message_id
    return NewMessage(role=msg.get("role", "unknown"), content=msg.get("content"), **fields)


def _stamp_rows(history: list[dict[str, Any]], rows: Any) -> None:
    """Carry each written row's identity onto its live message dict, as the store stamps a dict it inserts."""
    for msg, row in zip(history, rows):
        msg["message_uid"] = row.message_uid
        if row.tool_call_uids:
            msg["_tool_call_uids"] = dict(row.tool_call_uids)
        if row.tool_call_uid:
            msg["_tool_call_uid"] = row.tool_call_uid
        msg["timestamp"], msg["_row_id"] = row.timestamp, int(row.id)
        if row.db_row_snapshot is not None:
            msg["_db_row_snapshot"] = row.db_row_snapshot


def _new_idle_event() -> threading.Event:
    ev = threading.Event()
    ev.set()
    return ev


@dataclass
class SessionState:
    """Tracks per-session state for an ACP-managed Hermes agent."""

    session_id: str
    agent: Any  # AIAgent instance
    cwd: str = "."
    model: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    cancel_event: Any = None  # threading.Event
    is_running: bool = False
    turn_idle: threading.Event = field(default_factory=_new_idle_event)
    closed: bool = False
    deferred_memory_shutdown: bool = False

    def release(self, *, clear_running: bool = False, clear_command: bool = False) -> bool:
        """Clear busy flag(s) under ``runtime_lock`` and return True if deferred memory shutdown must run."""
        if clear_running:
            self.is_running = False
        if clear_command:
            self.command_op = False
        if self.is_running or self.command_op:
            return False
        self.turn_idle.set()
        if not self.deferred_memory_shutdown:
            return False
        self.deferred_memory_shutdown = False
        return True

    def shutdown_memory(self) -> None:
        """Commit memory providers with the live transcript so on_session_end sees real messages."""
        shutdown = getattr(self.agent, "shutdown_memory_provider", None)
        if not callable(shutdown):
            return
        session_msgs = getattr(self.agent, "_session_messages", None)
        if isinstance(session_msgs, list):
            shutdown(session_msgs)
        else:
            shutdown()
    # A state-mutating slash command (/reset, /compress, /model) is in flight. Turn claims
    # must queue behind it: /compress's LLM call and /model's agent rebuild take seconds, so
    # a bare is_running check in the slash thread would leave a check-then-act window where
    # a prompt claims the turn mid-mutation.
    command_op: bool = False
    queued_prompts: list[str] = field(default_factory=list)
    runtime_lock: Any = field(default_factory=threading.Lock)
    current_prompt_text: str = ""
    interrupted_prompt_text: str = ""
    # Per-session allocator for ACP assistant messageIds (lazily created by
    # the server so streamed chunks group into distinct assistant replies).
    message_ids: Any = None


class SessionManager:
    """Thread-safe manager for ACP sessions backed by Hermes AIAgent instances.

    Sessions are held in-memory for fast access **and** persisted to the shared
    session store so they survive restarts and are searchable via ``session_search``."""

    def __init__(self, agent_factory=None, db=None):
        """``agent_factory``: AIAgent-like factory (tests); default builds a real AIAgent from
        the runtime provider config. ``db``: the session store; default lazily opens ``~/.hermes/state.db``."""
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()
        # Serializes DB restores: session construction runs off the event loop, so two
        # overlapping session/load for one id must share a single agent build.
        self._restore_lock = threading.Lock()
        self._agent_factory = agent_factory
        self._db_instance = db  # None → lazy-init on first use
        # The storage interface handle on the same store file; every session read and write goes through it.
        self._persistence = _store_handle(db)
        self._cwd_backfilled = False

    # ---- public API ---------------------------------------------------------

    def create_session(self, cwd: str = ".") -> SessionState:
        """Create a new session with a unique ID and a fresh AIAgent."""
        cwd = _translate_acp_cwd(cwd)
        session_id = str(uuid.uuid4())
        agent = self._make_agent(session_id=session_id, cwd=cwd)
        state = self._install_state(session_id, agent, cwd, getattr(agent, "model", "") or "", [])
        logger.info("Created ACP session %s (cwd=%s)", session_id, cwd)
        return state

    def get_session(self, session_id: str) -> Optional[SessionState]:
        """Return the session, transparently restoring it from the DB (e.g. after
        a process restart) when it is not in memory; ``None`` if unknown."""
        with self._lock:
            state = self._sessions.get(session_id)
        if state is not None:
            return state
        with self._restore_lock:
            with self._lock:
                state = self._sessions.get(session_id)  # a concurrent restore may have installed it
            return state if state is not None else self._restore(session_id)

    def fork_session(self, session_id: str, cwd: str = ".") -> Optional[SessionState]:
        """Deep-copy a session's history into a new session."""
        cwd = _translate_acp_cwd(cwd)
        original = self.get_session(session_id)  # checks DB too
        if original is None:
            return None
        new_id = str(uuid.uuid4())
        agent = self._make_agent(session_id=new_id, cwd=cwd, model=original.model or None)
        model = getattr(agent, "model", original.model) or original.model
        state = self._install_state(new_id, agent, cwd, model, copy.deepcopy(original.history))
        logger.info("Forked ACP session %s -> %s", session_id, new_id)
        return state

    def list_sessions(self, cwd: str | None = None) -> list[dict[str, Any]]:
        """Return lightweight info dicts for all sessions (memory + database)."""
        normalized_cwd = _normalize_cwd_for_compare(cwd) if cwd else None
        persisted_rows = self._catalog_rows()

        def _matches(session_cwd: str) -> bool:
            return not normalized_cwd or _normalize_cwd_for_compare(session_cwd) == normalized_cwd

        # In-memory sessions first.
        with self._lock:
            seen_ids = set(self._sessions.keys())
            results = []
            for s in self._sessions.values():
                if not s.history or not _matches(s.cwd):
                    continue
                persisted = persisted_rows.get(s.session_id, {})
                results.append(_session_info(
                    s.session_id, s.cwd, s.model, len(s.history), persisted.get("title"),
                    _first_user_preview(s.history, persisted.get("preview") or ""),
                    persisted.get("last_active") or persisted.get("started_at") or time.time(),
                ))

        # Then persisted sessions not currently in memory.
        for sid, row in persisted_rows.items():
            message_count = int(row.get("message_count") or 0)
            session_cwd = _parse_model_config(row.get("model_config")).get("cwd", ".")
            if sid in seen_ids or message_count <= 0 or not _matches(session_cwd):
                continue
            results.append(_session_info(
                sid, session_cwd, row.get("model") or "", message_count, row.get("title"),
                row.get("preview"), row.get("last_active") or row.get("started_at"),
            ))

        results.sort(key=lambda item: _updated_at_sort_key(item.get("updated_at")), reverse=True)
        return results

    def _catalog_rows(self) -> dict[str, dict[str, Any]]:
        from acp_adapter.catalog import read_catalog_rows
        handle = self._persistence
        return read_catalog_rows(handle.scope.profile_dir if handle is not None else get_hermes_home())

    def display_history(self, session_id: str) -> Optional[list[dict[str, Any]]]:
        """The DURABLE DISPLAY projection for a session (``include_compacted``): what a reopened
        editor should show, which is a SUPERSET of the active-only model history. In particular it
        keeps a safety-refused turn's retained ``content_refused`` row, which the model context
        dropped (``active = 0``). ``None`` when the DB is unavailable (e.g. a test agent factory),
        so callers fall back to the in-memory model history."""
        from persistence.conversation.messages import ConversationRequest, TranscriptView
        db = self._get_db()
        if db is None:
            return None
        try:
            return [message.as_openai_message() for message in db.messages.read_conversation(
                session_id, ConversationRequest(view=TranscriptView.DISPLAY))]
        except Exception:
            logger.debug("Failed to load ACP display history for %s", session_id, exc_info=True)
            return None

    def update_cwd(self, session_id: str, cwd: str) -> Optional[SessionState]:
        """Update the working directory for a session and its tool overrides."""
        cwd = _translate_acp_cwd(cwd)
        state = self.get_session(session_id)  # checks DB too
        if state is None:
            return None
        state.cwd = cwd
        _register_task_cwd(session_id, cwd)
        self._persist(state)
        # Promote the authoritative column and claim an ordering generation, the
        # same contract tui_gateway/session_workdir.py uses: a git probe may only
        # publish while its generation is still current, so a slow probe for a
        # previous workspace cannot overwrite a newer claim (A -> B -> A).
        self._schedule_git_metadata(state, self._claim_cwd_generation(state))
        return state

    def remove_session(self, session_id: str) -> Optional[SessionState]:
        """Drop a session from memory (its stored transcript stays loadable); the dropped state, or None."""
        with self._lock:
            return self._sessions.pop(session_id, None)

    def save_session(self, session_id: str) -> None:
        """Persist a session; called by the server after prompt completion,
        history-mutating slash commands, and model switches."""
        with self._lock:
            state = self._sessions.get(session_id)
        if state is not None:
            self._persist(state)

    def end_all_sessions(self, end_reason: str = "acp_disconnect") -> int:
        """Stamp ``ended_at`` on every live session (#118216).

        ACP v0.9 has no per-session destroy, so the stdio shutdown that ends
        this process is the session end: the client that drove the
        conversation is gone. Without this writer, source='acp' rows keep
        ``ended_at`` NULL forever and the ended-session guard shared by
        prune/archive (``hermes_state_maintenance``) can never reach them.
        A later load/resume reopens the row (see ``_restore``), the same
        contract the TUI gateway's resume path uses. Best-effort: teardown
        must never raise. Returns the number of sessions ended.
        """
        persistence = self._get_persistence()
        if persistence is None:
            return 0
        with self._lock:
            session_ids = list(self._sessions.keys())
        ended = 0
        for session_id in session_ids:
            try:
                persistence.sessions.end(session_id, end_reason)
                ended += 1
            except Exception:
                logger.debug("Failed to end ACP session %s", session_id, exc_info=True)
        if ended:
            logger.info("Ended %d ACP session(s) on shutdown (%s)", ended, end_reason)
        return ended

    # ---- persistence via the session store -----------------------------------

    def _install_state(self, session_id: str, agent: Any, cwd: str, model: str,
                       history: list[dict[str, Any]], *, persist: bool = True) -> SessionState:
        """Build a SessionState, register it in memory, bind its cwd for tools, optionally persist."""
        state = SessionState(session_id=session_id, agent=agent, cwd=cwd, model=model,
                             history=history, cancel_event=threading.Event())
        with self._lock:
            self._sessions[session_id] = state
        _register_task_cwd(session_id, cwd)
        if persist:
            self._persist(state)
        return state

    def _get_db(self):
        """Lazily open the process-shared session store; ``None`` if unavailable (e.g. import
        error in a minimal test env). ``HERMES_HOME`` is resolved here, not at import time, so
        test fixtures that change the env var later are honoured. The store is the one in-process
        tools (delegation, session_search, goals) also open, so the ACP server holds ONE writer on
        state.db instead of two (#100896); it is its own storage interface handle."""
        if self._db_instance is None:
            try:
                from persistence_assembly import open_persistence, profile_scope
                self._db_instance = open_persistence(profile_scope(home=get_hermes_home()), eager=True)
            except Exception:
                logger.debug("Session store unavailable for ACP persistence", exc_info=True)
        if self._db_instance is not None and self._persistence is None:
            self._persistence = _store_handle(self._db_instance)
        if self._persistence is not None and not self._cwd_backfilled:
            # Rows minted before the adapter wrote the cwd column still carry the workspace
            # in model_config; one idempotent UPDATE per process repairs them (#115705).
            self._cwd_backfilled = True
            try:
                repaired = self._persistence.sessions.backfill_acp_session_cwds()
                if repaired:
                    logger.info("Backfilled cwd for %d ACP session(s) from model_config", repaired)
            except Exception:
                logger.debug("ACP session cwd backfill failed", exc_info=True)
        return self._db_instance

    def _get_persistence(self):
        """The storage interface handle of the store ``_get_db`` holds; ``None`` while there is none."""
        return self._persistence if self._get_db() is not None else None

    def _persist(self, state: SessionState) -> None:
        """Create/update the session record, then sync the live message set."""
        from persistence.conversation.messages import ReplaceMode
        from persistence.conversation.sessions import NewSession, ReplaceSessionConfig
        db = self._get_db()
        persistence = self._persistence if db is not None else None
        if persistence is None:
            return

        # Ensure model is a plain string (not a MagicMock or other proxy).
        model_str = str(state.model) if state.model else None
        session_meta = {"cwd": state.cwd}
        for key in ("provider", "base_url", "api_mode"):
            # Prefer the route's named form (``custom:<name>``) for provider: the bare kind a
            # named custom provider leaves on agent.provider cannot be re-resolved on resume (#139908).
            if key == "provider":
                value = getattr(state.agent, "provider_route", None) or getattr(state.agent, key, None)
            else:
                value = getattr(state.agent, key, None)
            if isinstance(value, str) and value.strip():
                session_meta[key] = value.strip()

        try:
            if persistence.sessions.get(state.session_id) is None:
                if not state.history:
                    # Empty editor probes stay ephemeral; copied fork history persists.
                    return
                persistence.sessions.create(NewSession(session_id=state.session_id, source="acp", model=model_str,
                                                       model_config=session_meta, cwd=state.cwd or None))
            else:
                try:
                    persistence.sessions.replace_session_config(
                        state.session_id, ReplaceSessionConfig(model_config=session_meta, model=model_str))
                except Exception:
                    logger.debug("Failed to update ACP session metadata", exc_info=True)
                # The create branch above is not the live path: an agent that owns
                # persistence to this same DB flushes the transcript incrementally,
                # so the row already exists by the time we get here.
                # update_session_meta touches only model_config/model, so without
                # this promotion the column stays NULL for the whole session and
                # Desktop files it as unassigned. Claiming a generation keeps the
                # A -> B -> A ordering contract shared with update_cwd().
                if state.cwd:
                    self._schedule_git_metadata(state, self._claim_cwd_generation(state))

            # An agent that owns persistence to this same DB already flushed the transcript
            # incrementally (append_message) and keeps pre-compaction turns as archived
            # active=0 rows; replace_messages() would DELETE those (and, after a compression
            # id rotation, clobber the ended parent transcript). Skip it in that case.
            # Calling replace_messages() here would then be a redundant double-write that DELETEs exactly
            # those archived rows (and, after a compression-driven id rotation where agent.session_id no
            # longer equals state.session_id, clobbers the ended parent transcript) — silent data loss for
            # any ACP conversation long enough to compress. Only fall back to the destructive atomic replace
            # when the agent is NOT persisting itself to this DB (e.g. a test agent factory, or a fresh
            # create/fork whose copied history the agent has not flushed yet). That path still rolls back on
            # a mid-rewrite failure so the previously persisted conversation survives (salvaged from
            # #13675).
            agent = state.agent
            if getattr(agent, "_session_db", None) is db and getattr(agent, "_session_db_created", False):
                return
            # A non-owning agent (model switch, /restore: fresh agent, _session_db_created=False)
            # may still sit on archived rows, so replace ONLY the active=1 set: on a fresh
            # create/fork every row is active (== full replace), and archived rows survive.
            # Unconditional because an existence probe would fail OPEN on DB error and can
            # race a concurrent archive_and_compact. Still rolls back on mid-rewrite failure.
            from session_rules.recovery import without_projected_orphans
            durable = without_projected_orphans(state.history)
            result = persistence.messages.replace_transcript(
                state.session_id, [_new_message(m) for m in durable], ReplaceMode.PRESERVE_EXISTING_ARCHIVE)
            _stamp_rows(durable, result.rows)
        except Exception:
            logger.warning("Failed to persist ACP session %s", state.session_id, exc_info=True)

    def _claim_cwd_generation(self, state: SessionState) -> Optional[int]:
        """Write the cwd column and return its new git-metadata generation.

        Returns None when the row does not exist yet (a contentless session is
        deliberately ephemeral until it has history) or the DB is unavailable.
        """
        persistence = self._get_persistence()
        if persistence is None or not state.cwd:
            return None
        try:
            return persistence.sessions.update_cwd(state.session_id, state.cwd)
        except Exception:
            logger.debug("Failed to persist ACP session cwd column for %s",
                         state.session_id, exc_info=True)
            return None

    def _schedule_git_metadata(self, state: SessionState, generation: Optional[int]) -> None:
        """Probe git off the critical path and publish under ``generation``.

        ``session/new`` is on the editor's interactive path; ``git rev-parse``
        on a cold or networked filesystem is not something to put in front of
        the user. The generation guard in ``publish_session_git_metadata``
        means a slow probe for a previous workspace is dropped rather than
        applied to the new one.
        """
        if not generation or not state.cwd:
            return

        session_id, cwd = state.session_id, state.cwd

        def _run() -> None:
            try:
                from tui_gateway import git_probe
                branch, root = git_probe.branch(cwd), git_probe.common_repo_root(cwd)
                if not (branch or root):
                    return
                persistence = self._get_persistence()
                if persistence is not None:
                    persistence.sessions.publish_git_metadata(session_id, cwd, generation, branch, root)
            except Exception:
                logger.debug("Failed to publish ACP git metadata for %s", session_id, exc_info=True)

        threading.Thread(target=_run, name=f"acp-git-meta-{session_id[:8]}", daemon=True).start()

    def _restore(self, session_id: str) -> Optional[SessionState]:
        """Load an ACP session from the database into memory, recreating the AIAgent."""
        from persistence.conversation.messages import ConversationRequest
        persistence = self._get_persistence()
        if persistence is None:
            return None
        try:
            row = persistence.sessions.get(session_id)
        except Exception:
            logger.debug("Failed to query DB for ACP session %s", session_id, exc_info=True)
            return None
        if row is None or row.source != "acp":
            return None

        # A previous adapter process stamped the row ended at its stdio
        # shutdown (#118216); resuming the conversation reopens it, the same
        # contract the TUI gateway's cold-resume path uses.
        if row.ended_at is not None:
            try:
                persistence.sessions.reopen(session_id)
            except Exception:
                logger.debug("Failed to reopen ACP session %s", session_id, exc_info=True)

        meta = dict(row.model_config)
        cwd, model = meta.get("cwd", "."), row.model or None

        # repair_alternation: this list becomes the resumed agent's LIVE conversation; a durable
        # ``user;user`` violation in state.db would otherwise re-fire the pre-request repair every request.
        try:
            history = [message.as_openai_message() for message in persistence.messages.read_conversation(
                session_id, ConversationRequest(repair_alternation=True))]
        except Exception:
            logger.warning("Failed to load messages for ACP session %s", session_id, exc_info=True)
            history = []

        try:
            agent = self._make_agent(
                session_id=session_id, cwd=cwd, model=model, api_mode=meta.get("api_mode") or None,
                requested_provider=meta.get("provider") or row.billing_provider,
                base_url=meta.get("base_url") or row.billing_base_url)
        except Exception:
            logger.warning("Failed to recreate agent for ACP session %s", session_id, exc_info=True)
            return None
        state = self._install_state(session_id, agent, cwd, model or getattr(agent, "model", "") or "",
                                    history, persist=False)
        logger.info("Restored ACP session %s from DB (%d messages)", session_id, len(history))
        return state

    # ---- internal -----------------------------------------------------------

    def _make_agent(self, *, session_id: str, cwd: str, model: str | None = None,
                    requested_provider: str | None = None, base_url: str | None = None, api_mode: str | None = None,
                    enabled_toolsets: list[str] | None = None, disabled_toolsets: list[str] | None = None):
        """``enabled_toolsets``/``disabled_toolsets`` carry a live session's toolsets into a rebuild; ``None`` derives
        them from config (fresh session)."""
        if self._agent_factory is not None:
            return self._agent_factory()

        from run_agent import AIAgent
        from agent.skill_utils import parse_config_string_list
        from hermes_cli.config import load_config
        from hermes_cli.runtime_provider import resolve_runtime_provider
        from tools.toolsets import _get_platform_tools, enabled_mcp_server_names
        from hermes_constants import resolve_reasoning_config

        config = load_config()
        model_cfg = config.get("model")
        default_model, config_provider = "", None
        if isinstance(model_cfg, dict):
            default_model, config_provider = str(model_cfg.get("default") or ""), model_cfg.get("provider")
        elif isinstance(model_cfg, str):
            default_model = model_cfg.strip()

        if enabled_toolsets is None:
            # The same per-platform resolver as the gateway/cron/api_server: platform_toolsets.acp wins, else
            # hermes-acp; its MCP half (every enabled server, a listed-name allowlist, or none for ``no_mcp``)
            # comes back as bare server names, which ACP keys as ``mcp-<server>`` like its session servers.
            resolved = _get_platform_tools(config, "acp")
            mcp_servers = resolved & enabled_mcp_server_names(config)
            enabled_toolsets = _expand_acp_enabled_toolsets(sorted(resolved - mcp_servers), sorted(mcp_servers))
        kwargs = {
            "platform": "acp", "quiet_mode": True, "session_id": session_id, "session_db": self._get_db(),
            "persistence": self._get_persistence(),
            "enabled_toolsets": list(enabled_toolsets),
            # agent.disabled_toolsets is subtracted at tool granularity by the agent, as on the CLI/gateway/cron.
            "disabled_toolsets": (list(disabled_toolsets) if disabled_toolsets is not None
                                  else parse_config_string_list((config.get("agent") or {}).get("disabled_toolsets")) or None),
            "model": model or default_model,
            "cwd": cwd,
            # Same chokepoint as the CLI/gateway/TUI/cron: without it ``agent.reasoning_effort: none`` never
            # reaches an ACP session and the transport applies its default effort (a 400 on non-reasoning
            # models). Resolved against the session's model so per-model overrides apply.
            "reasoning_config": resolve_reasoning_config(config, model or default_model),
        }
        resolve_error: Exception | None = None
        # A persisted row can carry a named custom endpoint downgraded to the bare kind
        # (`custom`) plus its base_url (#142714): bare custom resolves credentialless, so
        # map the recorded endpoint back to the configured identity it came from first —
        # those rows then restore onto the endpoint they used instead of failing closed.
        requested = requested_provider or config_provider
        if requested == "custom" and base_url:
            from agent.custom_entry_pool import bare_custom_withheld
            from hermes_cli.runtime_provider_custom import find_custom_provider_identity, routed_custom_identity
            try:
                # Entries sharing one relay URL differ by key and model: the one serving the row's
                # model owns it, not the first on the URL (#143568). A bare block with its own key
                # beside another account's entry stays bare.
                if not bare_custom_withheld(base_url) and (owner := find_custom_provider_identity(base_url)):
                    requested = routed_custom_identity(base_url, model or default_model) or owner
            except Exception:
                logger.debug("ACP session could not map its recorded base_url back to a "
                             "named custom provider", exc_info=True)
        try:
            runtime = resolve_runtime_provider(
                requested=requested, target_model=(model or default_model) or None)
            # The resolved key belongs to the resolved endpoint: a recorded base_url on another
            # origin (a row stamped by an earlier fallback build, #142714) would send it there.
            if base_url and runtime.get("base_url") and not _same_origin(base_url, runtime["base_url"]):
                logger.warning("ACP session %s: recorded endpoint %s is not the resolved provider's "
                               "endpoint %s; using the resolved one", session_id, base_url, runtime["base_url"])
                base_url, api_mode = None, None
            kwargs.update({
                # The healed entry, so construction gates its pool and headers by it, not the URL's first entry.
                "provider": runtime.get("provider"), "requested_provider": runtime.get("requested_provider"),
                "api_mode": api_mode or runtime.get("api_mode"),
                "base_url": base_url or runtime.get("base_url"), "api_key": runtime.get("api_key"),
                "credential_pool": runtime.get("credential_pool"),
                "command": runtime.get("command"), "args": list(runtime.get("args") or []),
            })
            # The resolved provider's request body (a custom entry's extra_body); an explicit base_url pointing
            # elsewhere is another endpoint, which must not inherit it.
            if runtime.get("request_overrides") and (not base_url or base_url == runtime.get("base_url")):
                kwargs["request_overrides"] = runtime["request_overrides"]
        except Exception as exc:
            resolve_error = exc
            logger.debug("ACP session falling back to default provider resolution", exc_info=True)

        _register_task_cwd(session_id, cwd)

        # Bounded wait for the background MCP discovery started by entry.py: the agent
        # snapshots tools once at build and never re-reads the registry, so without this
        # join a slow-but-reachable server would be invisible all session. ensure_* also
        # (re)starts discovery if the entry spawn never ran or connected zero servers.
        # Bounded by ``mcp_discovery_timeout`` (config.yaml, ~1.5s); late servers are
        # picked up by HermesACPAgent._schedule_mcp_late_refresh.
        try:
            from hermes_cli.mcp_startup import ensure_mcp_discovery_before_agent_build

            ensure_mcp_discovery_before_agent_build(logger=logger, thread_name="acp-mcp-discovery")
        except Exception:
            logger.debug("ACP: bounded MCP discovery wait failed", exc_info=True)

        # Shell hooks (``hooks:`` in config.yaml) are process-wide and this is the
        # ACP surface's only agent build, so without this call a ``pre_tool_call``
        # guard configured by the user is enforced on the CLI and gateway and
        # silently ignored in an IDE session (#41457). Non-interactive, like
        # tui_gateway: a consent prompt here blocks the event loop.
        try:
            from agent.shell_hooks import register_from_config

            register_from_config(config)
        except Exception:
            logger.debug("ACP: config shell hook registration failed", exc_info=True)

        try:
            agent = AIAgent(**kwargs)
        except Exception as exc:
            # The bare-AIAgent fallback dies with "No LLM provider configured. Run `hermes setup`" on a
            # machine that is configured and was working a call earlier; the swallowed resolution
            # failure (revoked OAuth, disabled provider, ...) is the actionable error (#91090).
            if resolve_error is not None:
                raise resolve_error from exc
            raise
        if resolve_error is not None and requested_provider:
            # Fail closed on an explicit request (#139908): the bare build "succeeded" only by
            # dropping the failed resolution, landing the agent on the config-default endpoint —
            # a different endpoint the session never used, later sent this provider's key.
            # The bare-fallback contract (#91090) stands for the config-default request.
            raise resolve_error
        # ACP stdio: stdout is protocol-only JSON-RPC; agent chatter goes to stderr.
        agent._print_fn = _acp_stderr_print
        # The named route the agent actually resolved (``custom:<name>``), which AIAgent keeps
        # only as the bare kind (``custom``): _persist stores it so a resume re-resolves the
        # same named entry instead of a credentialless bare kind (#139908). A recovered
        # identity (#142714) is the route too, so the next persist stores it back named.
        # Only the bare kind is lossy: ``auto`` or an alias must persist what it resolved to.
        route = str(requested or config_provider or "").strip()
        if route and kwargs.get("provider") == "custom":
            agent.provider_route = route
        return agent
