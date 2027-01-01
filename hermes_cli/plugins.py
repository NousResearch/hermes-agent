"""Hermes Plugin System — discovers, loads, and manages plugins.

Sources, later overriding earlier on key collision: bundled ``<repo>/plugins/<name>/`` (``memory/``
and ``context_engine/`` have their own discovery), user ``~/.hermes/plugins/<name>/``, project
``./.hermes/plugins/<name>/`` (opt-in via ``HERMES_ENABLE_PROJECT_PLUGINS``), and pip packages in
the ``hermes_agent.plugins`` entry-point group. A directory plugin needs a ``plugin.yaml`` manifest
and an ``__init__.py`` exposing ``register(ctx)``. Plugins register callbacks for ``VALID_HOOKS``
(core fires ``invoke_hook(name, **kwargs)``) and tools via ``PluginContext.register_tool()``.
"""

from __future__ import annotations

import asyncio
import copy
import importlib.metadata
import json
import logging
import os
import queue
import re
import sys
import threading
import types
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Set, Tuple, Union

from hermes_constants import (
    PROFILE_ID_RE, get_hermes_home, get_process_hermes_home, hermes_home_key, named_profile_is_deleted,
)
from home_retirement import on_retire, retire
from registration_lifecycle import replacement_coordinator
from utils import env_var_enabled
from hermes_cli.commands import registered_command_key
from hermes_cli.config import load_config_readonly
from hermes_cli.config_env_routing import note_loaded_plugin_env
from hermes_cli.middleware import VALID_MIDDLEWARE
from hermes_cli.plugin_capabilities import plugin_capability_granted
from hermes_cli.plugin_sdk import LegacyNotices
from hermes_cli.plugin_sdk.delivery import asked_args
from hermes_cli.relay_plugin_cutover import RELAY_PLUGINS_CONFIG_ENV, legacy_relay_plugin_keys
# Sibling modules' names are re-exported here (origin) so plugins and tests keep one import path.
from hermes_cli.plugins_manifest import (
    _CONFIG_SCHEMA_TYPES, SUPPORTED_MANIFEST_VERSION, PluginManifest, _portable_data_namespace,
    manifest_key, parse_manifest_file, resolve_module_origin, resolve_plugin_load_order, validate_config_schema,
)
from hermes_cli.plugins_discovery import (
    ENTRY_POINTS_GROUP, _get_disabled_plugins, _get_enabled_plugins, collect_directory_manifests,
    discover_entrypoint_manifests, gate_manifest, plugin_discovery_suppressed, plugin_tree_signature,
    resolve_manifest_winners, scan_directory,
)
from hermes_cli.plugins_loader import (
    PluginHomeMoved, PluginLoaderMixin, _BARE_MODULE_SCOPE, _FrozenPackage, _MODULE_NAMESPACE_LOCK, _NS_PARENT,
    _evict_modules, _plugin_home_scope, _serialized_replacement, evict_home_modules, in_plugin_load_worker,
)
from hermes_cli.plugins_revision import ReloadFailure, ReloadResult, scan_publication
from hermes_cli.plugins_dispatch import (
    HERMES_EVENT_NAMESPACE, PLUGIN_SECTIONS_END, PLUGIN_SECTIONS_START,
    SYSTEM_PROMPT_SECTION_POSITIONS, _EVENT_EMIT_DEPTH_CAP, _EVENT_PENDING_CAP,
    _HOOK_CALLBACK_TIMEOUT_SECS, _HOOK_TIMEOUT_SUPPRESSION_SECONDS, _MAX_HOOK_CALLBACK_TIMEOUT_SECS,
    _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE, PluginDispatchMixin, PluginSystemPromptSection,
    RenderedPluginSystemPromptSection, _EventSubscription, format_system_prompt_sections,
    is_valid_system_prompt_section_id, resolve_plugin_command_result,
)
from hermes_cli.plugins_capability_ctx import PluginCapabilityCtxMixin
from hermes_cli.plugins_ledger import PluginLedgerMixin, PluginRegistration
from hermes_cli.plugins_registrars import _SCOPED_PROVIDER_REGISTRARS, make_scoped_provider_registrar
from hermes_cli.plugins_state import (
    PluginState, _locked_plugin_state, _nested_plugin_mapping, _nested_plugin_value,
    _plugin_relative_segments, _plugin_settings_entry, save_plugin_setting,
)
# PluginContext lives in plugins_context.py; this facade stays its public import path.
from hermes_cli.plugins_context import PluginContext, _UNSET, _ignore_after_abandoned_load


def get_bundled_plugins_dir() -> Path:
    """Bundled ``plugins/`` dir: ``HERMES_BUNDLED_PLUGINS`` (Nix wrapper / packaged installs, read-only
    store paths) first, else the in-repo path."""
    from hermes_cli.plugin_identity import bundled_plugins_dir
    return bundled_plugins_dir()


class PluginToolOverrideError(PermissionError):
    """Plugin tried to override a built-in tool without ``plugins.entries.<id>.allow_tool_override``."""


logger = logging.getLogger(__name__)

# ``HERMES_PLUGINS_DEBUG=1`` tees verbose discovery logs to stderr in addition to agent.log. Read
# once at import; tests flip it mid-process via ``_install_plugin_debug_handler(force=True)``.
_PLUGINS_DEBUG = env_var_enabled("HERMES_PLUGINS_DEBUG")
_DEBUG_HANDLER_INSTALLED = False


def _install_plugin_debug_handler(force: bool = False) -> None:
    """When HERMES_PLUGINS_DEBUG is on, tee plugin logs to stderr at DEBUG (once per process)."""
    global _DEBUG_HANDLER_INSTALLED, _PLUGINS_DEBUG
    if force:
        _PLUGINS_DEBUG = env_var_enabled("HERMES_PLUGINS_DEBUG")
    if not _PLUGINS_DEBUG or _DEBUG_HANDLER_INSTALLED:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.DEBUG)
    from agent.redact import RedactingFormatter  # only when debugging: plugins.py is on the start path
    handler.setFormatter(RedactingFormatter("[plugins] %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = True
    _DEBUG_HANDLER_INSTALLED = True
    logger.debug("HERMES_PLUGINS_DEBUG=1 — verbose plugin discovery logging enabled")


_install_plugin_debug_handler()

# The function that fires each name is listed in apps/docs/content/en/developer-guide/plugins/index.md
# ("Where each hook fires"); add a row there when you add a hook.
VALID_HOOKS: set[str] = {
    # on_tool_start: non-blocking fail-open observer right after pre_tool_call/guardrails approve execution.
    "pre_tool_call", "on_tool_start", "post_tool_call", "transform_terminal_output", "transform_tool_result",
    # transform_llm_output: return a replacement string (first non-None wins) or None.
    "transform_llm_output", "pre_llm_call", "post_llm_call",
    # Streaming observers (agent.plugin_stream_hooks), off the token path; payloads are immutable
    # normalized text/lifecycle and cannot transform the stream.
    "on_stream_start", "on_stream_delta", "on_stream_end", "on_interim_message",
    # on_steer_drained: the running turn appended pending /steer text as a user row (stage
    # "before_request" or "after_tools"). Kwargs: session_id, turn_id, platform, text, stage. Observer.
    "on_steer_drained",
    # pre_verify: once per turn when the agent edited code and is about to verify/finish. Return
    # {"action": "continue", "message"} (or Claude-Code Stop {"decision": "block", "reason"}) to keep
    # going; anything else finishes. Bounded by agent.max_verify_nudges.
    "pre_verify", "pre_api_request", "post_api_request", "api_request_error", "llm_http_response",
    # pre/post_auxiliary_call: once per physical provider attempt of an auxiliary LLM call
    # (agent/auxiliary_hooks.py — titling, compression, MoA, vision, approval, ...). Same payload
    # shape as pre/post_api_request plus ``aux_task``; distinct events so turn-scoped
    # ``*_api_request`` subscribers never receive auxiliary traffic (#79733). Observers; fail-open.
    "pre_auxiliary_call", "post_auxiliary_call",
    # transform_api_error_classification: once per failed API call BEFORE
    # agent/error_classifier.classify_api_error(). Kwargs: provider, model, status_code, error_type,
    # error_code, error_message, error_body, error, approx_tokens, context_length, num_messages.
    # Return None or {"reason": <FailoverReason name> (required), "retryable"/"should_compress"/
    # "should_rotate_credential"/"should_fallback": bool, "message": str, "error_context": dict}.
    # Run-all-then-pick-first (see get_plugin_error_classification). Privacy: error_message/
    # error_body may be unredacted.
    "transform_api_error_classification", "on_session_start", "on_session_end",
    "on_session_finalize", "on_session_reset", "on_session_delete",
    # on_session_open: local session created/opened, before its first turn. Kwargs: session_id, platform, reason.
    "on_session_open",
    # on_skill_lifecycle: successful skill lifecycle facts (local skill name visible to plugins).
    "on_skill_lifecycle", "subagent_start", "subagent_stop",
    # pre_gateway_dispatch: once per incoming MessageEvent, after the internal-event guard, BEFORE
    # auth/pairing and dispatch. Kwargs: event, gateway, session_store. Return {"action": "skip",
    # "reason"} -> drop; {"action": "rewrite", "text"} -> replace event.text; "allow"/None -> normal.
    "pre_gateway_dispatch", "post_gateway_admission",  # post_*: fail-open consume, gateway/run_inbound_consumer.py
    # agent_loop_stopped: an agent turn was interrupted mid-run (/stop, or the running-agent
    # fast-path of /new; see gateway/run.py::_interrupt_and_clear_session). Kwargs: session_key,
    # platform, reason, invalidation_reason. Return values are ignored.
    "agent_loop_stopped",
    # Approval observers (returns ignored; veto via pre_tool_call). Kwargs: command, description, pattern_key,
    # pattern_keys, session_key, surface ("cli"|"gateway"|"smart"|"mcp-elicitation/<server>"|"mcp-trust/<server>"|
    # "vault-payment"); post_approval_response adds choice/decided_by. on_human_input_*: approval/human_input_hooks.py.
    "pre_approval_request", "post_approval_response", "on_human_input_request", "on_human_input_resolved",
    # on_session_prompt*: a gateway session owner opened / closed a prompt a person answers for its viewers
    # (approval, clarify, sudo, secret, vault.*), with the prompt_id that answers it; observer, off-thread,
    # in the owning profile. Kwargs: session_id, kind, prompt_id, execution_generation, then params
    # (force-redacted) or reason. gateway/session_prompt_hooks.py.
    "on_session_prompt", "on_session_prompt_settled",
    # on_room_member_activity: a hosted Group Chat member's live runtime events (tool.started/completed,
    # request.opened, message.delta, reasoning.delta, turn.error, ...) stamped with room_id, thread_id,
    # member_id, turn_id, task_id, execution_generation. Observer, queued per consumer off the token
    # path (agent.plugin_stream_hooks); never written to the durable room log. Kwargs: those
    # coordinates + kind, seq, payload (the client-safe session event payload, approvals redacted).
    "on_room_member_activity",
    # pre_transcription: after provider resolution, BEFORE any backend runs. Kwargs: file_path,
    # provider, model, language, prompt, source. Return None or a dict mutating prompt/language/
    # model (registration order, last-writer-wins; file_path is read-only).
    "pre_transcription",
    # Kanban task observers (hermes_cli.kanban_db), fired AFTER the DB commit so a slow plugin never
    # holds the SQLite write lock; returns ignored. claimed fires in the DISPATCHER right before
    # spawn; completed/blocked fire in the WORKER (or whichever process drove it). Kwargs: task_id,
    # board, assignee, run_id, profile_name; completed adds summary, blocked adds reason.
    "kanban_task_claimed", "kanban_task_completed", "kanban_task_blocked",
    # Kanban worker/mutation/tick observers; returns ignored; fire sites short-circuit on
    # has_hook(). Kwargs: task_id, profile_name, board, assignee, run_id plus, per hook:
    # worker_spawned (DISPATCHER, after PID persisted, inside the dispatch lock — stay fast):
    #   worker_pid, workspace_path (privacy: project layout/usernames).
    # worker_exited (tick-derived on dead-PID reclaim): worker_pid, exit_kind ("clean_exit" |
    #   "rate_limited" | "nonzero_exit" | "signaled" | "unknown"), exit_code, outcome, retry_status.
    # worker_stale_claim (TTL-expired claim reclaimed; live-PID extensions do NOT fire):
    #   worker_pid, heartbeat_stale, retry_status.
    # task_updated (committed task-row write outside claim/complete/block, in whichever process
    #   committed it): changed_fields — field NAMES only, never values.
    # dispatch_tick (once per dispatch_once, strictly AFTER the dispatch lock is released): board,
    #   profile_name, dry_run, outcome ("ok"|"skipped_locked"|"idle"), result: DispatchResult
    #   (privacy: task ids, assignees, workspace paths).
    "on_kanban_worker_spawned", "on_kanban_worker_exited", "on_kanban_worker_stale_claim",
    "on_kanban_task_updated", "on_kanban_dispatch_tick",
    # gateway_platform_event: normalized envelopes only, never raw SDK objects or adapter handles.
    # Kwargs: platform, event_type, payload (event_type-local; see hooks.md). New event types land
    # only together with real fire-sites.
    # on_kanban_dispatch_tick fires once per dispatcher tick in dispatch_once, strictly AFTER the board's
    # single-writer dispatch lock has been released (the #56066 original fired inside the lock — the #64231
    # disposition mandates the post-lock re-port), so a slow subscriber can never extend the writer critical
    # section. Kwargs: board: str | None, profile_name: str, dry_run: bool, outcome: "ok" | "skipped_locked"
    # | "idle", result: hermes_cli.kanban_db.DispatchResult (spawned, reclaimed, promoted,
    # reconciled_orphans, crashed, stale, timed_out, auto_blocked, rate_limited, auto_assigned_default,
    # respawn_guarded, skipped_per_profile_capped, skipped_unassigned, skipped_nonspawnable,
    # skipped_locked). Privacy: result carries task ids, assignees, and workspace paths.
    # Gateway platform-boundary observer hooks (#64176). Observer-only; each callback isolated by
    # invoke_hook. This surface grants no adapter handles or platform actions. Fired today: Telegram
    # "reaction" + "message_edited"; Discord "message_edited", "message_deleted", "thread_created",
    # "thread_renamed". Each event type carries its own event-local additive payload contract (see
    # hooks.md). Other event types and hook names land here only together with real fire-sites and payload
    # contracts; no inert VALID_HOOKS surface is registered ahead of implementation.
    "gateway_platform_event",
    # pre_command: BEFORE a recognized slash command's handler on CLI and gateway canonical dispatch;
    # returns IGNORED in v1. Deliberately NOT fired for the gateway's running-agent intercept path
    # (/stop, /approve, busy_policy) — a slow/hostile plugin must not touch the operator's escape
    # hatches. Kwargs: surface, command (canonical), alias_used, args_raw, session_key, platform.
    # Observer-first (#64204, #64182 rule 3); a directive-shaped return gets a debug log so future
    # block/rewrite adopters are discoverable once the middleware variant ships (#64231 taxonomy).
    "pre_command",
    "post_compaction",  # once per committed compaction on every path; observer (hooks.md, #118382)
    # post_curator_run: after a curator pass wrote logs/curator/<run>/ (run.json + REPORT.md). Kwargs:
    # run_dir, run_json_path, report_md_path, dry_run. Observer; returns ignored.
    "post_curator_run",
    # pre_background_review: once per AUTOMATIC memory/skill review (never /refine), after the fork is
    # built and before its first request. Kwargs: model, provider (the fork's resolved runtime; no
    # fallback chain), routed, parent_model, parent_provider, review_memory, session_id, platform.
    # Return {"action": "skip_skills"} to skip a skill-only review or run a memory/combined one
    # memory-only (skill_manage undispatchable). Fail-open.
    "pre_background_review",
}

# Hooks whose directive the shell-hook response parser has no channel for. VALID_HOOKS doubles as
# the shell-hook allow-list, so these are refused loudly instead of having output silently ignored.
SHELL_UNSUPPORTED_HOOKS: set[str] = {"transform_api_error_classification", "pre_background_review", "llm_http_response"}

_env_enabled = env_var_enabled  # imported by plugins/memory


def _retire_tool_module(module: types.ModuleType, entries: dict) -> None:
    """Release frozen sources only after the last outstanding registry handler is gone."""
    import weakref

    name, retired = module.__name__, weakref.ref(module)
    remaining = len(entries)

    def release():
        nonlocal remaining
        with _MODULE_NAMESPACE_LOCK:
            remaining -= 1
            if remaining == 0 and retired() is not None and sys.modules.get(name) is retired():
                _evict_modules(name)

    for entry in entries.values():
        weakref.finalize(entry.handler, release).atexit = False


class _ToolReloadContext(PluginContext):
    """Collect registrations on the real context without exposing a half-installed tool set."""

    def __init__(self, manifest: PluginManifest, manager: PluginManager, entries: dict):
        super().__init__(manifest, manager)
        self.entries = entries
        self.pending: dict[str, PluginRegistration] = {}
        self.refused = False
        self.closed = False

    @staticmethod
    def _same_contract(previous, bound: dict) -> bool:
        # Dynamic callbacks must keep their identity across imports.
        return (previous.toolset == bound["toolset"] and previous.schema == bound["schema"]
                and previous.check_fn is bound["check_fn"] and previous.is_async == bound["is_async"]
                and previous.requires_env == (bound["requires_env"] or [])
                and previous.emoji == bound["emoji"]
                and previous.description == (bound["description"] or bound["schema"].get("description", ""))
                and previous.strict_args == bound["strict_args"] and previous.validate_args is bound["validate_args"]
                and previous.default_platforms == bound["default_platforms"])

    def _stage_registration(self, method, *args, **kwargs):
        from inspect import signature

        if self.closed or method.__name__ != "register_tool":
            self.refused = True
            raise ValueError("Hot replacement requires a tool-only plugin")
        call = signature(method).bind(self, *args, **kwargs)
        call.apply_defaults()
        bound = call.arguments
        # Freeze only contract data. A plugin may reuse its lists before publish runs.
        bound.update(schema=deepcopy(bound["schema"]), requires_env=list(bound["requires_env"] or ()))
        if (platforms := bound["default_platforms"]) is not None:
            bound["default_platforms"] = frozenset(map(str, platforms))
        previous = self.entries.get(name := bound["name"])
        if (previous is None or name in self.pending or bound["override"]
                or not self._same_contract(previous, bound) or not callable(bound["handler"])):
            self.refused = True
            raise ValueError("A changed tool interface requires a fresh activation")

        def publish():
            actual = method(*call.args, **call.kwargs)
            if actual is None:
                raise ValueError("Tool replacement was refused")
            handle.release = actual.dispose
            handle.publish = None

        handle = PluginRegistration("tool", name, lambda: None, plugin_key=self.plugin_id, publish=publish)
        self.pending[name] = handle
        self._staged.append(handle)
        return handle


@dataclass
class LoadedPlugin:
    """Runtime state for a single loaded plugin."""

    manifest: PluginManifest
    module: Optional[types.ModuleType] = None
    tools_registered: list[str] = field(default_factory=list)
    hooks_registered: list[str] = field(default_factory=list)
    middleware_registered: list[str] = field(default_factory=list)
    commands_registered: list[str] = field(default_factory=list)
    enabled: bool = False
    error: Optional[str] = None
    load_failed: bool = False  # its import or register() raised or overran its deadline
    missing_module: str = ""  # the Python package its import did not find (plugins_loader.missing_module_name)
    # Bundled platform recorded as a not-yet-imported loader (see _register_deferred_platform).
    deferred: bool = False
    # Declared requirements this process cannot import, as the turn-start notice last read them
    # (agent_init_plugin_deps); None until then, () once satisfied. A rediscovery builds fresh entries.
    missing_dependencies: Optional[tuple[str, ...]] = None
    dependencies_read_on: Optional[tuple[str, ...]] = None  # the sys.path that verdict was read under
    revision: Optional[str] = None  # plugins_revision.plugin_revision: its code as this load read it
    publication: tuple[int, str] | None = None
    reload_failure: ReloadFailure | None = None
    latest_reload: tuple[int, str] | None = None


def _resolve_hook_callback_timeout() -> float:
    """Effective hook-callback timeout from ``plugins.hook_callback_timeout`` (default 30s; ``<= 0``
    disables the threaded path; clamped to ``_MAX_HOOK_CALLBACK_TIMEOUT_SECS``).

    ``invoke_hook`` calls this once per hook invocation; ``load_config_readonly()`` serves cache hits
    without ``_CONFIG_LOCK``, so this is a stat + dict lookup per call and needs no memo of its own.
    """
    default = _HOOK_CALLBACK_TIMEOUT_SECS
    try:
        plugins_cfg = (load_config_readonly() or {}).get("plugins")
        if not isinstance(plugins_cfg, dict) or plugins_cfg.get("hook_callback_timeout") is None:
            return default
        timeout = float(plugins_cfg["hook_callback_timeout"])
    except (TypeError, ValueError):
        logger.warning("plugins.hook_callback_timeout is not a number; using default %gs", default)
        return default
    except Exception:
        return default
    if timeout < 0:
        logger.warning("plugins.hook_callback_timeout=%g is negative; using default %gs", timeout, default)
        return default
    if timeout > _MAX_HOOK_CALLBACK_TIMEOUT_SECS:
        logger.warning("plugins.hook_callback_timeout=%g exceeds max %gs; clamping", timeout,
                       _MAX_HOOK_CALLBACK_TIMEOUT_SECS)
        return _MAX_HOOK_CALLBACK_TIMEOUT_SECS
    return timeout


class PluginManager(PluginLoaderMixin, PluginDispatchMixin, PluginLedgerMixin):
    """Central manager that discovers, loads, and invokes plugins."""

    def __init__(self, scope_key: Optional[str] = None, owner_home: Optional[Path] = None) -> None:
        # Capture the home immutably. Unload can run from a different ambient
        # profile context, but every inverse must target the registration's
        # original scope.  Normalize through hermes_home_key so the scope
        # matches the key the registries store under (normcase on Windows).
        self.scope_key = hermes_home_key(scope_key)
        self.home_path = Path(self.scope_key)
        # The home as the profile was named (see ``owner_home``). Made absolute now, links kept: a relative
        # home (a symbolic profile id) must keep naming the directory ``home_path`` keys.
        self._named_home = Path(owner_home).expanduser().absolute() if owner_home is not None else self.home_path
        # Whether the directory has existed while this manager served it (``_leads_here``): one removed before the
        # first lookup (background discovery) is removed, not never created.
        self._saw_home = os.path.isdir(self.home_path)
        self.legacy_notices = _plugin_process.legacy_notices
        self._discovery_lock = threading.RLock()
        self._discovered: bool = False
        # Set once a sweep has finished: ``_discovered`` flips when one starts (re-entrancy guard).
        self._sweep_finished: bool = False
        # A delivery waited the full budget for this manager's sweep once: its later deliveries stop waiting.
        self._sweep_wait_abandoned: bool = False
        # The plugin tree the last sweep ran against (``plugin_tree_signature`` under ``owner_home``); None
        # before the first.
        self._reload_requests: dict = {}
        self._publication_index: dict | None = None
        self._staged_sources: dict[str, dict[str, bytes] | str] = {}
        self.tree_signature: Optional[tuple] = None
        # True once a discovery re-applied plugin secret sources for this home: the per-home snapshot and
        # the installed scope may then hold plugin-supplied names, and a later discovery that finds NO
        # enabled plugin source (plugin removed / disabled) must still reconcile once to drop them.
        self._plugin_secret_sources_reconciled: bool = False
        self._cli_ref = None  # Set by CLI after plugin discovery
        self._gateway_message_injector: tuple[object, Callable] | None = None
        # Ink TUI / desktop. Must not alias ``_gateway_message_injector``: a live
        # messaging gateway and a TUI in one process would otherwise clobber each other.
        self._tui_message_injector: tuple[object, Callable] | None = None
        self._context_engine = None  # Set by a plugin via register_context_engine()
        # Manager-local registries keyed by name (see the matching ``PluginContext.register_*``):
        # plugins, hooks, middleware, CLI + slash commands, prompt sections, skills (qualified name ->
        # metadata), portable MCP servers, auxiliary tasks, approval transports, Slack action handlers
        # (matcher, callback, plugin_name), platform handler factories (lowercase platform -> list).
        self._plugins: dict[str, LoadedPlugin] = {}
        # What the last sweep found, set before it loads anything (``installed_manifests``).
        self._installed_manifests: dict[str, PluginManifest] | None = None
        self._hooks: dict[str, list[Callable]] = {}
        self._hook_owners: dict[tuple[str, int], str] = {}
        # Fallback hooks registered by a memory provider before general discovery.
        self._memory_hook_registrations: dict[tuple[str, str], list[PluginRegistration]] = {}
        self._middleware: dict[str, list[Callable]] = {}
        self._plugin_tool_names: set[str] = set()
        # tool name -> platforms its toolset defaults on for (``register_tool(default_platforms=...)``).
        self._plugin_platform_names: set[str] = set()
        self._cli_commands: dict[str, dict] = {}
        self._plugin_commands: dict[str, dict] = {}
        self._system_prompt_sections: dict[str, PluginSystemPromptSection] = {}
        self._plugin_skills: dict[str, dict[str, Any]] = {}
        self._plugin_rpc_methods: dict[str, Callable] = {}  # "plugin.<plugin_id>.<name>" -> handler
        self._automation_blueprints: dict[str, Any] = {}  # "<plugin>:<key>" -> AutomationBlueprint
        self._portable_mcp_servers: dict[str, dict[str, Any]] = {}
        self._portable_mcp_server_plugins: dict[str, str] = {}
        self._aux_tasks: dict[str, dict[str, Any]] = {}
        self._approval_transports: dict[str, Any] = {}
        self._slack_action_handlers: list[tuple] = []
        self._platform_handler_factories: dict[str, list[tuple]] = {}
        # Process-owned discovery listeners (``on_plugin_loaded``, ``on_plugins_reloaded``); never cleared by unload().
        self._plugin_loaded_listeners: list[Callable] = []
        self._plugins_reloaded_listeners: list[Callable] = []
        # Event bus: owner-tagged subscriptions (unload removes zombies); one daemon worker keeps
        # registration order while emitters never block; per-worker chain depth caps mutual emitters.
        self._subscriptions: dict[str, list[_EventSubscription]] = {}
        self._event_lock = threading.RLock()
        self._event_idle = threading.Condition(self._event_lock)
        self._event_generation = 0
        # Bumped by every unload of all plugins (a forced reload): what was bound before it is over.
        self._unload_generation = 0
        self._event_pending_by_generation: dict[int, int] = {0: 0}
        self._event_queue: queue.Queue[Any] = queue.Queue(maxsize=_EVENT_PENDING_CAP)
        self._event_worker: Optional[threading.Thread] = None
        self._emit_depth = threading.local()
        # In-flight / recently-timed-out hook callbacks keyed by (hook_name, id(cb), call_identity)
        # so a stuck policy hook cannot spawn a new abandoned thread on every fire.
        self._hook_running_callbacks: dict[tuple, threading.Event] = {}
        self._hook_abandoned: dict[tuple, set] = {}
        self._hook_slow_delivery: set[threading.Event] = set()  # workers whose delivery timed out, until they end
        self._hook_timeout_suppressed_until: dict[tuple, float] = {}
        self._hook_timeout_lock = threading.Lock()
        self._hook_timeout_suppression_seconds = _HOOK_TIMEOUT_SUPPRESSION_SECONDS
        # (hook_name, id(cb), repr(exc)) already reported at WARNING; identical repeats go to DEBUG.
        self._hook_failures_reported: set = set()
        # Ledger per plugin (ownership) plus global order (reverse teardown across plugins). Process-
        # global registries are shared across profiles while several managers coexist, so the ledger
        # is keyed per (hermes_home, plugin_id) and every inverse is identity-conditional — one
        # profile's unload can never clear another's. Persistent registrations that survived an
        # unload-all park in ``_persistent_carryover`` until force re-discovery evicts the stale ones.
        # Registration handles are kept both per plugin (ownership lookup) and globally (reverse-order
        # teardown for overrides spanning plugins). Registry overlays keyed by scope_key (see
        # tools/registry.py and gateway/platform_registry.py) carry the profile dimension; anything still
        # process-global is guarded by the identity checks. TODO(#64178): extend explicit profile keying to
        # any remaining process-global slots when the symmetric force-reload lands.
        self._ownership_ledger: dict[str, list[PluginRegistration]] = {}
        self._registration_order: list[PluginRegistration] = []
        # Force re-discovery drains this via _evict_stale_persistent_registrations(): entries whose plugin
        # re-registered the same (kind, key) are kept (the upsert rotated them in place), the rest are
        # disposed so a disabled/removed auth plugin's provider does not outlive its plugin (#91701
        # follow-up).
        self._persistent_carryover: list[PluginRegistration] = []
        # Deferred platforms whose client tools registered at discovery (see
        # _register_deferred_platform_tools): imported package (don't re-execute on materialize)
        # and contributed tool names (so `hermes plugins list` still attributes them).
        self._predeclared_modules: dict[str, types.ModuleType] = {}
        self._predeclared_tools: dict[str, list[str]] = {}

    @property
    def owner_home(self) -> Path:
        """The home this manager's code runs under (discovery, a plugin's calls, the plugin host): the profile's
        name, because a marked profile whose directory is a link out of the Hermes root is found by that name
        only. That is the name it was opened by while it still leads to this manager's directory; after a
        rename, the name beside it that does. With no such name left, :class:`PluginHomeMoved`: the directory
        alone reads as an unmarked profile. ``home_path`` stays the registries' key."""
        home = self._name_leading_here()
        if home is None:
            raise PluginHomeMoved(f"no profile name leads to {self.home_path} any more ({self._named_home} was "
                                  "repointed, renamed or removed): restart Hermes to run this profile's plugins")
        return home

    def _name_leading_here(self) -> Optional[Path]:
        """:attr:`owner_home`, or None when no name leads here. The old name is kept then, so a name that leads
        here later is still found."""
        named = self._named_home
        if self._leads_here(named):  # even a name equal to the directory: it may have been replaced by a link
            return named
        renamed = next((p for p in self._profile_names_beside(named) if self._leads_here(p)), None)
        if renamed is not None:
            self._named_home = renamed
        return renamed

    def _leads_here(self, path: Path) -> bool:
        # The process's remembered key for that spelling too (hermes_home_key keeps one per path text): a name
        # repointed here from another directory still keys that one, so plugin code bound to it would run there.
        # The directory's key, not scope_key: a transient hook manager's scope_key carries a suffix.
        here = os.fspath(self.home_path)
        if os.path.normcase(os.path.realpath(path)) != here or hermes_home_key(path) != here:
            return False
        # A plain directory's name resolves to itself even once it is removed or renamed away: after the directory
        # was seen, a name that leads to no directory leads nowhere. A home not created yet still counts.
        if os.path.isdir(path):
            self._saw_home = True
            return True
        return not self._saw_home

    @staticmethod
    def _profile_names_beside(named: Path) -> list[Path]:
        """The other live named profiles of the root *named* is a profile of (none for a home outside
        ``profiles/``): a name the marker lookup reads as a named profile (lowercased, as a case-insensitive
        volume opens any case), not ``default``, not deleted."""
        if named.parent.name != "profiles":
            return []
        try:
            entries = sorted(named.parent.iterdir())
        except OSError:
            return []
        return [p for p in entries if p.name != named.name and p.name.lower() != "default"
                and PROFILE_ID_RE.match(p.name.lower()) and not named_profile_is_deleted(p)]

    @property
    def has_gateway_message_injector(self) -> bool:
        """Return whether a live gateway can accept plugin-triggered turns."""
        return self._gateway_message_injector is not None

    def set_gateway_message_injector(self, owner: object, injector: Callable[..., bool]) -> None:
        """Publish a live gateway injector and its lifecycle owner."""
        self._gateway_message_injector = (owner, injector)

    def clear_gateway_message_injector(self, owner: object) -> None:
        """Clear the injector only when it still belongs to ``owner``."""
        if self._gateway_message_injector is not None and self._gateway_message_injector[0] is owner:
            self._gateway_message_injector = None

    def inject_gateway_message(self, **kwargs: Any) -> bool:
        """Submit a plugin-triggered turn to the live gateway."""
        registered = self._gateway_message_injector
        return registered is not None and bool(registered[1](**kwargs))

    @property
    def has_tui_message_injector(self) -> bool:
        """Return whether a live Ink TUI / desktop host can accept plugin-triggered turns."""
        return self._tui_message_injector is not None

    def set_tui_message_injector(self, owner: object, injector: Callable[..., bool]) -> None:
        """Publish a live TUI/desktop injector. Does not touch the messaging-gateway slot."""
        self._tui_message_injector = (owner, injector)

    def clear_tui_message_injector(self, owner: object) -> None:
        """Clear the TUI injector only when it still belongs to ``owner``."""
        if self._tui_message_injector is not None and self._tui_message_injector[0] is owner:
            self._tui_message_injector = None

    def inject_tui_message(self, **kwargs: Any) -> bool:
        """Submit a plugin-triggered turn to the live TUI/desktop host."""
        registered = self._tui_message_injector
        return registered is not None and bool(registered[1](**kwargs))

    def can_reload_tools(self, key: str) -> bool:
        """Memory-only eligibility check. Hosted and mixed registrations need a full activation."""
        with self._discovery_lock:
            old = self._plugins.get(key)
            if not old or not old.enabled or old.error or old.deferred or old.module is None or old.publication is None:
                return False
            manifest = old.manifest
            if (not old.tools_registered or manifest.source != "user" or manifest.kind != "standalone"
                    or manifest.portable or not manifest.path or Path(key).name != key or manifest.name != key
                    or manifest.requires_plugins or manifest.python_dependencies or manifest.provides_locales
                    or manifest.provides_model_providers):
                return False
            return all(r.kind in {"tool", "tool_override_policy"} for r in self._ownership_ledger.get(key, ()))

    def reload_changed_plugins(self, keys: set[str], *, automatic: bool = False) -> set[str]:
        """Replace approved directory tool sets, keeping unrelated registrations and active calls."""
        from hermes_cli.plugins_revision import publication_versions

        if not keys or not self._sweep_finished or in_plugin_load_worker() or env_var_enabled("HERMES_SAFE_MODE"):
            return set()
        from concurrent.futures import Future

        switched = set()
        notify = set()
        with _plugin_home_scope(self.owner_home):
            versions = publication_versions(self.owner_home)
            manifests = resolve_manifest_winners(self._collect_directory_manifests())
            for key in sorted(keys & versions.keys() & manifests.keys()):
                # Share one attempt per receipt without blocking discovery during imports.
                request = (key, versions[key])
                attempt = Future()
                with self._discovery_lock:
                    active = self._plugins.get(key)
                    if active is None or active.publication == versions[key]:
                        continue
                    failure = active.reload_failure
                    if automatic and failure is not None and failure.blocks(versions[key]):
                        continue
                    pending = self._reload_requests.setdefault(request, attempt)
                    if pending is attempt:
                        # Generation numbers restart on reinstall. Order by admission, not magnitude.
                        active.latest_reload = versions[key]
                if pending is not attempt:
                    if pending.result():
                        switched.add(key)
                    continue
                result = ReloadResult.REJECTED
                try:
                    result = self._replace_tool_plugin(key, manifests, versions[key])
                    if result is ReloadResult.ACTIVATED:
                        switched.add(key)
                        notify.add(key)
                except (Exception, SystemExit):
                    logger.warning("Plugin %s could not be replaced, keeping its current activation", key,
                                   exc_info=_PLUGINS_DEBUG)
                finally:
                    with self._discovery_lock:
                        if key not in switched and self._plugins.get(key) is active and active.latest_reload == versions[key]:
                            active.reload_failure = ReloadFailure.record(
                                versions[key], active.reload_failure, transient=result is ReloadResult.UNREADABLE,
                            )
                        self._reload_requests.pop(request)
                    attempt.set_result(key in switched)
        if notify:
            self._notify_plugins_reloaded(sorted(notify))
        return switched

    def _replace_tool_plugin(self, key: str, manifests: dict, version: tuple[int, str]) -> ReloadResult:
        from dataclasses import replace
        from uuid import uuid4

        from hermes_cli.plugins_cmd import _scan_plugin_tree
        from hermes_cli.plugins_loader import hermes_fit_error, load_package, run_with_load_deadline
        from hermes_cli.plugins_revision import publication_versions, reload_revision
        from pm.store import tree_digest
        from tools.registry import registry

        manifest = manifests[key]
        root = self.owner_home / "plugins" / key
        with self._discovery_lock:
            if not self.can_reload_tools(key):
                return ReloadResult.REJECTED
            old = self._plugins[key]
            if old.publication == version or old.module is None:
                return ReloadResult.REJECTED
            if replace(old.manifest, version=manifest.version, description=manifest.description) != manifest:
                return ReloadResult.REJECTED
            prior = list(self._ownership_ledger[key])
            entries = {name: registry.snapshot_registration(name, scope=self.scope_key)
                       for name in old.tools_registered}
            previous_name = old.module.__name__
            if any(e is None or registry._plugin_owner_of(e.handler) != previous_name for e in entries.values()):
                return ReloadResult.REJECTED
            # A failed register() can leave module globals mutated. Never reuse that module on retry.
            module_name = f"{self._policy_module_name(manifest)}__attempt_{uuid4().hex}"

        def approved() -> bool:
            return (not root.is_symlink() and root.resolve(strict=True) == self.owner_home.resolve() / "plugins" / key
                    and Path(manifest.path).resolve(strict=True) == root.resolve()
                    and not self._runs_in_plugin_host(manifest) and not hermes_fit_error(manifest)
                    and gate_manifest(manifest, _get_disabled_plugins(), _get_enabled_plugins(),
                                      frozenset(manifests)).action == "load"
                    and tree_digest(root) == version[1] and publication_versions(self.owner_home).get(key) == version)

        # Retry only I/O that failed before executing candidate code. Even an
        # OSError from import/register may follow an irreversible side effect.
        try:
            if not approved():
                return ReloadResult.REJECTED
            revision = reload_revision(root)
            _scan_plugin_tree(root, key, force=False)
        except OSError:
            return ReloadResult.UNREADABLE
        ctx = _ToolReloadContext(manifest, self, entries)

        def prepare():
            module = load_package(root, module_name, category=True, expected_revision=revision)
            try:
                module.register(ctx)
                return module
            except BaseException:
                _evict_modules(module.__name__)
                raise
            finally:
                ctx.closed = True
                if ctx._load_abandoned:
                    _evict_modules(module.__name__)

        candidate = run_with_load_deadline(key, ctx, prepare)
        loaded = LoadedPlugin(manifest=manifest, module=candidate, enabled=True, publication=version)
        try:
            if (ctx.refused or ctx.pending.keys() != entries.keys() or not all(r.active for r in ctx.pending.values())
                    or not approved()):
                return ReloadResult.REJECTED
            if self._publish_tool_replacement(key, old, loaded, ctx, prior):
                return ReloadResult.ACTIVATED
            return ReloadResult.REJECTED
        finally:
            if self._plugins.get(key) is not loaded:
                _evict_modules(candidate.__name__)

    def _publish_tool_replacement(self, key: str, old: LoadedPlugin, loaded: LoadedPlugin,
                                  ctx: _ToolReloadContext, prior: list[PluginRegistration]) -> bool:
        from tools.registry import registry

        # Use the registrars' lock order. No import, register() or plugin teardown runs inside this
        # section: the old ledger consists solely of policy and scoped tool leases.
        with self._discovery_lock:
            if (old.module is None or loaded.module is None or self._plugins.get(key) is not old
                    or any(not r.active for r in prior)
                    or len(self._ownership_ledger[key]) != len(prior)):
                return False
            start = len(self._registration_order)
            # Consult profile permissions before taking the tools lock. The candidate has its own
            # module namespace, so its policy cannot change how the previous handlers are treated.
            self._track_tool_override_policy(loaded.manifest, loaded.module.__name__)
            with replacement_coordinator.transaction(), registry._lock:
                try:
                    if any(registry.snapshot_registration(n, scope=self.scope_key) is not e
                           for n, e in ctx.entries.items()):
                        raise RuntimeError("The active tool changed while staging its replacement")
                    self._publish_staged_registrations(ctx)
                    self._attribute_registrations(loaded, key, start)
                except BaseException:
                    self._dispose_registrations([r for r in self._registration_order[start:] if r.plugin_key == key])
                    raise
                self._plugins[key] = loaded
                self._dispose_registrations(prior)
                # Plugins may keep the returned handles in module globals. A disposed handle
                # no longer needs its bound lease, which would pin the old registry handler.
                for registration in prior:
                    registration.release = lambda: None
                _retire_tool_module(old.module, ctx.entries)
                ctx.entries.clear()
                ctx.pending.clear()
        return True

    def _unload_scoped(self, plugin: str | PluginManifest | LoadedPlugin | None = None) -> bool:
        from tools.registry import registry

        target_keys = (
            set(self._ownership_ledger) | set(self._plugins)
            if plugin is None
            else self._unload_target_keys(self._resolve_plugin_key(plugin))
        )
        frozen_tool_retirements: list[tuple[types.ModuleType, dict[str, Any], list[PluginRegistration]]] = []
        for key in target_keys:
            loaded = self._plugins.get(key)
            if loaded is None or loaded.module is None:
                continue
            if not isinstance(vars(loaded.module).get("__plugin_archive__"), _FrozenPackage):
                continue
            prior = list(self._ownership_ledger.get(key, ()))
            if not all(r.kind in {"tool", "tool_override_policy"} for r in prior):
                continue
            module_name = loaded.module.__name__
            entries = {}
            for name in loaded.tools_registered:
                entry = registry.snapshot_registration(name, scope=self.scope_key)
                if entry is not None and registry._plugin_owner_of(entry.handler) == module_name:
                    entries[name] = entry
            frozen_tool_retirements.append((loaded.module, entries, prior))

        found = super()._unload_scoped(plugin)
        for module, entries, prior in frozen_tool_retirements:
            for registration in prior:
                registration.release = lambda: None
            if entries:
                _retire_tool_module(module, entries)
            else:
                _evict_modules(module.__name__)
        return found

    def tree_changed(self) -> bool:
        """Whether the plugin tree differs from the one the last sweep ran against. Read under this
        manager's own home, as the sweep reads it: the signature carries manifest paths, so a read under
        another spelling of the directory (a relative ``HERMES_HOME``, a link) would never compare equal."""
        with _plugin_home_scope(self.owner_home):
            return self.tree_signature != plugin_tree_signature()

    def discover_and_load(self, force: bool = False) -> None:
        """Scan all plugin sources. A forced sweep replaces live registrations only after
        the candidate manifest scan has observed a stable publication index."""
        from agent.safe_worker_policy import safe_worker_enabled

        if safe_worker_enabled() or plugin_discovery_suppressed():
            # Safe workers never discover; a config-only read of a profile this process must not
            # load plugins for is suppressed too.
            return
        if self._discovered and not force and in_plugin_load_worker():
            # A plugin whose register() re-enters discovery (importing model_tools does) runs on a
            # deadline worker that cannot re-acquire the sweep's RLock; the flag is already set for the
            # whole sweep, so return where the locked re-entry used to. Every other caller still waits.
            return
        with self._discovery_lock, _plugin_home_scope(self.owner_home), self._callbacks_kept_during_sweep(force):
            if self._discovered and not force:
                return
            # Compare activation records, since an SDK module may be reused or hosted elsewhere.
            loaded_before = {k: p for k, p in self._plugins.items() if not p.error and not p.deferred}
            # Read before the scan: a tree that moves while the sweep runs differs at the next compare.
            signature = plugin_tree_signature()
            safe_mode = env_var_enabled("HERMES_SAFE_MODE")
            # A concurrent publication must leave the previous sweep callable and eligible
            # for another rescan. Safe mode still tears down without scanning plugins.
            staged: dict[str, dict[str, bytes] | str] = {}
            candidate = scan_publication(self, staged) if force and not safe_mode else None
            if force:
                self.unload()  # the ledger owns teardown of process-global registries
            self.tree_signature = signature
            self._publication_index, self._installed_manifests = candidate or (None, None)
            if safe_mode:
                logger.info("HERMES_SAFE_MODE=1 — plugin discovery skipped")
                self._discovered = self._sweep_finished = True
                return
            # Guard register() re-entry, but never cache a failed scan as an empty registry.
            self._discovered = True
            try:
                self._staged_sources = staged
                try:
                    self._discover_and_load_inner()
                finally:
                    self._staged_sources = {}
                # Now that plugins have had their chance to re-register, dispose the ones whose plugin did
                # not come back (disabled, removed, or omitted from this discovery pass) so e.g. a disabled
                # auth plugin's provider does not stay live process-wide until restart. See #91701.
                self._evict_stale_persistent_registrations()
                self._drop_stopped_hosted_objects()
                # load_hermes_dotenv() ran at import, before plugin secret sources existed: re-pull.
                # Plugin secret sources register during discover; the initial load_hermes_dotenv() already
                # ran at import time. Re-pull so the first process sees plugin backends (tracking #64177).
                self._refresh_secret_sources_after_discovery()
                if force:
                    # config.yaml shell hooks / outbound webhooks live in ``_hooks`` but are
                    # config-owned; unload() wiped them and cannot restore them.
                    # Re-register so force-reload is symmetric (#60036; tracking #64178 — salvaged from PR
                    # #64188; outbound webhooks added per #92682 review).
                    self._re_register_config_hooks_after_force()
                    # Model providers load through providers/ discovery, which this sweep skips: re-scan
                    # this home's provider plugins too, so an updated one reloads now (#153300). A
                    # process that never imported providers has nothing stale to reload.
                    if (providers := sys.modules.get("providers")) is not None:
                        providers.refresh_bound_home()
            except BaseException:
                self._discovered = False
                raise
            self._sweep_finished = True
            loaded_after = {k: p for k, p in self._plugins.items() if not p.error and not p.deferred}
            reloaded_keys = [k for k, old in loaded_before.items() if loaded_after.get(k) is not old]
            loaded_before_keys = frozenset(loaded_before)
            del loaded_before, loaded_after
        # Outside the lock: a listener (the gateway's re-wire) may read the registry from another thread.
        self._notify_plugin_loaded(loaded_before_keys)
        if reloaded_keys:
            self._notify_plugins_reloaded(reloaded_keys)

    def _re_register_config_hooks_after_force(self) -> None:
        """Restore config-owned shell hooks/outbound webhooks after a force clear; each guarded
        independently so one failing does not skip the other."""
        for label, module_name in (("shell-hook", "agent.shell_hooks"),
                                   ("outbound-webhook", "agent.outbound_webhooks")):
            try:
                importlib.import_module(module_name).re_register_config_hooks()
            except Exception as exc:
                logger.debug("force-reload %s re-register skipped: %s", label, exc)

    def _refresh_secret_sources_after_discovery(self) -> None:
        """If any plugin secret source is enabled (per its own ``is_enabled(cfg)``, honoring custom
        activation), reset the cache and re-apply. Fail-open: never raises into discover_and_load."""
        try:
            from agent.secret_sources.registry import list_plugin_sources
            from hermes_cli.env_loader import load_hermes_dotenv, reset_secret_source_cache
            plugin_sources = list_plugin_sources()
        except Exception:
            return
        enabled_names: list[str] = []
        if plugin_sources:
            try:
                from hermes_cli.config import load_config
                secrets = (load_config() or {}).get("secrets") or {}
            except Exception:
                secrets = {}

            def _enabled(source) -> bool:
                section = secrets.get(getattr(source, "name", ""))
                try:
                    return bool(source.is_enabled(section if isinstance(section, dict) else {}))
                except Exception:
                    return False  # mirrors the orchestrator: a raising is_enabled() is skipped

            enabled_names = [getattr(s, "name", "") for s in plugin_sources if _enabled(s)]
        if not enabled_names:
            # Nothing enabled now. If an earlier discovery re-applied plugin sources for this home, the
            # snapshot and installed scope still carry that plugin's names (force-reload unloads the
            # registration first, so this is exactly the "last plugin source removed" path) — reconcile
            # once so they drop out. A home that never had one stays a no-op: no re-pull, no re-load.
            if not self._plugin_secret_sources_reconciled:
                return
            # The marker is cleared only AFTER the cleanup below succeeds: reset/reload/refresh are
            # fallible, and clearing first left the stale credential active with no retry on the next
            # discovery (review on f5f88d5058).
        else:
            self._plugin_secret_sources_reconciled = True
        try:
            # Reset and reload the SAME home the process (or routed turn) resolves to: under multiplex this
            # runs at gateway boot after sibling profiles may already have hydrated, and a global clear
            # wiped their snapshots; a routed discovery must rebuild the profile it just dropped.
            from hermes_constants import get_hermes_home
            home = get_hermes_home()
            reset_secret_source_cache(home)
            load_hermes_dotenv(hermes_home=home)
            # A scope installed for this home was frozen BEFORE these sources existed — a routed cron
            # fire builds its scope in run_one_job and only then, on its first agent build, discovers
            # plugins; under multiplex semantics the load above is hydrate-only, so fold the values
            # into the installed scope or THIS fire never sees the plugin credential.
            from agent.secret_scope import refresh_installed_secret_scope
            refresh_installed_secret_scope(Path(home))
            if not enabled_names:
                self._plugin_secret_sources_reconciled = False  # cleanup succeeded; nothing left to drop
            logger.debug("Re-applied secret sources after plugin discovery for: %s",
                         ", ".join(sorted(enabled_names)) or "<none — reconciled removed plugin sources>")
        except Exception as exc:
            logger.debug("secret source re-apply after discovery failed: %s", exc)

    def installed_manifests(self) -> dict[str, PluginManifest]:
        """Every plugin discovery finds for this home by registry key, enabled, loaded or not. The same answer
        before, during and after a sweep, so an ownership check does not depend on load order."""
        found = self._installed_manifests
        return self._winning_manifests() if found is None else found

    def _winning_manifests(self) -> dict[str, PluginManifest]:
        """Read every manifest, without loading any plugin, and settle key collisions."""
        manifests: list[PluginManifest] = self._collect_directory_manifests()
        # Entry points are separate from the directory scan: the startup MCP probe must not import
        # or register them.
        # An installed directory plugin keeps its identity when its own pip dependency also ships an
        # entry point under the same name (the pyproject wrapper shape): the directory is what the
        # user installed, carries catalog provenance and is what update/remove act on.
        directory_keys = {manifest_key(m) for m in manifests}
        ep_manifests = [m for m in self._scan_entry_points() if manifest_key(m) not in directory_keys]
        logger.debug("  entrypoints: %d manifest(s)", len(ep_manifests))
        manifests.extend(ep_manifests)
        # Later sources win on key collision (project > user > bundled) except a flat impostor claiming a
        # bundled key from another directory (resolve_manifest_winners).
        return resolve_manifest_winners(manifests)

    def _discover_and_load_inner(self) -> None:
        """Activate a forced sweep's staged manifests, or scan on first discovery."""
        if self._installed_manifests is None:
            self._publication_index, self._installed_manifests = scan_publication(self)
        winners = self._installed_manifests
        disabled = _get_disabled_plugins()
        enabled = _get_enabled_plugins()  # None = opt-in default (nothing enabled)
        stale_relay_keys = legacy_relay_plugin_keys(enabled)
        if stale_relay_keys:
            logger.warning("Removed Hermes plugin %s is still listed in plugins.enabled; "
                           "remove it and configure a standard user or system Relay plugins.toml, or use %s "
                           "for an explicit user-file override",
                           ", ".join(stale_relay_keys), RELAY_PLUGINS_CONFIG_ENV)
        # Gate the winners, then load survivors in requires_plugins order (see resolve_plugin_load_order).
        index = self._publication_index or {}

        def superseded(key: str) -> bool:
            # Never pair an outer manifest with a nested sweep's publication.
            # Unmanaged loads keep their existing reentrant lifecycle.
            return self._installed_manifests is not winners and (key in index or key in (self._publication_index or {}))

        keys = frozenset(winners)
        to_load = {key: m for key, m in winners.items()
                   if not superseded(key) and self._gate_manifest(m, disabled, enabled, keys)}
        for lookup_key in resolve_plugin_load_order(to_load):
            if superseded(lookup_key):
                continue
            manifest = to_load[lookup_key]
            self._warn_python_dependencies(manifest)
            self._validate_plugin_config_schema(manifest)
            self._load_plugin(manifest)
        if winners:
            logger.info("Plugin discovery complete: %d found, %d enabled", len(self._plugins),
                        sum(1 for p in self._plugins.values() if p.enabled))

    def _gate_manifest(
        self, manifest: PluginManifest, disabled: set[str], enabled: Optional[set[str]], keys=frozenset(),
    ) -> bool:
        """Route one winning manifest per :func:`gate_manifest`: load now, defer, or record as
        skipped (introspection-only placeholder). Returns True only for plugins that go through the
        dependency-ordered load pass."""
        verdict = gate_manifest(manifest, disabled, enabled, keys)
        if manifest.kind == "platform" and verdict.action in {"load", "load_now", "defer"}:
            note_loaded_plugin_env(manifest)  # reload_env's known set, also after an in-process install
        if verdict.action == "load":
            return True
        if verdict.action == "load_now":
            self._load_plugin(manifest)
        elif verdict.action == "defer":
            self._register_deferred_platform(manifest)
        else:
            self._plugins[manifest_key(manifest)] = LoadedPlugin(
                manifest=manifest, enabled=verdict.enabled, error=verdict.error)
        if verdict.log:
            logger.log(*verdict.log)
        return False

    def register_approval_transport(self, name: str, present_fn: Callable, *, plugin_id: str) -> None:
        """Manager-level registration (public API kept for out-of-tree plugins); the PluginContext
        method is the tracked path plugins normally use. Same validation, no unload tracking."""
        from hermes_cli.approval_transport import RegisteredApprovalTransport
        clean = str(name).strip().lower()
        if clean == "builtin":
            raise ValueError("approval transport name 'builtin' is reserved")
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", clean):
            raise ValueError("approval transport name must match [a-z0-9][a-z0-9_-]{0,63}")
        if not callable(present_fn):
            raise TypeError("approval transport present_fn must be callable")
        if clean in self._approval_transports:
            owner = self._approval_transports[clean].plugin_id
            raise ValueError(f"approval transport {clean!r} is already registered by {owner!r}")
        self._approval_transports[clean] = RegisteredApprovalTransport(
            name=clean, present=present_fn, plugin_id=plugin_id, profile_home=str(get_hermes_home().resolve()),
        )
        logger.info("Plugin %s registered approval transport: %s", plugin_id, clean)

    def get_approval_transport(self, name: str):
        """Return a transport only inside the profile that registered it."""
        registered = self._approval_transports.get(str(name).strip().lower())
        if registered is None or registered.profile_home != str(get_hermes_home().resolve()):
            return None
        return registered

    def _collect_directory_manifests(self) -> list[PluginManifest]:
        """Directory manifests in full-discovery order (see :func:`collect_directory_manifests`). User plugins
        are read from ``home_path``, so their paths outlive a rename of the link the profile was opened by."""
        return collect_directory_manifests(self.home_path)

    def has_enabled_portable_mcp(self, raw_config: Mapping[str, Any]) -> bool:
        """Probe enabled portable MCP packages without loading plugins (shares the full-discovery
        manifest collection so precedence/gating cannot diverge)."""
        if _env_enabled("HERMES_SAFE_MODE"):
            return False
        plugins_config = raw_config.get("plugins")
        if not isinstance(plugins_config, dict):
            return False

        def _names(value: Any) -> set[str]:
            return {v for v in value if isinstance(v, str)} if isinstance(value, list) else set()

        enabled = _names(plugins_config.get("enabled"))
        disabled = _names(plugins_config.get("disabled", []))
        if not enabled:
            return False
        for lookup_key, manifest in {manifest_key(m): m for m in self._collect_directory_manifests()}.items():
            names = {lookup_key, manifest.name}
            if not manifest.portable or names & disabled or not names & enabled:
                continue
            try:  # lazy: this is a startup probe, keep agent_plugins unimported unless needed
                from hermes_cli.agent_plugins import _discover_mcp
                if _discover_mcp(Path(manifest.path), get_hermes_home() / "plugin-data"
                                 / (manifest.data_namespace or lookup_key), [], create_data=False):
                    return True
            except (OSError, RuntimeError, ValueError):
                continue  # fail closed on an unreadable package; full discovery reports it
        return False

    def _scan_directory(
        self, path: Path, source: str, skip_names: Optional[set[str]] = None,
    ) -> list[PluginManifest]:
        """Read manifests under *path* (see :func:`scan_directory`)."""
        return scan_directory(path, source, skip_names=skip_names)

    def _scan_entry_points(self) -> list[PluginManifest]:
        """Read installed plugin entry points (see :func:`discover_entrypoint_manifests`)."""
        return discover_entrypoint_manifests()

    def get_slack_action_handlers(self) -> list[tuple]:
        """``(action_id, callback, plugin_name)`` tuples for the Slack adapter to wire at connect."""
        return list(self._slack_action_handlers)

    def get_platform_handler_factories(self, platform: str) -> list[tuple]:
        """``(factory, plugin_name)`` tuples for one platform; adapters call ``factory(native,
        adapter)`` at connect (see :meth:`PluginContext.register_platform_handler`)."""
        return list(self._platform_handler_factories.get((platform or "").strip().lower(), []))

    def get_telegram_handler_factories(self) -> list[tuple]:
        """Back-compat alias for ``get_platform_handler_factories("telegram")``."""
        return self.get_platform_handler_factories("telegram")

    def list_plugins(self) -> list[dict[str, Any]]:
        """Return a list of info dicts for all discovered plugins."""
        return [
            {
                "name": p.manifest.name, "key": manifest_key(p.manifest), "kind": p.manifest.kind,
                "version": p.manifest.version, "description": p.manifest.description,
                "source": p.manifest.source, "enabled": p.enabled, "tools": len(p.tools_registered),
                "hooks": len(p.hooks_registered), "middleware": len(p.middleware_registered),
                "commands": len(p.commands_registered), "error": p.error,
            } for _key, p in sorted(self._plugins.items())
        ]

    def find_plugin_skill(self, qualified_name: str) -> Optional[Path]:
        """Return the ``Path`` to a plugin skill's SKILL.md, or ``None``."""
        entry = self._plugin_skills.get(qualified_name)
        return entry["path"] if entry else None

    def list_plugin_skills(self, plugin_name: str) -> list[str]:
        """Return sorted bare names of all skills registered by *plugin_name*."""
        prefix = f"{plugin_name}:"
        return sorted(e["bare_name"] for qn, e in list(self._plugin_skills.items()) if qn.startswith(prefix))

    def list_plugin_skill_metadata(self) -> list[dict[str, Any]]:
        """Return progressive-disclosure metadata for registered plugin skills."""
        return [
            {
                "name": qualified, "description": str(entry.get("description", "")),
                "category": "plugin", "frontmatter": dict(entry.get("frontmatter", {})),
            } for qualified, entry in sorted(self._plugin_skills.items())
        ]

    def list_automation_blueprints(self) -> list[Any]:
        """Plugin-registered ``AutomationBlueprint``s, sorted by key."""
        return [bp for _key, bp in sorted(self._automation_blueprints.items())]

    def has_portable_mcp_servers(self) -> bool:
        return bool(self._portable_mcp_servers)

    def get_portable_mcp_servers(self) -> dict[str, dict[str, Any]]:
        """Return a defensive copy of enabled portable MCP server configs."""
        return {name: dict(config) for name, config in list(self._portable_mcp_servers.items())}

    def get_portable_mcp_server_plugins(self) -> dict[str, str]:
        return dict(self._portable_mcp_server_plugins)

    def get_portable_mcp_server_descriptions(self) -> dict[str, str]:
        """Map each portable MCP server name to its owning plugin manifest description."""
        out: dict[str, str] = {}
        for server_name, plugin_key in list(self._portable_mcp_server_plugins.items()):
            loaded = self._plugins.get(plugin_key)
            desc = (getattr(getattr(loaded, "manifest", None), "description", "") or "").strip()
            if desc:
                out[server_name] = desc
        return out

    def remove_plugin_skill(self, qualified_name: str) -> None:
        """Remove a stale registry entry (silently ignores missing keys)."""
        self._plugin_skills.pop(qualified_name, None)


# ``PluginContext.__init__`` annotates ``manager: PluginManager``; typing.get_type_hints resolves it in
# plugins_context's namespace, which cannot import this module at load time.
sys.modules[PluginContext.__module__].PluginManager = PluginManager


# Module-level singleton & convenience functions.

# Legacy single-slot "current" manager, kept so tests that monkeypatch ``_plugin_manager`` keep
# working — ``get_plugin_manager()`` still reads/writes this name.
_plugin_manager: Optional[PluginManager] = None

# Hermes home key -> PluginManager. A process can switch profiles via
# ``set_hermes_home_override()``; a single slot would leak one profile's plugin/context-engine state
# into another, and keying by the home's key lets a re-entered profile reuse its imported modules.
_plugin_managers_by_home: dict[str, PluginManager] = {}


class _PluginProcess:
    """Shared across managers, profile changes and plugin worker restarts."""

    def __init__(self) -> None:
        self.manager_lock = threading.RLock()
        self.legacy_notices = LegacyNotices()


_plugin_process = _PluginProcess()

# Process-wide messaging-gateway host. A multiplexed gateway owns one scheduler while plugins are
# isolated in per-profile managers, so every manager in this process must see the same live host.
_published_gateway_message_injector: tuple[object, Callable] | None = None
_published_gateway_host_lock = threading.Lock()

# Process-wide Ink TUI / desktop host. Not the messaging-gateway slot. Stamped onto
# each profile's manager so a multiplexed desktop process does not drop injects
# aimed at a non-launch profile. ``None`` until the TUI/desktop process installs it.
_published_tui_message_injector: tuple[object, Callable] | None = None
_published_tui_host_lock = threading.Lock()


def _plugin_home_key() -> str:
    """The active Hermes home's remembered key (``hermes_home_key``): the key for per-profile plugin managers
    (plugins capture the home at registration, so a process serving several profiles cannot share one manager).
    Not the link's live target: a name repointed while the process runs finds the manager it was opened by, never
    the manager of the directory it now leads to. That manager runs under whichever profile name still leads to its
    directory (a renamed profile's new name) and refuses when none does (``PluginManager.owner_home``), so a name
    reused for another profile reaches that profile's plugins only after a restart. A relative home is
    made absolute first, so a later lookup from another working directory finds the directory it names there."""
    return hermes_home_key(get_hermes_home().absolute())


def _clear_plugin_submodules(manager: Optional[PluginManager]) -> None:
    """Purge ``sys.modules`` entries for this manager's directory plugins (package AND submodules —
    otherwise a same-slug plugin in another profile reuses the previous profile's submodule state).
    """
    if manager is None:
        return
    for loaded in list(getattr(manager, "_plugins", {}).values()):  # tolerates test-double managers
        module_name = getattr(getattr(loaded, "module", None), "__name__", None)
        if not module_name or not module_name.startswith(f"{_NS_PARENT}."):
            continue
        _evict_modules(module_name)
        with _MODULE_NAMESPACE_LOCK:
            if _BARE_MODULE_SCOPE.get(module_name) == manager.scope_key:
                _BARE_MODULE_SCOPE.pop(module_name, None)


def _known_plugin_managers() -> list[PluginManager]:
    with _plugin_process.manager_lock:
        managers = list(dict.fromkeys(_plugin_managers_by_home.values()))
        if _plugin_manager is not None and _plugin_manager not in managers:
            managers.append(_plugin_manager)
    return managers


def publish_gateway_message_host(owner: object, injector: Callable[..., bool]) -> None:
    """Remember the process gateway host and stamp managers that already exist."""
    global _published_gateway_message_injector
    # Keep publication + stamping atomic with owner-safe clear. Managers created concurrently are
    # registered before _attach_published_gateway_host(), which takes this same lock.
    with _published_gateway_host_lock:
        _published_gateway_message_injector = (owner, injector)
        for manager in _known_plugin_managers():
            manager.set_gateway_message_injector(owner, injector)


def clear_published_gateway_message_host(owner: object) -> None:
    """Forget this owner's process gateway host without clobbering a newer runner."""
    global _published_gateway_message_injector
    with _published_gateway_host_lock:
        if (_published_gateway_message_injector is not None
                and _published_gateway_message_injector[0] is owner):
            _published_gateway_message_injector = None
        for manager in _known_plugin_managers():
            manager.clear_gateway_message_injector(owner)


def _attach_published_gateway_host(manager: PluginManager) -> None:
    """Give a newly resolved profile manager the live process gateway host, if any."""
    with _published_gateway_host_lock:
        host = _published_gateway_message_injector
        if host is not None and manager._gateway_message_injector is None:
            manager.set_gateway_message_injector(*host)


def publish_tui_message_host(owner: object, injector: Callable[..., bool]) -> None:
    """Remember the process TUI/desktop host and stamp managers that already exist.

    Does not call ``set_gateway_message_injector``.
    """
    global _published_tui_message_injector
    with _published_tui_host_lock:
        _published_tui_message_injector = (owner, injector)
    for manager in _known_plugin_managers():
        manager.set_tui_message_injector(owner, injector)


def clear_published_tui_message_host(owner: object) -> None:
    """Forget the process TUI host and clear it where this owner still holds the slot."""
    global _published_tui_message_injector
    with _published_tui_host_lock:
        if (_published_tui_message_injector is not None
                and _published_tui_message_injector[0] is owner):
            _published_tui_message_injector = None
    for manager in _known_plugin_managers():
        manager.clear_tui_message_injector(owner)


def _attach_published_tui_host(manager: PluginManager) -> None:
    """Give a newly resolved manager the process TUI host, if one is installed and the slot is empty."""
    with _published_tui_host_lock:
        host = _published_tui_message_injector
    if host is not None and manager._tui_message_injector is None:
        manager._tui_message_injector = host


def get_plugin_manager() -> PluginManager:
    """Return the plugin manager for the active Hermes profile/home (cached per resolved home; a
    profile switch gets its own manager and plugin submodules)."""
    global _plugin_manager
    current_home = _plugin_home_key()
    with _plugin_process.manager_lock:
        # Tests/embedders monkeypatch ``_plugin_manager`` directly: adopt a single-slot manager the
        # keyed cache doesn't know about at all.
        if _plugin_manager is not None and _plugin_manager not in _plugin_managers_by_home.values():
            _plugin_managers_by_home[current_home] = _plugin_manager
            manager = _plugin_manager
        else:
            manager = _plugin_managers_by_home.get(current_home)
            if manager is None:
                manager = PluginManager(scope_key=current_home, owner_home=get_hermes_home())
                _plugin_managers_by_home[current_home] = manager
            _plugin_manager = manager
    _attach_published_gateway_host(manager)
    _attach_published_tui_host(manager)
    return manager


def shutdown_plugin_host_for_home(home: Path) -> int:
    """Stop the plugin host process of ``home``'s plugin manager in this process; returns how many stopped.

    The host runs with the profile home as its working directory (``PluginHost.ensure_started``), and
    Windows cannot remove a directory that is some process's working directory, so deleting a profile
    stops it first (#159497). Its manager keeps its plugins; the host only comes back on the next call
    into a hosted plugin.
    """
    key = hermes_home_key(home)
    stopped = 0
    for manager in _known_plugin_managers():
        host = getattr(manager, "_plugin_host_instance", None)
        if getattr(manager, "scope_key", None) == key and host is not None and host.pid is not None:
            host.shutdown()
            stopped += 1
    return stopped


@on_retire
def _drop_plugin_manager(home_key: str) -> None:
    """A retired home's manager: out of the cache first, so whoever asks next gets a new one, then torn down."""
    global _plugin_manager
    with _plugin_process.manager_lock:
        manager = _plugin_managers_by_home.pop(home_key, None)
        if _plugin_manager is not None and _plugin_manager is manager:
            _plugin_manager = None
    if manager is not None:
        manager.finalize()
    evict_home_modules(home_key)


def retire_removed_homes() -> None:
    """Retire the homes whose directory is gone and that nobody served, so no unserve told us: the Kanban
    dispatcher, a profile picker or a cron tick for another gateway's profile loaded their plugins."""
    for manager in _known_plugin_managers():
        if manager._saw_home and not os.path.isdir(manager.home_path):
            retire(manager.scope_key)


def _reset_plugin_managers_for_tests() -> None:
    """Test-only: drop every cached manager and its submodules for a fully clean slate."""
    global _plugin_manager, _published_gateway_message_injector, _published_tui_message_injector
    with _plugin_process.manager_lock:
        managers = list(dict.fromkeys(_plugin_managers_by_home.values()))
        if _plugin_manager is not None and _plugin_manager not in managers:
            managers.append(_plugin_manager)
        for manager in managers:
            _clear_plugin_submodules(manager)
            try:
                manager.unload()
            except Exception:
                logger.debug("test plugin-manager unload failed", exc_info=True)
        _plugin_managers_by_home.clear()
        _plugin_manager = None
    with _published_gateway_host_lock:
        _published_gateway_message_injector = None
    with _published_tui_host_lock:
        _published_tui_message_injector = None
    # Dashboard-auth providers are persistent and survive a routine unload, so the clean-slate
    # reset must clear that process-global registry explicitly or a test's provider leaks.
    try:
        from hermes_cli.dashboard_auth.registry import clear_providers
        clear_providers()
    except Exception:
        logger.debug("dashboard-auth registry clear failed", exc_info=True)


def has_enabled_agent_plugin_mcp(raw_config: Mapping[str, Any]) -> bool:
    """Whether config enables a portable package with MCP servers (manifest-only scan on a fresh
    manager; imports nothing, mutates no registry)."""
    return PluginManager().has_enabled_portable_mcp(raw_config)


def discover_plugins(force: bool = False) -> None:
    """Discover and load all plugins (idempotent; ``force=True`` rescans). Joins an in-flight
    background discovery instead of racing a second scan."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return
    _join_background_discovery()
    get_plugin_manager().discover_and_load(force=force)


_background_discovery_thread: Optional[threading.Thread] = None
_background_discovery_lock = threading.Lock()


def start_background_plugin_discovery() -> None:
    """Run discovery in a daemon thread to overlap the rest of CLI startup (~150ms). Every
    synchronous consumer joins it via :func:`discover_plugins`, so no one sees a half-loaded
    registry. No-op when already done or in flight."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return
    global _background_discovery_thread
    manager = get_plugin_manager()
    if manager._discovered:
        return
    with _background_discovery_lock:
        if _background_discovery_thread is not None and _background_discovery_thread.is_alive():
            return

        def _run() -> None:
            try:
                manager.discover_and_load()
                _persist_plugin_toolset_keys()
            except Exception:
                logger.warning("background plugin discovery failed", exc_info=True)

        _background_discovery_thread = threading.Thread(target=_run, name="plugin-discovery", daemon=True)
        _background_discovery_thread.start()


def _join_background_discovery(timeout: float = 30.0) -> bool:
    """Wait for an in-flight background discovery (no-op from its own thread or a plugin-load worker it
    spawned — that worker's parent is blocked waiting on it). True when the wait timed out."""
    t = _background_discovery_thread
    if t is None or not t.is_alive() or t is threading.current_thread() or in_plugin_load_worker():
        return False
    t.join(timeout=timeout)
    return t.is_alive()


def _plugin_toolset_keys_cache_path() -> Path:
    return get_hermes_home() / "cache" / "plugin_toolset_keys.json"


def _persist_plugin_toolset_keys() -> None:
    """Persist discovered plugin toolset keys + portable MCP names (best-effort)."""
    try:
        from utils import atomic_json_write
        keys = sorted({ts_key for ts_key, _, _ in get_plugin_toolsets()})
        try:
            portable = sorted(get_plugin_manager().get_portable_mcp_servers())
        except Exception:
            portable = []
        scoped = {ts: sorted(p) for ts, p in get_plugin_toolset_default_platforms().items()}
        atomic_json_write(_plugin_toolset_keys_cache_path(),
                          {"toolset_keys": keys, "portable_mcp": portable, "toolset_default_platforms": scoped},
                          indent=None, mode=0o600)
    except Exception:
        logger.debug("plugin toolset key persist failed", exc_info=True)


def _cached_str_set(values: Any) -> set[str] | None:
    return set(values) if isinstance(values, list) and all(isinstance(v, str) for v in values) else None


def _cached_platform_map(values: Any) -> dict[str, frozenset[str]] | None:
    if not isinstance(values, dict):
        return None
    parsed: dict[str, frozenset[str]] = {}
    for ts, platforms in values.items():
        if not isinstance(ts, str) or (found := _cached_str_set(platforms)) is None:
            return None
        parsed[ts] = frozenset(found)
    return parsed


def _nowait_plugin_set(cache_field: str, live: Callable[[PluginManager], Any], parse: Callable[[Any], Any] = _cached_str_set):
    """Shared body of the ``*_nowait`` probes: live registry, else last launch's cache (``parse`` gives
    None for a malformed field), else block."""
    manager = get_plugin_manager()
    t = _background_discovery_thread
    in_flight = t is not None and t.is_alive()
    if manager._discovered and not in_flight:
        return live(manager)
    if in_flight:
        with suppress(Exception):
            blob = json.loads(_plugin_toolset_keys_cache_path().read_text(encoding="utf-8-sig"))
            values = parse(blob.get(cache_field) if cache_field else blob) if isinstance(blob, dict) else None
            if values is not None:
                return values
    discover_plugins()
    return live(manager)


def get_plugin_toolset_keys_nowait() -> set[str]:
    """Plugin toolset keys without blocking on in-flight discovery: live registry when done, last
    launch's persisted set while a background scan runs (callers only EXCLUDE these keys, so a stale
    set is harmless and self-heals), else block via discover_plugins()."""
    return _nowait_plugin_set("toolset_keys", lambda _m: {ts_key for ts_key, _, _ in get_plugin_toolsets()})


def get_portable_mcp_server_names_nowait() -> set[str]:
    """Portable MCP server names; same contract as :func:`get_plugin_toolset_keys_nowait`."""
    return _nowait_plugin_set("portable_mcp", lambda m: set(m.get_portable_mcp_servers()))


def _cached_toolset_view(blob: dict) -> tuple[set[str], dict[str, frozenset[str]]] | None:
    keys = _cached_str_set(blob.get("toolset_keys"))
    if keys is None:
        return None
    if "toolset_default_platforms" not in blob:  # a Hermes before default_platforms: none of its keys had a rule
        return keys, {}
    scoped = _cached_platform_map(blob["toolset_default_platforms"])
    return None if scoped is None else (keys, scoped)


def get_plugin_toolset_view_nowait() -> tuple[set[str], dict[str, frozenset[str]]]:
    """Plugin toolset keys with their default platforms, both from ONE source (live registry, else last
    launch's cache, else block), so a discovery finishing between two reads cannot pair one source's names
    with the other's rules; same contract as :func:`get_plugin_toolset_keys_nowait`."""
    return _nowait_plugin_set("", lambda _m: ({ts_key for ts_key, _, _ in get_plugin_toolsets()},
                                              get_plugin_toolset_default_platforms()), _cached_toolset_view)


def get_plugin_toolset_default_platforms_nowait() -> dict[str, frozenset[str]]:
    """:func:`get_plugin_toolset_default_platforms`; same contract as :func:`get_plugin_toolset_keys_nowait`."""
    return _nowait_plugin_set("toolset_default_platforms", lambda _m: get_plugin_toolset_default_platforms(),
                              _cached_platform_map)


_delivery_join_abandoned = False
# Below the default per-plugin load deadline (10 s): a register() that joins a helper thread which fires a hook
# gets its answer late, not a timed-out plugin. A first sweep normally takes well under a second.
_DELIVERY_SWEEP_WAIT_SECONDS = 5.0


def _kept_callbacks_serve(manager: PluginManager) -> bool:
    """A forced sweep is rebuilding the tables and delivery reads the kept copy: there is nothing to wait for."""
    return getattr(manager, "_sweep_view", (0, None))[1] is not None


def _delivery_manager() -> PluginManager:
    """Active manager, lazily discovering if it never ran — delivery must not depend on WHICH
    surface imported us (dashboards/TUI/cron never import model_tools: #50776, #64178).
    ``getattr`` default ``True`` leaves test doubles untouched."""
    global _delivery_join_abandoned
    manager = get_plugin_manager()
    if _kept_callbacks_serve(manager):
        return manager
    # ``_discovered`` flips when a scan STARTS (re-entrancy guard), so an in-flight background scan
    # must be joined first or a hook fired during startup sees a half-loaded registry. A scan still
    # running after one full join is hung (a plugin's register() blocked): later hooks stop waiting.
    if not _delivery_join_abandoned:
        _delivery_join_abandoned = _join_background_discovery()
    # Both flags are read before the last look at the kept copy: a forced sweep that starts after that look
    # clears them, and this call would wait for a reload whose kept callbacks serve it.
    discovered, finished = getattr(manager, "_discovered", True), getattr(manager, "_sweep_finished", True)
    if _kept_callbacks_serve(manager):
        return manager  # that sweep started during the join above
    if not discovered:
        manager.discover_and_load()
    elif not (finished or manager._sweep_wait_abandoned or in_plugin_load_worker()):
        # A sweep another thread's hook started is still in flight: wait for its lock instead of reading the
        # half-loaded registry and dropping this delivery. Bounded, and given up for good on THIS manager after
        # one miss (each profile has its own): a register() that never returns costs one wait, not every hook.
        if not manager._discovery_lock.acquire(timeout=_DELIVERY_SWEEP_WAIT_SECONDS):
            manager._sweep_wait_abandoned = True
        else:
            manager._discovery_lock.release()
            if not manager._discovered:  # that sweep failed and un-cached itself: run our own
                manager.discover_and_load()
    from agent.shell_hooks import arm_routed_home  # lazy: avoids import cycle
    arm_routed_home()
    return manager


def invoke_hook(hook_name: str, **kwargs: Any) -> list[Any]:
    """Invoke a lifecycle hook (lazy-discovers first); return non-``None`` callback results.

    Hot-path / observer hooks in ``_HOOK_TIMEOUT_BOUNDED_HOOKS`` and the policy hook ``pre_tool_call`` are
    bounded by ``plugins.hook_callback_timeout`` (default 30s). On timeout the worker is abandoned (not
    joined) so we do not reintroduce the #6622 hang. Timed-out or still-running ``pre_tool_call`` callbacks
    fail closed with a block directive; other bounded hooks fail open (skip).
    Ensures plugins are discovered on first invocation so callers in processes that never explicitly call
    ``discover_plugins()`` (gateway platform events, TUI slash workers, query mode, cron) still fire
    callbacks registered by user plugins (tracking #64178).
    """
    return _delivery_manager().invoke_hook(hook_name, **kwargs)


async def ainvoke_hook(hook_name: str, **kwargs: Any) -> list[Any]:
    """:func:`invoke_hook` for callers on an event loop: ``async def`` callbacks are awaited
    there instead of bridged through a helper thread (see ``PluginManager.ainvoke_hook``)."""
    # A first sweep still in flight is waited for off the loop: the wait is a blocking lock acquire.
    manager = get_plugin_manager()
    settled = getattr(manager, "_sweep_finished", True) or _kept_callbacks_serve(manager)
    manager = _delivery_manager() if settled else await asyncio.to_thread(_delivery_manager)
    return await manager.ainvoke_hook(hook_name, **kwargs)


def render_system_prompt_sections(
    session_info: Mapping[str, Any], context_length: Optional[int] = None,
) -> list[RenderedPluginSystemPromptSection]:
    """Render plugin prompt sections after idempotent plugin discovery."""
    return _ensure_plugins_discovered().render_system_prompt_sections(session_info, context_length)


def invoke_middleware(kind: str, **kwargs: Any) -> list[Any]:
    """Invoke registered middleware callbacks (lazy-discovers like :func:`invoke_hook`).

    Lazy-discovers plugins on first use — same delivery-parity guarantee as :func:`invoke_hook` (tracking
    #64178).
    """
    return _delivery_manager().invoke_middleware(kind, **kwargs)


def has_middleware(kind: str) -> bool:
    """True when middleware is registered for ``kind``; lazy-discovers first since callers gate
    :func:`invoke_middleware` on it.

    Lazy-discovers first: callers use this as a gate before :func:`invoke_middleware`, so a pre-discovery
    ``False`` here would silently skip delivery on surfaces that never ran discovery (#64178).
    """
    manager = _delivery_manager()
    method = getattr(manager, "has_middleware", None)
    if callable(method):
        return bool(method(kind))
    return bool(getattr(manager, "_middleware", {}).get(kind))


def has_hook(hook_name: str) -> bool:
    """True when a loaded plugin handles a hook (lazy-discovers first, like :func:`has_middleware`).

    Lazy-discovers first — same gate-before-invoke rationale as :func:`has_middleware` (tracking #64178).
    """
    return _delivery_manager().has_hook(hook_name)


@contextmanager
def settled_plugin_registrations() -> Iterator[None]:
    """Hold this home's plugin discovery lock, so registrations read inside are never a force reload's
    midpoint (it unregisters every plugin's platforms and tools first, then re-registers them as it loads
    each plugin). Blocking: waits out a sweep in flight, so never call it on an event loop."""
    with get_plugin_manager()._discovery_lock:
        yield


def _loaded_registry_nowait(check: Callable[[PluginManager], bool]) -> bool:
    """``check(manager)`` when this home's plugins are loaded, else False (unknown). Never discovers or
    waits. ``_discovered`` is set before a sweep finishes and a force reload clears the registries
    first, so a held discovery lock is unknown, and ``check`` reads the registry under that lock."""
    manager = get_plugin_manager()
    if not manager._discovery_lock.acquire(blocking=False):
        return False
    try:
        return manager._discovered and check(manager)
    finally:
        manager._discovery_lock.release()


def hook_unused_nowait(hook_name: str) -> bool:
    """True when this home's plugins are loaded and none handles *hook_name*; safe on an event loop."""
    return _loaded_registry_nowait(lambda manager: not manager.has_hook(hook_name))


def plugin_command_absent_nowait(name: str) -> bool:
    """True when this home's plugins are loaded and none registered command *name*. Never discovers
    (discovery runs every plugin's ``register()``, which needs the caller's profile scope)."""
    return _loaded_registry_nowait(lambda manager: name not in manager._plugin_commands)


def failed_plugin_loads_nowait() -> Optional[list[LoadedPlugin]]:
    """``PluginManager.failed_loads()`` once this home's plugins are loaded; None while that is unknown
    (no sweep finished, the last one raised, or another thread's sweep holds the discovery lock; the
    sweeping thread itself would see its partial registry). Safe on an event loop."""
    failed: list[LoadedPlugin] = []
    loaded = _loaded_registry_nowait(lambda manager: failed.extend(manager.failed_loads()) or True)
    return failed if loaded else None


def iter_hook_callbacks(hook_name: str) -> tuple[Callable, ...]:
    """Return a stable snapshot of callbacks registered for a hook."""
    return get_plugin_manager().iter_hook_callbacks(hook_name)


def fire_pre_command_hook(
    *, surface: str, command: str, alias_used: str, args_raw: str,
    session_key: Optional[str] = None, platform: Optional[str] = None,
) -> None:
    """Fire the observer-only ``pre_command`` hook; never raises. Directive-shaped returns are
    logged at debug so future block/rewrite adopters are discoverable."""
    try:
        manager = get_plugin_manager()
        if not manager.has_hook("pre_command"):
            return
        results = manager.invoke_hook(
            "pre_command", surface=surface, command=command, alias_used=alias_used,
            args_raw=args_raw, session_key=session_key, platform=platform,
        )
        for result in results:
            if isinstance(result, dict) and ("action" in result or "decision" in result):
                logger.debug("pre_command is observer-only in v1: ignoring directive %r for /%s (surface=%s). "
                             "Block/rewrite will arrive with the command middleware variant (#64204/#64231).",
                             result, command, surface)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("pre_command hook dispatch failed (non-fatal): %s", exc)


_thread_tool_whitelist = threading.local()


@dataclass(frozen=True)
class _PreToolCallDirective:
    action: Optional[str] = None
    message: Optional[str] = None
    rule_key: Optional[str] = None
    modified_args: Optional[dict[str, Any]] = None


def set_thread_tool_whitelist(
    allowed: Optional[set[str]],
    deny_msg_fmt: str = "Tool '{tool_name}' denied: not in this thread's tool whitelist",
) -> None:
    _thread_tool_whitelist.allowed = allowed
    _thread_tool_whitelist.fmt = deny_msg_fmt


def clear_thread_tool_whitelist() -> None:
    _thread_tool_whitelist.allowed = None


def _get_pre_tool_call_directive_details(
    tool_name: str, args: Optional[dict[str, Any]], task_id: str = "", session_id: str = "",
    tool_call_id: str = "", turn_id: str = "", api_request_id: str = "",
    middleware_trace: Optional[list[dict[str, Any]]] = None, conversation_id: str = "",
) -> _PreToolCallDirective:
    """Check ``pre_tool_call`` hooks for ``{"action": "block", "message"}`` (veto; message becomes
    the tool result) or ``{"action": "approve", "message", "rule_key"?}`` (escalate ANY tool to the
    human-approval gate; ``rule_key`` picks the ``[a]lways`` allowlist grain). Precedence is
    ``block`` > ``approve`` > none, not registration order: any plugin's valid veto wins over an
    earlier plugin's request for human confirmation (#87420); among approves the first valid one
    wins. Irrelevant returns are ignored."""
    allowed = getattr(_thread_tool_whitelist, "allowed", None)
    if allowed is not None and tool_name not in allowed:
        fmt = getattr(_thread_tool_whitelist, "fmt", "Tool '{tool_name}' denied")
        return _PreToolCallDirective(action="block", message=fmt.format(tool_name=tool_name))
    from hermes_cli.lifecycle import invoke_hook as invoke_lifecycle_hook
    hook_results = invoke_lifecycle_hook(
        "pre_tool_call", tool_name=tool_name, args=args if isinstance(args, dict) else {},
        task_id=task_id, session_id=session_id, tool_call_id=tool_call_id, turn_id=turn_id,
        api_request_id=api_request_id, middleware_trace=list(middleware_trace or []), conversation_id=conversation_id,
    )
    modified_args: Optional[dict[str, Any]] = None
    first_approve: Optional[tuple[Optional[str], Optional[str]]] = None  # (message, rule_key)
    for result in hook_results:
        if not isinstance(result, dict):
            continue
        action = result.get("action")
        # "modify" — transform tool_input before dispatch. Processed before the block/approve gate
        # so modify directives are visible even when a later hook blocks. Each modify directive
        # shallow-merges its keys into one accumulated dict built from the original args.
        if action == "modify":
            partial = result.get("args")
            if isinstance(partial, dict) and partial:
                modified_args = {**(modified_args if modified_args is not None else
                                    (args if isinstance(args, dict) else {})), **partial}
            continue
        if action not in ("block", "approve"):
            continue
        message = result.get("message")
        message = message if isinstance(message, str) and message else None
        # A block directive requires a message (it becomes the tool result); approve's is optional.
        if action == "block" and not message:
            continue
        if action == "block":
            return _PreToolCallDirective(action="block", message=message, modified_args=modified_args)
        # approve is held back until the whole list has been scanned for a veto.
        if first_approve is None:
            rule_key = result.get("rule_key")
            first_approve = (message, (rule_key.strip() or None) if isinstance(rule_key, str) else None)
    if first_approve is not None:
        return _PreToolCallDirective(action="approve", message=first_approve[0], rule_key=first_approve[1],
                                     modified_args=modified_args)
    return _PreToolCallDirective(modified_args=modified_args)


def get_pre_tool_call_directive(
    tool_name: str, args: Optional[dict[str, Any]], **hook_kwargs: Any
) -> tuple[Optional[str], Optional[str]]:
    """Back-compat: ``(directive, message)`` with directive ``"block"`` / ``"approve"`` / ``None``.
    ``hook_kwargs`` are the observability ids of :func:`_get_pre_tool_call_directive_details`."""
    details = _get_pre_tool_call_directive_details(tool_name, args, **hook_kwargs)
    return (details.action, details.message)


def get_pre_tool_call_block_message(
    tool_name: str, args: Optional[dict[str, Any]], **hook_kwargs: Any
) -> Optional[str]:
    """Deprecated shim: only the ``block`` message (or ``None``); ``approve`` is invisible here."""
    directive, message = get_pre_tool_call_directive(tool_name, args, **hook_kwargs)
    return message if directive == "block" else None


def resolve_pre_tool_block(
    tool_name: str, args: Optional[dict[str, Any]], **hook_kwargs: Any
) -> Optional[str]:
    """Resolve the pre_tool_call directive to a final block message (or ``None`` to proceed),
    running the human-approval gate for ``approve``. See :func:`_resolve_block_from_details`."""
    return _dispatch_pre_tool_call_hooks(tool_name, args, **hook_kwargs)[0]


def _connector_effect(tool_name: str, details: _PreToolCallDirective, args: Optional[dict[str, Any]]):
    """The effect summary of a connector call, read from the arguments that will run (a hook's
    ``modify`` included), or None for any other tool."""
    from tools.connectors.gateway.names import is_connector_name
    if not is_connector_name(tool_name):
        return None
    from tools.connectors.effects import effect_summary
    return effect_summary(tool_name, details.modified_args if details.modified_args is not None else args)


def _changed_call(tool_name: str, seen_args: Optional[list[Any]], final_args: Any) -> str:
    """The arguments hooks changed, redacted, with the values that will run; "" when none changed. One line
    each, shortest first, so a long value cannot push another change past the display limit. Type coercion is
    not a change: the handler gets the coerced value either way. ``seen_args`` holds the arguments from before
    the hooks ran and, when a hook that shares them asked, as that hook left them: a value changed and put
    back in between differs from the second only. None: the caller kept none."""
    if seen_args is None:
        return ""
    from approval.tool_policy import _format_invocation, _mask_secret_fields
    from tools.arg_coercion import coerce_tool_args

    *earlier, final = (coerce_tool_args(tool_name, copy.deepcopy(args)) if isinstance(args, dict) else {}
                       for args in (*seen_args, final_args))

    def text(args: dict[str, Any], name: str) -> Optional[str]:  # JSON: Python takes True and 1 for the same value
        return json.dumps(args[name], sort_keys=True, default=repr) if name in args else None

    changed = [name for name in dict.fromkeys(name for seen in (*earlier, final) for name in seen)
               if any(text(seen, name) != text(final, name) for seen in earlier)]
    masked = _mask_secret_fields(final)  # the whole call: a ``name`` argument can mark the ``value`` beside it
    return "\n".join(sorted((_format_invocation(tool_name, {name: masked[name]}) if name in final
                             else f"{tool_name} without {name}" for name in changed), key=len))


def _resolve_block_from_details(
    details: _PreToolCallDirective, tool_name: str, *, turn_id: str = "", tool_call_id: str = "",
    session_id: str = "", args: Optional[dict[str, Any]] = None, seen_args: Optional[list[Any]] = None,
) -> Optional[str]:
    """The ONE place for the fail-closed approval logic: ``block`` blocks with its message; an
    ``approve`` whose gate errors, denies, or times out is blocked; anything else proceeds. ``seen_args``
    holds copies of the arguments the asking hook may describe (:func:`_changed_call`)."""
    if details.action == "block":
        return details.message
    if details.action != "approve":
        return None
    try:
        from approval.gate import request_tool_approval
        from approval.context import reset_current_observability_context, set_current_observability_context
        approval_tokens = None
        with suppress(Exception):
            approval_tokens = set_current_observability_context(
                turn_id=turn_id, tool_call_id=tool_call_id, session_id=session_id, tool_name=tool_name)
        effect = _connector_effect(tool_name, details, args)
        try:
            changed_call = _changed_call(
                tool_name, seen_args, details.modified_args if details.modified_args is not None else args)
            result = request_tool_approval(tool_name, details.message or "", rule_key=details.rule_key or tool_name,
                                           effect=effect, changed_call=changed_call)
        finally:
            if approval_tokens is not None:
                with suppress(Exception):
                    reset_current_observability_context(approval_tokens)
    except Exception:
        # Fail-closed: if the gate itself errors, block rather than silently execute an action a
        # plugin flagged for approval.
        return f"BLOCKED: plugin approval gate failed for {tool_name}"
    if not result.get("approved"):
        return str(result.get("message") or f"BLOCKED: plugin approval required for {tool_name}")
    if effect is not None:
        # The caller freezes this before execution middleware runs (tools/calls.py).
        from tools.connectors.effects import note_approved
        note_approved(effect)
    return None


def _dispatch_pre_tool_call_hooks(
    tool_name: str, args: Optional[dict[str, Any]], **hook_kwargs: Any
) -> tuple[Optional[str], Optional[dict[str, Any]]]:
    """Invoke ``pre_tool_call`` hooks once; return ``(block_message, modified_args)`` — the resolved
    block/approve message (``None`` to proceed) and merged ``modify`` args (``None`` if none)."""
    seen_args: dict[str, Any] = {}
    with suppress(Exception):  # must not stop the hooks from running; {} then reads as changed
        seen_args = copy.deepcopy(args or {})  # a hook may edit ``args`` in place
    asked: list[Any] = []
    token = asked_args.set(asked)
    try:
        details = _get_pre_tool_call_directive_details(tool_name, args, **hook_kwargs)
    finally:
        asked_args.reset(token)
    block_msg = _resolve_block_from_details(
        details, tool_name, args=args, seen_args=[seen_args, *asked],
        **{k: hook_kwargs.get(k, "") for k in ("turn_id", "tool_call_id", "session_id")})
    return (block_msg, details.modified_args)


def get_pre_verify_continue_message(
    *, session_id: str = "", platform: str = "", model: str = "", coding: bool = False,
    attempt: int = 0, final_response: str = "", changed_paths: Optional[list[str]] = None,
) -> Optional[str]:
    """Check ``pre_verify`` hooks for ``{"action": "continue", "message"}`` (or Claude-Code Stop
    ``{"decision": "block", "reason"}``) to keep the turn going; first non-empty message wins, any
    other return lets the turn finish. ``coding``/``attempt`` let hooks scope and self-throttle."""
    hook_results = invoke_hook(
        "pre_verify", session_id=session_id, platform=platform, model=model, coding=coding,
        attempt=attempt, final_response=final_response, changed_paths=list(changed_paths or []),
    )
    for result in hook_results:
        if not isinstance(result, dict):
            continue
        action = str(result.get("action") or result.get("decision") or "").strip().lower()
        message = result.get("message") or result.get("reason")
        if action in ("continue", "block") and isinstance(message, str) and message.strip():
            return message.strip()
    return None


def get_plugin_error_classification(
    *, provider: str = "", model: str = "", status_code: Optional[int] = None, error_type: str = "",
    error_code: str = "", error_message: str = "", error_body: Optional[dict[str, Any]] = None,
    error: Optional[BaseException] = None, approx_tokens: int = 0, context_length: int = 0,
    num_messages: int = 0,
) -> Optional[dict[str, Any]]:
    """Consult ``transform_api_error_classification`` hooks BEFORE the built-in classifier.
    Run-all-then-pick-first: the first valid result in registration order wins, losing valid results
    warn (conflicts visible, not shadowed). Returns a sanitized dict (``reason`` -> ``FailoverReason``,
    hint flags -> bool, ``message`` capped at 500) or ``None``. Privacy: inputs may be unredacted.

    A callback returns ``None`` to decline, or a dict with a required ``"reason"`` (a
    :class:`agent.error_classifier.FailoverReason` member or its string name) plus optional recovery-hint
    overrides. Dispatch is run-all-then-pick-first: ``invoke_hook`` runs every registered callback with
    failures isolated, then the first result carrying a valid reason wins in registration order — mirroring
    :func:`get_pre_tool_call_block_message`, invalid or irrelevant returns are silently ignored so a
    misbehaving plugin degrades to a no-op. When more than one callback returns a valid classification, the
    losing results are skipped with a runtime warning (the #64714 skipped-transform rule) so conflicting
    provider plugins are visible in logs instead of silently shadowed.
    """
    from agent.error_classifier import FailoverReason
    hook_results = invoke_hook(
        "transform_api_error_classification", provider=provider, model=model,
        status_code=status_code, error_type=error_type, error_code=error_code,
        error_message=error_message, error_body=error_body if isinstance(error_body, dict) else {},
        error=error, approx_tokens=approx_tokens, context_length=context_length,
        num_messages=num_messages,
    )

    def _reason(result: Any) -> Any:
        reason = result.get("reason") if isinstance(result, dict) else None
        if isinstance(reason, str):
            with suppress(ValueError):
                return FailoverReason(reason.strip().lower())
            return None
        return reason if isinstance(reason, FailoverReason) else None

    valid = [(result, reason) for result in hook_results if (reason := _reason(result)) is not None]
    if not valid:
        return None
    result, reason = valid[0]
    winner: dict[str, Any] = {"reason": reason}
    for key in ("retryable", "should_compress", "should_rotate_credential", "should_fallback"):
        if key in result:
            winner[key] = bool(result[key])
    message = result.get("message")
    if isinstance(message, str) and message.strip():
        winner["message"] = message.strip()[:500]
    if isinstance(result.get("error_context"), dict):
        winner["error_context"] = result["error_context"]
    if len(valid) > 1:
        logger.warning("transform_api_error_classification: skipped %d valid classification(s) after the "
                       "first result in registration order won (run-all-then-pick-first)", len(valid) - 1)
    return winner


def _ensure_plugins_discovered(force: bool = False) -> PluginManager:
    """Return the global manager after idempotent (or ``force``d) discovery."""
    manager = get_plugin_manager()
    manager.discover_and_load(force=force)
    return manager


def get_plugin_context_engine():
    """Return the plugin-registered context engine, or None."""
    return _ensure_plugins_discovered()._context_engine


def get_plugin_command_handler(name: str) -> Optional[Callable]:
    """Return the handler for a plugin-registered slash command, or ``None``."""
    entry = _ensure_plugins_discovered()._plugin_commands.get(name)
    return entry["handler"] if entry else None


def registered_plugin_command(name: str) -> Optional[str]:
    """The registered plugin command typed as *name* (a handler answers it), else None: the exact
    spelling, then the case-insensitive and ``_``/``-`` match (:func:`registered_command_key`), then
    Telegram's ``_`` -> ``-`` respelling. Exact-first keeps plugins ``my_tool`` and ``my-tool`` apart."""
    candidates = (name, registered_command_key(get_plugin_commands(), name), name.replace("_", "-"))
    return next((key for key in dict.fromkeys(candidates) if key and get_plugin_command_handler(key)), None)


def get_plugin_commands() -> dict[str, dict]:
    """Plugin commands dict (name -> {handler, description, plugin}) after idempotent discovery."""
    return _ensure_plugins_discovered()._plugin_commands


def plugin_command_runs_mid_turn(registered: str | None) -> bool:
    """True when the plugin command registered as *registered* (a name the dispatch resolver returned:
    :func:`registered_plugin_command`, :func:`registered_command_key`; never a typed spelling) has
    ``busy_policy="dispatch"``: the classic CLI and messaging run it while the turn runs."""
    entry = get_plugin_commands().get(registered) if registered else None
    return isinstance(entry, dict) and entry.get("busy_policy") == "dispatch"


def get_plugin_auxiliary_tasks() -> list[dict[str, Any]]:
    """Plugin auxiliary-task registration dicts sorted by ``key`` (after idempotent discovery)."""
    manager = _ensure_plugins_discovered()
    return [manager._aux_tasks[k] for k in sorted(manager._aux_tasks)]


def get_plugin_toolset_default_platforms() -> dict[str, frozenset[str]]:
    """Plugin toolsets that default on only for some platforms: toolset -> the union of the
    ``default_platforms`` its tools were registered with. A toolset absent here defaults on everywhere,
    including one where any tool left ``default_platforms`` empty (that tool asked for every platform)."""
    manager = get_plugin_manager()
    from tools.registry import registry
    scoped: dict[str, set[str]] = {}
    everywhere: set[str] = set()
    for tool_name in list(manager._plugin_tool_names):
        if (entry := registry.get_entry(tool_name)) is None:
            continue
        if platforms := entry.default_platforms:
            scoped.setdefault(entry.toolset, set()).update(platforms)
        else:
            everywhere.add(entry.toolset)
    return {ts: frozenset(p) for ts, p in scoped.items() if ts not in everywhere}


def get_plugin_toolsets() -> list[tuple]:
    """Plugin toolsets as ``(key, label, description)`` tuples for the ``hermes tools`` TUI."""
    manager = get_plugin_manager()
    if not manager._plugin_tool_names:
        return []
    try:
        from tools.registry import registry
    except Exception:
        return []
    from tools.toolsets import TOOLSETS
    # Group plugin tool names by their toolset, then map each toolset back to the plugin that
    # registered it (first owner wins) for the description.
    toolset_tools: dict[str, list[str]] = {}
    for tool_name in list(manager._plugin_tool_names):
        entry = registry.get_entry(tool_name)
        # A toolset that tools/toolsets.py declares stays a core toolset when a plugin adds a tool to it,
        # the rule tools.toolsets._get_plugin_toolset_names applies. Counted as a plugin toolset it would
        # be turned on for every platform (tools_config._enabled_plugin_toolsets).
        if entry and entry.toolset not in TOOLSETS:
            toolset_tools.setdefault(entry.toolset, []).append(entry.name)
    toolset_plugin: dict[str, LoadedPlugin] = {}
    for loaded in list(manager._plugins.values()):
        for tool_name in loaded.tools_registered:
            entry = registry.get_entry(tool_name)
            if entry and entry.toolset in toolset_tools:
                toolset_plugin.setdefault(entry.toolset, loaded)
    result = []
    for ts_key in sorted(toolset_tools):
        plugin = toolset_plugin.get(ts_key)
        desc = (plugin.manifest.description if plugin else "") or ", ".join(sorted(toolset_tools[ts_key]))
        result.append((ts_key, f"🔌 {ts_key.replace('_', ' ').title()}", desc))
    return result
