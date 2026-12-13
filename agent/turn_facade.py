"""``AIAgent.run_conversation`` / ``chat`` façade.

Turn admission around ``conversation_loop.run_conversation``: durable cross-process session turn lease +
refresher thread and liveness watchdog (``agent.turn_facade_lease``), relay/accounting/portal scopes, and
balanced start/finish marks. Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s
MRO unchanged.
"""
import logging
import os
import sys
import uuid
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Generator, Iterator, List, Optional

from agent.lazy_forward import forward as _forward
from terminal_backends.terminal_scope import bind_terminal_task

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")
_FORK_ORIGIN: ContextVar[str] = ContextVar("hermes_detached_fork_origin", default="")


def detached_fork_origin() -> str:
    return _FORK_ORIGIN.get()


@contextmanager
def bind_detached_fork_origin(origin: str) -> Iterator[None]:
    """Scope the fork label without replacing a worker's binding for the same fork."""
    if origin == detached_fork_origin():
        yield
        return
    token = _FORK_ORIGIN.set(origin)
    try:
        yield
    finally:
        _FORK_ORIGIN.reset(token)


def _shared_metrics_may_be_active() -> bool:
    """True when shared-metrics collection/send is enabled or a consumer module is loaded."""
    if "hermes_cli.observability.shared_metrics_harness" in sys.modules:
        return True
    rsm = sys.modules.get("hermes_cli.observability.relay_shared_metrics")
    if rsm is not None:
        try:
            return bool(rsm.enabled())
        except Exception:  # health: allow BLE001 -- fail-open to shared-metrics path on probe error
            return True
    if "hermes_cli.observability.shared_metrics_efficiency" in sys.modules:
        return True
    try:
        # Match relay_shared_metrics.enabled(): collection consent is profile-owned (raw user
        # config, not managed overlays).
        from hermes_cli.config import read_raw_config_readonly  # health: allow PLC0415 -- avoid top-level config import cycle
        cfg = read_raw_config_readonly()
    except Exception:  # health: allow BLE001 -- fail-open to shared-metrics path on config read error
        return True
    telemetry = cfg.get("telemetry") if isinstance(cfg, dict) else None
    shared = telemetry.get("shared_metrics") if isinstance(telemetry, dict) else None
    return isinstance(shared, dict) and (shared.get("enabled") is True or shared.get("send") is True)


def _default_relay_plugins_toml_paths() -> tuple[Path, ...]:
    """Standard user and system ``nemo-relay/plugins.toml`` locations probed by native Relay."""
    home = Path.home()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    xdg_path = Path(xdg) if xdg else None
    valid_xdg = xdg_path if (xdg_path is not None and xdg_path.is_absolute()) else None
    if os.name == "nt":
        paths: list[Path] = []
        if valid_xdg is not None:
            paths.append(valid_xdg / "nemo-relay" / "plugins.toml")
        for var in ("HOME", "USERPROFILE"):
            base = os.environ.get(var, "").strip()
            if base:
                paths.append(Path(base) / ".config" / "nemo-relay" / "plugins.toml")
        for var in ("APPDATA", "PROGRAMDATA"):
            base = os.environ.get(var, "").strip()
            if base:
                paths.append(Path(base) / "nemo-relay" / "plugins.toml")
        return tuple(paths)
    user_cfg = valid_xdg if valid_xdg is not None else home / ".config"
    if sys.platform == "darwin":
        return (
            home / "Library" / "Application Support" / "nemo-relay" / "plugins.toml",
            user_cfg / "nemo-relay" / "plugins.toml",
            Path("/Library/Application Support/nemo-relay/plugins.toml"),
            Path("/etc/nemo-relay/plugins.toml"),
        )
    return (user_cfg / "nemo-relay" / "plugins.toml", Path("/etc/nemo-relay/plugins.toml"))


def _relay_runtime_module_active() -> bool:
    """True when an already-imported ``agent.relay_runtime`` has patches, hosts, or initializers."""
    rr = sys.modules.get("agent.relay_runtime")
    if rr is None:
        return False
    coord = getattr(rr, "SESSION_COORDINATOR", None)
    if (
        coord is not getattr(rr, "_ORIG_SESSION_COORDINATOR", None)
        or getattr(rr, "_load_nemo_relay", None) is not getattr(rr, "_ORIG_LOAD_NEMO_RELAY", None)
        or any(callable(v) for v in getattr(coord, "__dict__", {}).values())
    ):
        return True
    return bool(getattr(getattr(rr, "HOST_REGISTRY", None), "_hosts", None)) or bool(
        getattr(coord, "_session_initializers", None)
    )


def _relay_session_segments_configured() -> bool:
    """True when ``gateway.telemetry.session_segments`` enables rotation (fail-open on config error)."""
    try:
        from hermes_cli.config import _load_config_ro  # health: allow PLC0415 -- avoid top-level config import cycle
        cfg = _load_config_ro()
    except Exception:  # health: allow BLE001 -- fail-open to Relay path on config read error
        return True
    gw = cfg.get("gateway") if isinstance(cfg, dict) else None
    tel = gw.get("telemetry") if isinstance(gw, dict) else None
    seg = tel.get("session_segments") if isinstance(tel, dict) else None
    return isinstance(seg, dict) and (bool(seg.get("on_compaction")) or bool(seg.get("max_turns")))


def _relay_may_be_active(shared_metrics_active: bool) -> bool:
    """True when any NeMo Relay plugin, subscriber, metric sink, or test hook could observe this turn."""
    if shared_metrics_active or "nemo_relay" in sys.modules or _relay_runtime_module_active():
        return True
    from hermes_cli.relay_plugin_cutover import (  # health: allow PLC0415 -- deferred cutover check
        RELAY_PLUGINS_CONFIG_ENV,
        configured_legacy_relay_env_vars,
    )
    if os.environ.get(RELAY_PLUGINS_CONFIG_ENV, "").strip() or configured_legacy_relay_env_vars(os.environ):
        return True
    if any(p.exists() for p in _default_relay_plugins_toml_paths()):
        return True
    return _relay_session_segments_configured()


def _load_turn_relay_and_metrics() -> tuple[Any, Any, Any]:
    """Lazily load ``agent.relay_runtime`` and shared-metrics task hooks only when active."""
    shared_metrics_active = _shared_metrics_may_be_active()
    relay_runtime: Any = None
    if _relay_may_be_active(shared_metrics_active):
        from agent import relay_runtime as _relay_runtime  # health: allow PLC0415 -- deferred when Relay is inactive
        relay_runtime = _relay_runtime
    if shared_metrics_active or "hermes_cli.observability.relay_shared_metrics" in sys.modules:
        from hermes_cli.observability.relay_shared_metrics import (  # health: allow PLC0415 -- deferred when shared metrics disabled
            finish_task_run,
            start_task_run,
        )
        return relay_runtime, start_task_run, finish_task_run
    return relay_runtime, None, None


def _admit_turn_lease_if_needed(
    agent: Any, *, session_id: str, relay_turn_id: str, task_context: dict[str, Any],
    conversation_history: Optional[list[dict[str, Any]]], user_message: Any, persist_user_message: Any,
    persist_user_timestamp: Optional[float], persist_user_display_kind: Optional[str],
    persist_user_display_metadata: Optional[dict[str, Any]], persist_user_platform_id: Optional[str],
) -> tuple[Any, Optional[list[dict[str, Any]]], Optional[dict[str, Any]], Optional[str]]:
    """Acquire a durable session turn lease only when a session_db exists (or lease module is loaded)."""
    if (getattr(agent, "_session_db", None) is None or not session_id) and "agent.turn_facade_lease" not in sys.modules:
        return None, conversation_history, None, None
    from agent.turn_facade_lease import (  # health: allow PLC0415 -- deferred when no session_db requires a turn lease
        admit_durable_turn_lease,
        carry_unadmitted_user_message,
    )
    admission = admit_durable_turn_lease(
        agent, session_id=session_id, relay_turn_id=relay_turn_id, task_context=task_context,
        conversation_history=conversation_history,
    )
    if admission.early_result is not None:
        carry_unadmitted_user_message(
            admission.early_result, user_message, persist_user_message,
            timestamp=persist_user_timestamp, display_kind=persist_user_display_kind,
            display_metadata=persist_user_display_metadata, platform_id=persist_user_platform_id,
        )
        outcome = "cancelled" if admission.early_result.get("interrupted") else "timed_out"
        return None, conversation_history, admission.early_result, outcome
    return admission.lease, admission.conversation_history, None, None


def _acquire_relay_turn_scope(
    agent: Any, relay_runtime: Any, *, effective_task_id: str, task_context: dict[str, Any],
    relay_parent_session_id: str, relay_turn_id: str, relay_metadata: Optional[dict[str, Any]],
) -> tuple[Any, Any]:
    """Acquire Relay conversation lease and begin turn scope when Relay is active."""
    if relay_runtime is None:
        return None, None
    from agent.relay_cwd import resolve_relay_scope_cwds  # health: allow PLC0415 -- deferred when Relay is inactive
    relay_session_cwd, relay_turn_cwd = resolve_relay_scope_cwds(
        agent, effective_task_id, task_context["session_id"], task_context["platform"],
    )
    relay_lease = relay_runtime.SESSION_COORDINATOR.acquire_conversation(
        profile_key=relay_runtime.current_profile_key(),
        session_id=task_context["session_id"], platform=task_context["platform"],
        parent_session_id=relay_parent_session_id,
        model=str(getattr(agent, "model", None) or ""),
        session_cwd=relay_session_cwd,
        turn_cwd=relay_turn_cwd,
    )
    relay_turn_kwargs: dict[str, Any] = {"turn_id": relay_turn_id, "task_id": effective_task_id}
    if relay_metadata:
        relay_turn_kwargs["metadata"] = relay_metadata
    relay_turn = relay_runtime.SESSION_COORDINATOR.begin_turn(relay_lease, **relay_turn_kwargs)
    return relay_lease, relay_turn


class TurnFacadeMixin:
    """run_conversation()/chat() (see module docstring)."""

    def run_conversation(
        self, user_message: Any, system_message: str | None=None,
        conversation_history: list[dict[str, Any]] | None=None, task_id: str | None=None,
        stream_callback: Optional[callable]=None, persist_user_message: Optional[Any]=None,
        persist_user_timestamp: Optional[float]=None, persist_user_display_kind: Optional[str]=None,
        persist_user_display_metadata: Optional[dict[str, Any]]=None,
        persist_user_platform_id: Optional[str]=None, moa_config: Optional[dict[str, Any]]=None,
        turn_author: Optional[dict[str, Any]] = None,
        relay_metadata: Optional[dict[str, Any]] = None,
        title_user_message: Optional[str]=None,
        prelude: Optional[Generator]=None,
    ) -> dict[str, Any]:
        """Forwarder — see ``agent.conversation_loop.run_conversation``."""
        # An agent built before a plugin began running its profile elsewhere (a cached gateway or
        # dashboard session agent) runs no further turn on this host: same refusal as ``__init__``.
        from hermes_cli.profiles_run_elsewhere import require_home_runs_here
        require_home_runs_here()
        # A review shares this session_id for cache parity: fence review startup or interrupt
        # an admitted request and await its exit before opening live-turn instrumentation.
        # Foreground priority is retained if the review does not acknowledge within the bounded deadline
        # (#84423).
        from agent.background_review import cancel_background_review_for_live_turn

        cancel_background_review_for_live_turn(self)

        from agent.agent_init_session import agent_interface
        from agent.aux_accounting import reset_accounting_context, set_accounting_context
        from agent.auxiliary_client import scoped_runtime_main
        from agent.conversation_loop import run_conversation
        from agent.message_metadata import data_use_requirement
        from agent.portal_tags import (
            reset_affinity_scope, reset_conversation_context, set_affinity_scope,
            set_conversation_context,
        )
        from agent.prompt_cache_scope import declared_conversation_scope_safe
        from agent.review_idle_queue import QUEUE as _review_queue
        from agent.subagent_parent_context import bind_subagent_parent
        from agent.interrupt_scope import track_in_interrupt_scope
        from tools.connectors.data_use import bind_session_data_use

        relay_runtime, start_task_run, finish_task_run = _load_turn_relay_and_metrics()

        effective_task_id = task_id or str(uuid.uuid4())
        session_id = str(getattr(self, "session_id", None) or "")
        task_context = {
            "session_id": session_id,
            "task_id": effective_task_id,
            "platform": getattr(self, "platform", None) or "",
        }
        relay_turn_id = f"{session_id or 'session'}:{effective_task_id}:{uuid.uuid4().hex[:8]}"
        self._relay_pending_turn_id = relay_turn_id
        relay_parent_session_id = (
            str(getattr(self, "_parent_session_id", None) or "")
            if task_context["platform"] == "subagent"
            else ""
        )
        relay_lease = relay_turn = lease = None
        # Scope tokens start None: early returns leave the try before the set_*() calls and
        # the finally resets each one unconditionally.
        token = affinity_token = acct_token = None
        task_started = task_finished = False
        relay_outcome = "failed"

        try:
            # First statement of the try so the finally's note_turn_finished balances every exit.
            _review_queue.note_turn_started()
            lease, conversation_history, early_result, early_outcome = _admit_turn_lease_if_needed(
                self, session_id=session_id, relay_turn_id=relay_turn_id, task_context=task_context,
                conversation_history=conversation_history, user_message=user_message,
                persist_user_message=persist_user_message, persist_user_timestamp=persist_user_timestamp,
                persist_user_display_kind=persist_user_display_kind,
                persist_user_display_metadata=persist_user_display_metadata,
                persist_user_platform_id=persist_user_platform_id,
            )
            if early_result is not None:
                relay_outcome = early_outcome or "timed_out"
                return early_result

            relay_lease, relay_turn = _acquire_relay_turn_scope(
                self, relay_runtime, effective_task_id=effective_task_id, task_context=task_context,
                relay_parent_session_id=relay_parent_session_id, relay_turn_id=relay_turn_id,
                relay_metadata=relay_metadata,
            )
            # Minimal relay-runtime shims may lack the opt-out flag: default enabled.
            if start_task_run is not None and (relay_turn is None or getattr(relay_turn, "relay_enabled", True)):
                start_task_run(
                    **task_context,
                    parent_session_id=getattr(self, "_parent_session_id", None) or "",
                )
                task_started = True
            # Ambient Nous Portal tagging: every LLM call in this turn (loop, compression,
            # vision, MoA, review forks) inherits `conversation=<root>`; host-declared
            # affinity scope falls back to it; accounting handles route aux usage to the session.
            token = set_conversation_context(self._conversation_root_id())
            affinity_token = set_affinity_scope(declared_conversation_scope_safe(self))
            # Publish the session accounting handles the same way so auxiliary calls record their token
            # usage into session_model_usage (task dimension) — the fix for aux spend being invisible in
            # analytics (issue #23270).
            acct_token = set_accounting_context(
                getattr(self, "_session_db", None), getattr(self, "session_id", None),
                persistence=agent_interface(self),
            )

            # Use the builder's turn label, not skill/memory write provenance. An ordinary turn
            # masks any inherited fork context, while a fork worker already owns its binding.
            with (bind_detached_fork_origin(getattr(self, "_turn_origin", None) or ""),
                  bind_subagent_parent(self), scoped_runtime_main({}), track_in_interrupt_scope(self),
                  bind_session_data_use(data_use_requirement(conversation_history)),
                  bind_terminal_task(effective_task_id)):
                try:
                    if lease is not None:
                        lease.start()
                    result = run_conversation(
                        self, user_message, system_message, conversation_history, effective_task_id,
                        stream_callback, persist_user_message,
                        persist_user_timestamp=persist_user_timestamp,
                        persist_user_display_kind=persist_user_display_kind,
                        persist_user_display_metadata=persist_user_display_metadata,
                        persist_user_platform_id=persist_user_platform_id, moa_config=moa_config,
                        turn_author=turn_author,
                        title_user_message=title_user_message,
                        prelude=prelude,
                    )
                finally:
                    # Post-loop relay/task finalization must not receive a late refresh interrupt;
                    # the interrupt clear itself waits for the thread join in the outer finally.
                    if lease is not None:
                        lease.stop_refresher()
            terminal = result if isinstance(result, dict) else {}
            relay_outcome = (
                "cancelled" if terminal.get("interrupted") is True
                else "failed" if terminal.get("failed") is True
                else "success"
            )
            if relay_turn is not None and relay_runtime is not None:
                relay_runtime.SESSION_COORDINATOR.finish_logical_calls(relay_turn, outcome=relay_outcome)
            if task_started and finish_task_run is not None:
                task_finished = True
                finish_task_run(**task_context, result=result)
            return result
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, InterruptedError)) or (
                type(exc).__name__ == "CancelledError"
            ):
                relay_outcome = "cancelled"
            elif isinstance(exc, TimeoutError):
                relay_outcome = "timed_out"
            if relay_turn is not None and relay_runtime is not None:
                relay_runtime.SESSION_COORDINATOR.finish_logical_calls(
                    relay_turn, outcome=relay_outcome
                )
            if task_started and not task_finished and finish_task_run is not None:
                task_finished = True
                finish_task_run(**task_context, error=exc)
            raise
        finally:
            try:
                if relay_turn is not None and relay_runtime is not None:
                    relay_runtime.SESSION_COORDINATOR.end_turn(relay_turn, outcome=relay_outcome)
            finally:
                try:
                    if relay_lease is not None and relay_runtime is not None:
                        relay_runtime.SESSION_COORDINATOR.release_conversation(relay_lease)
                finally:
                    if lease is not None:
                        lease.stop_refresher()
                        lease.join_threads()
                        lease.clear_interrupt()  # refresher interrupt between stop and join; AFTER join
                        lease.release()
                    # Always clear mid-turn labels on exit — including interrupted early returns
                    # that skip finalize_turn. Keep ts.
                    with suppress(Exception):
                        self._reset_activity_labels_after_turn()
                    if getattr(self, "_relay_pending_turn_id", None) == relay_turn_id:
                        self._relay_pending_turn_id = None
                    if acct_token is not None:
                        reset_accounting_context(acct_token)
                    if token is not None:
                        reset_conversation_context(token)
                    if affinity_token is not None:
                        reset_affinity_scope(affinity_token)
                    # Balance note_turn_started so the idle queue's live-turn count cannot leak.
                    with suppress(Exception):
                        _review_queue.note_turn_finished()

    def chat(self, message: str, stream_callback: Optional[callable] = None) -> str:
        """Final response string of one turn; ``stream_callback`` receives each text delta."""
        return self.run_conversation(message, stream_callback=stream_callback)["final_response"]

    _run_codex_app_server_turn = _forward("agent.codex_runtime", "run_codex_app_server_turn")
