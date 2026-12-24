"""``AIAgent.run_conversation`` / ``chat`` façade.

Turn admission around ``conversation_loop.run_conversation``: durable cross-process session turn lease +
refresher thread and liveness watchdog (``agent.turn_facade_lease``), relay/accounting/portal scopes, and
balanced start/finish marks. Extracted from ``run_agent.py``; every method resolves through ``AIAgent``'s
MRO unchanged.
"""
import logging
import uuid
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from typing import Any, Generator, Iterator, List, Optional

from agent.activity_tracking import reset_local_activity_labels
from agent.interrupt_control import unbind_execution_thread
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


def _close_turn(agent: Any, lease: Any, *, admitted: bool) -> None:
    """Clear the turn's activity labels and clock, then release its lease, on every exit (including interrupted
    early returns that skip finalize_turn). The durable clear is by session id: it runs only for an admitted turn,
    and while the lease still keeps a successor from stamping the same row."""
    try:
        if lease is not None:
            lease.stop_refresher()
            lease.join_threads()
            lease.clear_interrupt()  # refresher interrupt between stop and join; AFTER join
    finally:
        # All-exit cleanup: the projected trusted admission capture never outlives
        # the turn it was bound to. ``finalize_turn`` consumes its own copy during the loop;
        # this covers EVERY other exit (preflight-timeout early return, interrupt exit,
        # exception), and the clear sits in its OWN finally so it still runs when the lease
        # teardown itself raises (the cleanup-failure path) — a later unbound or reused
        # finalization on this agent can never re-emit a previous admission's record, and the
        # final event additionally requires the active admission scope witness
        # (``bound_admission_source``), so a stale projection is never proof. The next
        # execution re-arms through ``arm_surface_turn`` unconditionally, so a retry rebinds
        # the same durable record when the authority rebinds.
        agent._admission_source = None
        with suppress(Exception):
            unbind_execution_thread(agent)
        try:
            with suppress(Exception):
                if admitted:
                    agent._reset_activity_labels_after_turn()
                else:
                    reset_local_activity_labels(agent)
        finally:
            if lease is not None:
                lease.release()


class TurnFacadeMixin:
    """run_conversation()/chat() (see module docstring)."""

    _adopted_turn: list[dict] | None = None
    _turn_origin: str | None = None  # Review forks set this before starting their turn.

    def run_conversation(
        self, user_message: Any, system_message: str | None=None,
        conversation_history: list[dict[str, Any]] | None=None, task_id: str | None=None,
        stream_callback: Optional[callable]=None, persist_user_message: Optional[Any]=None,
        persist_user_timestamp: Optional[float]=None, persist_user_display_kind: Optional[str]=None,
        persist_user_display_metadata: Optional[dict[str, Any]]=None,
        persist_user_platform_id: Optional[str]=None,
        persist_user_message_uid: Optional[str]=None,
        turn_author: Optional[dict[str, Any]] = None,
        relay_metadata: Optional[dict[str, Any]] = None,
        title_user_message: Optional[str]=None,
        prelude: Optional[Generator]=None,
        *, hold_silence_reply: bool = False,
    ) -> dict[str, Any]:
        """Forwarder — see ``agent.conversation_loop.run_conversation``."""
        # All-exit cleanup: a pre-try refusal (the home-runs-here fence, the
        # review-startup fence) or a setup failure here happens BEFORE the main try below, so
        # its finally cannot cover it — a stale projected admission capture must never outlive
        # the turn it was bound to on ANY exit of this method. The clear is on the FAILURE
        # path only: the success path must not touch the projection the runner armed for this
        # very turn (``arm_surface_turn`` runs before ``run_conversation``). The next
        # execution re-arms through ``arm_surface_turn`` unconditionally, and the final event
        # reads through the active admission scope witness (``bound_admission_source``), so a
        # stale projection is never proof even if a cleanup path ever misses.
        try:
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

            from agent import relay_runtime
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
            from agent.relay_cwd import resolve_relay_scope_cwds
            from agent.review_idle_queue import QUEUE as _review_queue
            from agent.session_activity import start_turn_clock
            from agent.subagent_lifecycle import bind_subagent_parent
            from agent.interrupt_scope import track_in_interrupt_scope
            from agent.turn_facade_lease import admit_durable_turn_lease, carry_unadmitted_user_message
            from hermes_cli.observability.relay_shared_metrics import (
                finish_task_run, relay_turn_outcome, start_task_run,
            )
            from tools.connectors.data_use import bind_session_data_use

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
        except BaseException:
            # Failure-only clear: the pre-try exit leaves no stale projection behind.
            self._admission_source = None
            raise
        relay_lease = relay_turn = lease = None
        # Scope tokens start None: early returns leave the try before the set_*() calls and
        # the finally resets each one unconditionally.
        token = affinity_token = acct_token = None
        admitted = task_started = task_finished = False
        relay_outcome = "failed"

        try:
            # First statement of the try so the finally's note_turn_finished balances every exit.
            _review_queue.note_turn_started()
            admission = admit_durable_turn_lease(
                self, session_id=session_id, relay_turn_id=relay_turn_id, task_context=task_context,
                conversation_history=conversation_history,
            )
            if admission.early_result is not None:
                carry_unadmitted_user_message(
                    admission.early_result, None if admission.input_already_stored else user_message, persist_user_message,
                    timestamp=persist_user_timestamp, display_kind=persist_user_display_kind,
                    display_metadata=persist_user_display_metadata, platform_id=persist_user_platform_id,
                )
                relay_outcome = (
                    "cancelled" if admission.early_result.get("interrupted") else "timed_out"
                )
                return admission.early_result
            admitted, lease = True, admission.lease
            conversation_history = admission.conversation_history

            relay_session_cwd, relay_turn_cwd = resolve_relay_scope_cwds(
                self,
                effective_task_id,
                task_context["session_id"],
                task_context["platform"],
            )
            relay_lease = relay_runtime.SESSION_COORDINATOR.acquire_conversation(
                profile_key=relay_runtime.current_profile_key(),
                session_id=task_context["session_id"], platform=task_context["platform"],
                parent_session_id=relay_parent_session_id,
                model=str(getattr(self, "model", None) or ""),
                session_cwd=relay_session_cwd,
                turn_cwd=relay_turn_cwd,
            )
            relay_turn_kwargs: dict[str, Any] = {
                "turn_id": relay_turn_id,
                "task_id": effective_task_id,
            }
            if relay_metadata:
                relay_turn_kwargs["metadata"] = relay_metadata
            relay_turn = relay_runtime.SESSION_COORDINATOR.begin_turn(
                relay_lease, **relay_turn_kwargs
            )
            # Minimal relay-runtime shims may lack the opt-out flag: default enabled.
            if getattr(relay_turn, "relay_enabled", True):
                start_task_run(
                    **task_context,
                    parent_session_id=getattr(self, "_parent_session_id", None) or "",
                    # A review fork shares the user's session and platform: name its work kind.
                    entrypoint=(
                        "background_review"
                        if isinstance(self, TurnFacadeMixin) and self._turn_origin == "background_review" else ""
                    ),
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
                        start_turn_clock(self)
                        lease.start()
                    result = run_conversation(
                        self, user_message, system_message, conversation_history, effective_task_id,
                        stream_callback, persist_user_message,
                        persist_user_timestamp=persist_user_timestamp,
                        persist_user_display_kind=persist_user_display_kind,
                        persist_user_display_metadata=persist_user_display_metadata,
                        persist_user_platform_id=persist_user_platform_id,
                        persist_user_message_uid=persist_user_message_uid,
                        turn_author=turn_author,
                        title_user_message=title_user_message,
                        prelude=prelude,
                        hold_silence_reply=hold_silence_reply,
                    )
                finally:
                    # Post-loop relay/task finalization must not receive a late refresh interrupt;
                    # the interrupt clear itself waits for the thread join in the outer finally.
                    if lease is not None:
                        lease.stop_refresher()
            relay_outcome = relay_turn_outcome(result)
            relay_runtime.SESSION_COORDINATOR.finish_logical_calls(relay_turn, outcome=relay_outcome)
            if task_started:
                task_finished = True
                finish_task_run(**task_context, result=result)
            return result
        except BaseException as exc:
            # Only a cancel or timeout overrides: a later failure keeps the outcome already classified.
            if (raised_outcome := relay_turn_outcome(error=exc)) != "failed":
                relay_outcome = raised_outcome
            if relay_turn is not None:
                relay_runtime.SESSION_COORDINATOR.finish_logical_calls(
                    relay_turn, outcome=relay_outcome
                )
            if task_started and not task_finished:
                task_finished = True
                finish_task_run(**task_context, error=exc)
            raise
        finally:
            try:
                if relay_turn is not None:
                    relay_runtime.SESSION_COORDINATOR.end_turn(relay_turn, outcome=relay_outcome)
            finally:
                try:
                    if relay_lease is not None:
                        relay_runtime.SESSION_COORDINATOR.release_conversation(relay_lease)
                finally:
                    _close_turn(self, lease, admitted=admitted)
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
