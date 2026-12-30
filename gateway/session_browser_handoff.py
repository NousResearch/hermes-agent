"""Gateway prompt scope for ``browser_handoff`` across Desktop/Webapp and messaging adapters.

Mirrors ``gateway/session_vault_prompt.py`` and ``gateway/session_vault_code_card.py``:
- On Desktop/Webapp (``local_viewer_turn(turn)``): sends a ``browser.handoff`` server→client
  request so the UI renders the inline 3-state 'Computer — Action needed / Done' card, while
  blocking the agent thread until EITHER the user clicks "I'm done" in the takeover sheet
  (``POST /api/browser-handoff/{token}/done``) OR answers the card via ``browser.handoff`` RPC.
- On messaging platforms whose adapter implements ``send_browser_handoff_prompt`` (Telegram):
  posts the inline 'Computer — Action needed' card (with a native Telegram Mini App ``web_app``
  button when ``webapp.public_url`` is HTTPS + an inline "I'm done" callback button), holds the
  turn open inside ``human_wait_window`` with activity heartbeats, and updates the card in place
  to 'Computer · Done' the instant control returns.
"""
from __future__ import annotations

import contextlib
import logging
import threading
from typing import Any

from browser.handoff import HandoffSession, complete_handoff_with_snapshot
from tools.browser_handoff_tool import (
    HandoffPromptUnavailable,
    get_handoff_prompt_callback,
    set_handoff_prompt_callback,
)

logger = logging.getLogger(__name__)


def _handoff_card_adapter(turn: Any) -> Any:
    adapter = getattr(turn._ctx, "_status_adapter", None)
    return adapter if getattr(type(adapter), "send_browser_handoff_prompt", None) is not None else None


@contextlib.contextmanager
def browser_handoff_scope(turn: Any, agent: Any):
    """Install the surface-specific ``browser_handoff`` callback for the lifetime of one turn."""
    from gateway.run_turn_progress import local_viewer_turn

    if local_viewer_turn(turn):
        with _local_viewer_handoff_scope(turn, agent):
            yield
        return

    with _messaging_handoff_scope(turn, agent):
        yield


@contextlib.contextmanager
def _local_viewer_handoff_scope(turn: Any, agent: Any):
    """Desktop / Webapp turn: emits ``browser.handoff`` server request and waits for completion."""
    from approval.human_wait import activity_heartbeat, human_wait_window
    from gateway.session_server_requests import ask_viewer_result

    authority, session_id, _generation = turn._approval_owner
    ctx = turn._ctx
    open_sessions: list[HandoffSession] = []
    scope_lock = threading.Lock()
    scope_open = [True]

    def prompt(sess: HandoffSession, _raw_token: str, takeover_url: str, is_https: bool) -> str:
        with scope_lock:
            if not scope_open[0]:
                raise HandoffPromptUnavailable
            open_sessions.append(sess)

        live = authority.sessions.get(session_id)
        if live is None:
            raise HandoffPromptUnavailable

        summary = sess.public_summary()
        params = {
            "handoff_id": summary["handoff_id"],
            "site": summary["site"],
            "reason": summary["reason"],
            "mode": summary["mode"],
            "takeover_url": takeover_url,
            "is_https": is_https,
            "security_note": summary["security_note"],
            "timeout_s": summary["remaining_seconds"],
        }

        def _viewer_waiter() -> None:
            # Answering the Desktop/Webapp card with "done" completes the handoff immediately;
            # closing/cancelling cancels it. If the user clicks "I'm done" inside the takeover
            # sheet first, `cancelled` stops this waiter cleanly.
            res = ask_viewer_result(
                live.event_stream,
                session_id,
                "browser.handoff",
                params,
                timeout=max(30.0, float(summary["remaining_seconds"] or 600)),
                cancelled=lambda: not sess.is_active() or bool(getattr(agent, "_interrupt_requested", False)),
            )
            if not sess.is_active():
                return
            if res is None:
                # No viewer accepted or rendered the card (disconnected / -32601 / NOT_SHOWN):
                # fail fast instead of hanging the turn for up to timeout_s.
                sess.cancel(reason="surface_unavailable")
                return
            if isinstance(res, dict):
                val = str(res.get("value") or "").strip().lower()
                if val in ("done", "completed", "ok"):
                    complete_handoff_with_snapshot(sess, completed_by="desktop_card")
                else:
                    # Explicit cancel OR empty ValueResult (dismissed card) must release the lock
                    # immediately instead of hanging until timeout_s.
                    sess.cancel(reason="user_cancelled" if val in ("cancel", "cancelled") else "desktop_dismissed")

        from agent.memory_provider import spawn_context_thread

        spawn_context_thread(_viewer_waiter, name=f"handoff-viewer-{sess.handoff_id}", daemon=True).start()

        with human_wait_window(ctx.session_key or None):
            status = sess.wait(
                cancelled=lambda: bool(getattr(agent, "_interrupt_requested", False)),
                heartbeat=activity_heartbeat("waiting for browser handoff"),
            )
        if status == "cancelled" and sess.completed_by == "surface_unavailable":
            raise HandoffPromptUnavailable
        return status

    prev = get_handoff_prompt_callback()
    set_handoff_prompt_callback(prompt)
    try:
        yield
    finally:
        set_handoff_prompt_callback(prev)
        with scope_lock:
            scope_open[0] = False
            pending = list(open_sessions)
        for sess in pending:
            sess.cancel(reason="turn_ended")


@contextlib.contextmanager
def _messaging_handoff_scope(turn: Any, agent: Any):
    """Messaging turn (e.g. Telegram): posts inline 3-state card with Mini App / Done buttons."""
    ctx = turn._ctx
    adapter = _handoff_card_adapter(turn)
    user_id = str(getattr(getattr(ctx, "source", None), "user_id", "") or "")
    if adapter is None or not user_id:
        yield
        return

    from approval.human_wait import activity_heartbeat, human_wait_window
    from gateway.run import _approval_send_outcome
    from gateway.run_turn_runner_clarify_delivery import SEND_ACK_WINDOW

    open_sessions: list[HandoffSession] = []
    scope_lock = threading.Lock()
    scope_open = [True]

    def prompt(sess: HandoffSession, _raw_token: str, takeover_url: str, is_https: bool) -> str:
        live_adapter = _handoff_card_adapter(turn)
        with scope_lock:
            if not scope_open[0] or live_adapter is None:
                raise HandoffPromptUnavailable
            open_sessions.append(sess)

        summary = sess.public_summary()
        fut = turn._schedule(
            live_adapter.send_browser_handoff_prompt(
                ctx._status_chat_id,
                handoff_session=sess,
                takeover_url=takeover_url,
                is_https=is_https,
                user_id=user_id,
                timeout_s=float(summary["remaining_seconds"] or 600),
                metadata=ctx._status_thread_metadata,
            ),
            "Browser handoff card failed to schedule",
        )
        if _approval_send_outcome(fut, timeout=SEND_ACK_WINDOW) not in ("sent", "ambiguous"):
            sess.cancel(reason="delivery_failed")
            raise HandoffPromptUnavailable

        with human_wait_window(ctx.session_key or None):
            return sess.wait(
                cancelled=lambda: bool(getattr(agent, "_interrupt_requested", False)),
                heartbeat=activity_heartbeat("waiting for browser handoff"),
            )

    prev = get_handoff_prompt_callback()
    set_handoff_prompt_callback(prompt)
    try:
        yield
    finally:
        set_handoff_prompt_callback(prev)
        with scope_lock:
            scope_open[0] = False
            pending = list(open_sessions)
        for sess in pending:
            sess.cancel(reason="turn_ended")
