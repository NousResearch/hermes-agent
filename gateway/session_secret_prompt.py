"""The masked skill-secret prompt for a local viewer's turn.

Main's classic CLI registered ``set_secret_capture_callback`` in process: a skill whose
``required_environment_variables`` are missing opened the masked "Skill Setup Required" panel and the
value was saved to the profile ``.env`` (``save_env_value_secure``) without ever reaching the model.
On the session authority the skill runs in the gateway, where a gateway surface only got the
"secret entry is not available" hint. For a local viewer's turn the owner now sends main's ``secret``
server→client request (``tui_gateway/contracts/server_requests.py``: ``SecretRequestParams`` →
``ValueResult``) to the attached viewers, saves a non-empty answer in this profile's ``.env`` here,
and returns main's callback result. The value travels only in the viewer's response frame.

The same masked request with ``delivery="portal_intake"`` is a local viewer's Portal secret intake
surface (``gateway/session_portal_secret_intake.py``): the answer is posted straight to Portal's
write-only intake for the team's Secrets Plane, nothing is written to the local ``.env``, and only
``stored`` plus the stored version come back.
"""
from __future__ import annotations

import contextlib
import logging

logger = logging.getLogger(__name__)

SECRET_TIMEOUT_S = 120  # main's CLI secret panel deadline (hermes_cli/callbacks.py)


def _skipped(var_name, reason, message):
    return {"success": True, "reason": reason, "stored_as": var_name, "validated": False,
            "skipped": True, "message": message}


def _ask_secret(authority, session_id, agent, params, timeout) -> str:
    """The viewer's masked answer, or "" (skipped, interrupted, timed out, session gone)."""
    from gateway.session_server_requests import ask_viewer
    live = authority.sessions.get(session_id)
    if live is None:
        return ""
    return ask_viewer(live.event_stream, session_id, "secret", params, timeout=timeout,
                      cancelled=lambda: bool(getattr(agent, "_interrupt_requested", False)))


@contextlib.contextmanager
def secret_prompt_scope(turn, agent):
    """Bind this turn's secret-capture callback (a ContextVar, so parallel tool workers inherit it)."""
    from gateway.run_turn_progress import local_viewer_turn
    if not local_viewer_turn(turn):
        yield
        return
    from tools.skills_tool import bind_turn_secret_capture
    authority, session_id, _generation = turn._approval_owner

    def callback(var_name, prompt, metadata=None):
        params = {"env_var": var_name, "prompt": prompt, **({"metadata": metadata} if metadata else {})}
        value = _ask_secret(authority, session_id, agent, params, SECRET_TIMEOUT_S)
        if not value:
            return _skipped(var_name, "cancelled", "Secret setup was skipped.")
        from hermes_cli.config import save_env_value_secure
        return {**save_env_value_secure(var_name, value), "skipped": False,
                "message": "Secret stored securely. The secret value was not exposed to the model."}

    with bind_turn_secret_capture(callback):
        yield


# How the viewer's wait ended (``ask_viewer_outcome``) -> the intake outcome when no value came back.
_UNANSWERED = {
    "timeout": {"status": "timed_out"},
    "no_viewer": {"status": "no_viewer", "error": "not_sent"},
    "declined": {"status": "no_viewer", "error": "not_shown"},
}


def portal_intake_surface(turn, agent, track):
    """A local viewer's Portal intake surface: the masked ``secret`` request in ``portal_intake`` mode,
    its answer posted to Portal (never to the local ``.env``).

    ``track(waiter)`` registers the wait with the turn's intake scope (False once it has ended); the
    scope's end cancels it. The prompt is withdrawn, and an answer already received is dropped unsent,
    as soon as the wait is cancelled, ``/stop`` lands, or the tool call's own deadline expired (the
    executor raises the worker thread's interrupt bit) — even while the turn itself keeps running."""
    from gateway.session_portal_secret_intake import INTAKE_TIMEOUT_S, IntakeSurface, IntakeWaiter
    from gateway.session_server_requests import ask_viewer_outcome
    from tools.context import is_interrupted
    authority, session_id, _generation = turn._approval_owner

    def deliver(request) -> dict:
        waiter = IntakeWaiter()
        if not track(waiter):
            return {"status": "cancelled", "error": "not_sent"}
        stopped = lambda: bool(getattr(agent, "_interrupt_requested", False))
        abandoned = lambda: stopped() or waiter.settled or is_interrupted()
        prompt = request.purpose or f"Enter {request.env_name or 'the secret'}"
        if request.hint:
            prompt = f"{prompt}\n{request.hint}"
        params = {"env_var": request.env_name, "prompt": prompt, "delivery": "portal_intake",
                  "target_label": f"Portal Secrets Plane ({request.portal_host})"}
        live = authority.sessions.get(session_id)
        value, ended = ("", "no_viewer") if live is None else ask_viewer_outcome(
            live.event_stream, session_id, "secret", params, timeout=INTAKE_TIMEOUT_S, cancelled=abandoned)
        try:
            if abandoned():
                # /stop, the turn's end, or this call's deadline: an answer that raced it is never sent.
                return {"status": "cancelled"} if stopped() else {"status": "cancelled", "error": "withdrawn"}
            if value:
                return request.submit(value)
            return dict(_UNANSWERED.get(ended, {"status": "skipped"}))  # answered with nothing: a skip
        finally:
            value = ""
            waiter.close()

    return IntakeSurface(name="local", portal_surface="browser", deliver=deliver)
