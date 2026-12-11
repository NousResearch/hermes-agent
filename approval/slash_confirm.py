"""Slash-command confirmation: the gateway-side prompt primitive, plus the one parser of a typed
answer and the one reader / writer of the ``approvals.<key>`` opt-outs every surface shares.

Slash commands with an expensive side effect (``/reload mcp``, which invalidates the provider
prompt cache; the destructive session commands) route through here. Button-UI adapters render
Approve Once / Always Approve / Cancel and call ``resolve()``; text-only adapters get a prompt and
the gateway intercepts ``/approve``, ``/always``, ``/cancel``. State is module-level (like
``approval.gate``) so adapters can resolve without a ``GatewayRunner`` backreference. The CLI has its
own synchronous modal (``_gated_confirm`` in ``hermes_cli/cli_modal_mixin.py``) over the same
:data:`CONFIRM_ALIASES`, :func:`gate_on` and :func:`persist_opt_out`; ``reload.mcp`` on both RPC
transports decides consent with :func:`mcp_reload_refusal` / :func:`mcp_reload_opt_out`.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Awaitable, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# session_key -> {"confirm_id", "command", "handler", "created_at", "authority"}
_pending: dict[str, dict[str, Any]] = {}
_lock = threading.RLock()

# Older pending confirms are discarded when the session's next message arrives (buttons live
# as long as the adapter keeps callback_data).
DEFAULT_TIMEOUT_SECONDS = 300


def register(session_key: str, confirm_id: str, command: str,
             handler: Callable[[str], Awaitable[Optional[str]]], authority: Optional[dict] = None) -> None:
    """Register a pending confirm, superseding any prior one for the session. *authority* says who
    may answer it (``gateway.approval_actor.slash_confirm_refusal``); default: the current turn's."""
    if authority is None:
        from approval.context import prompt_authority
        authority = prompt_authority()
    with _lock:
        _pending[session_key] = {"confirm_id": confirm_id, "command": command,
                                 "handler": handler, "created_at": time.time(), "authority": authority}


def get_pending(session_key: str) -> Optional[dict[str, Any]]:
    """Return a copy of the pending confirm dict for a session, or None."""
    with _lock:
        entry = _pending.get(session_key)
        return dict(entry) if entry else None


def clear(
    session_key: str,
    *,
    confirm_id: Optional[str] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Drop the pending confirm for ``session_key`` without running it.

    When *confirm_id* is given, only pop if the current pending entry matches it.
    Returns True iff a live (non-stale) confirmation was dropped.
    """
    with _lock:
        entry = _pending.get(session_key)
        if not entry or (confirm_id is not None and entry.get("confirm_id") != confirm_id):
            return False
        _pending.pop(session_key, None)
        return not _is_stale(entry, timeout)


def _is_stale(entry: dict[str, Any], timeout: float) -> bool:
    return time.time() - float(entry.get("created_at", 0) or 0) > timeout


def clear_if_stale(session_key: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> bool:
    """Drop the pending confirm if older than ``timeout`` seconds; True if dropped."""
    with _lock:
        entry = _pending.get(session_key)
        stale = bool(entry and _is_stale(entry, timeout))
        if stale:
            _pending.pop(session_key, None)
        return stale


async def resolve(session_key: str, confirm_id: str, choice: str,
                  timeout: float = DEFAULT_TIMEOUT_SECONDS) -> Optional[str]:
    """Run the pending handler with ``choice`` ("once" / "always" / "cancel").

    Returns the handler's output string, or None if the confirm was stale, already resolved,
    or the confirm_id doesn't match (superseded prompt).
    """
    with _lock:
        entry = _pending.get(session_key)
        if not entry or entry.get("confirm_id") != confirm_id:
            return None
        # Pop before running so duplicate callbacks (button double-click) cannot run it twice.
        _pending.pop(session_key, None)
        if _is_stale(entry, timeout):
            return None
        handler = entry.get("handler")
        command = entry.get("command", "?")

    if not handler:
        return None
    try:
        result = await handler(choice)
    except Exception as exc:
        logger.error("Slash-confirm handler for /%s raised: %s", command, exc, exc_info=True)
        return f"❌ Error handling confirmation: {exc}"
    return result if isinstance(result, str) else None


# Typed answers a confirmation accepts, mapped onto the choices ``resolve`` takes. ``now`` is the
# ``/reload mcp now`` answer; the digits are the CLI modal's row numbers.
CONFIRM_ALIASES = {
    "1": "once", "once": "once", "approve": "once", "yes": "once", "y": "once", "ok": "once", "now": "once",
    "2": "always", "always": "always", "remember": "always",
    "3": "cancel", "cancel": "cancel", "nevermind": "cancel", "no": "cancel", "n": "cancel"}


def typed_choice(raw: Any) -> Optional[str]:
    """``once`` / ``always`` / ``cancel`` for a typed answer; None when it is none of :data:`CONFIRM_ALIASES`."""
    return CONFIRM_ALIASES.get(raw.strip().lower()) if isinstance(raw, str) else None


def gate_on(config: Any, key: str) -> bool:
    """``approvals.<key>`` of an already-loaded *config* (default on); an unreadable one keeps the prompt."""
    approvals = config.get("approvals") if isinstance(config, dict) else None
    return bool(approvals.get(key, True)) if isinstance(approvals, dict) else True


def persist_opt_out(key: str) -> bool:
    """Write ``approvals.<key>: false`` to the active profile's config.yaml; True only when it landed."""
    from cli import save_config_value  # health: allow PLC0415 -- cli.py is the whole interactive CLI; only an opt-out write needs it

    try:
        if save_config_value(f"approvals.{key}", False):
            return True
        logger.warning("Could not persist approvals.%s=false; config.yaml is not writable", key)
    except Exception as exc:
        logger.warning("Failed to persist approvals.%s=false: %s", key, exc, exc_info=True)
    return False


MCP_RELOAD_GATE = "mcp_reload_confirm"
MCP_RELOAD_CONFIRM_MESSAGE = (
    "⚠️  /reload mcp invalidates the prompt cache (next message re-sends full input tokens). "
    "Reply `/reload mcp now` to proceed, or `/reload mcp always` to proceed and silence this prompt permanently.")


def _mcp_reload_choice(params: dict) -> Optional[str]:
    """A ``reload.mcp`` call's consent: its ``always`` / ``confirm`` flags, else the word typed after
    ``/reload mcp`` (``answer``)."""
    if params.get("always") is True:
        return "always"
    return "once" if params.get("confirm") is True else typed_choice(params.get("answer"))


def mcp_reload_refusal(params: dict) -> Optional[dict]:
    """The ``confirm_required`` result for a ``reload.mcp`` call that has no consent while
    ``approvals.mcp_reload_confirm`` is on; None to go ahead. Reads the active profile's config, so the
    caller binds the session's profile scope first."""
    if _mcp_reload_choice(params) in ("once", "always"):
        return None
    from hermes_cli.config import load_config  # health: allow PLC0415 -- the config loader is heavy; only reload.mcp reads it

    try:
        config = load_config()
    except Exception:
        logger.warning("Could not read approvals.%s; asking before the reload", MCP_RELOAD_GATE, exc_info=True)
        config = None
    if not gate_on(config, MCP_RELOAD_GATE):
        return None
    return {"status": "confirm_required", "message": MCP_RELOAD_CONFIRM_MESSAGE}


def mcp_reload_opt_out(params: dict) -> bool:
    """After a reload the call consented to with ``always``: persist ``approvals.mcp_reload_confirm: false``
    in the active profile (caller-bound scope). True when the opt-out landed."""
    return _mcp_reload_choice(params) == "always" and persist_opt_out(MCP_RELOAD_GATE)
