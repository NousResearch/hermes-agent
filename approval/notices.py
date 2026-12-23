"""Gateway approval surfaces: the payload an approval card is built from, and the session-keyed
registry of plain-text notice callbacks that can post one.

The registry is the sibling of the approval-request registry in :mod:`approval.gate`: beside its
approval callback each surface publishes a ``cb(text: str) -> None`` that posts one plain line to
the session's chat. An approval prompt and a notice are different things: the first needs an
answer, the second is told. A surface with no chat text sender publishes none, and the gate only
logs that.
"""

from __future__ import annotations

import inspect
import threading

# session_key → callable(text): one registry per kind of surface, so a callback that must send
# does its own loop hop and a send failure never blocks the gate.
_gateway_notice_cbs: dict[str, object] = {}
_lock = threading.Lock()


def register_gateway_notice(session_key: str, cb) -> None:
    """Register ``cb(text: str) -> None`` for posting a plain notice to the session's chat.

    The sibling of :func:`register_gateway_notify`, registered by the same surfaces; like it, it is
    called from the agent thread, so a callback that must send does its own loop hop.
    """
    with _lock:
        _gateway_notice_cbs[session_key] = cb


def unregister_gateway_notice(session_key: str) -> None:
    """Withdraw the session's notice callback when the surface ends its turn."""
    with _lock:
        _gateway_notice_cbs.pop(session_key, None)


def register_gateway_surface(session_key: str, transport) -> None:
    """Register a gateway turn's approval callback and, when the surface has one, its notice callback."""
    from approval.gate import register_gateway_notify
    register_gateway_notify(session_key, transport)
    if callable(getattr(transport, "notice", None)):
        register_gateway_notice(session_key, transport.notice)


def unregister_gateway_surface(session_key: str, transport) -> None:
    """Withdraw both callbacks this surface registered for the session."""
    from approval.gate import unregister_gateway_notify
    unregister_gateway_notify(session_key)
    if callable(getattr(transport, "notice", None)):
        unregister_gateway_notice(session_key)


def _gateway_notice_cb(session_key: str):
    """The session's registered text-notice callback, or None when its surface published none."""
    with _lock:
        return _gateway_notice_cbs.get(session_key)


def _register_cli_notice(approval_callback, session_key: str) -> None:
    """Publish the classic CLI's own line printer as this session's notice surface, once.

    The CLI has no chat transport: it answers approvals through a bound method on the session's UI
    object, which prints the gate's notices through the same ``_cprint`` its prompt uses
    (``hermes_cli.cli_modal_mixin._gate_notice``). A callback that is not the CLI's (a test double,
    another surface) publishes nothing, so nothing is invented for it.
    """
    if not session_key or _gateway_notice_cb(session_key) is not None:
        return
    # A bound method is the CLI's own callback; a plain function or a test double owns no surface.
    if not inspect.ismethod(approval_callback):
        return
    printer = getattr(approval_callback.__self__, "_gate_notice", None)
    if callable(printer):
        register_gateway_notice(session_key, printer)


def _gateway_command_prompt(command: str, description: str, pattern_key: str, pattern_keys: list[str],
                            *, one_shot: bool, allow_permanent: bool, runs_on: str | None,
                            smart_denied: bool, why: str | None = None, boundary: dict | None = None,
                            effect: dict | None = None) -> dict:
    """Build display fields from already-redacted command and description."""
    # Smart DENY overrides are one-operation decisions, so the UI must not offer a
    # permanent or session scope.
    data = {
        "command": command, "pattern_key": pattern_key,
        "pattern_keys": pattern_keys, "description": description,
        "allow_permanent": allow_permanent,
        "allow_session": not one_shot,
        "why": why, "effect": effect,  # effect: what a connector call will do (tools/connectors/effects.py)
    }
    if runs_on:
        data["runs_on"] = runs_on
        if boundary:
            data["boundary"] = boundary
    if smart_denied:
        data["smart_denied"] = True
    return data
