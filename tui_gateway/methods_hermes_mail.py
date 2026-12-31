"""JSON-RPC handlers for native Hermes Mail UI across TUI and Desktop."""

from __future__ import annotations

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method


def _run_control(rid, action):
    from tools.hermes_mail_native import (
        HermesMailApiError,
        HermesMailAuthError,
        HermesMailUnavailableError,
        hermes_mail_control,
    )

    try:
        res = hermes_mail_control(action)
    except HermesMailAuthError as exc:
        return _ok(
            rid,
            {
                "available": False,
                "error_code": "needs_nous_auth",
                "error_message": str(exc),
            },
        )
    except HermesMailApiError as exc:
        available = exc.code != "not_enabled"
        return _ok(
            rid,
            {
                "available": available,
                "error_code": exc.code,
                "error_message": str(exc),
            },
        )
    except HermesMailUnavailableError as exc:
        return _ok(
            rid,
            {
                "available": True,
                "error_code": "unavailable",
                "error_message": str(exc),
            },
        )

    return _ok(
        rid,
        {
            "available": True,
            "view": res.view,
            "links": res.links,
            "expires_at": res.expires_at,
            "sync_state": res.sync_state,
        },
    )


@method("hermes_mail.status")
def _handle_hermes_mail_status(rid, params):
    return _run_control(rid, {"kind": "status"})


@method("hermes_mail.control")
def _handle_hermes_mail_control(rid, params):
    action = params.get("action") if isinstance(params, dict) else None
    if not isinstance(action, dict) or not isinstance(action.get("kind"), str) or not action["kind"].strip():
        return _err(rid, -32602, "action must be an object with a non-empty 'kind'")
    return _run_control(rid, action)


def register(server_mod):
    bind_module(globals(), server_mod, skip=("_",))
    server_mod._LONG_HANDLERS = server_mod._LONG_HANDLERS | _registry.names()
