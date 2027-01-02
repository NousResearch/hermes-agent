"""``awareness.status`` and ``awareness.watch.set``: the watched accounts, for a client's Connections page."""

from typing import TYPE_CHECKING, Any

from .method_ctx import HandlerRegistry, bind_module

if TYPE_CHECKING:  # server.py's globals, which bind_module gives these bodies
    def _ok(rid: Any, result: dict) -> dict: ...
    def _connector_rpc_error(rid: Any, code: int, reason: str, message: str) -> dict: ...
    def _connector_auth_error(rid: Any, exc: Exception) -> dict: ...

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


@method("awareness.status")
@_profile_scoped
def _(rid, params):
    from awareness.status import status

    return _ok(rid, status())


@method("awareness.watch.set")
@_profile_scoped
def _(rid, params):
    from pydantic import ValidationError

    from awareness.consent import WatchRefused, set_watching
    from tools.connectors.gateway.errors import GatewayAuthError, ToolGatewayError
    from tui_gateway.contracts.awareness import AwarenessWatchSetParams
    from tui_gateway.contracts.connectors import ConnectorErrorReason

    try:
        request = AwarenessWatchSetParams.model_validate(params)
        account, changed = set_watching(request.account, request.on)
    except ValidationError:
        return _connector_rpc_error(rid, 4000, ConnectorErrorReason.invalid_params, "account and on are required.")
    except WatchRefused as exc:
        return _connector_rpc_error(rid, 4000, ConnectorErrorReason.invalid_params, str(exc))
    except GatewayAuthError as exc:
        return _connector_auth_error(rid, exc)
    except ToolGatewayError:
        return _connector_rpc_error(rid, 5034, ConnectorErrorReason.accounts_unavailable,
                                    "Your connected accounts could not be read. Try again in a moment.")
    return _ok(rid, {"key": account.key, "label": account.label, "watching": request.on, "changed": changed,
                     "warning": account.warning})


def register(server):
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | _registry.names()
