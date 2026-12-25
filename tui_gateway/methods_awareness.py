"""``awareness.status`` and ``awareness.watch.set``: the watched accounts, for a client's Connections page."""

from .method_ctx import HandlerRegistry, bind_module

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
    from tools.connectors.gateway.errors import ToolGatewayError
    from tui_gateway.contracts.awareness import AwarenessWatchSetParams
    from tui_gateway.contracts.connectors import ConnectorErrorReason

    try:
        request = AwarenessWatchSetParams.model_validate(params)
        account, changed = set_watching(request.account, request.on)
    except ValidationError:
        return _connector_rpc_error(rid, 4000, ConnectorErrorReason.invalid_params, "account and on are required.")
    except WatchRefused as exc:
        return _connector_rpc_error(rid, 4000, ConnectorErrorReason.invalid_params, str(exc))
    except ToolGatewayError as exc:  # a missing sign-in included
        return _connector_auth_error(rid, exc)
    return _ok(rid, {"key": account.key, "label": account.label, "watching": request.on, "changed": changed,
                     "warning": account.warning})


def register(server):
    bind_module(globals(), server, skip=("_",))
    server._LONG_HANDLERS = server._LONG_HANDLERS | _registry.names()
