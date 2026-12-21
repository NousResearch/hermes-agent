"""``awareness.*``: the Desktop's watch switch and Awareness panel. Both run the CLI's own code
(``hermes_cli.connectors_cmd.set_account_watch``, ``awareness.overview``) in the calling profile."""

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


@method("awareness.watch.set")
@_profile_scoped
def _(rid, params):
    from pydantic import ValidationError

    from hermes_cli.connectors_cmd import WatchRefused, set_account_watch
    from tui_gateway.contracts.awareness import AwarenessWatchSetParams, AwarenessWatchSetResult

    try:
        request = AwarenessWatchSetParams.model_validate(params)
    except ValidationError:
        return _err(rid, 4000, "account and on are required.")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    try:
        change = set_account_watch(request.account, request.on, exact=request.exact and not request.on)
    except WatchRefused as exc:
        return _err(rid, 4000 if exc.usage else 4090, str(exc))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    result = AwarenessWatchSetResult(key=change.account.key, label=change.account.label, watching=change.on,
                                     changed=change.changed, warning=change.warning, portal=change.portal)
    return _ok(rid, result.model_dump(mode="json"))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@method("awareness.status")
@_profile_scoped
def _(rid, _params):
    from dataclasses import asdict

    from awareness.overview import awareness_overview
    from tui_gateway.contracts.awareness import AwarenessStatusResult

    payload = AwarenessStatusResult.model_validate(asdict(awareness_overview())).model_dump(mode="json")
    return _ok(rid, payload)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


def register(server):
    bind_module(globals(), server, skip=("_",))
