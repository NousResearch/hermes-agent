"""``preview.servers.*``: the Preview's dev-server controls (``tools/preview_servers``).

Profile-scoped: approvals live in the profile's Hermes home, each profile lists, restarts and stops
only the servers it started, and the servers get that profile's terminal environment. Bodies are rebound onto server.py's globals (method_ctx.bind_module).
"""

from __future__ import annotations

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method

# Generic failure / bad folder or id.
_E_PREVIEW_SERVERS, _E_PREVIEW_SERVERS_ARG = 5130, 5131


def _approval_shape(needed) -> dict:
    recipe = needed.recipe
    return {"approval_required": True, "recipe": {"id": recipe.id, "command": recipe.command, "cwd": recipe.cwd,
                                                  "source": recipe.source, "approved": False}}


def _preview_servers_call(rid, work):
    try:
        return _ok(rid, work())  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    except ValueError as exc:
        return _err(rid, _E_PREVIEW_SERVERS_ARG, str(exc))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    except (OSError, RuntimeError) as exc:  # git/spawn failures, no free port
        return _err(rid, _E_PREVIEW_SERVERS, str(exc))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@method("preview.servers.list")
@_registry.profile_scoped
def _(rid, params: dict) -> dict:
    from tools.preview_servers import snapshot
    return _preview_servers_call(rid, lambda: snapshot(str(params.get("cwd") or "")))


@method("preview.servers.start")
@_registry.profile_scoped
def _(rid, params: dict) -> dict:
    from tools.preview_servers import start_server
    from tools.preview_servers.servers import ApprovalRequired

    def start() -> dict:
        try:
            return {"server": start_server(str(params.get("cwd") or ""), str(params.get("recipe_id") or ""),
                                           approve=params.get("approve") is True)}
        except ApprovalRequired as needed:
            return _approval_shape(needed)
    return _preview_servers_call(rid, start)


@method("preview.servers.restart")
@_registry.profile_scoped
def _(rid, params: dict) -> dict:
    from tools.preview_servers import restart_server
    from tools.preview_servers.servers import ApprovalRequired

    def restart() -> dict:
        try:
            return {"server": restart_server(str(params.get("cwd") or ""), str(params.get("server_id") or ""),
                                             approve=params.get("approve") is True)}
        except ApprovalRequired as needed:
            return _approval_shape(needed)
    return _preview_servers_call(rid, restart)


@method("preview.servers.stop")
@_registry.profile_scoped
def _(rid, params: dict) -> dict:
    from tools.preview_servers import stop_servers
    return _preview_servers_call(
        rid, lambda: {"stopped": stop_servers(str(params.get("cwd") or ""), params.get("server_id") or None)})


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
