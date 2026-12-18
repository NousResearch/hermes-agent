"""Kept apps RPC surface (``apps.*``): keep a generated HTML preview as a personal app in the
profile's home and reopen it with its saved entries (``hermes_cli/kept_apps.py``).
Bodies are rebound onto server.py's globals at install (method_ctx.bind_module)."""

from __future__ import annotations

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method

# JSON-RPC error codes: generic failure / id resolved to nothing / refused argument.
_E_APPS, _E_NO_APP, _E_APP_ARG = 5081, 5082, 5083


def _apps_method(name: str):
    """Register a profile-scoped ``apps.*`` RPC with one error mapping for the family."""
    def decorator(fn):
        @method(name)
        @_registry.profile_scoped
        def handler(rid, params: dict) -> dict:
            from hermes_cli import kept_apps
            # _ok/_err are server.py globals: bind_module rebinds this body onto them at install.
            try:
                return _ok(rid, fn(params, kept_apps))  # ty: ignore[unresolved-reference]
            except kept_apps.AppNotFound:
                return _err(rid, _E_NO_APP, "no such app")  # ty: ignore[unresolved-reference]
            except ValueError as e:
                return _err(rid, _E_APP_ARG, str(e))  # ty: ignore[unresolved-reference]
            except OSError as e:
                return _err(rid, _E_APPS, str(e))  # ty: ignore[unresolved-reference]
        return handler
    return decorator


@_apps_method("apps.list")
def _apps_list(params: dict, kept_apps) -> dict:
    return {"apps": kept_apps.list_apps()}


@_apps_method("apps.keep")
def _apps_keep(params: dict, kept_apps) -> dict:
    return {"app": kept_apps.keep_app(
        title=str(params.get("title") or ""), html=str(params.get("html") or ""),
        upkeep=str(params.get("upkeep") or ""), network=bool(params.get("network")),
        source=params.get("source"))}


@_apps_method("apps.get")
def _apps_get(params: dict, kept_apps) -> dict:
    return kept_apps.get_app(str(params.get("id") or ""))


@_apps_method("apps.data.set")
def _apps_set_data(params: dict, kept_apps) -> dict:
    kept_apps.write_data(str(params.get("id") or ""), dict(params.get("entries") or {}))
    return {"ok": True}


@_apps_method("apps.remove")
def _apps_remove(params: dict, kept_apps) -> dict:
    kept_apps.remove_app(str(params.get("id") or ""))
    return {"ok": True}


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
