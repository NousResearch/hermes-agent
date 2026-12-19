"""Pet behavior preference handlers (``pet.click_action`` / ``pet.terminal``).

Split out of ``methods_session`` for the file-line ratchet: the pet sprite/gallery
handlers there stay put, while these two preference writes live here. Bodies are
rebound onto server.py's globals (``method_ctx.bind_module``) and reference them
bare — ``_ok`` / ``_err`` included. Both are profile-scoped so an app-global
remote desktop writes the focused agent's scope (the shared root config unless
that profile pins its own ``display.pet`` key).
"""

from __future__ import annotations

import logging

from .method_ctx import HandlerRegistry, bind_module

logger = logging.getLogger(__name__)
_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


@method("pet.click_action")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Persist ``display.pet.click_action`` (``app`` opens the app window, ``hud`` the mini HUD)."""
    from hermes_cli.pets import set_pet_click_action
    action, err = set_pet_click_action(str(params.get("action") or ""))
    return _err(rid, 4004, err) if err else _ok(rid, {"ok": True, "action": action})  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


@method("pet.terminal")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Persist ``display.pet.terminal`` — whether the CLI and TUI render the pet."""
    from hermes_cli.pets import set_pet_terminal
    value = params.get("enabled")
    enabled, err = set_pet_terminal(value if isinstance(value, (bool, str)) else str(value))
    return _err(rid, 4004, err) if err else _ok(rid, {"ok": True, "enabled": enabled})  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


def register(server) -> None:
    """Publish this module's handlers onto ``server`` (rebound to its globals)."""
    bind_module(globals(), server, skip=("_",))
