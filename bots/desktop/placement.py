"""Where this profile's desktop lives: the gateway host or inside the configured terminal backend.

``bot_desktop.placement``:
  ``auto``      (default) follow the terminal backend when it is a sandbox that can host a stream
                (docker / ssh, or a plugin backend declaring ``supports_streams``); the
                gateway host when ``terminal.backend`` is local. A
                sandbox backend that CANNOT host one (modal, daytona, vercel) resolves to ``refused``:
                the user chose a sandbox for the agent's actions, so quietly running the screen, cua-driver
                and the browser on the host beside it would hand the agent a desktop outside that sandbox.
  ``terminal``  always the terminal backend; error when it cannot host one.
  ``gateway``   always the gateway host (the pre-#108914 behaviour for sandboxed users, now an explicit
                opt-in because it is the boundary-crossing shape).

``resolve()`` is pure config + backend-class reasoning: it never starts a sandbox. ``terminal_environment()``
does acquire the profile's terminal environment (creating the container if needed) because a screen cannot
exist before the sandbox does.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

GATEWAY = "gateway"
TERMINAL = "terminal"
REFUSED = "refused"
_STREAM_BACKENDS = ("docker", "ssh")


@dataclass(frozen=True)
class Placement:
    where: str            # GATEWAY | TERMINAL | REFUSED
    backend: str          # terminal.backend as configured
    reason: str = ""      # human sentence when REFUSED (or why TERMINAL was not possible)


def _setting() -> str:
    from hermes_cli.config import load_config_readonly
    cfg = load_config_readonly().get("bot_desktop") or {}
    value = str(cfg.get("placement") or "auto").strip().lower()
    return value if value in ("auto", TERMINAL, GATEWAY) else "auto"


def _terminal_backend() -> str:
    from tools.terminal_tool import _get_env_config
    return str(_get_env_config().get("env_type") or "local")


def _plugin_streams(backend: str) -> bool:
    from terminal_backends.config import _plugin_env_flag
    return _plugin_env_flag(backend, "supports_streams") is True


def _plugin_host_isolated() -> bool:
    # Under host isolation a plugin's environment object reaches Hermes as an opaque placeholder, so its
    # exec_prefix() is unreachable. (No bundled plugin backend declares supports_streams, so bundled
    # plugins, which stay in-process, are not a case here.)
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    return isolation_mode() == ISOLATION_HOST


def resolve() -> Placement:
    # Backend first (env only): a local terminal IS the gateway host whatever the setting says, and that is
    # the common case — it must not cost a config load (this runs on every browser / cua-driver spawn).
    backend = _terminal_backend()
    if backend == "local":
        return Placement(GATEWAY, backend, "terminal.backend is local, so the terminal IS the gateway host")
    setting = _setting()
    if setting == GATEWAY:
        return Placement(GATEWAY, backend)
    if backend in _STREAM_BACKENDS:
        return Placement(TERMINAL, backend)
    if _plugin_streams(backend):
        if not _plugin_host_isolated():
            return Placement(TERMINAL, backend)
        return Placement(REFUSED, backend, (
            f"terminal.backend is {backend}, a plugin that runs in the plugin host (plugins.isolation: host), "
            f"and the host cannot hand its sandbox's exec channel to Hermes, so the screen cannot follow it. "
            f"Set plugins.isolation: in_process, or bot_desktop.placement: gateway to run the desktop on the "
            f"gateway host."))
    reason = (f"terminal.backend is {backend}, which cannot host a screen yet, and running the desktop on the "
              f"gateway host would put the agent's screen, browser and computer_use outside the sandbox you chose "
              f"for it. Set bot_desktop.placement: gateway to allow that explicitly.")
    return Placement(REFUSED, backend, reason)


def terminal_environment(*, create: bool = True) -> Optional[Any]:
    """Acquire the environment hosting the profile's screen. A probe must never start it."""
    from agent import terminal_env_registry as registry
    backend = _terminal_backend()
    if backend not in registry.BUILTIN_BACKEND_NAMES:
        provider = registry.get_provider(backend)
        if provider is None or not provider.supports_streams or _plugin_host_isolated():
            return None
        select = getattr(provider, "screen_environment", None)
        if callable(select):
            from hermes_constants import hermes_home_key
            from terminal_backends.hosted_scope import hosted_scope
            if hosted_scope() is not None:
                # A profile-wide handle cannot stand in for the hosted agent's scoped environment.
                return None
            return select(profile_key=hermes_home_key(), create=create)
    from tools import terminal_tool as tt
    task_id = tt._resolve_container_task_id(None)
    backends = tt._planned_backends(None)
    with tt._env_lock:
        env = tt._lookup_active_env(task_id, None, backends)
    if env is not None or not create:
        return env
    # Acquire through the same planner the terminal tool uses so the container carries the same mounts,
    # limits and identity label; a trivial command warms it.
    tt.terminal_tool("true", task_id=None)
    with tt._env_lock:
        return tt._lookup_active_env(task_id, None, backends)
