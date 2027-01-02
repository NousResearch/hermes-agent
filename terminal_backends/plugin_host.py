"""Where a plugin terminal backend runs its commands: on this host, or somewhere this host's folders and
files do not exist. Shared by the file routes and by every path that sets a chat's working folder."""

import logging

from agent.terminal_env_registry import provider_flag
from terminal_backends.config import _BUILTIN_BACKENDS

logger = logging.getLogger(__name__)


def plugin_runs_elsewhere(backend: str) -> bool:
    """Whether *backend* is a plugin that declares ``is_remote`` or ``is_container``, or that the profile
    has not loaded, so nothing vouches for a host path. False for every built-in backend: each has its own
    handling. Call this inside the runtime scope of the profile that owns the backend: its plugins are loaded
    first, and only its own (and the shared) registrations count."""
    if backend in _BUILTIN_BACKENDS:
        return False
    try:
        from hermes_cli.plugins import discover_plugins  # health: allow PLC0415 -- loads only for a plugin backend

        discover_plugins()  # idempotent: a profile nobody opened a chat in has not registered its backends
    except Exception:  # health: allow BLE001 -- a failed scan leaves the backend unloaded, answered below
        logger.debug("plugin discovery failed while judging backend %s", backend, exc_info=True)
    return bool(provider_flag(backend, "is_remote", True) or provider_flag(backend, "is_container", True))


def folder_pick_refusal(backend: str) -> str | None:
    """Why a folder on this host cannot become the working directory of *backend*'s terminal, or None.
    Same scope rule as ``plugin_runs_elsewhere``."""
    if plugin_runs_elsewhere(backend):
        return f"a working directory cannot be picked for terminal backend '{backend}'"
    return None
