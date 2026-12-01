"""Read the ROOT Hermes home's config, whatever profile the caller runs in.

Some settings describe the machine, not a profile (a host's public callback URL, its identity to a
managed service). They live in the root ``config.yaml`` only; a named profile's copy may be stale
or another agent's. :func:`load_root_config` is the published way for plugins and core to read
them without binding a profile scope by hand.
"""

from __future__ import annotations

from typing import Any


def load_root_config() -> dict[str, Any]:
    """The root home's merged config (``DEFAULT_CONFIG`` included).

    The root comes from ``HERMES_HOME`` (``get_default_hermes_root``), never from the
    context-local profile override, so a multiplexed ``/p/<profile>/`` request and a process
    launched as a profile read the same file. ``${VAR}`` references resolve against the root's
    own secrets, not the caller's profile ``.env``. External secret sources are not run: a
    config read must not spawn them.
    """
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli.config import load_config
    from hermes_constants import get_default_hermes_root

    with bind_profile_scope(get_default_hermes_root(), hydrate_secrets=False):
        return load_config()
