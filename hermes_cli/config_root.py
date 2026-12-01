"""Read the ROOT Hermes home's config, whatever profile the caller runs in.

Some settings describe the machine, not a profile (a host's public callback URL, its identity to a
managed service). They live in the root ``config.yaml`` only; a named profile's copy may be stale
or another agent's. :func:`load_root_config` is the published way for plugins and core to read
them without binding a profile scope by hand.
"""

from __future__ import annotations

from typing import Any

from agent.runtime_scope import bind_profile_scope
from agent.safe_worker_policy import worker_config_snapshot
from hermes_cli.config import load_config
from hermes_constants import get_default_hermes_root, get_hermes_home


class RootConfigUnavailable(RuntimeError):
    """Raised in a managed worker serving a named profile: its only config is that profile's."""


def load_root_config() -> dict[str, Any]:
    """The root home's merged config (``DEFAULT_CONFIG`` included).

    The root comes from ``HERMES_HOME`` (``get_default_hermes_root``), never from the
    context-local profile override, so a multiplexed ``/p/<profile>/`` request and a process
    launched as a profile read the same file. ``${VAR}`` references resolve against the root's
    own secrets, not the caller's profile ``.env``. External secret sources are not run: a
    config read must not spawn them.

    A managed worker's only config is its session's frozen snapshot. That snapshot IS the root's
    config when the session runs in the root home, so it is returned there; a worker serving a
    named profile raises :class:`RootConfigUnavailable` instead of handing back the profile's
    snapshot as if it were the root's.
    """
    root = get_default_hermes_root()
    if worker_config_snapshot() is not None and get_hermes_home().resolve() != root.resolve():
        raise RootConfigUnavailable("a managed worker serving a named profile cannot read the root config")
    with bind_profile_scope(root, hydrate_secrets=False):
        return load_config()
