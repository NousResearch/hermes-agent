"""The config backend kind this process selects, decided after the deployment bootstrap.

A module of its own, not a function on ``hermes_cli.config_backend``: ``hermes update`` rewrites a
source checkout under a long-lived process (a REPL, a TUI backend) that already holds the older
``config_backend``, and a caller it imports from the new tree later (``pm.plugins_state``) must ask
that module only for names it has always had. This module is new, so such a process loads it from
the new tree too.
"""

from __future__ import annotations

import os


def selected_backend_name() -> str:
    """The backend kind ``HERMES_CONFIG_BACKEND`` selects (default ``file``), without constructing it.

    Decided after the deployment bootstrap: a ``.env`` can select a remote backend that the process
    env does not name yet, so the process env alone can call a remote deployment file-backed.
    """
    # Not at module top: config_backend imports this module, and the module asked must be the one
    # this process already holds.
    from hermes_cli import config_backend

    config_backend._ensure_bootstrap_env()
    return os.environ.get(config_backend.BACKEND_ENV, "").strip().lower() or config_backend.FileBackend.name
