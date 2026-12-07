"""Awareness: Hermes noticing what changes in the accounts the user lets it watch.

This package is the transport half: nothing here calls a model.

- ``consent``: which accounts this profile agreed to have watched (``tools.connectors.watch``).
- ``queue``: the per-profile change queue and watcher cursors, in ``cron/executions.db``;
  ``drain_changes`` is the seam the triage step consumes.
- ``watchers``: the built-in pull watcher definitions per app, as data.
- ``filters``: the free per-app rule table applied before anything is queued.
- ``pull``: one watcher tick (read, filter, queue, then advance the cursor).
- ``watch_jobs``: one built-in ``no_agent`` cron job per watched account, and its runner.
"""

from __future__ import annotations

from awareness.consent import WatchAccount, set_watching, watched_accounts
from awareness.queue import Change, ChangeSource, ChangeState, QueuedChange, commit_tick, drain_changes, list_changes, read_cursor

__all__ = [
    "Change", "ChangeSource", "ChangeState", "QueuedChange", "WatchAccount",
    "commit_tick", "drain_changes", "list_changes", "read_cursor", "set_watching", "watched_accounts",
]
