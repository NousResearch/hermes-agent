"""Awareness: Hermes noticing what changes in the accounts the user lets it watch.

The transport half calls no model; the budget half calls the auxiliary model once per triage batch
and once per digest, and wakes the main model only through ``rationing``.

- ``consent``: which accounts this profile agreed to have watched (``tools.connectors.watch``).
- ``queue``: the per-profile change queue and watcher cursors, in ``cron/executions.db``;
  ``drain_changes`` is the seam the triage step consumes.
- ``watchers``: the built-in pull watcher definitions per app, as data.
- ``watch_specs``: watchers Hermes writes for any other app (JSON compiled to the same definition),
  their read-only check and their per-account store; ``authoring`` is the read-only turn that writes
  one, ``watch_setup`` the approval card and the switch-on.
- ``filters``: the free per-app rule table applied before anything is queued.
- ``pull``: one watcher tick (read, filter, queue, then advance the cursor).
- ``watch_jobs``: one built-in ``no_agent`` cron job per watched account, and its runner.
- ``settings``: the ``awareness:`` config section (window, daily cap, digest time, quiet hours).
- ``rhythm``: when the user is active per local hour, and the quiet hours learned from it.
- ``people``: the people who matter (scores, reactions, the user's choices), the default set of
  senders who may break quiet hours; ``people_signals`` reads their signals from the accounts.
- ``choices``: the two replies a wake offers per person, recognised in the user's own turns.
- ``turns``: which turns are the user's own (the come-back note, choices, reactions).
- ``triage``: one aux call per batch sorting items into needs_now / digest / ignore.
- ``rationing``: the coalescing window, the daily wake cap and quiet hours, as a pure decision.
- ``session``: the profile's one long-lived awareness session and where it speaks (Inbox / home).
- ``wake``: one read-only turn of that session on a batch the rationing let through.
- ``notices``: broken watchers told to the user once, through the cron incidents throttle.
- ``outward``: in the awareness chat, every outward action asks first, whatever the server's trust.
- ``digest``: the daily message from everything that waited (one aux call).
- ``pipeline``: the built-in ``Awareness`` and ``Awareness digest`` jobs that run the above.
- ``status``: the last 24 hours per account, the people who matter and the quiet hours in force,
  for ``hermes awareness status``.
"""

from __future__ import annotations

from awareness.consent import WatchAccount, set_watching, watched_accounts
from awareness.queue import Change, ChangeSource, ChangeState, QueuedChange, commit_tick, drain_changes, list_changes, read_cursor

__all__ = [
    "Change", "ChangeSource", "ChangeState", "QueuedChange", "WatchAccount",
    "commit_tick", "drain_changes", "list_changes", "read_cursor", "set_watching", "watched_accounts",
]
