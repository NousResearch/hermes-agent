"""Updates section of DEFAULT_CONFIG (t_a2333c15 extraction: config_defaults/__init__.py
was over its FILE_LINES cap; moved code keeps its cap).

Semantics unchanged — keys and values are exactly what DEFAULT_CONFIG inlined, plus the
new ``backup_staging_dir`` key (updates.backup_staging_dir).
"""

UPDATES_DEFAULTS = {
    # Passive version/banner checks only; explicit `hermes update --check` remains enabled.
    "check": True,
    # Pre-update backup. quick = snapshot small critical state (pairing JSONs, cron jobs,
    # config.yaml, .env, auth.json, profile DBs) into <HERMES_HOME>/state-snapshots/, skipping
    # files >1 GiB; restore via ``/snapshot``. full = quick PLUS a ``hermes backup`` zip in
    # <HERMES_HOME>/backups/ (``hermes import`` restores; slow on large homes; ``--backup``
    # forces once). off = none (``--no-backup`` forces once). Legacy booleans: true -> full,
    # false -> off.
    # Pre-update safety backup — ONE consolidated mechanism, three modes: Files over 1 GiB (e.g. a
    # bloated state.db) are skipped with a warning so the snapshot stays fast. This is the #48200
    # (wrong-path wipe) safety net.
    "pre_update_backup": "quick",
    # Full backup zips to retain (older pruned after each success; floored to 1 so the newest is
    # always kept). The quick snapshot always keeps exactly 1.
    "backup_keep": 5,
    # Where update backup bytes live: staging dirs, .partial archives, snapshot.db copies
    # and the rotated pre-update zips. Empty = <HERMES_HOME>/backups (the home volume).
    # Point at another volume (e.g. an NFS mount) when the root volume cannot hold a
    # full-home stage. When set, that directory must already exist and be writable: the
    # update then ABORTS loudly instead of falling back to <HERMES_HOME>/backups (the
    # disk this key exists to protect). Quick state snapshots always stay in
    # <HERMES_HOME>/state-snapshots/ so ``/snapshot restore`` keeps working.
    "backup_staging_dir": "",
    # Uncommitted source-tree changes during NON-interactive updates (desktop, gateway — no TTY;
    # interactive updates always stash and ask). refuse (default) = abort before anything moves
    # and name the edits: a dirty install checkout is a hot-patch that belongs in the clone that
    # is the source of truth for the repo, and the old autostash hid it by ferrying it onto the
    # new build. stash = stash, pull, restore on top (conflicts stay in a git stash); a
    # --keep-stash run selects this path for one update. discard = stash and drop after the
    # pull (stash-and-drop, not reset --hard + clean -fd, so ignored paths like node_modules/venv
    # are never touched).
    "non_interactive_local_changes": "refuse",
    # If the checkout is parked on a feature branch and the tree is clean, switch to the update
    # target (commits stay on the branch; a loud notice names it) so non-interactive updates
    # keep working. A DIRTY tree blocks the switch and the code update is SKIPPED with a loud
    # warning. False = never auto-switch.
    "auto_switch_parked_branch": True,
    # Clean parked branch with unmerged commits: switch = move to the update target, commits
    # stay on the branch (never conflicts). update_in_place = for a maintained custom branch:
    # merge origin/<target> INTO it after leaving a pre-update-<stamp> tag; a conflict stops the
    # update cleanly. `hermes update --switch-branch` overrides to switch for one run.
    "parked_branch_strategy": "switch",
    # Refresh an installed cua-driver during `hermes update` (best-effort, macOS only). Turn off
    # e.g. on non-admin accounts where /Applications isn't writable.
    "refresh_cua_driver": True,
}
