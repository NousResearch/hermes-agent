"""Ensure the home skeleton as every start's config load does (0.20.0-1.0.2).

The catalogue keeps one cell for the whole chain; the tagged walk changes at 0.20.5 (managed
marker content), 0.21.0 (tombstoned profiles), 0.21.1 (directory links), 0.21.3 (container and
false-valued managed switches), 0.21.4 (links above the home no longer count) and 0.22.3 (Windows
ACL grants of an elevated process). Those spans are selected by target inside
`home_ensure_memory.walk` and `home_ensure_memory.acl_grants`.

Owner rulings of 2026-12-16 applied here: D1 (HERMES_UID/HERMES_GID ownership is reported by the
`home-layout-owner-ids` notice; with directory work pending the member still stops before any
write, because a directory created without the release's chown can lock a uid-mapped Hermes out),
D2 (the runtime directories are created empty as the release creates them), D4 (ACL grants of an
elevated Windows start, through the engine's `grant_user_access`), D7 (a walk the release cannot
finish holds the whole home: `home_ensure.HOLDS`; nothing is written here for it).

Readers of the result: every later start re-runs the same walk and finds nothing to do.
"""

from hermes_upgrade.passes.home_ensure_memory import (
    State,
    acl_grants,
    pending_actions,
    profile_live,
    walk,
)

ROUTINE = "home-create-skeleton"
SINCE = "0.20.0"


# Original: the walk is the release's; this predicate only asks whether it changes the overlay.
def pending(work: None, state: State) -> bool:
    if not profile_live(state.ctx, state.home, state.target):
        return False
    w = walk(state.ctx.root, state.home, state.target, state.machine)
    if w.failure is not None:
        return False  # the home is held (D7); never a partial walk
    return bool(pending_actions(state.home, w, state.machine)) or bool(
        acl_grants(state.home, w, state.target, state.machine)
    )


# mkdir and chmod are staged in the overlay (mode set on the staged directory); an ownership
# switch the engine cannot reproduce stops before any write; an ACL grant is staged after the
# mkdir of its directory, as make_user_dir grants right after its mkdir. Also :916-931.
# Copied from hermes-agent v2026.8.3 hermes_cli/config.py:896-909; changes: staged, see above
def run(work: None, state: State) -> None:
    home = state.home
    if not profile_live(state.ctx, home, state.target):
        return
    w = walk(state.ctx.root, home, state.target, state.machine)
    if w.failure is not None:
        return
    actions = pending_actions(home, w, state.machine)
    if actions and w.owner_ids:
        state.stop(
            "home-ensure",
            "HERMES_UID/HERMES_GID ownership of the home directories is not reproduced; "
            "the directories were left for Hermes to create.",
        )
    grants = acl_grants(home, w, state.target, state.machine)
    for a in actions:
        rel = "" if a.rel == "." else a.rel
        if a.create:
            home.mkdir(rel, mode=a.mode if a.mode is not None else a.created_mode, exist_ok=False)
        elif a.mode is not None:
            home.chmod(rel, a.mode)
    for g in grants:
        home.grant_user_access("" if g.rel == "." else g.rel, g.sid, subtree=g.subtree)
