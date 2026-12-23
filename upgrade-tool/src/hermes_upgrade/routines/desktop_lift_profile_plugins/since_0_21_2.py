"""Create the app root and move every profile-scoped desktop plugin folder into it (no sandbox predicate).

Span 0.21.2..0.23.3 (v2026.9.11:apps/desktop/electron/desktop-plugins-root.ts:70-136, fs-ipc.ts:102-108;
the 0.22.6 root lock around it is not a data variant).
"""

from hermes_upgrade.passes.desktop_lift_memory import State, Work, has_work, lift, perform

ROUTINE = "desktop-lift-profile-plugins"
SINCE = "0.21.2"


# Original: probe of the tagged start (desktop_lift_memory.lift, read-only).
def pending(work: Work, state: State) -> bool:
    return has_work(lift(work), state)


# Copied from hermes-agent v2026.9.11 apps/desktop/electron/desktop-plugins-root.ts:103-136; changes: lift.
def run(work: Work, state: State) -> None:
    perform(work, state)
