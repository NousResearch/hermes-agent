"""As 0.21.2, but a profile whose home a sandbox can write is left whole.

Span 0.23.4..1.0.2 (v0.23.4:apps/desktop/electron/desktop-plugins-root.ts:174-216, identical at v1.0.2).
``homeIsSandboxed`` = launched (the Desktop connection configuration, outside the home: the declared
Machine fact, stock none) or marked in ``profiles_run_elsewhere/`` (inside the home).
"""

from hermes_upgrade.passes.desktop_lift_memory import State, Work, has_work, lift, perform, sandboxed

ROUTINE = "desktop-lift-profile-plugins"
SINCE = "0.23.4"


# Original: probe of the tagged start with the sandbox predicate.
def pending(work: Work, state: State) -> bool:
    return has_work(lift(work, sandbox=sandboxed(work.home, work.machine)), state)


# Copied from hermes-agent v0.23.4 apps/desktop/electron/desktop-plugins-root.ts:174-216; changes: lift.
def run(work: Work, state: State) -> None:
    perform(work, state, sandbox=sandboxed(work.home, work.machine))
