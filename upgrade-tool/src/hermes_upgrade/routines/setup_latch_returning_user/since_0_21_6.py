"""setup-latch-returning-user at 0.21.6-0.21.7: settle only a unique guided launch home."""

from hermes_upgrade.passes.returning_user_memory import State, launch_home, mark_seen, would_latch
from hermes_upgrade.passes.setup_adopt_memory import guided

ROUTINE = "setup-latch-returning-user"
SINCE = "0.21.6"


# The declared Desktop launch profile counts when it names one live home (coordinator ruling, HI-07).
# Original: only a provable launch home is settled, the declared one or else the unique root.
def pending(work: None, state: State) -> bool:
    return (
        guided(state.machine) and launch_home(state.ctx, state.machine)
        and would_latch(state.ctx, state.home, state.target)
    )


# Copied from hermes-agent v0.21.6 hermes_cli/setup_profile.py:153-164; changes: staged write.
def run(work: None, state: State) -> None:
    if pending(work, state):
        mark_seen(state)
