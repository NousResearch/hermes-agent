"""Explicit profile names resolve through get_profile_dir; served names are valid already."""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.pairing_open_memory import State, apply, construct

SINCE = "1.0.0"


# Copied from hermes-agent v1.0.0 gateway/pairing.py:242-355; changes: overlay plan, launch-gated.
def pending(home: HomeView, state: State) -> bool:
    return state.invocation is True and construct(home, state.target, state.extra, bom=True).due


# Copied from hermes-agent v1.0.0 gateway/pairing.py:242-355; changes: staged; see Deviations.
def run(home: HomeView, state: State) -> None:
    if state.invocation is True:
        apply(home, state, construct(home, state.target, state.extra, bom=True))
