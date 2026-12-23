"""Both sides are decoded as utf-8-sig."""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.pairing_open_memory import State, apply, construct

SINCE = "0.21.6"


# Copied from hermes-agent v0.21.6 gateway/pairing.py:252-342; changes: overlay plan, launch-gated.
def pending(home: HomeView, state: State) -> bool:
    return state.invocation is True and construct(home, state.target, state.extra, bom=True).due


# Copied from hermes-agent v0.21.6 gateway/pairing.py:252-342; changes: staged; see Deviations.
def run(home: HomeView, state: State) -> None:
    if state.invocation is True:
        apply(home, state, construct(home, state.target, state.extra, bom=True))
