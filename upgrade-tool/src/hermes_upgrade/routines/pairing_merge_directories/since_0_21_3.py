"""The private JSON writer retries surrogate-escaped strings with ASCII escapes."""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.pairing_open_memory import State, apply, construct

SINCE = "0.21.3"


# Copied from hermes-agent v2026.9.14 gateway/pairing.py:244-342; changes: overlay plan, launch-gated.
def pending(home: HomeView, state: State) -> bool:
    return state.invocation is True and construct(home, state.target, state.extra, bom=False).due


# Copied from hermes-agent v2026.9.14 gateway/pairing.py:244-342; changes: staged; see Deviations.
def run(home: HomeView, state: State) -> None:
    if state.invocation is True:
        apply(home, state, construct(home, state.target, state.extra, bom=False))
