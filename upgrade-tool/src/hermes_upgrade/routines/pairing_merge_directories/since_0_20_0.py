"""Floor: implicit PAIRING_DIR captured at import; UTF-8 reads; text-stream private writer."""

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.pairing_open_memory import State, apply, construct

SINCE = "0.20.0"


# Copied from hermes-agent v2026.8.3 gateway/pairing.py:330-447; changes: overlay plan, launch-gated.
def pending(home: HomeView, state: State) -> bool:
    return state.invocation is True and construct(home, state.target, state.extra, bom=False).due


# Copied from hermes-agent v2026.8.3 gateway/pairing.py:330-447; changes: staged; see Deviations.
def run(home: HomeView, state: State) -> None:
    if state.invocation is True:
        apply(home, state, construct(home, state.target, state.extra, bom=False))
