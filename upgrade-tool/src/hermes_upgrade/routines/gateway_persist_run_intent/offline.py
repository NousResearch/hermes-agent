"""No proven supervised slot selection, so gateway_state.json keeps its legacy intent."""

from hermes_upgrade.passes.gateway_intent_memory import State


# Slot selection: v0.23.6:hermes_cli/container_boot.py:105-157.
# Original: the release persists only for the slot its supervised boot selected.
def pending(work: None, state: State) -> bool:
    return False


# Original: no selected slot means no desired_state write.
def run(work: None, state: State) -> None:
    return None
