from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.display_read_memory import State

ROUTINE = "messages-display-slots"


# Original: the writable history gate is v2026.9.11:hermes_state_messages.py:710-742,775-784.
def pending(work: None, state: State) -> bool:
    return False


# Original: prefill would change the next append before the first history read.
def run(work: None, state: State) -> None:
    return None


VARIANTS = tuple(
    Variant(ROUTINE, since, pending, run=run)
    for since in ("0.21.2", "0.21.4", "0.21.6", "0.22.3", "0.23.6", "1.0.0")
)
