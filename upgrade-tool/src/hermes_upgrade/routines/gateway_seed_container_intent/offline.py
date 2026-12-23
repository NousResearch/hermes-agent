"""No recorded container command line, so the absent root state file stays absent."""

from hermes_upgrade.passes.container_intent_memory import State


# Original: the release tests the live container argv (v1.0.2:hermes_cli/container_boot.py:184-186).
def pending(work: None, state: State) -> bool:
    return False


# Original: without a proven legacy `gateway run` request the release writes nothing.
def run(work: None, state: State) -> None:
    return None
