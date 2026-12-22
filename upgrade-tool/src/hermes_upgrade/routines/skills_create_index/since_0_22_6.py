"""Snapshot v5: live tool gate in v0.22.6 agent/system_prompt.py:301-314."""

from hermes_upgrade.passes.prompt_index_memory import State

ROUTINE = "skills-create-index"
SINCE = "0.22.6"


# Original: migration does not construct an agent prompt (see passes.prompt_index).
def pending(work: None, state: State) -> bool:
    return False


# Original: even direct invocation must leave the live cache alone.
def run(work: None, state: State) -> None:
    return None
