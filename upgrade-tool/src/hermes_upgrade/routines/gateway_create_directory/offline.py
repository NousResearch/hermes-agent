"""No connected adapters offline, so the stored channel directory is left as it is."""

from hermes_upgrade.passes.channel_index_memory import State


# Discovery: v2026.8.3:gateway/channel_directory.py:142-213.
# Original: the release publishes the live discovery of this process's adapters.
def pending(work: None, state: State) -> bool:
    return False


# Original: without the connected adapter set there is no discovery result to publish.
def run(work: None, state: State) -> None:
    return None
