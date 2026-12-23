"""Archive every pre-v2 child of ``checkpoints/`` into one ``legacy-<local time>/`` directory.

Span 0.20.0..0.21.2: the base is the process home's (v2026.8.3:tools/checkpoint_manager.py:72).
Under the C1 gate (checkpoint_open_memory) a Desktop start does not enable checkpoints at these
targets, so this variant writes nothing; it stays registered for the plan.
"""

from hermes_upgrade.passes.checkpoint_open_memory import State, Work, archive, archive_pending

ROUTINE = "checkpoints-archive-legacy"
SINCE = "0.20.0"


# Original: probe of the tagged archive (checkpoint_open_memory.plan_archive).
def pending(work: Work, state: State) -> bool:
    return archive_pending(work, state)


# Copied from hermes-agent v2026.8.3 tools/checkpoint_manager.py:373-418; changes: plan_archive, H16.
def run(work: Work, state: State) -> None:
    archive(work, state)
