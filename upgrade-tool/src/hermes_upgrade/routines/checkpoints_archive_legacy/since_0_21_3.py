"""Archive every pre-v2 child of ``checkpoints/`` into one ``legacy-<local time>/`` directory.

Span 0.21.3..1.0.2: the base is the routed profile's (v2026.9.14:tools/checkpoint_manager.py:33-43);
for a stopped home the result is the same as 0.20.0's. Later rewrites keep the selection and the
move: v0.21.6:tools/checkpoint_manager.py (same body as v2026.8.3) and
v1.0.2:agent/checkpoints/manager.py:535-577.
"""

from hermes_upgrade.passes.checkpoint_open_memory import State, Work, archive, archive_pending

ROUTINE = "checkpoints-archive-legacy"
SINCE = "0.21.3"


# Original: probe of the tagged archive (checkpoint_open_memory.plan_archive).
def pending(work: Work, state: State) -> bool:
    return archive_pending(work, state)


# Copied from hermes-agent v2026.9.14 tools/checkpoint_manager.py:366-389; changes: plan_archive, H16.
def run(work: Work, state: State) -> None:
    archive(work, state)
