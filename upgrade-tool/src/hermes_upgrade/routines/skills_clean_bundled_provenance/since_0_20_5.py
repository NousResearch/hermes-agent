from hermes_upgrade.passes.skills_stock_memory import State

from .cleanup import apply, candidates

ROUTINE = "skills-clean-bundled-provenance"
SINCE = "0.20.5"


# Original: probe the subtraction without normalizing an otherwise unchanged manifest.
def pending(work: dict[str, str], state: State) -> bool:
    return bool(state.extra.error or candidates(work, state))


# Opt-out handled at load; save via target writer only after a removal (H05).
# Copied from hermes-agent v2026.8.19 tools/skills_sync.py:945-961; changes: share subtraction and save.
def run(work: dict[str, str], state: State) -> None:
    apply(work, state, candidates(work, state))
