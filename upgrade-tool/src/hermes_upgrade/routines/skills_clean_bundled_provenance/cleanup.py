"""Only target-name subtraction. Writer and reader changes are selected by release in lib.writers."""

from hermes_upgrade.passes.skills_stock_memory import State

from .inventory import STOCK


# Original: H05 requires a verified, nonempty inventory even for an all-obsolete input.
def candidates(work: dict[str, str], state: State) -> set[str]:
    return work.keys() - STOCK.get(state.target, ())


# Original: an unproved prerequisite is scoped debt, not an empty bundle.
def apply(work: dict[str, str], state: State, cleaned: set[str]) -> None:
    if state.extra.error:
        state.stop("H06", f"{state.key}: {state.extra.error}")
    if work and not STOCK.get(state.target):
        state.stop("H06", f"{state.key}: Missing target skill inventory.")
    for name in sorted(cleaned):
        del work[name]
    state.extra.changed |= bool(cleaned)
