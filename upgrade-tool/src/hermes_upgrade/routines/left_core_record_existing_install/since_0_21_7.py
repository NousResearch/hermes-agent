from hermes_upgrade.passes.left_core_memory import State, apply_row, eligible

ROUTINE = "left-core-record-existing-install"
SINCE = "0.21.7"

# Copied from hermes-agent v0.21.7 hermes_cli/left_core_migration.py:148-162; changes: local IDs.
ROWS = ("homeassistant", "spotify")


# Original: probe from the shared, immutable pre-write snapshot.
def pending(work: dict, state: State) -> bool:
    return any(eligible(state, name, False, 0) for name in ROWS)


# Original: replay only this slot's contribution to the shared raw write.
def run(work: dict, state: State) -> None:
    for name in ROWS:
        if eligible(state, name, False, 0):
            apply_row(work, state, name, ROWS)
