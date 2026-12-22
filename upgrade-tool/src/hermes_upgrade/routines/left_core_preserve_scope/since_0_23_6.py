from hermes_upgrade.passes.left_core_memory import State, apply_row, eligible

ROUTINE = "left-core-preserve-scope"
SINCE = "0.23.6"

# Copied from hermes-agent v0.23.6 hermes_cli/left_core_migration/rows.py:143-330; changes: local IDs.
ROWS = ("homeassistant", "camofox", "yuanbao", "feishu")


# Original: probe from the shared, immutable pre-write snapshot.
def pending(work: dict, state: State) -> bool:
    return any(eligible(state, name, True) for name in ROWS)


# Original: replay only this slot's contribution to the shared raw write.
def run(work: dict, state: State) -> None:
    for name in ROWS:
        if eligible(state, name, True):
            apply_row(work, state, name)
