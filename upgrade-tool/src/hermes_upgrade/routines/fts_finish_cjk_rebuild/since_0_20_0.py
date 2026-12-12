"""The original native CJK worker is unavailable without its tokenizer."""

from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State

ROUTINE = "fts-finish-cjk-rebuild"
SINCE = "0.20.0"


# Copied from hermes-agent v2026.8.3 hermes_state_search.py:288-294; changes: no native tokenizer.
def pending(db: Connection, state: State) -> bool:
    return False


# Copied from hermes-agent v2026.8.3 hermes_state_search.py:288-294; changes: defer native work via F05.
def run(db: Connection, state: State) -> None:
    return None
