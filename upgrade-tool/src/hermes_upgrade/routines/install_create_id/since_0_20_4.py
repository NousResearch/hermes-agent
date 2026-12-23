"""install-create-id as 0.20.4-0.20.6 does it: the dashboard reader mints on a missing or malformed id,
without a lock.

Tagged source: v2026.8.18 hermes_cli/web_server.py:3337-3375. The rules of the span are selected by
target in `install_identity_memory.rule`; this module binds the catalogue cell.
"""

from hermes_upgrade.passes.install_identity_memory import State, publish
from hermes_upgrade.passes.install_identity_memory import pending as _pending

ROUTINE = "install-create-id"
SINCE = "0.20.4"


# Original: needed when the target's reader would mint, or take the publication lock.
def pending(work: None, state: State) -> bool:
    return _pending(state.home, state.target, state.machine)


# Copied from hermes-agent v2026.8.18 hermes_cli/web_server.py:3337-3375; changes: staged.
def run(work: None, state: State) -> None:
    publish(state)
