"""install-publish-identity as 0.21.6-1.0.2 does it: utf-8-sig reads; an unreadable id is rechecked
under the lock, which is created.

Tagged source: v0.21.6 hermes_cli/install_identity.py:50-86. The rules of the span are selected by
target in `install_identity_memory.rule`; this module binds the catalogue cell.
"""

from hermes_upgrade.passes.install_identity_memory import State, publish
from hermes_upgrade.passes.install_identity_memory import pending as _pending

ROUTINE = "install-publish-identity"
SINCE = "0.21.6"


# Original: needed when the target's reader would mint, or take the publication lock.
def pending(work: None, state: State) -> bool:
    return _pending(state.home, state.target, state.machine)


# Copied from hermes-agent v0.21.6 hermes_cli/install_identity.py:50-86; changes: staged.
def run(work: None, state: State) -> None:
    publish(state)
