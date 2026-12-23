"""install-publish-identity as 0.21.4-0.21.5 does it: the root is created through
mkdir_under_hermes_home (it exists here).

Tagged source: v2026.9.21 hermes_cli/install_identity.py:55-85. The rules of the span are selected
by target in `install_identity_memory.rule`; this module binds the catalogue cell.
"""

from hermes_upgrade.passes.install_identity_memory import State, publish
from hermes_upgrade.passes.install_identity_memory import pending as _pending

ROUTINE = "install-publish-identity"
SINCE = "0.21.4"


# Original: needed when the target's reader would mint, or take the publication lock.
def pending(work: None, state: State) -> bool:
    return _pending(state.home, state.target, state.machine)


# Copied from hermes-agent v2026.9.21 hermes_cli/install_identity.py:55-85; changes: staged.
def run(work: None, state: State) -> None:
    publish(state)
