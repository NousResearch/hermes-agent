"""welcome-mark-machine, 0.22.0-0.22.4: the marker write is outside the home and is reported.

The release writes `{}` to the primary per-OS-user marker after a successful grandfather check
(v0.22.0 hermes_cli/welcome_trial.py:148-152 -> hermes_cli/install_state.py:207-217). Owner ruling
(Q6, 2026-12-16): both claim and marker withheld; the grandfather slot owes the report
in the same invocation (`nous_grandfather_welcome_guest`).
"""

from hermes_upgrade.passes.welcome_guest_memory import State

ROUTINE = "welcome-mark-machine"
SINCE = "0.22.0"


# Original: never needed in the home; see the module docstring.
def pending(work: None, state: State) -> bool:
    return False


# Copied from hermes-agent v0.22.0 hermes_cli/welcome_trial.py:148-152; changes: not written.
def run(work: None, state: State) -> None:
    return None
