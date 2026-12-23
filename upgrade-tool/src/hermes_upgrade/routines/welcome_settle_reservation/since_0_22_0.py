"""welcome-settle-reservation, 0.22.0-1.0.2: no write offline.

Settlement reads the reservation from the per-OS-user marker and writes only that marker
(v0.22.0 hermes_cli/welcome_trial.py:115-129; v1.0.2 :142-156; hermes_cli/install_state.py:
145-168,207-217). The marker lies outside the installation: owner ruling (Q6, 2026-12-16) - the
tool never writes it, and the stock state (no marker, so no reservation) is assumed. The latch reports
but never creates a reservation. Without one settlement returns before reading any auth store.
"""

from hermes_upgrade.passes.welcome_guest_memory import State

ROUTINE = "welcome-settle-reservation"
SINCE = "0.22.0"


# Original: never needed: the reservation and the write are outside the home.
def pending(work: None, state: State) -> bool:
    return False


# Copied from hermes-agent v0.22.0 hermes_cli/welcome_trial.py:115-129; changes: no write offline.
def run(work: None, state: State) -> None:
    return None
