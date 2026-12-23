"""No host preflight verdict offline, so the root config and notice marker stay as they are."""

from hermes_upgrade.passes.multiplex_default_memory import State


# Preflight: v2026.9.24:hermes_cli/gateway_multiplex_mode.py:124-163; v0.23.4 run-elsewhere counts :165-186.
# Original: the release writes only when implicit_multiplex_blocker() returns None at boot.
def pending(work: None, state: State) -> bool:
    return False


# Original: a guard refusal or an unknown preflight never persists the default.
def run(work: None, state: State) -> None:
    return None
