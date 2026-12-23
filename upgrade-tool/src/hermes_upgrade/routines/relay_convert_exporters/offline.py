"""No Relay validator offline, so neither the TOML nor the .env is written."""

from hermes_upgrade.passes.relay_exporters_memory import State


# Validation gate: v2026.9.21:hermes_cli/relay_plugin_migrate.py:187-193; v1.0.2:177-183.
# Original: the release writes only after the installed Relay SDK accepted the payload.
def pending(work: None, state: State) -> bool:
    return False


# Original: an unavailable validator leaves both files as they are.
def run(work: None, state: State) -> None:
    return None
