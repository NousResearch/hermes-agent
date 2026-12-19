"""Notepad probe result; no launch-only settings are applied on eager opens."""

from hermes_upgrade.passes.api import PassState

KEY = "cron/notepad.db"

# A nonempty extra value is a safe, fixed diagnostic for a damaged or unwritable member.
type State = PassState[str]
