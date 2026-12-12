"""Slack's current source and scoped destination key are request data."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """Saved peers do not supply a requesting workspace or transport profile."""


type State = PassState[Memory]
