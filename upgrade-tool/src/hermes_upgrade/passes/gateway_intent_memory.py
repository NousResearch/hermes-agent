"""The selected s6 autostart slot is a fact of the container's boot, not of the home."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """No member state: the gate is the supervised boot's slot selection."""


type State = PassState[Memory]
