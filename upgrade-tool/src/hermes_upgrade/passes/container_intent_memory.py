"""The container's own command line is not installation data."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """No member state: the gate is the invocation of the container's main program."""


type State = PassState[Memory]
