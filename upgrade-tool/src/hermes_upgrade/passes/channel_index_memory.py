"""The channel directory is built from the adapters a gateway actually connected."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """No member state: the gate is the connected adapter set of a running gateway."""


type State = PassState[Memory]
