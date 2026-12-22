"""One member's proven projects opener scope."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    active: bool


type State = PassState[Memory]
