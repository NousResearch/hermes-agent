"""No offline caller selects the daily counter dimensions."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    pass


type State = PassState[Memory]
