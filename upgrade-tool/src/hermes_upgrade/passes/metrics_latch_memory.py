"""Storage facts for one staged metrics ledger."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    existing: bool


type State = PassState[Memory]
