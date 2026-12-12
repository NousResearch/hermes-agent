"""No verification request or ledger selection is synthesized offline."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """The no-write binding has no installation inputs."""


type State = PassState[Memory]
