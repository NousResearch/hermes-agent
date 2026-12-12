"""A live topic operation selects the schema to open."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """The no-write binding does not select a chat or topic schema."""


type State = PassState[Memory]
