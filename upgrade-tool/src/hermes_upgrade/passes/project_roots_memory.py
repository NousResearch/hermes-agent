"""Historical rows cannot establish the current Git common root."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """The offline runner has no live Git map."""


type State = PassState[Memory]
