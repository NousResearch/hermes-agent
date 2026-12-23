"""The implicit multiplex default needs the host preflight's live answers."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """No member state: the gate is the gateway boot's preflight verdict."""


type State = PassState[Memory]
