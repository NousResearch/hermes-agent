"""Native adoption requires a live authenticated request, not saved history labels."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """The offline runner cannot redeem a transport or receive a resume request."""


type State = PassState[Memory]
