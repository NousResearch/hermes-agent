"""A legacy-authority room is adopted only by a matching create request (live, class b)."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """Stored rooms supply neither the requesting gateway nor the requested name and members."""


type State = PassState[Memory]
