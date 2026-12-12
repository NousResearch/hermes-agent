"""No requested ID, donor, or recipient is supplied by the offline runner."""

from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.passes.api import PassState


@dataclass(frozen=True, slots=True)
class Memory:
    """The request and its lookup verdict are not persisted by the tagged caller."""


type State = PassState[Memory]


def rejected_pending_import(home: HomeView) -> bool:
    # The refusal is returned to the calling RPC, not queued on disk. A retired or
    # invalid ID in a store does not prove a pending cross-home import (S04).
    return False
