"""The ACP SQL uses only stored session data; it needs no launch or machine facts."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState


@dataclass(slots=True)
class Memory:
    """The release's process-local once flag has no persisted counterpart."""


type State = PassState[Memory]
