"""The home's `.env` before the credential-loading surface reads it; no machine facts beyond the writer."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState

PATH = ".env"


@dataclass(frozen=True, slots=True)
class Memory:
    """Nothing is kept between opens; the stored bytes are the only input."""


type State = PassState[Memory]
