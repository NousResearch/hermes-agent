"""The update summary's one-time multiplex notice marker in the root home."""

from collections.abc import Callable
from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState

MARKER = ".multiplex_opt_out_rewritten"


@dataclass(frozen=True, slots=True)
class Memory:
    """No stored member state: the unlink depends on the marker entry alone."""

    acknowledged: Callable[[], None]  # owes the summary's notice (gateway-multiplex-rewritten)


type State = PassState[Memory]
