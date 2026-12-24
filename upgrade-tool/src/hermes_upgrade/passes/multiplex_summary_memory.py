"""The update summary's one-time multiplex notice marker in the root home."""

from dataclasses import dataclass

from hermes_upgrade.passes.api import PassState

MARKER = ".multiplex_opt_out_rewritten"


@dataclass(slots=True)
class Memory:
    """No stored member state: the unlink depends on the marker entry alone."""

    acknowledged: bool = False  # this open staged the unlink; save gives gateway-multiplex-rewritten


type State = PassState[Memory]
