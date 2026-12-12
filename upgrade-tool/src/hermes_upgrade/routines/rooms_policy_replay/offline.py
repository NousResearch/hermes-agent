"""No snapshot synchronization without a live selected room."""

from hermes_upgrade.passes.api import PassState


# Original: the release supplies a selected room at snapshot time, not on store open.
def pending(work: None, state: PassState[None]) -> bool:
    return False


# Original: do not advance cursors or create publication receipts ahead of that call.
def apply(work: None, state: PassState[None]) -> None:
    return None
