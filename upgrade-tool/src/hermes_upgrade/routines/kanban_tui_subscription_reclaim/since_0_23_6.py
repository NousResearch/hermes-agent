ROUTINE = "kanban-tui-subscription-reclaim"
SINCE = "0.23.6"


# Copied from hermes-agent v0.23.6 tui_gateway/session_notifications.py:566-575; changes: offline gate.
def pending(work, state) -> bool:
    return False


# Original: the live session's binding and first poll are not installation data.
def run(work, state) -> None:
    return None
