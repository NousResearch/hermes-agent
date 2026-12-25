"""``manage_connections`` action ``display``: the desktop's browsable connector card.

The operation has no targets, so only Continue, words typed in the composer, the deadline or /stop settle it. Connecting from the card runs the Connectors page's own account operation, never this one."""

from __future__ import annotations

from typing import Any, Optional

from tools.cards.run import CardChannel
from tools.connectors.contract import SettleReason
from tools.connectors.operation import ConnectionOperation
from tools.connectors.run import Kind, open_and_drive

OFF_DESKTOP_NOTE = (
    "The connector card shows only in the Hermes desktop app. Tell the user to connect apps from the "
    "desktop app or the portal."
)


def connected_slugs(client: Any) -> set[str]:
    return {str(i.get("connector", "")).lower() for i in client.list_connectors()
            if isinstance(i, dict) and i.get("connected")}


def _result(client: Any, before: set[str], suggested: list[str], operation: ConnectionOperation) -> dict[str, Any]:
    after = connected_slugs(client)
    result = {"connected": sorted(after), "newly_connected": sorted(after - before), "suggested": suggested}
    if operation.said:
        result["said"] = operation.said
    # A user who connected an app and walked away still gets it reported.
    return {**result, "timed_out": True} if operation.settled_by == SettleReason.deadline else result


def _unchanged(*_args: Any) -> None:
    return None


def run_display(client: Any, suggested: list[str], *, session_key: str, tool_call_id: Optional[str],
                channel: CardChannel, call: Optional[Any] = None) -> str:
    """Draw the card and hold the tool thread until it settles."""
    before = connected_slugs(client)
    kind = Kind(prepare=_unchanged, observe=_unchanged, run=_unchanged, note="", suggested=suggested,
                result=lambda operation: _result(client, before, suggested, operation))
    return open_and_drive(ConnectionOperation([], session_key=session_key, tool_call_id=tool_call_id, call=call),
                          kind, channel=channel)
