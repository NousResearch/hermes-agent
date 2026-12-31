"""A group-chat member's preview requests, asked of the windows that show its group chat.

A member of a gateway-run group chat works in a hidden session no window ever attaches to, so a preview
event published there reaches nobody. Here the request goes to the owner's connected Desktop / Webapp
windows with the room's id: one that shows that group chat acts and answers, every other one declines, and
when none is left to act the member hears so instead of a success (#172695).
"""
from __future__ import annotations

import json
import weakref

from gateway.owner_identity import same_owner
from gateway.session_persistence import authority_persistence

_TIMEOUT_S = 30
_CLAIM_TIMEOUT_S = 10
# (member's profile, its session id) -> the window that holds its page
_holders: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
_TITLE = "Group: "  # ``gateway/session_hosted_rpc.py`` labels a member's session with its room
_NOT_SHOWN = ("no Hermes Desktop window is showing this group chat, so nothing changed on the user's screen. "
              "Ask the user to open the group chat in the Desktop app, or share the file in your reply")


class RoomWindows:
    """One member turn's way to the windows showing its group chat."""

    def __init__(self, turn, agent, cwd: str) -> None:
        self._turn, self._agent, self._cwd = turn, agent, cwd

    def _params(self) -> dict:
        from gateway.session_controls import _profile_label
        authority, session_id, _generation = self._turn._approval_owner
        row = authority_persistence(authority).sessions.get(session_id)
        room_id = str(getattr(row, "title", "") or "").removeprefix(_TITLE)
        return {"room_id": room_id, "profile": _profile_label(authority.profile_id)}

    def _owner(self) -> str:
        """Whose group chat it is. A member under another profile than the room's works under a stamp of
        its own; the person is in the binding the room's gateway attested."""
        authority, session_id, _generation = self._turn._approval_owner
        binding = authority_persistence(authority).hosted_rooms.transport_binding(session_id)
        return str(json.loads(binding)["owner"]) if binding else str(authority.sessions[session_id].source.user_id)

    def _transports(self) -> list:
        """The owner's connected clients that answer requests and may act for the member's profile."""
        from tui_gateway import server, server_requests
        authority = self._turn._approval_owner[0]
        owner = self._owner()
        with server._live_transports_lock:
            live = list(server._live_transports)
        found = []
        for transport in live:
            connection = getattr(transport, "authority_connection", None)
            if connection is None or not (connection.authority is authority or connection.host_scoped):
                continue
            if (server_requests.answers_requests(transport) and "session:respond" in connection.actor.capabilities
                    and same_owner(owner, connection.actor.subject)):
                found.append(transport)
        return found

    def _ask(self, method: str, params: dict, timeout: float) -> str:
        """Ask one window. A click sent to two of them would be made twice, so the windows first claim the
        request, which changes nothing, and only the first to claim gets it. That window keeps the member's
        page: later requests go straight there, except an open, which follows the user to another window."""
        from gateway.session_server_requests import ask_connections
        from tools.context import is_interrupted
        authority, session_id, _generation = self._turn._approval_owner
        stream, member, windows = authority.sessions[session_id].event_stream, self._params(), self._transports()

        def cancelled():
            return bool(getattr(self._agent, "_interrupt_requested", False)) or is_interrupted()

        def ask(window):
            return ask_connections(stream, session_id, method, {**params, **member}, [window], timeout=timeout,
                                   cancelled=cancelled)

        key = (authority.profile_id, session_id)
        holder = _holders.get(key)
        if holder in windows and params.get("action") != "open":
            answer = ask(holder)
            if answer is None or answer[1] is not None:  # it answered, or may still be acting: ask nobody else
                return answer[0] if answer else ""
            windows.remove(holder)
        claimed = ask_connections(stream, session_id, "preview.tab", {"action": "claim", **member}, windows,
                                  timeout=_CLAIM_TIMEOUT_S, cancelled=cancelled)
        if claimed is None:
            return ""
        if claimed[1] is None:
            return json.dumps({"success": False, "error": _NOT_SHOWN})
        _holders[key] = claimed[1]
        answer = ask(claimed[1])
        return answer[0] if answer else ""

    def read(self, params: dict, timeout: float) -> str:
        """The member's page in the window that has the group chat open; "" when none does."""
        return self._ask("preview.read", params, timeout)

    def act(self, payload: dict, timeout: float) -> str:
        """A click, type or scroll in the member's own page; "" when no window has the group chat open."""
        return self._ask("preview.act", payload, timeout)

    def publish(self, event: str, payload: dict):
        """The turn's ``desktop_ui`` sink: a preview open or close is asked and confirmed."""
        action = {"preview.open": "open", "preview.close": "close"}.get(event)
        if action is None:
            return self._turn._publish_execution(event, payload)
        params = {**payload, "action": action, "cwd": self._cwd}
        answer = json.loads(self._ask("preview.tab", params, _TIMEOUT_S) or "null")
        if not answer:
            raise RuntimeError(_NOT_SHOWN)
        if not answer.get("success"):
            raise RuntimeError(str(answer.get("error") or "the window could not do it"))
        return True


def for_turn(turn, agent) -> RoomWindows | None:
    """The room's windows for a group-chat member's turn, else None."""
    from gateway.session_policy import active_policy
    policy = active_policy()
    return RoomWindows(turn, agent, policy.cwd) if policy is not None and policy.source == "bot_room" else None
