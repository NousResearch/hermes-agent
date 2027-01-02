"""The desktop window bridges for a local viewer's turn on the session authority.

Main's TUI sidecar wired two things per session (``tui_gateway/session_notifications.py::
_wire_desktop_sinks`` and ``tui_gateway/agent_callbacks.py::_agent_cbs``):

* the ``tools.desktop_ui`` emitter, so ``desktop_preview`` open/close, ``focus_pane``,
  ``close_terminal`` and the other window events reach the renderer as ``event`` frames;
* the GUI callbacks (``read_preview_callback``, ``drive_preview_callback``,
  ``read_terminal_callback``, ``read_window_below_callback``, ``theme_callback``, ``tour_callback``,
  ``setup_beat_callback``), answered by the renderer through ``preview.read`` / ``preview.act`` /
  ``terminal.read`` / ``window.read`` / ``theme.apply`` / ``theme.pick`` / ``tour`` /
  ``setup_beat`` server requests;
* the process-registry sinks (``on_output`` / ``on_close``) that stream a background process into
  its read-only terminal tab (``agent.terminal.output``) and let ``close_terminal`` drop the tab
  (``terminal.close``).

On the session authority none was installed, so every ``desktop_ui`` tool the session policy
still offers a GUI session failed with "only available in the Hermes desktop app". Here the
emitter and the process sinks are installed once per process; the emitter routes each event to the
turn that raised it (by the turn's bound ``HERMES_SESSION_ID``) through the generation-fenced
execution stream, and the process sinks route by the process's ``session_key`` to the owning
session's event stream (a background process outlives the turn that started it). The callbacks
are installed per turn on the cached agent and restored with the other turn sinks.

A group-chat member's session has no viewer of its own: its preview requests go to the windows showing
the group chat (``gateway/room_windows.py``).

``desktop_project`` switch (``tools/project_tools.py``) moves the chat like the user's Move to
project: the tool records the folder (``moved: pending``) and the running turn keeps its own; the
session's ``workspace`` mutation (policy cwd, state.db row, terminal drop, ``session.info``) is
committed at the turn boundary, where a policy mutation is allowed (``apply_pending_workspace``).
``create`` only creates, and a delegated child never moves its parent.

Card for ``manage_connections``: ``connection_callback`` publishes ``connection.request`` on the turn, and each later change of an operation is published as ``connection.update`` on the session that owns it (looked up by its session key, the route); the card answers through ``connection.respond`` (``gateway/session_connections.py``).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable

from gateway import room_windows
from hermes_constants import hermes_home_key
from home_retirement import on_retire
from tools.context import window_request_stopped
from tui_gateway.server_requests import NOT_SHOWN_MESSAGE

logger = logging.getLogger(__name__)

# Agent attributes ``wire`` installs for one local-viewer turn (restored by ``local_viewer_events``).
CALLBACK_ATTRS = ("read_terminal_callback", "read_preview_callback", "drive_preview_callback",
                  "read_window_below_callback", "theme_callback", "tour_callback", "setup_beat_callback",
                  "connection_callback")

# main: tui_gateway/agent_callbacks.py ``_read_block`` budgets and tui_gateway/server.py's preview.act ladder.
_TERMINAL_READ_TIMEOUT_S = 30
_PREVIEW_READ_TIMEOUT_S = 45
_WINDOW_READ_TIMEOUT_S = 30
_PREVIEW_ACTION_TIMEOUT_S = 45
_PREVIEW_ACTION_PROBE_TIMEOUT_S = 10
_PREVIEW_ACTION_REPROBE_COOLDOWN_S = 30
_PREVIEW_ACTION_BRIDGE_UNAVAILABLE = json.dumps({
    "success": False,
    "error": ("No Hermes Desktop window answered the preview action request. The drive_preview / "
              "annotate_preview bridge is served by the desktop app's renderer, which updates "
              "separately from this backend, so an app build older than the tool has nothing "
              "listening. Update the Hermes Desktop app, open a page with desktop_preview, and try "
              "again in this session after a short cooldown.")})

# Every window said that it does not show the chat: the app is there, and not too old.
_NOT_SHOWN_ANSWER = json.dumps({"success": False, "error": NOT_SHOWN_MESSAGE})
_PAGE_EVENTS = frozenset({"preview.open", "preview.close"})
_CLAIM_TIMEOUT_S = 5

# main: tui_gateway/theme_bridge.py and tui_gateway/server.py's tour ladder.
_THEME_TIMEOUT_S = 15
_THEME_PICK_TIMEOUT_S = 300
_THEME_UNANSWERED = {"success": False, "error": "No Hermes Desktop window answered the theme request."}
_TOUR_TIMEOUT_S = 45
_TOUR_PROBE_TIMEOUT_S = 10
_TOUR_BRIDGE_UNAVAILABLE = json.dumps({
    "success": False,
    "error": ("No Hermes Desktop window answered the tour request. The tour is driven by the desktop app's "
              "renderer, which updates separately from this backend, so an app build older than the tour tool "
              "has nothing listening. Update the Hermes Desktop app and start a new session. Do not retry tour "
              "in this session.")})

_lock = threading.Lock()
# turn key (the turn's bound HERMES_SESSION_ID) -> publish(event_type, payload) of the live turn
_turns: dict[str, Callable[[str, dict[str, Any]], Any]] = {}
# canonical session id -> {"state": "answered"|"unanswered", "retry_at": monotonic}
_preview_bridge: dict[str, dict] = {}
# canonical session id -> "answered" | "unanswered" (main: the session record's ``tour_bridge``)
_tour_bridge: dict[str, str] = {}
# process ``session_key`` -> (authority, canonical session id) of the session that last ran a turn with it
_process_routes: dict[str, tuple] = {}
# turn key (the turn's task id, ``ctx.session_id``) -> (authority, canonical session id, route session key, publish)
_workspace_routes: dict[str, tuple] = {}


@on_retire
def _forget_process_routes(home_key: str) -> None:
    """A route holds its chat's whole session owner: a removed profile's go with it."""
    with _lock:
        for key in [k for k, (owner, _sid) in _process_routes.items() if hermes_home_key(owner.profile_id) == home_key]:
            del _process_routes[key]


_emitter_installed = False
_process_sinks_installed = False


def _emit(sid, event, payload) -> None:
    """``desktop_ui`` sink: publish *event* on the stream of the turn that raised it."""
    from gateway.session_context import get_session_env
    keys = [str(sid or ""), get_session_env("HERMES_SESSION_ID", "")]
    with _lock:
        publish = next((_turns[key] for key in keys if key and key in _turns), None)
    if publish is None:
        # Raised outside a local-viewer turn (a messaging route, a background thread): no window.
        raise RuntimeError("no Hermes desktop window is attached to this turn")
    if publish(event, dict(payload or {})) is False:
        raise RuntimeError("no Hermes Desktop window is showing this chat, so nothing changed on the user's screen")


def _install_emitter() -> None:
    global _emitter_installed
    if _emitter_installed:
        return
    from tools import desktop_ui
    desktop_ui.set_emitter(_emit)
    _emitter_installed = True


def _publish_process(session, event_type, payload) -> None:
    """Publish a process event on the stream of the session that owns the process."""
    key = str(getattr(session, "session_key", "") or "") if session is not None else ""
    with _lock:
        route = _process_routes.get(key) if key else None
    if route is None:
        raise RuntimeError("no Hermes desktop window owns this process")
    authority, session_id = route
    live = authority.sessions.get(session_id)
    if live is None:
        raise RuntimeError("the session that owns this process is no longer live")
    live.event_stream.publish(session_id, payload, event_type=event_type)


def _install_process_sinks() -> None:
    """main's ``_wire_desktop_sinks``: live output and tab close for background processes (once)."""
    global _process_sinks_installed
    if _process_sinks_installed:
        return
    from terminal_backends.process_registry import process_registry
    if getattr(process_registry, "on_output", None) is None:
        process_registry.on_output = lambda session, chunk: _publish_process(
            session, "agent.terminal.output", {"process_id": session.id, "chunk": chunk})
    if getattr(process_registry, "on_close", None) is None:
        process_registry.on_close = lambda session, pid: _publish_process(
            session, "terminal.close", {"process_id": pid})
    _process_sinks_installed = True


def _install_connection_hook() -> None:
    """``connection.update`` for an operation opened by one of our turns, on the session that owns it (same session key and profile, as the sidecar matches its own); any other operation goes to the hook this one wraps (the sidecar's, for its own sessions). Re-wraps whenever another hook replaced it, so install order does not matter."""
    from tools.connectors.operation import ConnectionOperation
    previous = ConnectionOperation.on_change
    if getattr(previous, "_local_desktop_ui", False):
        return

    def on_change(operation, change, snapshot):
        with _lock:
            route = _process_routes.get(operation.session_key)
        live = route[0].sessions.get(route[1]) if route is not None else None
        if route is None or live is None or hermes_home_key(route[0].profile_id) != operation.profile_key:
            if previous is not None:
                previous(operation, change, snapshot)
            return
        from tui_gateway.connector_payload import connector_ui_payload
        payload = {**snapshot, "settled": snapshot.get("settled_at") is not None, **(change or {}),
                   "owner": {"type": "session", "session_id": route[1]}}
        live.event_stream.publish(route[1], connector_ui_payload(payload), event_type="connection.update")

    on_change._local_desktop_ui = True
    ConnectionOperation.on_change = staticmethod(on_change)


def _move_workspace(task_id, path):
    """``desktop_project``'s move for a turn of ours: None when *task_id* is not one (another host's
    session), False when its chat is gone, True when the chat is already there, else ``"pending"``:
    the folder is committed at the end of the turn, as the user's Move to project, so the running
    turn keeps its own. A folder that does not exist, or that the chat's terminal cannot work in, raises, so the
    tool reports why."""
    import os
    key = str(task_id or "")
    with _lock:
        # Only the chat's own turn: a delegated child never moves its parent (and never gets the tool).
        route = _workspace_routes.get(key)
    if route is None:
        return None
    authority, session_id, _session_key, _publish = route
    live = authority.sessions.get(session_id)
    if live is None:
        return False
    from gateway.config import Platform
    if live.source.platform != Platform.LOCAL:
        return None  # only a local chat's drain commits the move: a messaging chat keeps its folder
    resolved = os.path.abspath(os.path.expanduser(str(path)))
    if not os.path.isdir(resolved):
        raise FileNotFoundError(f"folder does not exist: {resolved}")
    from gateway.session_local_recovery import local_adapter_map
    from gateway.session_policy import workspace_ready
    from terminal_backends.plugin_host import folder_pick_refusal
    # The chat's current folder, as its last committed move published it.
    policy = local_adapter_map(authority)[Platform.LOCAL].policies.get(live.source.chat_id)
    if policy is not None and policy.source not in ("gui", "tui"):
        return None  # a CLI chat on the gateway keeps its folder: only the active project changes
    if policy is not None and os.path.realpath(policy.cwd) == os.path.realpath(resolved):
        live.pending_workspace = None  # already there: an earlier call's pending move is taken back
        return True
    if policy is not None and workspace_ready(policy):
        # The commit at the end of the turn would refuse it (``prepare_workspace``): say so now. This turn
        # runs in the chat's own profile scope, with its plugins loaded.
        backend = str(json.loads(policy.terminal_json).get("TERMINAL_ENV") or "local").strip().lower()
        if refusal := folder_pick_refusal(backend):
            raise ValueError(refusal)
    live.pending_workspace = resolved
    return "pending"


def _install_workspace_hook() -> None:
    """``set_project_workspace_callback`` for our turns; any other task goes to the callback this one
    wraps (the TUI sidecar's, for its own sessions). Re-wraps whenever another wiring replaced it (the
    sidecar installs its own per session), so install order does not matter."""
    from tools.project_tools import get_project_workspace_callback, set_project_workspace_callback
    previous = get_project_workspace_callback()
    if getattr(previous, "_local_desktop_ui", False):
        return

    def move(task_id, path, name=""):
        moved = _move_workspace(task_id, path)
        if moved is None:
            return previous(task_id, path, name) if previous is not None else False
        return moved

    move._local_desktop_ui = True
    set_project_workspace_callback(move)


def _ask_result(turn, agent, method, params, timeout):
    """One structured server request: ``(result, outcome)``, the viewer's ``result`` dict (None when
    none answered) and how the request ended (``session_server_requests.RequestOutcome``)."""
    from gateway.session_server_requests import ask_viewer_result
    authority, session_id, _generation = turn._approval_owner
    live = authority.sessions.get(session_id)
    if live is None:
        return None, "undelivered"
    return ask_viewer_result(live.event_stream, session_id, method, dict(params), timeout=timeout,
                             cancelled=lambda: bool(getattr(agent, "_interrupt_requested", False)))


def _theme(turn, agent, payload) -> dict:
    """main's ``theme_request``: ``theme.apply`` for values, or a ``theme.pick`` card that waits."""
    if "picker" not in payload:
        answer = _ask(turn, agent, "theme.apply", payload, _THEME_TIMEOUT_S)
        if not answer:
            return dict(_THEME_UNANSWERED)
        try:
            parsed = json.loads(answer)
        except ValueError:
            return {"success": True, "text": answer}
        return parsed if isinstance(parsed, dict) else {"success": True, "text": answer}
    result, outcome = _ask_result(turn, agent, "theme.pick", payload, _THEME_PICK_TIMEOUT_S)
    if result is None:
        return {"timed_out": True} if outcome == "timed_out" else {"cancelled": True}
    if isinstance(result.get("picked"), dict):
        return {"success": True, "picked": result["picked"]}
    if isinstance(result.get("said"), str) and result["said"].strip():
        return {"said": result["said"].strip()}
    return {"cancelled": True}


def _tour(turn, agent, payload) -> str:
    """main's ``_tour_request``: probe once per session, then the full deadline or fail fast."""
    session_id = turn._approval_owner[1]
    with _lock:
        state = _tour_bridge.get(session_id)
    if state == "unanswered":
        return _TOUR_BRIDGE_UNAVAILABLE
    answer = _ask(turn, agent, "tour", payload, _TOUR_TIMEOUT_S if state == "answered" else _TOUR_PROBE_TIMEOUT_S)
    with _lock:
        if answer:
            _tour_bridge[session_id] = "answered"
        elif state != "answered" and not getattr(agent, "_interrupt_requested", False):
            _tour_bridge[session_id] = "unanswered"
    return answer or _TOUR_BRIDGE_UNAVAILABLE


def _setup_beat(turn, agent, payload):
    from session_rules.onboarding_flow import CARD_TIMEOUT_S
    result, _outcome = _ask_result(turn, agent, "setup_beat", payload, CARD_TIMEOUT_S)
    return result


def _ask(turn, agent, method, params, timeout):
    """One ``ValueResult`` server request to the session's attached viewers; "" when none answered."""
    return _ask_window(turn, agent, method, params, timeout)[0]


def _ask_window(turn, agent, method, params, timeout) -> tuple[str, bool]:
    """:func:`_ask`, and whether it stayed unanswered because no window shows the chat."""
    from gateway.session_server_requests import ask_window
    authority, session_id, _generation = turn._approval_owner
    live = authority.sessions.get(session_id)
    if live is None:
        return "", False
    # Automatic window requests (reads, a preview click, the tour) are not handed to a reconnecting
    # viewer again: a second delivery would repeat the action.
    return ask_window(live.event_stream, session_id, method, dict(params), timeout=timeout,
                      cancelled=lambda: window_request_stopped(agent))


def _publish_page(turn, agent, event, payload):
    """A preview open or close, which only a window showing the chat carries out. It is asked first (a claim
    changes nothing), so the agent is not told of a page that nobody opened, nor that a page closed which
    asked to stay. An app too old to say gets the plain event, as before."""
    if event in _PAGE_EVENTS:
        from gateway.session_controls import _profile_label
        chat = {"room_id": "", "profile": _profile_label(turn._approval_owner[0].profile_id)}
        claimed, not_shown = _ask_window(turn, agent, "preview.tab", {**chat, "action": "claim"}, _CLAIM_TIMEOUT_S)
        if not_shown:
            raise RuntimeError(NOT_SHOWN_MESSAGE)
        if claimed == "reports" and event == "preview.close":
            closed = json.loads(_ask(turn, agent, "preview.tab", {**payload, **chat, "action": "close"},
                                     _PREVIEW_ACTION_TIMEOUT_S) or "null")
            if closed:
                if not closed.get("success"):
                    raise RuntimeError(str(closed.get("error")))
                return True
    return turn._publish_execution(event, payload)


def _read_block(turn, agent, method, timeout, room=None):
    def read(start=None, count=None):
        params = {k: v for k, v in (("start", start), ("count", count)) if v is not None}
        if room is not None:
            return room.read(params, timeout)
        answer, not_shown = _ask_window(turn, agent, method, params, timeout)
        return _NOT_SHOWN_ANSWER if not_shown else answer
    return read


def _preview_action(turn, agent, payload, room=None) -> str:
    """main's ``_preview_action_request`` ladder: a short probe until the renderer has answered once,
    then the full deadline; an unanswered probe fails fast for a cooldown instead of stacking waits."""
    session_id = turn._approval_owner[1]
    now = time.monotonic()
    with _lock:
        bridge = _preview_bridge.setdefault(session_id, {})
        state = bridge.get("state")
        if state == "unanswered" and now < bridge.get("retry_at", 0):
            return _PREVIEW_ACTION_BRIDGE_UNAVAILABLE
        if state == "unanswered":
            bridge["retry_at"] = now + _PREVIEW_ACTION_REPROBE_COOLDOWN_S
    timeout = _PREVIEW_ACTION_TIMEOUT_S if state == "answered" else _PREVIEW_ACTION_PROBE_TIMEOUT_S
    if room is not None:
        answer = room.act(payload, timeout)
    else:
        answer, not_shown = _ask_window(turn, agent, "preview.act", payload, timeout)
        answer = _NOT_SHOWN_ANSWER if not_shown else answer
    with _lock:
        if answer:
            bridge["state"] = "answered"
        elif bridge.get("state") != "answered" and not window_request_stopped(agent):
            bridge["state"] = "unanswered"
            bridge["retry_at"] = time.monotonic() + _PREVIEW_ACTION_REPROBE_COOLDOWN_S
    return answer or _PREVIEW_ACTION_BRIDGE_UNAVAILABLE


def wire(turn, agent):
    """Install the window bridges for one local-viewer turn; returns the registry key to release."""
    owner = getattr(turn, "_approval_owner", None)
    if owner is None:
        return None
    try:
        _install_emitter()
        _install_process_sinks()
        _install_connection_hook()
        _install_workspace_hook()
    except Exception:  # health: allow BLE001 -- the window bridges are optional; the turn must run
        logger.warning("Desktop UI sink install failed", exc_info=True)
    key = str(getattr(turn._ctx, "session_id", "") or owner[1])
    room = room_windows.for_turn(turn, agent)
    publish = room.publish if room else lambda event, payload: _publish_page(turn, agent, event, payload)
    process_key = str(getattr(turn._ctx, "session_key", "") or "")
    with _lock:
        _turns[key] = publish
        _workspace_routes[key] = (owner[0], owner[1], process_key, publish)
        if process_key:
            _process_routes[process_key] = (owner[0], owner[1])
    agent.read_terminal_callback = _read_block(turn, agent, "terminal.read", _TERMINAL_READ_TIMEOUT_S)
    agent.read_preview_callback = _read_block(turn, agent, "preview.read", _PREVIEW_READ_TIMEOUT_S, room)
    agent.drive_preview_callback = lambda payload: _preview_action(turn, agent, dict(payload or {}), room)
    agent.read_window_below_callback = lambda: _ask(turn, agent, "window.read", {}, _WINDOW_READ_TIMEOUT_S)
    agent.theme_callback = lambda payload: _theme(turn, agent, dict(payload or {}))
    agent.tour_callback = lambda payload: _tour(turn, agent, dict(payload or {}))
    agent.setup_beat_callback = lambda payload: _setup_beat(turn, agent, dict(payload or {}))
    # Fire-and-forget: the tool thread waits on its own operation; the card answers by op_id.
    agent.connection_callback = lambda payload: publish("connection.request", dict(payload)) and None
    return key, publish


def release(token) -> None:
    """Drop this turn's routing entry, unless a newer turn of the same session already replaced it."""
    if not token:
        return
    key, publish = token
    with _lock:
        if _turns.get(key) is publish:
            _turns.pop(key, None)
        if (_workspace_routes.get(key) or (None,) * 4)[3] is publish:
            _workspace_routes.pop(key, None)
