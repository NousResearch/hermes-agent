"""A group-chat member's ``desktop_preview``: the window showing the group chat acts, or the bot gets an error.

A member's session is hidden and no window attaches to it, so a preview event published there reached
nobody while the tool still answered success (#172695).
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from gateway import local_desktop_ui, local_viewer_events, session_policy, session_server_requests
from gateway.session_context import clear_session_vars, set_session_vars
from gateway.session_events import SessionEvents
from tools import desktop_ui
from tools.preview_tool import _handle_preview
from tui_gateway import server, server_requests


class _Window:
    """A connected Desktop window; it acts only for the group chat it has open."""

    closed = False

    def __init__(self, room=None, owner="uid:1"):
        self.room, self.frames = room, []
        self.authority_connection = SimpleNamespace(
            authority=None, host_scoped=True,
            actor=SimpleNamespace(subject=owner, capabilities=frozenset({"session:respond"})))

    def write(self, frame, **_kw):
        self.frames.append(frame)
        shown = frame["params"].get("room_id") == self.room
        answer = ({"result": {"value": json.dumps({"success": True})}} if shown
                  else {"error": {"code": 4404, "message": "not shown"}})
        session_server_requests.resolve({"id": frame["id"], **answer}, session_ok=lambda *_: False, transport=self)
        return True


@pytest.fixture
def turn(monkeypatch, tmp_path):
    """One turn on the real event stream, no viewer attached; ``turn.windows`` are the owner's."""
    monkeypatch.setattr(local_desktop_ui, "_turns", {})
    monkeypatch.setattr(local_desktop_ui, "_emitter_installed", False)
    monkeypatch.setattr(desktop_ui, "_emit", None)
    windows = set()
    monkeypatch.setattr(server, "_live_transports", windows)
    monkeypatch.setattr(server_requests, "_answering_clients", windows)
    stream = SessionEvents()
    live = SimpleNamespace(event_stream=stream, source=SimpleNamespace(user_id="hosted-owner:stamp"))
    rows = SimpleNamespace(get=lambda _sid: SimpleNamespace(title="Group: room-1", source="bot_room"))
    authority = SimpleNamespace(sessions={"member": live}, profile_id=str(tmp_path),
                                persistence=SimpleNamespace(sessions=rows, hosted_rooms=SimpleNamespace(
                                    # A member of another profile than the room's: its own user id is a stamp.
                                    transport_binding=lambda _sid: json.dumps({"owner": "uid:1"}))))
    runner = SimpleNamespace(
        _ctx=SimpleNamespace(session_id="member", session_key="k"), _approval_owner=(authority, "member", 1),
        _publish_execution=lambda kind, payload: stream.publish("member", payload, event_type=kind))
    tokens = set_session_vars(session_id="member")

    def start(source):
        policy = SimpleNamespace(source=source, cwd="/work")
        monkeypatch.setattr(session_policy, "active_policy", lambda: policy)
        monkeypatch.setattr(local_viewer_events, "show_reasoning", lambda _turn: False)
        monkeypatch.setattr(local_viewer_events, "_config_default_launch", lambda: False)
        monkeypatch.setattr("gateway.session_usage.seed_compression_count", lambda *_: None)
        start.agent = SimpleNamespace(_interrupt_requested=False)
        local_viewer_events.wire(runner, start.agent)
        return windows

    yield start
    clear_session_vars(tokens)


def _open():
    return json.loads(_handle_preview({"action": "open", "url": "./page.html"}))


def _asked(window):
    """What *window* was asked to do; a claim changes nothing."""
    return [frame["method"] for frame in window.frames if frame["params"].get("action") != "claim"]


def test_the_window_showing_the_group_chat_opens_the_members_page(turn):
    shows, elsewhere, stranger = _Window("room-1"), _Window("room-2"), _Window("room-1", owner="uid:2")
    turn("bot_room").update({shows, elsewhere, stranger})
    assert _open()["success"] is True
    params = shows.frames[-1]["params"]
    assert (params["action"], params["url"], params["cwd"], params["room_id"]) == ("open", "./page.html", "/work", "room-1")
    # Reading and clicking in that page reach the same window.
    assert turn.agent.read_preview_callback() and turn.agent.drive_preview_callback({"action": "elements"})
    assert _asked(shows) == ["preview.tab", "preview.read", "preview.act"]
    assert stranger.frames == []  # another person's window never sees the file name


def test_of_two_windows_showing_the_group_chat_one_acts_and_keeps_the_page(turn):
    windows = [_Window("room-1"), _Window("room-1")]
    turn("bot_room").update(windows)
    assert _open()["success"] is True
    assert turn.agent.drive_preview_callback({"action": "click", "ref": "e1"})
    assert turn.agent.read_preview_callback()
    assert sorted(map(_asked, windows)) == [[], ["preview.tab", "preview.act", "preview.read"]]


@pytest.mark.parametrize("source", ["bot_room", "gui"])
def test_an_open_no_window_took_is_an_error(turn, source):
    turn(source).add(_Window("another-room"))
    answer = _open()
    assert "success" not in answer
    assert "no Hermes Desktop window is showing this" in answer["error"]
