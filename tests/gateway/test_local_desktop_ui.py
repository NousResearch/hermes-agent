"""Desktop window bridges for a local viewer's turn on the session authority.

A GUI session is offered the ``desktop_ui`` tools; on the authority their emitter, GUI callbacks
and process-registry sinks must reach the session's viewers, and be released with the turn.
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from gateway import local_desktop_ui, local_viewer_events, session_server_requests
from gateway.session_context import clear_session_vars, set_session_vars
from tools import desktop_ui
from terminal_backends.process_registry import process_registry
from tui_gateway.server_requests import NOT_SHOWN_MESSAGE
from tui_gateway.transport import FanoutTransport

_NOT_SHOWN = json.dumps({"success": False, "error": NOT_SHOWN_MESSAGE})

_ANSWERS = {
    "preview.read": {"value": "page text"},
    "terminal.read": {"value": "tick 1\ntick 2"},
    "window.read": {"value": json.dumps({"app": "Finder"})},
    "preview.act": {"value": json.dumps({"success": True, "acted": "clicked a"})},
    "tour": {"value": json.dumps({"success": True})},
    "theme.apply": {"value": json.dumps({"applied": {"accent": "violet"}})},
    "theme.pick": {"picked": {"accent": "violet"}},
    "setup_beat": {"choice": "next"},
}


class _Fanout:
    """A viewer that answers every request it knows, unless told to stay silent."""

    def __init__(self, requests, silent):
        self.requests, self.silent = requests, silent

    def transports(self):
        return [object()]

    def write(self, frame, *, on_recipients):
        on_recipients(self.transports())
        self.requests.append(frame)
        if frame.get("method") in _ANSWERS and frame["method"] not in self.silent:
            session_server_requests.resolve({"id": frame["id"], "result": _ANSWERS[frame["method"]]})
        return True


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setattr(local_desktop_ui, "_turns", {})
    monkeypatch.setattr(local_desktop_ui, "_preview_bridge", {})
    monkeypatch.setattr(local_desktop_ui, "_tour_bridge", {})
    monkeypatch.setattr(local_desktop_ui, "_process_routes", {})
    monkeypatch.setattr(local_desktop_ui, "_emitter_installed", False)
    monkeypatch.setattr(local_desktop_ui, "_process_sinks_installed", False)
    from tools.connectors.operation import ConnectionOperation
    monkeypatch.setattr(ConnectionOperation, "on_change", None)
    monkeypatch.setattr(desktop_ui, "_emit", None)
    monkeypatch.setattr(process_registry, "on_output", None)
    monkeypatch.setattr(process_registry, "on_close", None)

    published, streamed, requests, silent = [], [], [], set()
    stream = SimpleNamespace(
        fanout=_Fanout(requests, silent),
        publish=lambda session_id, payload, *, event_type: streamed.append((session_id, event_type, payload)))
    from hermes_constants import get_hermes_home
    authority = SimpleNamespace(sessions={"canon": SimpleNamespace(event_stream=stream)}, profile_id=str(get_hermes_home()))
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(session_id="phys", session_key="agent:main:local:dm:1"),
        _approval_owner=(authority, "canon", 1),
        _publish_execution=lambda kind, payload: published.append((kind, payload)) or True)
    agent = SimpleNamespace(_interrupt_requested=False)
    tokens = set_session_vars(session_id="phys")
    yield SimpleNamespace(turn=turn, agent=agent, published=published, streamed=streamed,
                          requests=requests, silent=silent)
    clear_session_vars(tokens)


def _emit(event, payload):
    return desktop_ui.emit_or_error(event, payload, "failed: ", "desktop only", {"success": True})


def test_window_events_reach_the_turns_stream(window):
    sinks = local_viewer_events.wire(window.turn, window.agent)
    assert json.loads(_emit("preview.open", {"url": "https://example.com"})) == {"success": True}
    assert window.published[-1] == ("preview.open", {"url": "https://example.com"})
    local_viewer_events.restore(window.agent, sinks)
    assert "failed: " in _emit("preview.open", {"url": "https://example.com"})


def test_gui_reads_are_server_requests_to_the_session_viewers(window):
    local_viewer_events.wire(window.turn, window.agent)
    assert window.agent.read_preview_callback() == "page text"
    assert window.agent.read_terminal_callback(start=0, count=2) == "tick 1\ntick 2"
    assert json.loads(window.agent.read_window_below_callback()) == {"app": "Finder"}
    assert json.loads(window.agent.drive_preview_callback({"action": "click"}))["success"] is True
    terminal = next(f for f in window.requests if f["method"] == "terminal.read")
    assert terminal["params"] == {"session_id": "canon", "start": 0, "count": 2}


def test_set_theme_applies_and_picks(window):
    local_viewer_events.wire(window.turn, window.agent)
    assert window.agent.theme_callback({"accent": "violet"}) == {"applied": {"accent": "violet"}}
    assert window.agent.theme_callback({"picker": "accent"}) == {"success": True, "picked": {"accent": "violet"}}


def test_tour_fails_fast_once_no_window_answered(window, monkeypatch):
    monkeypatch.setattr(local_desktop_ui, "_TOUR_PROBE_TIMEOUT_S", 0.3)
    window.silent.add("tour")
    local_viewer_events.wire(window.turn, window.agent)
    assert "No Hermes Desktop window answered the tour" in window.agent.tour_callback({"action": "start"})
    sent = len(window.requests)
    assert "No Hermes Desktop window answered the tour" in window.agent.tour_callback({"action": "start"})
    assert len(window.requests) == sent


class _Viewers:
    """Two attached viewers; each request pops one ``plan`` step of (viewer index, None for a
    stranger, or "close" for viewer 1 leaving; a result dict or an error code)."""

    class _Viewer:
        closed = False

    def __init__(self):
        self.viewers, self.plan = [self._Viewer(), self._Viewer()], []

    def transports(self):
        return list(self.viewers)

    def write(self, frame, *, on_recipients):
        on_recipients(list(self.viewers))  # the fanout's contract: recipients are recorded before any reply
        for who, answer in self.plan.pop(0):
            if who == "close":
                self.viewers[1].closed = True
                continue
            reply = {"result": answer} if isinstance(answer, dict) else {"error": {"code": answer, "message": "no"}}
            session_server_requests.resolve({"id": frame["id"], **reply},
                                            transport=object() if who is None else self.viewers[who])
        return True


@pytest.fixture
def viewers(window):
    fanout = _Viewers()
    window.turn._approval_owner[0].sessions["canon"].event_stream.fanout = fanout
    local_viewer_events.wire(window.turn, window.agent)
    return fanout


def test_every_window_declining_not_shown_says_so_without_poisoning_the_bridges(window, viewers):
    shown = {"value": json.dumps({"success": True})}
    viewers.plan = [[(0, 4404), (0, 4404), (1, 4404)], [(1, shown)], [(0, 4404), (1, 4404)], [(1, shown)]]
    assert window.agent.drive_preview_callback({"action": "click"}) == _NOT_SHOWN
    assert json.loads(window.agent.drive_preview_callback({"action": "click"}))["success"] is True
    assert window.agent.tour_callback({"action": "start"}) == _NOT_SHOWN
    assert json.loads(window.agent.tour_callback({"action": "start"}))["success"] is True


def test_not_shown_is_said_only_when_no_viewer_answered(window, viewers):
    viewers.plan = [[(0, 4404), (1, -32601)], [(None, 4404), (0, -32601), (1, -32601)], [(0, 4404), (1, {"value": ""})]]
    assert window.agent.read_preview_callback() == _NOT_SHOWN
    assert window.agent.read_preview_callback() == ""  # a stranger's NOT_SHOWN counts for nothing
    assert window.agent.read_preview_callback() == ""


def test_not_shown_then_the_last_viewer_leaving_says_so(window, viewers):
    events = window.turn._approval_owner[0].sessions["canon"].event_stream
    viewers.plan = [[(0, 4404)], [(0, 4404), ("close", None)]]
    ask = session_server_requests.ask_viewer
    assert ask(events, "canon", "preview.read", {}, cancelled=lambda: True, timeout=5, replay=False) == ""
    assert ask(events, "canon", "preview.read", {}, timeout=5, replay=False) == _NOT_SHOWN


class _NotShowing:
    """A Desktop window that does not show the chat: it declines every request with 4404."""
    closed = False

    def write(self, obj):
        session_server_requests.resolve({"id": obj["id"], "error": {"code": 4404, "message": "no"}}, transport=self)
        return True

    def close(self):
        pass


def test_a_viewer_swapped_in_during_dispatch_is_counted_as_a_recipient(window):
    old, new = _NotShowing(), _NotShowing()

    class _Swapping(FanoutTransport):
        def write(self, obj, **kw):  # the window reloads after the ask saw it, before the frame goes out
            self.detach(old)
            self.attach(new)
            return super().write(obj, **kw)

    window.turn._approval_owner[0].sessions["canon"].event_stream.fanout = _Swapping(old)
    local_viewer_events.wire(window.turn, window.agent)
    started = time.monotonic()
    assert window.agent.drive_preview_callback({"action": "click"}) == _NOT_SHOWN
    assert time.monotonic() - started < 2
    assert local_desktop_ui._preview_bridge["canon"]["state"] == "answered"


@pytest.mark.parametrize("method", ["sudo", "secret"])
def test_a_credential_prompt_no_window_shows_reads_empty_not_the_window_refusal(window, method):
    events = window.turn._approval_owner[0].sessions["canon"].event_stream
    events.fanout = FanoutTransport(_NotShowing())
    assert session_server_requests.ask_viewer(events, "canon", method, {}, timeout=5) == ""


def test_background_process_output_follows_its_session_after_the_turn(window):
    sinks = local_viewer_events.wire(window.turn, window.agent)
    local_viewer_events.restore(window.agent, sinks)
    proc = SimpleNamespace(id="proc_1", session_key="agent:main:local:dm:1")
    process_registry.on_output(proc, "tick 1\n")
    process_registry.on_close(proc, "proc_1")
    assert window.streamed == [
        ("canon", "agent.terminal.output", {"process_id": "proc_1", "chunk": "tick 1\n"}),
        ("canon", "terminal.close", {"process_id": "proc_1"})]


def test_restore_puts_the_agents_callbacks_back(window):
    sinks = local_viewer_events.wire(window.turn, window.agent)
    local_viewer_events.restore(window.agent, sinks)
    for attr in local_desktop_ui.CALLBACK_ATTRS:
        assert getattr(window.agent, attr) is None
    assert local_desktop_ui._turns == {}


def test_the_connection_card_opens_and_updates_on_the_owning_session(window, monkeypatch):
    from tools.connectors import live
    from tools.connectors.contract import Actor, TargetState
    from tools.connectors.operation import ConnectionOperation, Target

    monkeypatch.setattr(live, "_open", {})
    local_viewer_events.wire(window.turn, window.agent)
    operation = ConnectionOperation([Target("linear", "mcp", "install")], session_key="agent:main:local:dm:1")
    live.open(operation)
    assert window.agent.connection_callback(operation.request_payload()) is None
    assert window.published[-1][0] == "connection.request"
    assert window.published[-1][1]["op_id"] == operation.op_id
    operation.transition("linear", TargetState.skipped, Actor.user)
    session_id, event_type, payload = window.streamed[-1]
    assert (session_id, event_type) == ("canon", "connection.update")
    assert payload["owner"] == {"type": "session", "session_id": "canon"}
    assert payload["targets"][0]["state"] == "skipped"


def test_connection_updates_reach_the_owner_in_either_install_order(window, monkeypatch):
    """The sidecar's hook may be installed after ours; an operation of another profile with the same route is not ours."""
    from tools.connectors import live
    from tools.connectors.contract import Actor, TargetState
    from tools.connectors.operation import ConnectionOperation, Target

    monkeypatch.setattr(live, "_open", {})
    local_viewer_events.wire(window.turn, window.agent)
    sidecar = []
    ConnectionOperation.on_change = staticmethod(lambda operation, change, snapshot: sidecar.append(operation.op_id))
    local_viewer_events.wire(window.turn, window.agent)
    ours = ConnectionOperation([Target("linear", "mcp", "install")], session_key="agent:main:local:dm:1")
    live.open(ours)
    ours.transition("linear", TargetState.skipped, Actor.user)
    assert window.streamed[-1][1] == "connection.update" and sidecar == []
    other = ConnectionOperation([Target("linear", "mcp", "install")], session_key="agent:main:local:dm:1")
    other.profile_key = "another-profile"
    count = len(window.streamed)
    other.transition("linear", TargetState.skipped, Actor.user)
    assert len(window.streamed) == count and sidecar == [other.op_id]
