"""Desktop window bridges for a local viewer's turn on the session authority.

A GUI session is offered the ``desktop_ui`` tools; on the authority their emitter, GUI callbacks
and process-registry sinks must reach the session's viewers, and be released with the turn.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from gateway import local_desktop_ui, local_viewer_events, session_server_requests
from gateway.session_context import clear_session_vars, set_session_vars
from tools import desktop_ui
from terminal_backends.process_registry import process_registry

_ANSWERS = {
    "preview.read": {"value": "page text"},
    "terminal.read": {"value": "tick 1\ntick 2"},
    "window.read": {"value": json.dumps({"app": "Finder"})},
    "preview.act": {"value": json.dumps({"success": True, "acted": "clicked a"})},
    "tour": {"value": json.dumps({"success": True})},
    "theme.apply": {"value": json.dumps({"applied": {"accent": "violet"}})},
    "theme.pick": {"picked": {"accent": "violet"}},
    "setup_beat": {"choice": "next"},
    "preview.tab": {"value": "claimed"},
}


class _Fanout:
    """A viewer that answers every request it knows, unless told to stay silent."""

    def __init__(self, requests, silent):
        self.requests, self.silent = requests, silent

    # The window shows another chat: it declines whatever is asked of a chat's own window.
    elsewhere = False
    viewer = object()

    def transports(self):
        return [self.viewer]

    def write(self, frame, **_kw):
        self.requests.append(frame)
        if self.elsewhere:
            session_server_requests.resolve(
                {"id": frame["id"], "error": {"code": 4404, "message": "not shown"}}, transport=self.viewer)
            return True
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
                          requests=requests, silent=silent, viewer=stream.fanout)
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


def test_the_agent_hears_that_its_chat_is_not_on_screen(window):
    window.viewer.elsewhere = True
    local_viewer_events.wire(window.turn, window.agent)
    for told in (_emit("preview.open", {"url": "https://example.com"}), _emit("preview.close", {"url": ""}),
                 window.agent.drive_preview_callback({"action": "elements"}), window.agent.read_preview_callback()):
        assert "open this chat in the Desktop app" in json.loads(told)["error"]
    assert not window.published
    # Shown again: the next action goes through at once, with no cooldown for an app that is too old.
    window.viewer.elsewhere = False
    assert json.loads(window.agent.drive_preview_callback({"action": "click"}))["success"] is True


def test_a_close_reports_the_page_that_asked_to_stay(window, monkeypatch):
    local_viewer_events.wire(window.turn, window.agent)
    # An older app only claims: it gets the event, as before.
    assert json.loads(_emit("preview.close", {"url": ""})) == {"success": True}
    assert window.published == [("preview.close", {"url": ""})]
    answers = {"claim": "reports", "close": json.dumps({"success": False, "error": "asked to stay"})}
    monkeypatch.setattr(local_desktop_ui, "_ask_window",
                        lambda turn, agent, method, params, timeout: (answers[params["action"]], False))
    assert "asked to stay" in json.loads(_emit("preview.close", {"url": ""}))["error"]
    answers["close"] = json.dumps({"success": True})
    assert json.loads(_emit("preview.close", {"url": ""})) == {"success": True}
    assert len(window.published) == 1


def test_set_theme_applies_and_picks(window):
    local_viewer_events.wire(window.turn, window.agent)
    assert window.agent.theme_callback({"accent": "violet"}) == {"applied": {"accent": "violet"}}
    assert window.agent.theme_callback({"picker": "accent"}) == {"success": True, "picked": {"accent": "violet"}}


@pytest.mark.parametrize(("answer", "result"), [
    ("", {"success": False, "error": "No Hermes Desktop window answered the theme request."}),
    ("{bad", {"success": True, "text": "{bad"}),
    ("null", {"success": True, "text": "null"}),
    ("[]", {"success": True, "text": "[]"}),
])
def test_an_apply_answer_that_is_not_a_json_object_still_reaches_the_model(window, monkeypatch, answer, result):
    monkeypatch.setattr(local_desktop_ui, "_ask", lambda turn, agent, method, params, timeout: answer)
    local_viewer_events.wire(window.turn, window.agent)
    assert window.agent.theme_callback({"accent": "violet"}) == result


def test_tour_fails_fast_once_no_window_answered(window, monkeypatch):
    monkeypatch.setattr(local_desktop_ui, "_TOUR_PROBE_TIMEOUT_S", 0.3)
    window.silent.add("tour")
    local_viewer_events.wire(window.turn, window.agent)
    assert "No Hermes Desktop window answered the tour" in window.agent.tour_callback({"action": "start"})
    sent = len(window.requests)
    assert "No Hermes Desktop window answered the tour" in window.agent.tour_callback({"action": "start"})
    assert len(window.requests) == sent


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


@pytest.mark.parametrize("other", ["desktop", None])
def test_a_chat_that_only_phones_show_gets_a_link_instead_of_a_card(window, monkeypatch, other):
    from agent.inline_tool_executors import _manage_catalog, _manage_connections
    from hermes_cli import plugin_catalog
    from tests.tools.test_connectors_catalog import _entry
    from tests.tools.test_connectors_managed import GatewayFake
    from tools.connectors import live, managed, operation
    from tools.connectors.gateway import config
    from tools.connectors.turn import CARD, LINK, agent_connection_surface

    gmail = GatewayFake()
    monkeypatch.setattr(live, "_open", {})
    monkeypatch.setattr(operation, "OPERATION_DEADLINE_SECONDS", 2)
    monkeypatch.setattr(managed, "managed_client", lambda **_kw: gmail)
    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(plugin_catalog, "load_catalog_live", lambda: [_entry("blender")])
    authority, chat = window.turn._approval_owner[0], window.turn._approval_owner[0].sessions["canon"]
    authority.events, chat.subscribers = {}, {}
    window.agent.platform = "desktop"

    def attach(name, kind):
        authority.events[name] = SimpleNamespace(client_identity=kind and {"name": name, "kind": kind})
        chat.subscribers[name] = SimpleNamespace(transport_id=name)

    def ask(tool, args):
        return json.loads(tool(window.agent, args, SimpleNamespace(tool_call_id="call-1")))

    connect = {"action": "connect", "connectors": ["gmail"]}
    local_viewer_events.wire(window.turn, window.agent)
    assert agent_connection_surface(window.agent) == CARD  # nobody attached
    attach("phone", "mobile")
    attach("second-phone", "mobile")
    assert ask(_manage_connections, connect)["targets"][0]["connect_url"] == "https://connect.example/gmail/1"
    assert "error" in ask(_manage_catalog, {"action": "install", "items": [{"kind": "plugin", "id": "blender"}]})
    found = ask(_manage_catalog, {"action": "search", "kind": "plugin"})
    assert [row["id"] for row in found["results"]] == ["blender"]  # reads only, so it needs no card
    assert window.published == [] and live._open == {}
    assert agent_connection_surface(window.agent) == LINK

    attach("other", other)
    gmail.flips = {"gmail": 1}
    window.turn._publish_execution = lambda kind, _payload: window.published.append(kind) or chat.subscribers.pop("phone")
    answer = ask(_manage_connections, connect)["targets"][0]
    assert window.published == ["connection.request"]
    assert answer["state"] == "connected" and "connect_url" not in answer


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
