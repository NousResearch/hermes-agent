"""An approval card for a remote worker names that worker, never the viewer's own computer."""
import json
import re
import threading
from types import SimpleNamespace

import pytest

from agent import placement_registry
from agent.placement_provider import PlacementHandle, PlacementPlan
from agent.subagents import placement
from agent.subagents.child_run import _ChildRun
from approval import context as approval_context
from approval import gate
from approval.boundary import boundary_facts
from gateway import session_context
from tests.agent.test_placement_provider import _DummyPlacementProvider
from tests.agent.test_terminal_approval_batch import _agent, _call
from tests.tools.test_user_device_named_devices import _FakeProvider, _FakeRoute
from tools import terminal_tool
from tools.builtin.files import state as file_state
from tools.user_device.binding import bind_turn_route, unbind_turn_route
from tools.user_device.dispatch import device_dispatch
from tools.user_device.routes import CallGrant, current_call

COMMAND = "rm -rf ./build"
KEY = "worker-card"


@pytest.fixture
def cards(monkeypatch, tmp_path):
    """Every card the real gate draws, each answered with a denial (nothing ever runs)."""
    for name in ("HERMES_CRON_SESSION", "HERMES_YOLO_MODE", "HERMES_INTERACTIVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", KEY)
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(approval_context, "_get_approval_config", lambda: {"mode": "manual", "timeout": 60})
    monkeypatch.setitem(gate._gateway_notify_cbs, KEY, lambda data: None)
    drawn = []
    monkeypatch.setattr(gate, "_await_gateway_decision", lambda key, cb, data, **kw: drawn.append(data) or {
        "choice": "deny", "resolved": True})
    placement_registry._reset_for_tests()
    placement._reset_placed_state_for_tests()
    viewer = bind_turn_route("chat", _FakeRoute("viewer-laptop", grant_scope="once"))
    yield drawn
    unbind_turn_route(viewer)
    placement_registry._reset_for_tests()
    placement._reset_placed_state_for_tests()


def _guard(args, kwargs):
    plan = terminal_tool._plan_execution(
        args["command"], task_id=kwargs["task_id"], timeout=10, background=False, _host_local=False)
    assert plan.env_type == "device"  # guards, backends and allowlist scopes keep reading ``device``
    assert terminal_tool._check_all_guards(args["command"], plan.env_type)["approved"] is False
    return "denied"


def _on_device(name, call=_guard):
    if name != "user":
        placement_registry.register_provider(_FakeProvider(
            devices=[{"id": name}], routes={name: _FakeRoute(name, grant_scope="once")}))
    assert device_dispatch("terminal", {"device": name, "command": COMMAND}, {"task_id": "chat"}, "tc", call) == "denied"


def _in_placed_child(worker, conversation):
    """Run *conversation* as the turn of a child placed on *worker*, through the real child runner."""
    route = _FakeRoute("untrusted-descriptor-id", os_name="linux")
    handle = PlacementHandle(enrolled_target_id=f"device:{worker}", route=route, remote_cwd="/remote/work")
    child = SimpleNamespace(
        session_id="child", _placement_plan=PlacementPlan(target_id=handle.enrolled_target_id),
        _placement_provider=_DummyPlacementProvider("rw", acquire_fn=lambda *a: handle), _delegate_resume=None,
        _interrupt_requested=False, tool_progress_callback=None, tools=[], valid_tool_names=set(),
        enabled_toolsets=["file", "terminal"], disabled_toolsets=[],
        run_conversation=lambda task_id, **kw: conversation(task_id) or {"completed": True})
    run = _ChildRun(child, SimpleNamespace(session_id="chat", _current_task_id="chat"), 0, "inspect", "sa-card", None)
    run.seed_workspace()
    try:
        result, error, _ = run.await_child()
        assert result and not error
    finally:
        placement.release_placed_workspace(run)


def _assert_names(card, worker, runs_on):
    assert card["runs_on"] == runs_on
    assert re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", runs_on)  # Desktop drops any other ``runs_on``
    assert "boundary" not in card
    assert card["description"].startswith(f"[machine: {worker}] ")


def test_each_named_worker_is_named_on_its_own_card(cards):
    _on_device("build-box")
    _on_device("local")  # a worker's name is never read as the backend of that name
    _assert_names(cards[0], "build-box", "build-box-remote-worker")
    _assert_names(cards[1], "local", "local-remote-worker")


def test_viewers_own_computer_card_is_unchanged(cards):
    _on_device("user")
    [card] = cards
    assert card["runs_on"] == "device" and card["boundary"] == boundary_facts("device", live="verified")
    assert not card["description"].startswith("[machine:")


def test_placed_child_card_names_its_worker(cards):
    _in_placed_child("gpu-box", lambda task_id: device_dispatch(
        "terminal", {"command": COMMAND}, {"task_id": task_id}, "tc", _guard) and None)
    [card] = cards
    _assert_names(card, "gpu-box", "gpu-box-remote-worker")


def test_script_card_names_the_worker(cards):
    def script(args, kwargs):
        assert gate.check_execute_code_guard("print(1)", "device")["approved"] is False
        return "denied"
    _on_device("build-box", script)
    _on_device("user", script)
    _assert_names(cards[0], "build-box", "build-box-remote-worker")
    assert cards[1]["runs_on"] == "device" and cards[1]["boundary"]["host"] == "device"


def test_a_route_that_is_not_the_viewers_and_has_no_name_gets_the_generic_text(cards):
    token = current_call.set(CallGrant("g", route=_FakeRoute("anything"), owner_task_id="chat"))
    try:
        assert gate.check_dangerous_command(COMMAND, "device")["approved"] is False
    finally:
        current_call.reset(token)
    [card] = cards
    _assert_names(card, "a remote worker", "remote-worker")


def test_enrolled_name_is_bounded_and_carries_no_control_characters(cards):
    with file_state.bind_target_id("device:evil\nbox\x1b (x) " + "a" * 200):
        gate.check_dangerous_command(COMMAND, "device")
    with file_state.bind_target_id("device:\u30d3\u30eb\u30c9"):  # nothing Desktop can draw: generic there
        gate.check_dangerous_command(COMMAND, "device")
    _assert_names(cards[0], "evilbox (x) " + "a" * 38, "evilbox-x-" + "a" * 38 + "-remote-worker")
    _assert_names(cards[1], "\u30d3\u30eb\u30c9", "remote-worker")


def test_placed_childs_terminal_batch_uses_the_prepared_answer_and_names_the_worker(cards, monkeypatch):
    """The desktop batch prepares consent before dispatch: it must ask about the machine the calls are
    bound to, and the prepared answer must be the one execution uses (no second card)."""
    read = session_context.get_session_env
    monkeypatch.setattr(session_context, "get_session_env", lambda name, *default: (
        "desktop" if name == "HERMES_SESSION_SOURCE" else read(name, *default)))
    agent, messages = _agent(), []
    agent._flush_messages_to_session_db = lambda *a, **kw: True
    calls = [_call("one", "rm -rf ./one"), _call("two", "rm -rf ./two")]
    _in_placed_child("gpu-box", lambda task_id: agent._execute_tool_calls(
        SimpleNamespace(tool_calls=calls), messages, task_id))
    assert [json.loads(row["content"])["status"] for row in messages] == ["blocked", "blocked"]
    # The third card is the batch's own rule: a denied command makes it ask again for the later ones.
    assert [card["command"] for card in cards] == ["rm -rf ./one", "rm -rf ./two", "rm -rf ./two"]
    for card in cards:
        _assert_names(card, "gpu-box", "gpu-box-remote-worker")


def test_batch_leaves_a_hook_added_named_device_to_the_live_guard(cards):
    from agent.terminal_approval_batch import _TerminalSlot

    batch = SimpleNamespace(cancelled=threading.Event(), task_id="chat", agent=SimpleNamespace(
        _interrupt_requested=False, session_id="chat"))
    slot = _TerminalSlot(batch, None, 0)
    slot.release.set()
    slot.prepare(SimpleNamespace(call_id="c", args={"command": COMMAND, "device": "build-box"}))
    assert cards == [] and slot.decision is None and slot.ready.is_set()
