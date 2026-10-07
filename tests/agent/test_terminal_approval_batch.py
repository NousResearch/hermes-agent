"""Desktop batches publish consent together, never shell effects together."""

import concurrent.futures
import json
import queue
import threading
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from run_agent import AIAgent
from gateway.session_context import clear_session_vars
from approval import gate as approval
from tools.context import propagate_context_to_thread


def _call(call_id, command, **extra):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
        name="terminal", arguments=json.dumps({"command": command, **extra})))


def test_mixed_batch_prepares_the_requested_backend(monkeypatch):
    from agent.terminal_approval_batch import _TerminalSlot
    from tools import terminal_tool

    batch = SimpleNamespace(cancelled=threading.Event(), task_id="mixed", agent=SimpleNamespace(
        _interrupt_requested=False, session_id="mixed"))
    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: {"env_type": "ssh"})
    requests = []
    monkeypatch.setattr(terminal_tool, "_check_all_guards", lambda *key: requests.append(key))
    for index, target in enumerate(("agent", "user")):
        slot = _TerminalSlot(batch, None, index)
        slot.release.set()
        slot.prepare(SimpleNamespace(call_id=str(index), args={"command": "pwd", "device": target}))
    assert requests == [("pwd", "ssh", False), ("pwd", "device", False)]


def test_batch_card_says_a_disconnected_device_is_unavailable(monkeypatch):
    """Consent is prepared before device_dispatch checks the route: the card must not show the
    user's computer as reachable (or fall back to the agent's machine) when it is not connected."""
    from agent.terminal_approval_batch import _TerminalSlot
    from approval.boundary import boundary_facts
    from tools import terminal_tool

    batch = SimpleNamespace(cancelled=threading.Event(), task_id="gone", agent=SimpleNamespace(
        _interrupt_requested=False, session_id="gone"))
    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: {"env_type": "local"})
    seen = []
    monkeypatch.setattr(terminal_tool, "_check_all_guards", lambda cmd, env, host: seen.append(
        (env, boundary_facts(env)["availability"])))
    for index, target in enumerate(("agent", "user")):
        slot = _TerminalSlot(batch, None, index)
        slot.release.set()
        slot.prepare(SimpleNamespace(call_id=str(index), args={"command": "pwd", "device": target}))
    assert seen == [("local", "verified"), ("device", "unavailable")]


def _agent():
    from tools.terminal_tool import TERMINAL_SCHEMA
    from tools.builtin.files.tool import READ_FILE_SCHEMA
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[
            {"type": "function", "function": schema}
            for schema in (TERMINAL_SCHEMA, READ_FILE_SCHEMA)
        ]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        return AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1",
                       quiet_mode=True, skip_context_files=True, skip_memory=True, platform="desktop")


def test_a_batch_runs_beside_a_terminal_tool_held_from_before_the_context(monkeypatch):
    """A backend that outlives an update keeps its old ``terminal_tool`` and loads this batch module from the new
    files on its first tool call. That guard takes no ``approval_context`` and its schema offers none, so a call
    without context must reach it as before; a call that carries some still hands it over."""
    from agent.terminal_approval_batch import _TerminalSlot
    from tools import terminal_tool

    def held_guard(command, env_type, has_host_access=False):
        return {"approved": True, "command": command}

    def prepared(guard, **context):
        monkeypatch.setattr(terminal_tool, "_check_all_guards", guard)
        batch = SimpleNamespace(cancelled=threading.Event(), task_id="held", agent=SimpleNamespace(
            _interrupt_requested=False, session_id="held"))
        slot = _TerminalSlot(batch, None, 0)
        slot.release.set()
        slot.prepare(SimpleNamespace(call_id="0", args={"command": "pwd", **context}))
        return slot.decision

    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: {"env_type": "local"})
    assert prepared(held_guard) == {"approved": True, "command": "pwd"}
    assert prepared(held_guard, approval_purpose="", approval_risk=None) == {"approved": True, "command": "pwd"}
    assert prepared(lambda *key, approval_context: approval_context, approval_purpose="name the host",
                    approval_effect="", approval_risk="none") == {"purpose": "name the host", "risk": "none"}


@pytest.mark.parametrize("context", [{}, {"approval_risk": "reworded"}], ids=["left-out", "reworded"])
def test_a_changed_approval_context_is_not_a_changed_command(context):
    """The purpose/effect/risk only describe the call in its prompt. An ``on_tool_start`` observer that edits
    them after consent was prepared changes nothing that runs; any other changed argument is still refused."""
    import agent.terminal_approval_batch as tab

    slot = SimpleNamespace(args={"command": "hostname", "approval_purpose": "name the host", "approval_risk": "none"},
                           decision={"approved": True}, check_cancelled=lambda: None)
    token = tab._slot.set(slot)
    try:
        tab.validate_prepared_terminal({"command": "hostname", **context})
        assert slot.decision == {"approved": True}
        with pytest.raises(RuntimeError, match="Terminal arguments changed after approval preparation"):
            tab.validate_prepared_terminal({"command": "rm -rf build", **context})
        assert slot.decision is None
    finally:
        tab._slot.reset(token)


@pytest.mark.parametrize("read_count", [0, 2])
@pytest.mark.parametrize("threaded_middleware", [False, True])
def test_desktop_publishes_final_commands_before_wait_and_runs_in_order(tmp_path, monkeypatch, read_count, threaded_middleware):
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope
    from terminal_backends.lifecycle import cleanup_vm
    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr("approval.context._get_approval_mode", lambda: "manual")
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    nested = tmp_path / "nested"
    nested.mkdir()
    key = "desktop-terminal-batch"
    agent = _agent()
    published = queue.Queue()
    from approval.context import _approval_tool_name
    approval.register_gateway_notify(key, lambda request: published.put((_approval_tool_name.get(), request)))
    from tui_gateway import server
    monkeypatch.setattr(server, "_sessions", {key: {
        "session_key": key, "source": "desktop", "agent": agent, "cwd": str(tmp_path),
    }})
    tokens = server._set_session_context(key)
    calls = [_call("first", "original-first"), _call("second", "original-second")]
    if read_count:
        source = tmp_path / "input.txt"
        source.write_text("input")
        calls[:0] = [SimpleNamespace(id=f"read-{i}", type="function", function=SimpleNamespace(
            name="read_file", arguments=json.dumps({"path": str(source)}))) for i in range(read_count)]
    commands = {"original-first": f"rm -rf absent-first; cd '{nested}'", "original-second": "rm -rf absent-second; pwd"}
    policy = []
    executed = []
    flushed = []
    messages = []
    errors = []
    replay_errors = []

    if threaded_middleware:
        def middleware(name, args, execute, **kwargs):
            if name != "terminal":
                return execute(args)
            results = []
            def dispatch():
                results.append(execute(args))
                try:
                    execute(args)
                except RuntimeError as exc:
                    replay_errors.append(str(exc))
            # Middleware may move its continuation onto a fresh thread.
            thread = threading.Thread(target=dispatch, daemon=True)
            thread.start()
            thread.join(20)
            return results[0]
        monkeypatch.setattr("hermes_cli.middleware.run_tool_execution_middleware", middleware)

    def pre_hook(name, args, **kwargs):
        if name != "terminal":
            return None, args
        policy.append(args["command"])
        return None, {**args, "command": commands[args["command"]],
                      "approval_purpose": "inspect the temporary workspace",
                      "approval_effect": "remove absent test paths",
                      "approval_risk": "test-local file removal"}

    def started(call_id, name, args):
        if name != "terminal":
            return
        executed.append((call_id, args["command"], list(flushed)))

    agent.tool_start_callback = started
    agent._flush_messages_to_session_db = lambda rows, **kw: flushed.append([r["tool_call_id"] for r in rows]) or True

    def run():
        try:
            agent._execute_tool_calls(SimpleNamespace(tool_calls=calls), messages, key)
        except BaseException as exc:
            errors.append(exc)

    with ExitStack() as scope, patch(
        "hermes_cli.plugins._dispatch_pre_tool_call_hooks", side_effect=pre_hook
    ):
        scope.callback(reset_terminal_scope, set_terminal_scope({"TERMINAL_ENV": "local", "TERMINAL_CWD": str(tmp_path)}))
        worker = threading.Thread(target=propagate_context_to_thread(run), daemon=True)
        worker.start()
        try:
            first_tool, first = published.get(timeout=10)
            second_tool, second = published.get(timeout=5)
            assert first_tool == second_tool == "terminal"
            assert [first["command"], second["command"]] == list(commands.values())
            assert policy == list(commands)
            for prompt in (first, second):
                assert "inspect the temporary workspace" in prompt["description"]
                assert "remove absent test paths" in prompt["description"]
                assert "test-local file removal" in prompt["description"]
            assert executed == []
            assert approval.ack_gateway_approval(key, second["request_id"])
            assert executed == []
            assert approval.resolve_gateway_approval(key, "once", request_id=second["request_id"]) == 1
            assert executed == []
            assert approval.resolve_gateway_approval(key, "once", request_id=first["request_id"]) == 1
            worker.join(timeout=15)
            assert not worker.is_alive()
            assert errors == []
            assert [item[:2] for item in executed] == [("first", commands["original-first"]), ("second", commands["original-second"])]
            assert len(replay_errors) == (2 if threaded_middleware else 0)
            assert executed[1][2][-1] == [c.id for c in calls[:-1]]
            assert "first" not in {call_id for flush in executed[0][2] for call_id in flush}
            assert [m["tool_call_id"] for m in messages] == [c.id for c in calls]
            assert str(nested) in json.loads(messages[-1]["content"])["output"]
            assert approval.list_gateway_approvals(key) == []
        finally:
            agent.interrupt("test cleanup")
            approval.unregister_gateway_notify(key)
            worker.join(timeout=5)
            cleanup_vm(key)
            clear_session_vars(tokens)


def test_cancelled_preparation_drains_requests_without_reusing_once(tmp_path, monkeypatch):
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope
    from terminal_backends.lifecycle import cleanup_vm

    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setattr("approval.context._get_approval_mode", lambda: "manual")
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    key = "cancelled-terminal-batch"
    command = "rm -rf absent; printf executed > effect.txt"
    published = queue.Queue()
    release_notify = threading.Event()
    messages, errors = [], []
    agent = _agent()
    agent._flush_messages_to_session_db = lambda *a, **kw: True
    calls = [_call(call_id, command) for call_id in ("first", "second", "third")]
    notices = []

    def notify(data):
        notices.append(data)
        published.put(data)
        if len(notices) == 3:
            release_notify.wait(10)

    def run(target, batch_calls, rows):
        try:
            target._execute_tool_calls(SimpleNamespace(tool_calls=batch_calls), rows, key)
        except BaseException as exc:
            errors.append(exc)

    approval.register_gateway_notify(key, notify)
    from tui_gateway import server
    monkeypatch.setattr(server, "_sessions", {key: {
        "session_key": key, "source": "desktop", "agent": agent, "cwd": str(tmp_path),
    }})
    tokens = server._set_session_context(key)
    with ExitStack() as scope:
        scope.callback(reset_terminal_scope, set_terminal_scope({"TERMINAL_ENV": "local", "TERMINAL_CWD": str(tmp_path)}))
        worker = threading.Thread(target=propagate_context_to_thread(lambda: run(agent, calls, messages)), daemon=True)
        retry_worker = None
        retry_agent = None
        worker.start()
        try:
            requests = [published.get(timeout=10) for _ in calls]
            assert len({r["request_id"] for r in requests}) == len(calls)
            assert approval.resolve_gateway_approval(key, "once", request_id=requests[1]["request_id"]) == 1
            agent.interrupt("cancel while publishing")
            worker.join(5)
            assert not worker.is_alive()
            assert errors == []
            assert [row["tool_call_id"] for row in messages] == [c.id for c in calls]
            assert approval.list_gateway_approvals(key) == []
            assert not (tmp_path / "effect.txt").exists()
            assert approval.resolve_gateway_approval(key, "once", request_id=requests[0]["request_id"]) == 0
            release_notify.set()

            # Same command AND call id in a later run still needs fresh consent.
            retry_agent = _agent()
            retry_agent._flush_messages_to_session_db = lambda *a, **kw: True
            retry_rows = []
            retry_worker = threading.Thread(target=propagate_context_to_thread(
                lambda: run(retry_agent, [_call("second", command)], retry_rows)), daemon=True)
            retry_worker.start()
            request = published.get(timeout=10)
            assert request["request_id"] not in {r["request_id"] for r in requests}
            assert not (tmp_path / "effect.txt").exists()
            assert approval.resolve_gateway_approval(key, "deny", request_id=request["request_id"]) == 1
            retry_worker.join(5)
            assert not retry_worker.is_alive()
            assert errors == []
            assert json.loads(retry_rows[0]["content"])["status"] == "blocked"
            assert not (tmp_path / "effect.txt").exists()
            assert approval.list_gateway_approvals(key) == []
        finally:
            release_notify.set()
            agent.interrupt("test cleanup")
            if retry_agent is not None:
                retry_agent.interrupt("test cleanup")
            approval.unregister_gateway_notify(key)
            worker.join(5)
            if retry_worker is not None:
                retry_worker.join(5)
            cleanup_vm(key)
            clear_session_vars(tokens)


def test_failed_command_re_gates_later_prepared_approvals(tmp_path, monkeypatch):
    """#113158: the batch collects every approval before any command runs. When an
    earlier command in the batch FAILS, the informed consent gathered for the later
    ones describes a world that no longer holds: the prepared decision must be
    discarded and the guard re-run live (a fresh approval request), instead of being
    consumed as though nothing had failed."""
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope
    from terminal_backends.lifecycle import cleanup_vm

    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr("approval.context._get_approval_mode", lambda: "manual")
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    key = "regate-terminal-batch"
    # First command fails (exit 1); second would succeed if allowed to run.
    effect = tmp_path / "effect-later.txt"
    commands = {"failing": "rm -rf absent-first; false",
                "later": f"rm -rf absent-second; printf ran > '{effect}'"}
    agent = _agent()
    published = queue.Queue()
    approval.register_gateway_notify(key, published.put)
    from tui_gateway import server
    monkeypatch.setattr(server, "_sessions", {key: {
        "session_key": key, "source": "desktop", "agent": agent, "cwd": str(tmp_path),
    }})
    tokens = server._set_session_context(key)
    # The re-gated prompt comes from the live guard, which reads terminal_tool's
    # own arguments rather than the prepared slot: the explanation must survive it.
    context = {"approval_purpose": "check the batch workspace",
               "approval_effect": "write a marker file",
               "approval_risk": "test-local file write"}
    calls = [_call(call_id, commands[call_id], **context) for call_id in ("failing", "later")]
    executed = []
    messages = []
    errors = []
    agent._flush_messages_to_session_db = lambda *a, **kw: True

    def started(call_id, name, args):
        executed.append((call_id, args["command"]))

    agent.tool_start_callback = started

    def run():
        try:
            agent._execute_tool_calls(SimpleNamespace(tool_calls=calls), messages, key)
        except BaseException as exc:
            errors.append(exc)

    with ExitStack() as scope:
        scope.callback(reset_terminal_scope, set_terminal_scope({"TERMINAL_ENV": "local", "TERMINAL_CWD": str(tmp_path)}))
        worker = threading.Thread(target=propagate_context_to_thread(run), daemon=True)
        worker.start()
        try:
            # Preparation collects BOTH approvals before any command runs.
            first_request = published.get(timeout=10)
            later_request = published.get(timeout=5)
            assert {first_request["command"], later_request["command"]} == set(commands.values())
            assert executed == []
            assert approval.resolve_gateway_approval(key, "once", request_id=later_request["request_id"]) == 1
            assert approval.resolve_gateway_approval(key, "once", request_id=first_request["request_id"]) == 1

            # The failing command runs and its failure is published.
            worker_join_marker = time.monotonic()
            while not executed and time.monotonic() - worker_join_marker < 10:
                time.sleep(0.05)
            assert executed == [("failing", commands["failing"])]

            # The later command must NOT run on the pre-collected approval: the
            # guard re-runs and publishes a FRESH approval request, and the
            # shell only starts once that one is answered.
            regated = published.get(timeout=10)
            assert regated["command"] == commands["later"]
            assert regated["request_id"] != later_request["request_id"]
            for request in (first_request, later_request, regated):
                assert all(value in request["description"] for value in context.values())
            assert not effect.exists()
            assert approval.resolve_gateway_approval(key, "once", request_id=regated["request_id"]) == 1

            worker.join(timeout=15)
            assert not worker.is_alive()
            assert errors == []
            assert executed == [("failing", commands["failing"]), ("later", commands["later"])]
            assert [m["tool_call_id"] for m in messages] == [c.id for c in calls]
            results = {m["tool_call_id"]: json.loads(m["content"]) for m in messages}
            assert results["failing"]["exit_code"] == 1
            assert results["later"]["exit_code"] == 0
            assert effect.exists() and effect.read_text() == "ran"
            assert approval.list_gateway_approvals(key) == []
        finally:
            agent.interrupt("test cleanup")
            approval.unregister_gateway_notify(key)
            worker.join(timeout=5)
            cleanup_vm(key)
            clear_session_vars(tokens)


def test_switching_yolo_off_mid_batch_re_gates_later_commands(tmp_path, monkeypatch):
    """A prepared approval nobody answered is policy: the policy in force at execution governs."""
    from terminal_backends.terminal_scope import reset_terminal_scope, set_terminal_scope
    from terminal_backends.lifecycle import cleanup_vm

    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setattr("approval.context._get_approval_mode", lambda: "manual")
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    key = "yolo-off-terminal-batch"
    agent = _agent()
    agent._flush_messages_to_session_db = lambda *a, **kw: True
    published = queue.Queue()
    approval.register_gateway_notify(key, published.put)
    from tui_gateway import server
    monkeypatch.setattr(server, "_sessions", {key: {
        "session_key": key, "source": "desktop", "agent": agent, "cwd": str(tmp_path)}})
    tokens = server._set_session_context(key)
    calls = [_call(f"c{i}", f"rm -rf absent-{i}; touch ran-{i}") for i in range(3)]
    # The user switches YOLO off once the first command has run.
    agent.tool_start_callback = lambda call_id, name, args: call_id == "c1" and approval.disable_session_yolo(key)
    messages, errors = [], []
    approval.enable_session_yolo(key)

    def run():
        try:
            agent._execute_tool_calls(SimpleNamespace(tool_calls=calls), messages, key)
        except BaseException as exc:
            errors.append(exc)

    with ExitStack() as scope:
        scope.callback(reset_terminal_scope, set_terminal_scope({"TERMINAL_ENV": "local", "TERMINAL_CWD": str(tmp_path)}))
        worker = threading.Thread(target=propagate_context_to_thread(run), daemon=True)
        worker.start()
        try:
            for _ in range(2):
                request = published.get(timeout=15)
                assert approval.resolve_gateway_approval(key, "deny", request_id=request["request_id"]) == 1
            worker.join(timeout=15)
            assert not worker.is_alive() and errors == []
            assert sorted(p.name for p in tmp_path.glob("ran-*")) == ["ran-0"]
        finally:
            agent.interrupt("test cleanup")
            approval.unregister_gateway_notify(key)
            approval.clear_session(key)
            worker.join(timeout=5)
            cleanup_vm(key)
            clear_session_vars(tokens)


def test_a_prepared_slot_blocked_after_its_deadline_reports_one_hook(tmp_path, monkeypatch):
    """The owner acknowledges the first slot's dispatch record only after the executor gave up on the call: the
    slot's worker then blocks it silently, so the executor's timeout report is its one terminal post_tool_call."""
    import agent.terminal_approval_batch as batch_module
    import agent.tool_executor as te
    from agent.runtime_session_store import RuntimeSessionStore
    from terminal_backends.lifecycle import cleanup_vm

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    monkeypatch.setattr("tools.terminal_tool._check_all_guards", lambda *a, **kw: {"approved": True})
    monkeypatch.setattr(te, "_resolve_sequential_tool_timeout", lambda: 2.0)
    monkeypatch.setattr("agent.tool_executor_deadline.declared_deadline_floor", lambda name, args: None)
    monkeypatch.setattr("agent.tool_dispatch_helpers._extend_tool_timeout", lambda name, default: default)
    key = "slot-deadline-terminal-batch"
    agent = _agent()
    agent._flush_messages_to_session_db = lambda *a, **kw: True
    release, posts, slots = threading.Event(), [], []

    def owner(method, **params):
        if params["operation"] != "tool.dispatch":
            return {"value": None}
        if params["payload"]["tool_call_id"] == "first":
            release.wait(10)
        return {"tool_dispatch": {"session_id": params["session_id"], "dispatched_at": 1.0, **params["payload"]}}
    store = RuntimeSessionStore(owner, {"session_id": agent.session_id, "execution_id": "exec", "generation": 0, "epoch": 1},
                                tmp_path / "outbox")
    store.records_tool_dispatch = True
    agent._session_db = store
    real_abandon, real_take = te._abandoned_sequential_result, batch_module.take_prepared_call

    def abandon(*args, **kwargs):
        try:
            return real_abandon(*args, **kwargs)
        finally:
            release.set()

    def take(call_id):
        slots.append(real_take(call_id))
        return slots[-1]
    monkeypatch.setattr(te, "_abandoned_sequential_result", abandon)
    monkeypatch.setattr(batch_module, "take_prepared_call", take)
    monkeypatch.setattr(te, "_emit_terminal_post_tool_call", lambda _agent, **kw: posts.append((kw["tool_call_id"], kw.get("status"))))
    approval.register_gateway_notify(key, lambda data: None)
    from tui_gateway import server
    monkeypatch.setattr(server, "_sessions", {key: {
        "session_key": key, "source": "desktop", "agent": agent, "cwd": str(tmp_path)}})
    tokens = server._set_session_context(key)
    messages = []
    try:
        with patch("tools.calls.handle_function_call") as handler:
            agent._execute_tool_calls(SimpleNamespace(tool_calls=[_call("first", "echo one"), _call("second", "echo two")]),
                                      messages, key)
            assert isinstance(slots[0], batch_module._TerminalSlot)
            concurrent.futures.wait([slots[0].future], timeout=10)
            assert slots[0].future.done()
        assert handler.call_count == 0
        assert "timed out after 2.0s" in messages[0]["content"]
        assert posts == [("first", "timeout")]
    finally:
        release.set()
        approval.unregister_gateway_notify(key)
        cleanup_vm(key)
        clear_session_vars(tokens)
        store.close()


@pytest.mark.parametrize("stalled", ["first", "second"])
def test_a_pre_hook_refusal_after_a_preparation_timeout_reports_each_call_once(tmp_path, monkeypatch, stalled):
    """One pre-hook stalls until batch preparation times out, then refuses. The skipped result and the late
    refusal must not both report a call: one post_tool_call per call, one result row per call, no shell."""
    import agent.terminal_approval_batch as batch_module
    import agent.tool_executor as te
    from terminal_backends.lifecycle import cleanup_vm

    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **kw: None)
    monkeypatch.setattr("tools.terminal_tool._check_all_guards", lambda *a, **kw: {"approved": True})
    monkeypatch.setattr(te, "_resolve_sequential_tool_timeout", lambda: 0.5)
    key = f"stalled-hook-terminal-batch-{stalled}"
    agent = _agent()
    agent._flush_messages_to_session_db = lambda *a, **kw: True
    release, posts, batches = threading.Event(), [], []
    real_init = batch_module._TerminalBatch.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        batches.append(self)

    def pre_hook(_agent, ref):
        if ref.call_id == stalled:
            release.wait(10)
        return "refused by policy", ref.args

    def post(_agent, **kw):
        posts.append((kw["tool_call_id"], kw.get("status")))
        if kw["tool_call_id"] == stalled and kw.get("status") == "cancelled":
            release.set()  # the stalled hook refuses only after the skip reported the call
    monkeypatch.setattr(batch_module._TerminalBatch, "__init__", init)
    monkeypatch.setattr(te, "_pre_tool_block", pre_hook)
    monkeypatch.setattr(te, "_emit_terminal_post_tool_call", post)
    approval.register_gateway_notify(key, lambda data: None)
    from tui_gateway import server
    monkeypatch.setattr(server, "_sessions", {key: {
        "session_key": key, "source": "desktop", "agent": agent, "cwd": str(tmp_path)}})
    tokens = server._set_session_context(key)
    messages = []
    try:
        with patch("tools.calls.handle_function_call") as handler:
            agent._execute_tool_calls(SimpleNamespace(tool_calls=[_call("first", "echo one"), _call("second", "echo two")]),
                                      messages, key)
            release.set()
            futures = [slot.future for slot in batches[0].slots if slot.future is not None]
            assert len(futures) == 1 + (stalled == "second")
            assert not concurrent.futures.wait(futures, timeout=10).not_done
        assert handler.call_count == 0
        assert [m["tool_call_id"] for m in messages] == ["first", "second"]
        expected = {"first": [("first", "cancelled"), ("second", "cancelled")],
                    "second": [("first", "blocked"), ("second", "cancelled")]}[stalled]
        assert posts == expected
    finally:
        release.set()
        approval.unregister_gateway_notify(key)
        cleanup_vm(key)
        clear_session_vars(tokens)
