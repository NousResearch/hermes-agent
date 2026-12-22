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


def _call(call_id, command):
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
        name="terminal", arguments=json.dumps({"command": command})))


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


def test_batch_card_pins_the_host_dir_the_task_binds(monkeypatch):
    """The batch prepares consent before _plan_execution: it pins the same per-task host dir so the
    card's cwd bind is the backend's, not a guess."""
    from agent.terminal_approval_batch import _TerminalSlot
    from approval import boundary
    from tools import terminal_tool

    batch = SimpleNamespace(cancelled=threading.Event(), task_id="pin", agent=SimpleNamespace(
        _interrupt_requested=False, session_id="pin"))
    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: {"env_type": "docker"})
    monkeypatch.setattr(terminal_tool, "_resolve_task_host_cwd", lambda config, task_id: f"/p/{task_id}")
    seen = []
    monkeypatch.setattr(terminal_tool, "_check_all_guards", lambda *key: seen.append(
        boundary._host_cwd_override.get()))
    slot = _TerminalSlot(batch, None, 0)
    slot.release.set()
    slot.prepare(SimpleNamespace(call_id="0", args={"command": "pwd"}))
    assert seen == ["/p/pin"] and boundary._host_cwd_override.get() is boundary._UNPINNED


def _renamed_docker_task(tmp_path, monkeypatch):
    """A docker task whose folder sat at /host-cwd (an explicit /workspace volume) and was renamed."""
    from terminal_backends import docker as docker_backend
    from terminal_backends.docker import DockerEnvironment
    from tools import terminal_tool
    monkeypatch.setattr(docker_backend, "host_cwd_mount_refusal", lambda d: None)
    project = tmp_path / "project"
    project.mkdir()
    volumes = ["/srv:/workspace"]
    config = {"env_type": "docker", "docker_volumes": volumes, "docker_mount_cwd_to_workspace": True,
              "container_persistent": False, "docker_extra_args": []}
    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: config)
    monkeypatch.setattr(terminal_tool, "_resolve_task_host_cwd", lambda c, t: str(project) if project.is_dir() else None)
    env = object.__new__(DockerEnvironment)
    env._persistent, env.cwd, env.env_type = False, "/workspace", "docker"
    DockerEnvironment._mount_args(env, volumes, str(project), True, "t")
    project.rename(tmp_path / "renamed")
    return config, env, project


def _cwd_mounts():
    from approval import gate
    return [p for p in gate._boundary_for("docker", True)["mounts"]["paths"] if not p.startswith("/root/.hermes/")]


@pytest.mark.parametrize("live", [True, False])
def test_batch_card_lists_the_live_sandboxs_cwd_bind_after_a_rename(live, tmp_path, monkeypatch):
    """The batch prepares consent from the live sandbox's captured plan like the direct path; a cold
    task (control) keeps the cold plan, which binds nothing for a folder that is gone."""
    from agent.terminal_approval_batch import _TerminalSlot
    from terminal_backends import lifecycle
    from tools import terminal_tool
    _config, env, _project = _renamed_docker_task(tmp_path, monkeypatch)
    monkeypatch.setattr(lifecycle, "get_active_env", lambda task_id: env if live else None)
    batch = SimpleNamespace(cancelled=threading.Event(), task_id="ren", agent=SimpleNamespace(
        _interrupt_requested=False, session_id="ren"))
    seen = []
    monkeypatch.setattr(terminal_tool, "_check_all_guards", lambda *key: seen.append(_cwd_mounts()))
    slot = _TerminalSlot(batch, None, 0)
    slot.release.set()
    slot.prepare(SimpleNamespace(call_id="0", args={"command": "pwd"}))
    assert seen == [["/host-cwd", "/workspace"] if live else ["/workspace"]]


@pytest.mark.parametrize("same_mounts", [True, False])
def test_prepared_consent_is_not_reused_for_different_mounts(same_mounts, tmp_path, monkeypatch):
    """A decision prepared for one mount list is not consumed by a run pinned to another (the folder
    the card said was unbound is bound again by then); the same list (control) still consumes it."""
    from agent import terminal_approval_batch as tab
    from approval import boundary
    from approval.context import _approval_tool_call_id
    from terminal_backends import lifecycle
    from tools import terminal_tool
    config, _env, project = _renamed_docker_task(tmp_path, monkeypatch)
    monkeypatch.setattr(lifecycle, "get_active_env", lambda task_id: None)
    access = terminal_tool._docker_has_host_access(config)
    batch = SimpleNamespace(cancelled=threading.Event(), task_id="ren", failure_seen=False, agent=SimpleNamespace(
        _interrupt_requested=False, session_id="ren"))
    decision = {"approved": True, "user_approved": True, "message": None}
    monkeypatch.setattr(terminal_tool, "_check_all_guards", lambda *key: dict(decision))
    parsed = SimpleNamespace(ref=lambda task_id: SimpleNamespace(call_id="c1"))
    slot = tab._TerminalSlot(batch, parsed, 0)
    slot.release.set()
    slot.prepare(SimpleNamespace(call_id="c1", args={"command": "rm -rf ./x"}))  # card: folder unbound
    if not same_mounts:
        project.mkdir()  # back by run time: the run's cold plan binds it at /host-cwd
    slot_token, call_token = tab._slot.set(slot), _approval_tool_call_id.set("c1")
    try:
        with boundary.host_cwd(str(project) if project.is_dir() else None):
            consumed = tab.consume_prepared_guard("rm -rf ./x", "docker", access)
    finally:
        _approval_tool_call_id.reset(call_token)
        tab._slot.reset(slot_token)
    assert consumed == (decision if same_mounts else boundary.FRESH_CONSENT)  # changed: ask again, grants aside
    assert slot.decision is None


def _prepared_slot(tab, decision, call_id="c1", command="rm -rf ./x"):
    """A batch slot prepared for *command* with *decision* (the guard is faked; the pin is real)."""
    from tools import terminal_tool
    batch = SimpleNamespace(cancelled=threading.Event(), task_id="ren", failure_seen=False, agent=SimpleNamespace(
        _interrupt_requested=False, session_id="ren"))
    slot = tab._TerminalSlot(batch, SimpleNamespace(ref=lambda task_id: SimpleNamespace(call_id=call_id)), 0)
    slot.release.set()
    with patch.object(terminal_tool, "_check_all_guards", lambda *key: dict(decision)):
        slot.prepare(SimpleNamespace(call_id=call_id, args={"command": command}))
    return slot


@pytest.mark.parametrize("failure_seen", [False, True])
@pytest.mark.parametrize("prepared", ["denied", "approved"])
def test_a_prepared_denial_survives_changed_mounts_and_a_permissive_policy(prepared, failure_seen, tmp_path, monkeypatch):
    """A person refused the command while the batch prepared; by run time the mounts changed (the
    folder is back, so the run binds it at /host-cwd), YOLO is on and (failure_seen) an earlier
    command in the batch failed. The refusal still stops this call: neither a changed boundary nor
    an earlier failure (#113158) turns a "no" into a re-ask. Control: a prepared approval under the
    same changes is not reused, and the policy in force (YOLO) decides the run instead."""
    from agent import terminal_approval_batch as tab
    from approval import boundary
    from approval.context import _approval_tool_call_id
    from terminal_backends import lifecycle
    from tools import terminal_tool
    config, _env, project = _renamed_docker_task(tmp_path, monkeypatch)
    monkeypatch.setattr(lifecycle, "get_active_env", lambda task_id: None)
    denial = {"approved": False, "message": "BLOCKED: Command denied by user.", "outcome": "denied"}
    decision = denial if prepared == "denied" else {"approved": True, "user_approved": True, "message": None}
    slot = _prepared_slot(tab, decision)  # card: folder unbound
    slot.batch.failure_seen = failure_seen
    project.mkdir()
    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    slot_token, call_token = tab._slot.set(slot), _approval_tool_call_id.set("c1")
    try:
        with boundary.host_cwd(str(project)):
            result = approval.check_all_command_guards(
                "rm -rf ./x", "docker", has_host_access=terminal_tool._docker_has_host_access(config))
    finally:
        _approval_tool_call_id.reset(call_token)
        tab._slot.reset(slot_token)
    if prepared == "denied":
        assert result == denial
    else:
        assert result["approved"] and not result.get("user_approved")  # YOLO's, not the stale consent
    assert slot.decision is None


@pytest.mark.parametrize("prepared", ["denied", "approved"])
def test_after_an_earlier_failure_a_refusal_binds_only_its_own_call_and_command(prepared, tmp_path, monkeypatch):
    """#113158 still holds after a failure: a prepared approval is dropped and re-decided (here by
    YOLO) and nothing prepared is consumed by another call or command. A prepared refusal is
    returned only to its own call and command (the identical-mounts case: the folder stays gone)."""
    from agent import terminal_approval_batch as tab
    from approval.context import _approval_tool_call_id
    from terminal_backends import lifecycle
    from tools import terminal_tool
    config, _env, _project = _renamed_docker_task(tmp_path, monkeypatch)
    monkeypatch.setattr(lifecycle, "get_active_env", lambda task_id: None)
    monkeypatch.setattr(approval, "_yolo_active", lambda: True)
    access = terminal_tool._docker_has_host_access(config)
    denial = {"approved": False, "message": "BLOCKED: Command denied by user.", "outcome": "denied"}
    decision = denial if prepared == "denied" else {"approved": True, "user_approved": True, "message": None}
    outcomes = {}
    for case, call_id, command in (("other-call", "c2", "rm -rf ./x"), ("other-command", "c1", "rm -rf ./y"),
                                   ("own", "c1", "rm -rf ./x")):
        slot = _prepared_slot(tab, decision)
        slot.batch.failure_seen = True
        slot_token, call_token = tab._slot.set(slot), _approval_tool_call_id.set(call_id)
        try:
            with tab.boundary_host_cwd(None):
                outcomes[case] = (approval.check_all_command_guards(command, "docker", has_host_access=access),
                                  slot.decision)
        finally:
            _approval_tool_call_id.reset(call_token)
            tab._slot.reset(slot_token)
    yolo = {"approved": True, "message": None}
    assert outcomes["other-call"] == (yolo, None) and outcomes["other-command"] == (yolo, None)
    assert outcomes["own"] == ((denial if prepared == "denied" else yolo), None)


def test_a_discarded_policy_approval_reads_no_mounts(tmp_path, monkeypatch):
    """An approval nobody gave (a clean command) is never reused, so neither preparation nor the run
    computes the mount facts for it; a person's approval (control) is keyed and checked."""
    from agent import terminal_approval_batch as tab
    from approval.context import _approval_tool_call_id
    from terminal_backends import lifecycle
    config, _env, _project = _renamed_docker_task(tmp_path, monkeypatch)
    monkeypatch.setattr(lifecycle, "get_active_env", lambda task_id: None)
    reads = []
    real = tab.boundary_mounts_key
    monkeypatch.setattr(tab, "boundary_mounts_key", lambda *a: reads.append(a[0]) or real(*a))
    from tools import terminal_tool
    access = terminal_tool._docker_has_host_access(config)
    outcomes = []
    for decision in ({"approved": True, "message": None}, {"approved": True, "user_approved": True, "message": None}):
        slot = _prepared_slot(tab, decision, command="ls")
        slot_token, call_token = tab._slot.set(slot), _approval_tool_call_id.set("c1")
        try:
            with tab.boundary_host_cwd(None):  # the run's pin: the renamed folder binds nothing
                outcomes.append((tab.consume_prepared_guard("ls", "docker", access), list(reads)))
        finally:
            _approval_tool_call_id.reset(call_token)
            tab._slot.reset(slot_token)
    assert outcomes[0] == (None, [])
    assert outcomes[1] == ({"approved": True, "user_approved": True, "message": None}, ["docker", "docker"])


def _run_terminal_in_slot(slot, command, task_id):
    from agent import terminal_approval_batch as tab
    from approval.context import _approval_tool_call_id
    from tools import terminal_tool
    slot_token, call_token = tab._slot.set(slot), _approval_tool_call_id.set("c1")
    try:
        return json.loads(terminal_tool.terminal_tool(command, task_id=task_id))
    finally:
        _approval_tool_call_id.reset(call_token)
        tab._slot.reset(slot_token)


@pytest.mark.parametrize("failure_seen", [False, True])
@pytest.mark.parametrize("live_at_run", [False, True])
@pytest.mark.parametrize("choice", ["once", "session", "always"])
@pytest.mark.parametrize("acquired_binds_cwd", [True, False])
def test_batch_consent_prepared_cold_is_asked_again_for_the_sandbox_acquired(
        acquired_binds_cwd, choice, live_at_run, failure_seen, tmp_path, monkeypatch):
    """End to end through the real gate and terminal_tool's own pin: the batch prepared a person's
    approval while the task was cold (the card listed the cold plan, the folder unbound). Another
    caller started the task's sandbox with the folder writable at /host-cwd: either acquisition
    returns it after the run consumed the prepared consent, or (live_at_run) it is already live when
    the run consumes. The run asks again with that card, and the refusal stops it; a session or
    Always grant the person gave on the cold card does not answer the new one, also when an earlier
    command in the batch failed (failure_seen). Controls: a sandbox with the approved mounts runs on
    the prepared consent alone; after a failure (#113158) it is re-gated as before (a once answer
    is asked again, a grant covers the unchanged boundary)."""
    from agent import terminal_approval_batch as tab
    from terminal_backends import docker as docker_backend
    from terminal_backends import lifecycle
    from terminal_backends.docker import DockerEnvironment
    from tools import terminal_tool
    monkeypatch.setattr(docker_backend, "host_cwd_mount_refusal", lambda d: None)
    project = tmp_path / "project"
    project.mkdir()
    volumes = ["/srv:/workspace"]
    config = dict(terminal_tool._get_env_config(), env_type="docker", docker_volumes=volumes,
                  docker_mount_cwd_to_workspace=True, container_persistent=False, docker_extra_args=[])
    monkeypatch.setattr(terminal_tool, "_get_env_config", lambda: config)
    monkeypatch.setattr(terminal_tool, "_resolve_task_host_cwd", lambda c, t: None)  # not this session's folder
    acquired = object.__new__(DockerEnvironment)
    acquired._persistent, acquired.cwd, acquired.env_type = False, "/workspace", "docker"
    DockerEnvironment._mount_args(acquired, volumes, str(project) if acquired_binds_cwd else None, True, "t")
    monkeypatch.setattr(lifecycle, "get_active_env", lambda task_id: None)
    monkeypatch.setattr(terminal_tool, "_lookup_active_env", lambda *a: acquired if live_at_run and prepared else None)
    monkeypatch.setattr(terminal_tool, "_acquire_env", lambda plan, task_id: acquired)
    monkeypatch.setattr(approval, "_session_approved", {})
    permanent: set = set()
    monkeypatch.setattr(approval, "_permanent_set", lambda: permanent)
    monkeypatch.setattr(approval, "save_permanent_allowlist", lambda grants: None)
    prepared = []
    monkeypatch.setattr(terminal_tool, "_run_foreground", lambda *a, **k: json.dumps({"output": "ran", "exit_code": 0}))
    monkeypatch.setattr(approval, "_presence", lambda cb=None: (None, False, True, False))
    approve = {"approved": True, "user_approved": True, "message": None}
    regated = failure_seen and choice == "once"  # #113158 asks again; the person approves that card too
    cards, answers = [], [approve] + [approve] * regated + [{"approved": False, "message": "BLOCKED: Command denied by user."}]

    def human(spec, **ask):
        cards.append([p for p in ask["boundary"]()["mounts"]["paths"] if not p.startswith("/root/.hermes/")])
        if not cards[1:]:
            approval._persist_choice(ask["session_key"], choice, ask["pattern_keys"])
        return answers.pop(0)

    monkeypatch.setattr(approval, "_human_decision", human)
    batch = SimpleNamespace(cancelled=threading.Event(), task_id="acq", failure_seen=False, agent=SimpleNamespace(
        _interrupt_requested=False, session_id="acq"))
    slot = tab._TerminalSlot(batch, SimpleNamespace(ref=lambda task_id: SimpleNamespace(call_id="c1")), 0)
    slot.release.set()
    slot.prepare(SimpleNamespace(call_id="c1", args={"command": "rm -rf ./x"}))
    prepared.append(True)
    batch.failure_seen = failure_seen  # an earlier command's failure was published meanwhile
    result = _run_terminal_in_slot(slot, "rm -rf ./x", "acq")
    cold, live = ["/workspace"], ["/host-cwd", "/workspace"]
    if regated and acquired_binds_cwd and live_at_run:  # the re-gate card already named the live sandbox
        assert cards == [cold, live] and result["output"] == "ran"
    elif regated and acquired_binds_cwd:  # re-gated cold, then asked again for the sandbox acquired
        assert cards == [cold, cold, live] and "denied" in result["error"]
    elif regated:
        assert cards == [cold, cold] and result["output"] == "ran"
    elif acquired_binds_cwd:
        assert cards == [cold, live]
        assert "ran" not in json.dumps(result) and "denied" in result["error"]
    else:  # same mounts: the prepared consent, or after a failure the grant for this boundary
        assert cards == [cold] and result["output"] == "ran"


def test_the_batch_pin_is_refused_another_agents_env_in_a_hosted_scope(monkeypatch):
    """The batch looks the live sandbox up through lifecycle.get_active_env: in a hosted scope a
    cached env that is not this agent's sandbox is refused there, as the run's own lookup refuses it
    (parity), instead of being pinned on a card. Control: outside a hosted scope it is pinned."""
    from agent import terminal_approval_batch as tab
    from agent.runtime_scope import bind_state
    from hermes_scope import Principal, Scope
    from terminal_backends.hosted_scope import CrossAgentHandleRefused, sandbox_identity
    from tools import terminal_tool
    scope = Scope("acme", "agent-a", Principal("u1"), owner=Principal("u1"), can_administer=True)
    foreign = SimpleNamespace(env_type="docker", mount_plan=object())
    monkeypatch.setattr(terminal_tool, "_active_environments", {sandbox_identity(scope).key: foreign, "t": foreign})
    monkeypatch.setattr(terminal_tool, "_resolve_container_task_id", lambda task_id: (
        sandbox_identity(scope).key if task_id == "hosted" else "t"))
    monkeypatch.setattr(terminal_tool, "_planned_backends", lambda task_id: frozenset({"docker"}))
    monkeypatch.setattr(terminal_tool, "_resolve_task_host_cwd", lambda c, t: None)
    config = {"env_type": "docker"}
    with bind_state(scope):
        key = terminal_tool._resolve_container_task_id("hosted")
        with pytest.raises(CrossAgentHandleRefused), terminal_tool._env_lock:
            terminal_tool._lookup_active_env(key, "hosted", frozenset({"docker"}))
        with pytest.raises(CrossAgentHandleRefused):
            tab._boundary_pin(terminal_tool, config, "hosted")
    from approval import boundary
    with tab._boundary_pin(terminal_tool, config, "plain"):
        assert boundary._live_plan_override.get() is foreign.mount_plan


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
        return None, {**args, "command": commands[args["command"]]}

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
    calls = [_call(call_id, commands[call_id]) for call_id in ("failing", "later")]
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