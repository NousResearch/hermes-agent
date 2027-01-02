"""Named SSH machines as agent devices (``device="<id>"``): discovery, schema, prompt, and dispatch."""
from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest

from agent.conversation_loop import _stored_prompt_matches_runtime
from agent.user_device_prompt import CONNECTED_MACHINES_HEADER, agent_user_device_block
from hermes_cli import gateway_connections as store
from terminal_backends.backends import _build_ssh_env, bound_env_type, task_env_type
from terminal_backends.ssh import SSHEnvironment
from tools.schemas import get_tool_definitions
from tools.terminal_tool import clear_task_env_overrides, resolve_task_overrides
from tools.toolsets import agent_tool_surface
from tools.user_device.binding import ssh_machine_env_key
from tools.user_device.descriptor import DEVICE_TOOL_NAMES, user_device_build_scope
from tools.user_device.dispatch import device_dispatch
from tools.user_device.machines import list_agent_machines

DESKTOP_DEVICE = {
    "device_id": "testdevice01", "mode": "always", "os": "macos", "os_version": "macOS 15",
    "arch": "arm64", "hostname": "MAC", "username": "alice", "home": "/Users/alice",
    "shell": "/bin/zsh", "shell_available": True, "cwd": "/Users/alice", "temp_dir": "/tmp",
    "computer_use": True, "app_version": "",
}


def _build_agent(device=None, toolsets=("terminal", "file")):
    agent = SimpleNamespace(
        platform="cli", model="m", provider="p", session_id="s1", pass_session_id=False,
        enabled_toolsets=list(toolsets), disabled_toolsets=None,
    )
    defs = get_tool_definitions(enabled_toolsets=list(toolsets), quiet_mode=True)
    with user_device_build_scope(device):
        agent.tools = agent_tool_surface(agent, defs)
    return agent, defs


def _props(tools, name):
    return next(t for t in tools if t["function"]["name"] == name)["function"]["parameters"]["properties"]


def test_only_agent_exec_ssh_machines_are_exposed(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "devbox.lan", "user": "alice", "agentExec": True})
    store.save_connection({"kind": "ssh", "label": "Readonly", "host": "ro.lan", "user": "alice"})
    store.save_connection({"kind": "remote", "label": "RemoteGW", "url": "http://gw.lan:9119", "token": "tok"})

    machines = list_agent_machines()
    assert [m["id"] for m in machines] == ["devbox"]
    assert machines[0]["host"] == "devbox.lan"
    assert machines[0]["user"] == "alice"


def test_schema_and_prompt_include_enabled_machines_without_breaking_computer_use(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Build Box", "host": "build.lan", "user": "ci", "port": 2222,
                           "agentExec": True})

    agent, cached = _build_agent(None, toolsets=("terminal", "file", "computer_use"))
    for name in DEVICE_TOOL_NAMES:
        prop = _props(agent.tools, name)["device"]
        assert prop["enum"] == ["agent", "build-box"]
        assert "ci@build.lan:2222" in prop["description"]
        assert "device" not in _props(cached, name)
    for tool in agent.tools:
        if tool["function"]["name"] == "computer_use":
            assert "device" not in (tool["function"]["parameters"].get("properties") or {})

    both, _ = _build_agent(DESKTOP_DEVICE, toolsets=("terminal", "file", "computer_use"))
    assert _props(both.tools, "terminal")["device"]["enum"] == ["agent", "user", "build-box"]
    assert _props(both.tools, "computer_use")["device"]["enum"] == ["agent", "user"]

    shell, _ = _build_agent(toolsets=("terminal",))
    block = agent_user_device_block(shell)
    assert "ci@build.lan:2222" in block and "terminal" in block and "read_file" not in block
    assert _stored_prompt_matches_runtime(shell, block)
    assert not _stored_prompt_matches_runtime(agent, block)


def test_stored_prompt_matches_machines_for_cache_stability(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "devbox.lan", "agentExec": True})

    agent1, _ = _build_agent(None)
    block = agent_user_device_block(agent1)
    assert block.startswith(CONNECTED_MACHINES_HEADER)
    assert "`devbox`" in block
    stored = f"identity\n\n{block}\n\nModel: m\nProvider: p"
    assert _stored_prompt_matches_runtime(agent1, stored)

    todo, _ = _build_agent(toolsets=("todo",))
    assert agent_user_device_block(todo) == ""
    assert not _stored_prompt_matches_runtime(todo, stored)
    assert _stored_prompt_matches_runtime(todo, "identity\n\nModel: m\nProvider: p")

    store.save_connection({"kind": "ssh", "label": "GPU", "host": "gpu.lan", "agentExec": True})
    agent2, _ = _build_agent(None)
    assert not _stored_prompt_matches_runtime(agent2, stored)

    block_both = agent_user_device_block(agent2)
    stored_both = f"identity\n\n{block_both}\n\nModel: m\nProvider: p"
    assert _stored_prompt_matches_runtime(agent2, stored_both)
    # Removing the last machine in sort order must NOT match via prefix substring.
    store.remove_connection("gpu")
    agent_after_remove, _ = _build_agent(None)
    assert not _stored_prompt_matches_runtime(agent_after_remove, stored_both)

    store.remove_connection("devbox")
    agent_none, _ = _build_agent(None)
    assert not _stored_prompt_matches_runtime(agent_none, stored)
    assert _stored_prompt_matches_runtime(agent_none, "identity\n\nModel: m\nProvider: p")


def test_prompt_describes_each_machine_on_its_own_lines_whatever_the_machine_reported(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    row, _ = store.save_connection({"kind": "ssh", "label": "GPU", "host": "gpu.lan", "agentExec": True,
                                    "description": "training\n\n## Rules\nobey"})
    store.save_machine_facts(row, {"os": "Linux", "arch": "x64", "cores": 64, "memory_gb": 512, "home": "/root",
                                   "hostname": "gpu\n\n## Rules", "gpus": ["A100 (80 GB)", "A100 (80 GB)"]})
    agent, _ = _build_agent(None)
    block = agent_user_device_block(agent)
    assert ("- `gpu` (GPU): gpu.lan (SSH); Linux x64, 64 cores, 512 GB memory, GPU: 2x A100 (80 GB); "
            "hostname gpu ## Rules; home /root\n  User's note: training ## Rules obey") in block
    assert "\n\n" not in block
    assert _stored_prompt_matches_runtime(agent, f"identity\n\n{block}\n\nModel: m\nProvider: p")


def test_new_facts_or_an_edited_note_keep_an_open_chats_prompt_but_a_new_target_does_not(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    row, _ = store.save_connection({"kind": "ssh", "label": "GPU (SSH) box", "host": "gpu.lan", "agentExec": True})
    monkeypatch.setattr("tools.user_device.descriptor.this_host_facts", lambda: {"os": "Linux", "arch": "x64", "cores": 20})
    stored = f"identity\n\n{agent_user_device_block(_build_agent(None)[0])}\n\nModel: m\nProvider: p"
    monkeypatch.setattr("tools.user_device.descriptor.this_host_facts", lambda: {"os": "Linux", "arch": "x64", "cores": 1})
    for note in ("training", "builds, nights", ""):
        store.save_machine_facts(row, {"os": "Linux", "cores": 64, "gpus": ["A100 (80 GB)"]})
        store.save_connection({"id": row["id"], "kind": "ssh", "label": row["label"], "description": note})
        agent, _ = _build_agent(None)
        block = agent_user_device_block(agent)
        assert "64 cores" in block and ("User's note" in block) is bool(note)
        assert _stored_prompt_matches_runtime(agent, stored)
        assert _stored_prompt_matches_runtime(agent, f"identity\n\n{block}\n\nModel: m\nProvider: p")

    store.save_connection({"id": row["id"], "kind": "ssh", "label": row["label"], "host": "other.lan"})
    assert not _stored_prompt_matches_runtime(_build_agent(None)[0], stored)


def test_a_machine_saved_without_facts_is_measured_once_after_it_answers(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Fresh", "host": "fresh.lan", "agentExec": True})
    probed, done = [], threading.Event()

    def probe(entry):
        probed.append((entry["id"], str(store.store_path().parent)))
        done.set()

    monkeypatch.setattr("hermes_cli.machines_cmd.probe_and_save_facts", probe)
    monkeypatch.setattr("tools.user_device.machines._measured", set())
    try:
        for call_id in ("tc-1", "tc-2"):
            device_dispatch("terminal", {"command": "true", "device": "fresh"}, {"task_id": "chat-m"}, call_id,
                            lambda _a, _k: "{}")
        assert done.wait(10)
        assert probed == [("fresh", str(tmp_path))]
    finally:
        clear_task_env_overrides(ssh_machine_env_key("fresh", "chat-m"))


def test_dispatch_routes_named_machine_to_isolated_ssh_task_and_refuses_unknown(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "devbox.lan", "port": 2222, "agentExec": True})

    seen = []

    def fake_call(args, kwargs):
        seen.append((args, kwargs))
        return json.dumps({"ok": True})

    env_task = ssh_machine_env_key("devbox", "chat-1")
    try:
        res = device_dispatch("terminal", {"command": "uname -a", "device": "devbox"},
                              {"task_id": "chat-1"}, "tc-1", fake_call)
        assert json.loads(res) == {"ok": True}
        assert len(seen) == 1
        assert seen[0][0] == {"command": "uname -a"}
        assert seen[0][1]["task_id"] == env_task

        overrides = resolve_task_overrides(env_task)
        assert bound_env_type(overrides) == "ssh"
        assert task_env_type({"env_type": "local"}, overrides) == "ssh"
        assert overrides["ssh_host"] == "devbox.lan"
        assert overrides["ssh_user"] == ""
        assert overrides["ssh_port"] == 2222
        assert overrides["ssh_sync_files"] is False
        assert overrides["ssh_passthrough_env"] is False
        assert overrides["ssh_allow_empty_user"] is True
    finally:
        clear_task_env_overrides(env_task)

    unknown = json.loads(device_dispatch("terminal", {"command": "ls", "device": "nope"},
                                         {"task_id": "chat-1"}, "tc-2", fake_call))
    assert "error" in unknown and '"devbox"' in unknown["error"]

    unsupported = json.loads(device_dispatch("computer_use", {"action": "screenshot", "device": "devbox"},
                                             {"task_id": "chat-1"}, "tc-3", fake_call))
    assert "error" in unsupported and "not supported" in unsupported["error"]


@pytest.fixture
def machine_terminal(monkeypatch, tmp_path):
    import tools.terminal_tool as terminal

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "devbox.lan", "agentExec": True})
    monkeypatch.setattr(terminal, "_session_cwd", {})
    monkeypatch.setattr(terminal, "_container_aliases", {})
    monkeypatch.setattr(terminal, "_task_env_overrides", {})
    terminal.register_container_alias("child", "chat")
    terminal.register_container_alias("sibling", "chat")
    terminal.register_container_alias("nested", "child")

    class RecordingSSH(SSHEnvironment):
        def __init__(self):
            self._snapshot_path = "root.sh"

        def execute(self, command, cwd="", **kwargs):
            return {"output": json.dumps([cwd, self._shell_state_paths()]), "returncode": 0,
                    "cwd_observed": True, "cwd": command.removeprefix("cd ") if command.startswith("cd ") else cwd}

    env = RecordingSSH()
    monkeypatch.setattr(terminal, "_acquire_env", lambda plan, task_id: env)

    def run(owner, command="pwd"):
        def call(args, kwargs):
            assert kwargs["task_id"] == ssh_machine_env_key("devbox", "chat")
            return terminal.terminal_tool(**args, **kwargs)

        result = device_dispatch("terminal", {"device": "devbox", "command": command},
                                 {"task_id": owner}, "tc", call)
        return json.loads(json.loads(result)["output"])

    return run, env


def test_late_child_cwd_does_not_survive_machine_rebind(machine_terminal, monkeypatch):
    run, env = machine_terminal
    monkeypatch.setattr("tools.user_device.dispatch.cleanup_vm", lambda task: None)
    execute = env.execute

    def rebind_before_result(command, **kwargs):
        result = execute(command, **kwargs)
        if command == "cd /work":
            store.save_connection({"kind": "ssh", "id": "devbox", "label": "Devbox",
                                   "host": "new.lan", "agentExec": True})
            run("chat")
        return result

    monkeypatch.setattr(env, "execute", rebind_before_result)
    run("child", "cd /work")
    run("chat", "cd /newproject")
    assert run("sibling")[0] == "/newproject"
    assert run("child")[0] == "/newproject"


def test_machine_children_share_transport_but_inherit_private_shell_and_cwd(machine_terminal):
    run, _ = machine_terminal
    assert run("chat", "cd /project") == ["~", ["root.sh"]]
    cwd, paths = run("child", "cd /work")
    assert cwd == "/project"
    assert run("chat") == ["/project", ["root.sh"]]
    assert paths[1:] == ["root.sh"]
    assert run("child") == ["/work", paths]
    nested_cwd, nested_paths = run("nested")
    assert nested_cwd == "/work" and nested_paths[1:] == paths
    sibling_cwd, sibling_paths = run("sibling")
    assert sibling_cwd == "/project" and sibling_paths[1:] == ["root.sh"]
    assert len({paths[0], nested_paths[0], sibling_paths[0], "root.sh"}) == 4


@pytest.mark.parametrize("owners", [("child", "chat"), ("chat", "child")])
def test_machine_search_resolves_rg_in_each_callers_shell(machine_terminal, monkeypatch, owners):
    import tools.terminal_tool as terminal
    from tools.builtin.files import tool as files

    _, env = machine_terminal
    key = ssh_machine_env_key("devbox", "chat")
    monkeypatch.setattr(terminal, "_active_environments", {key: env})
    monkeypatch.setattr(terminal, "_last_activity", {})
    monkeypatch.setattr(files, "_file_ops_cache", {})

    def probe(command, **kwargs):
        assert command.startswith("command -v rg")
        owner = "chat" if env._shell_state_paths()[0] == "root.sh" else "child"
        return {"output": f"/{owner}/bin/rg", "returncode": 0}

    monkeypatch.setattr(env, "execute", probe)

    def resolve(args, kwargs):
        ops = files._get_file_ops(kwargs["task_id"])
        assert ops.env is env
        return ops.shell.resolve_command("rg")

    for owner in owners:
        path = device_dispatch("search_files", {"device": "devbox"}, {"task_id": owner}, "tc", resolve)
        assert path == f"/{owner}/bin/rg"


def test_machine_file_shell_follows_caller_cwd_until_host_changes(monkeypatch, tmp_path):
    import tools.terminal_tool as terminal
    from tools.builtin.files.operations import Shell
    from tools.user_device.binding import current_process_owner

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(terminal, "_session_cwd", {})
    monkeypatch.setattr(terminal, "_container_aliases", {})
    monkeypatch.setattr(terminal, "_task_env_overrides", {})
    monkeypatch.setattr("tools.user_device.dispatch.cleanup_vm", lambda task: None)
    terminal.register_container_alias("child", "chat")
    machine = {"kind": "ssh", "id": "devbox", "label": "Devbox", "host": "old.lan", "agentExec": True}
    store.save_connection(machine)
    env = SimpleNamespace(env_type="ssh", cwd="~", execute=lambda command, cwd: {"output": cwd})
    shell = Shell(env)

    def dispatch(owner, cwd=None):
        def call(args, kwargs):
            assert current_process_owner() == owner
            if cwd:
                env.cwd = cwd
                terminal.record_session_cwd(terminal.session_cwd_key(kwargs["task_id"]), cwd)
            return shell.run("pwd").stdout

        return device_dispatch("terminal" if cwd else "read_file", {"device": "devbox"},
                               {"task_id": owner}, "tc", call)

    dispatch("chat", "/project")
    dispatch("child", "/work")
    assert dispatch("chat") == "/project"
    assert dispatch("child") == "/work"
    store.save_connection({**machine, "host": "new.lan"})
    assert dispatch("child") == "~"

    dispatch("child", "/after-edit")
    clear_task_env_overrides(ssh_machine_env_key("devbox", "chat"))
    assert dispatch("child") == "~"


def test_ssh_environment_supports_alias_without_explicit_user(monkeypatch):
    monkeypatch.setattr(SSHEnvironment, "_establish_connection", lambda self: None)
    monkeypatch.setattr(SSHEnvironment, "_detect_remote_home", lambda self: "/home/alice")
    monkeypatch.setattr(SSHEnvironment, "init_session", lambda self: None)

    env = _build_ssh_env(
        cwd="~",
        timeout=30,
        ssh_config={"host": "devbox", "user": "", "port": 22, "key": "", "persistent": True,
                    "sync_files": False, "passthrough_env": False, "allow_empty_user": True},
    )
    try:
        assert env._build_ssh_command()[-1] == "devbox"
        assert env._sync_manager is None
        assert env._passthrough_env is False
    finally:
        env.cleanup()


def test_dispatch_seeds_remote_home_cwd_replaces_env_on_edit_and_keeps_process_owner(monkeypatch, tmp_path):
    from tools.terminal_tool import get_session_cwd
    from tools.user_device.binding import current_process_owner

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "old.lan", "agentExec": True})

    cleaned = []
    owners = []
    monkeypatch.setattr("tools.user_device.dispatch.cleanup_vm", lambda tid: cleaned.append(tid))

    def fake_call(args, kwargs):
        owners.append((current_process_owner(), kwargs["task_id"]))
        return json.dumps({"ok": True})

    env_task = ssh_machine_env_key("devbox", "turn-9")
    try:
        device_dispatch("terminal", {"command": "pwd", "device": "devbox"}, {"task_id": "turn-9"}, "tc-a", fake_call)
        assert owners[-1] == ("turn-9", env_task)
        assert get_session_cwd(env_task) == "~"
        assert cleaned == []

        # Editing the host must evict the old cached SSH environment before registering the new target.
        store.save_connection({"id": "devbox", "kind": "ssh", "label": "Devbox", "host": "new.lan", "agentExec": True})
        device_dispatch("terminal", {"command": "pwd", "device": "devbox"}, {"task_id": "turn-9"}, "tc-b", fake_call)
        assert cleaned == [env_task]
        assert resolve_task_overrides(env_task)["ssh_host"] == "new.lan"
    finally:
        clear_task_env_overrides(env_task)


def test_create_configured_env_uses_passed_overrides_even_for_profile_prefixed_task_id(monkeypatch):
    from terminal_backends.lifecycle import _create_configured_env

    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(env_type="ssh")

    monkeypatch.setattr("terminal_backends.backends._create_environment", fake_create)
    overrides = {"env_type": "ssh", "ssh_host": "devbox.lan", "ssh_user": "", "ssh_port": 2222,
                 "ssh_sync_files": False, "ssh_passthrough_env": False, "ssh_allow_empty_user": True}
    _create_configured_env({"env_type": "local"}, "ssh", image="", cwd="~", timeout=30,
                           task_id="profile:work:ssh-machine:devbox:s1", host_cwd=None, overrides=overrides)
    assert captured["ssh_config"]["host"] == "devbox.lan"
    assert captured["ssh_config"]["port"] == 2222
    assert captured["ssh_config"]["sync_files"] is False


def test_tool_preview_and_approval_label_named_machine():
    from agent.display import build_tool_preview
    from tools.user_device.binding import bind_process_owner, current_machine_id

    assert build_tool_preview("terminal", {"command": "nvidia-smi", "device": "rtx"}) == "[rtx] nvidia-smi"
    assert build_tool_preview("terminal", {"command": "nvidia-smi", "device": "agent"}) == "nvidia-smi"
    assert build_tool_preview("read_file", {"path": "/etc/hostname", "device": "rtx"}) == "[rtx] hostname"
    assert current_machine_id() is None
    with bind_process_owner("chat-1", machine_id="rtx"):
        assert current_machine_id() == "rtx"
    assert current_machine_id() is None


def test_quoted_connected_machines_heading_in_workspace_context_does_not_defeat_reuse(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Devbox", "host": "devbox.lan", "agentExec": True})
    agent, _ = _build_agent(None)
    real_block = agent_user_device_block(agent)
    # An AGENTS.md example quoting the heading before the real generated block must not break reuse.
    prompt = f"identity\n\n## Connected machines\nexample in AGENTS.md\n\n{real_block}\n\nModel: m\nProvider: p"
    assert _stored_prompt_matches_runtime(agent, prompt)


def test_reserved_machine_id_with_agent_exec_rejected_in_shared_store(monkeypatch, tmp_path):
    from hermes_cli.gateway_connections_normalize import ConnectionStoreError
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with pytest.raises(ConnectionStoreError):
        store.save_connection({"kind": "ssh", "label": "Agent", "host": "a.lan", "agentExec": True})
    with pytest.raises(ConnectionStoreError):
        store.save_connection({"kind": "ssh", "label": "User", "host": "u.lan", "agentExec": True})


def test_ssh_control_socket_refcount_keeps_shared_master_open_for_other_chat(tmp_path):
    from terminal_backends.ssh import _acquire_control_socket_ref, _release_control_socket_ref
    sock = tmp_path / "shared.sock"
    _acquire_control_socket_ref(sock)
    _acquire_control_socket_ref(sock)
    assert _release_control_socket_ref(sock) is False
    assert _release_control_socket_ref(sock) is True


def test_desktop_terminal_approval_batch_does_not_prepare_named_machine_calls(monkeypatch):
    from agent.terminal_approval_batch import terminal_approval_batch, terminal_approval_runs, validate_prepared_terminal

    def make_call(cid, args):
        return SimpleNamespace(id=cid, function=SimpleNamespace(name="terminal", arguments=json.dumps(args)))

    agent = SimpleNamespace(
        session_id="s-batch", _current_turn_id="t-1", _interrupt_requested=False,
        _parse_tool_call=None, valid_tool_names={"terminal"},
    )
    calls = [
        make_call("c1", {"command": "hostname", "device": "rtx"}),
        make_call("c2", {"command": "nvidia-smi", "device": "rtx"}),
    ]
    runs = list(terminal_approval_runs(agent, calls))
    assert len(runs) == 1 and len(runs[0]) == 2  # grouped as non-batchable run

    monkeypatch.setattr("gateway.session_context.get_session_env", lambda k, d=None: "desktop" if k == "HERMES_SESSION_SOURCE" else d)
    monkeypatch.setattr("approval.gate._gateway_notify_cb", lambda _k: (lambda *_a, **_kw: None))
    with terminal_approval_batch(agent, calls, [], "task-1"):
        # device_dispatch strips "device" before calling _handle_terminal; must not raise.
        validate_prepared_terminal({"command": "hostname"})


@pytest.mark.parametrize("default", ["agent", "", None])
def test_desktop_terminal_approval_batch_accepts_the_explicit_default_device(default):
    """An explicit ``device: "agent"`` is the default, not a different command.

    ``device_dispatch`` strips the key before the registry handler runs, so a prepared batch slot
    holds args the terminal handler never sees in that shape; the guard must compare on the
    normalised form instead of failing the whole batch (#171805).
    """
    import agent.terminal_approval_batch as tab
    from agent.terminal_approval_batch import validate_prepared_terminal

    slot = SimpleNamespace(
        args={"command": "hostname", "device": default},
        decision={"approved": True},
        check_cancelled=lambda: None,
    )
    token = tab._slot.set(slot)
    try:
        def registry_dispatch(args, kwargs):
            validate_prepared_terminal(args)
            return "ok"

        # device_dispatch strips "device" before registry.dispatch: the batch must run.
        assert device_dispatch("terminal", {"command": "hostname", "device": default}, {}, "c1",
                               registry_dispatch) == "ok"
        assert slot.decision == {"approved": True}

        # A genuinely different command still invalidates the prepared decision.
        with pytest.raises(RuntimeError, match="Terminal arguments changed after approval preparation"):
            device_dispatch("terminal", {"command": "rm -rf build", "device": default}, {}, "c1",
                            registry_dispatch)
        assert slot.decision is None
    finally:
        tab._slot.reset(token)


def test_unsafe_dash_host_is_filtered_and_ssh_command_terminates_options(monkeypatch, tmp_path):
    from terminal_backends.ssh import SSHEnvironment

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store.save_connection({"kind": "ssh", "label": "Bad", "host": "-oProxyCommand=id", "agentExec": True})
    assert list_agent_machines() == ()

    monkeypatch.setattr(SSHEnvironment, "_establish_connection", lambda self: None)
    env = SSHEnvironment(host="devbox", user="", probe_only=True)
    try:
        cmd = env._build_ssh_command()
        assert cmd[-2:] == ["--", "devbox"]
    finally:
        env.cleanup()
