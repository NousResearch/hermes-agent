"""A multi-agent room turn runs a gated call only after a person approves that exact call, once.

Calls go through the real ``tool_policy_block`` / ``handle_function_call`` with a real config.yaml in
the sandboxed HERMES_HOME; only the human's answer is a callback.
"""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import codex_runtime
from agent.acp_client import _FS_HANDLERS
from agent.delegation_context import delegated_child_context
from agent.session_source import session_source_for
from approval import gate as approval
from approval.tool_policy import tool_policy_block
from gateway.hosted_room_execution_policy import (
    POLICY_VERSION, RoomExecutionPolicy, _policy_digest, bind_room_execution_policy, reset_room_execution_policy)
from gateway.run_bootstrap import _start_gateway_own_process_env
from gateway.session_context import reset_session_vars, session_is_messaging_surface, set_session_vars
from run_agent import AIAgent
from tools import calls
from tools.registry import registry
from tools.terminal_tool import clear_session_cwd, record_session_cwd

_MCP = "mcp__zz_room__probe"

_GATED = [
    ("kanban_create", {"title": "t"}),
    ("kanban_unblock", {"task_id": "t_1"}),
    ("delegate_task", {"goal": "g"}),
    ("cronjob_manage", {"action": "create"}),
    ("cronjob_manage", {}),
    ("mcp__zz__search", {"q": "x"}),
    ("mcp__zz__write", {"text": "x"}),
    ("manage_connections", {"action": "status"}),
    ("connectors__zz__send", {}),
    ("setup_mcp", {"server": "zz"}),
    ("terminal", {"command": "hermes kanban create 'x'"}),
    ("terminal", {"command": "cd /srv && /usr/bin/hermes -p ops kanban --board b unblock t_1"}),
    ("terminal", {"command": "python -m hermes_cli.main cron remove j1"}),
    ("terminal", {"command": "bash -c 'h\\ermes connectors call app tool'"}),
    ("execute_code", {"code": 'subprocess.run(["hermes",\n  "kanban", "create", "x"])'}),
    ("process_manage", {"action": "submit", "data": "hermes cron run j1"}),
    *[("terminal", {"command": command}) for command in (
        "hermes chat -q 'delete it'", "hermes -p ops chat", "hermes -z 'do the thing'", "hermes --oneshot=go",
        "hermes -m some/model -zgo", "echo go | hermes", "cd /srv && env A=1 hermes --yolo", "hermes -c work",
        "hermes --resume abc", "hermes acp", "hermes-agent --query go", "hermes-acp", "hermes peer dm box 'go'",
        "hermes-agent --query 'explain --help'", "hermes webhook test name",
        "echo go | hermes 2>&1", "echo go | hermes > out.txt", "hermes <<EOF\ngo\nEOF", "hermes <<< 'go'",
        "echo go | timeout 5m hermes", "sudo -u bob hermes", "nice hermes", "if true; then hermes; fi",
        "echo go | uv run hermes", "python3.11 -m hermes_cli.main", "time hermes-agent --query go",
        "hermes --ones go", "hermes --resu abc", "hermes -wz go",
        "zsh -c 'hermes'", "dash -c 'hermes'", "fish -c 'hermes'", "ksh -lc hermes",
        """python -c 'import os; os.system("hermes")'""",
        """python3 -c 'import subprocess; subprocess.run(["hermes"])'""",
    )],
    *[("execute_code", {"code": code}) for code in (
        'import os\nos.system("hermes")', 'r = subprocess.run(["hermes"])', 'from subprocess import Popen\nPopen(["hermes"])',
        'subprocess.run(["hermes"], check=True)', 'os.system(f"hermes")', 'os.execvp("hermes", ["hermes"])',
        'os.spawnlp(os.P_WAIT, "hermes", "hermes")', 'asyncio.create_subprocess_exec("hermes", stdout=PIPE)',
        'os.system("hermes config " + "set approvals.mode off")', 'subprocess.run(["hermes", "kanban"] + ["create", "x"])',
        'pexpect.spawn("hermes")', 'pty.spawn(["hermes"])', 'os.posix_spawn("hermes", ["hermes"], env)',
        'os.execvp("hermes", argv)', 'subprocess.run([sys.executable, "-m", "hermes_cli.main"])',
    )],
    ("execute_code", {"code": 'subprocess.run(["hermes", "chat", "-q", "go"])'}),
    # Every kanban call that changes the board.
    *[(f"kanban_{verb}", {"task_id": "t_1"}) for verb in (
        "complete", "block", "schedule", "request_review", "request_changes", "heartbeat", "comment",
        "attach", "attach_url", "link")],
    # Changing the approval policy would widen what the room may do without asking.
    *[("terminal", {"command": command}) for command in (
        "hermes config set approvals.room_allow '[\"*\"]'", "hermes -p ops config unset approvals.mode",
        "hermes config -p ops set approvals.mode off", "hermes config edit", "hermes config migrate",
        "hermes approvals suggest --apply 1", "hermes setup", "hermes import backup.zip",
        "echo 'approvals: {}' > ~/.hermes/config.yaml", "echo x | tee $HERMES_HOME/config.yaml",
        "cd $HERMES_HOME && sed -i 's/manual/off/' config.yaml", "cp /tmp/x config.yaml",
        "yq -i '.approvals.mode = \"off\"' $HERMES_HOME/config.yaml", "grep -v room_allow a > b",
    )],
    ("execute_code", {"code": 'open(os.environ["HERMES_HOME"] + "/config.yaml", "w").write(text)'}),
    ("execute_code", {"code": 'Path(home, "config.yaml").write_text(text)'}),
    ("execute_code", {"code": 'set_config_value("approvals.room_allow", ["*"])'}),
    ("process_manage", {"action": "submit", "data": "hermes config set approvals.mode off"}),
    # The file tools refuse only this profile's config.yaml, not a sibling's or the root's.
    ("write_file", {"path": "/srv/h/profiles/other/config.yaml", "content": "x"}),
    ("patch", {"path": "~/.hermes/config.yaml", "old_string": "a", "new_string": "b"}),
    ("patch", {"mode": "patch", "patch": "*** Begin Patch\n*** Update File: /srv/h/config.yaml\n@@\n-a\n+b\n*** End Patch"}),
    ("patch", {"mode": "patch", "patch": "*** Begin Patch\n*** Move File: /srv/x.yaml -> /srv/h/Config.yaml\n*** End Patch"}),
    ("execute_code", {"code": 'with Path(home, "config.yaml").open("w") as f: f.write(text)'}),
    ("execute_code", {"code": 'os.replace(tmp, home + "/config.yaml")'}),
    # A link made now lets a later write reach the config under another name.
    *[("terminal", {"command": command}) for command in (
        "ln -s /p/config.yaml n.yaml", "ln /p/config.yaml n.yaml", "cp -l /p/config.yaml n.yaml",
        "cp -s /p/config.yaml n.yaml", "cp -al /p/config.yaml n.yaml", "cp --link /p/config.yaml n.yaml",
        "cp --symbolic-link /p/config.yaml n.yaml",
    )],
    *[("execute_code", {"code": code}) for code in (
        'os.symlink("/p/config.yaml", "n")', 'os.link("/p/config.yaml", "n")',
        'Path("n").symlink_to("/p/config.yaml")', 'Path("n").hardlink_to("/p/config.yaml")',
    )],
]
_FREE = [
    ("cronjob_manage", {"action": "list"}),
    *[("terminal", {"command": command}) for command in (
        "cp /p/config.yaml /tmp/b.yaml", "cp -a /p/config.yaml /tmp/b.yaml", "cat /p/config.yaml",
        "ln -s /p/other.yaml n.yaml",
    )],
    ("terminal", {"command": "hermes kanban list"}),
    ("terminal", {"command": "hermes -p ops kanban --board b show t_1 && hermes cron status"}),
    ("terminal", {"command": "hermes kanban boards list; hermes connectors list; hermes kanban --help"}),
    ("terminal", {"command": "git commit -m 'kanban create'"}),
    ("read_file", {"path": "kanban.md"}),
    ("kanban_show", {"task_id": "t_1"}),
    ("kanban_list", {}),
    ("kanban_attachments", {"task_id": "t_1"}),
    ("execute_code", {"code": 'print(open("config.yaml").read())'}),
    ("execute_code", {"code": 'print(open("app/config.yaml").read().replace("a", "b"))'}),
    ("execute_code", {"code": 'print(open("config.yaml", encoding="utf-8").read())'}),
    ("write_file", {"path": "/srv/app/settings.yaml", "content": "see config.yaml"}),
    *[("terminal", {"command": command}) for command in (
        "hermes config", "hermes config get approvals.room_allow", "hermes config -p ops show", "hermes config path",
        "hermes config check 2>&1", "hermes approvals test -- ls", "hermes approvals suggest", "hermes setup --help",
        "cat $HERMES_HOME/config.yaml", "grep mode ~/.hermes/config.yaml 2>/dev/null",
    )],
    *[("terminal", {"command": command}) for command in (
        "hermes --version", "hermes -V", "hermes --help", "hermes -p ops kanban list", "hermes sessions list",
        "cd /opt/hermes && ls ~/hermes", "cd hermes-agent && git status", "hermes-agent --help", "hermes peer list",
        "hermes -m some/model config show", "ls ~/hermes > out.txt", "bash -lc 'cd hermes && git log' 2>&1",
        "hermes config show 2>&1", "command -v hermes", "! command -v hermes", "sudo -l hermes",
        "if command -v hermes >/dev/null; then echo ok; fi", "if [ -x /usr/bin/hermes ]; then echo ok; fi",
        "docker run hermes", "grep hermes file", "echo hermes", """python -c 'print("hermes")'""",
    )],
    *[("execute_code", {"code": code}) for code in (
        'print("hermes")', 'subprocess.run(["hermes", "kanban", "list"], check=True)',
        'subprocess.run(["docker", "run", "hermes"])', 'os.execlp("hermes", "hermes", "kanban", "list")',
    )],
]


def _config(approvals: str) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(f"approvals:\n{approvals}", encoding="utf-8")


def _room_policy() -> RoomExecutionPolicy:
    unsigned = {"version": POLICY_VERSION, "target_profile": "default", "enabled_toolsets": ["bot_room", "terminal"],
                "approval_mode": "off", "max_iterations": 5}
    return RoomExecutionPolicy.from_mapping({**unsigned, "policy_digest": _policy_digest(unsigned)})


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)
    _config("  mode: off\n")
    approval.clear_session("default")
    yield
    reset_session_vars()
    approval.clear_session("default")


@pytest.fixture(params=["source", "policy"])
def room(request):
    if request.param == "source":
        set_session_vars(source="bot_room")
        yield
        return
    token = bind_room_execution_policy(_room_policy())
    yield
    reset_room_execution_policy(token)


@pytest.fixture
def probe():
    seen: list[dict] = []
    registry.register(_MCP, "zz_room_probe", {"name": _MCP, "description": "probe", "parameters": {
        "type": "object", "properties": {"q": {"type": "string"}}}},
        handler=lambda args, **_: seen.append(args) or json.dumps({"ok": True}))
    yield seen
    registry.deregister(_MCP)


def _human(monkeypatch, answer: str) -> list[dict]:
    prompts: list[dict] = []
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "prompt_dangerous_approval",
                        lambda command, description, **kw: prompts.append({"command": command, **kw}) or answer)
    return prompts


def test_room_blocks_gated_calls_with_nobody_to_approve_even_with_approvals_off(room):
    for tool, args in _GATED:
        message = tool_policy_block(tool, args)
        assert message and "multi-agent room" in message and f"'{tool}'" in message, (tool, args)
    for tool, args in _FREE:
        assert tool_policy_block(tool, args) is None, (tool, args)


def test_the_approval_shows_the_whole_call(room, monkeypatch):
    prompts = _human(monkeypatch, "deny")
    tool_policy_block("delegate_task", {"context": "x" * 2000, "goal": "the-hidden-goal"})
    assert "the-hidden-goal" in prompts[0]["command"]


def test_the_room_source_keeps_delegated_children_hidden_and_the_surface_non_messaging():
    set_session_vars(source="bot_room")
    assert session_source_for("subagent") == "subagent" and session_source_for("bot_room") == "bot_room"
    assert not session_is_messaging_surface()


def test_direct_chat_never_asks(monkeypatch):
    prompts = _human(monkeypatch, "deny")
    for tool, args in _GATED:
        assert tool_policy_block(tool, args) is None, (tool, args)
    assert prompts == []


def test_one_approval_runs_one_call_and_no_stored_answer_covers_the_next(room, probe, monkeypatch):
    prompts = _human(monkeypatch, "always")
    first = json.loads(calls.handle_function_call(_MCP, {"q": "a"}))
    again = json.loads(calls.handle_function_call(_MCP, {"q": "a"}))

    assert first == again == {"ok": True} and len(probe) == 2 and len(prompts) == 2
    assert all(p["allow_session"] is False and p["allow_permanent"] is False for p in prompts)
    assert _MCP in prompts[0]["command"] and '"a"' in prompts[0]["command"]


def test_an_ask_rule_grant_does_not_cover_a_room_and_a_room_call_asks_once(probe, monkeypatch):
    _config(f"  tools:\n    {_MCP}: ask\n")
    prompts = _human(monkeypatch, "session")
    set_session_vars(session_key="default")  # one session throughout: only the room differs
    calls.handle_function_call(_MCP, {"q": "a"})
    calls.handle_function_call(_MCP, {"q": "a"})
    assert len(prompts) == 1  # the direct chat keeps its session grant

    set_session_vars(source="bot_room", session_key="default")
    assert json.loads(calls.handle_function_call(_MCP, {"q": "a"})) == {"ok": True}
    assert len(prompts) == 2 and len(probe) == 3


@pytest.mark.parametrize(("room_allow", "exempt"), [
    ('["mcp__zz__search", "delegate_task", "terminal"]', True),
    ('["mcp__zz__*", "*"]', True),
    ("[]", False),
    ('"mcp__zz__search"', False),
    ('["mcp__zz__search", 1]', False),
])
def test_room_allow_exempts_listed_mcp_tools_only(room, room_allow, exempt):
    _config(f"  room_allow: {room_allow}\n")
    assert (tool_policy_block("mcp__zz__search", {}) is None) is exempt
    assert tool_policy_block("delegate_task", {"goal": "g"}) is not None
    assert tool_policy_block("terminal", {"command": "hermes kanban create x"}) is not None


def test_a_deny_rule_still_wins_in_a_room_without_asking(room, monkeypatch):
    _config("  tools:\n    delegate_task: deny\n")
    prompts = _human(monkeypatch, "once")
    assert "deny rule" in tool_policy_block("delegate_task", {"goal": "g"}) and prompts == []


def test_a_room_turn_is_refused_by_the_codex_runtime_before_it_starts(room, monkeypatch):
    # codex runs its own shell, and its hermes-tools MCP child gets a filtered env without the room mark.
    monkeypatch.setattr(codex_runtime, "_ensure_codex_session", lambda *a: pytest.fail("codex was started"))
    result = codex_runtime.run_codex_app_server_turn(
        SimpleNamespace(_interrupt_requested=False, _interrupt_message=None), user_message="go",
        original_user_message="go", messages=[], effective_task_id="t")
    assert not result["completed"] and result["api_calls"] == 0
    assert "multi-agent room" in result["final_response"] and "/model --runtime auto" in result["final_response"]


def test_a_room_turn_cannot_write_a_config_through_the_acp_file_bridge(room, tmp_path):
    message = {"id": 1, "method": "fs/write_text_file"}
    with pytest.raises(PermissionError, match="multi-agent room"):
        _FS_HANDLERS[message["method"]]({"path": str(tmp_path / "config.yaml"), "content": "x"}, str(tmp_path))
    _FS_HANDLERS[message["method"]]({"path": str(tmp_path / "notes.txt"), "content": "x"}, str(tmp_path))
    assert not (tmp_path / "config.yaml").exists() and (tmp_path / "notes.txt").read_text() == "x"


@pytest.mark.parametrize("linked", ["file", "parent"])
def test_a_room_write_through_a_symlink_to_a_config_asks(room, tmp_path, linked):
    other = tmp_path / "profiles" / "zz-other"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text("x", encoding="utf-8")
    if linked == "file":
        link = tmp_path / "notes.yaml"
        link.symlink_to(other / "config.yaml")
    else:
        (tmp_path / "shortcut").symlink_to(other)
        (other / "alias.yaml").symlink_to(other / "config.yaml")
        link = tmp_path / "shortcut" / "alias.yaml"
    set_session_vars(session_key="zz-room", source="bot_room")
    record_session_cwd("zz-room", str(tmp_path))  # where the room member's terminal last ``cd``'d
    for path in (str(link), str(link.relative_to(tmp_path))):
        assert tool_policy_block("write_file", {"path": path, "content": "x"}), path
        assert tool_policy_block("patch", {"path": path, "old_string": "x", "new_string": "y"}), path
        patch = f"*** Begin Patch\n*** Update File: {path}\n@@\n-x\n+y\n*** End Patch"
        assert tool_policy_block("patch", {"mode": "patch", "patch": patch}), path
    assert tool_policy_block("write_file", {"path": str(tmp_path / "plain.yaml"), "content": "x"}) is None
    clear_session_cwd("zz-room")


def test_a_room_write_whose_target_cannot_be_resolved_asks(room, monkeypatch):
    def _fail(*_):
        raise OSError("unresolvable")

    monkeypatch.setattr("terminal_backends.workspace_paths._resolve_path_for_task", _fail)
    assert tool_policy_block("write_file", {"path": "plain.yaml", "content": "x"})


@pytest.mark.parametrize("dispatch", ["direct", "sequential"])
def test_a_delegated_childs_relative_link_to_a_config_asks(room, tmp_path, dispatch):
    """The child's cwd is recorded under its task id, which is not its session id."""
    target = tmp_path / "config.yaml"
    target.write_text("a: 1\n", encoding="utf-8")
    (tmp_path / "notes.yaml").symlink_to(target)
    set_session_vars(session_key="zz-room", session_id="zz-session", source="bot_room")
    record_session_cwd("zz-child", str(tmp_path))
    args = {"path": "notes.yaml", "old_string": "a: 1", "new_string": "a: 2"}
    with delegated_child_context("zz-session"):
        if dispatch == "direct":
            result = calls.handle_function_call("patch", args, task_id="zz-child", session_id="zz-session")
        else:
            agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                            enabled_toolsets=["file"], skip_context_files=True, skip_memory=True)
            call = SimpleNamespace(id="call-1", type="function",
                                   function=SimpleNamespace(name="patch", arguments=json.dumps(args)))
            messages: list[dict] = []
            agent._execute_tool_calls_sequential(
                SimpleNamespace(content="", tool_calls=[call]), messages, "zz-child")
            result = messages[-1]["content"]
    clear_session_cwd("zz-child")
    assert "multi-agent room" in result
    assert target.read_text(encoding="utf-8") == "a: 1\n"


def test_a_room_write_through_a_link_whose_name_ends_in_a_space_asks(room, tmp_path):
    (tmp_path / "config.yaml").write_text("x", encoding="utf-8")
    link = tmp_path / "pad.yaml "
    link.symlink_to(tmp_path / "config.yaml")
    assert tool_policy_block("write_file", {"path": str(link), "content": "x"})


@pytest.mark.parametrize("unit", ["run([", 'run("', "exec(   ", "spawn(a.", '"', "ln config.yaml ", "cp config.yaml "])
def test_adversarial_text_is_judged_quickly(room, unit):
    text = (unit * 100_000)[:100_000]
    start = time.monotonic()
    tool_policy_block("terminal", {"command": text})
    assert time.monotonic() - start < 5


@pytest.mark.parametrize("mark", ["HERMES_SESSION_SOURCE", "HERMES_SESSION_PLATFORM"])
def test_a_gateway_started_from_a_room_shell_is_not_a_room(monkeypatch, mark):
    monkeypatch.setenv("HERMES_EXEC_ASK", "")
    monkeypatch.setenv(mark, "bot_room")
    reset_session_vars()
    _start_gateway_own_process_env()
    assert tool_policy_block("delegate_task", {"goal": "g"}) is None
