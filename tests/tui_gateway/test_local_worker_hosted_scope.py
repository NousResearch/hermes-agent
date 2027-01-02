"""The slash worker and ``cli.exec`` start another process that is told nothing of the caller's scope, so to it
every request is local. A hosted caller is refused before one is started or reused; what the TUI answers in its own
process still answers. These run the real RPC dispatch, pool and worker."""

import queue
import subprocess
from contextlib import nullcontext

import pytest

from agent.runtime_scope import bind_state
from approval import write_approval as wa
from hermes_cli import process_identity
from hermes_cli._startup_fast import project_root_str
from hermes_cli.plugins import discover_plugins
from hermes_constants import get_hermes_home
from hermes_scope import LOCAL_OWNER, LOCAL_TENANT, Fence, Principal, Scope
from terminal_backends import local as local_backend
from tools.context import HostedToolRefused
from tools.memory_tool import load_on_disk_store
from tui_gateway import server

SID = "worker-scope"
REFUSED = "not available to a hosted agent"
CONFIG = """quick_commands:
  mm: {type: alias, target: /memory}
  approve: {type: alias, target: /memory approve}
  plan: {type: exec, command: echo LOCAL-QUICK}
"""


def _hosted():
    ana = Principal("ana")
    return bind_state(Scope("acme", "bot", ana, owner=ana, can_administer=True))


def _hosted_turn():
    ana = Principal("ana")
    return bind_state(Scope("acme", "bot", ana, owner=ana, can_administer=False).for_turn("s", "t", Fence(1, 2)))


def _local():
    return bind_state(Scope(LOCAL_TENANT, str(get_hermes_home()), LOCAL_OWNER), hydrate_secrets=False)


class _Client:
    def __init__(self):
        self.replies = queue.Queue()

    def write(self, frame):
        if frame.get("id") == 1:
            self.replies.put(frame)
        return True


def _rpc(method, **params):
    client = _Client()
    assert server.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, client) is None
    return client.replies.get(timeout=60)


def _exec(command):
    return _rpc("slash.exec", session_id=SID, command=command)["result"]["output"]


@pytest.fixture
def record(monkeypatch):
    """A local profile's staged write, in a server whose plugins are loaded."""
    monkeypatch.setattr(server, "_hermes_home", get_hermes_home())
    (get_hermes_home() / "config.yaml").write_text(CONFIG, encoding="utf-8")
    discover_plugins()
    return wa.stage_write(wa.MEMORY, {"action": "add", "target": "memory", "content": "LOCAL-FACT"},
                          summary="LOCAL-PRIVATE", origin="foreground")


@pytest.fixture
def session(record, monkeypatch):
    session = {"agent": None, "session_key": SID, "history": [], "slash_worker": None}
    monkeypatch.setitem(server._sessions, SID, session)
    yield session
    if worker := session["slash_worker"]:
        worker.close()


@pytest.fixture
def touched(monkeypatch):
    """What a refused request must not reach: the model config, a child's environment, a process."""
    calls = []

    def spy(owner, name):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: calls.append(name) or real(*a, **k))
    spy(server, "_resolve_model")
    spy(server, "hermes_subprocess_env")
    spy(local_backend, "served_profile_child_env")
    spy(local_backend, "build_subprocess_env")
    spy(server, "spawn_owned")
    spy(process_identity, "spawn_owned")
    spy(subprocess, "Popen")
    return calls


@pytest.mark.parametrize("scope", [_hosted, _hosted_turn])
@pytest.mark.parametrize("command", [
    "/memory", "//MEMORY pending", "  /memory\tapprove all", "/memory approval on",
    "/memo pending", "/mem approve all",  # the worker expands a unique prefix
    "/mm approve all", "/approve all",  # and a quick command's alias
    "/config", "/title mine", "/model other/model", "/cron list", "/zzznope", "/",
])
def test_a_hosted_command_never_reaches_the_worker(record, session, touched, scope, command):
    config = (get_hermes_home() / "config.yaml").read_bytes()
    with scope():
        output = _exec(command)
    assert REFUSED in output and "LOCAL-PRIVATE" not in output
    assert session["slash_worker"] is None and touched == []
    assert [pending["id"] for pending in wa.list_pending(wa.MEMORY)] == [record["id"]]
    assert load_on_disk_store().memory_entries == [] and (get_hermes_home() / "config.yaml").read_bytes() == config


def test_a_worker_a_local_command_started_is_not_reused_for_a_hosted_one(record, session):
    assert "LOCAL-PRIVATE" in _exec("/memory pending")
    worker = session["slash_worker"]
    ran = worker._seq
    with _hosted():
        for command in ("/memory approve all", "/memo approve all", "/mm approve all", "/config"):
            assert REFUSED in _exec(command)
    assert worker._seq == ran and wa.pending_count(wa.MEMORY) == 1
    assert "LOCAL-PRIVATE" in _exec("/mm pending")
    assert session["slash_worker"] is worker and worker._seq == ran + 1


def test_a_hosted_memory_command_is_refused_before_the_session_lookup(record, monkeypatch):
    monkeypatch.setattr(server, "_sess_nowait", lambda *_a: pytest.fail("the session was looked up"))
    with _hosted():
        assert REFUSED in _rpc("slash.exec", session_id="gone", command="/memory pending")["result"]["output"]


def test_a_hosted_command_in_a_session_of_a_named_home_starts_nothing(session, touched):
    session["profile_home"] = str(get_hermes_home() / "profiles" / "b")
    with _hosted():
        assert REFUSED in _exec("/memory pending")
        assert "error" in _rpc("slash.exec", session_id=SID, command="/config")
    assert session["slash_worker"] is None and touched == []


def test_a_restart_in_a_hosted_scope_drops_the_worker_and_starts_none(session, touched):
    class Worker:
        closed = False

        def close(self):
            self.closed = True

    session["slash_worker"] = worker = Worker()
    with _hosted():
        server._restart_slash_worker(SID, session)
    assert worker.closed and session["slash_worker"] is None and touched == []


def test_the_worker_itself_refuses_a_hosted_start(touched):
    with _hosted(), pytest.raises(HostedToolRefused):
        server._SlashWorker("key", "model")
    assert touched == []


def test_a_hosted_quick_command_run_from_slash_exec_starts_nothing(session, touched):
    with _hosted():
        reply = _rpc("slash.exec", session_id=SID, command="/plan x")
    assert REFUSED in reply["error"]["message"] and touched == []
    assert _rpc("slash.exec", session_id=SID, command="/plan x")["result"]["output"] == "LOCAL-QUICK"


def test_a_hosted_command_answered_in_process_still_answers(session, touched):
    with _hosted():
        assert _exec("/model") == "Current model: (unknown)"
        assert "terminal-only" in _exec("/clear")
        assert _rpc("slash.exec", session_id=SID, command="/steer go")["result"]["message"] == "go"
        assert _rpc("slash.exec", session_id="gone", command="/config")["error"]["code"] == 4001
    assert touched == [] and session["slash_worker"] is None


@pytest.mark.parametrize("scope", [_hosted, _hosted_turn])
@pytest.mark.parametrize("params", [{}, {"profile": "default"}], ids=["bare", "profile"])
def test_a_hosted_shell_exec_starts_nothing(record, touched, tmp_path, scope, params):
    """The profile bind around the handler refuses a hosted caller, before the command is read."""
    with scope():
        reply = _rpc("shell.exec", command=f"echo LOCAL > {tmp_path / 'ran'}", **params)
    assert "inside a hosted scope" in reply["error"]["message"] and touched == [] and not (tmp_path / "ran").exists()


@pytest.mark.parametrize("scope", [nullcontext, _local], ids=["unscoped", "local"])
def test_a_local_shell_exec_still_runs(record, scope):
    with scope():
        assert _rpc("shell.exec", command="echo LOCAL-SHELL")["result"] == {"stdout": "LOCAL-SHELL\n", "stderr": "", "code": 0}
        assert "blocked" in _rpc("shell.exec", command="rm -rf /")["error"]["message"]


@pytest.mark.parametrize("argv", [["--version"], ["memory", "pending"], ["setup"], []])
def test_a_hosted_cli_exec_starts_nothing(touched, argv):
    with _hosted():
        result = _rpc("cli.exec", argv=argv)["result"]
    assert result["blocked"] is True and result["code"] == -1 and REFUSED in result["hint"]
    assert touched == []


@pytest.mark.parametrize("scope", [nullcontext, _local, _hosted], ids=["unscoped", "local", "hosted"])
def test_a_malformed_request_keeps_its_own_error(touched, scope):
    with scope():
        for argv in ("--version", None, ["memory", 1]):
            assert _rpc("cli.exec", argv=argv)["error"]["code"] == 4003
        for command in (None, 7, ["/memory"], {"name": "memory"}):
            assert _rpc("slash.exec", session_id="gone", command=command)["error"]["code"] == 4001
    assert touched == []


@pytest.mark.parametrize("scope", [nullcontext, _local], ids=["unscoped", "local"])
def test_a_local_command_is_not_resolved_before_the_session_lookup(monkeypatch, scope):
    resolved = []
    monkeypatch.setattr(server, "_resolve_name", lambda name: resolved.append(name) or name)
    with scope():
        assert _rpc("slash.exec", session_id="gone", command="/memory pending")["error"]["code"] == 4001
    assert resolved == []


@pytest.mark.parametrize("scope", [nullcontext, _local], ids=["unscoped", "local"])
def test_a_local_cli_exec_still_runs(record, scope, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", project_root_str())  # the test interpreter has no hermes installed
    with scope():
        result = _rpc("cli.exec", argv=["config", "path"])["result"]
        assert _rpc("cli.exec", argv=["setup"])["result"]["hint"] == server._cli_exec_blocked(["setup"])
    assert result["blocked"] is False and result["code"] == 0, result
    assert result["output"] == str(get_hermes_home() / "config.yaml")


@pytest.mark.parametrize("scope", [nullcontext, _local], ids=["unscoped", "local"])
@pytest.mark.parametrize("name", ["/memory", "/MEMORY", "/memo", "/mm"])
def test_a_local_command_lists_and_applies_in_the_worker(record, session, scope, name):
    with scope():
        assert "LOCAL-PRIVATE" in _exec(f"{name} pending")
        assert "Approved 1 memory write(s)." in _exec(f"{name} approve {record['id']}")
    assert session["slash_worker"] is not None and wa.pending_count(wa.MEMORY) == 0
    assert load_on_disk_store().memory_entries == ["LOCAL-FACT"]
