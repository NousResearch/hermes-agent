"""The ssh CLIENT env carries the session that runs the command, not the process-wide mirror.

A co-located observer can read an ssh client's /proc environ to learn which session drives a remote
command (e.g. a helper that maps an sshd session back to its client). ``os.environ["HERMES_SESSION_ID"]`` is
last-writer-wins on a multi-session gateway (every AIAgent construction rewrites it, mostly
background-review forks), so the SSH backend must bridge the session ContextVars into every
command's client env the way the local backend does (``local._inject_session_context_env``), and
keep session identity off connection plumbing.
"""

from __future__ import annotations

import contextvars
import os
import threading
from unittest.mock import MagicMock

import pytest

from gateway import session_context as sc
from terminal_backends import ssh as ssh_env
from terminal_backends.ssh import SSHEnvironment

_SESSION_NAMES = ("HERMES_SESSION_ID", "HERMES_SESSION_KEY", "HERMES_SESSION_ACTOR_ID",
                  "HERMES_SESSION_USER_ID", "HERMES_SESSION_PLATFORM")


@pytest.fixture
def bare_env(tmp_path, monkeypatch):
    """An SSHEnvironment with just the attributes command building needs (no connection)."""
    from terminal_backends import env_passthrough

    monkeypatch.setattr(env_passthrough, "get_all_passthrough", lambda: frozenset())
    env = object.__new__(SSHEnvironment)
    env.host, env.user, env.port, env.key_path = "h", "u", 22, ""
    env.control_dir = tmp_path
    env.control_socket = tmp_path / "0123456789abcdef.sock"
    return env


@pytest.fixture
def capture(monkeypatch):
    """Record the env of every client process the backend would spawn."""
    seen: list[dict] = []

    def _fake_popen_bash(cmd, stdin_data=None, **kwargs):
        seen.append({"kind": "command", "env": kwargs.get("env")})
        return MagicMock()

    def _fake_run(cmd, *a, **kwargs):
        seen.append({"kind": "plumbing", "env": kwargs.get("env")})
        return MagicMock(returncode=0, stdout="", stderr=b"")

    monkeypatch.setattr(ssh_env, "_popen_bash", _fake_popen_bash)
    monkeypatch.setattr(ssh_env.subprocess, "run", _fake_run)
    return seen


@pytest.fixture
def decoy_mirror(monkeypatch):
    """The process-wide mirror as a background-review fork left it."""
    monkeypatch.setenv("HERMES_SESSION_ID", "20260101_120000_f0f0f0")
    monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:slack:group:T0:C_OTHER:1.0")
    monkeypatch.setenv("HERMES_SESSION_ACTOR_ID", "U_SOMEONE_ELSE")
    monkeypatch.setattr(sc, "_session_context_engaged", True)


def _bind(session_id, session_key, actor):
    sc.reset_session_vars()
    sc.set_session_vars(platform="slack", session_key=session_key, session_id=session_id,
                        user_id=actor, chat_id="C1", thread_id="1.0")


def _session_view(env: dict | None) -> dict:
    assert env is not None, "client must get an explicit env, never inherit os.environ"
    return {k: env.get(k) for k in _SESSION_NAMES}


def test_two_concurrent_sessions_each_carry_their_own_identity(bare_env, capture, decoy_mirror):
    barrier = threading.Barrier(2)
    results: dict[str, dict] = {}

    def _turn(name, sid, key, actor):
        def _inside():
            _bind(sid, key, actor)
            barrier.wait()  # both turns bound before either spawns: the mirror cannot help
            seen_before = len(capture)
            bare_env._run_bash("echo probe")
            results[name] = next(e["env"] for e in capture[seen_before:] if e["kind"] == "command")
        contextvars.copy_context().run(_inside)

    threads = [threading.Thread(target=_turn, args=("a", "sess_a", "key:a", "U_A")),
               threading.Thread(target=_turn, args=("b", "sess_b", "key:b", "U_B"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    a, b = _session_view(results["a"]), _session_view(results["b"])
    assert (a["HERMES_SESSION_ID"], a["HERMES_SESSION_KEY"], a["HERMES_SESSION_ACTOR_ID"]) == ("sess_a", "key:a", "U_A")
    assert (b["HERMES_SESSION_ID"], b["HERMES_SESSION_KEY"], b["HERMES_SESSION_ACTOR_ID"]) == ("sess_b", "key:b", "U_B")
    assert "20260101_120000_f0f0f0" not in (a["HERMES_SESSION_ID"], b["HERMES_SESSION_ID"])


def test_engaged_context_without_a_bound_session_strips_the_mirror(bare_env, capture, decoy_mirror):
    """A thread that never bound a session (reaper, cron tick before bind) must not borrow the mirror."""
    def _inside():
        sc.reset_session_vars()
        bare_env._run_bash("true")
    contextvars.copy_context().run(_inside)
    env = capture[-1]["env"]
    for name in _SESSION_NAMES:
        assert name not in env, name


def test_bound_empty_value_is_passed_as_empty_not_inherited(bare_env, capture, decoy_mirror):
    """Bound "" (e.g. an actor cleared because another sender joined the turn) wins over the mirror."""
    def _inside():
        _bind("sess_a", "key:a", "U_A")
        sc._SESSION_ACTOR_ID.set("")
        bare_env._run_bash("true")
    contextvars.copy_context().run(_inside)
    env = capture[-1]["env"]
    assert env["HERMES_SESSION_ACTOR_ID"] == ""
    assert env["HERMES_SESSION_ID"] == "sess_a"


def test_unengaged_cli_keeps_the_mirror(bare_env, capture, monkeypatch):
    """A one-session CLI never bound ContextVars; its os.environ id is its own and is kept."""
    monkeypatch.setattr(sc, "_session_context_engaged", False)
    monkeypatch.setenv("HERMES_SESSION_ID", "cli_session")

    def _inside():
        sc.reset_session_vars()
        bare_env._run_bash("true")
    contextvars.copy_context().run(_inside)
    assert capture[-1]["env"]["HERMES_SESSION_ID"] == "cli_session"


def test_connection_plumbing_carries_no_session_identity(bare_env, capture, decoy_mirror, tmp_path):
    """Connect/home probes, scp, tar sync and mux exit belong to no turn: no HERMES_SESSION_* at all,
    even inside a bound session (the ControlMaster they may start must not freeze one)."""
    bare_env._remote_home = "/home/u"
    (tmp_path / "f.txt").write_text("x")

    def _inside():
        _bind("sess_a", "key:a", "U_A")
        bare_env._run_ssh("echo ok", timeout=5)
        bare_env._scp_upload(str(tmp_path / "f.txt"), "/home/u/.hermes/f.txt")
        bare_env._ssh_bulk_download(tmp_path / "out.tar")
        bare_env.control_socket.write_text("")  # cleanup() only exits masters whose socket exists
        bare_env._sync_manager = None
        bare_env.stop_all_processes = lambda: None
        bare_env.cleanup()
    contextvars.copy_context().run(_inside)

    plumbing = [e["env"] for e in capture if e["kind"] == "plumbing"]
    assert len(plumbing) >= 4
    for env in plumbing:
        assert env is not None
        for name in _SESSION_NAMES:
            assert name not in env, name


def test_passthrough_values_still_ride_the_client_env(bare_env, capture, decoy_mirror, monkeypatch):
    from terminal_backends import env_passthrough

    monkeypatch.setenv("NEXTCLOUD_URL", "https://next.example")
    monkeypatch.setattr(env_passthrough, "get_all_passthrough", lambda: frozenset({"NEXTCLOUD_URL"}))

    def _inside():
        _bind("sess_a", "key:a", "U_A")
        bare_env._run_bash("true")
    contextvars.copy_context().run(_inside)
    env = capture[-1]["env"]
    assert env["NEXTCLOUD_URL"] == "https://next.example"
    assert env["HERMES_SESSION_ID"] == "sess_a"


def test_task_local_session_id_never_touches_the_mirror(monkeypatch):
    monkeypatch.setenv("HERMES_SESSION_ID", "parent_session")

    def _inside():
        with sc.task_local_session_id():
            sc.set_current_session_id("fork_minted")
            assert sc._SESSION_ID.get() == "fork_minted"
        assert os.environ["HERMES_SESSION_ID"] == "parent_session"
        sc.set_current_session_id("root_after")  # outside the block a root agent still publishes
        assert os.environ["HERMES_SESSION_ID"] == "root_after"
    contextvars.copy_context().run(_inside)
