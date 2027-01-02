"""Regression tests for lazy Windows Git Bash session initialization in LocalEnvironment."""

import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from terminal_backends.local import LocalEnvironment

pytestmark = pytest.mark.platforms("windows")


def test_local_env_defers_git_bash_init_until_first_execute(tmp_path):
    """Constructing LocalEnvironment on Windows must not eagerly spawn Git Bash;
    the first execute() call initializes the session once."""
    orig_init = LocalEnvironment._init_session_impl
    calls = []

    def tracking_init(self, **kwargs):
        calls.append((self.cwd, kwargs))
        return orig_init(self, **kwargs)

    with patch.object(LocalEnvironment, "_init_session_impl", tracking_init):
        env = LocalEnvironment(cwd=str(tmp_path))
        assert env._session_initialized is False
        assert calls == []

        res = env.execute("echo ready")
        assert res["returncode"] == 0
        assert "ready" in res["output"]
        assert env._session_initialized is True
        assert len(calls) == 1
        assert calls[0][1].get("move_session") is False

        # Second shell call reuses the initialized session without re-running init_session.
        res2 = env.execute("echo again")
        assert res2["returncode"] == 0
        assert "again" in res2["output"]
        assert len(calls) == 1


def test_deferred_init_does_not_replace_deleted_session_cwd(tmp_path):
    """Deleting the session directory before first execute() must keep strict exit 126
    and report cwd_fallback when allowed instead of silently moving self.cwd."""
    work = tmp_path / "work"
    work.mkdir()
    env = LocalEnvironment(cwd=str(work))
    try:
        shutil.rmtree(work)
        strict = env.execute("pwd")
        assert strict["returncode"] == 126, strict
        assert env.cwd == str(work)

        override = env.execute("echo ok", cwd=str(tmp_path))
        assert override["returncode"] == 0, override
        assert env.cwd == str(work)

        fb = env.execute("echo recovered", allow_cwd_fallback=True)
        assert fb["returncode"] == 0, fb
        assert fb.get("cwd_fallback") is not None
    finally:
        env.cleanup()


def test_interrupted_deferred_init_skips_command_and_retries_next_call(tmp_path):
    """An interrupted first deferred startup returns 130 without running the command
    and leaves startup retryable so the next command creates the snapshot."""
    env = LocalEnvironment(cwd=str(tmp_path))
    marker = tmp_path / "should_not_exist.txt"
    orig_wait = env._wait_for_process
    first = [True]

    def interrupt_first_wait(proc, timeout=60, **kwargs):
        if first[0]:
            first[0] = False
            proc.kill()
            proc.wait(timeout=5)
            return {"output": "[Command interrupted]", "returncode": 130, "hermes_interrupted": True}
        return orig_wait(proc, timeout=timeout, **kwargs)

    try:
        with patch.object(env, "_wait_for_process", side_effect=interrupt_first_wait):
            r1 = env.execute(f"echo bad > {marker.as_posix()}")
            assert r1["returncode"] == 130 and r1.get("hermes_interrupted") is True
            assert not marker.exists()
            assert env._session_initialized is False
            assert env._snapshot_ready is False

            # Next command retries snapshot startup and persists exported variables.
            r2 = env.execute("export LAZY_RETRY_VAR=persisted_ok && echo $LAZY_RETRY_VAR")
            assert r2["returncode"] == 0 and "persisted_ok" in r2["output"]
            assert env._session_initialized is True
            assert env._snapshot_ready is True

            r3 = env.execute("printf '%s' \"$LAZY_RETRY_VAR\"")
            assert r3["returncode"] == 0 and r3["output"] == "persisted_ok"
    finally:
        env.cleanup()


def _hang_login_bash(monkeypatch):
    """Make every login shell hang; plain ``bash -c`` keeps working."""
    orig_run = LocalEnvironment._run_bash
    logins = []

    def run_bash(self, cmd, *, login=False, **kwargs):
        if login:
            logins.append(cmd)
        return orig_run(self, "sleep 300" if login else cmd, login=False, **kwargs)

    monkeypatch.setattr(LocalEnvironment, "_run_bash", run_bash)
    return logins


def test_hung_login_bash_falls_back_on_first_command(tmp_path, monkeypatch):
    """A login shell that never returns costs one startup limit, then commands run without it."""
    logins = _hang_login_bash(monkeypatch)
    monkeypatch.setattr(LocalEnvironment, "_snapshot_timeout", 2)
    env = LocalEnvironment(cwd=str(tmp_path), timeout=60)
    try:
        for text in ("first", "second"):
            res = env.execute(f"echo {text}")
            assert res["returncode"] == 0 and text in res["output"], res
        assert env._prefer_nonlogin is True
        assert len(logins) == 1
    finally:
        env.cleanup()


def test_startup_is_not_charged_to_a_short_command_timeout(tmp_path, monkeypatch):
    """A first command, and one waiting behind it, still run when startup outlasts their timeout.

    The shell is faked so only startup takes time and process speed cannot decide the result."""
    waits = []
    finished = threading.Event()  # set early only if a command gave up on startup

    def fake_wait(self, proc, timeout=60, **kwargs):
        waits.append((proc.login, timeout))
        if proc.login:
            finished.wait(timeout=1.5)
        return {"output": "", "returncode": 0}

    monkeypatch.setattr(
        LocalEnvironment, "_run_bash", lambda self, cmd, *, login=False, **kwargs: SimpleNamespace(pid=None, login=login))
    monkeypatch.setattr(LocalEnvironment, "_wait_for_process", fake_wait)
    env = LocalEnvironment(cwd=str(tmp_path))

    def run(text):
        try:
            return env.execute(f"echo {text}", timeout=1)
        finally:
            finished.set()

    try:
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(run, ("one", "two")))
        assert [res["returncode"] for res in results] == [0, 0], results
        assert waits == [(True, env._snapshot_timeout), (False, 1), (False, 1)]
    finally:
        env.cleanup()


def test_worker_thread_stop_via_acting_for_tid_interrupts_deferred_startup(tmp_path, monkeypatch):
    """A plugin/middleware worker thread with acting_for_tid honors parent /stop during startup."""
    from tools import context as tool_ctx

    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    parent_tid = threading.get_ident()
    observed = {}

    def fake_init_impl(self, *, move_session=True):
        observed["acting_for_tid"] = tool_ctx.acting_for_tid.get()
        observed["is_interrupted"] = tool_ctx.is_interrupted()
        self._init_session_transient_result = (
            {"output": "[Command interrupted]", "returncode": 130, "hermes_interrupted": True}
            if observed["is_interrupted"] else None
        )

    monkeypatch.setattr(LocalEnvironment, "_init_session_impl", fake_init_impl)
    worker_result = {}

    def worker():
        token = tool_ctx.acting_for_tid.set(parent_tid)
        try:
            worker_result["res"] = env._run_deferred_init()
        finally:
            tool_ctx.acting_for_tid.reset(token)

    tool_ctx.set_interrupt(True, thread_id=parent_tid)
    try:
        t = threading.Thread(target=worker)
        t.start()
        t.join(timeout=10)
        assert not t.is_alive()
    finally:
        tool_ctx.set_interrupt(False, thread_id=parent_tid)
        env.cleanup()

    assert observed["acting_for_tid"] == parent_tid
    assert observed["is_interrupted"] is True
    assert worker_result["res"] is not None
    assert worker_result["res"]["returncode"] == 130
    assert worker_result["res"].get("hermes_interrupted") is True


def test_stale_creator_acting_for_tid_does_not_cancel_plain_caller(tmp_path, monkeypatch):
    """Creating LocalEnvironment under a worker acting_for_tid must not leak that old
    worker's interrupt into a later plain caller's deferred startup."""
    from tools import context as tool_ctx

    stale_tid = threading.get_ident()
    tok = tool_ctx.acting_for_tid.set(stale_tid)
    try:
        env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    finally:
        tool_ctx.acting_for_tid.reset(tok)

    seen = {}

    def fake_init_impl(self, *, move_session=True):
        seen["acting_for_tid"] = tool_ctx.acting_for_tid.get()
        seen["is_interrupted"] = tool_ctx.is_interrupted()
        self._init_session_transient_result = None
        self._snapshot_ready = True
        self._session_initialized = True

    monkeypatch.setattr(LocalEnvironment, "_init_session_impl", fake_init_impl)
    plain_result = {}

    def plain_caller():
        plain_result["early"] = env._prepare_to_execute()

    tool_ctx.set_interrupt(True, thread_id=stale_tid)
    try:
        t = threading.Thread(target=plain_caller)
        t.start()
        t.join(timeout=10)
        assert not t.is_alive()
    finally:
        tool_ctx.set_interrupt(False, thread_id=stale_tid)
        env.cleanup()

    assert seen["acting_for_tid"] is None
    assert seen["is_interrupted"] is False
    assert plain_result["early"] is None
    assert env._session_initialized is True


def test_interrupt_during_nonlogin_fallback_probe_skips_command_and_retries(tmp_path, monkeypatch):
    """A /stop during _probe_nonlogin_fallback returns 130 without running the command
    and leaves deferred startup retryable so the next command probes bash -c cleanly."""
    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    calls = []

    def fake_run_bash(self, cmd, *, login=False, timeout=60, **kwargs):
        calls.append(("run", login, cmd == "true"))
        return SimpleNamespace(pid=None, login=login, is_probe=(cmd == "true"))

    probe_count = [0]

    def fake_wait(self, proc, timeout=60, **kwargs):
        if proc.login:
            return {"output": "[timed out]", "returncode": 124, "hermes_timed_out": True}
        if proc.is_probe:
            probe_count[0] += 1
            if probe_count[0] == 1:
                return {"output": "[Command interrupted]", "returncode": 130, "hermes_interrupted": True}
            return {"output": "", "returncode": 0}
        return {"output": "command_ran", "returncode": 0}

    monkeypatch.setattr(LocalEnvironment, "_run_bash", fake_run_bash)
    monkeypatch.setattr(LocalEnvironment, "_wait_for_process", fake_wait)
    try:
        r1 = env.execute("echo should_not_run")
        assert r1["returncode"] == 130 and r1.get("hermes_interrupted") is True
        assert env._session_initialized is False
        assert env._prefer_nonlogin is False
        assert not any(not login and not is_probe for _, login, is_probe in calls)

        r2 = env.execute("echo runs_after_retry")
        assert r2["returncode"] == 0 and "command_ran" in r2["output"]
        assert env._session_initialized is True
        assert env._prefer_nonlogin is True
    finally:
        env.cleanup()


def test_interrupted_first_check_never_poisons_executable_or_sort_capability(tmp_path):
    from tools.builtin.files.operations import ShellFileOperations

    env = LocalEnvironment(cwd=str(tmp_path))
    stopped = {"output": "[Command interrupted]", "returncode": 130, "hermes_interrupted": True}
    answers = [stopped, {"output": "yes", "returncode": 0},
               stopped, {"output": "ripgrep 14.1.0", "returncode": 0}]
    try:
        ops = ShellFileOperations(env)
        with patch.object(env, "execute", side_effect=answers) as execute:
            assert not ops.shell.has_command("find")
            assert ops.shell.has_command("find")
            assert ops.shell.has_command("find")
            probe = ops.searcher._modified_rg_capability_error
            error = probe("rg")
            assert error is not None and "interrupt" in error.lower()
            assert probe("rg") is None
            assert probe("rg") is None
            assert execute.call_count == 4
    finally:
        env.cleanup()


def test_git_bash_absolute_roots_use_lookup_cwd_after_the_session_folder_is_removed(tmp_path):
    from tools.builtin.files.operations import ShellFileOperations

    gone = tmp_path / "gone"
    gone.mkdir()
    env = LocalEnvironment(cwd=str(gone))
    try:
        ops = ShellFileOperations(env)
        gone.rmdir()
        assert ops.searcher._path_exists_probe("/tmp").stdout.strip() == "exists"
        assert ops.searcher._roots_lookup_cwd(["/tmp/proj", "/usr/bin"]) == "/"
        assert ops.searcher._roots_lookup_cwd(["/tmp/proj", "relative"]) is None
        assert env.cwd == str(gone)
    finally:
        env.cleanup()
