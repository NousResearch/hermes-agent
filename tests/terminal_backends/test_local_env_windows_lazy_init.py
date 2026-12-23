"""Regression tests for lazy Windows Git Bash session initialization in LocalEnvironment."""

import shutil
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
