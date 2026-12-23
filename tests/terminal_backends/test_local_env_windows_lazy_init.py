"""Regression tests for lazy Windows Git Bash session initialization in LocalEnvironment."""

from unittest.mock import patch

import pytest

from terminal_backends.local import LocalEnvironment

pytestmark = pytest.mark.platforms("windows")


def test_local_env_defers_git_bash_init_until_first_execute(tmp_path):
    """Constructing LocalEnvironment on Windows must not eagerly spawn Git Bash;
    the first execute() call initializes the session once."""
    orig_init = LocalEnvironment.init_session
    calls = []

    def tracking_init(self):
        calls.append(self.cwd)
        return orig_init(self)

    with patch.object(LocalEnvironment, "init_session", tracking_init):
        env = LocalEnvironment(cwd=str(tmp_path))
        assert env._session_initialized is False
        assert calls == []

        res = env.execute("echo ready")
        assert res["returncode"] == 0
        assert "ready" in res["output"]
        assert env._session_initialized is True
        assert len(calls) == 1

        # Second shell call reuses the initialized session without re-running init_session.
        res2 = env.execute("echo again")
        assert res2["returncode"] == 0
        assert "again" in res2["output"]
        assert len(calls) == 1
