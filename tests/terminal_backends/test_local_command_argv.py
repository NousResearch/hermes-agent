"""A command's text never sits in the argv of the shell that runs it."""

import os
import subprocess

import pytest

from agent.terminal_env_provider import HostLaunch, HostSandbox
from terminal_backends.local import LocalEnvironment
from terminal_backends.remote_common import bash_env_argv

pytestmark = pytest.mark.platforms("posix")  # pkill/pgrep -f are POSIX tools


def test_pattern_kill_does_not_kill_its_own_shell(tmp_path):
    """`pkill -f <pattern>` used to match the wrapper `bash -c "<command>"` and SIGTERM it
    mid-command (rc -15, no output); `pgrep -f` reported the wrapper as a phantom match."""
    marker = f"sleep {os.getpid() % 1000 + 7001}"
    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    # Popen returns after exec, so both victims already carry the marker in their argv.
    victims = [subprocess.Popen(marker.split()) for _ in range(2)]
    try:
        counted = env.execute(f"pgrep -f '{marker}' | wc -l")
        assert counted["output"].strip() == "2"  # the two victims, no phantom wrapper

        killed = env.execute(f"pkill -f '{marker}'; echo after-kill")
        assert killed["returncode"] == 0
        assert "after-kill" in killed["output"]
        for v in victims:
            assert v.wait(timeout=5) is not None
        assert "HERMES_RUN_COMMAND" not in env.execute("env")["output"]
    finally:
        for v in victims:
            v.kill()
        env.cleanup()


def test_sandbox_that_clears_the_environment_still_runs_the_command(tmp_path):
    """A sandbox prefix may not pass our variables on: the command must not turn into a silent no-op."""
    class Cleared(HostSandbox):
        def prefix(self, launch: HostLaunch) -> tuple[str, ...]:
            return ("env", "-i", f"PATH={os.environ['PATH']}")

    env = Cleared().open(cwd=str(tmp_path), timeout=30, scratch=str(tmp_path))
    try:
        assert env.execute("echo ran")["output"].strip() == "ran"
    finally:
        env.cleanup()


def test_a_shell_that_lost_the_command_fails_instead_of_reporting_success():
    done = subprocess.run(bash_env_argv(), env={"PATH": os.environ["PATH"]}, capture_output=True, text=True,
                          encoding="utf-8", check=False)
    assert done.returncode != 0 and "HERMES_RUN_COMMAND" in done.stderr
