"""The Desktop hand-off's signal boundary, driven through the real posix.sh.

Electron TERMs the launcher's whole process group while it quits. The hand-off
must survive that boundary and later answer TERM again, so this runs the real
launcher (no ``--daemonized``) and takes the wrapper's ``setsid()``/exec path
that production takes -- no mocks, no source reading.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SHIM_DIR = REPO_ROOT / "scripts" / "desktop-update"

# posix.sh re-execs itself through these to detach from Electron's process
# group; pgrep is how the test finds the moment the launcher has forked that
# wrapper. Without any of them the hand-off cannot be driven end to end.
requires_posix_handoff = pytest.mark.skipif(
    not (
        os.path.exists("/bin/bash")
        and os.path.exists("/usr/bin/python3")
        and shutil.which("pgrep")
    ),
    reason="posix.sh detaches through /bin/bash and /usr/bin/python3; pgrep finds the wrapper",
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for(predicate, timeout: float, what: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.002 if timeout <= 10 else 0.05)
    raise AssertionError(what)


def _wrapper_child(launcher_pid: int) -> str:
    """The launcher's nohup/python3 child, not a transient ``$(...)`` subshell."""
    children = subprocess.run(
        ["pgrep", "-P", str(launcher_pid)], capture_output=True, text=True, check=False
    )
    pids = children.stdout.split()
    if not pids:
        return ""
    table = subprocess.run(
        ["ps", "-o", "pid=,command=", "-p", ",".join(pids)],
        capture_output=True,
        text=True,
        check=False,
    )
    for row in table.stdout.splitlines():
        pid, _, command = row.strip().partition(" ")
        # The wrapper's -c payload: /usr/bin/python3 is a stub on macOS, so ps
        # shows the framework interpreter it execs, never "python3".
        if "import os, signal, sys" in command:
            return pid
    return ""


@requires_posix_handoff
@pytest.mark.live_system_guard_bypass  # the orchestrator setsid()s out of our subtree
def test_handoff_survives_the_teardown_term_and_answers_a_later_one(tmp_path):
    """A group TERM landing while the hand-off leaves the launcher's process
    group must not kill it; once ``hermes update`` has returned, TERM must stop
    it again (exit 143 through ``on_signal``) instead of being ignored.

    The wrapper is inside the launcher's process group -- Electron's teardown
    target -- from the fork until its ``setsid()``, running with whatever TERM
    disposition it inherited. The test TERMs the group from the moment the
    wrapper exists; a sitecustomize on PYTHONPATH holds the interpreter's
    startup open for half a second so that window is reliably hit. The update
    child then exits non-zero so the orchestrator restores its TERM trap and
    sits in the error-path grace sleep.
    """
    install_root = tmp_path / "hermes-agent"
    (install_root / "venv" / "bin").mkdir(parents=True)
    update_pid = tmp_path / "update-pid"
    release = tmp_path / "release"
    hermes = install_root / "venv" / "bin" / "hermes"
    # Stands in for `hermes update`: answers the --keep-stash probe, parks until
    # released, then fails so the hand-off takes its post-update error path.
    hermes.write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in *--help*) echo "--keep-stash"; exit 0 ;; esac\n'
        f'echo "$$" > "{update_pid}"\n'
        f'while [ ! -e "{release}" ]; do sleep 0.05; done\n'
        "exit 1\n"
    )
    hermes.chmod(0o755)
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import time\ntime.sleep(0.5)\n")

    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),
        "HERMES_UPDATE_SHIM_GRACE_SECONDS": "1",
        "PYTHONPATH": str(site),
    }
    env.pop("HERMES_HOME", None)  # the legacy install-parent fallback
    log = tmp_path / "logs" / "desktop-update-handoff.log"

    # Like Electron: detached, so the launcher leads the process group that
    # the quit teardown TERMs.
    launcher = subprocess.Popen(
        [
            "/bin/bash",
            str(SHIM_DIR / "posix.sh"),
            "--install-root",
            str(install_root),
            "--no-ui",
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    orchestrator = None
    try:
        _wait_for(
            lambda: _wrapper_child(launcher.pid),
            10,
            "the launcher never forked the daemonize wrapper",
        )
        # Electron's teardown: TERM the launcher's group for as long as the
        # wrapper is still inside it (its interpreter startup), under a cap.
        teardown_until = time.monotonic() + 2
        while _wrapper_child(launcher.pid) and time.monotonic() < teardown_until:
            try:
                os.killpg(launcher.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                # ESRCH once the group is gone; macOS answers EPERM while its
                # only member is the not-yet-reaped launcher zombie.
                pass
            time.sleep(0.001)

        # Survived: the orchestrator reached `hermes update` and is still running.
        _wait_for(update_pid.exists, 30, "the hand-off never reached hermes update")
        start = _wait_for(
            lambda: re.search(r"hand-off start: .* pid=(\d+)", log.read_text()),
            5,
            "no 'hand-off start' line in the hand-off log",
        )
        orchestrator = int(start.group(1))
        assert _alive(orchestrator), "the orchestrator died from the teardown TERM"

        # Let the update fail. This layout is a legacy install (no pm/), so the
        # hand-off retries once and restores the TERM trap only once that has
        # returned.
        release.touch()
        _wait_for(
            lambda: "retry exit code:" in log.read_text(),
            30,
            "the update never returned",
        )
        deadline = time.monotonic() + 20
        while _alive(orchestrator) and time.monotonic() < deadline:
            try:
                os.kill(orchestrator, signal.SIGTERM)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        text = log.read_text()
        assert not _alive(orchestrator), (
            "TERM never stopped the orchestrator: its trap is still disabled"
        )
        assert re.search(r"SIGNAL: TERM pid=" + str(orchestrator) + r"\b", text), text[
            -2000:
        ]
        assert "TERM ignored after desktop teardown" not in text
    finally:
        release.touch()
        if orchestrator is not None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.kill(orchestrator, sig)
                except ProcessLookupError:
                    break
        try:
            os.killpg(launcher.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        launcher.wait(timeout=10)
