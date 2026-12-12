"""Ctrl+Z in the classic CLI: suspend only when a job-control shell can `fg` it back.

Launched as its own session (``tmux new-session hermes``, ``ssh -t host hermes``) the process group is
orphaned, the kernel drops SIGTSTP and nothing could resume it, so the binding must say that instead of
printing "suspended, run fg". Launched from a shell (its own group inside the shell's session) it suspends.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]

_PROBE = r"""
import json, os, signal, sys
sys.path.insert(0, sys.argv[1])
import cli
from hermes_cli.cli_tui_mixin import CLITuiMixin
printed, kills = [], []
cli._cprint = printed.append
os.kill = lambda pid, sig: kills.append((pid, int(sig)))
import prompt_toolkit.application as pta
pta.run_in_terminal = lambda fn: fn()
os.write = lambda fd, data: len(data)
class _App:
    def invalidate(self):
        pass
class _Event:
    app = _App()
CLITuiMixin._tui_handle_ctrl_z(object(), _Event())
print(json.dumps({"kills": kills, "printed": printed, "sigtstp": int(signal.SIGTSTP)}))
"""


def _run(**popen_kw) -> dict:
    out = subprocess.run([sys.executable, "-c", _PROBE, str(_REPO)], capture_output=True, text=True,
                         encoding="utf-8", stdin=subprocess.DEVNULL, timeout=120, check=False, **popen_kw)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.platforms("posix")
def test_ctrl_z_suspends_only_when_a_shell_can_resume_it():
    leader = _run(start_new_session=True)  # tmux new-session hermes / ssh -t: session leader's group
    assert leader["kills"] == []
    assert any("job-control shell" in line for line in leader["printed"]), leader["printed"]

    shell_job = _run(process_group=0)  # a shell job: own group inside the shell's session
    assert shell_job["kills"] == [[0, shell_job["sigtstp"]]]
    assert not any("job-control shell" in line for line in shell_job["printed"])
