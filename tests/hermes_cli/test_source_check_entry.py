"""The standalone update-check entry keeps bare ``git`` off the current folder on Windows.

Desktop runs ``hermes_cli/source_check.py`` by path when an install has no launcher, and the module
also runs as ``python -m``. Neither route goes through an entry point that imports
``hermes_bootstrap``, which sets the Windows switch (``NoDefaultCurrentDirectoryInExePath``) that
keeps bare ``git`` off the current folder. The check is passive, so it sets just that switch rather
than running the bootstrap's launch work (update recovery, dependency activation, relaunch).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_SWITCH = "NoDefaultCurrentDirectoryInExePath"

# Record the process state at the first git request; launch nothing. ``os_family`` is the
# hermes_platform seam the entry reads to decide it runs on Windows.
_DRIVER = """
import os, runpy, subprocess, sys
if {family!r} == "absent":
    import importlib.abc
    class Absent(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] == "hermes_platform":
                raise ModuleNotFoundError(name, name=name)
    sys.meta_path.insert(0, Absent())
else:
    from hermes_platform.host import facts
    facts.os_family = lambda: {family!r}
class Stop(BaseException):
    pass
real_popen = subprocess.Popen
def record(argv, *args, **kwargs):
    if os.path.basename(str(argv[0])) not in ("git", "git.exe"):
        return real_popen(argv, *args, **kwargs)
    print("git-request switch=%s bootstrap=%s" % ({switch!r} in os.environ, "hermes_bootstrap" in sys.modules),
          file=sys.__stdout__, flush=True)
    raise Stop
subprocess.Popen = record
sys.argv = ["source_check", "--install-root", sys.argv[2], "--home", sys.argv[3], "--git", "git"]
try:
    if {style!r} == "by-path":
        runpy.run_path("hermes_cli/source_check.py")["main"]()
    else:
        runpy.run_module("hermes_cli.source_check", run_name="__main__", alter_sys=True)
except Stop:
    pass
"""


def _git_request(style: str, family: str, tmp_path: Path) -> str:
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", _SWITCH.upper())}
    result = subprocess.run(
        [sys.executable, "-c", _DRIVER.format(style=style, family=family, switch=_SWITCH), "-",
         str(ROOT), str(tmp_path / "home")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, check=False)
    lines = [line for line in result.stdout.splitlines() if line.startswith("git-request ")]
    assert lines, result.stdout + result.stderr
    return lines[0]


@pytest.mark.parametrize("style", ["by-path", "module"])
def test_windows_git_request_runs_with_the_cwd_lookup_switch(style, tmp_path):
    expected = "git-request switch=True bootstrap=False"
    assert _git_request(style, "win32", tmp_path) == expected


@pytest.mark.parametrize("style", ["by-path", "module"])
def test_other_hosts_leave_the_environment_alone(style, tmp_path):
    expected = "git-request switch=False bootstrap=False"
    assert _git_request(style, "linux", tmp_path) == expected


@pytest.mark.platforms("linux", "macos")  # os.name decides when hermes_platform is absent
def test_without_hermes_platform_other_hosts_still_reach_git(tmp_path):
    """A partial checkout without ``hermes_platform`` (which the subprocess layer tolerates) still
    runs the check off Windows instead of failing at the switch."""
    assert _git_request("by-path", "absent", tmp_path) == "git-request switch=False bootstrap=False"
