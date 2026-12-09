"""The standalone update-check entry runs the process bootstrap before it starts any program.

Desktop runs ``hermes_cli/source_check.py`` by path when an install has no launcher, and the module
also runs as ``python -m``. Neither route goes through an entry point that imports
``hermes_bootstrap``, which sets the Windows switch that keeps bare ``git`` off the current folder.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Record whether the bootstrap ran when the first program is requested; launch nothing.
_DRIVER = """
import runpy, subprocess, sys
class Stop(BaseException):
    pass
def record(argv, *args, **kwargs):
    print("first-spawn bootstrapped=%s" % ("hermes_bootstrap" in sys.modules), file=sys.__stdout__, flush=True)
    raise Stop
subprocess.Popen = record
sys.argv = ["source_check", "--install-root", sys.argv[2], "--home", sys.argv[3], "--git", ""]
try:
    if {style!r} == "by-path":
        runpy.run_path("hermes_cli/source_check.py")["main"]()
    else:
        runpy.run_module("hermes_cli.source_check", run_name="__main__", alter_sys=True)
except Stop:
    pass
"""


@pytest.mark.parametrize("style", ["by-path", "module"])
def test_entry_bootstraps_before_its_first_program(style, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", _DRIVER.format(style=style), "-", str(ROOT), str(tmp_path / "home")],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=120, check=False)
    assert "first-spawn bootstrapped=True" in result.stdout, result.stdout + result.stderr
