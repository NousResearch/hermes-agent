"""Shipped updaters import ``hermes_cli.local_runtime.processes`` from the new tree mid-update.

v2026.9.24's ``_subprocess_compat.bounded_probe_run`` lazily imports
``spawn_server`` after the pull, inside a process that still holds the old
``hermes_platform`` and other first-party modules. Importing that one
submodule must not run the rest of the package, or any name added to an
already-loaded module since the release crashes ``hermes update``.
"""

import subprocess
import sys

import pytest

_PROBE = (
    "import sys\n"
    "import hermes_cli.local_runtime.processes\n"
    "loaded = sorted(m for m in sys.modules if m.startswith(('hermes_platform', 'hermes_cli.local_runtime.')))\n"
    "print('\\n'.join(loaded))\n"
)

_NO_PSUTIL_IMPORT_PROBE = (
    "import sys\n"
    "sys.modules['psutil'] = None\n"
    "import hermes_cli.local_runtime.processes\n"
    "import hermes_cli.local_runtime.supervisor\n"
)

_NO_PSUTIL_SPAWN_PROBE = (
    "import sys\n"
    "sys.modules['psutil'] = None\n"
    "from hermes_cli.local_runtime.processes import spawn_server\n"
    "proc, job = spawn_server([sys.executable, '-c', 'pass'], owned=False)\n"
    "assert job is None\n"
    "assert proc.wait(timeout=10) == 0\n"
)


def test_processes_import_runs_no_other_local_runtime_module():
    out = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["hermes_cli.local_runtime.processes"]


def test_processes_and_supervisor_import_without_psutil():
    subprocess.run([sys.executable, "-c", _NO_PSUTIL_IMPORT_PROBE], capture_output=True, text=True, check=True)


@pytest.mark.platforms("posix")
def test_posix_spawn_server_works_without_psutil():
    subprocess.run([sys.executable, "-c", _NO_PSUTIL_SPAWN_PROBE], capture_output=True, text=True, check=True)


@pytest.mark.platforms("posix")
def test_conftest_process_reap_returns_empty_without_psutil(tmp_path, monkeypatch):
    from tests import conftest

    monkeypatch.setitem(sys.modules, "psutil", None)
    assert conftest._processes_with_hermes_home_under([tmp_path]) == []
