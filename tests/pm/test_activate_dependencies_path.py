"""Repeated activate_dependencies() in one long-lived process leaves PATH unchanged.

#153514: startup prepended the checkout's command dir and the venv's bin to PATH on
every activation — boot, every hot reload and every PM composition — so a process
that activates more than once (a cron worker, a restarted backend in the same
interpreter) grew PATH per call until execve failed with E2BIG, well away from the
call that caused it. Activation now joins through ``dedup_path``; this pins the
reported case, which the ``compose_env`` dedupe test does not reach.
"""

import json
import os
import subprocess
import sys
from pathlib import Path


def _committed_generation(tmp_path, monkeypatch):
    """A committed environment built for this interpreter, with both activation dirs present."""
    from pm.environments import install_state_dir, venv_bin_dir

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    state = install_state_dir(root)
    venv = state / "environments" / "own" / "venv"
    major, minor = sys.version_info[0], sys.version_info[1]
    site = venv / ("Lib/site-packages" if os.name == "nt" else f"lib/python{major}.{minor}/site-packages")
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = test\nversion_info = {major}.{minor}.0\n", encoding="utf-8")
    (venv.parent / ".lease-managed").touch()
    venv_bin_dir(venv).mkdir()
    (root / ".hermes" / "bin").mkdir(parents=True)
    (state / "facts.json").write_text(
        json.dumps({"schema": 1, "packages": {"venv": {"environment": str(venv)}}}), encoding="utf-8")
    return root, venv


def test_repeated_activation_leaves_path_byte_identical(tmp_path, monkeypatch):
    root, venv = _committed_generation(tmp_path, monkeypatch)
    inherited_entries = [os.path.join(os.sep, "user", "bin"), os.path.join(os.sep, "usr", "bin")]
    inherited = os.pathsep.join(inherited_entries)
    code = (
        "import json, os, sys; from pathlib import Path\n"
        "from pm.environments import activate_dependencies\n"
        "seen = []\n"
        "for _ in range(3):\n"
        "    activate_dependencies(Path(sys.argv[1]))\n"
        "    seen.append(os.environ['PATH'])\n"
        "print(json.dumps(seen))\n"
    )
    repo = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PATH": inherited, "PYTHONPATH": repo}
    result = subprocess.run([sys.executable, "-c", code, str(root)], env=env, cwd=repo,
                            text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    first, second, third = json.loads(result.stdout)
    # The reported failure: the prefix is re-added per call, so PATH grows every time.
    assert first == second == third, "PATH changed between activations in one process"

    entries = first.split(os.pathsep)
    assert len(entries) == len(inherited_entries) + 2, "PATH carries entries activation did not add"
    from pm.environments import venv_bin_dir
    prefix = {Path(entry).resolve() for entry in entries[:2]}
    assert prefix == {(root / ".hermes" / "bin").resolve(), venv_bin_dir(venv).resolve()}
    assert entries[2:] == inherited_entries
