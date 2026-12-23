"""Boot never puts a dependency environment recorded for another Python on this one's path.

#122555, #122395: a 3.11 process selected a 3.14 generation, so its compiled modules
(``pydantic_core``) failed to load, and its pure-Python packages shadowed the interpreter's own.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _foreign_generation(tmp_path, monkeypatch):
    """A committed, lease-managed generation whose pyvenv.cfg names another CPython minor."""
    from pm.environments import install_state_dir

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    state = install_state_dir(root)
    venv = state / "environments" / "foreign" / "venv"
    major, minor = sys.version_info[0], sys.version_info[1] + 1
    site = venv / ("Lib/site-packages" if os.name == "nt" else f"lib/python{major}.{minor}/site-packages")
    site.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(f"home = test\nversion_info = {major}.{minor}.0\n", encoding="utf-8")
    (site / "foreign_only.py").write_text("", encoding="utf-8")
    (venv.parent / ".lease-managed").touch()
    (state / "facts.json").write_text(
        json.dumps({"schema": 1, "packages": {"venv": {"environment": str(venv)}}}), encoding="utf-8")
    return root, state, site


def test_boot_keeps_its_own_packages_and_drops_an_inherited_foreign_tree(tmp_path, monkeypatch):
    root, _state, site = _foreign_generation(tmp_path, monkeypatch)
    own = [entry for entry in sys.path if Path(entry).name in ("site-packages", "dist-packages")]
    code = (
        "import importlib.util, json, os, sys; from pathlib import Path\n"
        "from pm.environments import activate_dependencies\n"
        "activate_dependencies(Path(sys.argv[1]))\n"
        "activate_dependencies(Path(sys.argv[1]))\n"
        "print(json.dumps([importlib.util.find_spec('foreign_only') is None,\n"
        "                  os.environ.get('PYTHONPATH', '').split(os.pathsep), sys.path]))\n"
    )
    repo = str(Path(__file__).resolve().parents[2])
    # As a parent on the generation's own Python exports it; the trailing empty entry is the cwd.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([repo, str(site), ""])}
    result = subprocess.run([sys.executable, "-c", code, str(root)], env=env, cwd=repo,
                            text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    unloadable, pythonpath, path = json.loads(result.stdout)
    assert unloadable
    assert pythonpath == [repo, ""]
    assert set(own) <= set(path)
    assert result.stderr.count("keeping this interpreter's own packages") == 1


def test_an_older_foreign_generation_a_parent_exported_is_dropped_too(tmp_path, monkeypatch):
    """A parent on the other Python exported generation A; PM has since committed B. Skipping B
    must not leave A on the child's path."""
    root, state, _committed_site = _foreign_generation(tmp_path, monkeypatch)
    older = state / "environments" / "older" / "venv"
    major, minor = sys.version_info[0], sys.version_info[1] + 1
    older_site = older / ("Lib/site-packages" if os.name == "nt" else f"lib/python{major}.{minor}/site-packages")
    older_site.mkdir(parents=True)
    (older / "pyvenv.cfg").write_text(f"home = test\nversion_info = {major}.{minor}.0\n", encoding="utf-8")
    (older_site / "older_only.py").write_text("", encoding="utf-8")
    code = (
        "import importlib.util, json, os, sys; from pathlib import Path\n"
        "from pm.environments import activate_dependencies\n"
        "activate_dependencies(Path(sys.argv[1]))\n"
        "print(json.dumps([importlib.util.find_spec('older_only') is None,\n"
        "                  os.environ.get('PYTHONPATH', '').split(os.pathsep)]))\n"
    )
    repo = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([repo, str(older_site), ""])}
    result = subprocess.run([sys.executable, "-c", code, str(root)], env=env, cwd=repo,
                            text=True, capture_output=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    unloadable, pythonpath = json.loads(result.stdout)
    assert unloadable, "the older generation built for another Python is still importable"
    assert pythonpath == [repo, ""]


def test_store_python_refuses_a_generation_built_for_another_python(tmp_path, monkeypatch):
    from pm import environments

    root, _state, site = _foreign_generation(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    monkeypatch.setattr(environments, "store_root", lambda _root: Path(sys.base_prefix).parent)
    unresolvable = "unresolvable\0entry"
    monkeypatch.setattr(sys, "path", [*sys.path, unresolvable, str(site)])
    with pytest.raises(environments.NoCommittedEnvironment, match=r"built for Python \d+\.\d+, but this process runs"):
        environments.activate_dependencies(root)
    assert str(site) not in sys.path and unresolvable in sys.path


def test_a_pyvenv_cfg_that_is_not_utf8_reads_as_an_unknown_version(tmp_path):
    from pm.environments import _foreign_python

    (tmp_path / "pyvenv.cfg").write_bytes(b"home = C:\\Users\\J\xf6rg\nversion_info = 3.11.0\n")
    assert _foreign_python(tmp_path) is None
