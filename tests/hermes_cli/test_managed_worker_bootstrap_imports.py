"""Regression tests for #172490: managed_worker must bind policy before runtime imports.

Importing ``agent.managed_worker`` runs ``hermes_bootstrap`` -> ``prepare_launch`` ->
``_launch_venv_is_current``. The in-process currency check introduced in #171956 imports
``hermes_cli.env_loader`` (via ``config_backend_selection.selected_backend_name`` and
``pm.install.venv_is_current``), which is in ``agent.safe_worker_policy._RUNTIME_IMPORTS``.
When ``bind_worker_policy`` runs immediately afterwards, ``_bind()`` raises
``RuntimeError: worker policy must bind before runtime imports``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from agent.safe_worker_policy import _RUNTIME_IMPORTS
from hermes_cli import venv_sync


_SUBPROCESS_PROBE = r"""
import json
import os
from pathlib import Path
import runpy
import sys

repo = Path(sys.argv[1])
root = Path(sys.argv[2])
mode = sys.argv[3]
sys.path.insert(0, str(repo))

# Stage a realistic self-managed source root with a leased committed generation,
# and intercept only the external PM worker fallback (pm.venv_is_current) and
# activate_dependencies so we exercise the real hermes_bootstrap -> prepare_launch
# -> _launch_venv_is_current path without spawning uv or touching the real home.
import pm
from hermes_cli import _launchers
from pm import environments

worker_calls = []
fake_gen = root / "fake-gen"
fake_site = fake_gen / ("Lib/site-packages" if os.name == "nt" else "lib/python3.14/site-packages")
fake_site.mkdir(parents=True, exist_ok=True)

environments.committed_venv = lambda _root: fake_gen
environments.venv_python_version = lambda _env: sys.version_info[:2]
environments.site_packages = lambda _env: fake_site
environments.owning_home_root = lambda _root: None
environments.activate_dependencies = lambda _root: None
_launchers.resolve_store_python = lambda _root: Path(sys.executable)
pm.venv_is_current = lambda **kwargs: (worker_calls.append(str(kwargs.get("project_root"))), True)[1]

import hermes_cli.venv_sync as vs
vs._leased_launch_generation = lambda _root: fake_gen
vs._finish_source_update = lambda *a, **k: None
vs._sync_source_dependencies = lambda *a, **k: None
vs.publish_launchers = lambda *a, **k: None
# Point hermes_bootstrap's _root at our staged self-managed checkout by overriding
# prepare_launch's project_root argument through a thin wrapper.
real_prepare_launch = vs.prepare_launch
def staged_prepare_launch(_project_root, argv):
    real_prepare_launch(root, argv)
    return None
vs.prepare_launch = staged_prepare_launch

if mode == "import":
    import agent.managed_worker  # noqa: F401
elif mode == "module_main":
    # Mirror `python -m agent.managed_worker` where __main__.__spec__.name == 'agent.managed_worker'
    # without blocking on stdin inside main().
    import importlib.util
    spec = importlib.util.find_spec("agent.managed_worker")
    assert spec is not None
    main_mod = types.ModuleType("__main__") if "types" in globals() else __import__("types").ModuleType("__main__")
    main_mod.__spec__ = spec
    main_mod.__file__ = spec.origin
    sys.modules["__main__"] = main_mod
    import hermes_bootstrap  # noqa: F401
else:
    raise ValueError(mode)

from agent.safe_worker_policy import _RUNTIME_IMPORTS, _bind_worker_config

leaked = sorted(_RUNTIME_IMPORTS.intersection(sys.modules))
bind_error = None
try:
    _bind_worker_config({})
except RuntimeError as exc:
    bind_error = str(exc)

print(json.dumps({
    "leaked": leaked,
    "bind_error": bind_error,
    "worker_calls": worker_calls,
}))
"""


def _stage_self_managed_root(tmp_path: Path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "probe"\nversion = "0.1.0"\n', encoding="utf-8")
    (root / "install-stamp.json").write_text(json.dumps({"updateMechanism": "self"}), encoding="utf-8")
    return root


@pytest.mark.parametrize("mode", ["import", "module_main"])
def test_managed_worker_bootstrap_leaves_runtime_imports_unloaded(tmp_path, mode):
    """Importing or launching agent.managed_worker on a self-managed source install must not
    import any safe_worker_policy._RUNTIME_IMPORTS module before bind_worker_policy runs."""
    repo = Path(__file__).resolve().parents[2]
    root = _stage_self_managed_root(tmp_path)
    home = tmp_path / "home"
    home.mkdir()

    env = {
        k: v for k, v in os.environ.items()
        if k not in ("HERMES_DISABLE_LAZY_INSTALLS", "HERMES_CONFIG_BACKEND")
    }
    env.update({
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "HERMES_HOME": str(home),
        "HERMES_RUNTIME_DIR": str(tmp_path / "store"),
        "HERMES_DISABLE_LAZY_INSTALLS": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _SUBPROCESS_PROBE, str(repo), str(root), mode],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout.splitlines()[-1])
    assert payload["leaked"] == [], f"forbidden runtime imports leaked during bootstrap: {payload['leaked']}"
    assert payload["bind_error"] is None, f"bind_worker_policy failed: {payload['bind_error']}"
    assert payload["worker_calls"] == [str(root.resolve())]


def test_direct_script_path_managed_worker_uses_external_worker(tmp_path, monkeypatch):
    """Launching agent/managed_worker.py directly by file path also bypasses the in-process check."""
    import pm

    root = tmp_path / "repo"
    worker_script = root / "agent" / "managed_worker.py"
    worker_script.parent.mkdir(parents=True)
    worker_script.write_text("", encoding="utf-8")

    monkeypatch.setattr(sys, "argv", [str(worker_script)])
    monkeypatch.setattr(
        venv_sync,
        "_in_process_venv_is_current",
        lambda _root: pytest.fail("managed_worker script ran in-process currency check"),
    )
    asked = []
    monkeypatch.setattr(pm, "venv_is_current", lambda **kwargs: asked.append(kwargs) or True)

    assert venv_sync._launch_venv_is_current(root) is True
    assert asked == [{"project_root": root}]


def test_ordinary_launch_keeps_in_process_fast_path_even_if_managed_worker_imported(tmp_path, monkeypatch):
    """A normal process (e.g. gateway) that already finished importing agent.managed_worker
    still takes the in-process currency fast path and caches its verdict."""
    import agent.managed_worker
    import pm

    assert agent.managed_worker is not None

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(venv_sync, "_LAUNCH_CURRENCY", {})
    monkeypatch.setattr(sys, "argv", ["hermes", "gateway", "run"])
    in_process_calls = []
    monkeypatch.setattr(
        venv_sync,
        "_in_process_venv_is_current",
        lambda r: in_process_calls.append(r) or True,
    )
    monkeypatch.setattr(
        pm,
        "venv_is_current",
        lambda **kwargs: pytest.fail("ordinary launch unexpectedly fell back to external PM worker"),
    )

    assert venv_sync._launch_venv_is_current(root) is True
    assert in_process_calls == [root]
    assert venv_sync._LAUNCH_CURRENCY == {root: True}
    assert isinstance(_RUNTIME_IMPORTS, frozenset)
