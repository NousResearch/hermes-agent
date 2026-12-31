"""Pre-x86-64-v2 CPUs override NumPy >= 2.4 to 2.3.5 in PM workspaces (regression for #171760).

NumPy 2.4+ x86_64 wheels require x86-64-v2 (SSE4.2/POPCNT) and terminate with SIGILL on older
CPUs. PM overrides ``numpy==2.3.5`` via ``[tool.uv] override-dependencies`` on affected hosts,
keeping modern hosts on core's frozen lock and preserving all other pinned versions.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import hermes_yaml as yaml

import hermes_platform.host.facts as host_facts
import pm.workspace as ws
from tests.pm import _fixtures

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="uv not on PATH")


def _versions(lock: Path, name: str) -> list[str]:
    return [p["version"] for p in tomllib.loads(lock.read_text(encoding="utf-8"))["package"] if p["name"] == name]


def _write_lock(path: Path, packages: list[tuple[str, str]]) -> Path:
    body = "".join(
        f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
        'source = { registry = "https://pypi.org/simple" }\n\n'
        for name, version in packages
    )
    path.write_text("version = 1\n\n" + body, encoding="utf-8")
    return path


def test_host_override_triggers_only_for_numpy_2_4_plus_without_x86_64_v2(tmp_path, monkeypatch) -> None:
    lock_254 = _write_lock(tmp_path / "lock_254.lock", [("numpy", "2.5.4"), ("pkga", "1.0")])
    lock_235 = _write_lock(tmp_path / "lock_235.lock", [("numpy", "2.3.5"), ("pkga", "1.0")])
    lock_none = _write_lock(tmp_path / "lock_none.lock", [("pkga", "1.0")])

    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: True)
    assert ws.host_override_dependencies(lock_254) == ()
    assert ws.host_override_dependencies(None) == ()

    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    assert ws.host_override_dependencies(lock_254) == ("numpy==2.3.5",)
    assert ws.host_override_dependencies(lock_235) == ()
    assert ws.host_override_dependencies(lock_none) == ()
    assert ws.host_override_dependencies(None) == ("numpy==2.3.5",)


def test_core_lock_upgrades_skips_host_overridden_package(tmp_path) -> None:
    seed = _write_lock(tmp_path / "seed.lock", [("numpy", "2.3.5"), ("pkga", "1.0")])
    core = _write_lock(tmp_path / "core.lock", [("numpy", "2.5.4"), ("pkga", "1.1")])

    upgrades = ws.core_lock_upgrades(core, seed, excluded_overrides=("numpy==2.3.5",))
    assert upgrades == ["pkga==1.1"]


def test_member_less_sync_overrides_numpy_without_x86_64_v2_and_survives_update(tmp_path, monkeypatch) -> None:
    import pm.install
    import pm.paths
    from pm.environments import runtime_facts_path
    from pm.lock import Facts

    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _fixtures._wheel(wheels, "numpy", "2.5.4")
    _fixtures._wheel(wheels, "numpy", "2.3.5")
    _fixtures._wheel(wheels, "pkga", "1.0")
    core = tmp_path / "core"
    core.mkdir()
    (core / "pyproject.toml").write_text(
        '[project]\nname="core-numpy-proof"\nversion="1"\nrequires-python=">=3.11"\n'
        'dependencies=["pkga>=1.0,<2", "numpy==2.5.4"]\n'
        f'[tool.uv]\npackage=false\nno-index=true\nfind-links=[{json.dumps(wheels.as_posix())}]\n',
        encoding="utf-8",
    )
    uv = shutil.which("uv")
    assert uv is not None
    subprocess.run([uv, "lock", "--offline"], cwd=core, check=True, capture_output=True, text=True, timeout=120)
    assert _versions(core / "uv.lock", "numpy") == ["2.5.4"]

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": []}}), encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))
    monkeypatch.setattr(pm.paths, "repo_root", lambda: core)
    monkeypatch.setattr(ws.paths, "repo_root", lambda: core)
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)

    pm.install.sync_venv(explicit=True)
    venv_first = Facts(runtime_facts_path(core), strict=True).get("venv")
    assert venv_first is not None
    first = Path(venv_first["resolved_lock"])
    assert _versions(first, "numpy") == ["2.3.5"]
    assert _versions(first, "pkga") == ["1.0"]
    assert pm.install.venv_is_current(project_root=core) is True

    # A subsequent core update bumps pkga while core still pins numpy==2.5.4:
    # pkga moves to 1.1 and numpy stays at 2.3.5.
    _fixtures._wheel(wheels, "pkga", "1.1")
    subprocess.run([uv, "lock", "--offline", "-P", "pkga"], cwd=core, check=True, capture_output=True,
                   text=True, timeout=120)
    pm.install.sync_venv(explicit=True)
    venv_second = Facts(runtime_facts_path(core), strict=True).get("venv")
    assert venv_second is not None
    second = Path(venv_second["resolved_lock"])
    assert second != first
    assert _versions(second, "numpy") == ["2.3.5"]
    assert _versions(second, "pkga") == ["1.1"]
    assert pm.install.venv_is_current(project_root=core) is True


def test_conflicting_plugin_rejected_by_workspace_and_evicted_by_update(tmp_path, monkeypatch) -> None:
    from pm.package import InstallError
    from pm.plugin_declarations import read_python_declaration
    from pm.plugin_eviction import static_verdicts

    plugin_bad = tmp_path / "plugins" / "needs-numpy-24"
    plugin_bad.mkdir(parents=True)
    (plugin_bad / "plugin.yaml").write_text("name: needs-numpy-24\nversion: 1.0.0\n", encoding="utf-8")
    (plugin_bad / "pyproject.toml").write_text(
        '[project]\nname = "needs-numpy-24"\nversion = "1.0.0"\ndependencies = ["numpy>=2.4"]\n',
        encoding="utf-8",
    )

    plugin_ok = tmp_path / "plugins" / "compat-numpy"
    plugin_ok.mkdir(parents=True)
    (plugin_ok / "plugin.yaml").write_text("name: compat-numpy\nversion: 1.0.0\n", encoding="utf-8")
    (plugin_ok / "pyproject.toml").write_text(
        '[project]\nname = "compat-numpy"\nversion = "1.0.0"\ndependencies = ["numpy>=2.0"]\n',
        encoding="utf-8",
    )

    bad_decl = read_python_declaration(plugin_bad)
    ok_decl = read_python_declaration(plugin_ok)
    conflict = ws.host_override_conflict(bad_decl, ("numpy==2.3.5",))
    assert conflict is not None and "numpy>=2.4" in conflict
    assert ws.host_override_conflict(ok_decl, ("numpy==2.3.5",)) is None
    assert ws.host_override_conflict(bad_decl, ()) is None

    reasons, waiting = static_verdicts(
        [(plugin_bad.parent, "needs-numpy-24", plugin_bad), (plugin_ok.parent, "compat-numpy", plugin_ok)],
        "3.12.0",
        [],
        host_overrides=("numpy==2.3.5",),
    )
    assert plugin_bad.resolve() in reasons
    assert "numpy>=2.4" in reasons[plugin_bad.resolve()]
    assert plugin_ok.resolve() not in reasons
    assert waiting == {}

    core = tmp_path / "core"
    core.mkdir()
    (core / "pyproject.toml").write_text(
        '[project]\nname = "core"\nversion = "1"\nrequires-python = ">=3.11"\ndependencies = ["numpy==2.5.4"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    with pytest.raises(InstallError, match="needs-numpy-24"):
        ws._generate_pyproject(
            [plugin_bad],
            tmp_path / "workspace",
            source=core,
            python=Path(sys.executable),
            extras=[],
            host_overrides=("numpy==2.3.5",),
        )


def test_fresh_sync_recovers_from_existing_incompatible_generation(tmp_path, monkeypatch) -> None:
    import pm.install
    import pm.paths
    from pm.environments import runtime_facts_path
    from pm.lock import Facts

    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _fixtures._wheel(wheels, "numpy", "2.5.4")
    _fixtures._wheel(wheels, "numpy", "2.3.5")
    core = tmp_path / "core"
    core.mkdir()
    (core / "pyproject.toml").write_text(
        '[project]\nname="core-recover"\nversion="1"\nrequires-python=">=3.11"\n'
        'dependencies=["numpy==2.5.4"]\n'
        f'[tool.uv]\npackage=false\nno-index=true\nfind-links=[{json.dumps(wheels.as_posix())}]\n',
        encoding="utf-8",
    )
    uv = shutil.which("uv")
    assert uv is not None
    subprocess.run([uv, "lock", "--offline"], cwd=core, check=True, capture_output=True, text=True, timeout=120)

    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": []}}), encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))
    monkeypatch.setattr(pm.paths, "repo_root", lambda: core)
    monkeypatch.setattr(ws.paths, "repo_root", lambda: core)
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))

    # First generation built on a modern CPU locks numpy 2.5.4.
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: True)
    pm.install.sync_venv(explicit=True)
    prior = Facts(runtime_facts_path(core), strict=True).get("venv")
    assert prior is not None
    assert _versions(Path(prior["resolved_lock"]), "numpy") == ["2.5.4"]

    # On a pre-x86-64-v2 CPU, a fresh sync replaces the incompatible generation with 2.3.5.
    monkeypatch.setattr(host_facts, "has_x86_64_v2", lambda: False)
    pm.install.sync_venv(explicit=True)
    recovered = Facts(runtime_facts_path(core), strict=True).get("venv")
    assert recovered is not None
    assert _versions(Path(recovered["resolved_lock"]), "numpy") == ["2.3.5"]
    assert pm.install.venv_is_current(project_root=core) is True
