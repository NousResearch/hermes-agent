"""PM repair replays the selected dependency graph without broken app imports."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from pm.lock import Facts
from pm.runtime import runtime_environment
from tests.pm._fixtures import _wheel




@pytest.mark.parametrize("failure", [None, "missing_distribution", "broken_module"])
def test_startup_validation_checks_real_ruamel_dependency(tmp_path, failure):
    from importlib.metadata import distribution
    import venv

    import ruamel.yaml

    from pm.environments import site_packages
    from pm.package import InstallError
    from pm.recovery import validate_environment

    candidate = tmp_path / "candidate"
    venv.EnvBuilder(with_pip=False).create(candidate)
    python = candidate / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    target = site_packages(candidate)
    package = target / "ruamel" / "yaml"
    # Copy the real parser and distribution metadata into an isolated candidate.
    # A fake YAML class would not detect a broken install or missing dependency.
    ignored = ["__pycache__"] + (["main.py"] if failure == "broken_module" else [])
    shutil.copytree(Path(ruamel.yaml.__file__).parent, package, ignore=shutil.ignore_patterns(*ignored))
    installed = distribution("ruamel.yaml")
    assert installed.files
    metadata = next(Path(installed.locate_file(path)).parent for path in installed.files if path.name == "METADATA")
    if failure != "missing_distribution":
        shutil.copytree(metadata, target / metadata.name)

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="yaml-recovery"\ndependencies=["ruamel.yaml"]\n', encoding="utf-8",
    )

    if failure:
        with pytest.raises(InstallError, match="ruamel"):
            validate_environment(python, env=dict(os.environ), cwd=tmp_path)
    else:
        validate_environment(python, env=dict(os.environ), cwd=tmp_path)


def test_startup_validation_rejects_missing_pydantic_native_extension(tmp_path):
    """A metadata-valid candidate must not be accepted with a missing native core."""
    from importlib.metadata import distribution
    import venv

    import pydantic_core
    import typing_extensions

    from pm.environments import site_packages
    from pm.package import InstallError
    from pm.recovery import validate_environment

    candidate = tmp_path / "candidate"
    venv.EnvBuilder(with_pip=False).create(candidate)
    python = candidate / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    target = site_packages(candidate)
    package = target / "pydantic_core"
    shutil.copytree(Path(pydantic_core.__file__).parent, package,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(typing_extensions.__file__, target / "typing_extensions.py")
    installed = distribution("pydantic-core")
    assert installed.files
    metadata = next(Path(installed.locate_file(path)).parent
                    for path in installed.files if path.name == "METADATA")
    shutil.copytree(metadata, target / metadata.name)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="native-recovery"\ndependencies=["pydantic-core"]\n',
        encoding="utf-8",
    )

    # The real extension imports successfully before damage.
    validate_environment(python, env=dict(os.environ), cwd=tmp_path)
    native = [path for path in package.iterdir()
              if path.name.startswith("_pydantic_core") and path.suffix in {".so", ".pyd"}]
    assert len(native) == 1
    native[0].unlink()
    with pytest.raises(InstallError, match="pydantic_core"):
        validate_environment(python, env=dict(os.environ), cwd=tmp_path)


@pytest.fixture
def recovery_graph(tmp_path):
    core = tmp_path / "core"
    core.mkdir()
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _wheel(wheels, "core_dep", "1.0")
    _wheel(wheels, "plugin_dep", "1.0")
    (core / "pyproject.toml").write_text(
        '[project]\nname="repair-core"\nversion="1"\nrequires-python=">=3.11"\n'
        'dependencies=["core-dep==1.0"]\n[project.optional-dependencies]\nall=[]\n'
        '[tool.uv]\npackage=false\nno-index=true\n'
        f'find-links=[{json.dumps(wheels.as_posix())}]\n', encoding="utf-8",
    )
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "pyproject.toml").write_text(
        '[project]\nname="repair-plugin"\nversion="1"\nrequires-python=">=3.11"\n'
        'dependencies=["plugin-dep==1.0"]\n[tool.uv]\npackage=false\n', encoding="utf-8",
    )
    return core, plugin


@pytest.mark.parametrize("fail_sync", [False, True])
def test_desktop_preflight_syncs_restored_provider_before_gateway_start(tmp_path, monkeypatch, recovery_graph, fail_sync):
    """A settled plugin catalog says nothing about a new Desktop payload's Python environment."""
    import venv
    from types import SimpleNamespace

    from hermes_cli import default_plugins as defaults
    from pm import paths
    from pm.environments import selected_venv, venv_command, venv_python
    from pm.packages import Venv

    engine = importlib.import_module("pm.install")
    core, plugin = recovery_graph
    home = tmp_path / "home"
    profile = home / "profiles" / "secondary"
    provider = profile / "plugins" / "example"
    provider.parent.mkdir(parents=True)
    plugin.rename(provider)
    config = profile / "config.yaml"
    selection = "memory:\n  provider: example\n"
    config.write_text(selection, encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setattr(paths, "repo_root", lambda: core)
    uv = shutil.which("uv")
    assert uv
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))
    attempts = []

    def sync(**kwargs):
        attempts.append(kwargs)
        if fail_sync:
            raise RuntimeError("offline dependency failure")
        engine.sync_venv(**kwargs)

    monkeypatch.setattr("pm.client.sync_venv", sync)
    env = {**runtime_environment(), "UV_PYTHON": sys.executable, "UV_OFFLINE": "1"}
    env.pop("UV_NO_CONFIG", None)
    subprocess.run([uv, "lock"], cwd=core, env=env, check=True, capture_output=True, timeout=60)
    (core / "install-stamp.json").write_text(
        json.dumps({"payload": "bundled", "distribution": "desktop-app", "updateMechanism": "microsoft-store"}),
        encoding="utf-8")
    # Boot the selected site via the payload's interpreter, as the packaged launcher does.
    interpreter = tmp_path / "interpreter"
    venv.EnvBuilder(with_pip=False, symlinks=False).create(interpreter)
    manifest = {"repo": "core", "venv": "venv", "store": "tools",
                "runtime": {"storePython": venv_python(interpreter).relative_to(tmp_path).as_posix()}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    payload = tmp_path / "venv"
    payload.mkdir()
    (payload / "pyvenv.cfg").touch()
    store = tmp_path / "tools"
    store.mkdir()
    Facts(store / "facts.json").record_state("venv", Venv(core).expected_stamp([], plugin_dirs=[]), [])
    baked = (store / "facts.json").read_bytes()
    monkeypatch.setattr(defaults, "_fast_settled_hit", lambda *_: True)
    monkeypatch.setattr(defaults, "default_entries", list)
    monkeypatch.setattr(defaults, "_live_catalog_unreachable", lambda: False)
    default_passes = []

    def install_defaults(**kwargs):
        default_passes.append(kwargs)
        return {"installed": [], "owed": []}

    monkeypatch.setattr(defaults, "install_and_record", install_defaults)
    discovery = importlib.import_module("pm.workspace")
    discovered = []
    real_build = discovery.build_member_dirs
    monkeypatch.setattr(discovery, "build_member_dirs", lambda *a, **kw: discovered.append(1) or real_build(*a, **kw))

    def run_child(run_id, home):
        code = defaults._ensure_child_work(run_id, home, say=print)
        return SimpleNamespace(poll=lambda: code, returncode=code)

    monkeypatch.setattr(defaults, "_launch_ensure_child", run_child)
    assert engine.drift()["venv"] == "out of sync with uv.lock"
    config.write_text(selection + "security:\n  allow_lazy_installs: false\n", encoding="utf-8")
    assert defaults.ensure_defaults()[0] == 0
    assert attempts == []
    config.write_text(selection, encoding="utf-8")
    code, result = defaults.ensure_defaults()
    assert attempts == [{}]
    assert (store / "facts.json").read_bytes() == baked
    if fail_sync:
        assert code == defaults.ENSURE_EXIT_OWED
        assert "offline dependency failure" in str(result["owed"])
        assert selected_venv(core) == payload
        assert "venv" in engine.drift()
        # The failed sync neither skipped nor backed off this pass's default plugin installs.
        from hermes_cli.memory_provider_migration import _failed_recently
        from pm.environments import dependency_home_root
        assert default_passes and not _failed_recently(Path(dependency_home_root()), defaults._BACKOFF)
        defaults.ensure_defaults()
        assert len(attempts) == 1  # backoff
        return
    assert code == 0
    assert "venv" not in engine.drift()
    selected = selected_venv(core)
    assert selected != payload
    command = venv_command(core, selected, ("-I",))
    assert Path(command[0]) == venv_python(interpreter)
    loaded = subprocess.run(
        [*command, "-c", "import core_dep, plugin_dep; print(plugin_dep.__version__)"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert loaded.stdout.strip() == "1.0"
    assert defaults.ensure_defaults()[0] == 0
    assert len(attempts) == 1
    checks = len(discovered)
    assert defaults.ensure_defaults()[0] == 0
    assert len(discovered) == checks  # unchanged inputs: the settled start skips discovery
    config.write_text(selection + "# restored\n", encoding="utf-8")
    assert defaults.ensure_defaults()[0] == 0
    assert len(discovered) == checks + 1
    # A provider's dependency declaration edited in place (its folder's stat unchanged) is checked too.
    declaration = provider / "pyproject.toml"
    declaration.write_text(declaration.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert defaults.ensure_defaults()[0] == 0
    assert len(discovered) == checks + 2
    assert selected_venv(core) == selected


@pytest.mark.parametrize("failure", [None, "missing_lock", "corrupt_facts", "empty_environment", "missing_extras", "validation", "publication"])
def test_repair_restores_recorded_plugin_dependencies_without_config(tmp_path, monkeypatch, recovery_graph, failure):
    from pm import paths
    from pm import workspace
    from pm.environments import selected_venv, site_packages

    engine = importlib.import_module("pm.install")
    uv = shutil.which("uv")
    assert uv, "recovery integration requires real uv"
    core, plugin = recovery_graph
    monkeypatch.setattr(paths, "repo_root", lambda: core)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))
    monkeypatch.setattr(engine, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(workspace, "enabled_member_dirs", lambda: [plugin])
    # The committed core lock is independent of the plugin union.
    env = {**runtime_environment(), "UV_PYTHON": sys.executable, "UV_OFFLINE": "1"}
    env.pop("UV_NO_CONFIG", None)
    subprocess.run([uv, "lock"], cwd=core, env=env, capture_output=True, check=True, timeout=60)
    engine.sync_venv([], explicit=True)
    old = selected_venv(core)
    old_fact = Facts(paths.runtime_facts_path()).get("venv")
    old_lock = Path(old_fact["resolved_lock"]).read_bytes()
    config = tmp_path / "home" / "config.yaml"
    config.write_bytes(b"plugins:\n  enabled: [repair-plugin]\n")
    config_before = config.read_bytes()
    shutil.rmtree(site_packages(old) / "core_dep")
    shutil.rmtree(site_packages(old) / "plugin_dep")

    def broken_config(*args, **kwargs):
        raise AssertionError("repair must use the recorded graph, not parse config")
    monkeypatch.setattr(engine, "lazy_installs_allowed", broken_config)
    monkeypatch.setattr(workspace, "enabled_member_dirs", broken_config)
    if failure:
        from pm import recovery
        from pm.package import InstallError

        if failure == "corrupt_facts":
            paths.runtime_facts_path().write_text("invalid recorded state", encoding="utf-8")
        elif failure in {"empty_environment", "missing_extras"}:
            data = json.loads(paths.runtime_facts_path().read_text(encoding="utf-8"))
            recorded = data["packages"]["venv"]
            if failure == "empty_environment":
                recorded["environment"] = ""
            else:
                recorded.pop("extras")
            paths.runtime_facts_path().write_text(json.dumps(data), encoding="utf-8")
        old_facts = paths.runtime_facts_path().read_bytes()
        def fail(*args, **kwargs):
            raise InstallError("venv", "injected validation or publication failure")
        if failure == "missing_lock":
            Path(old_fact["resolved_lock"]).unlink()
        elif failure == "validation":
            monkeypatch.setattr(recovery, "validate_environment", fail)
        elif failure == "publication":
            monkeypatch.setattr(Facts, "record_state", fail)
        with pytest.raises((InstallError, ValueError)):
            engine.sync_venv(repair=True)
        assert paths.runtime_facts_path().read_bytes() == old_facts
        if failure not in {"corrupt_facts", "empty_environment"}:
            assert selected_venv(core) == old
        assert config.read_bytes() == config_before
        assert old.is_dir()
        return

    engine.sync_venv(repair=True)
    restored = selected_venv(core)
    assert restored != old
    python = restored / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run(
        [str(python), "-I", "-c", "import core_dep, plugin_dep; print(core_dep.__version__, plugin_dep.__version__)"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert result.stdout.strip() == "1.0 1.0"
    new_fact = Facts(paths.runtime_facts_path()).get("venv")
    assert new_fact["stamp"] == old_fact["stamp"]
    assert Path(new_fact["resolved_lock"]).read_bytes() == old_lock
    assert old.is_dir() and not (site_packages(old) / "plugin_dep").exists()
    assert config.read_bytes() == config_before


@pytest.mark.platforms("posix")
def test_repair_prunes_recorded_extras_the_tree_no_longer_declares(tmp_path, monkeypatch, recovery_graph):
    """A stale recorded extra must not ride the ledger into `uv sync` on repair.

    Regression mirror of #122248's launch-path prune for the repair path: when
    the recorded fact carries no replayed workspace (the shape
    `pm.recovery.refresh_dependencies` writes on its offline fallback, and
    pre-workspace ledgers), repair rebuilds from the CURRENT pyproject/uv.lock.
    The recorded spelling of a still-declared extra survives untouched.
    """
    import pm.paths as paths
    import pm.workspace as workspace
    from pm.environments import selected_venv, site_packages

    engine = importlib.import_module("pm.install")
    uv = shutil.which("uv")
    assert uv, "recovery integration requires real uv"
    core, plugin = recovery_graph
    monkeypatch.setattr(paths, "repo_root", lambda: core)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))
    monkeypatch.setattr(engine, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(workspace, "enabled_member_dirs", lambda: [plugin])
    env = {**runtime_environment(), "UV_PYTHON": sys.executable, "UV_OFFLINE": "1"}
    env.pop("UV_NO_CONFIG", None)
    subprocess.run([uv, "lock"], cwd=core, env=env, capture_output=True, check=True, timeout=60)
    engine.sync_venv([], explicit=True)

    old = selected_venv(core)
    old_fact = Facts(paths.runtime_facts_path(), strict=True).get("venv")
    assert old_fact is not None
    # The no-replay shape: refresh_dependencies' offline fallback re-records
    # the selection without the replayed workspace keys.
    fact = Facts(paths.runtime_facts_path(), strict=True)
    fact.record_state("venv", "stale", ["all", "removed-extra"])
    shutil.rmtree(site_packages(old) / "core_dep")

    engine.sync_venv(repair=True)

    restored = selected_venv(core)
    assert restored != old
    python = restored / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run(
        [str(python), "-I", "-c", "import core_dep; print(core_dep.__version__)"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert result.stdout.strip() == "1.0"
    repaired_fact = Facts(paths.runtime_facts_path(), strict=True).get("venv")
    assert repaired_fact is not None
    assert repaired_fact["extras"] == ["all"]
    # The repaired ledger must read CURRENT against the members the launch
    # path will stamp with — a stamp over a different member set would make
    # the next ordinary sync report "out of sync" and pay a spurious rebuild.
    from pm.packages import Venv
    from pm.registry import get_package

    venv_package = get_package("venv")
    assert isinstance(venv_package, Venv)
    assert repaired_fact["stamp"] == venv_package.expected_stamp(["all"])


def test_uncertain_profile_selection_skips_sync_but_not_admission_or_recorded_repair(tmp_path, monkeypatch, recovery_graph, caplog):
    from pm import paths
    from hermes_cli.plugins_admission import AdmissionRefused, admit_plugin_set_change
    from pm.environments import install_state_dir, selected_venv, site_packages

    engine = importlib.import_module("pm.install")
    # Use the same engine for admission and repair with the offline uv fixture.
    monkeypatch.setattr("pm.client.sync_venv", engine.sync_venv)
    uv = shutil.which("uv")
    assert uv
    core, original_plugin = recovery_graph
    home = tmp_path / "home"
    sibling = home / "profiles" / "worker"
    plugin = sibling / "plugins" / "worker-deps"
    plugin.parent.mkdir(parents=True)
    original_plugin.rename(plugin)
    active_config = home / "config.yaml"
    active_config.write_text("plugins:\n  enabled: []\n", encoding="utf-8")
    sibling_config = sibling / "config.yaml"
    sibling_config.write_text("plugins:\n  enabled: [worker-deps]\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(paths, "repo_root", lambda: core)
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))
    monkeypatch.setattr(engine, "lazy_installs_allowed", lambda: True)
    env = {**runtime_environment(), "UV_PYTHON": sys.executable, "UV_OFFLINE": "1"}
    env.pop("UV_NO_CONFIG", None)
    subprocess.run([uv, "lock"], cwd=core, env=env, check=True, capture_output=True, timeout=60)
    engine.sync_venv([], explicit=True)
    old = selected_venv(core)
    before_facts = paths.runtime_facts_path().read_bytes()
    before_config = active_config.read_bytes()
    before_generations = set((install_state_dir(core) / "environments").iterdir())
    old_lock = Path(Facts(paths.runtime_facts_path()).get("venv")["resolved_lock"]).read_bytes()
    sibling_config.write_text("plugins:\n  enabled: [unclosed\n", encoding="utf-8")
    damaged_config = sibling_config.read_bytes()

    with pytest.raises(AdmissionRefused, match="config.yaml"):
        admit_plugin_set_change(set(), set(), active_plugins_dir=home / "plugins")
    assert paths.runtime_facts_path().read_bytes() == before_facts
    assert active_config.read_bytes() == before_config
    assert selected_venv(core) == old
    assert set((install_state_dir(core) / "environments").iterdir()) == before_generations

    shutil.rmtree(site_packages(old) / "plugin_dep")
    engine.sync_venv(repair=True)
    repaired = selected_venv(core)
    assert repaired != old
    python = repaired / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    result = subprocess.run(
        [str(python), "-I", "-c", "import plugin_dep; print(plugin_dep.__version__)"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert result.stdout.strip() == "1.0"
    assert Path(Facts(paths.runtime_facts_path()).get("venv")["resolved_lock"]).read_bytes() == old_lock
    with pytest.raises(ValueError, match="config.yaml"):
        engine.sync_venv(explicit=True)
    assert str(sibling_config) in caplog.text
    assert selected_venv(core) == repaired
    result = subprocess.run(
        [str(repaired / ("Scripts/python.exe" if os.name == "nt" else "bin/python")),
         "-I", "-c", "import core_dep; print(core_dep.__version__)"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=30,
    )
    assert result.stdout.strip() == "1.0"
    assert active_config.read_bytes() == before_config
    assert sibling_config.read_bytes() == damaged_config
