"""An external system package owns the Python environment PM admits against, never rebuilds."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from pm import install as pm_install
from pm import runtime
from pm.package import InstallError
from pm.package_admission import PackageEnvironment, SYSTEM_PACKAGE_REMEDY, system_package
from pm.plugin_inputs import Members
from tests.pm._fixtures import (
    client as client,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
    isolated_python as isolated_python,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
    stage_host_python,
)

# Spawns children with a home it builds itself; the parent's must stay real.
pytestmark = pytest.mark.real_machine_home


def _distribution(site: Path, name: str, version: str, requires=(), extras=()) -> None:
    metadata = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    metadata.extend(f"Provides-Extra: {extra}" for extra in extras)
    metadata.extend(f"Requires-Dist: {requirement}" for requirement in requires)
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("\n".join(metadata) + "\n", encoding="utf-8")


@pytest.fixture
def system_site(tmp_path, monkeypatch):
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.setattr(sys, "prefix", "/usr")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    original = sysconfig.get_paths

    def paths(*args, **kwargs):
        found = original(*args, **kwargs)
        found["purelib"] = found["platlib"] = str(site)
        return found

    monkeypatch.setattr(sysconfig, "get_paths", paths)
    return site


def _package_stamp(**overrides):
    fields = {"updateMechanism": "external", "distribution": "exampleos", "dependencyOwner": "package"}
    fields.update(overrides)
    return fields


def _stamp(tmp_path, monkeypatch, fields):
    share = tmp_path / "share"
    share.mkdir(exist_ok=True)
    (share / "install-stamp.json").write_text(json.dumps(fields), encoding="utf-8")
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(share))


def test_system_package_stamp_names_the_running_environment(tmp_path, monkeypatch, system_site):
    _stamp(tmp_path, monkeypatch, _package_stamp(
        payload="bootstrap", pythonPath=["/ignored/for/system/packages"]))
    assert system_package() == PackageEnvironment((str(system_site),))


@pytest.mark.parametrize("fields", [
    {"updateMechanism": "self", "distribution": "exampleos", "dependencyOwner": "package"},
    {"updateMechanism": "external", "distribution": "exampleos"},
    {"updateMechanism": "external", "distribution": "exampleos", "dependencyOwner": "application"},
    {"updateMechanism": "external", "distribution": "exampleos", "dependencyOwner": 7},
    {"updateMechanism": "external", "dependencyOwner": "package"},
    {"updateMechanism": "external", "distribution": "", "dependencyOwner": "package"},
    {"updateMechanism": "external", "distribution": 7, "dependencyOwner": "package"},
    {"updateMechanism": "external", "distribution": "exampleos", "dependencyOwner": "package",
     "pmRuntime": "/tmp/pm-runtime"},
    {"updateMechanism": "external", "distribution": "exampleos", "dependencyOwner": "package",
     "payload": "bundled"},
])
def test_only_an_opted_in_external_system_package_stamp_is_admitted(tmp_path, monkeypatch, system_site, fields):
    _stamp(tmp_path, monkeypatch, fields)
    assert system_package() is None


def test_a_virtual_environment_is_never_the_system_package(tmp_path, monkeypatch, system_site):
    _stamp(tmp_path, monkeypatch, _package_stamp())
    monkeypatch.setattr(sys, "prefix", "/tmp/venv")
    assert system_package() is None


def test_a_foreign_checkout_is_not_the_system_package(tmp_path, monkeypatch, system_site):
    from pm import paths

    _stamp(tmp_path, monkeypatch, _package_stamp())
    checkout = tmp_path / "checkout"
    (checkout / ".git").mkdir(parents=True)
    monkeypatch.setattr(paths, "repo_root", lambda: checkout)
    assert system_package() is None


def test_system_package_is_recognized_in_a_staged_system_interpreter(tmp_path):
    """The public path reads the running prefix's site directory and the opt-in stamp."""
    prefix = tmp_path / "prefix"
    python = stage_host_python(prefix / "bin" / "python3.14")
    stdlib = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = prefix / "lib" / stdlib / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    _distribution(site, "hermes-agent", "1.2.3")
    share = prefix / "share"
    share.mkdir()
    (share / "install-stamp.json").write_text(json.dumps(_package_stamp()), encoding="utf-8")
    repo = Path(__file__).resolve().parents[2]
    env = {"PYTHONPATH": str(repo), "HERMES_INSTALL_ROOT": str(share),
           "PATH": os.environ.get("PATH", "")}
    result = subprocess.run(
        [str(python), "-c",
         "from pm.package_admission import system_package; "
         "package = system_package(); assert package is not None; print(package.import_path[0])"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(site)


def test_venv_is_current_checks_installed_extras(client, tmp_path, monkeypatch, system_site):
    _distribution(system_site, "hermes-agent", "1.2.3",
                  requires=("present-dist>=1; extra == 'web'", "absent-dist>=2; extra == 'voice'"),
                  extras=("web", "voice"))
    _distribution(system_site, "present-dist", "1.5")
    package = PackageEnvironment((str(system_site),))
    _stamp(tmp_path, monkeypatch, _package_stamp())
    monkeypatch.setattr(pm_install, "system_package", lambda: package)
    assert client.venv_is_current(extras=["web"], plugins=Members([])) is True
    assert client.venv_is_current(extras=["voice"], plugins=Members([])) is False


def _built_nothing():
    from pm import paths
    from pm.environments import install_state_dir

    state = install_state_dir(paths.repo_root())
    return not any((state / name).exists() for name in ("facts.json", "environments", "publication.json"))


def _sync(client, extras=(), *, repair=False):
    kwargs = {"repair": True} if repair else {"plugins": Members([])}
    client.sync_venv(None if repair else list(extras), explicit=True, **kwargs)


def test_system_package_sync_refuses_repair_and_missing_extras(client, tmp_path, monkeypatch, system_site):
    _distribution(system_site, "hermes-agent", "1.2.3",
                  requires=("absent-dist>=2; extra == 'voice'",), extras=("voice",))
    package = PackageEnvironment((str(system_site),))
    _stamp(tmp_path, monkeypatch, _package_stamp())
    monkeypatch.setattr(pm_install, "system_package", lambda: package)

    with pytest.raises(InstallError, match="part of its system package"):
        _sync(client, repair=True)
    with pytest.raises(InstallError, match="cannot provide extra 'unknown'"):
        _sync(client, ["unknown"])
    with pytest.raises(InstallError, match="lacks absent-dist>=2"):
        _sync(client, ["voice"])
    assert _built_nothing()


def test_system_package_sync_records_no_rebuild(client, tmp_path, monkeypatch, system_site):
    from pm import receipt

    _distribution(system_site, "hermes-agent", "1.2.3")
    recorded = []
    monkeypatch.setattr(receipt, "record_venv_rebuild", lambda rebuilt, reason: recorded.append((rebuilt, reason)))
    _stamp(tmp_path, monkeypatch, _package_stamp())
    package = PackageEnvironment((str(system_site),))
    monkeypatch.setattr(pm_install, "system_package", lambda: package)
    _sync(client)
    assert recorded == [(False, "system package")]
    assert _built_nothing()


def test_system_toolchain_uses_the_package_uv_and_interpreter(tmp_path, monkeypatch, system_site):
    from pm.environment import managed_environment

    _stamp(tmp_path, monkeypatch, _package_stamp())
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    uv = prefix / "bin" / "uv"
    uv.write_text("", encoding="utf-8")
    uv.chmod(0o755)
    python = tmp_path / "bin" / "python3"
    python.parent.mkdir()
    python.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    monkeypatch.setattr(sys, "executable", str(python))
    environment = managed_environment(tmp_path / "environment", cache=tmp_path / "cache", offline=True)
    assert environment.uv == uv and environment.python == python


def test_system_toolchain_reports_missing_uv(tmp_path, monkeypatch, system_site):
    from pm.environment import managed_environment

    _stamp(tmp_path, monkeypatch, _package_stamp())
    prefix = tmp_path / "prefix"
    monkeypatch.setattr(sys, "prefix", str(prefix))
    monkeypatch.setattr(sys, "base_prefix", str(prefix))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python3"))
    with pytest.raises(InstallError, match="does not provide an executable uv"):
        managed_environment(tmp_path / "environment", cache=tmp_path / "cache", offline=True)


def test_is_runtime_admits_a_system_package(tmp_path, monkeypatch, system_site):
    _stamp(tmp_path, monkeypatch, _package_stamp())
    assert runtime.is_runtime() is True


def test_drift_does_not_owe_pm_tools_to_a_system_package(tmp_path, monkeypatch, system_site):
    from pm import paths

    _stamp(tmp_path, monkeypatch, _package_stamp())
    facts = tmp_path / "facts.json"
    facts.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paths, "facts_path", lambda: facts)
    assert pm_install.drift() == {}


def _stamp_fields(**overrides):
    fields = dict(update_mechanism="external", commit="a" * 40, branch="main", dirty=False,
                  base_version="1.2.3", distance=0, commit_date=1, source="build")
    fields.update(overrides)
    return fields


def test_stamp_writer_accepts_any_package_distribution_identifier():
    from scripts.write_install_stamp import build_stamp

    stamp = build_stamp(**_stamp_fields(distribution="exampleos", dependency_owner="package"))
    assert stamp["distribution"] == "exampleos"
    assert stamp["dependencyOwner"] == "package"
    with pytest.raises(SystemExit, match="invalid --distribution"):
        build_stamp(**_stamp_fields(distribution="Example OS"))
    with pytest.raises(SystemExit, match="invalid --dependency-owner"):
        build_stamp(**_stamp_fields(distribution="exampleos", dependency_owner="application"))


def test_stamp_writer_omits_the_opt_in_when_not_given():
    from scripts.write_install_stamp import build_stamp

    stamp = build_stamp(**_stamp_fields(distribution="docker"))
    assert "dependencyOwner" not in stamp


def test_stamp_writer_cli_writes_the_dependency_owner(tmp_path):
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "install-stamp.json"
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "write_install_stamp.py"), "--output", str(output),
         "--update-mechanism", "external", "--source", "build", "--commit", "a" * 40,
         "--branch", "main", "--base-version", "1.2.3", "--distance", "0", "--commit-date", "1",
         "--distribution", "exampleos", "--dependency-owner", "package"],
        cwd=root, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["dependencyOwner"] == "package"


def test_system_package_sync_uses_system_package_remedy(client, tmp_path, monkeypatch, system_site):
    _distribution(system_site, "hermes-agent", "1.2.3",
                  requires=("absent-dist>=2; extra == 'voice'",), extras=("voice",))
    _stamp(tmp_path, monkeypatch, _package_stamp())
    package = PackageEnvironment((str(system_site),))
    monkeypatch.setattr(pm_install, "system_package", lambda: package)
    with pytest.raises(InstallError) as caught:
        _sync(client, ["voice"])
    assert caught.value.remedy == SYSTEM_PACKAGE_REMEDY
