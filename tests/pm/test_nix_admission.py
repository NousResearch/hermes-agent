"""A Nix package's environment is admitted against, never rebuilt (pm.nix_admission)."""
from __future__ import annotations

import importlib
import shutil
import json
import os
import subprocess
from pathlib import Path

import pytest

from pm import paths
from pm.package import InstallError
from pm.plugin_inputs import Candidates, Members, Selection, StagedUpdate

from tests.pm._fixtures import (
    client as client,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
    isolated_python as isolated_python,  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import
)

# Spawns children with a home it builds itself; the parent's must stay real.
pytestmark = pytest.mark.real_machine_home

ABSENT = "hermes-nix-absent-dist>=1"


def _nix_package(tmp_path, monkeypatch, isolated_python, import_path=None) -> Path:
    """The Nix layout: the executing tree carries no stamp, lockfile or project file of its own
    that PM may use; the wrapper's HERMES_INSTALL_ROOT names the directory holding the stamp,
    which names the package's PM runtime and the import path its build closed over (by default
    this interpreter's, where ``packaging`` lives)."""
    import sys

    site = subprocess.run([str(isolated_python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
                          capture_output=True, text=True, check=True).stdout.strip()
    runtime = tmp_path / "pm-runtime"
    runtime.mkdir()
    (runtime / "pm-runtime.json").write_text(json.dumps({"python": str(isolated_python), "sitePackages": site}), encoding="utf-8")
    share = tmp_path / "share" / "hermes-agent"
    share.mkdir(parents=True)
    path = [str(entry) for entry in import_path] if import_path is not None else [p for p in sys.path if p]
    (share / "install-stamp.json").write_text(json.dumps(
        {"distribution": "nix", "baseVersion": "1.2.3", "pmRuntime": str(runtime), "pythonPath": path}), encoding="utf-8")
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(share))
    executing = Path(paths.__file__).resolve().parent.parent
    assert paths.repo_root() == executing and not (executing / "install-stamp.json").exists()
    return executing


def _home(tmp_path, plugins: dict[str, list[str]], enabled=()):
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    for name, requirements in plugins.items():
        directory = home / "plugins" / name
        directory.mkdir(parents=True)
        (directory / "plugin.yaml").write_text(
            f"name: {name}\n" + (f"python_dependencies: {json.dumps(requirements)}\n" if requirements else ""), encoding="utf-8")
    (home / "config.yaml").write_text(f"# keep my comment\nplugins:\n  enabled: {json.dumps(list(enabled))}\n", encoding="utf-8")
    return home


def _select(client, home, enabled, disabled=()):
    client.sync_venv(explicit=True, plugins=Selection({
        "home": str(home), "enabled": list(enabled), "disabled": list(disabled), "extra_dirs": [],
    }))


def _enabled(home):
    from utils import fast_safe_load

    return fast_safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]["enabled"]


def _built_nothing(repo):
    from pm.environments import install_state_dir

    state = install_state_dir(repo)
    return not any((state / name).exists() for name in ("facts.json", "environments", "publication.json")) \
        and not paths.facts_path().exists()


def test_a_selection_is_published_without_building(client, tmp_path, monkeypatch, isolated_python):
    repo = _nix_package(tmp_path, monkeypatch, isolated_python)
    home = _home(tmp_path, {"plain": []})
    _select(client, home, ["plain"])
    assert _enabled(home) == ["plain"]
    assert "# keep my comment" in (home / "config.yaml").read_text(encoding="utf-8-sig")
    assert _built_nothing(repo)


def test_a_plugin_whose_requirements_are_already_importable_is_admitted(client, tmp_path, monkeypatch, isolated_python):
    repo = _nix_package(tmp_path, monkeypatch, isolated_python)
    home = _home(tmp_path, {"satisfied": ["packaging>=20"]})
    _select(client, home, ["satisfied"])
    assert _enabled(home) == ["satisfied"]
    assert _built_nothing(repo)


def test_a_plugin_is_refused_by_the_package_it_lacks(client, tmp_path, monkeypatch, isolated_python):
    repo = _nix_package(tmp_path, monkeypatch, isolated_python)
    home = _home(tmp_path, {"needy": [ABSENT, "packaging>=99999"]})
    before = (home / "config.yaml").read_bytes()
    with pytest.raises(InstallError) as caught:
        _select(client, home, ["needy"])
    assert f"{ABSENT} (plugin 'needy')" in caught.value.cause
    assert "packaging>=99999 (found " in caught.value.cause
    assert "extraPythonPackages" in caught.value.remedy
    assert (home / "config.yaml").read_bytes() == before
    assert _built_nothing(repo)


def test_an_unsatisfied_plugin_enabled_earlier_does_not_block_other_changes(client, tmp_path, monkeypatch,
                                                                             isolated_python):
    """Enabled by hand before admission worked: it stays, and neither it nor its neighbours are stuck."""
    _nix_package(tmp_path, monkeypatch, isolated_python)
    home = _home(tmp_path, {"broken": [ABSENT], "plain": []}, enabled=["broken"])
    _select(client, home, ["broken", "plain"])
    assert _enabled(home) == ["broken", "plain"]
    _select(client, home, ["plain"], disabled=["broken"])
    assert _enabled(home) == ["plain"]
    with pytest.raises(InstallError, match="plugin 'broken'"):
        _select(client, home, ["broken", "plain"])


def test_an_unsatisfied_plugin_enabled_earlier_does_not_block_calls_that_leave_it_enabled(client, tmp_path, monkeypatch,
                                                                                         isolated_python):
    """Memory setup, an extra's setup and `hermes pm install` change no selection: only what they bring is judged."""
    import sys

    site = tmp_path / "app-site"
    _distribution(site, "hermes-agent", "1.2.3", ["Provides-Extra: web", "Requires-Dist: packaging>=20; extra == 'web'"])
    _nix_package(tmp_path, monkeypatch, isolated_python, import_path=[site, *(entry for entry in sys.path if entry)])
    home = _home(tmp_path, {"broken": [ABSENT], "provider": ["packaging>=20"], "needy": [ABSENT]},
                 enabled=["broken", "webby"])
    _project_plugin(home, "webby", f'dependencies = []\n[project.optional-dependencies]\nweb = ["{ABSENT}"]\n')
    provider, needy, broken, webby = (home / "plugins" / name for name in ("provider", "needy", "broken", "webby"))
    assert client.venv_is_current(plugins=Candidates([provider])) is True
    client.sync_venv(explicit=True, plugins=Candidates([provider]))
    client.sync_venv([], explicit=True)
    # A plugin the call names is judged whole, enabled or not.
    assert client.venv_is_current(plugins=Candidates([broken])) is False
    assert client.venv_is_current(plugins=Candidates([needy])) is False
    with pytest.raises(InstallError, match="plugin 'needy'"):
        client.sync_venv(explicit=True, plugins=Candidates([needy]))
    # What a requested extra adds to an enabled member is the call's doing.
    assert client.venv_is_current(extras=["web"], plugins=Candidates([provider])) is False
    with pytest.raises(InstallError, match="plugin 'webby'"):
        client.sync_venv(["web"], explicit=True)
    client.sync_venv(["web"], explicit=True, plugins=Members([]))  # exactly these members: none
    with pytest.raises(InstallError) as caught:
        client.sync_venv(["web"], explicit=True, plugins=Candidates([webby]))
    assert caught.value.cause.count("(plugin 'webby')") == 1


@pytest.mark.parametrize("active,requirements,published", [
    (True, [ABSENT], False),
    (True, ["packaging>=20"], True),
    (False, [ABSENT], True),  # a disabled plugin's code brings nothing into the environment
])
def test_a_plugin_update_follows_the_same_rule(client, tmp_path, monkeypatch, isolated_python,
                                               active, requirements, published):
    from pm.store import tree_digest

    repo = _nix_package(tmp_path, monkeypatch, isolated_python)
    # An enabled neighbour the package cannot satisfy is not this update's doing.
    home = _home(tmp_path, {"example": [], "broken": [ABSENT]}, enabled=["example", "broken"] if active else ["broken"])
    target = home / "plugins" / "example"
    (target / "code.py").write_text("old code", encoding="utf-8")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "plugin.yaml").write_text(f"name: example\npython_dependencies: {json.dumps(requirements)}\n", encoding="utf-8")
    (staged / "code.py").write_text("new code", encoding="utf-8")
    update = StagedUpdate({"staged": str(staged), "target": str(target), "target_digest": tree_digest(target),
                           "old_metadata": {}, "new_metadata": {"example": {"revision": "new"}}})
    if published:
        client.sync_venv(explicit=True, plugins=update)
    else:
        with pytest.raises(InstallError, match="plugin 'example'"):
            client.sync_venv(explicit=True, plugins=update)
    assert (target / "code.py").read_text(encoding="utf-8-sig") == ("new code" if published else "old code")
    assert not list(target.parent.glob(".previous-*"))
    assert _built_nothing(repo)


def test_extras_are_checked_through_the_worker(client, tmp_path, monkeypatch, isolated_python):
    _nix_package(tmp_path, monkeypatch, isolated_python)
    (tmp_path / "home").mkdir()
    with pytest.raises(InstallError, match="extra 'no-such-extra' \\(no such extra in this Hermes\\)") as caught:
        client.sync_venv(["no-such-extra"], explicit=True)
    assert caught.value.remedy == "nothing was changed"  # no rebuild adds an extra Hermes does not declare
    assert client.venv_is_current() is True
    assert client.venv_is_current(extras=["no-such-extra"]) is False
    with pytest.raises(InstallError, match="part of its Nix package"):
        client.sync_venv(repair=True)


def _project_plugin(home, name: str, body: str) -> Path:
    directory = home / "plugins" / name
    directory.mkdir(parents=True)
    (directory / "plugin.yaml").write_text(f"name: {name}\n", encoding="utf-8")
    (directory / "pyproject.toml").write_text(f'[project]\nname = "{name}"\nversion = "1"\n{body}', encoding="utf-8")
    return directory


def test_a_plugin_is_admitted_by_the_requirements_its_own_extras_bring(client, tmp_path, monkeypatch,
                                                                       isolated_python):
    """``plugin[feature]`` in a plugin's dependencies installs that feature, not a distribution."""
    _nix_package(tmp_path, monkeypatch, isolated_python)
    home = _home(tmp_path, {})
    _project_plugin(home, "featured", 'dependencies = ["featured[feat]"]\n'
                    '[project.optional-dependencies]\nfeat = ["packaging>=20"]\n')
    _project_plugin(home, "needy", f'dependencies = ["needy[feat]"]\n[project.optional-dependencies]\nfeat = ["{ABSENT}"]\n')
    _select(client, home, ["featured"])
    assert _enabled(home) == ["featured"]
    before = (home / "config.yaml").read_bytes()
    with pytest.raises(InstallError) as caught:
        _select(client, home, ["featured", "needy"])
    assert f"{ABSENT} (plugin 'needy')" in caught.value.cause
    assert (home / "config.yaml").read_bytes() == before


def test_a_plugin_is_admitted_by_what_the_package_build_added_whatever_path_the_caller_has(client, tmp_path,
                                                                                        monkeypatch, isolated_python):
    """extraPythonPackages reach the application through the wrapper's PYTHONPATH, which the TUI and
    the test runner replace or clear (nix/checks.nix); the package's stamp still names them."""
    import sys

    extra = tmp_path / "extra-site"
    _distribution(extra, "nix-extra-dist", "2.0")
    _nix_package(tmp_path, monkeypatch, isolated_python, import_path=[*(p for p in sys.path if p), extra])
    assert str(extra) not in sys.path
    home = _home(tmp_path, {"extended": ["nix-extra-dist>=2"]})
    _select(client, home, ["extended"])
    assert _enabled(home) == ["extended"]


def test_a_nix_package_owes_no_pm_tools_once_pm_has_installed_one(tmp_path, monkeypatch, isolated_python):
    """`hermes pm install python` leaves a facts file, as a plugin sync before this fix did (#145208).
    The tools the package puts on PATH still are not PM's to report, so an extra's install is not
    stopped at "tools not on PATH" (#161632)."""
    from pm.install import drift
    from pm.lock import Facts

    _nix_package(tmp_path, monkeypatch, isolated_python)
    Facts(paths.facts_path()).record("python", "3.14.0", "python-3.14.0", {}, paths.store_root())
    assert drift() == {}


def test_pm_repair_on_a_nix_package_says_what_repairs_it(tmp_path, monkeypatch, isolated_python, capsys):
    """The plugin loader tells a user with a missing dependency to run `hermes pm repair`."""
    from pm import cli

    _nix_package(tmp_path, monkeypatch, isolated_python)
    assert cli.cmd_repair(None) == 1
    assert "part of its Nix package" in capsys.readouterr().out


def test_a_bare_pm_install_on_a_nix_package_fetches_none_of_the_packages_tools(tmp_path, monkeypatch, isolated_python):
    """The wrapper already puts the pinned tools on PATH; fetching them again cost 1.5 GB and left a
    standalone Python fact behind (#145208). Optional defaults (the browser) stay the user's choice."""
    import argparse
    from pm import cli
    from pm.defaults import default_packages

    _nix_package(tmp_path, monkeypatch, isolated_python)
    monkeypatch.setenv("PATH", os.environ["PATH"])  # activate() rewrites it
    fetched: list[str] = []
    monkeypatch.setattr(cli, "_install_names", lambda names, **kwargs: fetched.extend(names) or 0)
    monkeypatch.setattr(cli, "_install_python_environments", lambda extras, **kwargs: 0)
    assert cli.cmd_install(argparse.Namespace(names=[], extra=None)) == 0
    assert fetched == default_packages(cli._lockfile().names())


def test_pm_doctor_on_a_nix_package_counts_the_packages_tools_as_present(tmp_path, monkeypatch, isolated_python,
                                                                         capsys):
    import argparse
    from pm import cli

    _nix_package(tmp_path, monkeypatch, isolated_python)
    monkeypatch.setattr(cli, "_doctor_uv_cache", lambda **kwargs: 0)
    assert cli.cmd_doctor(argparse.Namespace(repair=False)) == 0
    assert "ripgrep: provided by the Nix package" in capsys.readouterr().out


def test_a_nix_stamp_without_an_import_path_is_a_build_error(tmp_path, monkeypatch):
    from pm import nix_admission

    share = tmp_path / "share"
    share.mkdir()
    (share / "install-stamp.json").write_text(json.dumps({"distribution": "nix"}), encoding="utf-8")
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(share))
    with pytest.raises(InstallError, match="names no Python import path"):
        nix_admission.nix_package()


def _distribution(site: Path, name: str, version: str, lines=()):
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("\n".join(
        ["Metadata-Version: 2.3", f"Name: {name}", f"Version: {version}", *lines]) + "\n", encoding="utf-8")
    # importlib.metadata caches a directory's listing keyed on its mtime, which Linux takes from a
    # coarse clock: a change inside the same tick as the last scan stays invisible. A Nix store
    # environment never changes under a running process; these tests change it on purpose.
    importlib.invalidate_caches()


def test_missing_reports_extras_against_the_installed_core(tmp_path, monkeypatch):
    from pm import nix_admission

    site = tmp_path / "site"
    _distribution(site, "hermes-agent", "1.2.3", [
        "Provides-Extra: web", "Provides-Extra: voice", "Provides-Extra: all",
        "Requires-Dist: present-dist>=1; extra == 'web'",
        "Requires-Dist: absent-dist>=2; extra == 'voice'",
        "Requires-Dist: other-os-dist; sys_platform == 'no-such-os' and extra == 'web'",
        "Requires-Dist: hermes-agent[web]; extra == 'all'",
        "Requires-Dist: hermes-agent[voice]; extra == 'all'",
    ])
    _distribution(site, "present-dist", "1.5")
    _distribution(site, "odd-dist", "1.0-nix-unstable")
    package = nix_admission.NixPackage((str(site),))
    assert package.missing(["web"]) == []
    assert package.missing(["voice"]) == ["absent-dist>=2 (extra 'voice')"]
    assert package.missing(["all"]) == ["absent-dist>=2 (extra 'all')"]
    assert package.missing(["unknown"]) == ["extra 'unknown' (no such extra in this Hermes)"]
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text('name: plugin\npython_dependencies: ["odd-dist>=1", "present-dist>=2", '
                                        '"other-os-dist; sys_platform == \'no-such-os\'"]\n', encoding="utf-8")
    # A version no specifier can be compared with is present, not provably wrong; another OS's requirement is not asked.
    assert package.missing((), [plugin]) == ["present-dist>=2 (found 1.5) (plugin 'plugin')"]


def test_a_requested_extra_of_a_present_distribution_needs_its_own_requirements(tmp_path, monkeypatch):
    from pm import nix_admission

    site = tmp_path / "site"
    _distribution(site, "nix-transport", "1.0", [
        "Provides-Extra: socks",
        "Provides-Extra: tls",
        "Requires-Dist: nix-socks-helper>=2; extra == 'socks'",
        "Requires-Dist: nix-tls-helper>=1; extra == 'tls'",
        "Requires-Dist: nix-transport[socks]; extra == 'socks'",
    ])
    package = nix_admission.NixPackage((str(site),))
    plugin = tmp_path / "plugin"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text('name: plugin\npython_dependencies: ["nix-transport[socks]>=1"]\n', encoding="utf-8")

    # Present without the feature's requirement: refused, and only for the feature that was asked for.
    assert package.missing((), [plugin]) == ["nix-socks-helper>=2 (plugin 'plugin')"]
    _distribution(site, "nix-socks-helper", "1.0")
    assert package.missing((), [plugin]) == ["nix-socks-helper>=2 (found 1.0) (plugin 'plugin')"]
    shutil.rmtree(site / "nix_socks_helper-1.0.dist-info")
    _distribution(site, "nix-socks-helper", "2.0")
    assert package.missing((), [plugin]) == []

    # The plain distribution keeps being admitted whatever its extras would need.
    (plugin / "plugin.yaml").write_text('name: plugin\npython_dependencies: ["nix-transport>=1"]\n', encoding="utf-8")
    assert package.missing((), [plugin]) == []


def test_a_requested_extra_is_checked_for_every_plugin_declaring_it(tmp_path, monkeypatch):
    """``uv sync --extra web`` installs each member's own ``web`` extra too; groups it never installs."""
    from pm import nix_admission

    site = tmp_path / "site"
    _distribution(site, "hermes-agent", "1.2.3", ["Provides-Extra: web", "Requires-Dist: present-dist>=1; extra == 'web'"])
    _distribution(site, "present-dist", "1.5")
    package = nix_admission.NixPackage((str(site),))
    plugin = _project_plugin(tmp_path, "webby", f'dependencies = []\n[project.optional-dependencies]\nweb = ["{ABSENT}"]\n'
                             f'[dependency-groups]\ndev = ["{ABSENT}"]\n[tool.uv]\ndefault-groups = ["dev"]\n')
    assert package.missing((), [plugin]) == []
    assert package.missing(["web"], [plugin]) == [f"{ABSENT} (plugin 'webby')"]


def test_an_enabled_member_is_judged_only_on_what_requested_extras_add(tmp_path, monkeypatch):
    from pm import nix_admission

    site = tmp_path / "site"
    _distribution(site, "hermes-agent", "1.2.3", ["Provides-Extra: web", "Requires-Dist: present-dist>=1; extra == 'web'"])
    _distribution(site, "present-dist", "1.5")
    package = nix_admission.NixPackage((str(site),))
    plugin = _project_plugin(tmp_path, "webby", f'dependencies = ["{ABSENT}"]\n'
                             '[project.optional-dependencies]\nweb = ["web-absent-dist>=1"]\n')
    assert package.missing((), [plugin]) == [f"{ABSENT} (plugin 'webby')"]
    assert package.missing((), enabled=[plugin]) == []
    assert package.missing(["web"], enabled=[plugin]) == ["web-absent-dist>=1 (plugin 'webby')"]


def test_a_member_that_excludes_the_running_python_is_reported(tmp_path, monkeypatch):
    from pm import nix_admission

    package = nix_admission.NixPackage((str(tmp_path),))
    plugin = tmp_path / "strict"
    plugin.mkdir()
    (plugin / "plugin.yaml").write_text("name: strict\n", encoding="utf-8")
    (plugin / "pyproject.toml").write_text(
        '[project]\nname = "strict"\nversion = "1"\nrequires-python = ">=3.99"\ndependencies = ["packaging"]\n', encoding="utf-8")
    assert any("plugin 'strict' requires Python >=3.99" in entry for entry in package.missing((), [plugin]))


def test_only_the_executing_nix_tree_is_a_nix_package(tmp_path, monkeypatch):
    """The package's stamp answers for the executing tree, never for a checkout it was asked to sync."""
    from pm import nix_admission

    share = tmp_path / "share"
    share.mkdir()
    (share / "install-stamp.json").write_text(json.dumps({"distribution": "nix", "pythonPath": ["/site"]}),
                                              encoding="utf-8")
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(share))
    assert nix_admission.nix_package() == nix_admission.NixPackage(("/site",))
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: checkout)  # what a PM worker does (pm/worker.py)
    assert nix_admission.nix_package() is None
    (checkout / "install-stamp.json").write_text(json.dumps({"distribution": "docker"}), encoding="utf-8")
    assert nix_admission.nix_package() is None


def test_an_extra_gated_to_other_platforms_is_refused_rather_than_reported_present(tmp_path, monkeypatch):
    """``matrix`` on macOS: every requirement's marker excludes this platform, unlike an empty alias."""
    from pm import nix_admission

    site = tmp_path / "site"
    _distribution(site, "hermes-agent", "1.2.3", [
        "Provides-Extra: gated", "Provides-Extra: alias", "Provides-Extra: mixed",
        "Requires-Dist: other-os-dist>=1; sys_platform == 'no-such-os' and extra == 'gated'",
        "Requires-Dist: other-os-dist>=1; sys_platform == 'no-such-os' and extra == 'mixed'",
        "Requires-Dist: present-dist>=1; extra == 'mixed'",
    ])
    _distribution(site, "present-dist", "1.5")
    package = nix_admission.NixPackage((str(site),))
    assert package.missing(["gated"]) == ["extra 'gated' (not supported on this platform)"]
    assert package.missing(["alias"]) == []
    assert package.missing(["mixed"]) == []
