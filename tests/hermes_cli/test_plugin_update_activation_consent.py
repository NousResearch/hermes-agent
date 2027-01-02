"""An update that turns an installed-but-inactive plugin on asks first, even with no dependencies.

A flat ``$HERMES_HOME/plugins/<name>/`` that declares ``kind: model-provider`` loads without a
``plugins.enabled`` entry, so a new version adding that kind activates a plugin the user never
enabled. Like the dependency question an update already asks for such a plugin, the activation is
asked in a terminal and refused when nobody can answer (dashboard, Desktop, gateway auto-apply).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.pm.test_plugin_survival_contract import admission_env


def _commit(repo: Path, message: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "fixture", "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
           "GIT_COMMITTER_NAME": "fixture", "GIT_COMMITTER_EMAIL": "fixture@example.invalid"}
    subprocess.run(["git", "add", "--all"], cwd=repo, env=env, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", message], cwd=repo, env=env, check=True, capture_output=True)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _write_version(tree: Path, version: str, kind: str | None, marker: Path, name: str | None = "quiet") -> None:
    tree.mkdir(parents=True, exist_ok=True)
    kind_line = f"kind: {kind}\n" if kind else ""
    name_line = f"name: {name}\n" if name else ""
    (tree / "plugin.yaml").write_text(f"{name_line}version: {version}\n{kind_line}", encoding="utf-8")
    (tree / "__init__.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('loaded')\n"
        "def register(ctx):\n    pass\n", encoding="utf-8")


@pytest.fixture
def world(monkeypatch, request):
    """``quiet`` v1 installed without enabling it, from a local Git origin. ``request.param`` is
    ``<layout>`` or ``<layout>:<v1 kind>``: a plain clone (``git pull`` update) or a ``#subdir``
    install (re-clone update)."""
    from hermes_cli import plugin_catalog, plugins_cmd

    root, home = request.getfixturevalue(admission_env.__name__)
    origin = root / "plugin-origin"
    origin.mkdir()
    subprocess.run(["git", "init", "-qb", "main"], cwd=origin, check=True, capture_output=True)
    layout, _, first_kind = request.param.partition(":")
    subdir = layout == "subdir"
    tree = origin / "pkg" if subdir else origin
    marker = root / "plugin-module-ran"
    _write_version(tree, "1", first_kind or None, marker)
    _commit(origin, "v1")
    monkeypatch.setattr(plugin_catalog, "fetch_live_catalog", lambda **kwargs: None)
    monkeypatch.setattr(plugin_catalog, "load_removed_list", lambda catalog_dir=None: [])
    monkeypatch.setattr(plugins_cmd, "_scan_on_install_enabled", lambda: False)
    source = origin.as_uri() + ("#pkg" if subdir else "")
    target, _, _ = plugins_cmd._install_plugin_core(source, force=False)
    assert plugins_cmd._default_on(target, "user") is bool(first_kind)
    marker.unlink(missing_ok=True)
    return SimpleNamespace(home=home, origin=origin, tree=tree, target=target, marker=marker)


def _push_version(world, version: str, kind: str | None, name: str | None = "quiet") -> None:
    _write_version(world.tree, version, kind, world.marker, name)
    _commit(world.origin, version)


def _version(target: Path) -> str:
    return next(line.split(":", 1)[1].strip() for line in (target / "plugin.yaml").read_text().splitlines()
                if line.startswith("version:"))


def _terminal(monkeypatch, answer: str) -> list[str]:
    """A terminal that answers every question with *answer*; returns what was written to it."""
    written: list[str] = []
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True, readline=lambda: answer + "\n"))
    monkeypatch.setattr("sys.stdout", SimpleNamespace(isatty=lambda: True, write=written.append, flush=lambda: None))
    return written


def test_dependency_refresh_checks_each_selection_once(tmp_path, monkeypatch):
    """A dependency-free update still needs activation consent, without rescanning every profile."""
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_transaction import _refresh_declared_dependencies
    from pm import workspace

    home = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    target, staged = home / "plugins" / "quiet", tmp_path / "stage" / "quiet"
    _write_version(target, "1", None, tmp_path / "marker")
    _write_version(staged, "2", "model-provider", tmp_path / "marker")
    scans = []
    select = workspace.enabled_plugin_dirs

    def counted(**kwargs):
        scans.append((kwargs["staged"], kwargs["installing"]))
        return select(**kwargs)

    monkeypatch.setattr(workspace, "enabled_plugin_dirs", counted)
    with pytest.raises(plugins_cmd.PluginOperationError, match="turns the plugin on"):
        _refresh_declared_dependencies(target, staged, {"name": "quiet"}, interactive=False)
    assert scans == [(staged, target), (target, target)]


@pytest.mark.parametrize("world", ["clone", "subdir"], indirect=True)
def test_unattended_update_that_turns_a_plugin_on_is_refused(world):
    """The dashboard/Desktop update has nobody to ask: the update is refused and the old,
    inactive version stays in place without its module ever running."""
    from hermes_cli import plugins_cmd

    _push_version(world, "2", "model-provider")

    result = plugins_cmd.dashboard_update_user_plugin("quiet")

    assert result["ok"] is False, result
    assert _version(world.target) == "1"
    assert not plugins_cmd._default_on(world.target, "user")
    assert not world.marker.exists()


@pytest.mark.parametrize("world", ["clone"], indirect=True)
@pytest.mark.parametrize("filename", ["plugin.yaml", "plugin.yml", "plugin.json", "Plugin.YAML"])
@pytest.mark.parametrize("via", ["update", "install"])
def test_a_manifest_shipped_as_an_example_never_becomes_the_plugins_manifest(world, filename, via):
    """Install and update answer their questions from the manifest the repo ships, so an example copied
    into place afterwards must not become one; other examples are still copied."""
    from hermes_cli import plugins_cmd

    (world.tree / "plugin.yaml").unlink()
    (world.tree / f"{filename}.example").write_text("name: quiet\nkind: model-provider\n", encoding="utf-8")
    (world.tree / "config.yaml.example").write_text("endpoint: default\n", encoding="utf-8")
    _commit(world.origin, "2")

    target = world.target
    if via == "update":
        result = plugins_cmd.dashboard_update_user_plugin("quiet")
        assert result["ok"] is True, result
    else:
        target, _, _ = plugins_cmd._install_plugin_core(world.origin.as_uri(), force=False)
        assert target != world.target

    assert (target / "config.yaml").read_text(encoding="utf-8") == "endpoint: default\n"
    assert not (target / filename).exists()
    assert not plugins_cmd._default_on(target, "user")


@pytest.mark.parametrize("world", ["clone"], indirect=True)
def test_an_example_manifest_does_not_turn_a_subdirectory_install_on(world):
    """A ``#subdir`` update asks about activation before examples are copied, so the copy must not turn
    the plugin on."""
    from hermes_cli import plugins_cmd

    tree = world.origin / "pkg"
    _write_version(tree, "1", None, world.marker, "pkg")
    _commit(world.origin, "pkg v1")
    target, _, _ = plugins_cmd._install_plugin_core(world.origin.as_uri() + "#pkg", force=False)
    assert not plugins_cmd._default_on(target, "user")
    (tree / "plugin.yaml").unlink()
    (tree / "plugin.yaml.example").write_text("name: pkg\nkind: model-provider\n", encoding="utf-8")
    _commit(world.origin, "pkg v2")

    plugins_cmd.dashboard_update_user_plugin("pkg")

    assert not plugins_cmd._default_on(target, "user")


@pytest.mark.parametrize("world", ["clone", "subdir"], indirect=True)
@pytest.mark.parametrize("answer, published", [("n", False), ("y", True)])
def test_terminal_update_that_turns_a_plugin_on_asks(world, monkeypatch, answer, published):
    """``hermes plugins update <name>`` asks before the new version turns the plugin on; no keeps
    the installed version, yes publishes it."""
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_cmd_update import update_one

    _push_version(world, "2", "model-provider")
    written = _terminal(monkeypatch, answer)

    if published:
        assert update_one("quiet", world.target, plugins_cmd._console(), interactive=True)
    else:
        with pytest.raises(plugins_cmd.PluginOperationError, match="declined"):
            update_one("quiet", world.target, plugins_cmd._console(), interactive=True)

    assert any("[y/N]" in text for text in written), written
    assert (_version(world.target) == "2") is published
    assert plugins_cmd._default_on(world.target, "user") is published


@pytest.mark.parametrize("world", ["clone", "subdir"], indirect=True)
def test_unattended_update_never_asks_even_when_a_terminal_is_attached(world, monkeypatch):
    """The dashboard/Desktop update runs in a server that may have been started from a terminal: it
    must refuse, not wait on (or take an answer from) that terminal."""
    from hermes_cli import plugins_cmd

    _push_version(world, "2", "model-provider")
    written = _terminal(monkeypatch, "y")

    result = plugins_cmd.dashboard_update_user_plugin("quiet")

    assert result["ok"] is False, result
    assert not any("[y/N]" in text for text in written), written
    assert _version(world.target) == "1"


@pytest.mark.parametrize("world", ["subdir"], indirect=True)
def test_unattended_activation_with_python_deps_never_reads_terminal(world, monkeypatch):
    from hermes_cli import plugins_cmd

    _write_version(world.tree, "2", "model-provider", world.marker)
    with (world.tree / "plugin.yaml").open("a", encoding="utf-8") as manifest:
        manifest.write("python_dependencies: [kind-switch-dep==1]\n")
    _commit(world.origin, "v2")
    written = _terminal(monkeypatch, "n")

    result = plugins_cmd.dashboard_update_user_plugin("quiet")

    assert result["ok"] is False, result
    assert not any("[y/N]" in text for text in written), written
    assert _version(world.target) == "1"


@pytest.mark.parametrize("world", ["subdir"], indirect=True)
def test_interactive_reclone_asks_only_for_dependency_preparation(world, monkeypatch):
    from hermes_cli.plugins_cmd_update import cmd_update

    _write_version(world.tree, "2", "model-provider", world.marker)
    with (world.tree / "plugin.yaml").open("a", encoding="utf-8") as manifest:
        manifest.write("python_dependencies: [kind-switch-dep==1]\n")
    _commit(world.origin, "v2")
    written = _terminal(monkeypatch, "n")

    with pytest.raises(SystemExit) as exc:
        cmd_update("quiet")
    assert exc.value.code == 1
    output = "".join(written)
    assert output.count("[y/N]") == 1 and "Prepare these" in output
    assert _version(world.target) == "1"


@pytest.mark.parametrize("world", ["subdir"], indirect=True)
@pytest.mark.parametrize("surface", ["cli", "dashboard"])
def test_reclone_reports_invalid_python_dependencies(world, surface, capsys):
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_cmd_update import cmd_update

    _write_version(world.tree, "2", "model-provider", world.marker)
    with (world.tree / "plugin.yaml").open("a", encoding="utf-8") as manifest:
        manifest.write("python_dependencies: requests\n")
    _commit(world.origin, "v2")

    if surface == "cli":
        with pytest.raises(SystemExit) as exc:
            cmd_update("quiet")
        assert exc.value.code == 1
        output = capsys.readouterr()
        error = output.out + output.err
    else:
        result = plugins_cmd.dashboard_update_user_plugin("quiet")
        assert result["ok"] is False, result
        error = result["error"]
    assert "python_dependencies" in error
    assert _version(world.target) == "1"


@pytest.mark.parametrize("world", ["clone", "subdir"], indirect=True)
def test_named_update_without_a_terminal_is_refused(world):
    """``hermes plugins update <name>`` with no terminal (piped, cron) refuses rather than reading an
    answer from redirected input."""
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_cmd_update import update_one

    _push_version(world, "2", "model-provider")

    with pytest.raises(plugins_cmd.PluginOperationError, match="in a terminal"):
        update_one("quiet", world.target, plugins_cmd._console(), interactive=True)

    assert _version(world.target) == "1"


@pytest.mark.parametrize("world", ["subdir"], indirect=True)
@pytest.mark.parametrize(("new_name", "kind", "plugins"), [
    ("renamed", "model-provider", {"disabled": []}),
    ("renamed", "model-provider", {"disabled": ["quiet"]}),
    (None, "model-provider", {"disabled": ["quiet"]}),
    ("renamed", None, {"enabled": ["renamed"]}),
])
def test_reclone_that_changes_the_installed_name_is_refused(world, new_name, kind, plugins):
    """A re-cloned version that would publish into another folder (manifest name changed or dropped)
    is refused like a git pull that renames: the user reinstalls it explicitly."""
    import hermes_yaml as yaml
    from hermes_cli import plugins_cmd

    config = world.home / "config.yaml"
    settings = yaml.safe_load(config.read_text(encoding="utf-8")) if config.exists() else {}
    settings = settings or {}
    settings.setdefault("plugins", {}).update(plugins)
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    _push_version(world, "2", kind, name=new_name)

    result = plugins_cmd.dashboard_update_user_plugin("quiet")

    assert result["ok"] is False, result
    assert "changed its installed name" in str(result), result
    assert sorted(p.name for p in world.target.parent.iterdir() if p.is_dir()) == ["quiet"]
    assert _version(world.target) == "1"
    assert not world.marker.exists()


@pytest.mark.parametrize("world", ["clone", "subdir"], indirect=True)
def test_unattended_update_that_keeps_a_plugin_inactive_still_applies(world):
    """No activation change, no question: an inactive plugin's ordinary update publishes unattended."""
    from hermes_cli import plugins_cmd

    _push_version(world, "2", None)

    result = plugins_cmd.dashboard_update_user_plugin("quiet")

    assert result["ok"] is True, result
    assert _version(world.target) == "2"
    assert not world.marker.exists()


@pytest.mark.parametrize("world", ["clone:model-provider", "subdir:model-provider"], indirect=True)
def test_unattended_update_of_an_already_active_provider_still_applies(world):
    """A provider plugin that is already on stays on: its update asks nothing new and publishes unattended."""
    from hermes_cli import plugins_cmd

    _push_version(world, "2", "model-provider")

    result = plugins_cmd.dashboard_update_user_plugin("quiet")

    assert result["ok"] is True, result
    assert _version(world.target) == "2"
