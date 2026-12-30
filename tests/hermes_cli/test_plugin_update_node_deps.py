"""npm runs in a plugin update only for a plugin that is active before and after it, and only once every
question is settled. Packages an update leaves are offered by ``hermes plugins enable`` in a terminal.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from tests.hermes_cli import test_plugin_update_review as _review
from tests.pm import test_plugin_survival_contract as _survival

admission_env = _survival.admission_env  # requested by the plugin fixture
plugin = _review.plugin
NAME, ALL_LAYOUTS = _review.NAME, _review.ALL_LAYOUTS
SUBDIR = pytest.mark.parametrize("plugin", ["subdir"], indirect=True)
PENDING = "node_deps_pending"


@pytest.fixture
def npm(monkeypatch):
    """Every npm run, as the directory it ran in; ``npm.reason`` makes it fail."""
    from pm import workspace

    class Runs(list):
        reason = None

    runs = Runs()

    def install(plugin_dir, *, explicit=False):
        assert explicit is True
        runs.append(plugin_dir)
        if runs.reason is None:
            (plugin_dir / "node_modules").mkdir(exist_ok=True)
            (plugin_dir / "node_modules" / "fresh").write_text("new", encoding="utf-8")
        return runs.reason

    monkeypatch.setattr(workspace, "install_node_sidecar", install)
    return runs


def _package(version: int) -> dict[str, str]:
    return {"package.json": f'{{"name": "transactional", "version": "{version}.0.0"}}'}


def _record() -> dict:
    from hermes_cli import plugins_cmd

    return plugins_cmd._read_install_metadata()[NAME]


def _dashboard() -> bool:
    result = _review._update()
    assert result.get("ok") is True, result
    return True


def _unattended() -> bool:
    from hermes_cli.plugins_auto_update import apply_unattended

    return apply_unattended(NAME)


def _terminal() -> bool:
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_cmd_update import update_one

    return update_one(NAME, plugins_cmd._plugins_dir() / NAME, plugins_cmd._console(), interactive=True)


ROUTES = pytest.mark.parametrize("update", [_dashboard, _unattended])


def _answers(monkeypatch, *, node: str = "n", other: str = "n") -> list[str]:
    """A terminal that answers the Node question with *node* and every other one with *other*."""
    from hermes_cli import plugins_cmd

    prompts: list[str] = []

    def answer(prompt: str = "") -> str:
        prompts.append(prompt)
        return node if "node_modules" in prompt else other

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", answer)
    monkeypatch.setattr(plugins_cmd, "_ask_yes", lambda prompt, reader=None: answer(prompt) == "y")
    return prompts


def _with_node(plugin, *, enabled: bool, libraries=()) -> None:
    """The installed plugin has a package.json and the node_modules the user once accepted."""
    from hermes_cli import plugins_cmd

    plugin.publish("1.1.0", libraries=libraries, files=_package(1))
    _dashboard()
    (plugin.target / "node_modules").mkdir()
    (plugin.target / "node_modules" / "old").write_text("old", encoding="utf-8")
    plugins_cmd._set_plugin_enabled(NAME, enable=enabled)


def _left_for_enable(plugin) -> None:
    _with_node(plugin, enabled=False)
    plugin.publish("2.0.0", libraries=(), files=_package(2))
    _dashboard()


@ALL_LAYOUTS
@ROUTES
@pytest.mark.parametrize("committed", [False, True], ids=["installed-packages", "bundled-packages"])
def test_enable_offers_node_packages_after_an_update(plugin, npm, update, committed):
    if committed:
        (plugin.repo / "node_modules").mkdir()
        (plugin.repo / "node_modules" / "shipped").write_text("shipped", encoding="utf-8")
        subprocess.run(["git", "add", "-f", "node_modules"], cwd=plugin.repo, check=True, capture_output=True)
        plugin.publish("1.1.0", libraries=(), files=_package(1))
        _dashboard()
        assert (plugin.target / "node_modules" / "shipped").is_file()
    else:
        _with_node(plugin, enabled=False)
    released = plugin.publish("2.0.0", libraries=(), files=_package(2))

    assert update() is True

    assert npm == []
    assert plugin.state()[0] == released
    assert (plugin.target / "package.json").read_text(encoding="utf-8") == _package(2)["package.json"]
    assert _record()[PENDING] is True
    # A later update that does not touch package.json keeps the note; one that drops the file ends it.
    plugin.publish("2.0.1", libraries=())
    assert update() is True
    assert _record()[PENDING] is True
    (plugin.repo / "package.json").unlink()
    plugin.publish("3.0.0", libraries=())
    assert update() is True
    assert PENDING not in _record() and npm == []


@SUBDIR
@pytest.mark.parametrize("update", [_dashboard, _unattended, _terminal])
def test_a_subdirectory_update_keeps_an_active_plugins_node_packages(plugin, npm, monkeypatch, update):
    _with_node(plugin, enabled=True)
    prompts = _answers(monkeypatch) if update is _terminal else []
    plugin.publish("2.0.0", libraries=(), files=_package(2))

    assert update() is True

    assert len(npm) == 1 and npm[0] != plugin.target
    assert (plugin.target / "node_modules" / "fresh").is_file()
    assert PENDING not in _record() and prompts == []


@SUBDIR
def test_a_failed_npm_run_leaves_a_subdirectory_plugin_as_it_was(plugin, npm):
    _with_node(plugin, enabled=True)
    before = plugin.state()
    plugin.publish("2.0.0", libraries=(), files=_package(2))
    npm.reason = "npm ci exited 1"

    result = _review._update()

    assert "npm ci exited 1" in result["rpc_error"]
    assert plugin.state() == before and (plugin.target / "node_modules" / "old").is_file()


@SUBDIR
def test_a_subdirectory_review_is_answered_before_npm_runs(plugin, npm):
    _with_node(plugin, enabled=True, libraries=("shared-library",))
    before = plugin.state()
    plugin.publish("2.0.0", libraries=("shared-library", "second-library"), files=_package(2))

    answer = _review._update()

    assert answer["consent_required"] is True and npm == [] and plugin.state() == before
    assert _review._update(update_approval=_review._approval(answer))["ok"] is True
    assert len(npm) == 1 and (plugin.target / "node_modules" / "fresh").is_file()


@SUBDIR
def test_a_terminal_still_offers_node_packages_a_subdirectory_plugin_never_had(plugin, npm, monkeypatch):
    plugin.publish("1.1.0", libraries=())
    _dashboard()
    plugin.enable()
    plugin.publish("2.0.0", libraries=(), files=_package(1))
    prompts = _answers(monkeypatch, node="y")

    assert _terminal() is True

    assert len(prompts) == 1 and len(npm) == 1
    assert (plugin.target / "node_modules" / "fresh").is_file()


@ALL_LAYOUTS
@pytest.mark.parametrize("update", [_unattended, _terminal])
def test_questions_come_before_node_packages_when_python_packages_are_refused(plugin, npm, monkeypatch, update):
    from hermes_cli import plugins_cmd

    _with_node(plugin, enabled=True, libraries=("shared-library",))
    before = plugin.state()
    if update is _terminal:
        _answers(monkeypatch, node="y", other="n")
    plugin.publish("2.0.0", libraries=("shared-library", "second-library"), files=_package(2))

    with pytest.raises(plugins_cmd.PluginOperationError, match="declined|in a terminal|skipped"):
        update()

    assert npm == [] and plugin.state() == before


@ALL_LAYOUTS
@pytest.mark.parametrize("update", [_unattended, _terminal])
def test_questions_come_before_node_packages_when_activation_is_refused(plugin, npm, monkeypatch, update):
    from hermes_cli import plugins_cmd

    plugin.publish("1.1.0", libraries=(), files=_package(1))
    _dashboard()
    (plugin.target / "node_modules").mkdir()
    before = plugin.state()
    if update is _terminal:
        _answers(monkeypatch, node="y", other="n")
    plugin.publish("2.0.0", libraries=(), files=_package(2), extra="kind: model-provider\n")

    with pytest.raises(plugins_cmd.PluginOperationError, match="Update declined|in a terminal"):
        update()

    assert npm == [] and plugin.state() == before


@ALL_LAYOUTS
def test_an_update_that_turns_the_plugin_on_leaves_its_node_packages_to_enable(plugin, npm, monkeypatch):
    plugin.publish("1.1.0", libraries=(), files=_package(1))
    _dashboard()
    (plugin.target / "node_modules").mkdir()
    released = plugin.publish("2.0.0", libraries=(), files=_package(2), extra="kind: model-provider\n")
    _answers(monkeypatch, node="y", other="y")

    assert _terminal() is True

    assert npm == [] and plugin.state()[0] == released
    assert _record()[PENDING] is True


@ALL_LAYOUTS
@pytest.mark.parametrize("update", [_dashboard, _unattended, _terminal])
def test_updates_keep_the_offer_for_enable(plugin, npm, monkeypatch, update):
    _left_for_enable(plugin)
    plugin.enable()
    prompts = _answers(monkeypatch, node="y", other="y") if update is _terminal else []

    for version, files in (("2.0.1", {}), ("3.0.0", _package(3))):  # package.json as it is, then changed
        released = plugin.publish(version, libraries=(), files=files)
        assert update() is True
        assert plugin.state()[0] == released
        assert npm == [] and prompts == [] and _record()[PENDING] is True

    (plugin.repo / "package.json").unlink()
    plugin.publish("4.0.0", libraries=())
    assert update() is True
    assert npm == [] and PENDING not in _record()
