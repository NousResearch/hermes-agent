"""npm runs in a plugin update only for a plugin that is active before and after it, and only once every
question is settled. Packages an update leaves are offered by ``hermes plugins enable`` in a terminal, every
surface that ends up with such a plugin on says so, and the packages already on disk stay.
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from pm.workspace import install_node_sidecar as _install_node_sidecar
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
        desktop_entry = False  # npm builds the plugin's plugin.js

    runs = Runs()

    def install(plugin_dir, *, explicit=False):
        assert explicit is True
        runs.append(plugin_dir)
        if runs.reason is None:
            (plugin_dir / "node_modules").mkdir(exist_ok=True)
            (plugin_dir / "node_modules" / "fresh").write_text("new", encoding="utf-8")
            if runs.desktop_entry:
                (plugin_dir / "plugin.js").write_text("export default {}", encoding="utf-8")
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


def _printed(capsys) -> str:
    """What the console showed, without styling or line wrapping."""
    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out).split())


def _answered_at_install() -> None:
    """The Node question of the installed package.json got its answer when the plugin was installed."""
    from hermes_cli import plugins_cmd
    from hermes_cli.plugins_transaction import record_node_deps

    plugins_cmd._update_install_record(NAME, lambda record: record_node_deps(record, pending=False))


def _with_node(plugin, *, enabled: bool, libraries=()) -> None:
    """The installed plugin has a package.json and the node_modules the user once accepted."""
    from hermes_cli import plugins_cmd

    plugin.publish("1.1.0", libraries=libraries, files=_package(1))
    _dashboard()
    _answered_at_install()
    (plugin.target / "node_modules").mkdir()
    (plugin.target / "node_modules" / "old").write_text("old", encoding="utf-8")
    plugins_cmd._set_plugin_enabled(NAME, enable=enabled)


def _left_for_enable(plugin) -> None:
    _with_node(plugin, enabled=False)
    plugin.publish("2.0.0", libraries=(), files=_package(2))
    _dashboard()


def _enable() -> None:
    from hermes_cli import plugins_cmd

    plugins_cmd.cmd_enable(NAME)


def _enabled() -> bool:
    from hermes_cli import plugins_cmd

    return NAME in plugins_cmd._get_enabled_set()


def _enable_answering(monkeypatch, node: str) -> list[str]:
    prompts = _answers(monkeypatch, node=node)
    _enable()
    return prompts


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


@pytest.mark.parametrize("plugin", ["pull"], indirect=True)
@pytest.mark.parametrize("answer, reason", [("y", None), ("n", None), ("y", "npm ci exited 1: [/broken]")],
                         ids=["yes", "no", "npm-fails"])
def test_enable_in_a_terminal_offers_what_an_update_left(plugin, npm, monkeypatch, capsys, answer, reason):
    _left_for_enable(plugin)
    prompts = _answers(monkeypatch, node=answer)
    npm.reason = reason
    installed = answer == "y" and reason is None

    _enable()

    output = _printed(capsys)
    assert _enabled() and len(prompts) == 1
    assert npm == ([plugin.target] if answer == "y" else [])
    assert _record().get(PENDING) is (None if installed else True)
    assert (f"hermes plugins enable {NAME}" in output) is not installed
    assert reason is None or reason in output

    # Running it again on the enabled plugin asks again, until the packages are there.
    npm.reason = None
    _answers(monkeypatch, node="y")
    _enable()
    assert PENDING not in _record() and (plugin.target / "node_modules" / "fresh").is_file()
    prompts = _answers(monkeypatch, node="y")
    _enable()
    assert prompts == []


@pytest.mark.parametrize("plugin", ["pull"], indirect=True)
def test_enable_does_not_ask_about_packages_no_update_left(plugin, npm, monkeypatch):
    _with_node(plugin, enabled=False)
    prompts = _answers(monkeypatch, node="y")

    _enable()

    assert _enabled() and prompts == [] and npm == []


@pytest.mark.parametrize("plugin", ["pull"], indirect=True)
def test_enable_without_a_terminal_names_the_command(plugin, npm, monkeypatch, capsys):
    from tui_gateway import server

    _left_for_enable(plugin)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr("builtins.input", lambda prompt="": pytest.fail(f"asked without a terminal: {prompt}"))

    toggled = server.handle_request({"id": "1", "method": "plugins.manage",
                                     "params": {"action": "toggle", "key": NAME, "enable": True}})["result"]

    assert toggled["ok"] is True and _enabled()
    assert len(toggled["warnings"]) == 1 and f"`hermes plugins enable {NAME}` in a terminal" in toggled["warnings"][0]
    capsys.readouterr()
    _enable()
    assert f"hermes plugins enable {NAME}" in _printed(capsys)
    assert npm == [] and _record()[PENDING] is True


@pytest.mark.parametrize("plugin", ["pull"], indirect=True)
def test_enable_goes_on_while_another_updater_owns_the_plugin(plugin, npm, monkeypatch, capsys):
    from contextlib import contextmanager

    from hermes_cli import plugins_auto_update, plugins_cmd

    @contextmanager
    def busy(target):
        raise plugins_cmd.PluginOperationError(f"Plugin '{target.name}' is already being updated")
        yield

    _left_for_enable(plugin)
    _answers(monkeypatch, node="y")
    monkeypatch.setattr(plugins_auto_update, "plugin_update_lock", busy)

    _enable()

    assert _enabled() and npm == [] and _record()[PENDING] is True
    assert "already being updated" in _printed(capsys)


@ALL_LAYOUTS
@pytest.mark.parametrize("terminal", [True, False], ids=["answered-no", "nobody-asked"])
def test_an_unattended_update_keeps_the_offer_until_a_yes(plugin, npm, monkeypatch, terminal):
    _left_for_enable(plugin)
    if terminal:
        assert len(_enable_answering(monkeypatch, "n")) == 1
    else:
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        _enable()
    assert _enabled() and npm == []
    released = plugin.publish("3.0.0", libraries=(), files=_package(3))

    assert _unattended() is True

    assert npm == [] and _record()[PENDING] is True
    assert plugin.state()[0] == released
    assert (plugin.target / "package.json").read_text(encoding="utf-8") == _package(3)["package.json"]


@ALL_LAYOUTS
@ROUTES
def test_updates_rebuild_as_usual_after_a_yes_at_enable(plugin, npm, monkeypatch, update):
    _left_for_enable(plugin)
    _enable_answering(monkeypatch, "y")
    assert npm == [plugin.target] and PENDING not in _record()
    npm.clear()
    plugin.publish("3.0.0", libraries=(), files=_package(3))

    assert update() is True

    assert len(npm) == 1 and npm[0] != plugin.target
    assert (plugin.target / "node_modules" / "fresh").is_file() and PENDING not in _record()


WARNING = f"Run `hermes plugins enable {NAME}` in a terminal"
ALL_ROUTES = pytest.mark.parametrize("update", [_dashboard, _unattended, _terminal])
CLONED_LAYOUTS = pytest.mark.parametrize("plugin", ["catalog", "subdir"], indirect=True)


def _active_with_packages_left(plugin) -> None:
    _left_for_enable(plugin)
    plugin.enable()


@ALL_LAYOUTS
@ROUTES
@pytest.mark.parametrize("enabled", [True, False], ids=["active", "inactive"])
def test_the_first_node_packages_of_a_plugin_are_offered_at_enable(plugin, npm, monkeypatch, update, enabled):
    from hermes_cli import plugins_cmd

    plugins_cmd._set_plugin_enabled(NAME, enable=enabled)
    plugin.publish("1.1.0", libraries=())
    assert update() is True
    assert PENDING not in _record(), "no package.json, nothing to offer"
    released = plugin.publish("2.0.0", libraries=(), files=_package(1))

    assert update() is True

    assert npm == [] and plugin.state()[0] == released
    assert _record().get(PENDING) is True
    assert len(_enable_answering(monkeypatch, "y")) == 1
    assert npm == [plugin.target] and PENDING not in _record()


@ALL_LAYOUTS
@ROUTES
def test_node_packages_declined_at_install_are_not_offered_again(plugin, npm, update):
    plugin.publish("1.1.0", libraries=(), files=_package(1))
    _dashboard()
    _answered_at_install()
    plugin.enable()
    plugin.publish("2.0.0", libraries=(), files=_package(2))

    assert update() is True

    assert npm == [] and PENDING not in _record()


@SUBDIR
def test_a_subdirectory_offer_answered_no_waits_for_enable(plugin, npm, monkeypatch, capsys):
    plugin.publish("1.1.0", libraries=())
    _dashboard()
    plugin.enable()
    plugin.publish("2.0.0", libraries=(), files=_package(1))
    _answers(monkeypatch, node="n")

    assert _terminal() is True

    assert npm == [] and _record().get(PENDING) is True
    assert f"Skipped Node deps — run `hermes plugins enable {NAME}` again" in _printed(capsys)


@CLONED_LAYOUTS
@ALL_ROUTES
@pytest.mark.parametrize("enabled", [True, False], ids=["active-pending", "inactive"])
def test_an_update_without_npm_keeps_the_installed_node_packages(plugin, npm, monkeypatch, update, enabled):
    if enabled:
        _active_with_packages_left(plugin)
        (plugin.target / "node_modules").mkdir(exist_ok=True)
        (plugin.target / "node_modules" / "old").write_text("old", encoding="utf-8")
    else:
        _with_node(plugin, enabled=False)
    (plugin.target / "node_modules" / ".bin").mkdir()
    (plugin.target / "node_modules" / ".bin" / "tool").symlink_to("../old")
    if update is _terminal:
        _answers(monkeypatch)
    released = plugin.publish("3.0.0", libraries=(), files=_package(3))

    assert update() is True

    assert npm == [] and plugin.state()[0] == released and _record()[PENDING] is True
    link = plugin.target / "node_modules" / ".bin" / "tool"
    assert link.is_symlink() and link.readlink().as_posix() == "../old"
    assert link.read_text(encoding="utf-8") == "old"


@ALL_LAYOUTS
def test_a_linked_node_modules_stays_a_link_until_a_yes_at_enable(plugin, npm, monkeypatch, tmp_path):
    import shutil

    import pm
    from pm import workspace

    _with_node(plugin, enabled=False)
    shared = tmp_path / "shared-modules"
    (plugin.target / "node_modules").rename(shared)
    (plugin.target / "node_modules").symlink_to(shared, target_is_directory=True)
    plugin.publish("2.0.0", libraries=(), files=_package(2))

    _dashboard()

    assert (plugin.target / "node_modules").is_symlink() and (plugin.target / "node_modules" / "old").is_file()
    acquire = pm.ensure

    class Npm:
        env = {}

        def run(self, argv, *, cwd, **_kwargs):
            """Empty node_modules in place, as `npm ci` does, then build a new one."""
            modules = Path(cwd) / "node_modules"
            for entry in modules.iterdir() if modules.is_dir() else ():
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
            modules.mkdir(exist_ok=True)
            (modules / "fresh").write_text("new", encoding="utf-8")
            return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(workspace, "install_node_sidecar", _install_node_sidecar)
    monkeypatch.setattr(pm, "ensure", lambda name, **kwargs: Npm() if name == "npm" else acquire(name, **kwargs))
    monkeypatch.setattr(pm, "npm_command", lambda env=None, **_kwargs: ("npm", env))

    assert len(_enable_answering(monkeypatch, "y")) == 1

    assert [(path.name, path.read_text(encoding="utf-8")) for path in shared.iterdir()] == [("old", "old")]
    assert not (plugin.target / "node_modules").is_symlink()
    assert [path.name for path in (plugin.target / "node_modules").iterdir()] == ["fresh"]
    assert PENDING not in _record()


@CLONED_LAYOUTS
def test_node_packages_that_cannot_be_copied_leave_the_plugin_unchanged(plugin, npm, monkeypatch):
    from hermes_cli import plugins_transaction

    _with_node(plugin, enabled=False)
    before = plugin.state()
    plugin.publish("2.0.0", libraries=(), files=_package(2))
    copytree = plugins_transaction.shutil.copytree

    def full_disk(source, *args, **kwargs):
        if source.name == "node_modules":
            raise OSError("No space left on device")
        return copytree(source, *args, **kwargs)

    monkeypatch.setattr(plugins_transaction.shutil, "copytree", full_disk)

    result = _review._update()

    assert "could not be kept: No space left on device" in result.get("rpc_error", ""), result
    assert plugin.state() == before and (plugin.target / "node_modules" / "old").is_file()


@ALL_LAYOUTS
def test_an_update_from_a_client_says_what_waits(plugin, npm):
    _left_for_enable(plugin)
    plugin.publish("2.1.0", libraries=())
    assert not any(WARNING in line for line in _review._update()["warnings"]), "the plugin is off"
    plugin.enable()
    plugin.publish("3.0.0", libraries=())

    result = _review._update()

    assert result["ok"] is True
    assert [WARNING in line for line in result["warnings"]] == [True]


@ALL_LAYOUTS
def test_a_terminal_update_prints_what_waits(plugin, npm, monkeypatch, capsys):
    _active_with_packages_left(plugin)
    _answers(monkeypatch)
    plugin.publish("3.0.0", libraries=())
    capsys.readouterr()

    assert _terminal() is True

    assert _printed(capsys).count(WARNING) == 1


@ALL_LAYOUTS
@pytest.mark.parametrize("batch", [False, True], ids=["gateway", "update-all"])
def test_an_unattended_update_logs_what_waits(plugin, npm, monkeypatch, caplog, batch):
    _active_with_packages_left(plugin)
    plugin.publish("3.0.0", libraries=())
    caplog.clear()

    assert (_review._update_all(monkeypatch) == "updated") if batch else _unattended()

    assert [WARNING in record.getMessage() for record in caplog.records if "Node packages" in record.getMessage()] == [True]


@pytest.mark.parametrize("plugin", ["catalog"], indirect=True)
def test_enabling_from_the_catalog_card_says_what_waits(plugin, npm):
    from hermes_cli import plugins_cmd

    _left_for_enable(plugin)

    result = plugins_cmd.dashboard_install_plugin("", force=False, enable=True, catalog_name=NAME)

    assert result["ok"] is True and result["enabled"] is True, result
    assert npm == [] and [WARNING in line for line in result["warnings"] if "Node packages" in line] == [True]


@pytest.mark.parametrize("plugin", ["pull"], indirect=True)
@pytest.mark.parametrize("screen", ["text", "curses"])
def test_the_picker_says_what_waits_after_saving(plugin, npm, monkeypatch, capsys, screen):
    from unittest.mock import MagicMock

    from hermes_cli import curses_ui, plugins_cmd

    _left_for_enable(plugin)
    row = [entry[5] for entry in plugins_cmd._discover_all_plugins()].index(NAME)
    monkeypatch.setattr(plugins_cmd, "_provider_categories", list)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    if screen == "text":
        monkeypatch.setitem(sys.modules, "curses", None)
        answers = iter([str(row + 1), ""])
        monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    else:
        curses, window = MagicMock(), MagicMock()
        curses.has_colors.return_value = False
        curses.wrapper = lambda draw: draw(window)
        window.getmaxyx.return_value = (40, 120)
        keys = iter([ord("j")] * row + [ord(" "), 27])
        monkeypatch.setitem(sys.modules, "curses", curses)
        monkeypatch.setattr(curses_ui, "read_key", lambda _window: next(keys))
        monkeypatch.setattr(curses_ui, "flush_stdin", lambda: None)
        monkeypatch.setattr(curses_ui, "_addnstr", lambda *args: None)
    capsys.readouterr()

    plugins_cmd.cmd_toggle()

    assert _enabled() and npm == [] and _record()[PENDING] is True
    assert _printed(capsys).count(WARNING) == 1


def _reviewed_release(plugin, npm) -> tuple[str, tuple, dict]:
    """A release whose packages were reviewed and whose npm run builds a Desktop entry: its commit, the state
    before it and the first review."""
    _with_node(plugin, enabled=True, libraries=("shared-library",))
    before = plugin.state()
    released = plugin.publish("2.0.0", libraries=("shared-library", "second-library"), files=_package(2))
    npm.desktop_entry = True
    answer = _review._update()
    assert answer["update_review"]["delta"] == {} and npm == []
    return released, before, _review._approval(answer)


@pytest.mark.parametrize("plugin", ["catalog"], indirect=True)
def test_an_approved_generated_desktop_entry_applies(plugin, npm):
    released, before, approval = _reviewed_release(plugin, npm)

    second = _review._update(update_approval=approval)

    assert second["update_review"]["delta"] == {"desktop": ["plugin.js"]}
    assert plugin.state() == before and not (plugin.target / "plugin.js").exists()
    applied = _review._update(update_approval=_review._approval(second))
    assert applied.get("ok") is True, applied
    assert plugin.state()[0] == released and (plugin.target / "plugin.js").is_file()


@pytest.mark.parametrize("plugin", ["catalog"], indirect=True)
def test_a_generated_desktop_entry_does_not_cover_other_changes(plugin, npm):
    _released, before, approval = _reviewed_release(plugin, npm)
    approval = _review._approval(_review._update(update_approval=approval))
    npm.clear()

    for wrong in ({"python_dependencies": []}, {"python_dependencies": ["third-library"]}, {"packaging_only": True},
                  {"activation_required": True}, {"delta": {**approval["delta"], "tools": ["shell_out"]}}):
        assert _review._update(update_approval={**approval, **wrong}).get("consent_required") is True, wrong
    moved = plugin.publish("2.0.1", libraries=("shared-library", "second-library"))
    again = _review._update(update_approval=approval)

    assert again["consent_required"] is True and again["update_review"]["revision"] == moved
    assert npm == [] and plugin.state() == before


@ALL_LAYOUTS
def test_an_approved_desktop_entry_npm_does_not_build_is_reviewed_again(plugin, npm):
    _released, before, approval = _reviewed_release(plugin, npm)
    npm.desktop_entry = False

    again = _review._update(update_approval={**approval, "delta": {"desktop": ["plugin.js"]}})

    assert again.get("consent_required") is True and again["update_review"]["delta"] == {}
    assert len(npm) == 1 and plugin.state() == before
