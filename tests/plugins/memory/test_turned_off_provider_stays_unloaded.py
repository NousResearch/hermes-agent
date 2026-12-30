"""A memory provider in ``plugins.disabled`` stays unloaded in every loader path, however it was installed.

Each provider writes a marker when its module is imported, so a load is observed directly. Pip
providers are real distributions on ``sys.path``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_PROVIDER = """
import pathlib
pathlib.Path({marker!r}).write_text("loaded")
from agent.memory_provider import MemoryProvider

class Provider(MemoryProvider):
    @property
    def name(self):
        return "notes"
    def is_available(self):
        return True
    def initialize(self, *a, **kw):
        pass
    def get_tool_schemas(self):
        return []

def register(ctx):
    ctx.register_memory_provider(Provider())
"""

# "package" and "module" are the two shapes of a pip install; only the package has a directory.
ALL_KINDS = ["user", "project", "package", "module"]
WITH_FOLDER = ["user", "project", "package"]


class _Install:
    """The installed ``notes`` provider: its folder and the marker its import leaves."""

    def __init__(self, folder: Path, marker: Path):
        self.folder, self._marker = folder, marker

    def was_loaded(self) -> bool:
        """Whether the provider's module ran since the last call."""
        ran = self._marker.exists()
        self._marker.unlink(missing_ok=True)
        return ran


@pytest.fixture
def install(tmp_path, monkeypatch):
    """``install(kind)`` installs ``notes`` as one of ``ALL_KINDS``."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    before = set(sys.modules)

    def _install(kind: str) -> _Install:
        site = tmp_path / "site"
        folder = {
            "user": home / "plugins" / "notes",
            "project": tmp_path / "work" / ".hermes" / "plugins" / "notes",
        }.get(kind, site / "notes_pkg")
        folder.mkdir(parents=True)
        marker = tmp_path / "notes.loaded"
        (folder / "__init__.py").write_text(_PROVIDER.format(marker=str(marker)), encoding="utf-8")
        (folder / "plugin.yaml").write_text("name: notes\ndescription: notes memory\n", encoding="utf-8")
        if kind == "project":
            monkeypatch.chdir(tmp_path / "work")
            monkeypatch.setenv("HERMES_ENABLE_PROJECT_PLUGINS", "1")
        elif kind != "user":
            if kind == "module":
                (folder / "__init__.py").replace(site / "notes_mod.py")
            dist = site / "notes-1.0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: notes\nVersion: 1.0\n", encoding="utf-8")
            target = "notes_mod" if kind == "module" else "notes_pkg"
            (dist / "entry_points.txt").write_text(
                f"[hermes_agent.memory_providers]\nnotes = {target}\n", encoding="utf-8")
            monkeypatch.syspath_prepend(str(site))
        return _Install(folder, marker)

    yield _install
    for module in set(sys.modules) - before:
        if module.startswith(("_hermes_user_memory", "notes_")):
            sys.modules.pop(module, None)


def _config(*, selected="", enabled=(), disabled=()):
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "plugins": {"enabled": list(enabled), "disabled": list(disabled)},
        "memory": {"provider": selected}}), encoding="utf-8")


def _listed():
    from plugins.memory import discover_memory_providers

    return next((row for row in discover_memory_providers() if row[0] == "notes"), None)


@pytest.mark.parametrize("selected", ["", "notes"])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_a_turned_off_provider_is_listed_as_unavailable_without_loading(install, kind, selected):
    notes = install(kind)
    _config(selected=selected, disabled=["notes"])

    row = _listed()

    assert row is not None and row[2] is False
    assert not notes.was_loaded()


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_loading_a_turned_off_provider_is_refused_with_the_reason(install, kind):
    from plugins.memory import load_memory_provider, parked_provider_notice

    notes = install(kind)
    _config(selected="notes", disabled=["notes"])

    assert load_memory_provider("notes") is None
    assert "plugins.disabled lists it" in (parked_provider_notice("notes") or "")
    assert not notes.was_loaded()


@pytest.mark.parametrize(("kind", "listed"), [("package", "notes"), ("package", "notes_pkg"), ("module", "notes")])
def test_the_config_edit_the_notice_names_turns_a_pip_provider_back_on(install, kind, listed):
    """``hermes plugins enable`` does not know these, so the notice names the entry and the file."""
    from hermes_constants import get_hermes_home
    from plugins.memory import load_memory_provider, parked_provider_notice

    install(kind)
    _config(selected="notes", disabled=["other", listed])

    notice = parked_provider_notice("notes")

    assert notice.endswith(f"by removing '{listed}' from plugins.disabled in {get_hermes_home() / 'config.yaml'}.")
    _config(selected="notes", disabled=["other"])
    assert parked_provider_notice("notes") is None
    assert load_memory_provider("notes").name == "notes"


@pytest.mark.parametrize("kind", ["user", "project"])
def test_the_notice_names_the_enable_command_for_a_provider_in_a_plugins_folder(install, kind):
    from plugins.memory import parked_provider_notice

    install(kind)
    _config(selected="notes", disabled=["notes"])

    assert "plugins enable notes`" in parked_provider_notice("notes")


@pytest.mark.parametrize("read_before", [False, True])
@pytest.mark.parametrize("kind", WITH_FOLDER)
def test_the_settings_schema_of_a_turned_off_provider_stays_unloaded(install, tmp_path, kind, read_before):
    from plugins.memory.config_schema import ProviderTurnedOffError, get_provider_config_schema

    notes = install(kind)
    marker = tmp_path / "schema.loaded"
    (notes.folder / "config_schema.py").write_text(
        "import pathlib\nfrom plugins.memory.config_schema import ProviderConfigSchema\n"
        f"pathlib.Path({str(marker)!r}).write_text('x')\n"
        "CONFIG_SCHEMA = ProviderConfigSchema(name='notes', label='Notes')\n", encoding="utf-8")
    if read_before:
        _config(selected="notes")
        assert get_provider_config_schema("notes").label == "Notes"
        marker.unlink()
    _config(selected="notes", disabled=["notes"])

    with pytest.raises(ProviderTurnedOffError, match="plugins.disabled lists it"):
        get_provider_config_schema("notes")
    assert not marker.exists()
    (notes.folder / "config_schema.py").unlink()
    assert get_provider_config_schema("notes") is None  # no panel to turn on


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_the_warm_up_import_skips_a_turned_off_provider(install, kind):
    from plugins.memory import import_memory_provider_module

    notes = install(kind)
    _config(selected="notes", disabled=["notes"])

    assert import_memory_provider_module() is False
    assert not notes.was_loaded()


@pytest.mark.parametrize("kind", WITH_FOLDER)
def test_a_turned_off_provider_registers_no_command(install, tmp_path, kind):
    from plugins.memory import active_memory_provider_commands, discover_plugin_cli_commands

    notes = install(kind)
    marker = tmp_path / "cli.loaded"
    (notes.folder / "cli.py").write_text(
        f"import pathlib\npathlib.Path({str(marker)!r}).write_text('x')\ndef register_cli(parser):\n    pass\n",
        encoding="utf-8")
    _config(selected="notes", disabled=["notes"])

    assert discover_plugin_cli_commands() == [] and active_memory_provider_commands() == set()
    assert not marker.exists()

    _config(selected="notes")
    assert [command["name"] for command in discover_plugin_cli_commands()] == ["notes"]
    assert active_memory_provider_commands() == {"notes"}


@pytest.mark.parametrize("kind", WITH_FOLDER)
def test_modules_of_a_provider_loaded_before_it_was_turned_off_stay_reachable(install, kind):
    """Deleting a profile releases what the loaded copy opened, so the lookup must still answer."""
    from plugins.memory import import_provider_module

    notes = install(kind)
    _config(disabled=["notes"])
    with pytest.raises(ImportError, match="plugins.disabled lists it"):
        import_provider_module("notes")
    assert not notes.was_loaded()

    _config(selected="notes")
    loaded = import_provider_module("notes")
    _config(disabled=["notes"])
    assert import_provider_module("notes") is loaded


@pytest.mark.parametrize("picker", [False, True])
@pytest.mark.parametrize("kind", ["package", "module"])
def test_memory_status_and_setup_leave_a_turned_off_pip_provider_unloaded(install, monkeypatch, kind, picker):
    from hermes_cli import memory_setup
    from hermes_cli.config import load_config

    notes = install(kind)
    _config(disabled=["notes"])
    monkeypatch.setattr(memory_setup, "_curses_select", lambda *a, **kw: memory_setup._CANCELLED)

    memory_setup.cmd_status(SimpleNamespace())
    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider=None if picker else "notes"))

    assert not notes.was_loaded()
    assert not load_config()["memory"].get("provider")


def _way_back(kind: str) -> str:
    from hermes_constants import get_hermes_home

    return ("plugins enable notes`" if kind in ("user", "project")
            else f"by removing 'notes' from plugins.disabled in {get_hermes_home() / 'config.yaml'}.")


@pytest.mark.parametrize("picker", [False, True])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_memory_setup_says_how_to_turn_a_turned_off_provider_on(install, capsys, kind, picker):
    """Named, and through the picker when no other provider is installed."""
    from hermes_cli import memory_setup

    notes = install(kind)
    _config(disabled=["notes"])

    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider=None if picker else "notes"))

    out = capsys.readouterr().out
    assert "plugins.disabled lists it" in out and _way_back(kind) in out
    assert "not found" not in out and "No memory provider plugins detected" not in out
    assert not notes.was_loaded()


@pytest.mark.parametrize("selected", ["", "notes"])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_memory_status_lists_a_turned_off_provider_with_the_way_back_once(install, capsys, kind, selected):
    from hermes_cli import memory_setup

    notes = install(kind)
    _config(selected=selected, disabled=["notes"])

    memory_setup.cmd_status(SimpleNamespace())

    out = capsys.readouterr().out
    assert "• notes  (turned off)" in out.split("Installed plugins:")[1]
    assert out.count(_way_back(kind)) == 1
    assert not notes.was_loaded()


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_doctor_names_a_way_back_that_works_for_a_turned_off_provider(install, monkeypatch, kind):
    from hermes_cli import doctor, doctor_state
    from hermes_constants import get_hermes_home

    notes = install(kind)
    _config(selected="notes", disabled=["notes"])
    monkeypatch.setattr(doctor, "HERMES_HOME", get_hermes_home())

    finding = doctor_state._check_memory_provider(False)

    assert len(finding.manual_issues) == 1 and _way_back(kind) in finding.manual_issues[0]
    assert not notes.was_loaded()


def test_memory_setup_and_status_without_a_turned_off_provider_answer_as_before(install, capsys):
    """Control: nothing installed, then one installed and on."""
    from hermes_cli import memory_setup

    _config(disabled=["notes"])
    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider="notes"))
    memory_setup.memory_command(SimpleNamespace(memory_command="setup", provider=None))
    out = capsys.readouterr().out
    assert "Memory provider 'notes' not found." in out and "No memory provider plugins detected." in out

    install("package")
    _config(selected="notes")
    memory_setup.cmd_status(SimpleNamespace())
    out = capsys.readouterr().out
    assert "• notes  (no setup needed) ← active" in out and "turned off" not in out


@pytest.mark.parametrize("on", [{"selected": "notes"}, {"enabled": ["notes"]}])
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_a_turned_on_provider_is_listed_as_available_and_loads(install, kind, on):
    """Control: the same installs work when ``plugins.disabled`` does not list them."""
    from plugins.memory import load_memory_provider

    notes = install(kind)
    _config(**on)

    assert _listed()[2] is True
    assert load_memory_provider("notes").name == "notes"
    assert notes.was_loaded()
