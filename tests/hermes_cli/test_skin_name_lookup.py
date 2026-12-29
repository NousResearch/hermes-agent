"""``display.skin`` names a file in ``skins/``; a value that spells a path elsewhere falls back to the default.

The value can arrive with an imported agent's config.yaml, and on Windows merely looking up a network
share signs in to its host.
"""

import pytest

from hermes_cli import skin_cmd, skin_engine
from hermes_constants import get_hermes_home


@pytest.fixture(autouse=True)
def _fresh_skin_state(monkeypatch):
    monkeypatch.setattr(skin_engine, "_active_skin", None)
    monkeypatch.setattr(skin_engine, "_active_skin_name", "default")
    skin_engine._stays_in_skins_dir.cache_clear()


def _write_skin(path, name):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"name: {name}\ncolors:\n  banner_title: '#010203'\n", encoding="utf-8")


def _configure(skin):
    (get_hermes_home() / "config.yaml").write_text(f"display:\n  skin: '{skin}'\n", encoding="utf-8")


def _outside_spellings():
    outside = get_hermes_home() / "outside"
    _write_skin(outside.with_suffix(".yaml"), "outside")
    (get_hermes_home() / "skins").mkdir(exist_ok=True)
    return ["../outside", "sub/../../outside", str(outside)]


def test_name_that_leaves_the_skins_folder_loads_the_default():
    for name in _outside_spellings():
        skin_engine.init_skin_from_config({"display": {"skin": name}})
        assert skin_engine.get_active_skin().name == "default", name
        assert skin_engine.load_skin(name).name == "default", name


@pytest.mark.parametrize("name", ["\\\\host\\share\\x", "//host/share/x", "C:x", "sub/D:x", "..\\x"])
def test_windows_paths_are_never_looked_up(name):
    assert skin_engine.configured_skin_name({"display": {"skin": name}}) == "default"


def test_change_watcher_does_not_look_outside_the_skins_folder(monkeypatch):
    from tui_gateway import server

    monkeypatch.setattr(server, "_hermes_home", get_hermes_home())
    for name in _outside_spellings():
        _configure(name)
        assert server._skin_sig() == ("default", None), name


def test_reading_the_setting_repeatedly_warns_once(caplog):
    """The change watcher reads it twice a second."""
    for _ in range(5):
        assert skin_engine.configured_skin_name({"display": {"skin": "../outside"}}) == "default"
    assert [record.getMessage() for record in caplog.records] == [
        "Skin '../outside' is not a name in the skins folder, ignoring it"]


def test_skin_set_does_not_edit_a_file_outside_the_skins_folder():
    for name in _outside_spellings():
        _configure(name)
        before = (get_hermes_home() / "outside.yaml").read_bytes()
        assert skin_cmd._skin_set("ui_tool", "#00FFFF", None) == 0
        assert (get_hermes_home() / "outside.yaml").read_bytes() == before, name
        assert not list(get_hermes_home().glob("outside-custom.yaml")), name
        assert (get_hermes_home() / "skins" / "default-custom.yaml").exists()


@pytest.mark.parametrize("name", ["my.theme-2", "Dark mode", "team/dark", "größe",
                                  pytest.param("dark:blue", marks=pytest.mark.platforms("posix"))])
def test_other_names_still_load(name):
    _write_skin(get_hermes_home() / "skins" / f"{name}.yaml", "mine")
    skin_engine.init_skin_from_config({"display": {"skin": name}})
    assert skin_engine.get_active_skin().name == "mine"


@pytest.mark.platforms("posix")
def test_linked_skin_file_still_loads(tmp_path):
    _write_skin(tmp_path / "dotfiles" / "mine.yaml", "mine")
    (get_hermes_home() / "skins").mkdir(exist_ok=True)
    (get_hermes_home() / "skins" / "mine.yaml").symlink_to(tmp_path / "dotfiles" / "mine.yaml")
    assert skin_engine.load_skin("mine").name == "mine"
