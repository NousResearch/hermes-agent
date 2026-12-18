"""One pet for every profile: shared store, shared ``display.pet`` settings, per-profile override.

The pet is global by default — sprites in ``<root>/pets`` and settings in the root
``config.yaml`` — and a profile can still pin its own values with a ``display.pet``
block of its own (key by key). Writes follow the key to the block it resolves from.
"""

from __future__ import annotations

import pytest

from agent.pet import settings, store
from hermes_constants import get_hermes_home
from tui_gateway import server


def _write_yaml(path, data):
    import hermes_yaml as yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def _read_yaml(path):
    import hermes_yaml as yaml

    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A root Hermes home + a sibling profile home (``<root>/profiles/work``)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _use_profile(monkeypatch, root, name="work"):
    profile = root / "profiles" / name
    profile.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    return profile


def _install_pet(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "spritesheet.webp").write_bytes(b"RIFF")
    (directory / "pet.json").write_text('{"id":"boba","displayName":"Boba","spritesheetPath":"spritesheet.webp"}')
    return directory


def test_root_is_the_shared_home_and_store(root):
    _write_yaml(root / "config.yaml", {"display": {"pet": {"enabled": True, "slug": "boba"}}})
    assert settings.shared_pet_home() == root
    assert store.pets_dir() == root / "pets"
    assert settings.pet_config()["slug"] == "boba"
    # default profile == root → no separate profile block
    assert settings.profile_pet_block() == {}


def test_profile_inherits_shared_pet_settings_and_store(root, monkeypatch):
    _write_yaml(root / "config.yaml", {"display": {"pet": {"enabled": True, "slug": "boba", "scale": 0.33}}})
    profile = _use_profile(monkeypatch, root)
    _write_yaml(profile / "config.yaml", {"agent": {"model": "x"}})  # no pet block

    cfg = settings.pet_config()
    assert cfg["enabled"] is True and cfg["slug"] == "boba" and cfg["scale"] == 0.33
    assert store.pets_dir() == root / "pets"  # one store, not the profile's

    # A write from a profile without an override lands in the SHARED root config.
    assert settings.update_pet_config(scale=0.5) is True
    assert _read_yaml(root / "config.yaml")["display"]["pet"]["scale"] == 0.5
    assert "display" not in _read_yaml(profile / "config.yaml")
    assert settings.pet_config()["scale"] == 0.5


def test_profile_override_wins_per_key_and_keeps_its_writes_local(root, monkeypatch):
    _write_yaml(root / "config.yaml", {"display": {"pet": {"enabled": True, "slug": "shared", "scale": 0.33}}})
    profile = _use_profile(monkeypatch, root)
    _write_yaml(profile / "config.yaml", {"display": {"pet": {"slug": "work-pet", "scale": 0.8}}})

    cfg = settings.pet_config()
    assert cfg["slug"] == "work-pet"  # profile override
    assert cfg["scale"] == 0.8  # profile override
    assert cfg["enabled"] is True  # inherited from the shared block

    assert settings.update_pet_config(scale=0.6, click_action="hud") is True
    profile_pet = _read_yaml(profile / "config.yaml")["display"]["pet"]
    shared_pet = _read_yaml(root / "config.yaml")["display"]["pet"]
    assert profile_pet["scale"] == 0.6  # override key updated in place
    assert "click_action" not in profile_pet  # non-override key goes to the shared block
    assert shared_pet["click_action"] == "hud"
    assert shared_pet["scale"] == 0.33  # untouched: that key is overridden, not shared
    assert shared_pet["slug"] == "shared"


def test_new_settings_defaults_and_normalization(root):
    cfg = settings.pet_config()
    assert settings.pet_click_action(cfg) == "app"
    assert settings.pet_terminal_enabled(cfg) is True
    # Unknown / malformed values degrade to the safe default instead of breaking a surface.
    assert settings.pet_click_action({"click_action": "bogus"}) == "app"
    assert settings.pet_click_action({"click_action": " HUD "}) == "hud"
    assert settings.pet_terminal_enabled({"terminal": "false"}) is False


def test_migrate_copies_legacy_profile_pets_into_the_shared_store(root, monkeypatch):
    legacy = root / "profiles" / "alpha" / "pets"
    _install_pet(legacy / "boba")
    _install_pet(legacy / "glitch")
    _install_pet(root / "profiles" / "beta" / "pets" / "glitch")  # same pet in two profiles
    _install_pet(root / "profiles" / "beta" / "pets" / "taken")
    _install_pet(store.pets_dir() / "taken")  # shared copy already exists → shared wins
    (root / "profiles" / "alpha" / "pets" / "empty").mkdir()  # no spritesheet → skipped

    assert store.migrate_profile_pets() == ["boba", "glitch"]
    assert sorted(p.slug for p in store.installed_pets()) == ["boba", "glitch", "taken"]
    # Idempotent: a second run finds nothing new.
    assert store.migrate_profile_pets() == []


# ─────────────────────────────────────────────────────────────────────────
# terminal surfaces: display.pet.terminal=false hides the pet in CLI + TUI
# ─────────────────────────────────────────────────────────────────────────


def test_pet_cells_off_when_terminal_false(root, monkeypatch):
    PIL = pytest.importorskip("PIL.Image")
    from agent.pet.constants import FRAME_H, FRAME_W

    pet_dir = _install_pet(store.pets_dir() / "boba")
    PIL.new("RGBA", (FRAME_W * 8, FRAME_H * 9), (40, 60, 120, 255)).save(pet_dir / "spritesheet.webp")
    for key in ("TMUX", "STY", "TERM_PROGRAM", "WEZTERM_PANE", "KITTY_WINDOW_ID", "ITERM_SESSION_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")

    def cells():
        response = server.handle_request({"id": "pet", "method": "pet.cells", "params": {}})
        assert "error" not in response, response
        return response["result"]

    _write_yaml(root / "config.yaml", {"display": {"pet": {"enabled": True, "slug": "boba", "terminal": True}}})
    assert cells()["enabled"] is True

    _write_yaml(root / "config.yaml", {"display": {"pet": {"enabled": True, "slug": "boba", "terminal": False}}})
    assert cells()["enabled"] is False

    # A profile override re-enables it for that profile only.
    profile = root / "profiles" / "tty"
    profile.mkdir(parents=True)
    _write_yaml(profile / "config.yaml", {"display": {"pet": {"terminal": True}}})
    monkeypatch.setenv("HERMES_HOME", str(profile))
    assert cells()["enabled"] is True


def test_pet_rpcs_persist_click_action_and_terminal(root, monkeypatch):
    from agent.pet.constants import FRAME_H, FRAME_W

    pytest.importorskip("PIL.Image")
    monkeypatch.setenv("HERMES_HOME", str(root))

    response = server.handle_request(
        {"id": "a", "method": "pet.click_action", "params": {"action": "hud"}}
    )
    assert response["result"] == {"ok": True, "action": "hud"}
    response = server.handle_request(
        {"id": "b", "method": "pet.terminal", "params": {"enabled": False}}
    )
    assert response["result"] == {"ok": True, "enabled": False}
    pet = _read_yaml(root / "config.yaml")["display"]["pet"]
    assert pet["click_action"] == "hud" and pet["terminal"] is False

    # Invalid values are rejected with 4004 and change nothing.
    bad = server.handle_request({"id": "c", "method": "pet.click_action", "params": {"action": "nope"}})
    assert bad["error"]["code"] == 4004
    bad = server.handle_request({"id": "d", "method": "pet.terminal", "params": {"enabled": "maybe"}})
    assert bad["error"]["code"] == 4004
    assert _read_yaml(root / "config.yaml")["display"]["pet"]["click_action"] == "hud"

    # pet.info.meta carries both settings so the desktop can follow them live.
    pet_dir = _install_pet(store.pets_dir() / "boba")
    PIL = pytest.importorskip("PIL.Image")
    PIL.new("RGBA", (FRAME_W * 8, FRAME_H * 9), (40, 60, 120, 255)).save(pet_dir / "spritesheet.webp")
    _write_yaml(root / "config.yaml", {"display": {"pet": {"enabled": True, "slug": "boba",
                                                           "click_action": "hud", "terminal": False}}})
    meta = server.handle_request({"id": "e", "method": "pet.info.meta", "params": {}})["result"]
    assert meta["enabled"] is True
    assert meta["clickAction"] == "hud"
    assert meta["terminal"] is False
    assert get_hermes_home() == root
