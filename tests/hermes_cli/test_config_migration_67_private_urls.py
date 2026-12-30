"""Migration 66→67: ``browser.allow_private_urls`` no longer lifts the global private-address guard.

While ``security.allow_private_urls`` was unset the browser key used to stand in for it, so web,
vision and media fetches reached private addresses too. The step writes that effective opt-out to the
security key, where Settings → Safety shows it; an explicit security value is never overwritten.
Driven through the real ladder against a temp home.
"""

import os
from unittest.mock import patch

import pytest
import hermes_yaml as yaml


def _write(home, cfg):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def _read(home):
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))


def _step(home):
    from tests.migration_helpers import run_migrations

    results = {"env_added": [], "config_added": [], "warnings": []}
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        run_migrations(66, results, quiet=True)
    return results


def _global_allow_private(home):
    from utils.url_safety import _resolve_allow_private_urls

    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        return _resolve_allow_private_urls()


@pytest.mark.parametrize(
    "security",
    [None, {}, {"redact_secrets": False}, {"allow_private_urls": None}],
    ids=["security-null", "security-empty", "security-key-unset", "security-key-null"],
)
def test_browser_opt_out_becomes_an_explicit_security_opt_out(tmp_path, monkeypatch, security):
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    home = tmp_path / "home"
    _write(home, {"_config_version": 66, "browser": {"allow_private_urls": True}, "security": security})
    assert _global_allow_private(home) is False  # the browser key alone no longer lifts the guard

    results = _step(home)

    raw = _read(home)
    assert raw["security"]["allow_private_urls"] is True
    assert raw["browser"]["allow_private_urls"] is True
    if security and "redact_secrets" in security:
        assert raw["security"]["redact_secrets"] is False
    assert results["config_added"] == [
        "security.allow_private_urls=true (carried over from browser.allow_private_urls)"]
    assert _global_allow_private(home) is True  # same effective policy as before the update


def test_missing_security_section_is_created(tmp_path):
    home = tmp_path / "home"
    _write(home, {"_config_version": 66, "browser": {"allow_private_urls": "yes"}})

    _step(home)

    assert _read(home)["security"] == {"allow_private_urls": True}


@pytest.mark.parametrize("value", [False, True, "false"])
def test_explicit_security_value_is_kept(tmp_path, value):
    home = tmp_path / "home"
    _write(home, {"_config_version": 66, "browser": {"allow_private_urls": True},
                  "security": {"allow_private_urls": value}})
    before = (home / "config.yaml").read_text(encoding="utf-8")

    results = _step(home)

    assert (home / "config.yaml").read_text(encoding="utf-8") == before
    assert results["config_added"] == []


@pytest.mark.parametrize(
    "browser",
    [{"allow_private_urls": False}, {"allow_private_urls": "false"}, {"headed": True}, None],
    ids=["false", "string-false", "key-absent", "section-absent"],
)
def test_no_browser_opt_out_writes_nothing(tmp_path, browser):
    home = tmp_path / "home"
    cfg = {"_config_version": 66, "security": {"redact_secrets": False}}
    if browser is not None:
        cfg["browser"] = browser
    _write(home, cfg)
    before = (home / "config.yaml").read_text(encoding="utf-8")

    results = _step(home)

    assert (home / "config.yaml").read_text(encoding="utf-8") == before
    assert results["config_added"] == []


def test_step_is_idempotent(tmp_path):
    home = tmp_path / "home"
    _write(home, {"_config_version": 66, "browser": {"allow_private_urls": True}})
    _step(home)
    after_first = (home / "config.yaml").read_text(encoding="utf-8")

    second = _step(home)

    assert (home / "config.yaml").read_text(encoding="utf-8") == after_first
    assert second["config_added"] == []


def test_unversioned_config_gets_the_step_and_the_current_stamp(tmp_path):
    """A never-stamped file (seeded from the template, then ``hermes config set``) relied on the fallback too."""
    from hermes_cli.config import migrate_config
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    home = tmp_path / "home"
    _write(home, {"browser": {"allow_private_urls": True}})
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        results = migrate_config(interactive=False, quiet=True)

    assert any("carried over from browser.allow_private_urls" in line for line in results["config_added"])
    raw = _read(home)
    assert raw["security"]["allow_private_urls"] is True
    assert raw["_config_version"] == DEFAULT_CONFIG["_config_version"]


def test_settings_save_keeps_the_migrated_key_and_an_explicit_off(tmp_path):
    """Desktop/dashboard saves send the defaulted record back and strip default-equal values that are
    not already on disk: the migrated ``true`` differs from the default, and turning the Safety switch
    off afterwards is kept as an explicit ``false``."""
    from hermes_cli.config import load_config, save_config

    home = tmp_path / "home"
    _write(home, {"_config_version": 66, "browser": {"allow_private_urls": True}})
    _step(home)
    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        save_config(load_config())
        assert _read(home)["security"]["allow_private_urls"] is True

        cfg = load_config()
        cfg["security"]["allow_private_urls"] = False
        save_config(cfg)
    raw = _read(home)
    assert raw["security"]["allow_private_urls"] is False
    assert raw["browser"]["allow_private_urls"] is True


def test_named_profile_is_migrated_by_update(monkeypatch, tmp_path):
    """``hermes update`` migrates every sibling profile's config.yaml through the same ladder."""
    import hermes_cli.profiles as profiles_mod
    from hermes_cli import update_cmd
    import hermes_constants
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    active = tmp_path / "profiles" / "active"
    sibling = tmp_path / "profiles" / "lan"
    _write(active, {"_config_version": DEFAULT_CONFIG["_config_version"]})
    _write(sibling, {"_config_version": 66, "browser": {"allow_private_urls": True}})
    monkeypatch.setattr(profiles_mod, "_get_profiles_root", lambda: tmp_path / "profiles")
    monkeypatch.setattr(profiles_mod, "_get_default_hermes_home", lambda: tmp_path / "no-such-default-home")
    monkeypatch.setattr(hermes_constants, "get_process_hermes_home", lambda: active)

    migrated = update_cmd._migrate_sibling_profile_configs()

    assert ("lan", 66, DEFAULT_CONFIG["_config_version"]) in migrated
    assert _read(sibling)["security"]["allow_private_urls"] is True
    assert "security" not in _read(active)


def test_startup_migrates_an_unversioned_config(tmp_path, monkeypatch):
    """Startup leaves a never-stamped file alone unless a step is owed to it; this one is."""
    from hermes_cli.post_update import step_migrate_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _write(tmp_path / "home", {"browser": {"allow_private_urls": True}})

    assert step_migrate_config()["ok"] is True

    assert _read(tmp_path / "home")["security"]["allow_private_urls"] is True


@pytest.mark.parametrize("on_disk, change, preserve, carried", [
    ({"browser": {"allow_private_urls": True}}, {}, None, True),
    ({"browser": {"allow_private_urls": True}}, {"browser": False}, None, False),  # turned off by this save
    ({"browser": {"allow_private_urls": True}}, {"security": False}, {("security", "allow_private_urls")}, False),
    ({"browser": {"headed": True}}, {"browser": True}, None, False),  # turned on by this save: browser only
], ids=["unrelated-save", "browser-turned-off", "security-written-off", "browser-turned-on"])
def test_the_save_that_first_stamps_a_config_carries_the_opt_in_over(tmp_path, monkeypatch, on_disk, change,
                                                                    preserve, carried):
    """That save writes the current version, so the step never runs on the file afterwards."""
    from hermes_cli.config import load_config, save_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _write(tmp_path / "home", on_disk)
    cfg = load_config()
    for section, value in change.items():
        cfg[section]["allow_private_urls"] = value

    save_config(cfg, preserve_keys=preserve)

    raw = _read(tmp_path / "home")
    assert raw["_config_version"] >= 67
    assert ((raw.get("security") or {}).get("allow_private_urls") is True) is carried


@pytest.mark.parametrize("before, carried", [
    (None, False),  # no config.yaml yet
    ({"terminal": {"timeout": 90}}, False),
    ({"_config_version": 66}, False),
    ({"browser": {"allow_private_urls": True}}, True),  # on before the update: set again, it changes nothing
    ({"security": {"allow_private_urls": True}}, True),
], ids=["no-file", "unversioned", "older-version", "already-on", "security-on"])
@pytest.mark.parametrize("key, value", [
    ("browser.allow_private_urls", "true"), ("browser", '{"allow_private_urls": true}')], ids=["key", "section"])
def test_config_set_of_the_browser_key_is_not_taken_for_an_old_opt_in(tmp_path, monkeypatch, before, carried,
                                                                      key, value):
    """``hermes config set`` keeps the file's stamp, so the step still runs on it at the next start."""
    from hermes_cli.config import set_config_value
    from hermes_cli.post_update import step_migrate_config

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    if before is None:
        home.mkdir()
    else:
        _write(home, before)

    replaces_section = key == "browser" and "browser" in (before or {})
    set_config_value(key, value, force=replaces_section)  # refused without --force
    assert step_migrate_config()["ok"] is True

    assert _read(home)["browser"]["allow_private_urls"] is True
    assert _global_allow_private(home) is carried


@pytest.mark.parametrize("version, value", [(67, "true"), (66, "false")], ids=["current-file", "turned-off"])
def test_config_set_of_the_browser_key_writes_nothing_else_when_no_step_is_owed(tmp_path, monkeypatch, version, value):
    from hermes_cli.config import set_config_value

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write(home, {"_config_version": version})

    set_config_value("browser.allow_private_urls", value)

    assert "security" not in _read(home)
