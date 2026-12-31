"""Migration 67→68: ``browser.allow_private_urls`` no longer lifts the global private-address guard.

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
        run_migrations(67, results, quiet=True)
    return results


def _global_allow_private(home):
    from utils.url_safety import _resolve_allow_private_urls

    with patch.dict(os.environ, {"HERMES_HOME": str(home)}):
        return _resolve_allow_private_urls()


@pytest.mark.parametrize(
    "security",
    [None, {}, {"redact_secrets": False}, {"allow_private_urls": None}, {"allow_private_urls": ""},
     {"allow_private_urls": "  "}],
    ids=["security-null", "security-empty", "security-key-unset", "security-key-null", "security-key-blank",
         "security-key-whitespace"],
)
def test_browser_opt_out_becomes_an_explicit_security_opt_out(tmp_path, monkeypatch, security):
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    home = tmp_path / "home"
    _write(home, {"_config_version": 67, "browser": {"allow_private_urls": True}, "security": security})
    assert _global_allow_private(home) is True  # not migrated yet: read as the step will write it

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
    _write(home, {"_config_version": 67, "browser": {"allow_private_urls": "yes"}})

    _step(home)

    assert _read(home)["security"] == {"allow_private_urls": True}


@pytest.mark.parametrize("value", [False, True, "false"])
def test_explicit_security_value_is_kept(tmp_path, value):
    home = tmp_path / "home"
    _write(home, {"_config_version": 67, "browser": {"allow_private_urls": True},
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
    cfg = {"_config_version": 67, "security": {"redact_secrets": False}}
    if browser is not None:
        cfg["browser"] = browser
    _write(home, cfg)
    before = (home / "config.yaml").read_text(encoding="utf-8")

    results = _step(home)

    assert (home / "config.yaml").read_text(encoding="utf-8") == before
    assert results["config_added"] == []


def test_step_is_idempotent(tmp_path):
    home = tmp_path / "home"
    _write(home, {"_config_version": 67, "browser": {"allow_private_urls": True}})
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
    _write(home, {"_config_version": 67, "browser": {"allow_private_urls": True}})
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
    _write(sibling, {"_config_version": 67, "browser": {"allow_private_urls": True}})
    monkeypatch.setattr(profiles_mod, "_get_profiles_root", lambda: tmp_path / "profiles")
    monkeypatch.setattr(profiles_mod, "_get_default_hermes_home", lambda: tmp_path / "no-such-default-home")
    monkeypatch.setattr(hermes_constants, "get_process_hermes_home", lambda: active)

    migrated = update_cmd._migrate_sibling_profile_configs()

    assert ("lan", 67, DEFAULT_CONFIG["_config_version"]) in migrated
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
    assert raw["_config_version"] >= 68
    assert ((raw.get("security") or {}).get("allow_private_urls") is True) is carried


@pytest.mark.parametrize("before, carried", [
    (None, False),  # no config.yaml yet
    ({"terminal": {"timeout": 90}}, False),
    ({"_config_version": 67}, False),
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


@pytest.mark.parametrize("version, value", [(68, "true"), (67, "false")], ids=["current-file", "turned-off"])
def test_config_set_of_the_browser_key_writes_nothing_else_when_no_step_is_owed(tmp_path, monkeypatch, version, value):
    from hermes_cli.config import set_config_value

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    _write(home, {"_config_version": version})

    set_config_value("browser.allow_private_urls", value)

    assert "security" not in _read(home)


@pytest.mark.parametrize("version", [None, 11, 67, 68], ids=["unversioned", "below-floor", "older-version", "current"])
@pytest.mark.parametrize("security, own_answer", [(None, None), ({"allow_private_urls": False}, False)],
                         ids=["security-unset", "security-off"])
def test_a_served_profile_no_migration_reached_keeps_its_access(tmp_path, monkeypatch, version, security, own_answer):
    """The gateway migrates the profile it starts from only; a restored backup or a file below the migration floor
    is in the same state. Checked through the profile scope of a turn, down to one URL."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from utils.url_safety import is_safe_url

    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    _write(tmp_path / "launch", {"_config_version": 68})
    served = tmp_path / "profiles" / "lan"
    cfg = {"browser": {"allow_private_urls": True}}
    if version is not None:
        cfg["_config_version"] = version
    if security is not None:
        cfg["security"] = security
    _write(served, cfg)

    assert is_safe_url("http://192.168.1.1/") is False
    token = set_hermes_home_override(served)
    try:
        allowed = is_safe_url("http://192.168.1.1/")
    finally:
        reset_hermes_home_override(token)

    assert allowed is (version != 68 if own_answer is None else own_answer)


_NEW, _OLD, _OFF = {"terminal": {"timeout": 90}}, {"browser": {"allow_private_urls": True}}, {
    "browser": {"allow_private_urls": True}, "security": {"allow_private_urls": False, "redact_secrets": False}}


def _save_config(edit):
    from hermes_cli.config import load_config, save_config

    cfg = load_config()
    edit(cfg)
    save_config(cfg)


def _patch(sets=None, unsets=()):
    from hermes_cli.config_store import ConfigStore

    ConfigStore.active().patch_keys(set_keys=sets, unset_keys=unsets)


def _cli(verb, *args, **kwargs):
    from hermes_cli import config

    getattr(config, f"{verb}_config_value")(*args, **kwargs)


def _put(body, route="/api/config"):
    from starlette.testclient import TestClient
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    client = TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})
    if body == "defaulted-record":
        body = {"config": client.get(route).json()}
    response = client.put(route, json=body)
    assert response.status_code == 200, response.text


_BROWSER, _SECURITY = "browser.allow_private_urls", "security.allow_private_urls"
_ON, _SEC_OFF = {"browser": {"allow_private_urls": True}}, {"security": {"allow_private_urls": False}}


@pytest.mark.parametrize("version", [None, 67], ids=["unversioned", "older-version"])
@pytest.mark.parametrize("before, write, opened", [
    # the browser key turned on by this write: the browser only
    (_NEW, lambda: _save_config(lambda cfg: cfg["browser"].update(allow_private_urls=True)), False),
    (_NEW, lambda: _put({"config": _ON}), False),
    (_NEW, lambda: _patch({_BROWSER: True}), False),
    (_NEW, lambda: _patch({"browser": {"allow_private_urls": True}, "security": {"redact_secrets": False}}), False),
    (_OFF, lambda: _patch({_BROWSER: "yes"}, (_SECURITY,)), False),
    (_NEW, lambda: _patch({_BROWSER: True, _SECURITY: True}), True),  # both chosen in one write
    # the security value next to it removed or replaced: the default, not the old opt-in
    (_OFF, lambda: _cli("unset", _SECURITY), False),
    (_OFF, lambda: _cli("unset", "security"), False),
    (_OFF, lambda: _cli("set", _SECURITY, "null"), False),
    (_OFF, lambda: _cli("set", "security", '{"redact_secrets": true}', force=True), False),
    (_OFF, lambda: _patch(unsets=(_SECURITY,)), False),
    (_OFF, lambda: _patch(unsets=("security",)), False),
    # "off" written over an old opt-in
    (_OLD, lambda: _put({"config": _SEC_OFF}), False),
    (_OLD, lambda: _put({"yaml_text": yaml.safe_dump({**_OLD, **_SEC_OFF})}, "/api/config/raw"), False),
    (_OLD, lambda: _patch({_SECURITY: False}), False),
    # an old opt-in and a write about something else
    (_OLD, lambda: _put("defaulted-record"), True),
    (_OLD, lambda: _put({"config": {"security": {"redact_secrets": False}}}), True),
    (_OLD, lambda: _patch({_BROWSER: True, "browser.headed": True}), True),
    (_OLD, lambda: _cli("set", "browser.headed", "true"), True),
], ids=["save-on", "put-on", "patch-on", "patch-sections", "patch-on-security-removed", "patch-both-on",
        "cli-unset-key", "cli-unset-section", "cli-set-null", "cli-replace-section", "patch-unset-key",
        "patch-unset-section", "put-off", "raw-editor-off", "patch-off", "put-defaulted-record", "put-other-key",
        "patch-other-key", "cli-other-key"])
def test_every_writer_leaves_the_answer_the_user_gave(tmp_path, monkeypatch, version, before, write, opened):
    """On a file the v68 step still runs on. The answer is the same before that step and after it."""
    from hermes_cli.post_update import step_migrate_config
    from utils import url_safety

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    _write(home, before if version is None else {"_config_version": version, **before})

    write()

    assert _read(home)["browser"]["allow_private_urls"] in (True, "yes")
    assert url_safety._resolve_allow_private_urls() is opened
    assert step_migrate_config()["ok"] is True
    assert url_safety._resolve_allow_private_urls() is opened


def test_unsetting_the_security_key_says_that_off_is_kept(tmp_path, monkeypatch, capsys):
    from hermes_cli.config import unset_config_value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _write(tmp_path / "home", {"_config_version": 67, **_OFF})

    unset_config_value(_SECURITY)

    assert "security.allow_private_urls is saved as false" in capsys.readouterr().out
    assert _read(tmp_path / "home")["security"] == {"allow_private_urls": False, "redact_secrets": False}


@pytest.mark.parametrize("version", [67, 68])
@pytest.mark.parametrize("section, key", [("security", "redact_secrets"), ("browser", "headed")])
def test_a_patch_still_repairs_a_section_that_is_no_mapping(tmp_path, monkeypatch, version, section, key):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _write(tmp_path / "home", {"_config_version": version, section: []})

    _patch({f"{section}.{key}": True})

    assert _read(tmp_path / "home")[section] == {key: True}
