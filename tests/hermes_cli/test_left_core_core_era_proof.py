"""Homes that ran a platform in core without a config.yaml stamp, and homes under ``plugins.isolation: host``, for every
platform row: who gets the plugin, who is only told, and what an outcome claims.

Real config/.env/gateway_state.json under a temp home; the catalog lookup and the install are stand-ins."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import hermes_cli.left_core_migration as lcm
from hermes_cli.left_core_migration import migrate as lcm_migrate
from hermes_cli.left_core_migration import notices as lcm_notices

PLATFORMS = [f for f in lcm.LEFT_CORE if f.platform]
LABS = [f for f in PLATFORMS if f.labs]
_ON = {"wecom": "WECOM_BOT_ID=a\nWECOM_SECRET=b\n", "raft": "RAFT_PROFILE=p\n",
       "sms": "TWILIO_ACCOUNT_SID=a\nTWILIO_AUTH_TOKEN=b\nTWILIO_PHONE_NUMBER=+15550000000\n"}


def _ids(rows):
    return [f.platform for f in rows]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(lcm_migrate, "_attempted", set())
    import hermes_cli.memory_provider_migration as mpm
    monkeypatch.setattr(mpm, "catalog_source", lambda name: name)


def _home(tmp_path, monkeypatch, feature, *, config=None, entry=None):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text(_ON.get(feature.platform) or "".join(f"{n}=x\n" for n in feature.enable_env),
                               encoding="utf-8")
    if config is not None:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    if entry is not None:
        (home / "gateway_state.json").write_text(json.dumps({"platforms": {feature.platform: entry}}), encoding="utf-8")
    return home


def _migrate(home: Path):
    said, calls = [], []

    def install(name):
        calls.append(name)
        (home / "plugins" / name).mkdir(parents=True, exist_ok=True)
        return {"ok": True}
    lcm.migrate_home(home, install=install, say=said.append)
    return calls, said


CORE = {"state": "connected"}  # as every core before the entry named its writer's schema


@pytest.mark.parametrize("config", [None, "display:\n  skin: default\n"], ids=["no-config-yaml", "unstamped"])
@pytest.mark.parametrize("feature", LABS, ids=_ids(LABS))
def test_the_gateways_record_from_cores_time_installs_the_plugin_once(tmp_path, monkeypatch, feature, config):
    import shutil
    home = _home(tmp_path, monkeypatch, feature, config=config, entry=CORE)
    assert _migrate(home)[0] == [feature.plugin]
    shutil.rmtree(home / "plugins" / feature.plugin)  # the person removes it: that sticks
    calls, _said = _migrate(home)
    assert calls == []


@pytest.mark.parametrize("ran", ["b:sms", "sms"], ids=["its-own", "the-default-profiles"])
def test_a_named_profile_is_proven_only_by_its_own_entry(tmp_path, monkeypatch, ran):
    """One gateway serves every profile and keeps ``<profile>:<platform>`` entries in the root home."""
    root = tmp_path / "root"
    home = root / "profiles" / "b"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (home / ".env").write_text(_ON["sms"], encoding="utf-8")
    (home / "config.yaml").write_text("display:\n  skin: default\n", encoding="utf-8")
    (root / "gateway_state.json").write_text(json.dumps({"platforms": {ran: CORE}}), encoding="utf-8")
    assert _migrate(home)[0] == (["sms"] if ran == "b:sms" else [])


@pytest.mark.parametrize("newer", [0, 1], ids=["last-core-that-shipped-it", "first-core-without-it"])
@pytest.mark.parametrize("feature", LABS, ids=_ids(LABS))
def test_an_entry_that_names_its_writer_is_proof_only_below_the_split(tmp_path, monkeypatch, feature, newer):
    entry = {**CORE, "config_version": feature.left_at - 1 + newer}
    calls, said = _migrate(_home(tmp_path, monkeypatch, feature, entry=entry))
    assert calls == ([] if newer else [feature.plugin])
    assert len(said) == 1 and ("plugins install" in said[0]) is bool(newer)


@pytest.mark.parametrize("case", ["no-record", "never-had-an-adapter", "turned-off", "listed-off"])
def test_without_that_record_the_home_is_only_told(tmp_path, monkeypatch, case):
    feature = next(f for f in LABS if f.plugin == "sms")
    entry = {"no-record": None, "never-had-an-adapter": {"state": "fatal", "error_code": "adapter_unavailable"}}.get(case, CORE)
    config = {"turned-off": "platforms:\n  sms:\n    enabled: false\n", "listed-off": "plugins:\n  disabled: [sms]\n"}.get(case)
    calls, said = _migrate(_home(tmp_path, monkeypatch, feature, config=config, entry=entry))
    assert calls == [] and len(said) == (0 if case == "turned-off" else 1)


@pytest.mark.parametrize("action", ["removed", "disabled"])
def test_a_plugin_the_person_installed_and_gave_up_is_never_reinstalled(tmp_path, monkeypatch, action):
    """An entry core wrote is still there when they do both before any migration pass."""
    import shutil
    from hermes_cli.config import load_config, save_config
    feature = next(f for f in LABS if f.plugin == "sms")
    home = _home(tmp_path, monkeypatch, feature, entry=CORE)
    tree = home / "plugins" / "sms"
    tree.mkdir(parents=True)
    save_config({**load_config(), "plugins": {"enabled": ["sms"]}})  # what `hermes plugins install` writes last
    plugins = {"enabled": [], "disabled": ["sms"] if action == "disabled" else []}
    save_config({**load_config(), "plugins": plugins})
    shutil.rmtree(tree)
    assert _migrate(home)[0] == []


def test_the_proof_outlives_the_gateways_record(tmp_path, monkeypatch):
    """An unrelated first save, or a failed install, then a gateway start that dropped the entry."""
    from hermes_cli.config import load_config, save_config
    feature = next(f for f in LABS if f.plugin == "simplex")
    home = _home(tmp_path, monkeypatch, feature, entry=CORE)
    lcm.migrate_home(home, install=lambda name: {"ok": False, "error": "offline"}, say=lambda _m: None)
    (home / "gateway_state.json").unlink()
    assert _migrate(home)[0] == ["simplex"]
    other = _home(tmp_path / "other", monkeypatch, feature, entry=CORE) if (tmp_path / "other").mkdir() is None else None
    save_config(load_config())
    (other / "gateway_state.json").unlink()
    assert _migrate(other)[0] == ["simplex"]


def test_every_gateway_entry_names_the_schema_of_its_writer(tmp_path, monkeypatch):
    from gateway import status
    from gateway.status_report.public import strip_private_platform_entry_keys
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    status.write_runtime_status(platform="telegram", platform_state="connected", reload_existing=True)
    entry = status.read_runtime_status()["platforms"]["telegram"]
    assert entry["config_version"] == DEFAULT_CONFIG["_config_version"]
    assert "config_version" not in strip_private_platform_entry_keys(entry)


@pytest.mark.parametrize("feature", PLATFORMS, ids=_ids(PLATFORMS))
def test_host_isolation_gets_no_success_line_but_the_setting_to_change(tmp_path, monkeypatch, feature):
    if feature.platform == "wecom_callback":
        monkeypatch.setitem(_ON, "wecom_callback", "WECOM_CALLBACK_CORP_ID=a\nWECOM_CALLBACK_CORP_SECRET=b\n")
    config = "_config_version: 50\nplugins:\n  isolation: host\n"
    home = _home(tmp_path, monkeypatch, feature, config=config)
    calls, said = _migrate(home)
    assert calls == [feature.plugin] and len(said) == 1
    assert "✓" not in said[0] and "but off" in said[0]
    assert "`hermes config set plugins.isolation in_process`" in said[0]
    assert "isolation: host" in (home / "config.yaml").read_text(encoding="utf-8")  # theirs to change


def test_only_a_plain_success_waits_for_a_turn_one_person_sees(tmp_path):
    routine = lcm_notices.RoutineNotice("✓ SMS (Twilio) moved out of core — installed the 'sms' plugin.")
    for message in (routine, "⚠ Raft: could not be installed"):
        lcm_notices._queue_notice(tmp_path, message)
    assert lcm_notices._claim_notices(tmp_path, shared=True) == ["⚠ Raft: could not be installed"]
    assert lcm_notices._claim_notices(tmp_path, shared=True) == []
    assert lcm_notices._claim_notices(tmp_path) == [str(routine)]
    assert lcm_notices._claim_notices(tmp_path) == []


@pytest.mark.parametrize("ok", [True, False], ids=["installed", "failed"])
@pytest.mark.parametrize("feature", LABS, ids=_ids(LABS))
def test_a_start_time_install_is_not_news_for_a_channel_but_a_failure_is(tmp_path, monkeypatch, feature, ok):
    if feature.platform == "wecom_callback":
        monkeypatch.setitem(_ON, "wecom_callback", "WECOM_CALLBACK_CORP_ID=a\nWECOM_CALLBACK_CORP_SECRET=b\n")
    home = _home(tmp_path, monkeypatch, feature, config="_config_version: 50\n")

    def install_into(_home, **_kw):
        def install(name):
            if ok:
                (home / "plugins" / name).mkdir(parents=True)
            return {"ok": ok, "error": "offline"}
        return install
    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    monkeypatch.setattr("pm.install.lazy_installs_allowed", lambda: True)
    monkeypatch.setattr(lcm_migrate, "_home_allows_lazy_installs", lambda _home: True)
    monkeypatch.setattr(lcm_migrate, "_gateway_serves", lambda _home: False)
    lcm.recover_at_startup(gateway_start=True)
    assert len(lcm.claim_kept_notices(shared=True)) == (0 if ok else 1)
    assert len(lcm.claim_kept_notices()) == (1 if ok else 0)
