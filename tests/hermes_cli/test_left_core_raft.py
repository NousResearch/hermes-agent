"""The Raft ``LEFT_CORE`` row: homes core ran Raft for get the ``raft`` Labs plugin once, others never.

Real config/.env files under a temp home; the catalog lookup and the install are stand-ins (the live install is
exercised end to end outside the unit suite).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import hermes_cli.left_core_migration as lcm
from hermes_cli.left_core_migration import migrate as lcm_migrate

_ENV = "RAFT_PROFILE=agent-1\n"
_CORE_ERA = "_config_version: 65\n"  # a config.yaml from before v66: the proof a home ran core's Raft


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(lcm_migrate, "_attempted", set())
    for line in _ENV.splitlines():
        monkeypatch.delenv(line.split("=")[0], raising=False)
    import hermes_cli.memory_provider_migration as mpm
    monkeypatch.setattr(mpm, "catalog_source", lambda name: name)


def _home(tmp_path: Path, *, env: str = "", config: str = "") -> Path:
    home = tmp_path / "home"
    home.mkdir()
    if env:
        (home / ".env").write_text(env, encoding="utf-8")
    if config:
        (home / "config.yaml").write_text(config, encoding="utf-8")
    return home


@pytest.mark.parametrize(("env", "config", "in_use"), [
    (_ENV, "", True),
    ("", "platforms:\n  raft:\n    enabled: true\n", True),
    ("", "platforms:\n  raft:\n    extra: {bridge_token: t}\n", True),
    ("", "platform_toolsets:\n  telegram: [hermes-raft]\n", True),  # resolves only once the platform registers
    ("", "", False),
    ("", "platform_toolsets:\n  raft: [hermes-raft]\n", False),  # its own row scoped its own sessions
    (_ENV, "platforms:\n  raft:\n    enabled: false\n", False),
    (_ENV, "plugins:\n  disabled: [platforms/raft]\n", False),
    (_ENV, "plugins:\n  disabled: [raft-platform]\n", False),
])
def test_raft_in_use_matches_what_core_ran(tmp_path, env, config, in_use):
    row = next(f for f in lcm.LEFT_CORE if f.plugin == "raft")
    assert row.in_use(_home(tmp_path, env=env, config=config)) is in_use


@pytest.mark.parametrize("version", [61, 62, 63, 64, 65])
def test_an_upgrade_crossing_v66_installs_the_plugin_once_with_the_labs_notice(tmp_path, monkeypatch, version):
    """`hermes update` stamps config.yaml past v66 before the left-core pass: the v66 step records that the home
    ran Raft in core, so the pass still installs the plugin."""
    import hermes_yaml as yaml
    from hermes_cli.config import migrate_config
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    old_voice = "tts:\n  gemini:\n    model: gemini-2.5-flash-preview-tts\n"
    home = _home(tmp_path, env=_ENV, config=f"_config_version: {version}\n{old_voice}")
    token = set_hermes_home_override(home)
    try:
        migrate_config(interactive=False, quiet=True)
        migrated = (home / "config.yaml").read_text(encoding="utf-8")
        migrate_config(interactive=False, quiet=True)
        assert (home / "config.yaml").read_text(encoding="utf-8") == migrated  # a second update changes nothing
    finally:
        reset_hermes_home_override(token)
    config = yaml.safe_load(migrated)
    # v62 (the retired Gemini voice model) runs from v61 and is not run again on a home already past it.
    assert ("model" in config["tts"]["gemini"]) is (version >= 62)
    assert config["_config_version"] >= 66 and config["_left_core_used"] == ["raft"]
    said = []

    def install(name):
        (home / "plugins" / name).mkdir(parents=True)
        return {"ok": True}

    assert lcm.migrate_home(home, install=install, say=said.append) == ["raft"]
    assert lcm.migrate_home(home, install=install, say=said.append) == []
    assert len(said) == 1 and "Raft is now a Hermes Labs plugin: built by Nous Research, not supported" in said[0]


@pytest.mark.parametrize("profile", ["default", "b"])
@pytest.mark.parametrize("ran_in_core", [True, False])
def test_credentials_only_the_gateway_service_has(tmp_path, monkeypatch, profile, ran_in_core):
    """`hermes update` in a shell without the service's environment sees no credentials: the old gateway's own
    record of the platform proves the use, and the next gateway start installs the plugin. A home whose gateway
    never ran it is told the install command."""
    import hermes_yaml as yaml
    from gateway.status import write_runtime_status
    from hermes_cli.config import migrate_config
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root = tmp_path / "root"
    home = root if profile == "default" else root / "profiles" / profile
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(_CORE_ERA, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    ran = "raft" if ran_in_core else "telegram"
    write_runtime_status(platform=ran if profile == "default" else f"{profile}:{ran}", platform_state="connected",
                         reload_existing=True)
    token = set_hermes_home_override(home)
    try:
        migrate_config(interactive=False, quiet=True)
    finally:
        reset_hermes_home_override(token)
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert config.get("_left_core_used", []) == (["raft"] if ran_in_core else [])
    said = []

    def install(name):
        (home / "plugins" / name).mkdir(parents=True)
        return {"ok": True}

    assert lcm.migrate_home(home, install=install, say=said.append, process_env=True) == [] and said == []
    monkeypatch.setenv("HERMES_HOME", str(home))
    for line in _ENV.splitlines():
        monkeypatch.setenv(*line.split("=", 1))
    installed = lcm.migrate_home(home, install=install, say=said.append, process_env=True)
    assert installed == (["raft"] if ran_in_core else [])
    assert len(said) == 1 and ("plugins install raft`" in said[0]) is not ran_in_core


def test_the_record_of_a_multiplexer_launched_from_a_named_profile_is_read_per_profile(tmp_path):
    """``hermes -p b gateway run`` keeps the host's record in b's home: ``b:<platform>`` is b's channel there, a
    bare name is the default profile's."""
    import json
    home = tmp_path / ".hermes" / "profiles" / "b"
    home.mkdir(parents=True)
    (home / "gateway_state.json").write_text(json.dumps({
        "served_profiles": ["default", "b"],
        "platforms": {"b:raft": {"state": "connected"}, "sms": {"state": "connected"}},
    }), encoding="utf-8")
    from hermes_cli.left_core_migration.homes import gateway_ran_platform
    assert [gateway_ran_platform(home, name) for name in ("raft", "sms")] == [True, False]


@pytest.mark.parametrize("config", ["_config_version: 66\n", ""], ids=["set-up-after-the-move", "no-config-yaml"])
def test_a_home_that_never_ran_it_in_core_is_told_the_install_command(tmp_path, config):
    """Labs code is installed only when asked."""
    home = _home(tmp_path, env=_ENV, config=config)
    said = []
    assert lcm.migrate_home(home, install=lambda name: pytest.fail("Labs code is installed only when asked"),
                            say=said.append) == []
    assert len(said) == 1 and "hermes plugins install raft" in said[0]


def test_raft_stays_a_broadcast_channel_without_the_adapter():
    """A Raft "dm" is a channel: core still refuses to post sign-in codes there once the plugin serves it."""
    from gateway.session_identity import BROADCAST_DM_PLATFORMS
    assert "raft" in BROADCAST_DM_PLATFORMS
