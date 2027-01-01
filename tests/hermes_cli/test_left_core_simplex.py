"""The SimpleX Chat ``LEFT_CORE`` row: homes core ran SimpleX Chat for get the ``simplex`` Labs plugin once, others never.

Real config/.env files under a temp home; the catalog lookup and the install are stand-ins (the live install is
exercised end to end outside the unit suite).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import hermes_cli.left_core_migration as lcm
from hermes_cli.left_core_migration import migrate as lcm_migrate

_ENV = "SIMPLEX_WS_URL=ws://127.0.0.1:5225\n"
_CORE_ERA = "_config_version: 65\n"  # a config.yaml from before v66: the proof a home ran core's SimpleX Chat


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
    ("", "platforms:\n  simplex:\n    enabled: true\n", True),
    ("", "platforms:\n  simplex:\n    extra: {ws_url: 'ws://127.0.0.1:5225'}\n", True),
    ("SIMPLEX_ALLOWED_USERS=4\n", "", False),
    ("", "platform_toolsets:\n  telegram: [hermes-simplex]\n", True),  # resolves only once the platform registers
    ("", "", False),
    ("", "platform_toolsets:\n  simplex: [hermes-simplex]\n", False),  # its own row scoped its own sessions
    (_ENV, "platforms:\n  simplex:\n    enabled: false\n", False),
    (_ENV, "plugins:\n  disabled: [platforms/simplex]\n", False),
    (_ENV, "plugins:\n  disabled: [simplex-platform]\n", False),
])
def test_simplex_in_use_matches_what_core_ran(tmp_path, env, config, in_use):
    row = next(f for f in lcm.LEFT_CORE if f.plugin == "simplex")
    assert row.in_use(_home(tmp_path, env=env, config=config)) is in_use


@pytest.mark.parametrize("version", [61, 62, 63, 64, 65])
def test_an_upgrade_crossing_v66_installs_the_plugin_once_with_the_labs_notice(tmp_path, monkeypatch, version):
    """`hermes update` stamps config.yaml past v66 before the left-core pass: the v66 step records that the home
    ran SimpleX Chat in core, so the pass still installs the plugin."""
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
    assert config["_config_version"] >= 66 and config["_left_core_used"] == ["simplex"]
    said = []

    def install(name):
        (home / "plugins" / name).mkdir(parents=True)
        return {"ok": True}

    assert lcm.migrate_home(home, install=install, say=said.append) == ["simplex"]
    assert lcm.migrate_home(home, install=install, say=said.append) == []
    assert len(said) == 1 and "SimpleX Chat is now a Hermes Labs plugin: built by Nous Research, not supported" in said[0]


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
    ran = "simplex" if ran_in_core else "telegram"
    write_runtime_status(platform=ran if profile == "default" else f"{profile}:{ran}", platform_state="connected",
                         reload_existing=True)
    token = set_hermes_home_override(home)
    try:
        migrate_config(interactive=False, quiet=True)
    finally:
        reset_hermes_home_override(token)
    config = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert config.get("_left_core_used", []) == (["simplex"] if ran_in_core else [])
    said = []

    def install(name):
        (home / "plugins" / name).mkdir(parents=True)
        return {"ok": True}

    assert lcm.migrate_home(home, install=install, say=said.append, process_env=True) == [] and said == []
    monkeypatch.setenv("HERMES_HOME", str(home))
    for line in _ENV.splitlines():
        monkeypatch.setenv(*line.split("=", 1))
    installed = lcm.migrate_home(home, install=install, say=said.append, process_env=True)
    assert installed == (["simplex"] if ran_in_core else [])
    assert len(said) == 1 and ("plugins install simplex`" in said[0]) is not ran_in_core


@pytest.mark.parametrize("config", ["_config_version: 66\n", ""], ids=["set-up-after-the-move", "no-config-yaml"])
def test_a_home_that_never_ran_it_in_core_is_told_the_install_command(tmp_path, config):
    """Labs code is installed only when asked."""
    home = _home(tmp_path, env=_ENV, config=config)
    said = []
    assert lcm.migrate_home(home, install=lambda name: pytest.fail("Labs code is installed only when asked"),
                            say=said.append) == []
    assert len(said) == 1 and "hermes plugins install simplex" in said[0]


def test_child_processes_keep_the_simplex_strip_set_core_had():
    """While core shipped SimpleX its manifest kept these out of every child; the row does with the plugin absent."""
    from terminal_backends import local_env_policy as policy
    assert {n for n in policy._HERMES_PROVIDER_ENV_BLOCKLIST if "SIMPLEX_" in n} == {
        "HERMES_SIMPLEX_TEXT_BATCH_DELAY", "SIMPLEX_ALLOWED_USERS", "SIMPLEX_ALLOW_ALL_USERS", "SIMPLEX_AUTO_ACCEPT",
        "SIMPLEX_GROUP_ALLOWED", "SIMPLEX_HOME_CHANNEL", "SIMPLEX_HOME_CHANNEL_NAME", "SIMPLEX_WS_URL"}
