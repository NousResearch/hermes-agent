"""An upgrade resets old LSP choices once, not on every startup."""
import json

import pytest

from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.config_migrations import plan_migrations


def test_refused_migration_does_not_save_a_temporary_lsp_choice(tmp_path, monkeypatch):
    from hermes_cli.config import InvalidUserConfigError, read_raw_config, set_config_value

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    original = b"_config_version: 11\nlsp: {enabled: false, install_strategy: auto}\n"
    path.write_bytes(original)
    with pytest.raises(InvalidUserConfigError, match="migrat"):
        set_config_value("lsp.enabled", "true")
    assert path.read_bytes() == original

    set_config_value("lsp.enabled", "false")
    set_config_value("lsp.install_strategy", "manual")
    assert read_raw_config()["_config_version"] == 11
    assert read_raw_config()["lsp"] == {"enabled": False, "install_strategy": "manual"}


@pytest.mark.parametrize("version", [11, 58, 59, 60, None])
def test_lsp_obeys_the_loaded_stamp_even_when_migration_stopped(tmp_path, monkeypatch, version):
    from agent.lsp.manager import LSPService

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    doc = {"lsp": {"enabled": True, "install_strategy": "auto"}}
    if version is not None:
        doc["_config_version"] = version
    (tmp_path / "config.yaml").write_text(json.dumps(doc), encoding="utf-8")
    service = LSPService.create_from_config()
    try:
        status = service.get_status()
        consent = version is None or version >= 60
        assert status["enabled"] is consent
        assert status["install_strategy"] == ("auto" if consent else "manual")
    finally:
        service.shutdown()


def test_lsp_upgrade_requires_fresh_consent(tmp_path, monkeypatch):
    custom = {"ty": {"command": ["my-ty", "server"]}}
    old = {"lsp": {"enabled": True, "install_strategy": "auto", "servers": custom}}
    for version, unstamped in ((59, False), (0, True)):
        updated = plan_migrations(old, version, unversioned=unstamped, target_ver=60).document["lsp"]
        assert updated == {"enabled": False, "install_strategy": "manual", "servers": custom}
    assert DEFAULT_CONFIG["lsp"]["enabled"] is False
    assert plan_migrations(old, 60, target_ver=60).document == old

    from hermes_cli.config import load_config, read_raw_config, save_config
    from hermes_cli.post_update import step_migrate_config

    for route in ("boot", "first-save"):
        home = tmp_path / route
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        (home / "config.yaml").write_text(json.dumps(old), encoding="utf-8")
        if route == "boot":
            assert step_migrate_config()["ok"]
        else:
            save_config(load_config())
        assert read_raw_config()["lsp"] == updated

    from hermes_cli.config import set_config_value

    rejected = tmp_path / "rejected"
    rejected.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(rejected))
    path = rejected / "config.yaml"
    original = b"lsp: {wait_timeout: 5}\n"
    path.write_bytes(original)
    with pytest.raises(SystemExit):
        set_config_value("lsp", "true")
    assert path.read_bytes() == original

    for name, initial in (("fresh", None), ("unstamped", {"lsp": {"install_strategy": "auto"}}),
                          ("previous", {"_config_version": 59, **old})):
        home = tmp_path / name
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        if initial is not None:
            (home / "config.yaml").write_text(json.dumps(initial), encoding="utf-8")
        set_config_value("lsp.enabled", "true")
        assert step_migrate_config()["ok"]
        assert load_config()["lsp"]["enabled"] is True
        assert load_config()["lsp"]["install_strategy"] == "manual"
