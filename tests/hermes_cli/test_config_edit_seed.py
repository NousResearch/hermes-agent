"""Every writer that seeds or first-configures config.yaml must leave each messaging platform's display defaults
alone (#121230). The gateway loader merges no DEFAULT_CONFIG, so any written global ``display.<key>`` beats every
platform tier (e.g. Telegram/Slack tool_progress ``off`` -> ``all``, QQBot show_reasoning ``False`` -> ``True``)."""
import os
import shutil

import pytest

from tests.gateway.test_display_config import assert_keeps_platform_display_defaults


def _config_edit(tmp_path, monkeypatch, cfg, *, template):
    """`hermes config edit` on a home with no config.yaml (seeds via seed_config_file, like `doctor --fix`)."""
    monkeypatch.setenv("EDITOR", "true")
    monkeypatch.setattr(cfg.subprocess, "run", lambda *a, **k: None)
    if not template:
        monkeypatch.setattr(cfg, "get_project_root", lambda: tmp_path / "no-checkout")
    from hermes_cli.config_edit import edit_config
    edit_config()


def _setup_agent_enter(tmp_path, monkeypatch, cfg):
    """`hermes setup agent` on a fresh home, pressing Enter (the offered default) on every prompt."""
    from hermes_cli import setup

    monkeypatch.setattr(setup, "prompt", lambda question, default=None, *a, **k: default or "")
    monkeypatch.setattr(setup, "prompt_yes_no", lambda *a, **k: False)
    setup.setup_agent_settings(cfg.load_config())


def _apply_default_agent_settings(tmp_path, monkeypatch, cfg):
    """Quick and full first-time setup."""
    from hermes_cli.setup import _apply_default_agent_settings

    _apply_default_agent_settings(cfg.load_config())


def _blank_slate(tmp_path, monkeypatch, cfg):
    from hermes_cli.setup_quick import _blank_slate_minimize_config

    config = cfg.load_config()
    _blank_slate_minimize_config(config)
    cfg.save_config(config)


def _doctor_fix(tmp_path, monkeypatch, cfg):
    """`hermes doctor --fix` on a home with no config.yaml: the real config-file check, fix enabled."""
    from hermes_cli import doctor
    from hermes_cli.doctor_config import _check_config_file

    root = tmp_path / "checkout"  # only the template, so a stray cli-config.yaml cannot short-circuit the seed
    root.mkdir()
    shutil.copy2(cfg.get_project_root() / "cli-config.yaml.example", root / "cli-config.yaml.example")
    home = cfg.get_hermes_home()
    monkeypatch.setattr(doctor, "HERMES_HOME", home)
    monkeypatch.setattr(doctor, "PROJECT_ROOT", root)
    assert _check_config_file(True).fixed == 1
    if os.name == "posix":
        assert (home / "config.yaml").stat().st_mode & 0o777 == 0o600


SEEDERS = {
    "config-edit-template": lambda *a: _config_edit(*a, template=True),
    "config-edit-no-template": lambda *a: _config_edit(*a, template=False),
    "setup-agent-enter": _setup_agent_enter,
    "apply-default-agent-settings": _apply_default_agent_settings,
    "blank-slate": _blank_slate,
    "doctor-fix": _doctor_fix,
}


@pytest.mark.parametrize("seeder", list(SEEDERS))
def test_every_seeder_keeps_every_platform_display_default(tmp_path, monkeypatch, seeder):
    import hermes_cli.config as cfg
    from gateway.run import _load_gateway_config

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    SEEDERS[seeder](tmp_path, monkeypatch, cfg)

    config_path = home / "config.yaml"
    assert config_path.exists()  # the resolution checks below would pass on a missing file
    assert_keeps_platform_display_defaults(_load_gateway_config(config_path))


def test_config_edit_refusal_without_a_config_file_exits_nonzero(tmp_path, monkeypatch, capsys):
    """A backend with no local file (Remote Config) refuses `config edit` with rc 1, so a script
    cannot read the refusal as a successful edit (teknium1 P3 on #122509)."""
    import hermes_cli.config as cfg

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "is_managed", lambda: False)
    monkeypatch.setattr(cfg, "supports_file_tooling", lambda: False)
    monkeypatch.setattr(cfg.subprocess, "run", lambda *a, **k: pytest.fail("no editor may open"))
    from hermes_cli.config_edit import edit_config

    with pytest.raises(SystemExit) as exc:
        edit_config()
    assert exc.value.code == 1
    assert "hermes config set" in capsys.readouterr().err
    assert not (tmp_path / "config.yaml").exists()


def test_template_seeded_config_keeps_the_update_backup_default(tmp_path, monkeypatch):
    from argparse import Namespace

    import hermes_cli.config as cfg
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.update_cmd_maint import _resolve_pre_update_backup_mode

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert cfg.seed_config_file(home / "config.yaml")

    assert _resolve_pre_update_backup_mode(Namespace(no_backup=False, backup=False)) == \
        DEFAULT_CONFIG["updates"]["pre_update_backup"]


def test_template_seeded_config_changes_no_shipped_default_but_the_model(tmp_path, monkeypatch):
    """The install template seeds the starter model and nothing else off DEFAULT_CONFIG: a value it
    sets beyond that (agent.max_turns: 500 capped every new install) silently becomes every new
    install's default."""
    import hermes_yaml as yaml

    import hermes_cli.config as cfg
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.observability.shared_metrics_config_off_default import off_default_settings

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert cfg.seed_config_file(home / "config.yaml")

    seeded = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert {row["setting"].split(".")[0] for row in off_default_settings(seeded)} <= {"model"}
    assert cfg.load_config()["agent"]["max_turns"] == DEFAULT_CONFIG["agent"]["max_turns"]

