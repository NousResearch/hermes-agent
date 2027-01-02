"""The CLI and the execution backend must agree about the active Daytona profile."""

import json
from types import SimpleNamespace

import pytest

from hermes_cli import config, config_show, doctor_tools, setup, setup_terminal, status
from hermes_cli.terminal_env import DaytonaSettings, configured_terminal_env, resolve_terminal_env


@pytest.fixture()
def profile(monkeypatch, tmp_path):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("DAYTONA_API_KEY", "private-api-key")
    monkeypatch.delenv("TERMINAL_ENV", raising=False)

    def write(**settings):
        data = {"terminal": {"backend": "daytona", **settings}}
        (home / "config.yaml").write_text(json.dumps(data), encoding="utf-8")
        return config.load_config()

    return write


def test_snapshot_diagnostics_follow_config_without_printing_credentials(profile, monkeypatch, capsys):
    monkeypatch.setenv("TERMINAL_DAYTONA_CREATE_MODE", "image")
    monkeypatch.setenv("TERMINAL_DAYTONA_SNAPSHOT", "stale")
    cfg = profile(daytona_create_mode="snapshot", daytona_snapshot="prepared", daytona_image="unused-image",
                  daytona_language="TypeScript", daytona_name_scope="profile", daytona_name_prefix="dev",
                  daytona_volume_mounts=[{"volume_id": "vol-1", "mount_path": "/workspace"}],
                  daytona_auto_stop_interval=12, daytona_auto_archive_interval=60, daytona_auto_delete_interval=90,
                  daytona_network_block_all=True, daytona_env_vars={"TOKEN": "private-value"},
                  daytona_labels={"internal": "private-label"}, container_disk=51200)
    config_show._show_terminal_section(cfg)
    shown = capsys.readouterr().out
    status._render_terminal(SimpleNamespace(config=cfg))
    rendered = capsys.readouterr().out
    doctor_tools._check_terminal_backend(False)
    diagnostic = capsys.readouterr().out
    for output in [shown, rendered]:
        assert "Snapshot:" in output and "prepared" in output
        assert "unused-image" not in output and "stale" not in output
    for value in ["typescript", "profile", "dev", "12 min", "60 min", "90 min", "block all"]:
        assert value in rendered
    assert "Volumes:      1" in rendered and "Sync CWD:     disabled" in rendered
    assert "Daytona snapshot mode" in diagnostic and "10 GiB" not in diagnostic
    for hidden in ["private-api-key", "private-value", "private-label"]:
        assert hidden not in shown + rendered + diagnostic


@pytest.mark.parametrize("explicit_disk", [False, True])
def test_image_settings_and_disk_warning(profile, capsys, explicit_disk):
    cfg = profile(daytona_image="dev:latest", daytona_snapshot="unused-snapshot", daytona_gpu=1,
                  **({"container_disk": 51200} if explicit_disk else {}))
    config_show._show_terminal_section(cfg)
    status._render_terminal(SimpleNamespace(config=cfg))
    doctor_tools._check_terminal_backend(False)
    out = capsys.readouterr().out
    assert out.count("dev:latest") == 2 and "unused-snapshot" not in out
    assert "deleted on stop" in out
    assert ("10 GiB" in out) == explicit_disk


@pytest.mark.parametrize(("settings", "key"), [
    ({"daytona_create_mode": "snapshot"}, "daytona_snapshot"),
    ({"daytona_create_mode": "auto"}, "daytona_create_mode"),
    ({"daytona_name_scope": "unknown"}, "daytona_name_scope"),
    ({"daytona_language": "bash"}, "daytona_language"),
    ({"daytona_labels": ["private-payload"]}, "daytona_labels"),
    ({"daytona_env_vars": "private-payload"}, "daytona_env_vars"),
    ({"daytona_volume_mounts": [{"mount_path": "/data"}]}, "daytona_volume_mounts"),
    ({"daytona_auto_stop_interval": -1}, "daytona_auto_stop_interval"),
    ({"daytona_sync_cwd": True}, "daytona_sync_cwd_source"),
    ({"daytona_sync_cwd": True, "daytona_sync_cwd_source": "src",
      "daytona_volume_mounts": [{"volume_id": "vol", "mount_path": "/workspace"}]}, "daytona_sync_cwd"),
])
def test_invalid_config_is_actionable_and_redacted(profile, capsys, settings, key):
    cfg = profile(**settings)
    status._render_terminal(SimpleNamespace(config=cfg))
    output = capsys.readouterr().out
    finding = doctor_tools._check_terminal_backend(False)
    assert key in output and "Config error" in output
    assert any(key in issue for issue in finding.issues)
    assert "private-payload" not in output + capsys.readouterr().out + str(finding.issues)


def test_doctor_checks_the_explicit_source_without_uploading(profile, tmp_path, capsys):
    source = tmp_path / "missing"
    profile(daytona_sync_cwd=True, daytona_sync_cwd_source=str(source))
    finding = doctor_tools._check_terminal_backend(False)
    assert any("daytona_sync_cwd_source" in issue for issue in finding.issues)
    assert "existing directory" in capsys.readouterr().out
    source.mkdir()
    doctor_tools._check_terminal_backend(False)
    assert "Daytona image mode" in capsys.readouterr().out


def test_doctor_reports_an_unresolvable_project_without_echoing_the_source(profile, capsys):
    profile(daytona_sync_cwd=True, daytona_sync_cwd_source="~nonexistent-hermes-user/private-payload")
    finding = doctor_tools._check_terminal_backend(False)
    assert any("daytona_sync_cwd_source" in issue for issue in finding.issues)
    assert "private-payload" not in capsys.readouterr().out


@pytest.mark.parametrize(("key", "value"), [
    ("labels", {"team": "agents", "env": "dev"}), ("env_vars", {"MODE": "test"}),
    ("volume_mounts", [{"volume_id": "vol-1", "mount_path": "/data", "subpath": "project"}]),
])
def test_config_set_round_trips_structured_settings(profile, key, value):
    profile()
    config.set_config_value(f"terminal.daytona_{key}", json.dumps(value))
    assert config.read_raw_config()["terminal"][f"daytona_{key}"] == value
    assert f"TERMINAL_DAYTONA_{key.upper()}" not in config.load_env()
    resolved = configured_terminal_env()
    assert resolved.sources[f"TERMINAL_DAYTONA_{key.upper()}"] == "config"
    settings = DaytonaSettings.from_env(resolved.values.get)
    assert getattr(settings, key) == value


def test_removing_upload_settings_from_yaml_revokes_the_opt_in(profile, tmp_path):
    profile()
    config.set_config_value("terminal.daytona_sync_cwd_source", str(tmp_path / "project"))
    config.set_config_value("terminal.daytona_sync_cwd", "true")
    assert DaytonaSettings.from_env(configured_terminal_env().values.get).sync_cwd

    # Edit config.yaml directly, then resolve a fresh process from the two files on disk.
    profile()
    fresh = resolve_terminal_env(raw_terminal=config.read_raw_config()["terminal"], base_env=config.load_env())
    settings = DaytonaSettings.from_env(fresh.values.get)
    assert not settings.sync_cwd and not settings.sync_cwd_source


@pytest.mark.parametrize("mode", ["image", "snapshot"])
def test_setup_prompts_for_resources_only_for_images(mode, monkeypatch):
    data = {"terminal": {"backend": "daytona", "daytona_create_mode": mode, "daytona_name_scope": "profile",
                         "daytona_language": "javascript", "daytona_auto_stop_interval": 15}}
    questions = []
    answers = iter(["", "prepared"])

    def prompt(question, default=""):
        questions.append(question)
        if "Snapshot name" in question:
            return next(answers)
        if "Sandbox image" in question:
            return "team/project:dev"
        return default

    monkeypatch.setattr(setup_terminal, "_ensure_sdk", lambda extra: None)
    monkeypatch.setattr(setup, "get_env_value", lambda key: "existing-key")
    monkeypatch.setattr(setup, "prompt_choice", lambda question, choices, default: default)
    monkeypatch.setattr(setup, "prompt_yes_no", lambda question, default: default)
    monkeypatch.setattr(setup, "prompt", prompt)
    setup_terminal._setup_backend_daytona(data)
    terminal = data["terminal"]
    assert terminal["daytona_language"] == "javascript" and terminal["daytona_name_scope"] == "profile"
    assert terminal["daytona_auto_stop_interval"] == 15
    assert not terminal.get("daytona_sync_cwd")
    if mode == "snapshot":
        assert terminal["daytona_snapshot"] == "prepared" and "daytona_image" not in terminal
        assert not any("image" in question or "CPU" in question or "GPU" in question for question in questions)
        assert not any(k.startswith("container_") for k in terminal)
    else:
        assert terminal["daytona_image"] == "team/project:dev" and "daytona_snapshot" not in terminal
        assert terminal["container_cpu"] == 1 and terminal["daytona_gpu"] == 0
        assert terminal["container_memory"] == 5120 and terminal["container_disk"] == 10240
