"""Fresh config.yaml creation through plugin publication stamps _config_version and runs first-stamp adoption."""
from __future__ import annotations

import pytest

import hermes_yaml
from hermes_cli import post_update
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.config_version_stamp import check_config_version
from hermes_cli.plugins_admission import AdmissionRefused, admit_plugin_set_change
from pm.plugin_inputs import Selection
from tests.pm.test_worker import _current_environment

pytest_plugins = ("tests.pm.test_worker",)


def _latest_version() -> int:
    return int(DEFAULT_CONFIG["_config_version"])


def test_worker_selection_creating_config_stamps_current_version(request, tmp_path, monkeypatch):
    from hermes_cli.left_core_migration import claim_kept_notices

    client = request.getfixturevalue("client")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text(
        "AGENT_BROWSER_ENGINE=lightpanda\nAGENT_BROWSER_PROFILE=rel-profile\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    _current_environment(tmp_path, monkeypatch, [])

    client.sync_venv(explicit=True, plugins=Selection({
        "home": str(home), "enabled": ["plain"], "disabled": [], "extra_dirs": [],
    }))

    doc = hermes_yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert doc["_config_version"] == _latest_version()
    assert doc["plugins"] == {"enabled": ["plain"], "disabled": []}
    assert doc["browser"]["engine"] == "lightpanda"
    assert "user_data_dir" in doc["browser"]
    notices = claim_kept_notices()
    assert len(notices) == 1
    assert "browser.user_data_dir" in notices[0]
    assert check_config_version() == (_latest_version(), _latest_version())
    assert post_update.step_migrate_config() == {"ok": True, "skipped": "up-to-date"}


def test_admit_plugin_set_change_creating_config_stamps_and_adopts_browser_env(request, tmp_path, monkeypatch):
    client = request.getfixturevalue("client")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("AGENT_BROWSER_ENGINE=lightpanda\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _current_environment(tmp_path, monkeypatch, [])
    assert client is not None

    admit_plugin_set_change({"plain"}, set(), active_plugins_dir=home / "plugins")

    doc = hermes_yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert doc["_config_version"] == _latest_version()
    assert doc["plugins"] == {"enabled": ["plain"], "disabled": []}
    assert doc["browser"] == {"engine": "lightpanda"}
    assert check_config_version() == (_latest_version(), _latest_version())
    assert post_update.step_migrate_config() == {"ok": True, "skipped": "up-to-date"}


def test_admit_plugin_set_change_refusal_leaves_no_config_or_notices(request, tmp_path, monkeypatch):
    client = request.getfixturevalue("client")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("AGENT_BROWSER_PROFILE=rel-profile\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _current_environment(tmp_path, monkeypatch, [])
    assert client is not None

    with pytest.raises(AdmissionRefused):
        admit_plugin_set_change({"plain"}, set(), active_plugins_dir=home / "plugins", expected_config="stale-digest")

    assert not (home / "config.yaml").exists()
    assert not (home / "cache" / "left-core-notices.jsonl").exists()


def test_admit_plugin_set_change_omitting_expected_config_races_cleanly_on_peer_create(
    request, tmp_path, monkeypatch,
):
    from hermes_cli import config_version_stamp
    from hermes_cli.plugins_admission import SelectionRaced

    client = request.getfixturevalue("client")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("AGENT_BROWSER_PROFILE=rel-profile\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _current_environment(tmp_path, monkeypatch, [])
    assert client is not None

    real_stamp = config_version_stamp.stamp_new_config

    def _race_peer_create(target_home, cfg, *, pinned_out=None):
        result = real_stamp(target_home, cfg, pinned_out=pinned_out)
        (home / "config.yaml").write_text("_config_version: 50\nmodel:\n  default: peer\n", encoding="utf-8")
        return result

    monkeypatch.setattr(config_version_stamp, "stamp_new_config", _race_peer_create)

    with pytest.raises(SelectionRaced):
        admit_plugin_set_change({"plain"}, set(), active_plugins_dir=home / "plugins")

    doc = hermes_yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert doc == {"_config_version": 50, "model": {"default": "peer"}}
    assert not (home / "cache" / "left-core-notices.jsonl").exists()


@pytest.mark.parametrize(
    ("initial", "expected_version"),
    [
        ("plugins:\n  enabled: [old]\n", None),
        ("_config_version: 50\nplugins:\n  enabled: [old]\n", 50),
    ],
)
def test_admit_plugin_set_change_preserves_existing_config_version(
    request, tmp_path, monkeypatch, initial, expected_version,
):
    client = request.getfixturevalue("client")
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(initial, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    _current_environment(tmp_path, monkeypatch, [])
    assert client is not None

    admit_plugin_set_change({"plain"}, {"old"}, active_plugins_dir=home / "plugins")

    doc = hermes_yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert doc.get("_config_version") == expected_version
    assert doc["plugins"] == {"enabled": ["plain"], "disabled": ["old"]}


def test_concurrent_config_creation_during_publication_preserves_peer_file(tmp_path, monkeypatch):
    from hermes_cli.runtime_state import finish_publication, runtime_lock
    from pm import paths
    from pm.publication import PluginSelection, SelectionChanged

    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(paths, "repo_root", lambda: repo)

    payload = {
        "home": str(home),
        "enabled": ["google"],
        "disabled": [],
        "created_config": {"_config_version": _latest_version(), "browser": {"engine": "lightpanda"}},
    }
    with runtime_lock(repo):
        change = PluginSelection(payload)
        (home / "config.yaml").write_text("telemetry:\n  shared_metrics:\n    prompted: true\n", encoding="utf-8")
        with pytest.raises(SelectionChanged):
            change.publish(repo)
        retry = PluginSelection(payload)
        retry.publish(repo)
        finish_publication(repo)

    doc = hermes_yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert doc["plugins"] == {"enabled": ["google"], "disabled": []}
    assert doc["telemetry"] == {"shared_metrics": {"prompted": True}}
    assert "_config_version" not in doc
    assert "browser" not in doc


def test_publish_does_not_overwrite_peer_created_after_journal_write(tmp_path, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import paths, publication
    from pm.environments import install_state_dir
    from pm.publication import PluginSelection, SelectionChanged

    home = tmp_path / "home"
    home.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(paths, "repo_root", lambda: repo)

    peer_bytes = b"_config_version: 50\nonboarding:\n  run: true\n"
    real_write = publication.durable_write_bytes

    def _race_after_journal(path, data):
        real_write(path, data)
        if path.name == "publication.json":
            (home / "config.yaml").write_bytes(peer_bytes)

    monkeypatch.setattr(publication, "durable_write_bytes", _race_after_journal)

    with runtime_lock(repo):
        change = PluginSelection({
            "home": str(home),
            "enabled": ["google"],
            "disabled": [],
            "created_config": {"_config_version": _latest_version()},
        })
        with pytest.raises(SelectionChanged):
            change.publish(repo)

    assert (home / "config.yaml").read_bytes() == peer_bytes
    assert not (install_state_dir(repo) / "publication.json").exists()


def test_plugin_selection_without_created_config_refuses_fresh_creation(tmp_path, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import paths
    from pm.publication import PluginSelection, SelectionChanged

    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("AGENT_BROWSER_ENGINE=lightpanda\n", encoding="utf-8")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(paths, "repo_root", lambda: repo)

    with runtime_lock(repo), pytest.raises(SelectionChanged):
        PluginSelection({"home": str(home), "enabled": ["google"], "disabled": []}).publish(repo)

    assert not (home / "config.yaml").exists()


@pytest.mark.platforms("posix")
def test_publish_refuses_dangling_symlink_without_writing_journal_or_target(tmp_path, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import paths
    from pm.environments import install_state_dir
    from pm.publication import PluginSelection

    home = tmp_path / "home"
    home.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "config.yaml"
    link = home / "config.yaml"
    link.symlink_to(target)
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(paths, "repo_root", lambda: repo)

    with runtime_lock(repo):
        change = PluginSelection({
            "home": str(home),
            "enabled": ["google"],
            "disabled": [],
            "created_config": {"_config_version": _latest_version()},
        })
        with pytest.raises(ValueError, match="dangling symlink"):
            change.publish(repo)

    assert link.is_symlink()
    assert not target.exists()
    assert not (install_state_dir(repo) / "publication.json").exists()


@pytest.mark.platforms("posix")
def test_publish_refuses_dangling_home_symlink_without_writing_journal(tmp_path, monkeypatch):
    """The resolved home hides a home that is itself a dangling symlink;
    fresh publication must refuse before writing journal or target."""
    from hermes_cli.runtime_state import runtime_lock
    from pm import paths
    from pm.environments import install_state_dir
    from pm.publication import PluginSelection

    home = tmp_path / "home"
    home.mkdir()
    link_home = home / "linked-home"
    link_home.symlink_to(home / "missing-home")
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(paths, "repo_root", lambda: repo)

    with runtime_lock(repo):
        change = PluginSelection({
            "home": str(link_home),
            "enabled": ["google"],
            "disabled": [],
            "created_config": {"_config_version": _latest_version()},
        })
        with pytest.raises(ValueError, match="dangling home symlink"):
            change.publish(repo)

    assert not (home / "missing-home").exists()
    assert not (install_state_dir(repo) / "publication.json").exists()
