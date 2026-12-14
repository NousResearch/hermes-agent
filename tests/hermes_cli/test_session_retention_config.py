"""Both maintenance entrypoints consume the same opt-in automation retention settings."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("cfg", [{}, {"auto_prune": False}, {"source_retention_days": {}},
                                {"source_retention_days": {"telegram": 1}},
                                {"source_retention_days": {"cron": 0}}])
def test_disabled_settings_do_not_open_gateway_maintenance(cfg, monkeypatch):
    from gateway.run import _housekeeping_state_db_maintenance
    from hermes_cli.session_retention_config import auto_prune_kwargs

    open_persistence = MagicMock()
    monkeypatch.setattr("persistence_assembly.open_persistence", open_persistence)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"sessions": cfg})
    assert auto_prune_kwargs(cfg) is None
    _housekeeping_state_db_maintenance()
    open_persistence.assert_not_called()


@pytest.mark.parametrize("surface", ["cli", "gateway"])
def test_real_config_loader_forwards_source_only_kwargs(tmp_path, monkeypatch, surface):
    from hermes_cli.config import load_config

    (tmp_path / "config.yaml").write_text(
        "sessions:\n  auto_prune: false\n  source_retention_days: {cron: 30, subagent: 14}\n"
        "  min_vacuum_interval_days: 17\n")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)
    assert load_config()["sessions"]["source_retention_days"] == {"cron": 30, "subagent": 14}
    if surface == "cli":
        from hermes_cli.cli_auto_maintenance import _run_state_db_auto_maintenance
        db = MagicMock()
        db.get_meta.return_value = "already-done"
        _run_state_db_auto_maintenance(db)
        db.maybe_auto_prune_and_vacuum.assert_called_once_with(
            retention_days=90, min_interval_hours=24, min_vacuum_interval_days=17, vacuum=True,
            global_prune=False, source_retention_days={"cron": 30, "subagent": 14},
            sessions_dir=tmp_path / "sessions")
    else:
        from gateway.run import _housekeeping_state_db_maintenance
        scope = SimpleNamespace(profile_dir=tmp_path)
        store = MagicMock()
        admin = MagicMock()
        run_prune = MagicMock()
        monkeypatch.setattr("gateway.run.get_hermes_home", lambda: tmp_path)
        monkeypatch.setattr("persistence_assembly.profile_scope", lambda: scope)
        monkeypatch.setattr("persistence_assembly.open_persistence", lambda *_a, **_k: store)
        monkeypatch.setattr("persistence_assembly.open_store_admin", lambda *_a, **_k: admin)
        monkeypatch.setattr("gateway.session_ingress_media.native_inputs_root", lambda: tmp_path / "media")
        monkeypatch.setattr("session_retention.run_auto_prune_and_vacuum", run_prune)
        _housekeeping_state_db_maintenance((tmp_path, tmp_path / "transcripts"))
        store.close.assert_called_once_with()
        run_prune.assert_called_once_with(
            store, admin, store_home=tmp_path, media_root=str(tmp_path / "media"),
            retention_days=90, min_interval_hours=24, min_vacuum_interval_days=17, vacuum=True,
            global_prune=False, source_retention_days={"cron": 30, "subagent": 14},
            sessions_dir=tmp_path / "transcripts")


@pytest.mark.parametrize("raw", [None, [], "banana", {"cron": -1}, {"cron": "bad"},
                                {"cron": float("nan")}, {"cron": float("inf")}, {"cron": True}])
def test_invalid_retention_is_off(raw):
    from hermes_cli.session_retention_config import auto_prune_kwargs
    assert auto_prune_kwargs({"source_retention_days": raw}) is None


def test_source_map_does_not_enable_global_prune_or_change_defaults():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.session_retention_config import auto_prune_kwargs
    assert DEFAULT_CONFIG["sessions"]["source_retention_days"] == {}
    assert auto_prune_kwargs(DEFAULT_CONFIG["sessions"]) is None
    kwargs = auto_prune_kwargs({"auto_prune": True, "source_retention_days": {"cron": 30}})
    assert kwargs["global_prune"] is True
    assert kwargs["source_retention_days"] == {"cron": 30}


@pytest.mark.parametrize("global_prune", [False, True])
def test_bad_global_retention_cannot_stop_gateway_archive(tmp_path, monkeypatch, global_prune):
    from gateway.run import _housekeeping_state_db_maintenance

    cfg = {"auto_prune": global_prune, "retention_days": "90d", "auto_archive": True,
           "source_retention_days": {"cron": 30}}
    scope = SimpleNamespace(profile_dir=tmp_path)
    store = MagicMock()
    admin = MagicMock()
    run_archive = MagicMock()
    run_prune = MagicMock()
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"sessions": cfg})
    monkeypatch.setattr("persistence_assembly.profile_scope", lambda: scope)
    monkeypatch.setattr("persistence_assembly.open_persistence", lambda *_a, **_k: store)
    monkeypatch.setattr("persistence_assembly.open_store_admin", lambda *_a, **_k: admin)
    monkeypatch.setattr("gateway.session_ingress_media.native_inputs_root", lambda: tmp_path / "media")
    monkeypatch.setattr("session_retention.run_auto_archive", run_archive)
    monkeypatch.setattr("session_retention.run_auto_prune_and_vacuum", run_prune)
    if global_prune:
        with pytest.raises(ValueError):
            _housekeeping_state_db_maintenance()
    else:
        _housekeeping_state_db_maintenance()
        run_prune.assert_called_once()
        assert run_prune.call_args.kwargs["retention_days"] == 90
        assert run_prune.call_args.kwargs["global_prune"] is False
    run_archive.assert_called_once()
    store.close.assert_called_once_with()


def test_builder_never_warns_about_rejected_sources(caplog):
    from hermes_cli.session_retention_config import auto_prune_kwargs

    assert auto_prune_kwargs({"source_retention_days": {"telegram": 30}}) is None
    assert not caplog.records
