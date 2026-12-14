"""#110589 — per-source retention overrides for the auto-prune sweep.

``sessions.source_retention_days`` (``{source: days}`` in config.yaml) ages an
automation-heavy source class (e.g. ``cron``) out faster than the global
``retention_days`` without touching human history. Overrides only tighten: the
global pass has already run, so a source cannot be kept longer than the default.
Unset/invalid maps leave the sweep byte-for-byte unchanged (#110589 back-compat).
"""

from __future__ import annotations

import time

from hermes_cli.config import load_config_readonly
from persistence import SessionId
from session_retention import run_auto_prune_and_vacuum
from tests.contracts._scopes import MEDIA_ROOT

_DAY = 86400.0


def _seed(store, sid: str, source: str, age_days: float) -> None:
    started = time.time() - age_days * _DAY
    reason = "cron_complete" if source == "cron" else "done"
    result = store.maintenance.import_sessions([{
        "id": sid, "source": source, "started_at": started, "ended_at": started + 10,
        "end_reason": reason, "model": "model-a", "messages": [],
    }])
    assert result.ok


def _write_config(home, map_yaml: str) -> None:
    (home / "config.yaml").write_text(f"sessions:\n  source_retention_days:\n{map_yaml}")


def _prune(store, scope, **kwargs):
    return run_auto_prune_and_vacuum(
        store, None, store_home=scope.profile_dir, media_root=MEDIA_ROOT,
        retention_days=90, min_interval_hours=0, vacuum=False, **kwargs,
    )


def test_cron_override_ages_cron_not_human(backend, scope_a, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = backend.open(scope_a)
    _seed(store, "cron-old", "cron", 60)
    _seed(store, "cron-recent", "cron", 10)
    _seed(store, "human-old", "whatsapp", 60)

    _write_config(tmp_path, "    cron: 30\n    whatsapp: 30\n")
    result = _prune(
        store, scope_a,
        source_retention_days=load_config_readonly().get("sessions", {}).get("source_retention_days"),
    )

    assert store.sessions.get(SessionId("cron-old")) is None, "cron rows past the 30d override must prune"
    assert store.sessions.get(SessionId("cron-recent")) is not None
    assert store.sessions.get(SessionId("human-old")) is not None, "human history keeps the global window"
    assert result["pruned"] >= 1


def test_no_map_keeps_global_behavior(backend, scope_a, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = backend.open(scope_a)
    _seed(store, "cron-old", "cron", 60)
    _seed(store, "human-old", "whatsapp", 60)

    # No config file at all.
    result = _prune(
        store, scope_a,
        source_retention_days=load_config_readonly().get("sessions", {}).get("source_retention_days"),
    )

    assert store.sessions.get(SessionId("cron-old")) is not None
    assert store.sessions.get(SessionId("human-old")) is not None
    assert result["pruned"] == 0


def test_invalid_map_is_ignored(backend, scope_a, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = backend.open(scope_a)
    _seed(store, "cron-old", "cron", 60)

    (tmp_path / "config.yaml").write_text("sessions:\n  source_retention_days: banana\n")
    result = _prune(
        store, scope_a,
        source_retention_days=load_config_readonly().get("sessions", {}).get("source_retention_days"),
    )

    assert store.sessions.get(SessionId("cron-old")) is not None
    assert result["pruned"] == 0


def test_global_pass_still_applies_to_unmapped_sources(backend, scope_a, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    store = backend.open(scope_a)
    _seed(store, "cron-old", "cron", 200)
    _seed(store, "human-older", "whatsapp", 200)
    _seed(store, "human-recent", "whatsapp", 50)

    _write_config(tmp_path, "    cron: 30\n")
    _prune(
        store, scope_a,
        source_retention_days=load_config_readonly().get("sessions", {}).get("source_retention_days"),
    )

    # >90d rows go via the global pass regardless of the map; <90d unmapped stay.
    assert store.sessions.get(SessionId("cron-old")) is None
    assert store.sessions.get(SessionId("human-older")) is None
    assert store.sessions.get(SessionId("human-recent")) is not None
