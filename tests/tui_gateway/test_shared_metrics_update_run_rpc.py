"""shared_metrics.update_run: Desktop reports a packaged self-update as bounded kind=desktop dims only."""

from __future__ import annotations

from hermes_cli.observability import relay_shared_metrics
from hermes_cli.observability import shared_metrics_contract as contract
from tui_gateway import server


def test_desktop_update_run_is_bounded_and_never_carries_raw_text(monkeypatch):
    rows: list[tuple[str, dict]] = []
    monkeypatch.setattr(relay_shared_metrics, "enabled", lambda: True)
    monkeypatch.setattr(relay_shared_metrics, "record_process_mark", lambda mark, data: rows.append((mark, data)))

    response = server.handle_request({"jsonrpc": "2.0", "id": "r1", "method": "shared_metrics.update_run", "params": {
        "outcome": "failed", "failed_stage": "ENOENT: /Users/alice/Library/Caches/update.zip",
        "mechanism": "electron-updater", "duration_ms": 400_000, "from_commit_date": 0,
    }})

    assert response["result"] == {"ok": True}
    assert rows == [(contract.UPDATE_RUN_MARK, {
        "apply_mode": "package", "duration_bucket": "5m_to_15m", "failed_stage": "other",
        "from_version_age_bucket": "gte_90d", "kind": "desktop", "outcome": "failed", "failure_class": "unknown",
    })]
    assert contract.counter_dimensions_are_valid(contract.UPDATE_RUN_METRIC, rows[0][1])


def test_desktop_update_run_keeps_a_known_failure_class_and_drops_anything_else(monkeypatch):
    rows: list[dict] = []
    monkeypatch.setattr(relay_shared_metrics, "enabled", lambda: True)
    monkeypatch.setattr(relay_shared_metrics, "record_process_mark", lambda _mark, data: rows.append(data))

    def report(outcome, failure_class):
        response = server.handle_request({"jsonrpc": "2.0", "id": "r1", "method": "shared_metrics.update_run", "params": {
            "outcome": outcome, "failed_stage": "apply", "failure_class": failure_class,
            "mechanism": "microsoft-store", "duration_ms": 1000,
        }})
        assert response["result"] == {"ok": True}
        assert contract.counter_dimensions_are_valid(contract.UPDATE_RUN_METRIC, rows[-1])
        return rows[-1]["failure_class"]

    assert report("failed", "background_work_running") == "background_work_running"
    assert report("failed", "canceled") == "canceled"
    assert report("failed", "ENOENT: /Users/alice/update.zip") == "unknown"
    assert report("failed", "none") == "unknown"
    assert report("failed", None) == "unknown"
    assert report("success", "canceled") == "none"
