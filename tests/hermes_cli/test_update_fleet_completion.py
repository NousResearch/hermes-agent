"""SQLite completion and fleet verification remain independent update outcomes."""

import json

import pytest

from hermes_cli import update_cmd, update_cmd_fleet, update_cmd_fleet_verify as fleet_verify, update_cmd_maint, update_receipt
from hermes_constants import get_hermes_home


@pytest.mark.parametrize(
    "update_complete,state,migration_warning",
    [
        (True, "current", None),
        (True, "current", "Profiles default and example share a Telegram bot token."),
        (False, "current", None),
        (True, "stale", None),
        (True, "down", None),
        (True, None, None),
    ],
)
def test_fleet_completion_preserves_runtime_verdict_and_restart_obligation(
    update_complete, state, migration_warning, monkeypatch,
):
    refreshed, migrated = [], []
    snapshot = [{"profile": "default", "pid": 1234, "state": state}] if state else []
    restart = update_cmd_fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[1234],
        restarted_services=["hermes-gateway"], failed_or_stale_units=[],
        relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(
        update_cmd_maint, "_refresh_dashboard_after_update",
        lambda **kwargs: refreshed.append(kwargs),
    )
    monkeypatch.setattr(update_receipt, "_code_identity", lambda **kwargs: {})

    def migrate(**_):
        migrated.append(True)
        return migration_warning

    monkeypatch.setattr("hermes_cli.gateway_migrate.maybe_auto_migrate_after_update", migrate)

    def collect(outcome, rows_expected, *, expected_profiles):
        assert outcome is restart
        assert rows_expected is True
        assert expected_profiles is None
        return snapshot

    monkeypatch.setattr(fleet_verify, "_collect_fleet_snapshot", collect)
    update_cmd_fleet._write_fleet_restart_pending_marker()
    assert update_cmd_fleet._fleet_restart_obligation_armed()
    healthy = update_complete and state == "current"
    with update_receipt.update_receipt_scope():
        update_receipt.begin_update_receipt()
        # Contract C3: neither verdict fails the committed update any more (was SystemExit(1)).
        fleet_verify._verify_fleet_after_update(
            restart, _pre_update_plan=None, _windows_gateway_resume=None,
            update_complete=update_complete,
        )

    for pointer in ("latest-update.json", "latest.json"):
        receipt = json.loads((get_hermes_home() / "logs/update_receipts" / pointer).read_text())
        # Was "partial" when not healthy: the run is a success; an owed fleet restart is a follow-up.
        assert receipt["outcome"] == "success"
        followups = {item["step"]: item["reason"] for item in receipt.get("followups", [])}
        if migration_warning:
            assert followups == {"gateway_migration": migration_warning}
        else:
            assert list(followups) == ([] if state == "current" else ["gateway_restart"])
        assert receipt["fleet"] == snapshot
    # The two verdicts stay independent: only the fleet keeps the restart obligation armed.
    assert restart.incomplete is (state != "current")
    assert update_cmd_fleet._fleet_restart_obligation_armed() is (state != "current")
    assert migrated == ([True] if healthy else [])
    assert refreshed == [{"already_restarted_units": {"hermes-gateway"}}]
