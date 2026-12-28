"""Regression for #93406 — post-update fleet version check must fail closed.

``collect_fleet_versions()`` swallows every probe failure via
``logger.debug()`` and ``print_fleet_version_matrix([])`` early-returns
``False``, so an empty fleet snapshot used to read as "healthy fleet" and
``hermes update`` exited 0 with zero rows — even when a gateway was
verifiably live before the update.

The first guard (PR #93410) keyed on ``(restarted_services or killed_pids)``,
which never fires on Windows: ``_pause_windows_gateways_for_update`` /
``_resume_windows_gateways_after_update`` populate neither list.  The fix
hoists the "should the probe have produced rows?" decision into
``_fleet_probe_expected_runtimes`` and keys it on the ROW-CAPABLE pre-update
liveness signals: restart-phase bookkeeping, the pre-restart PID snapshot,
and the gateway-kind records in the pre-update plan inventory (the plan's
serve/dashboard records are row-incapable for this probe, #97332).  The
Windows pause/resume token is deliberately NOT a signal — it is bookkeeping,
not a runtime inventory, and its entries have no corresponding
``collect_fleet_versions()`` rows (see
``test_update_fleet_probe_resume_token.py``).  The same condition gates the
2.0s settle sleep.
"""

from __future__ import annotations

import json
import types

import pytest

from hermes_cli.main import _fleet_probe_expected_runtimes
from hermes_cli.update_inventory import RuntimeRecord


def _plan(runtimes):
    return types.SimpleNamespace(runtimes=runtimes)


class TestCallSiteWiring:
    @pytest.mark.parametrize("had_gateway, restarted", [(False, []), (True, []), (False, ["hermes-dashboard"])],
                             ids=["idle", "plan-saw-gateway", "restarted-only-a-dashboard-unit"])
    def test_empty_probe_settles_and_fails_only_when_rows_expected(self, monkeypatch, tmp_path, capsys, had_gateway,
                                                                   restarted):
        import json
        from hermes_cli import main, update_cmd, update_cmd_fleet as fleet, update_cmd_fleet_verify as fleet_verify, update_receipt

        monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
        monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **kw: None)
        monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
        # Reconciliation is a separate guard; it must not supply this test's failure.
        monkeypatch.setattr("hermes_cli.update_inventory.report_unaccounted_runtimes", lambda rows: False)
        monkeypatch.setattr("hermes_cli.gateway_migrate.maybe_auto_migrate_after_update", lambda **_: None)
        events = []
        now = [0.0]

        def sleep(seconds):
            events.append("settle")
            now[0] += seconds

        def collect(**kwargs):
            events.append("probe")
            return []

        monkeypatch.setattr(fleet_verify, "_time", types.SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
        monkeypatch.setattr(update_receipt, "collect_fleet_versions", collect)
        restart = fleet._GatewayRestartOutcome(
            incomplete=False, phase_errors=[], pre_restart_gateway_pids=[], restarted_services=list(restarted),
            failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
        )
        plan = _plan([RuntimeRecord(kind="gateway", profile="default")] if had_gateway else [])
        update_receipt.begin_update_receipt()

        def verify():
            fleet_verify._verify_fleet_after_update(restart, _pre_update_plan=plan,
                                            _windows_gateway_resume=None, update_complete=True)

        cleared = []
        monkeypatch.setattr(fleet, "_clear_fleet_restart_pending_marker", lambda: cleared.append(True))
        # Contract C3: the code is committed, so verification never fails the update (was SystemExit(1)).
        verify()
        if had_gateway:
            assert events[0] == "settle"
            assert events.count("probe") > 1
            assert "returned no rows" in capsys.readouterr().out
        else:
            assert events == ["probe"]
        # Fail-closed survives as an OWED restart: the fleet obligation is kept armed ...
        assert restart.incomplete is had_gateway
        assert cleared == ([] if had_gateway else [True])
        receipt = json.loads((update_cmd.get_hermes_home() / "logs/update_receipts/latest.json").read_text())
        # ... and the receipt is a success that names the owed step (was outcome "partial").
        assert receipt["outcome"] == "success"
        assert [f["step"] for f in receipt.get("followups", [])] == (["gateway_restart"] if had_gateway else [])



@pytest.mark.parametrize("services, expected", [
    (["hermes-dashboard"], False),
    (["user/hermes-dashboard.service", "hermes-serve-work"], False),
    (["hermes-dashboard", "hermes-gateway"], True),
    (["hermes-gateway-work.service"], True),
])
def test_a_restarted_serve_or_dashboard_unit_is_not_an_expected_row(services, expected):
    # Only gateways publish a row: a host whose only service is a dashboard unit used to end every
    # update with "no rows even though gateway runtimes were expected" and an owed gateway restart.
    assert _fleet_probe_expected_runtimes(_plan([]), [], None, services, set()) is expected


def test_unmapped_stops_are_not_expected_rows():
    # A gateway stopped WITHOUT a successor is listed under "Restart manually" and never
    # publishes a row; counting it made the probe demand rows that cannot exist and the
    # update exited 1 after correctly stopping every unmapped gateway.
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome

    out = _GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[101, 102], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[],
        killed_pids={101, 102}, stopped_unmapped_pids={101, 102},
    )
    pre, killed = out.fleet_probe_signals()
    assert not _fleet_probe_expected_runtimes(_plan([]), pre, None, out.restarted_services, killed)
    # A relaunched profile gateway (not unmapped) still predicts a row.
    out.stopped_unmapped_pids.discard(102)
    pre, killed = out.fleet_probe_signals()
    assert _fleet_probe_expected_runtimes(_plan([]), pre, None, out.restarted_services, killed)


def test_unmapped_stop_keeps_the_restart_owed(monkeypatch, tmp_path):
    # Codemap §6 V7/V12: an unmapped gateway stopped with no successor used to be "accounted for"
    # (update exit 0, obligation cleared) and stayed down silently. It still predicts no row (the
    # test above), but the restart is now OWED: a receipt follow-up and an armed fleet obligation.
    import json
    from hermes_cli import main, update_cmd, update_cmd_fleet as fleet, update_cmd_fleet_verify as fleet_verify, update_receipt

    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **kw: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(update_receipt, "collect_fleet_versions", lambda **kw: [])
    cleared = []
    monkeypatch.setattr(fleet, "_clear_fleet_restart_pending_marker", lambda: cleared.append(True))
    out = fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[101], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[],
        killed_pids={101}, stopped_unmapped_pids={101},
    )
    update_receipt.begin_update_receipt()
    fleet_verify._verify_fleet_after_update(out, _pre_update_plan=_plan([]), _windows_gateway_resume=None,
                                     update_complete=True)
    receipt = json.loads((update_cmd.get_hermes_home() / "logs/update_receipts/latest.json").read_text())
    assert receipt["outcome"] == "success"
    assert [f["step"] for f in receipt["followups"]] == ["gateway_restart"]
    assert "101" in receipt["followups"][0]["reason"]
    assert cleared == []


def test_unmapped_stop_debt_survives_startup_until_a_current_gateway_runs(monkeypatch, tmp_path):
    # An unmapped gateway leaves no gateway_state.json, so on the next start the empty host looked
    # gateway-less and the inventory-less obligation was discharged: the stopped gateway's restart
    # debt vanished. Only a live gateway serving the checkout may settle it.
    from hermes_cli import update_cmd, update_cmd_fleet as fleet, update_cmd_fleet_verify as fleet_verify
    from hermes_cli import update_cmd_fleet_gatewayless as gatewayless, update_host_obligation as host, update_receipt

    monkeypatch.setattr(host, "host_obligation_path", lambda: tmp_path / "host-update-restart.json")
    monkeypatch.setattr(fleet, "_current_checkout_sha", lambda: "head")
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: "head")
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **kw: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(gatewayless, "host_owes_no_gateway_restart", lambda: True)
    fleet_rows: list = []
    monkeypatch.setattr(update_receipt, "collect_fleet_versions", lambda **kw: list(fleet_rows))
    fleet._write_fleet_restart_pending_marker(expected_sha="head")  # armed by the pull, inventory-less
    out = fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[101], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[],
        killed_pids={101}, stopped_unmapped_pids={101},
    )
    update_receipt.begin_update_receipt()
    fleet_verify._verify_fleet_after_update(out, _pre_update_plan=_plan([]), _windows_gateway_resume=None,
                                            update_complete=True)

    assert fleet._update_owes_fleet_restart(receipt={}, pending_manual=[]) is True
    assert fleet._pending_fleet_restart_needed(receipt={}, pending_manual=[]) is True  # already-current update
    assert fleet._fleet_restart_obligation_armed()

    fleet_rows.append({"profile": "default", "state": "current", "code_sha": "head"})  # `hermes gateway run`
    assert fleet._update_owes_fleet_restart(receipt={}, pending_manual=[]) is False
    assert not fleet._fleet_restart_obligation_armed()


def test_unmapped_stop_debt_is_not_settled_by_the_mapped_gateways_restart(monkeypatch, tmp_path):
    # The inventory owes `default` AND an unmapped gateway: `default` coming back current is the
    # successor of `default`, not of the unmapped one, so the debt stays until a further local
    # gateway (the unmapped one's successor, whatever profile it names) runs the checkout.
    from hermes_cli import update_cmd_fleet as fleet, update_host_obligation as host, update_receipt

    monkeypatch.setattr(host, "host_obligation_path", lambda: tmp_path / "host-update-restart.json")
    monkeypatch.setattr(fleet, "_current_checkout_sha", lambda: "head")
    fleet._write_fleet_restart_pending_marker(expected_sha="head", runtimes=[
        {"kind": "gateway", "profile": "default", "pid": 7},
        {"kind": "gateway", "profile": None, "pid": 101, "stopped_unmapped": True},
    ])
    fleet_rows = [{"profile": "default", "state": "current", "code_sha": "head", "pid": 8}]
    monkeypatch.setattr(update_receipt, "collect_fleet_versions", lambda **kw: list(fleet_rows))

    assert fleet._update_owes_fleet_restart(receipt={}, pending_manual=[]) is True
    assert fleet._fleet_restart_obligation_armed()

    fleet_rows.append({"profile": "work", "state": "current", "code_sha": "head", "pid": 9})
    assert fleet._update_owes_fleet_restart(receipt={}, pending_manual=[]) is False
    assert not fleet._fleet_restart_obligation_armed()


def test_same_sha_retry_adds_newly_stopped_unmapped_debt_to_an_existing_inventory(monkeypatch, tmp_path):
    # A same-SHA catch-up keeps the standing inventory (gateway `default`, still down). If that retry
    # also stops an unmapped gateway, its debt must join the inventory: otherwise `default` coming
    # back settles the obligation while the unmapped gateway still has no successor.
    from hermes_cli import update_cmd, update_cmd_fleet as fleet, update_cmd_fleet_verify as fleet_verify
    from hermes_cli import update_host_obligation as host, update_receipt
    from hermes_cli.update_inventory import UpdatePlan

    monkeypatch.setattr(host, "host_obligation_path", lambda: tmp_path / "host-update-restart.json")
    monkeypatch.setattr(fleet, "_current_checkout_sha", lambda: "head")
    monkeypatch.setattr(update_cmd, "_current_checkout_sha", lambda: "head")
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **kw: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(fleet_verify, "_FLEET_PROBE_SETTLE_TIMEOUT_SECONDS", 0)  # A stays down: one poll
    # Signal delivery is the external boundary: the down row has no process to drain.
    monkeypatch.setattr("hermes_cli.update_cmd_stale_survivors.signal_stale_fleet_survivors", lambda *a: None)
    fleet_rows = [{"profile": "default", "state": "down", "code_sha": "old", "pid": 7}]
    monkeypatch.setattr(update_receipt, "collect_fleet_versions", lambda **kw: list(fleet_rows))
    fleet._write_fleet_restart_pending_marker(expected_sha="head", runtimes=[
        {"kind": "gateway", "profile": "default", "pid": 7}])
    out = fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[7999], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[],
        killed_pids={7999}, stopped_unmapped_pids={7999},
    )
    update_receipt.begin_update_receipt()
    fleet_verify._verify_fleet_after_update(
        out, _pre_update_plan=UpdatePlan(runtimes=[RuntimeRecord(kind="gateway", profile="default", pid=7)]),
        _windows_gateway_resume=None, update_complete=True)

    rows = json.loads(fleet._obligation_fields()["inventory"])["runtimes"]
    assert {"kind": "gateway", "profile": "default", "pid": 7} in rows  # earlier debt kept
    assert {"kind": "gateway", "profile": None, "pid": 7999, "stopped_unmapped": True} in rows
    fleet_rows[:] = [{"profile": "default", "state": "current", "code_sha": "head", "pid": 8}]
    assert fleet._marker_only_restart_obsolete() is False  # `default`'s successor is not 7999's
    assert fleet._fleet_restart_obligation_armed()
    fleet_rows.append({"profile": "work", "state": "current", "code_sha": "head", "pid": 9})
    assert fleet._marker_only_restart_obsolete() is True


_ON_DEMAND = ["python", "-m", "hermes_cli.main", "--profile", "default", "gateway", "run", "--quiet", "--idle-exit"]


@pytest.mark.parametrize("argv, record, idle", [
    (_ON_DEMAND, {"pid": 49659, "gateway_state": "running", "active_agents": 0}, True),
    (_ON_DEMAND, {"pid": 49659, "gateway_state": "running", "active_agents": 1}, False),  # a chat turn runs on it
    (_ON_DEMAND, {"pid": 49659, "gateway_state": "draining", "active_agents": 0,
                  "active_work": [{"kind": "chat"}]}, False),
    (_ON_DEMAND, {"pid": 7, "gateway_state": "running", "active_agents": 0}, False),  # another process's record
    (_ON_DEMAND, None, False),  # nothing says it is idle
    (["python", "-m", "hermes_cli.main", "gateway", "run"], {"pid": 49659, "active_agents": 0}, False),  # by hand
    (["python", "-m", "hermes_cli.main", "gateway", "run", "--replace"], {"pid": 49659, "active_agents": 0}, False),
    (None, {"pid": 49659, "active_agents": 0}, False),  # command line not readable
])
def test_only_an_idle_on_demand_gateway_is_taken_as_one_that_may_end_by_itself(monkeypatch, tmp_path, argv, record,
                                                                              idle):
    from hermes_cli import gateway, update_cmd_fleet as fleet, update_fleet_scope
    monkeypatch.setattr(gateway, "_capture_gateway_argv", lambda pid: argv)
    monkeypatch.setattr(update_fleet_scope, "gateway_pid_home", lambda pid: str(tmp_path))
    if record is not None:
        (tmp_path / "gateway_state.json").write_text(json.dumps(record), encoding="utf-8")
    assert fleet._idle_on_demand_gateways([49659]) == ({49659} if idle else set())
    assert fleet._idle_on_demand_gateways(None) == set()


@pytest.mark.parametrize("idle_on_demand, alive_again", [(True, False), (False, False), (True, True)],
                         ids=["on-demand-idle-gone", "service-or-hand-started-gone", "on-demand-restarted"])
def test_an_idle_on_demand_gateway_that_is_gone_is_not_a_failed_restart(monkeypatch, tmp_path, capsys,
                                                                       idle_on_demand, alive_again):
    """Measured on a host whose dashboard unit relays chats: the dashboard's own on-demand gateway lives in
    the dashboard unit's cgroup, the update restarts that unit, the gateway dies with it and starts again on the
    next chat. Nothing is down and nothing is owed. Any other gateway that is gone is DOWN and owed, as before."""
    from hermes_cli import main, update_cmd, update_cmd_fleet as fleet, update_cmd_fleet_verify as fleet_verify, update_receipt

    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **kw: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr("hermes_cli.gateway_migrate.maybe_auto_migrate_after_update", lambda **_: None)
    monkeypatch.setattr("hermes_cli.update_backend_notice.print_old_backend_notice", lambda *a, **kw: None)
    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: False)  # the pre-update process is gone
    now = [0.0]
    monkeypatch.setattr(fleet_verify, "_time", types.SimpleNamespace(
        monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))

    def collect(*, pre_restart_pids=None, **_kw):  # the real probe's verdict for a dead pre-update PID
        if alive_again:
            return [{"profile": "default", "pid": 50001, "state": "current", "code_sha": "head"}]
        return [{"profile": "default", "pid": 49659, "state": "down", "code_sha": None}] \
            if 49659 in (pre_restart_pids or ()) else []

    monkeypatch.setattr(update_receipt, "collect_fleet_versions", collect)
    cleared = []
    monkeypatch.setattr(fleet, "_clear_fleet_restart_pending_marker", lambda: cleared.append(True))
    restart = fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[49659], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=["default"] if alive_again else [],
        externally_supervised_profiles=[], killed_pids={49659} if alive_again else set(),
    )
    restart.idle_on_demand_pids = {49659} if idle_on_demand else set()  # what the restart phase noted at its start
    plan = _plan([RuntimeRecord(kind="gateway", profile="default", pid=49659, supervisor="manual")])
    update_receipt.begin_update_receipt()
    fleet_verify._verify_fleet_after_update(restart, _pre_update_plan=plan, _windows_gateway_resume=None,
                                            update_complete=True)
    out = capsys.readouterr().out
    receipt = json.loads((update_cmd.get_hermes_home() / "logs/update_receipts/latest.json").read_text())
    steps = [f["step"] for f in receipt.get("followups", [])]
    if idle_on_demand:
        assert "DOWN" not in out and "still owed" not in out and "returned no rows" not in out
        assert "never touched" not in out
        assert restart.incomplete is False and steps == [] and cleared == [True]
        assert now[0] == (2.0 if alive_again else 0.0)  # nothing to wait for when no row is expected
        assert ("up to date" in out) is alive_again
    else:
        assert "DOWN (gateway was running before the update; pid 49659 is gone" in out
        assert "Gateway restart still owed" in out
        assert restart.incomplete is True and steps == ["gateway_restart"] and cleared == []


@pytest.mark.parametrize("exists, started, now, settled", [
    (False, 1000, None, True),   # no such pid any more
    (True, 1000, 9000, True),    # the pid was reused by another process
    (True, 1000, 1000, False),   # the same process is still running
    (True, None, 9000, False),   # its start time was not readable when the update took stock
    (True, 1000, None, False),   # the current start time is not readable
], ids=["gone", "pid-reused", "still-running", "start-unknown-then", "start-unknown-now"])
def test_a_reused_pid_does_not_keep_an_idle_on_demand_gateway_unaccounted(monkeypatch, exists, started, now, settled):
    """The gateway is the process the update noted (pid and start time), not whatever holds that pid later."""
    from hermes_cli import update_cmd_fleet_verify as fleet_verify

    monkeypatch.setattr("gateway.status._pid_exists", lambda pid: exists)
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: now)
    restart = types.SimpleNamespace(idle_on_demand_pids={49659}, idle_on_demand_started={49659: started})
    runtimes = [RuntimeRecord(kind="gateway", profile="default", pid=49659, supervisor="manual")]
    outcomes = [{"outcome": "unaccounted"}]
    fleet_verify._settle_idle_on_demand_gone(restart, runtimes, outcomes)
    assert outcomes[0]["outcome"] == ("stopped" if settled else "unaccounted")


def test_same_pid_mapped_and_stopped_unmapped_cannot_deadlock_single_profile_host(monkeypatch, tmp_path):
    """Recording the same gateway PID both as an identified profile and as stopped_unmapped deadlocked
    single-profile hosts forever because covered - owed was always empty. Both the writer and the
    reader (for markers already on disk) must treat a same-PID unmapped row as covered by the mapped row."""
    from hermes_cli import update_cmd_fleet as fleet, update_cmd_fleet_verify as fleet_verify
    from hermes_cli import update_host_obligation as host, update_receipt

    monkeypatch.setattr(host, "host_obligation_path", lambda: tmp_path / "host-update-restart.json")
    monkeypatch.setattr(fleet, "_current_checkout_sha", lambda: "head")

    # 1. Writer must not duplicate an already-mapped PID as a stopped_unmapped row, and records
    # a stopped mapped gateway omitted from the plan by its profile rather than as unmapped.
    plan = _plan([RuntimeRecord(kind="gateway", profile="default", pid=78093, supervisor="launchd")])
    fleet_verify._record_owed_gateway_inventory(
        plan, stopped_unmapped_pids=[78093], stopped_mapped={88001: "work"},
    )
    fields = fleet._obligation_fields()
    assert fields is not None
    rows = json.loads(fields["inventory"])["runtimes"]
    assert not any(r.get("stopped_unmapped") and r.get("pid") == 78093 for r in rows)
    assert {"kind": "gateway", "profile": "work", "pid": 88001} in rows

    # 2. Reader must self-heal a pre-existing poisoned marker where the same positive PID appears twice,
    # while keeping missing/zero PIDs and distinct unmapped PIDs fail-closed.
    fleet._write_fleet_restart_pending_marker(expected_sha="head", runtimes=[
        {"kind": "gateway", "profile": "default", "pid": 78093, "supervisor": "launchd"},
        {"kind": "gateway", "profile": None, "pid": 78093, "stopped_unmapped": True},
    ])
    monkeypatch.setattr(
        update_receipt, "collect_fleet_versions",
        lambda **kw: [{"profile": "default", "state": "current", "code_sha": "head", "pid": 90667}],
    )
    assert fleet._marker_only_restart_obsolete() is True
    assert not fleet._fleet_restart_obligation_armed()

    for fail_closed_row in (
        {"kind": "gateway", "profile": None, "pid": None, "stopped_unmapped": True},
        {"kind": "gateway", "profile": None, "pid": 0, "stopped_unmapped": True},
        {"kind": "gateway", "profile": None, "pid": 999, "stopped_unmapped": True},
    ):
        fleet._write_fleet_restart_pending_marker(expected_sha="head", runtimes=[
            {"kind": "gateway", "profile": "default", "pid": 0 if fail_closed_row["pid"] == 0 else 78093},
            {"kind": "gateway", "profile": None, "pid": 78093, "stopped_unmapped": True},
            fail_closed_row,
        ])
        assert fleet._marker_only_restart_obsolete() is False
        assert fleet._fleet_restart_obligation_armed()


def test_unrestartable_mapped_profile_gateway_stays_owed_without_unmapped_deadlock(monkeypatch, tmp_path):
    """When _restart_manual_gateways stops a profile-mapped gateway it could not arm a relaunch for,
    the restart stays owed (incomplete=True) without adding that mapped PID to stopped_unmapped_pids;
    launchd wrapper descendants are excluded and ancestor self-restarts are never counted as killed."""
    import hermes_cli.dashboard_procs as dash_procs
    from hermes_cli import gateway as gw, update_cmd_fleet as fleet

    killed = []
    waited = []
    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=True: {90653})
    monkeypatch.setattr("hermes_cli.update_cmd_posix_pause.already_restarted", lambda: {"pids": set()})
    monkeypatch.setattr(gw, "find_gateway_pids", lambda exclude_pids=None, all_profiles=True: [101, 202, 303, 90667])
    monkeypatch.setattr(dash_procs, "_process_ancestors", lambda pid: [90654, 90653] if pid == 90667 else [])
    monkeypatch.setattr(
        gw, "find_profile_gateway_processes",
        lambda exclude_pids=None: [
            gw.ProfileGatewayProcess(profile="default", path=tmp_path / "p1", pid=101),
            gw.ProfileGatewayProcess(profile="work", path=tmp_path / "p2", pid=303),
        ],
    )
    monkeypatch.setattr(fleet, "_scoped_manual_gateway_pids", lambda pids, keep=None: list(pids))
    monkeypatch.setattr(
        gw, "_prepare_profile_gateway_update_restart",
        lambda profile, pid: "watcher" if pid == 303 else None,
    )
    monkeypatch.setattr(fleet, "_signalled_identity", lambda pid: 1000.0)
    monkeypatch.setattr(
        fleet, "_drain_or_signal_gateway_for_update",
        lambda pid, budget, label, *, self_restart_pending=None: (
            self_restart_pending.add(pid) if self_restart_pending is not None else None
        ) or True,
    )
    monkeypatch.setattr(gw, "_wait_for_gateway_exit", lambda **k: waited.append(k))
    monkeypatch.setattr(fleet.os, "kill", lambda pid, sig: killed.append((pid, sig)))

    out = fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[101, 202, 303, 90667], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )
    fleet._restart_manual_gateways(out, 1.0)

    assert out.incomplete is True
    assert out.killed_pids == {101, 202}
    assert out.self_restart_pending_pids == {303}
    assert out.relaunched_profiles == []
    assert out.stopped_mapped_gateways == {101: "default"}
    assert out.stopped_unmapped_pids == {202}
    assert {pid for pid, _ in killed} == {101, 202}
    assert waited == []


def test_launchd_ancestor_self_restart_records_gateway_pid_not_only_wrapper_pid(monkeypatch, tmp_path):
    """On macOS launchd wraps gateway run inside osascript -> stderr_timestamp, so launchctl reports
    the wrapper PID (78084) while gateway_state.json / collect_fleet_versions reports the Python
    gateway PID (78093). The self-restart pending set must contain 78093 so the fleet matrix marks
    it restart_pending rather than stale."""
    import gateway.status as gw_status
    from hermes_cli import gateway as gw, update_cmd_fleet as fleet, update_fleet_scope

    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text("<plist/>", encoding="utf-8")
    monkeypatch.setattr(gw, "get_launchd_label", lambda: "ai.hermes.gateway")
    monkeypatch.setattr(gw, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(update_fleet_scope, "launchd_label_skip_notice", lambda label: None)
    monkeypatch.setattr(gw, "_launchctl_supervised_pid", lambda label: 78084)
    monkeypatch.setattr(gw_status, "get_running_pid", lambda: 78093)
    monkeypatch.setattr(gw, "launchd_restart", lambda: None)
    monkeypatch.setattr(gw, "_is_pid_ancestor_of_current_process", lambda pid: pid in (78084, 78093))

    pending: set[int] = set()
    restarted, failed = fleet._restart_launchd_gateway_after_update(
        supervision_verify=True, self_restart_pending=pending,
    )
    assert restarted == ["ai.hermes.gateway"]
    assert failed == []
    assert 78093 in pending
    assert 78084 in pending


@pytest.mark.parametrize("job_pid, inside, restarted, expected_pending", [
    # The updater runs inside a gateway launchd does not supervise (job booted out, plist present).
    (None, {78093}, ([], ["ai.hermes.gateway"]), set()),
    # The recorded gateway is not this process's ancestor: launchd_restart already drained it.
    (78084, {78084}, (["ai.hermes.gateway"], []), {78084}),
], ids=["job-booted-out", "gateway-outside-tree"])
def test_only_the_launchd_job_this_updater_runs_inside_is_restart_pending(
        monkeypatch, tmp_path, job_pid, inside, restarted, expected_pending):
    """Recording the gateway PID beside the wrapper's must not skip the supervision check: a self-restart
    of an unsupervised gateway has nothing to bring it back, and that has to stay loud (#74973)."""
    import gateway.status as gw_status
    from hermes_cli import gateway as gw, update_cmd_fleet as fleet, update_fleet_scope

    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text("<plist/>", encoding="utf-8")
    monkeypatch.setattr(gw, "get_launchd_label", lambda: "ai.hermes.gateway")
    monkeypatch.setattr(gw, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(update_fleet_scope, "launchd_label_skip_notice", lambda label: None)
    monkeypatch.setattr(gw, "_launchctl_supervised_pid", lambda label: job_pid)
    monkeypatch.setattr(gw_status, "get_running_pid", lambda: 78093)
    monkeypatch.setattr(gw, "launchd_restart", lambda: None)
    monkeypatch.setattr(gw, "_is_pid_ancestor_of_current_process", lambda pid: pid in inside)
    monkeypatch.setattr(gw, "wait_for_launchd_gateway_supervision", lambda **kw: False)

    pending: set[int] = set()
    assert fleet._restart_launchd_gateway_after_update(self_restart_pending=pending) == restarted
    assert pending == expected_pending


def test_owed_restart_reason_names_profile_mapped_stops(monkeypatch, tmp_path):
    """The follow-up names every gateway this update stopped, whether or not its profile is known."""
    from hermes_cli import main, update_cmd, update_cmd_fleet as fleet, update_cmd_fleet_verify as fleet_verify
    from hermes_cli import update_receipt

    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **kw: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(update_receipt, "collect_fleet_versions", lambda **kw: [])
    monkeypatch.setattr(fleet_verify, "_record_owed_gateway_inventory", lambda *a, **kw: None)
    reasons = []
    monkeypatch.setattr(update_receipt, "record_followup", lambda step, reason: reasons.append(reason))
    out = fleet._GatewayRestartOutcome(
        incomplete=True, phase_errors=[], pre_restart_gateway_pids=[101, 202], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[],
        killed_pids={101, 202}, stopped_unmapped_pids={202}, stopped_mapped_gateways={101: "default"},
    )
    fleet_verify._verify_fleet_after_update(out, _pre_update_plan=_plan([]), _windows_gateway_resume=None,
                                            update_complete=True)
    assert len(reasons) == 1
    assert "stopped PIDs 101, 202" in reasons[0]
