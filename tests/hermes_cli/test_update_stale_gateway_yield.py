"""#117275: a stale-code ticker that yields every tick must never read as healthy, and the
updater must hand a proven-stale survivor to the request_restart path."""

import io
import contextlib
import os
import signal
import subprocess
import sys
import time

import pytest


@pytest.fixture
def cron_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    for name in list(sys.modules):
        if name.split(".")[0] in ("cron", "gateway", "hermes_cli", "hermes_constants"):
            monkeypatch.delitem(sys.modules, name, raising=False)
    return home / ".hermes"


def _status_block(pids):
    from hermes_cli.cron import _print_ticker_health

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        _print_ticker_health(pids)
    return buf.getvalue()


@pytest.mark.parametrize("had_success_before_update", [False, True])
def test_cron_status_reports_stale_code_yield_as_unhealthy(cron_home, had_success_before_update):
    """Fresh heartbeat + persisted CronTickYielded == outage, whatever the success marker says."""
    from cron.jobs import _current_cron_store, ensure_dirs, record_ticker_error, record_ticker_heartbeat
    from cron.scheduler import CronTickYielded

    ensure_dirs()
    if had_success_before_update:
        (_current_cron_store().cron_dir / "ticker_last_success").write_text(str(time.time() - 600))
    exc = CronTickYielded("5eb99eb284", "2ed6387d87")
    record_ticker_error(f"{type(exc).__name__}: {exc}")
    record_ticker_heartbeat(success=False)

    out = _status_block([4242])

    assert "cron jobs will fire automatically" not in out
    assert "5eb99eb284" in out and "2ed6387d87" in out


def test_cron_status_still_green_after_a_clean_tick(cron_home):
    """Control: a ticker whose last cycle succeeded reads healthy."""
    from cron.jobs import clear_ticker_error, ensure_dirs, record_ticker_heartbeat

    ensure_dirs()
    record_ticker_heartbeat(success=True)
    clear_ticker_error()

    assert "cron jobs will fire automatically" in _status_block([4242])


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX drain-first restart signal")
def test_update_signals_proven_stale_gateway_survivor(cron_home, tmp_path):
    """A `stale` fleet-matrix row gets SIGUSR1 (request_restart); a `current` row is untouched."""
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome
    from hermes_cli.update_cmd_stale_survivors import signal_stale_fleet_survivors

    marker = tmp_path / "got_sigusr1"
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import signal, sys, time\n"
         f"signal.signal(signal.SIGUSR1, lambda *_: (open({str(marker)!r}, 'w').write('x'), sys.exit(75)))\n"
         "print('ready', flush=True)\n"
         "time.sleep(120)"],
        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        restart = _GatewayRestartOutcome(
            incomplete=True, phase_errors=[], pre_restart_gateway_pids=[child.pid], restarted_services=[],
            failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
        )
        fleet = [
            {"profile": "default", "pid": child.pid, "state": "stale", "code_sha": "a" * 40},
            {"profile": "fresh", "pid": os.getpid(), "state": "current", "code_sha": "b" * 40},
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            signalled = signal_stale_fleet_survivors(fleet, restart, 10.0)
        assert child.wait(timeout=15) == 75
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        child.stdout.close()

    assert signalled == [child.pid]
    assert marker.exists()
    assert restart.killed_pids == {child.pid}


def test_verify_fleet_hands_stale_rows_to_survivor_signalling(monkeypatch):
    """The wiring: a stale fleet matrix reaches signal_stale_fleet_survivors; the restart stays owed."""
    import hermes_cli.update_cmd_fleet as fleet_mod
    import hermes_cli.update_cmd_fleet_verify as fleet_verify
    import hermes_cli.update_cmd_stale_survivors as surv
    from hermes_cli import update_cmd
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome

    stale_fleet = [{"profile": "default", "pid": 4242, "state": "stale", "code_sha": "a" * 40}]
    seen = {}
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr(update_cmd, "_finish_dashboard_update_cleanup", lambda *a, **k: None)
    # The live post-update dashboard pass restarts a managed hermes-dashboard unit.
    monkeypatch.setattr("hermes_cli.update_cmd_maint._refresh_dashboard_after_update", lambda **k: set())
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(fleet_verify, "_collect_fleet_snapshot", lambda restart, expected: stale_fleet)
    monkeypatch.setattr(surv, "signal_stale_fleet_survivors",
                        lambda fleet, restart, budget: seen.setdefault("fleet", fleet) and [])
    restart = _GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[4242], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        fleet_verify._verify_fleet_after_update(
            restart, _pre_update_plan=None, _windows_gateway_resume=None, update_complete=True,
        )
    # Contract C3: was SystemExit(1); now flagged incomplete (owed restart, marker kept).
    assert restart.incomplete
    assert seen["fleet"] == stale_fleet


def test_stale_survivor_ancestor_self_restart_is_not_marked_stopped_manual(monkeypatch, capsys):
    """An update running inside the stale gateway's own process tree hands it SIGUSR1 to drain
    itself asynchronously (#100179). It is still alive, NOT stopped and NOT an unmapped manual process."""
    import hermes_cli.gateway as gw
    import hermes_cli.gateway_supervised_restart as sup_restart
    import hermes_cli.update_cmd_fleet as fleet_mod
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome
    from hermes_cli.update_cmd_stale_survivors import signal_stale_fleet_survivors

    def fake_drain(pid, budget, label, *, self_restart_pending=None):
        if self_restart_pending is not None:
            self_restart_pending.add(pid)
        return True

    monkeypatch.setattr(fleet_mod, "_drain_or_signal_gateway_for_update", fake_drain)
    monkeypatch.setattr(fleet_mod, "_signalled_identity", lambda pid: 1000.0)
    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=True: set())
    monkeypatch.setattr(sup_restart, "gateway_declares_external_supervisor", lambda pid, home=None: False)
    restart = _GatewayRestartOutcome(
        incomplete=True, phase_errors=[], pre_restart_gateway_pids=[78093], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )
    # Multiplexed duplicate rows for the same PID must still be signalled only once.
    fleet = [
        {"profile": "default", "pid": 78093, "state": "stale", "code_sha": "a" * 40},
        {"profile": None, "pid": 78093, "state": "stale", "code_sha": "a" * 40},
    ]

    signalled = signal_stale_fleet_survivors(fleet, restart, 10.0)
    out = capsys.readouterr().out

    assert signalled == [78093]
    assert restart.self_restart_pending_pids == {78093}
    assert restart.killed_pids == set()
    assert restart.stopped_unmapped_pids == set()
    assert "no supervisor to respawn them" not in out

    # A second pass (or an ancestor already marked self-pending in the restart phase) must skip it.
    assert signal_stale_fleet_survivors(fleet, restart, 10.0) == []


@pytest.mark.parametrize("via", ["wrapper_ancestor", "external_supervisor"])
def test_stale_survivor_under_launchd_wrapper_or_external_supervisor_is_supervised(monkeypatch, capsys, tmp_path, via):
    """A macOS launchd gateway runs inside an osascript -> stderr_timestamp wrapper whose PID is what
    launchctl reports, and custom supervisors set --external-supervisor / control-socket identity
    (checked in the gateway's own profile home). Neither may be classified as an unsupervised stop."""
    import hermes_cli.dashboard_procs as dash_procs
    import hermes_cli.gateway as gw
    import hermes_cli.gateway_supervised_restart as sup_restart
    import hermes_cli.update_cmd_fleet as fleet_mod
    import hermes_cli.update_receipt as ur
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome
    from hermes_cli.update_cmd_stale_survivors import signal_stale_fleet_survivors

    work_home = tmp_path / "profiles" / "work"
    seen_homes = []
    monkeypatch.setattr(fleet_mod, "_drain_or_signal_gateway_for_update", lambda *a, **k: True)
    monkeypatch.setattr(fleet_mod, "_signalled_identity", lambda pid: 1000.0)
    monkeypatch.setattr(ur, "_profile_homes", lambda: [("default", tmp_path), ("work", work_home)])
    if via == "wrapper_ancestor":
        monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=True: {78084})
        monkeypatch.setattr(dash_procs, "_process_ancestors", lambda pid: [78085, 78084])
        monkeypatch.setattr(sup_restart, "gateway_declares_external_supervisor", lambda pid, home=None: False)
    else:
        monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=True: set())
        monkeypatch.setattr(dash_procs, "_process_ancestors", lambda pid: [])

        def fake_ext(pid, home=None):
            seen_homes.append((pid, home))
            return pid == 78093 and home == work_home

        monkeypatch.setattr(sup_restart, "gateway_declares_external_supervisor", fake_ext)

    restart = _GatewayRestartOutcome(
        incomplete=True, phase_errors=[], pre_restart_gateway_pids=[78093], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )
    fleet = [{"profile": "work", "pid": 78093, "state": "stale", "code_sha": "a" * 40}]

    signalled = signal_stale_fleet_survivors(fleet, restart, 10.0)
    out = capsys.readouterr().out

    assert signalled == [78093]
    assert restart.killed_pids == {78093}
    assert restart.stopped_unmapped_pids == set()
    assert "no supervisor to respawn them" not in out
    if via == "external_supervisor":
        assert seen_homes == [(78093, work_home)]


def test_stale_survivor_drain_timeout_records_pending_with_supervised_flag(monkeypatch):
    """When draining a stale supervised survivor times out, _restart_left_pending receives
    restart.self_restart_pending_pids and supervised=True."""
    import hermes_cli.dashboard_procs as dash_procs
    import hermes_cli.gateway as gw
    import hermes_cli.gateway_supervised_restart as sup_restart
    import hermes_cli.update_cmd_fleet as fleet_mod
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome
    from hermes_cli.update_cmd_stale_survivors import signal_stale_fleet_survivors

    calls = []

    def fake_left_pending(pid, label, pending, born, *, supervised=True):
        calls.append((pid, pending, supervised))
        if pending is not None:
            pending.add(pid)
        return True

    monkeypatch.setattr(fleet_mod, "_drain_or_signal_gateway_for_update", lambda *a, **k: False)
    monkeypatch.setattr(fleet_mod, "_signalled_identity", lambda pid: 1000.0)
    monkeypatch.setattr(fleet_mod, "_restart_left_pending", fake_left_pending)
    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=True: {78084})
    monkeypatch.setattr(dash_procs, "_process_ancestors", lambda pid: [78085, 78084])
    monkeypatch.setattr(sup_restart, "gateway_declares_external_supervisor", lambda pid, home=None: False)

    restart = _GatewayRestartOutcome(
        incomplete=True, phase_errors=[], pre_restart_gateway_pids=[78093], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )
    fleet = [{"profile": "default", "pid": 78093, "state": "stale", "code_sha": "a" * 40}]

    assert signal_stale_fleet_survivors(fleet, restart, 10.0) == []
    assert restart.self_restart_pending_pids == {78093}
    assert calls == [(78093, restart.self_restart_pending_pids, True)]


def test_stale_survivor_mapped_manual_gateway_does_not_poison_unmapped_debt(monkeypatch, capsys):
    """Stopping a stale manual gateway whose profile is known prints manual-restart guidance without
    adding it to stopped_unmapped_pids; only genuinely unmapped stale rows join stopped_unmapped_pids."""
    import hermes_cli.dashboard_procs as dash_procs
    import hermes_cli.gateway as gw
    import hermes_cli.gateway_supervised_restart as sup_restart
    import hermes_cli.update_cmd_fleet as fleet_mod
    from hermes_cli.update_cmd_fleet import _GatewayRestartOutcome
    from hermes_cli.update_cmd_stale_survivors import signal_stale_fleet_survivors

    monkeypatch.setattr(fleet_mod, "_drain_or_signal_gateway_for_update", lambda *a, **k: True)
    monkeypatch.setattr(fleet_mod, "_signalled_identity", lambda pid: 1000.0)
    monkeypatch.setattr(gw, "_get_service_pids", lambda all_profiles=True: set())
    monkeypatch.setattr(dash_procs, "_process_ancestors", lambda pid: [])
    monkeypatch.setattr(sup_restart, "gateway_declares_external_supervisor", lambda pid, home=None: False)
    restart = _GatewayRestartOutcome(
        incomplete=True, phase_errors=[], pre_restart_gateway_pids=[5555, 6666], restarted_services=[],
        failed_or_stale_units=[], relaunched_profiles=[], externally_supervised_profiles=[], killed_pids=set(),
    )
    fleet = [
        {"profile": "default", "pid": 5555, "state": "stale", "code_sha": "a" * 40},
        {"profile": None, "pid": 5555, "state": "stale", "code_sha": "a" * 40},
        {"profile": None, "pid": 6666, "state": "stale", "code_sha": "a" * 40},
    ]

    signalled = signal_stale_fleet_survivors(fleet, restart, 10.0)
    out = capsys.readouterr().out

    assert signalled == [5555, 6666]
    assert restart.killed_pids == {5555, 6666}
    assert restart.stopped_mapped_gateways == {5555: "default"}
    assert restart.stopped_unmapped_pids == {6666}
    assert "Stopped 2 manual gateway process(es) that had no supervisor to respawn them" in out

