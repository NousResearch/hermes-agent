"""A dashboard may die with its gateway before cleanup sees it (#176406)."""

from hermes_cli.update_dashboard_successor import lost_serves
from hermes_cli.update_inventory import RuntimeRecord, UpdatePlan, match_runtime_outcomes


def planned():
    return RuntimeRecord(kind="dashboard", pid=901, profile="default", supervisor="manual-serve",
                         restart_via="respawn-argv", detail={"host": "127.0.0.1", "port": 9119,
                                                           "create_time": 123.0})


def test_lost_dashboard_is_failed_not_restarted():
    result = match_runtime_outcomes(
        UpdatePlan(runtimes=[planned()]), restarted_services=[], relaunched_profiles=[],
        externally_supervised_profiles=[], killed_pids=set(), failed_units=[], stale_serve_pids=set(),
        failed_respawn_pids=lost_serves(UpdatePlan(runtimes=[planned()]), set(), set(), wait=0))
    assert result[0]["outcome"] == "failed"


def test_evidence_requires_new_identity_matching_endpoint_and_listener(monkeypatch):
    from hermes_cli import main_dashboard, update_dashboard_successor as check

    r = planned()
    r.detail["hermes_home"] = "home"
    plan = UpdatePlan(runtimes=[r])
    row = dict(r.detail, pid=902, purpose="dashboard", create_time=456.0)
    live = []
    monkeypatch.setattr(check.identity, "ledger_entries", lambda *, verified_only: live if verified_only else None)
    monkeypatch.setattr(main_dashboard, "_dashboard_listening", lambda *args: "127.0.0.1")
    for change in ({"pid": 901, "create_time": 123.0}, {"port": 9120}, {"profile": "other"},
                   {"purpose": "serve"}, {"host": "::1"}, {"hermes_home": "other"}):
        live[:] = [dict(row, **change)]
        assert lost_serves(plan, set(), set(), wait=0) == {901}
    live[:] = [row]
    assert not lost_serves(plan, set(), set(), wait=0)
    monkeypatch.setattr(main_dashboard, "_dashboard_listening", lambda *args: None)
    assert lost_serves(plan, set(), set(), wait=0) == {901}
    assert not lost_serves(plan, {901}, set(), wait=0)


def test_plan_from_before_the_home_was_recorded_accepts_the_replacement(monkeypatch):
    """The first update installing this check plans with the old collector."""
    from hermes_cli import main_dashboard, update_dashboard_successor as check

    plan = UpdatePlan(runtimes=[planned()])
    live = [dict(planned().detail, pid=902, purpose="dashboard", create_time=456.0, hermes_home="home")]
    monkeypatch.setattr(check.identity, "ledger_entries", lambda **kw: live)
    monkeypatch.setattr(main_dashboard, "_dashboard_listening", lambda *args: "127.0.0.1")
    assert not lost_serves(plan, set(), set(), wait=0)
    live.clear()
    assert lost_serves(plan, set(), set(), wait=0) == {901}


def test_only_manual_rows_with_an_endpoint_are_judged(monkeypatch):
    from hermes_cli import update_dashboard_successor as check

    monkeypatch.setattr(check.identity, "ledger_entries", lambda **kw: [])
    for owner in ("desktop", "desktop-ssh", "launchd", "systemd"):
        r = planned()
        r.supervisor = owner
        assert not lost_serves(UpdatePlan(runtimes=[r]), set(), set(), wait=0)
    r = planned()
    del r.detail["port"]
    assert not lost_serves(UpdatePlan(runtimes=[r]), set(), set(), wait=0)


def test_recovery_only_for_missing_local_manual_dashboard(monkeypatch):
    from hermes_cli import main_dashboard, update_dashboard_successor as check
    import psutil

    r = planned()
    r.detail.update(hermes_home=check.hermes_home_key())
    entry = dict(r.detail, pid=r.pid)
    args = ["hermes", "dashboard", "--no-open", "--skip-build"]

    class Process:
        def cmdline(self):
            return args

        def is_running(self):
            return True

    monkeypatch.setattr(psutil, "Process", lambda pid: Process())
    monkeypatch.setattr(check.identity, "process_birth", lambda proc: 123.0)
    assert check.capture_local_dashboard(entry)
    assert not check.capture_local_dashboard(dict(entry, isolated=True))
    args.append("--unknown")
    assert not check.capture_local_dashboard(entry)
    r.detail["local_headless_dashboard"] = True
    plan = UpdatePlan.from_dict(UpdatePlan(runtimes=[r]).to_dict())
    for alive in (True, None):
        monkeypatch.setattr(check.identity, "_pid_alive_matches", lambda *a: alive)
        assert not check.missing_before_cleanup(plan)
    monkeypatch.setattr(check.identity, "_pid_alive_matches", lambda *a: False)
    candidates = check.missing_before_cleanup(plan)
    assert candidates == [r]
    calls = []
    monkeypatch.setattr(main_dashboard, "_respawn_dashboard_processes", lambda cmds: calls.extend(cmds))
    monkeypatch.setattr(main_dashboard, "_dashboard_listening", lambda *args: "127.0.0.1")
    check.recover_missing(candidates, set())
    assert not calls
    monkeypatch.setattr(main_dashboard, "_dashboard_listening", lambda *args: None)
    check.recover_missing(candidates, {901})
    check.recover_missing(candidates, set())
    assert len(calls) == 1 and calls[0][-7:] == args[1:4] + ["--host", "127.0.0.1", "--port", "9119"]
    for owner in ("desktop", "launchd", "systemd", "desktop-ssh"):
        plan.runtimes[0].supervisor = owner
        assert not check.missing_before_cleanup(plan)


def test_lost_dashboard_prints_how_to_relaunch(capsys):
    from hermes_cli.update_dashboard_successor import report_lost

    report_lost(UpdatePlan(runtimes=[planned()]), {901})
    assert "relaunch `hermes dashboard`" in capsys.readouterr().out


def test_actual_listener_and_registration_are_both_required(monkeypatch):
    import socket
    from hermes_cli import update_dashboard_successor as check

    r = planned()
    plan = UpdatePlan(runtimes=[r])
    live = []
    monkeypatch.setattr(check.identity, "ledger_entries", lambda **kw: live)
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        r.detail["port"] = server.getsockname()[1]
        server.listen()
        assert lost_serves(plan, set(), set(), wait=0) == {901}
        live.append(dict(r.detail, pid=902, purpose="dashboard", create_time=456.0))
        assert not lost_serves(plan, set(), set(), wait=0)
    assert lost_serves(plan, set(), set(), wait=0) == {901}