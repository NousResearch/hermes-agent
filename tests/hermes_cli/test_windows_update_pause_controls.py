"""Windows pause protocol on the host's real control transport, without stopping any processes."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from gateway.control_socket import GatewayControlServer
from gateway.shutdown_watchdog import resolve_shutdown_watchdog_delay
from hermes_cli import update_cancel_gate as gate
from hermes_cli import update_cmd_windows as windows
from hermes_cli import update_pause_record as record
from hermes_cli.web_routers import update_wait


@pytest.fixture
def action(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_ACTION_ID", "windows-pause-test")
    return os.environ["HERMES_ACTION_ID"]


@pytest.mark.asyncio
@pytest.mark.parametrize("choice", ["cancel", "force", "finish", "idle", "unbounded"])
async def test_only_commit_can_send_a_stop(tmp_path, action, capsys, choice, monkeypatch):
    if choice == "unbounded":
        monkeypatch.setattr("hermes_cli.update_cmd_fleet._gateway_drain_budget", lambda: float("inf"))
    pid = os.getpid()
    proc = SimpleNamespace(profile="default", path=tmp_path)
    marker = tmp_path / ".gateway-planned-stop.json"
    replies = []
    stops = []
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    busy = choice != "idle"

    def work():
        replies.append(busy)
        if len(replies) == 2:
            loop.call_soon_threadsafe(ready.set)
        # A delegation need not contribute to an older gateway's agent count.
        return {"pid": pid, "active_agents": 0, "active_work": [{"kind": "delegation"}] if busy else []}

    def pause(params):
        stops.append((gate.read_gate_state(), params, marker.exists()))
        loop.call_soon_threadsafe(ready.set)
        return {"pid": pid, "pausing": True, "force": bool(params.get("force"))}

    server = GatewayControlServer(tmp_path, verb_handlers={"active-work": work, "pause-for-update": pause})
    assert await server.start()
    task = asyncio.create_task(asyncio.to_thread(windows._request_socket_pauses, [pid], {pid: proc}, set()))
    try:
        if busy:
            await asyncio.wait_for(ready.wait(), 10)
            assert not stops and not marker.exists()
            state = update_wait.detect_update_wait_state(capsys.readouterr().out.splitlines(),
                                                         running=True, action_id=action)
            assert state["waiting_for_idle"] and state["can_cancel"]
            assert (state["wait_remaining_s"] is None) == (choice == "unbounded")
            if choice == "cancel":
                assert update_wait.claim_action_cancel(action)
                with pytest.raises(RuntimeError, match="cancelled"):
                    await task
                assert not stops and not marker.exists() and not gate.read_pause_targets(action)
                return
            if choice in ("force", "unbounded"):
                assert await asyncio.to_thread(update_wait.escalate_running_update_force, action)
                assert not update_wait.claim_action_cancel(action)
            else:
                busy = False
        profiles, legacy, acks = await asyncio.wait_for(asyncio.shield(task), 10)
        assert stops == [("committed", {"force": True} if choice in ("force", "unbounded") else {}, False)]
        assert profiles == {"default": pid} and not legacy and len(acks) == 1
        assert not marker.exists() and not gate.read_pause_targets(action)
    finally:
        busy = False
        if not task.done():
            await asyncio.wait_for(task, 10)
        await server.stop()


@pytest.mark.platforms("windows")
@pytest.mark.asyncio
async def test_force_refuses_a_replacement_on_the_same_pipe(tmp_path, action):
    pid = os.getpid()
    fleet = {pid: SimpleNamespace(profile="default", path=tmp_path)}
    # The home and PID still match, but the prepared gateway's birth no longer does.
    token = {"profiles": {"default": pid}, "identities": {str(pid): "ct:0.000"}}
    record.mark_stop_requested(token, [pid])
    stops = []

    def pause(params):
        stops.append(params)
        return {"pid": pid, "pausing": True}

    server = GatewayControlServer(tmp_path, verb_handlers={"pause-for-update": pause})
    assert await server.start()
    try:
        with pytest.raises(RuntimeError, match="Could not deliver"):
            await asyncio.to_thread(windows._request_socket_pauses, [pid], fleet, set(), force=True, intended=token)
        assert not stops and not token["stop_prepared"]
    finally:
        await server.stop()


@pytest.mark.parametrize("failure", ["cancel", "timeout", "wrong-pid", "lost", "busy", "missing", "no-targets"])
def test_preparation_is_fleet_wide_before_even_a_legacy_marker(tmp_path, action, monkeypatch, failure):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    fleet = {11: SimpleNamespace(profile="old", path=first), 22: SimpleNamespace(profile="new", path=second)}
    requests = []

    def exchange(home, verb, **kwargs):
        if verb == "pause-for-update":
            requests.append(home)
        if home == first or failure == "missing":
            return None, False
        if failure == "timeout":
            return None, True
        if failure == "lost" and verb == "active-work":
            return None, False
        if failure == "cancel" and verb == "active-work":
            assert gate.request_cancel(action)
        return {"pid": 33 if failure == "wrong-pid" else 22,
                "active_agents": int(failure in ("busy", "no-targets")), "active_work": []}, True

    monkeypatch.setattr("hermes_cli.update_cmd_fleet._gateway_drain_budget", lambda: 0.0)
    monkeypatch.setattr("gateway.control_socket.query_gateway_control_checked", exchange)
    if failure == "missing":
        monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: pid * 100)
        monkeypatch.setattr("hermes_cli.main._venv_launcher_ancestors", lambda pids: [])
        monkeypatch.setattr("hermes_cli.main._wait_for_windows_update_gateway_exit", lambda pids, timeout: set())
        monkeypatch.setattr("gateway.status.terminate_pid", lambda *a, **k: pytest.fail("unexpected termination"))
        windows._stop_windows_gateways(list(fleet), fleet, set(), [], [])
        assert (first / ".gateway-planned-stop.json").exists()
        assert (second / ".gateway-planned-stop.json").exists()
        return
    if failure == "no-targets":
        # A sharing violation can leave the action gate writable but its target list unavailable.
        monkeypatch.setattr(gate, "record_pause_targets", lambda targets: None)
    with pytest.raises(RuntimeError, match="controls" if failure == "no-targets" else None):
        windows._request_socket_pauses(list(fleet), fleet, set())
    assert not requests and not list(tmp_path.glob("*/.gateway-planned-stop.json"))
    assert not gate.read_pause_targets(action)


@pytest.mark.parametrize("discovery", ["same", "reused", "unverified"])
def test_legacy_marker_only_targets_the_discovered_process(action, tmp_path, monkeypatch, discovery):
    from gateway import status

    pid = os.getpid()
    birth = status.get_process_start_time(pid)
    assert birth is not None
    seen = {"same": birth, "reused": birth - 1, "unverified": None}[discovery]
    fleet = {pid: SimpleNamespace(profile="default", path=tmp_path)}
    monkeypatch.setattr("hermes_cli.main._venv_launcher_ancestors", lambda pids: [])
    monkeypatch.setattr("hermes_cli.main._wait_for_windows_update_gateway_exit", lambda pids, timeout: set())
    monkeypatch.setattr(status, "terminate_pid", lambda *a, **k: pytest.fail("unexpected termination"))
    sent = []
    windows._stop_windows_gateways([pid], fleet, set(), [], [], born={pid: seen}, on_request=sent.append)
    assert status.planned_stop_marker_targets_self() is (discovery == "same")
    assert sent == ([pid] if discovery == "same" else [])


def test_cancel_is_a_clean_cli_refusal_before_a_stop(action, tmp_path, monkeypatch, capsys):
    from hermes_cli import update_cmd

    assert gate.request_cancel(action)
    fleet = {11: SimpleNamespace(profile="default", path=tmp_path)}
    monkeypatch.setattr("hermes_cli.main._pause_windows_gateways_for_update",
                        lambda: windows._request_socket_pauses([11], fleet, set()))
    with pytest.raises(SystemExit) as exc:
        update_cmd._pause_gateways_for_update(SimpleNamespace(force=False, no_gateway_restart=False))
    assert exc.value.code == 1 and "Update cancelled before modifying files" in capsys.readouterr().out
    assert not (tmp_path / ".gateway-planned-stop.json").exists()


def test_force_during_final_busy_probe_wins_the_deadline(tmp_path, action, monkeypatch):
    stops = []

    def exchange(path, verb, **kwargs):
        if verb == "active-work":
            assert gate.claim_force(action)
        if verb == "pause-for-update":
            stops.append(kwargs["params"])
            return {"pid": 22, "pausing": True, "force": True, "drain_timeout": 0}, True
        return {"pid": 22, "active_agents": 1, "active_work": []}, True

    monkeypatch.setattr("hermes_cli.update_cmd_fleet._gateway_drain_budget", lambda: 0.0)
    monkeypatch.setattr("gateway.control_socket.query_gateway_control_checked", exchange)
    monkeypatch.setenv("HERMES_RESTART_DRAIN_TIMEOUT", "inf")
    _, _, acks = windows._request_socket_pauses([22], {22: SimpleNamespace(profile="default", path=tmp_path)}, set())
    assert stops == [{"force": True}] and gate.read_gate_state() == "committed"
    # Force has no work grace, but interrupted jobs can still take the entire shutdown leash.
    assert resolve_shutdown_watchdog_delay(0) < windows._gateway_drain_timeout(acks) < float("inf")


@pytest.mark.parametrize("late,restored,retry", [(True, True, None), (False, True, None),
                                                 (True, False, None), (True, True, 31), (True, True, 33)])
def test_partial_socket_failure_restarts_only_exited_siblings(tmp_path, action, monkeypatch, capsys, late, restored, retry):
    from hermes_cli import update_cmd

    pid = os.getpid()
    home = tmp_path / "current"
    home.mkdir()
    exited = tmp_path / "exited"
    exited.mkdir()
    fleet = {31: SimpleNamespace(profile="exited", path=exited),
             pid: SimpleNamespace(profile="current", path=home),
             17: SimpleNamespace(profile="legacy", path=tmp_path)}
    token = {"profiles": {p.profile: k for k, p in fleet.items()}, "pause_id": "test-partial",
             "identities": {str(pid): record.identity()["ct"], "31": "ct:0.000"}}
    adopted = None
    if retry:
        adopted = {"profiles": {"exited": retry, "other": 44}, "identities": {str(retry): "ct:0.000", "44": "ct:0.000"},
                   "stop_prepared": [str(retry), "44"], "stop_requested": [str(retry), "44"], "stop_sent": []}
        record.merge_into(token, adopted)
    record.mark_stop_requested(token, fleet)
    sent = []
    relaunches = []
    waits = []

    def wait(pids, timeout):
        assert 0 < timeout < float("inf")
        body = record.read()
        assert body and set(body["token"]["stop_prepared"]) == {str(p) for p in pids} | ({str(retry), "44"} if retry else set())
        waits.append(set(pids))
        return {pid} & set(pids)

    # The first sibling is still tearing down when the second dispatch fails.
    is_live = record.identity_is_live
    monkeypatch.setattr(record, "identity_is_live", lambda ident: not waits if str(ident["pid"]) == "31" else is_live(ident))

    def resume(ready):
        relaunches.append(dict(ready["profiles"]))
        if not restored:
            raise RuntimeError("not ready")
        ready.update(profiles={}, resume_needed=False)

    def exchange(path, verb, **kwargs):
        if path == tmp_path:
            return None, False
        if path == exited:
            return {"pid": 31, "active_agents": 0, "active_work": [], "pausing": True}, True
        if verb == "pause-for-update":
            sent.append(gate.read_gate_state())
            return None, late  # reached: callback may still be queued, otherwise no delivery
        return {"pid": pid, "active_agents": 0, "active_work": []}, True

    monkeypatch.setattr("gateway.control_socket.query_gateway_control_checked", exchange)
    monkeypatch.setattr("hermes_cli.main._venv_launcher_ancestors", lambda pids: [])
    monkeypatch.setattr("hermes_cli.main._wait_for_windows_update_gateway_exit", wait)
    monkeypatch.setattr("gateway.status.terminate_pid", lambda *a, **k: pytest.fail("unexpected termination"))
    monkeypatch.setattr(windows, "_resume_windows_gateways_after_update", resume)
    monkeypatch.setattr("hermes_cli.main._pause_windows_gateways_for_update",
                        lambda: windows._stop_windows_gateways(list(fleet), fleet, set(), [], [], intended=token,
                                                               adopted=adopted))
    with pytest.raises(SystemExit) as exc:
        update_cmd._pause_gateways_for_update(SimpleNamespace(force=False, no_gateway_restart=False))
    assert exc.value.code == 1 and "before modifying files" in capsys.readouterr().out
    assert waits == [{31, pid} if late else {31}]
    assert relaunches == [{"exited": 31}]
    assert sent == ["committed"] and not gate.request_cancel(action)
    assert not list(tmp_path.rglob(".gateway-planned-stop.json"))
    body = record.read()
    if not late:
        assert body is None
    else:
        assert body and body["owner"] == record.UNOWNED
        owed = body["token"]
        expected = {"current": pid} if restored else {"current": pid, "exited": 31}
        if retry:
            expected["other"] = 44
        assert owed["profiles"] == expected
        assert set(owed["stop_prepared"]) == {str(p) for p in owed["profiles"].values()}
        assert str(pid) not in owed["stop_sent"]
        recovered, _ = record.adopt_orphans()
        assert recovered is not None and recovered["profiles"] == expected


def test_retry_holds_the_current_gateway_not_its_previous_pid(action):
    # The previous updater died before verifying the replacement. Our stop is still in flight.
    pid = os.getpid()
    adopted = {"profiles": {"default": 5000001, "other": 5000002},
               "identities": {"5000001": "ct:0.000", "5000002": "ct:0.000"},
               "stop_requested": ["5000001", "5000002"], "stop_sent": ["5000001", "5000002"]}
    token = {"profiles": {"default": pid}, "identities": {str(pid): record.identity()["ct"]}}
    record.record_pause(token, adopted, [])
    record.mark_stop_requested(token, [pid])
    record.mark_stop_prepared(token, pid)
    windows._rollback_socket_pauses(token, adopted, {pid})

    recovered, _ = record.adopt_orphans()
    assert recovered is not None
    draining = record.split_draining(recovered)
    assert draining["profiles"] == {"default": pid}
    assert draining["stop_prepared"] == [str(pid)] and not draining["stop_sent"]
    assert recovered["profiles"] == {"other": 5000002}


def test_in_flight_socket_debt_survives_split_then_adoption(action):
    pid = os.getpid()
    key = str(pid)
    token = {"resume_needed": True, "profiles": {"default": pid}, "identities": {key: record.identity()["ct"]},
             "stop_requested": [key], "stop_prepared": [key], "stop_sent": []}
    record.write(token)
    body = record.read()
    assert body is not None
    saved = body["token"]
    draining = record.split_draining(record.drop_never_stopped(saved))
    adopted = record.merge_into({"profiles": {}, "stop_requested": []}, draining)
    assert adopted["profiles"] == {"default": pid}
    assert adopted["stop_prepared"] == [key]
    assert record.split_draining(record.drop_never_stopped(adopted))["profiles"] == {"default": pid}


@pytest.mark.parametrize("mode", ["unmapped-replacement", "mapped-replacement"])
def test_retry_ignores_adopted_unmapped_debt_when_probing_listeners(tmp_path, action, monkeypatch, mode):
    from hermes_cli import main

    pid = os.getpid()
    home = tmp_path / "unmapped"
    home.mkdir()
    stale = {"pid": 5000001, "argv": ["hermes", "gateway"], "home": str(home), "ct": 1, "host": False}
    record.write({
        "pause_id": "prior-pause", "profiles": {}, "unmapped": [stale],
        "identities": {"5000001": "ct:0.000"}, "stop_requested": ["5000001"], "stop_sent": ["5000001"],
    }, owner=record.UNOWNED)
    profiles = {pid: SimpleNamespace(profile="extra", path=home)} if mode == "mapped-replacement" else {}
    monkeypatch.setattr(main, "_is_windows", lambda: True)
    monkeypatch.setattr(windows, "_discover_windows_gateways", lambda: (profiles, [], set(), [pid]))
    monkeypatch.setattr("hermes_cli.update_fleet_scope.gateway_pid_home", lambda p: str(home) if p == pid else None)
    monkeypatch.setattr("hermes_cli.gateway._capture_gateway_argv", lambda p: ["hermes", "gateway"])
    monkeypatch.setattr("hermes_cli.gateway_restart_env.restart_argv_is_host_gateway", lambda *a, **k: False)
    monkeypatch.setattr(windows, "_record_attested_cold_start_profiles", lambda *a: None)
    monkeypatch.setattr(main, "_venv_launcher_ancestors", lambda pids: [])
    monkeypatch.setattr(main, "_wait_for_windows_update_gateway_exit", lambda pids, timeout: set())
    monkeypatch.setattr("gateway.status.terminate_pid", lambda *a, **k: pytest.fail("unexpected termination"))
    paused = []

    def exchange(path, verb, **kwargs):
        assert path == home
        if verb == "identify":
            return {"pid": pid}, True
        if verb == "pause-for-update":
            paused.append(kwargs.get("params"))
            return {"pid": pid, "pausing": True, "drain_timeout": 0.0}, True
        return {"pid": pid, "active_agents": 0, "active_work": []}, True

    monkeypatch.setattr("gateway.control_socket.query_gateway_control_checked", exchange)
    token = windows._pause_windows_gateways_for_update(force=True)
    assert token is not None
    assert paused == [{"force": True}]
    assert stale in token["unmapped"]
    if mode == "mapped-replacement":
        assert token["profiles"] == {"extra": pid}
    else:
        assert any(u["pid"] == pid and u["home"] == str(home) for u in token["unmapped"])


@pytest.mark.parametrize("case", ["unanswered-stuck-acked-exited", "unanswered-stuck-acked-live", "unanswered-exits-acked-waits"])
def test_infinite_ack_does_not_extend_unanswered_socket_exit_wait(tmp_path, action, monkeypatch, case):
    pid = os.getpid()
    acked_home, late_home = tmp_path / "acked", tmp_path / "late"
    acked_home.mkdir()
    late_home.mkdir()
    fleet = {31: SimpleNamespace(profile="acked", path=acked_home),
             pid: SimpleNamespace(profile="late", path=late_home)}
    token = {"profiles": {"acked": 31, "late": pid}, "pause_id": "test-mixed-budget",
             "identities": {"31": "ct:0.000", str(pid): record.identity()["ct"]}}
    record.mark_stop_requested(token, fleet)
    expected_bound = resolve_shutdown_watchdog_delay(0.0) + 15.0
    waits = []
    relaunches = []

    def exchange(path, verb, **kwargs):
        if path == acked_home:
            return {"pid": 31, "active_agents": 0, "active_work": [], "pausing": True, "drain_timeout": float("inf")}, True
        if verb == "pause-for-update":
            return None, True
        return {"pid": pid, "active_agents": 0, "active_work": []}, True

    def wait(pids, timeout):
        waits.append((list(pids), timeout))
        if len(waits) == 1:
            if case == "unanswered-stuck-acked-exited":
                return {pid}
            if case == "unanswered-stuck-acked-live":
                return {31, pid}
            return {31}
        return set()

    is_live = record.identity_is_live
    monkeypatch.setattr(record, "identity_is_live",
                        lambda ident: (case != "unanswered-stuck-acked-exited") if str(ident["pid"]) == "31" else is_live(ident))

    def resume(ready):
        relaunches.append(dict(ready["profiles"]))
        ready.update(profiles={}, resume_needed=False)

    monkeypatch.setattr("gateway.control_socket.query_gateway_control_checked", exchange)
    monkeypatch.setattr("hermes_cli.main._venv_launcher_ancestors", lambda pids: [])
    monkeypatch.setattr("hermes_cli.main._wait_for_windows_update_gateway_exit", wait)
    monkeypatch.setattr("gateway.status.terminate_pid", lambda *a, **k: pytest.fail("unexpected termination"))
    monkeypatch.setattr(windows, "_resume_windows_gateways_after_update", resume)

    if case == "unanswered-exits-acked-waits":
        profiles = windows._stop_windows_gateways([31, pid], fleet, set(), [], [], intended=token)
        assert profiles == {"acked": 31, "late": pid}
        assert waits == [([31, pid], expected_bound), ([31], float("inf"))]
        assert relaunches == []
    else:
        with pytest.raises(windows._SocketPauseFailed):
            windows._stop_windows_gateways([31, pid], fleet, set(), [], [], intended=token)
        assert waits == [([31, pid], expected_bound)]
        body = record.read()
        assert body and body["owner"] == record.UNOWNED
        owed = body["token"]
        if case == "unanswered-stuck-acked-exited":
            assert relaunches == [{"acked": 31}]
            assert owed["profiles"] == {"late": pid}
        else:
            assert relaunches == []
            assert owed["profiles"] == {"acked": 31, "late": pid}
        assert str(pid) in owed["stop_prepared"] and str(pid) not in owed["stop_sent"]


def test_windows_wait_details_name_the_holding_work_units(tmp_path, monkeypatch, capsys):
    """The Windows drain wait used to print gateway PIDs only; it must name the holding units
    (like POSIX's drain report) while leaving restart-safe external cron out of the holding set."""
    home = tmp_path / "home"
    home.mkdir()
    replies = {
        11: {"pid": 11, "active_agents": 2, "active_work": [
            {"kind": "chat", "session": "telegram:dm:1", "pid": 11, "elapsed_s": 95.0,
             "model": "test/model", "current_tool": "terminal", "waiting_for_user": True},
            {"kind": "cron", "job_id": "job-safe", "pid": 4242, "external": True, "restart_safe": True},
        ]},
        12: {"pid": 12, "active_agents": 1, "active_work": [
            {"kind": "delegation", "delegation_id": "del-1", "pid": 12, "elapsed_s": 300.0,
             "goal": "background research"},
        ]},
    }

    def exchange(path, verb, **kwargs):
        for pid, reply in replies.items():
            if path.name == str(pid):
                return reply, True
        raise AssertionError(f"unexpected home {path}")

    monkeypatch.setattr("gateway.control_socket.query_gateway_control_checked", exchange)
    listeners = {pid: home / str(pid) for pid in replies}
    for listener in listeners.values():
        listener.mkdir()
    busy, details = windows._windows_wait_details(listeners)
    assert busy == ["11", "12"]
    windows._print_windows_drain_units(details, 1885.0)
    out = capsys.readouterr().out
    assert "chat turn telegram:dm:1" in out and "tool terminal" in out
    assert "background delegation del-1" in out and "background research" in out
    assert "approval or clarify" in out
    assert "job-safe" not in out  # restart-safe external cron survives the stop, so it is not holding


def test_windows_wait_details_fall_back_to_count_without_unit_details(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr("gateway.control_socket.query_gateway_control_checked",
                        lambda path, verb, **kw: ({"pid": 11, "active_agents": 1, "active_work": []}, True))
    busy, details = windows._windows_wait_details({11: home})
    assert busy == ["11"] and details == [(11, home, 1, [])]
