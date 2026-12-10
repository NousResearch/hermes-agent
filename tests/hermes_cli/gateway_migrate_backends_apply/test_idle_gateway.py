"""This home's gateway running outside its service, started to end itself when idle (``gateway run --quiet
--idle-exit``: an old backend's relay under ``dashboard.sessions: gateway``, or a chat window's own) and with
no work running, is no blocker: stopping it interrupts nobody, so the move stops it with the old backend and
the gateway service takes over. One with work running, one whose work cannot be read, and one started without
``--idle-exit`` (by hand or by another program) need ``--force-interrupt`` as before, with the same text."""

from __future__ import annotations

import json
import os

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from tests.hermes_cli.test_gateway_migrate_backends_apply import (
    _BACKEND_PID,
    FakeHost,
    _args,
    _config_files,
    _nothing_applied,
    _plan,
)

_GW = 6041
_BY = {"relay": ({"parent": _BACKEND_PID}, "started by the old backend for its chats"),
       # The backend was restarted and reattached: the gateway's first parent is gone (macOS never has one).
       "relay-after-backend-restart": ({"parent": 1}, "started by a chat window"),
       "chat-window": ({"parent": 9090}, "started by a chat window"),
       "parent-unreadable": ({"parent": None}, "started by a chat window"),
       "pid-reused": ({"parent": _BACKEND_PID, "start_time": 1}, "started by a chat window")}
_OLD_TEXT = {True: "started by a chat window; it ends by itself when idle", False: "started by hand or by another program"}
_BUSY = [({"chats": 1}, "; 1 chat(s) running on it"), ({"chats": None}, "; its chats cannot be read"),
         ({"chats": 1, "kinds": ["cron"]}, "; 1 task(s) (cron) running on it"),
         ({"chats": 3, "kinds": ["cron", "delegation"]}, "; 3 task(s) (cron, delegation) running on it"),
         ({"idle_exit": False}, ""), ({"idle_exit": False, "parent": _BACKEND_PID, "chats": 2}, "; 2 chat(s) running on it")]
_BUSY_IDS = ["running-turn", "unreadable", "cron-job", "mixed-work", "no-idle-exit", "no-idle-exit-busy"]


def _host(home, **stray):
    host = FakeHost(home)
    host.stray_pid = _GW
    host.stray = {_GW: {"idle_exit": True, "chats": 0, "parent": _BACKEND_PID, "start_time": 1000 + _GW, **stray}}
    return host


def _appears_after_the_check(host):
    host.stray_pid = None
    real = host.install_gateway

    def install_then_start():
        real()
        host.stray_pid = _GW
    host.install_gateway = install_then_start


@pytest.mark.parametrize("who", list(_BY))
def test_an_idle_gateway_that_ends_itself_is_no_blocker_and_is_stopped_with_the_old_backend(home, capsys, who):
    stray, started = _BY[who]
    host = _host(home, **stray)

    code, out = _plan(host, capsys)
    plan = out["plan"]
    assert code == engine.EXIT_OK and plan["blockers"] == [] and plan["forceable_blockers"] == []
    assert plan["takes_over"] == [f"Stops the gateway outside its service (pid {_GW}, {started}; nothing is running "
                                  f"on it): stopped with the old backend; the gateway service takes over."]

    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK  # no --force-interrupt

    assert host.calls.index("old_stop") < host.calls.index("stop_stray_gateway") < host.calls.index("gateway_start")
    assert host.stray_pid is None and engine.status_payload(host)["state"] == "done"
    assert engine.read_manifest(home)["stopped_gateway"] == {"pid": _GW}


def test_an_on_demand_gateway_the_update_restarted_is_stopped_with_the_move(home, capsys):
    """Measured on Ubuntu, `hermes update` from v0.23.x: a `hermes chat -q` before the update left an on-demand
    gateway (``gateway run --quiet --idle-exit``); the update paused it and replayed its argv, so its parent is
    the exited updater, not the old backend. Its runtime record is its own and names no running work."""
    host = _host(home, idle_exit=True, chats=0, parent=1, start_time=1000 + _GW)

    code, out = _plan(host, capsys)

    assert code == engine.EXIT_OK and out["plan"]["blockers"] == [] and out["plan"]["forceable_blockers"] == []
    assert out["plan"]["takes_over"] == [f"Stops the gateway outside its service (pid {_GW}, started by a chat "
                                         f"window; nothing is running on it): stopped with the old backend; the "
                                         f"gateway service takes over."]


@pytest.mark.parametrize(("stray", "chats"), _BUSY, ids=_BUSY_IDS)
def test_a_gateway_with_work_unreadable_work_or_no_idle_exit_needs_consent_with_the_old_text(home, capsys, stray, chats):
    host = _host(home, **stray)
    before = _config_files(home)
    what = _OLD_TEXT[stray.get("idle_exit", True)] + chats

    code, out = _plan(host, capsys)
    (blocker,) = out["plan"]["blockers"]
    assert code == engine.EXIT_BLOCKED and out["plan"]["forceable_blockers"] == [blocker]
    assert blocker.startswith(f"A gateway for this home runs outside its service (pid {_GW}, {what}). The move "
                              f"stops it and runs the gateway as a service in its place; re-run with "
                              f"--force-interrupt to allow that (or stop it first: ")
    assert out["plan"]["takes_over"] == [f"Stops the gateway running outside its service (pid {_GW}, {what}); "
                                         f"the gateway service takes over its chats and messaging bots."]

    assert engine.cmd_apply(host, _args()) == engine.EXIT_BLOCKED
    _nothing_applied(host, home, before)
    assert host.stray_pid == _GW


@pytest.mark.parametrize("who", ["relay", "relay-after-backend-restart"])
def test_an_idle_gateway_that_starts_after_the_check_is_stopped_with_the_old_backend(home, who):
    """The update restarts the backend just before it plans: its relay gateway may come up after the check."""
    host = _host(home, **_BY[who][0])
    _appears_after_the_check(host)

    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK

    assert host.calls.index("old_stop") < host.calls.index("stop_stray_gateway") < host.calls.index("gateway_start")
    assert host.stray_pid is None and engine.status_payload(host)["state"] == "done"


@pytest.mark.parametrize("stray", [s for s, _ in _BUSY], ids=_BUSY_IDS)
def test_any_other_gateway_that_starts_after_the_check_holds_the_stop_with_the_old_text(home, stray):
    host = _host(home, **stray)
    _appears_after_the_check(host)

    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLED_BACK

    assert "old_stop" not in host.calls and host.old == {"enabled": True, "active": True} and host.stray_pid == _GW
    assert (f"A gateway for this home started outside its service after the check (pid {_GW}); re-run with "
            f"--force-interrupt to let the move stop it.") in engine.status_payload(host)["message"]


@pytest.mark.parametrize(("chats", "says"), [(1, "1 chat(s) started"), (None, "A chat whose state cannot be read started")])
def test_a_chat_that_starts_on_the_idle_gateway_after_the_check_holds_the_stop(home, chats, says):
    host = _host(home)
    real = host.install_gateway

    def install_then_prompt():  # a prompt reaches the gateway while the move runs
        real()
        host.stray[_GW]["chats"] = chats
    host.install_gateway = install_then_prompt

    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLED_BACK

    assert "old_stop" not in host.calls and "stop_stray_gateway" not in host.calls
    assert host.old == {"enabled": True, "active": True} and host.stray_pid == _GW
    assert f"{says} on this home's gateway after the check (pid {_GW})" in engine.status_payload(host)["message"]


def test_a_chat_that_starts_while_the_old_backend_is_being_stopped_is_not_cut_off(home):
    """The gateway's work is read again right before its stop: the old backend's stop and the wait for its
    port take up to half a minute. A turn that began meanwhile keeps its gateway; the move is rolled back."""
    host = _host(home)
    before = _config_files(home)
    real = host.old_stop

    def stop_then_prompt(rec):
        real(rec)
        host.stray[_GW]["chats"] = 1
    host.old_stop = stop_then_prompt

    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLED_BACK

    assert "stop_stray_gateway" not in host.calls and "gateway_start" not in host.calls and host.stray_pid == _GW
    assert _config_files(home) == before and host.old == {"enabled": True, "active": True}
    assert (f"1 chat(s) started on this home's gateway outside its service (pid {_GW}) while the old backend was "
            f"being stopped") in engine.status_payload(host)["message"]


def test_a_cron_job_that_starts_while_the_old_backend_is_being_stopped_keeps_its_gateway(home):
    """A one-shot cron job cut off by the stop ends in error with nothing to retry it."""
    host = _host(home)
    real = host.old_stop

    def stop_then_job(rec):
        real(rec)
        host.stray[_GW].update(chats=1, kinds=["cron"])
    host.old_stop = stop_then_job

    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLED_BACK

    assert "stop_stray_gateway" not in host.calls and "gateway_start" not in host.calls and host.stray_pid == _GW
    assert host.old == {"enabled": True, "active": True}
    assert (f"1 task(s) (cron) started on this home's gateway outside its service (pid {_GW}) while the old backend "
            f"was being stopped") in engine.status_payload(host)["message"]


def test_a_rollback_after_the_idle_gateway_was_stopped_starts_only_the_old_backend(home):
    """Nothing is recorded to put that gateway back: a relaying backend or a chat window starts one when needed."""
    host = _host(home)
    before = _config_files(home)
    host.fail_at["gateway_start"] = RuntimeError("gateway_start broke")

    assert engine.cmd_apply(host, _args()) == engine.EXIT_ROLLED_BACK

    assert "stop_stray_gateway" in host.calls and host.calls[-1] != "stop_stray_gateway"
    assert _config_files(home) == before and host.old == {"enabled": True, "active": True}
    assert host.gw == {"installed": False, "enabled": False, "active": False}
    assert engine.read_manifest(home)["stopped_gateway"] == {"pid": _GW}


def test_a_restore_after_such_a_move_starts_the_old_backend_again(home):
    host = _host(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK

    assert engine.restore(host, yes=True) == engine.EXIT_OK

    assert host.old == {"enabled": True, "active": True} and host.gw["active"] is False
    assert engine.read_manifest(home)["stopped_gateway"] == {"pid": _GW}


# --- what the real host reads: the gateway's work, live, and only when the answer is that process's


def _record(home, pid, *, age_s=0, **fields):
    """A ``gateway_state.json`` as a gateway *pid* writes it, last refreshed *age_s* ago."""
    from datetime import UTC, datetime, timedelta

    from gateway import status
    record = {**status._build_runtime_status_record(), "pid": pid, "gateway_state": "running", **fields,
              "updated_at": (datetime.now(UTC) - timedelta(seconds=age_s)).isoformat()}
    (home / "gateway_state.json").write_text(json.dumps(record), encoding="utf-8")


def _socket(monkeypatch, answers):
    """The control socket of this home's gateway: *answers* by verb (a missing verb or None: no answer)."""
    from gateway import control_socket
    monkeypatch.setattr(control_socket, "query_gateway_control", lambda home, verb, **kw: answers.get(verb))


_ME = os.getpid()
_CRON = {"active_agents": 1, "active_work": [{"kind": "cron", "job_id": "j1", "elapsed_s": 3}]}
_IDLE = {"active_agents": 0, "active_work": []}


@pytest.mark.parametrize(("socket", "record", "expected"), [
    # A cron job's script runs: the socket lists it, the disk record still says 0 (it lags, and never counted it).
    ({"identify": {"pid": _ME}, "active-work": _CRON}, {"active_agents": 0}, (1, ["cron"])),
    ({"identify": {"pid": _ME}, "active-work": {"active_agents": 2, "active_work": [
        {"kind": "chat", "session": "s"}, {"kind": "delegation", "delegation_id": "d"}]}}, {"active_agents": 0},
     (2, ["delegation"])),
    ({"identify": {"pid": _ME}, "active-work": {"active_agents": 1, "active_work": [{"kind": "chat", "session": "s"}]}},
     None, (1, [])),
    ({"identify": {"pid": _ME}, "active-work": _IDLE}, {"active_agents": 0}, (0, [])),
    # An older gateway: no socket, or one that does not know the verb. Its fresh record answers.
    ({}, {"active_agents": 0}, (0, [])),
    ({"identify": {"pid": _ME}}, {"active_agents": 0}, (0, [])),
    ({}, {"active_agents": 2}, (2, [])),
    # No live answer that is this process's: unreadable.
    ({"identify": {"pid": _ME + 1}, "active-work": _IDLE}, {"active_agents": 0}, (None, [])),
    ({}, {"active_agents": 0, "age_s": 3600}, (None, [])),
    ({}, None, (None, [])),
    ({}, {"active_agents": 0, "pid": 1}, (None, [])),
], ids=["cron-live-disk-zero", "chat-and-delegation", "chat", "idle-live", "no-socket-fresh-record",
        "socket-without-the-verb", "no-socket-busy-record", "answer-from-another-pid", "no-answer-stale-record",
        "no-answer-no-record", "record-of-another-pid"])
def test_the_host_reads_the_gateways_work_live_and_only_from_that_process(home, monkeypatch, socket, record, expected):
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    _socket(monkeypatch, socket)
    if record is not None:
        _record(home, record.pop("pid", _ME), **record)

    stray = SystemHost(home).stray_gateway(_ME)

    assert (stray["chats"], stray["kinds"]) == expected


@pytest.mark.parametrize("force", [False, True], ids=["plain", "force-interrupt"])
def test_a_gateway_run_by_a_custom_system_unit_needs_manual_steps_never_force_interrupt(home, capsys, force):
    """#160209: a custom system unit (``hermes@agent.service``) runs the gateway as its MainPID and the old
    dashboard in its cgroup. The move must name the unit and refuse, even with --force-interrupt, never offer to
    stop the gateway and replace it with a user service."""
    host = _host(home, idle_exit=False, system_unit="hermes@agent.service")
    before = _config_files(home)

    code, out = _plan(host, capsys, force_interrupt=force)
    (blocker,) = out["plan"]["blockers"]
    assert code == engine.EXIT_BLOCKED and out["plan"]["forceable_blockers"] == [] and out["plan"]["takes_over"] == []
    assert "systemd system unit hermes@agent.service" in blocker and "--force-interrupt" not in blocker
    assert "sudo systemctl restart hermes@agent.service" in blocker

    assert engine.cmd_apply(host, _args(force_interrupt=force)) == engine.EXIT_BLOCKED
    _nothing_applied(host, home, before)
    assert host.stray_pid == _GW


@pytest.mark.parametrize("when", ["before-old-stop", "after-old-stop"])
def test_a_system_gateway_that_starts_after_the_check_is_never_stopped_even_with_force(home, when):
    """#160209 review: consent covers gateways this command may stop, never a system unit's own."""
    host = _host(home, idle_exit=False, system_unit="hermes@agent.service")
    host.stray_pid = None
    hook = "install_gateway" if when == "before-old-stop" else "old_stop"
    real = getattr(host, hook)

    def then_appear(*a):
        real(*a)
        host.stray_pid = _GW
    setattr(host, hook, then_appear)

    assert engine.cmd_apply(host, _args(force_interrupt=True)) == engine.EXIT_ROLLED_BACK

    assert "stop_stray_gateway" not in host.calls and host.stray_pid == _GW
    assert ("old_stop" in host.calls) is (when == "after-old-stop")
    assert "systemd system unit hermes@agent.service" in engine.status_payload(host)["message"]


def test_a_gateway_that_starts_after_the_last_check_is_never_stopped_even_with_force(home, monkeypatch):
    """#160209 review: the final stop's check sees no gateway; one started right after it is left alone."""
    host = _host(home, idle_exit=False, system_unit="hermes@agent.service")
    host.stray_pid = None
    real_stop = engine._stop_stray_gateway

    def a_gateway_starts_right_after_the_check(run, *, consent):
        real_state = host.gateway_state

        def state_then_start():
            gs = real_state()
            host.gateway_state, host.stray_pid = real_state, _GW
            return gs
        host.gateway_state = state_then_start
        return real_stop(run, consent=consent)
    monkeypatch.setattr(engine, "_stop_stray_gateway", a_gateway_starts_right_after_the_check)

    engine.cmd_apply(host, _args(force_interrupt=True))

    assert "stop_stray_gateway" not in host.calls and host.stray_pid == _GW


@pytest.mark.parametrize(("now", "owner"), [(_ME + 1, None), (_ME, ("hermes@agent.service", "system"))],
                         ids=["replaced", "system-unit"])
def test_the_host_stops_only_the_gateway_it_checked(home, monkeypatch, now, owner):
    from hermes_cli import gateway as gw
    from hermes_cli import main_dashboard
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    monkeypatch.setattr(SystemHost, "gateway_state", lambda self: {"running_pid": now, "active": False})
    monkeypatch.setattr(main_dashboard, "_systemd_owner_for_pid", lambda pid: owner)
    monkeypatch.setattr(gw, "stop_profile_gateway", lambda: pytest.fail("stopped a gateway that was not checked"))

    with pytest.raises(RuntimeError, match="changed since the check"):
        SystemHost(home).stop_stray_gateway(_ME)


def test_the_host_never_signals_a_gateway_that_replaced_the_checked_one(home, monkeypatch):
    """#160209 review: the checked pid passes the host's guard, then a replacement owns the PID file."""
    from hermes_cli import gateway as gw
    from hermes_cli import main_dashboard
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    signalled, swept, now = [], [], iter([_ME + 1])
    monkeypatch.setattr(SystemHost, "gateway_state", lambda self: {"running_pid": _ME, "active": False})
    monkeypatch.setattr(SystemHost, "gateway_pid", lambda self: next(now, None))
    monkeypatch.setattr(SystemHost, "sleep", lambda self, seconds: None)
    monkeypatch.setattr(main_dashboard, "_systemd_owner_for_pid", lambda pid: None)
    monkeypatch.setattr(gw, "_owned_gateway_pid", lambda: _ME + 1)  # the replacement
    monkeypatch.setattr(gw, "is_windows", lambda: False)
    monkeypatch.setattr(gw, "_mark_planned_stop", lambda pid: signalled.append(("planned-stop", pid)))
    monkeypatch.setattr(gw.os, "kill", lambda pid, sig: signalled.append((pid, sig)))
    monkeypatch.setattr(gw, "_reap_unsupervised_gateway_orphans", lambda **kw: swept.append(kw))

    try:
        SystemHost(home).stop_stray_gateway(_ME)
        error = ""
    except RuntimeError as exc:
        error = str(exc)

    assert signalled == [] and swept == []
    assert "changed since the check" in error


def test_a_hybrid_cgroup_host_restarts_a_user_unit_through_its_own_manager(monkeypatch):
    """#160209 review: ``0::/`` beside a v1 ``name=systemd`` user-unit path is not an unknown scope."""
    from types import SimpleNamespace

    from hermes_cli import main_dashboard
    unit = "hermes-dashboard.service"
    path = f"/user.slice/user-1000.slice/user@1000.service/app.slice/{unit}"
    calls = []
    monkeypatch.setattr(main_dashboard, "_pid_cgroup_text", lambda pid: f"0::/\n1:name=systemd:{path}\n")
    monkeypatch.setattr(main_dashboard, "_run_probe",
                        lambda cmd, timeout: calls.append(cmd) or SimpleNamespace(returncode=0, stdout=str(_ME)))

    assert main_dashboard._try_restart_systemd_service(main_dashboard._get_systemd_service_for_pid(_ME),
                                                       main_dashboard._get_pid_cgroup_path(_ME))
    assert calls[-1] == ["systemctl", "--user", "restart", unit]


@pytest.mark.parametrize(("cgroup", "manager"), [
    ("1:name=systemd:/system.slice/hermes@agent.service\n", "system"),  # cgroup v1
    ("0::/workload.slice/hermes@agent.service\n", "system"),  # v2, a custom Slice=
    ("0::/workload.slice/hermes@agent.service\n", "user"),
], ids=["v1-name-systemd", "custom-slice-system", "custom-slice-user"])
def test_the_ownership_probe_keeps_the_manager_whose_main_pid_matched(home, monkeypatch, cgroup, manager):
    from types import SimpleNamespace

    from hermes_cli import main_dashboard
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    monkeypatch.setattr(main_dashboard, "_pid_cgroup_text", lambda pid: cgroup if pid == _ME else "")
    monkeypatch.setattr(main_dashboard, "_run_probe", lambda cmd, timeout: SimpleNamespace(
        returncode=0, stdout=str(_ME) if ("--user" in cmd) is (manager == "user") else "0"))
    monkeypatch.setattr(SystemHost, "_stray_work", lambda self, pid: (0, []))

    assert main_dashboard._systemd_owner_for_pid(_ME) == ("hermes@agent.service", manager)
    assert SystemHost(home).stray_gateway(_ME)["system_unit"] == ("hermes@agent.service" if manager == "system" else None)


def test_the_host_names_the_system_unit_whose_main_pid_the_gateway_is(home, monkeypatch):
    from hermes_cli import main_dashboard
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    owners = {_ME: ("hermes@agent.service", "system"), _ME + 1: ("hermes-gateway.service", "user")}
    monkeypatch.setattr(main_dashboard, "_systemd_owner_for_pid", owners.get)
    monkeypatch.setattr(SystemHost, "_stray_work", lambda self, pid: (0, []))

    assert SystemHost(home).stray_gateway(_ME)["system_unit"] == "hermes@agent.service"
    assert SystemHost(home).stray_gateway(_ME + 1)["system_unit"] is None
