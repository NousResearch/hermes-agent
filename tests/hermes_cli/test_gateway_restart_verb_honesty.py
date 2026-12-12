"""``-y/--yes/--interrupt`` really interrupts, and an unconfirmed profile ack exits non-zero.

The 2026-12-11 prod landings showed both faces of the same lie: ``hermes gateway restart``
printed "--yes: restart proceeds" and then SIGUSR1-waited into ``leave_restart_pending``
(a restart pending forever on a never-idle fleet host, MainPID unchanged), and the named-
profile acks printed "was not confirmed" and exited 0. Contracts pinned here:

a. every unconfirmed host ack in ``profile_lifecycle`` raises SystemExit(1); a confirmed
   one returns True and the process keeps its exit 0;
b. interrupt consent (the flag, or a tty "yes" at the guard) reaches ``systemd_restart`` /
   ``launchd_restart`` and skips every wait-for-idle branch; without consent the refusal
   and the graceful drain path are unchanged;
c. the update-recovery profile restart still runs with ``--interrupt --detach``.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def homes(tmp_path, monkeypatch):
    from hermes_cli import profiles
    root = tmp_path / '.hermes'
    secondary = root / 'profiles' / 'worker'
    secondary.mkdir(parents=True)
    (secondary / 'config.yaml').write_text('model: {default: worker-model}\n')
    (root / 'config.yaml').write_text('gateway: {multiplex_profiles: true}\n')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(root))
    monkeypatch.setattr(profiles, 'get_active_profile_name', lambda: 'default')
    return root, secondary


def _served_host(homes, monkeypatch, *, unserve=None, serve=None):
    """Wire a served-profile world: 'worker' served by the host, no own gateway, guards silent."""
    from gateway import control_socket
    from hermes_cli import gateway as gw, gateway_lifecycle_guards
    root, secondary = homes
    owner = SimpleNamespace(home=root, profile_label='default', profiles=('default', 'worker'),
                            describe=lambda: 'test host')
    monkeypatch.setenv('HERMES_HOME', str(secondary))
    monkeypatch.setattr(gw, '_current_profile_name', lambda: 'worker')
    monkeypatch.setattr(gw, 'find_gateway_pids', lambda **kw: [])
    monkeypatch.setattr(gw, '_served_by_another_host_gateway', lambda *a: owner)
    monkeypatch.setattr(gw, 'named_profile_served_by_running_multiplexer', lambda *a: True)
    monkeypatch.setattr(gw, '_host_multiplexer_for_all_verb', lambda: owner)
    monkeypatch.setattr(gateway_lifecycle_guards, 'refuse_while_sessions_live', lambda *a, **kw: None)
    if unserve is not None:
        monkeypatch.setattr(control_socket, 'request_unserve_profile', unserve, raising=False)
    if serve is not None:
        monkeypatch.setattr(control_socket, 'request_serve_profile_hot', serve, raising=False)
    return root, secondary


# a) — the four unconfirmed ack branches exit 1; confirmed paths keep exit 0.


def test_unconfirmed_restart_ack_exits_1_and_confirmed_restart_exits_0(homes, monkeypatch, capsys):
    from hermes_cli.gateway_profile_lifecycle import profile_lifecycle
    _served_host(homes, monkeypatch,
                 unserve=lambda home, name: {'unserved': name},
                 serve=lambda home, name: {'error': 'TimeoutError: adapter setup'})
    with pytest.raises(SystemExit) as exc:
        profile_lifecycle('restart', SimpleNamespace())
    out = capsys.readouterr().out
    assert exc.value.code == 1 and 'serving was not confirmed' in out, out

    _served_host(homes, monkeypatch,
                 unserve=lambda home, name: {'unserved': name},
                 serve=lambda home, name: {'served': 'worker'})
    assert profile_lifecycle('restart', SimpleNamespace()) is True
    assert 'restarted by the host gateway' in capsys.readouterr().out


def test_unconfirmed_unserve_on_restart_exits_1(homes, monkeypatch, capsys):
    from hermes_cli.gateway_profile_lifecycle import profile_lifecycle
    _served_host(homes, monkeypatch, unserve=lambda home, name: {'error': 'host refused'})
    with pytest.raises(SystemExit) as exc:
        profile_lifecycle('restart', SimpleNamespace())
    assert exc.value.code == 1
    assert "Profile 'worker' restart was not confirmed" in capsys.readouterr().out


def test_unconfirmed_stop_ack_exits_1_and_still_parks(homes, monkeypatch, capsys):
    from hermes_cli.gateway_profile_lifecycle import parked_marker_path, profile_lifecycle
    _, secondary = _served_host(homes, monkeypatch,
                                unserve=lambda home, name: {'error': 'TimeoutError: adapter teardown'})
    with pytest.raises(SystemExit) as exc:
        profile_lifecycle('stop', SimpleNamespace())
    assert exc.value.code == 1
    assert 'immediate stop was not confirmed' in capsys.readouterr().out
    assert parked_marker_path(secondary).exists()  # the park intent persists; only the exit lies no more


def test_unconfirmed_start_ack_exits_1_after_unparking(homes, monkeypatch, capsys):
    from hermes_cli.gateway_profile_lifecycle import parked_marker_path, profile_lifecycle
    _root, secondary = homes
    parked_marker_path(secondary).touch()
    _served_host(homes, monkeypatch, serve=lambda home, name: {'error': 'parked during startup'})
    with pytest.raises(SystemExit) as exc:
        profile_lifecycle('start', SimpleNamespace())
    assert exc.value.code == 1
    assert 'serving was not confirmed' in capsys.readouterr().out
    assert not parked_marker_path(secondary).exists()


def test_confirmed_start_ack_returns_true_exit_stays_zero(homes, monkeypatch, capsys):
    from hermes_cli.gateway_profile_lifecycle import parked_marker_path, profile_lifecycle
    _root, secondary = homes
    parked_marker_path(secondary).touch()
    _served_host(homes, monkeypatch, serve=lambda home, name: {'served': 'worker'})
    assert profile_lifecycle('start', SimpleNamespace()) is True
    assert "served by the host gateway" in capsys.readouterr().out


# b) — consent reaches the service verbs; the wait-for-idle branches are never entered with it.


def test_restart_consent_kwargs_are_scoped_to_restart():
    from hermes_cli.gateway_lifecycle_guards import restart_consent_kwargs
    assert restart_consent_kwargs("restart", True) == {"interrupt": True}
    assert restart_consent_kwargs("restart", False) == {}
    assert restart_consent_kwargs("stop", True) == {}  # a stop has no wait to skip
    assert restart_consent_kwargs("start", True) == {}


@pytest.mark.parametrize("backend,verb,interrupt,system,expect", [
    ("systemd", "restart", True, False, {"system": False, "interrupt": True}),
    ("systemd", "restart", False, False, {"system": False}),
    ("systemd", "restart", True, None, {"interrupt": True}),  # wizard call: no scope, consent kept
    ("systemd", "stop", True, False, {"system": False}),  # a stop has no wait to skip
    ("launchd", "restart", True, False, {"interrupt": True}),
    ("launchd", "stop", True, False, {}),
])
def test_service_call_forwards_consent_only_to_restart(monkeypatch, backend, verb, interrupt, system, expect):
    import hermes_cli.gateway as gw
    seen = []

    def spy(*args, **kwargs):
        seen.append((args, kwargs))

    monkeypatch.setattr(gw, f"{backend}_{verb}", spy)
    gw._service_call(backend, verb, system, interrupt=interrupt)
    assert seen == [((), expect)]


def test_service_call_drops_consent_for_windows_restart(monkeypatch):
    """windows restart() is stop + force-kill: it has no wait, so it takes no consent kwarg."""
    import hermes_cli.gateway as gw
    seen = []
    monkeypatch.setattr(gw, "_gw_windows", lambda: SimpleNamespace(restart=lambda: seen.append("restart")))
    gw._service_call("windows", "restart", False, interrupt=True)
    assert seen == ["restart"]


def _systemd_restart_seam(monkeypatch, restarts):
    from hermes_cli import gateway as gw
    monkeypatch.setattr(gw, "_systemd_scope_preamble", lambda action, system=False, **kw: system)
    monkeypatch.setattr(gw.gateway_service_owner, "refuse_foreign_systemd_unit", lambda *a: None)
    monkeypatch.setattr(gw, "refresh_systemd_unit_if_needed", lambda system=False: None)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda **kw: 654)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: gw.GATEWAY_LOOP_ALIVE)
    monkeypatch.setattr(gw, "_systemd_reset_and_run",
                        lambda action, system=False, previous_pid=None: restarts.append((action, previous_pid)))


def test_interrupt_consent_takes_the_direct_systemd_restart(monkeypatch):
    """The 2026-12-11 livelock: consent printed "proceeds" and then SIGUSR1-waited forever. With
    consent the SIGUSR1/drain/pending path must not be entered at all — systemctl restart's
    SIGTERM already carries the immediate-stop meaning the operator asked for."""
    from hermes_cli import gateway as gw
    restarts, graceful = [], []
    _systemd_restart_seam(monkeypatch, restarts)
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action", lambda system, pid: graceful.append((system, pid)))

    gw.systemd_restart(interrupt=True)

    assert graceful == [], "consented restart must never enter the wait-for-idle drain"
    assert restarts == [("restart", 654)]


def test_unconsented_systemd_restart_still_drains_first(monkeypatch):
    from hermes_cli import gateway as gw
    restarts, graceful = [], []
    _systemd_restart_seam(monkeypatch, restarts)
    monkeypatch.setattr(gw, "_systemd_graceful_restart_action",
                        lambda system, pid: graceful.append((system, pid)) or None)

    gw.systemd_restart()

    assert graceful == [(False, 654)]  # unchanged: the graceful action owns the follow-up
    assert restarts == []


def _launchd_restart_seam(monkeypatch, tmp_path):
    from hermes_cli import gateway as gw
    calls = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))  # _launchd_ok clears its marker inside this home
    plist = tmp_path / "ai.hermes.gateway.plist"
    plist.write_text("<plist>whatever</plist>", encoding="utf-8")
    monkeypatch.setattr(gw, "get_launchd_label", lambda: "ai.hermes.gateway")
    monkeypatch.setattr(gw, "_launchd_domain", lambda: "gui/501")
    monkeypatch.setattr(gw, "get_launchd_plist_path", lambda: plist)
    monkeypatch.setattr(gw, "_clear_launchd_unsupported_marker", lambda: None)
    monkeypatch.setattr("gateway.status.get_running_pid", lambda **kw: 654)
    monkeypatch.setattr("gateway.status.get_process_start_time", lambda pid: 0)
    monkeypatch.setattr(gw, "refresh_launchd_plist_if_needed", lambda: True)
    monkeypatch.setattr(gw, "probe_gateway_loop_liveness", lambda pid: gw.GATEWAY_LOOP_ALIVE)
    monkeypatch.setattr(gw, "_wait_for_api_server_port_free", lambda: None)

    def fake_run(cmd, check=False, timeout=None, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gw.subprocess, "run", fake_run)
    return gw, calls


def test_interrupt_consent_kickstarts_launchd_without_waiting(monkeypatch, tmp_path):
    gw, calls = _launchd_restart_seam(monkeypatch, tmp_path)
    waited = []
    monkeypatch.setattr(gw, "_request_gateway_self_restart", lambda pid: waited.append("self") or True)
    monkeypatch.setattr(gw, "_graceful_restart_via_sigusr1", lambda pid, timeout, **_: waited.append("sigusr1") or True)
    monkeypatch.setattr("hermes_cli.update_cmd_posix_pause.is_left_pending", lambda pid: waited.append("pending") or True)

    gw.launchd_restart(interrupt=True)

    assert waited == [], f"consent must skip every wait-for-idle branch, hit: {waited}"
    assert ["launchctl", "kickstart", "-k", "gui/501/ai.hermes.gateway"] in calls


def test_unconsented_launchd_restart_still_requests_self_restart(monkeypatch, tmp_path):
    gw, calls = _launchd_restart_seam(monkeypatch, tmp_path)
    monkeypatch.setattr(gw, "_request_gateway_self_restart", lambda pid: True)

    gw.launchd_restart()  # unchanged: the in-band handoff still owns the restart

    assert calls == []  # no forced kickstart


def test_terminal_yes_sets_the_interrupt_flag(monkeypatch):
    """The tty prompt asks "Interrupt them and restart?" — a yes must mean exactly what --yes means."""
    from hermes_cli import cli_output, gateway_lifecycle_guards as guards
    monkeypatch.setattr(guards, "live_work", lambda home, profile=None: {
        "active_agents": 1, "active_work": [{"kind": "cron", "job_id": "nightly", "pid": 1}]})
    monkeypatch.setattr(guards.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(guards.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(cli_output, "prompt_yes_no", lambda q, default=False: True)
    args = SimpleNamespace(interrupt=False)

    guards.refuse_while_sessions_live("restart", args)

    assert args.interrupt is True


def test_no_consent_no_terminal_refusal_is_unchanged(monkeypatch, capsys):
    from hermes_cli import gateway_lifecycle_guards as guards
    monkeypatch.setattr(guards, "live_work", lambda home, profile=None: {
        "active_agents": 2, "active_work": [{"kind": "cron", "job_id": "nightly", "pid": 1}]})
    monkeypatch.setattr(guards.sys.stdin, "isatty", lambda: False, raising=False)
    monkeypatch.setattr(guards.sys.stdout, "isatty", lambda: False, raising=False)
    args = SimpleNamespace(interrupt=False)

    with pytest.raises(SystemExit) as exc:
        guards.refuse_while_sessions_live("restart", args, host_home=Path("/h"), profile="worker")

    assert exc.value.code == 1
    assert "Refusing to restart the gateway" in capsys.readouterr().out


def test_restart_command_carries_consent_into_the_service_call(monkeypatch):
    from hermes_cli import gateway as gw, gateway_lifecycle_guards
    monkeypatch.setattr(gw, "_refuse_from_inside_gateway", lambda *a: None)
    monkeypatch.setattr("hermes_cli.gateway_profile_lifecycle.profile_lifecycle", lambda *a: False)
    monkeypatch.setattr(gw, "_guard_named_profile_under_multiplexer", lambda **kw: None)
    monkeypatch.setattr(gateway_lifecycle_guards, "refuse_while_sessions_live", lambda *a, **kw: None)
    monkeypatch.setattr(gw, "_dispatch_via_service_manager_if_s6", lambda *a, **kw: False)
    monkeypatch.setattr(gw, "_reap_unsupervised_gateway_orphans", lambda: None)
    monkeypatch.setattr(gw, "_installed_service_kind_for", lambda *a, **kw: "systemd")
    calls = []
    monkeypatch.setattr(gw, "_service_call", lambda kind, verb, system, **kw: calls.append((kind, verb, system, kw)))

    gw._cmd_restart(SimpleNamespace(all=False, system=False, force=False, interrupt=True))
    gw._cmd_restart(SimpleNamespace(all=False, system=False, force=False, interrupt=False))

    assert calls == [("systemd", "restart", False, {"interrupt": True}),
                     ("systemd", "restart", False, {"interrupt": False})]


# c) — the update's recovery restart still addresses the profile with the honest verb pair.


def test_update_recovery_profile_restart_passes_interrupt_and_detach(monkeypatch):
    from hermes_cli import update_restart_recovery as rec
    monkeypatch.setattr(rec, "_child_environment", lambda profile: {})
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = list(argv)
        seen["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert rec._run_profile_restart("worker", run=fake_run) is True
    assert seen["argv"][-3:] == ["restart", "--interrupt", "--detach"]
    assert seen["argv"][:3] == [sys.executable, "-m", "hermes_cli.main"]
    assert seen["kwargs"]["start_new_session"] is True
