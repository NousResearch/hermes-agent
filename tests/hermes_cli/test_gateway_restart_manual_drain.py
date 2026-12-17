"""``hermes gateway restart`` on an UNSUPERVISED gateway must drain, not stop() mid-turn.

The service branches (systemd/launchd/s6/external supervisor) all hand the restart to the gateway
with SIGUSR1 → ``request_restart`` → restart-when-idle. The leftover manual/nohup branch called
``stop_profile_gateway()``, whose SIGTERM stops the gateway immediately: in-flight turns,
background delegations and tool subprocesses were interrupted, and the exit was "shutting down"
(1) rather than "restarting" (75), so the resume_pending handoff was lost.
"""
from types import SimpleNamespace

import pytest


def _restart_args(**kw):
    return SimpleNamespace(system=False, all=False, force=False, **kw)


@pytest.fixture
def unsupervised(monkeypatch):
    """An unsupervised live gateway: every guard passes, nothing supervises the stop."""
    from hermes_cli import gateway as gw

    monkeypatch.setattr(gw, "_refuse_from_inside_gateway", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_guard_named_profile_under_multiplexer", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_dispatch_via_service_manager_if_s6", lambda *a, **k: False)
    monkeypatch.setattr(gw, "_installed_service_kind_for", lambda windows: None)
    monkeypatch.setattr(gw, "_reap_unsupervised_gateway_orphans", lambda *a, **k: False)
    # ``_cmd_restart`` imports these inside the function body, so patch them at their source.
    from gateway import status
    import hermes_cli.gateway_supervised_restart as supervised

    monkeypatch.setattr(status, "get_running_pid", lambda: 4242)
    monkeypatch.setattr(supervised, "gateway_declares_external_supervisor", lambda pid: False)
    monkeypatch.setattr(supervised, "refuse_restart_of_service_managed_gateway", lambda pid: None)
    monkeypatch.setattr(supervised, "start_restart_replacement", lambda args, force=False: None)
    monkeypatch.setattr(gw, "_wait_for_gateway_exit", lambda **k: None)
    monkeypatch.setattr(gw, "_wait_for_api_server_port_free", lambda *a, **k: None)
    monkeypatch.setattr(gw, "_forget_host_gateway_probe", lambda: None)
    calls: list[str] = []
    monkeypatch.setattr(gw, "stop_profile_gateway", lambda: calls.append("sigterm") or True)

    import hermes_cli.gateway_profile_lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "profile_lifecycle", lambda *a, **k: False)
    import hermes_cli.gateway_lifecycle_guards as guards
    monkeypatch.setattr(guards, "refuse_while_sessions_live", lambda *a, **k: None)
    return gw, calls


def test_unsupervised_restart_drains_with_sigusr1_before_any_stop(unsupervised, monkeypatch):
    gw, calls = unsupervised
    seen: list[tuple[int, float]] = []

    def _drain(pid, budget, on_progress=None):
        seen.append((pid, budget))
        return True

    monkeypatch.setattr(gw, "_graceful_restart_via_sigusr1", _drain)
    monkeypatch.setattr(gw, "_get_restart_exit_wait_budget", lambda: 180.0)

    gw._cmd_restart(_restart_args())

    assert seen == [(4242, 180.0)], "the live gateway must be drained by SIGUSR1 first"
    assert calls == [], "a drained gateway is already gone: no SIGTERM stop may follow"


def test_restart_falls_back_to_stop_when_the_drain_budget_expires(unsupervised, monkeypatch):
    gw, calls = unsupervised
    monkeypatch.setattr(gw, "_graceful_restart_via_sigusr1", lambda pid, budget, on_progress=None: False)
    monkeypatch.setattr(gw, "_get_restart_exit_wait_budget", lambda: 180.0)

    gw._cmd_restart(_restart_args())

    assert calls == ["sigterm"], "a drain that never completes still has to replace the gateway"


def test_restart_without_a_live_pid_keeps_the_plain_stop_path(unsupervised, monkeypatch):
    gw, calls = unsupervised
    from gateway import status
    monkeypatch.setattr(status, "get_running_pid", lambda: None)
    monkeypatch.setattr(gw, "_graceful_restart_via_sigusr1",
                        lambda *a, **k: pytest.fail("nothing to signal"))

    gw._cmd_restart(_restart_args())

    assert calls == ["sigterm"]
