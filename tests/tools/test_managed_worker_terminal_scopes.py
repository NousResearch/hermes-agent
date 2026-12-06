"""Background scope eligibility for supervised managed workers (#144495)."""
import pytest

from agent import runtime_session_store
from gateway import restart, systemd_scope
from terminal_backends import local, process_registry


def _check_scope(monkeypatch, worker, supervised, expected):
    monkeypatch.setattr(runtime_session_store, "is_worker_process", lambda: worker)
    monkeypatch.setattr(restart, "is_supervised_gateway_launch", lambda: supervised)
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: False)
    monkeypatch.setenv("INVOCATION_ID", "test")
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(process_registry, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(process_registry, "_build_systemd_scope_argv", lambda argv, **kw: ["scoped", *argv])
    class Session:
        systemd_unit = None
    session = Session()
    bg = process_registry.ProcessRegistry._scope_argv(None, session, "true", "test", "pipe")
    fg, unit, _ = local._foreground_scope_argv(["true"], {})
    assert (bg[0] == "scoped") is expected
    assert (session.systemd_unit is not None) is expected
    assert fg == ["true"]
    assert unit is None


@pytest.mark.platforms("linux")
def test_supervised_worker_background_scope(monkeypatch):
    _check_scope(monkeypatch, True, True, True)


@pytest.mark.platforms("linux")
def test_other_processes_unscoped(monkeypatch, caplog):
    _check_scope(monkeypatch, False, True, False)
    _check_scope(monkeypatch, True, False, False)
    monkeypatch.setattr(systemd_scope, "_scope_degraded_warned", False)
    monkeypatch.setattr(process_registry, "_systemd_run_user_scope_available", lambda: False)
    monkeypatch.setattr(runtime_session_store, "is_worker_process", lambda: False)
    monkeypatch.setattr(restart, "is_supervised_gateway_launch", lambda: True)
    process_registry.ProcessRegistry._scope_argv(None, None, "true", "test", "pipe")
    assert not caplog.records
    monkeypatch.setattr(runtime_session_store, "is_worker_process", lambda: True)
    with caplog.at_level("WARNING"):
        for _ in range(2):
            process_registry.ProcessRegistry._scope_argv(None, None, "true", "test", "pipe")
    assert len(caplog.records) == 1
    assert "loginctl enable-linger" in caplog.records[0].message
    assert "gateway cgroup" in caplog.records[0].message
