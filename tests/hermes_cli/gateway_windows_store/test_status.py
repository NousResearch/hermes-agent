"""``hermes gateway status`` never calls a Store install's auto-start healthy when it cannot start (#154335)."""
import pytest

from hermes_cli import gateway_windows, gateway_windows_legacy, gateway_windows_store
from tests.hermes_cli.gateway_windows_store.packaged import PER_PACKAGE_GATEWAY, SHARED_GATEWAY

pytestmark = pytest.mark.platforms("any")


def _status(monkeypatch, capsys):
    monkeypatch.setattr(gateway_windows, "_assert_windows", lambda: None)
    monkeypatch.setattr(gateway_windows, "_print_start_attestation_warning", lambda: None)
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: True)
    monkeypatch.setattr(gateway_windows, "query_task_status", dict)
    monkeypatch.setattr(gateway_windows, "_print_scheduled_task_drift", lambda _name: None)
    monkeypatch.setattr(gateway_windows, "is_startup_entry_installed", lambda: False)
    monkeypatch.setattr(gateway_windows, "_gateway_pids", list)
    monkeypatch.setattr(gateway_windows_legacy, "warn_legacy_launchers", lambda: None)
    gateway_windows.status()
    return capsys.readouterr().out


def test_status_does_not_call_a_blocked_or_alias_less_auto_start_healthy(broken, monkeypatch, capsys):
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: broken.name)
    out = _status(monkeypatch, capsys)
    assert "⚠ Scheduled Task registered" in out and "✓ Scheduled Task" not in out
    assert "✗ Auto-start at sign-in cannot start the gateway: Windows starts this Microsoft Store install" in out

    broken.present.add(PER_PACKAGE_GATEWAY)
    out = _status(monkeypatch, capsys)
    assert "✗ Auto-start at sign-in cannot start the gateway: the launcher runs Python inside the app package" in out

    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    out = _status(monkeypatch, capsys)
    assert "✓ Scheduled Task registered" in out and "Auto-start at sign-in" not in out


def test_status_judges_the_program_the_installed_launcher_runs(store, monkeypatch, capsys, tmp_path):
    """Alias off, but the launcher in the shared home is a script install's working one: no problem."""
    from tests.hermes_cli.gateway_windows_store.test_repair import _script_install

    name, _spec, _python = _script_install(store, monkeypatch, tmp_path)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    assert gateway_windows_store.autostart_problem() is None
    assert "✓ Scheduled Task registered" in _status(monkeypatch, capsys)


def test_status_names_the_alias_when_only_the_shared_one_is_there(broken, monkeypatch):
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: broken.name)
    broken.present.add(PER_PACKAGE_GATEWAY)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    broken.present.discard(PER_PACKAGE_GATEWAY)
    broken.present.add(SHARED_GATEWAY)

    assert "App execution aliases > Hermes (hermes-canary-gateway.exe)" in gateway_windows_store.autostart_problem()
    broken.present.add(PER_PACKAGE_GATEWAY)
    assert gateway_windows_store.autostart_problem() is None


def test_status_flags_registered_vbs_task_even_when_spec_also_exists(broken, monkeypatch):
    """If a task migration failed after writing .launcher.json, the active task still runs .vbs;
    autostart_problem must inspect the registered task's launcher rather than the unused spec."""
    from tests.hermes_cli.test_gateway_runtime_service_detail import _installed_vbs, _legacy_vbs_task_xml

    broken.present.add(PER_PACKAGE_GATEWAY)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    svc = broken.spec.parent
    tmp_vbs = _installed_vbs(svc, str(broken.home))
    legacy_vbs = svc / f"{broken.name}.vbs"
    tmp_vbs.rename(legacy_vbs)
    xml = _legacy_vbs_task_xml(broken.name, legacy_vbs, r"PC\alice")
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: broken.name)
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: True)
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda _n: xml)
    monkeypatch.setattr(gateway_windows_store, "vbs_runtime_available", lambda: False)

    problem = gateway_windows_store.autostart_problem()
    assert problem is not None and "VBScript" in problem


def test_status_flags_stale_registered_pythonw_command_after_spec_repair(broken, monkeypatch):
    from tests.hermes_cli.gateway_windows_store.packaged import as_unpackaged

    broken.present.add(PER_PACKAGE_GATEWAY)
    with monkeypatch.context() as old_build:
        as_unpackaged(old_build)
        frozen_xml = gateway_windows._build_scheduled_task_xml(broken.name, broken.spec, r"PC\alice")
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: broken.name)
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: True)
    monkeypatch.setattr(gateway_windows, "_query_scheduled_task_xml", lambda _n: frozen_xml)

    problem = gateway_windows_store.autostart_problem()
    assert problem is not None and "outdated pythonw.exe" in problem

    # Startup-folder fallback: stale .lnk target is flagged after spec repair too.
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: False)
    monkeypatch.setattr(gateway_windows, "get_startup_entry_path", lambda: broken.startup)
    problem = gateway_windows_store.autostart_problem()
    assert problem is not None and "outdated pythonw.exe" in problem
