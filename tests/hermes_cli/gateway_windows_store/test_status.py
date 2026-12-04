"""``hermes gateway status`` never calls a Store install's auto-start healthy when it cannot start (#154335)."""
import pytest

from hermes_cli import gateway_windows, gateway_windows_legacy, gateway_windows_store
from tests.hermes_cli.gateway_windows_store.packaged import BARE, PER_PACKAGE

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

    broken.present.add(BARE)
    out = _status(monkeypatch, capsys)
    assert "✗ Auto-start at sign-in cannot start the gateway: the launcher runs Python inside the app package" in out

    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    out = _status(monkeypatch, capsys)
    assert "✓ Scheduled Task registered" in out and "Auto-start at sign-in" not in out


def test_status_judges_the_program_the_installed_launcher_runs(store, monkeypatch, capsys, tmp_path):
    """Alias off, but the launcher in the shared home is a script install's working one: no problem."""
    from tests.hermes_cli.gateway_windows_store.test_repair import _script_install

    name, _vbs, _python = _script_install(store, monkeypatch, tmp_path)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: name)
    assert gateway_windows_store.autostart_problem() is None
    assert "✓ Scheduled Task registered" in _status(monkeypatch, capsys)


def test_status_names_an_alias_path_that_is_gone(broken, monkeypatch):
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: broken.name)
    broken.present.add(PER_PACKAGE)
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    broken.present.discard(PER_PACKAGE)
    broken.present.add(BARE)

    assert "an app execution alias that is no longer there" in gateway_windows_store.autostart_problem()
    assert gateway_windows_store.refresh_dead_launcher(broken.home, broken.name)
    assert gateway_windows_store.autostart_problem() is None
