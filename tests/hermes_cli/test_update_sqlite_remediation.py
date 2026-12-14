"""Selected-runtime admission and dashboard completion bookkeeping."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from hermes_cli import update_cmd, update_cmd_maint


@pytest.mark.parametrize('verdict', ['safe', 'unsafe', 'unavailable'])
@pytest.mark.parametrize('message', ['✓ Update complete!', '✓ Already up to date!'])
@pytest.mark.parametrize('action_id', ['a' * 32, 'invalid'])
def test_selected_sqlite_controls_completion_and_action_receipt(tmp_path, monkeypatch, capsys, verdict, message, action_id):
    selected = tmp_path / 'selected/python'
    info = None if verdict == 'unavailable' else SimpleNamespace(
        wal_reset_vulnerable=verdict == 'unsafe', sqlite_version_string='3.46.1')
    probes = []
    monkeypatch.setattr(sys, 'executable', str(selected))
    monkeypatch.setattr('hermes_constants.project_venv_dir', lambda _: tmp_path / 'obsolete-venv')
    monkeypatch.setattr('hermes_cli.sqlite_runtime.probe_sqlite_runtime', lambda python: probes.append(python) or info)
    monkeypatch.setattr(update_cmd, '_branch_head_suffix', lambda: '')
    monkeypatch.setenv('HERMES_ACTION_ID', action_id)
    assert update_cmd_maint._print_verified_update_completion(message) is (verdict != 'unsafe')
    assert probes == [Path(selected)]
    output = capsys.readouterr().out
    assert (message in output) is (verdict != 'unsafe')
    assert ('=== hermes-update completed' in output) is (verdict != 'unsafe' and action_id != 'invalid')
    if verdict == 'unsafe':
        for text in ('SQLite (3.46.1)', 'corruption bug', 'run the installer again', 'hermes doctor'):
            assert text in output
    elif action_id != 'invalid':
        assert f'=== hermes-update completed {action_id} ===' in output


def test_failed_webapp_rebuild_does_not_claim_install_completed(monkeypatch, capsys):
    monkeypatch.setattr(update_cmd, '_post_update_sqlite_runtime_status', lambda: (True, None))
    assert update_cmd_maint._print_verified_update_completion('✓ Install complete!', webapp_failed=True)
    out = capsys.readouterr().out
    assert '⚠ Install incomplete' in out and out.count('`hermes webapp`') == 1


def test_unsafe_sqlite_keeps_webapp_recovery_without_a_success_banner(monkeypatch, capsys):
    info = SimpleNamespace(sqlite_version_string='3.46.1')
    monkeypatch.setattr(update_cmd, '_post_update_sqlite_runtime_status', lambda: (False, info))
    assert not update_cmd_maint._print_verified_update_completion('✓ Update complete!', webapp_failed=True)
    out = capsys.readouterr().out
    assert 'Update complete!' not in out and 'SQLite (3.46.1)' in out
    assert out.count('`hermes webapp`') == 1


@pytest.mark.parametrize('already_restarted_units', [None, {'hermes-serve'}])
def test_dashboard_refresh_preserves_restart_bookkeeping(already_restarted_units, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(update_cmd, '_m', lambda: SimpleNamespace(
        _kill_stale_dashboard_processes=lambda **kwargs: calls.append(kwargs) or {'unrecovered': [1234]}))
    update_cmd_maint._refresh_dashboard_after_update(already_restarted_units=already_restarted_units)
    from hermes_constants import get_hermes_home
    assert calls == [{'restart_managed': True, 'already_restarted_units': already_restarted_units,
                      'scope_home': str(get_hermes_home())}]
    assert 'could not be auto-restarted' in capsys.readouterr().out
