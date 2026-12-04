"""Windows rollback and ``--restore`` of ``hermes gateway migrate --backends``: what puts the old backend back
(its task, its Startup-folder entry, its by-hand steps) and the runs that may not. Task Scheduler and the
process table are fakes passed in as data; nothing here changes the machine.
"""

from __future__ import annotations

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli import gateway_migrate_backends_windows as gw


@pytest.mark.platforms("windows")
def test_the_by_hand_file_step_copies_the_backup_as_powershell_and_command_prompt_run_it(tmp_path):
    """Windows PowerShell's ``copy`` rejects ``/Y`` (a positional parameter error) and overwrites without it."""
    backup = tmp_path / "config.yaml.bak"
    backup.write_text("old: 1\n", encoding="utf-8")
    step = engine._file_step({"backups": {"config": str(backup)}}, r"C:\h", "config", "config.yaml")
    assert step == f'copy "{backup}" "C:\\h\\config.yaml"'
