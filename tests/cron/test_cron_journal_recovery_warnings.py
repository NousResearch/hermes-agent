"""Regression for #164136: a journal retired during a scan needs no recovery."""

import json
import logging
from pathlib import Path

from cron.scheduler_authority import journal_path, reconcile_pending


def test_recovery_does_not_warn_when_journal_is_retired_before_read(monkeypatch, caplog):
    journal = journal_path('job', 'retired-fire')
    journal.parent.mkdir(parents=True)
    journal.write_text('{}', encoding='utf-8')
    read_text = Path.read_text

    def retire_before_read(path, *args, **kwargs):
        if path == journal:
            path.unlink()
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', retire_before_read)
    with caplog.at_level(logging.WARNING, logger='cron.scheduler_authority'):
        reconcile_pending(allow_connect=False)

    assert not journal.exists()
    assert not any(record.name == 'cron.scheduler_authority' for record in caplog.records)


def test_recovery_warns_when_journal_contains_invalid_json(caplog):
    journal = journal_path('job', 'corrupt-fire')
    journal.parent.mkdir(parents=True)
    journal.write_text('{', encoding='utf-8')

    with caplog.at_level(logging.WARNING, logger='cron.scheduler_authority'):
        reconcile_pending(allow_connect=False)

    assert journal.exists()
    [warning] = [record for record in caplog.records if record.name == 'cron.scheduler_authority']
    assert warning.levelno == logging.WARNING
    assert isinstance(warning.exc_info[1], json.JSONDecodeError)
