"""Unit tests for the ``/cron`` slash-command flag parser's ``--repeat`` handling.

Regression for #150986: ``_parse_cron_flags`` used to ``int()``-cast ``--repeat`` and bail out
with ``None`` on anything else, so the user-facing strings the API's ``normalize_repeat_value()``
already accepts (``'forever'``, ``'once'``, ...) never reached it.
"""

from __future__ import annotations

import pytest

from cron.jobs import create_job, get_job, load_jobs
from hermes_cli.cli_cron_lines import _parse_cron_flags, cron_command_lines


@pytest.fixture()
def tmp_cron_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path


def test_repeat_accepts_user_facing_strings():
    for tokens, expected in [
        (["in 1h", "x", "--repeat", "forever"], "forever"),
        (["in 1h", "x", "--repeat", "once"], "once"),
        (["in 1h", "x", "--repeat", "3"], "3"),
    ]:
        opts = _parse_cron_flags(tokens)
        assert opts is not None
        assert opts["repeat"] == expected


def test_repeat_absent_stays_none():
    opts = _parse_cron_flags(["in 1h", "x"])
    assert opts is not None
    assert opts["repeat"] is None


def test_repeat_garbage_string_is_not_rejected_at_parse_time():
    # Validation now happens downstream in normalize_repeat_value(), not here.
    opts = _parse_cron_flags(["in 1h", "x", "--repeat", "bogus"])
    assert opts is not None
    assert opts["repeat"] == "bogus"


@pytest.mark.parametrize("value", ["bogus", '""', '"  "'])
def test_edit_with_invalid_repeat_keeps_stored_budget(tmp_cron_dir, value):
    job = create_job(prompt="Daily report", schedule="every 1h", repeat=3)

    lines = cron_command_lines(f"edit {job['id']} --repeat {value}")

    assert "Failed to update job" in lines[0]
    assert get_job(job["id"])["repeat"]["times"] == 3


@pytest.mark.parametrize("value", ["bogus", '""'])
def test_add_with_invalid_repeat_creates_nothing(tmp_cron_dir, value):
    lines = cron_command_lines(f'add "every 1h" report --repeat {value}')

    assert "Failed to create job" in lines[0]
    assert load_jobs() == []
