"""Retention follows write order even when the profile clock goes backwards."""

import os

import pytest

from cron.output_retention import prune_job_output


@pytest.mark.parametrize("keep", [1, 0, 50])
def test_retention_across_repeated_hour(tmp_path, keep):
    # 01:59 EDT, then 01:01 EST two minutes later.
    first = tmp_path / "2026-11-01_01-59-00.md"
    second = tmp_path / "2026-11-01_01-01-00.md"
    for path, epoch in [(first, 1793512740), (second, 1793512860)]:
        path.write_text("report", encoding="utf-8")
        os.utime(path, (epoch, epoch))

    assert prune_job_output(tmp_path, keep) == int(keep == 1)
    assert second.is_file()
    assert first.exists() == (keep != 1)
