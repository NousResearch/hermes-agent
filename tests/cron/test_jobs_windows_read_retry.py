"""A jobs.json read that collides with an atomic replace on Windows is retried, boundedly."""
from pathlib import Path
from unittest.mock import mock_open, patch

import pytest

from cron import jobs


@pytest.mark.platforms("windows")
def test_transient_denial_is_retried_and_persistent_denial_surfaces():
    path = Path("jobs.json")
    denied = PermissionError(13, "Permission denied", str(path))
    readable = mock_open(read_data='{"jobs": []}')
    with patch.object(jobs, "time") as clock:
        with patch.object(jobs, "open", create=True, side_effect=[denied, readable.return_value]):
            assert jobs._parse_jobs_file(path) == ({"jobs": []}, False)
        assert clock.sleep.call_count == 1
        clock.reset_mock()
        with patch.object(jobs, "open", create=True, side_effect=denied) as opening:
            with pytest.raises(PermissionError) as raised:
                jobs._parse_jobs_file(path)
        assert raised.value is denied
        assert opening.call_count == 4
        assert clock.sleep.call_count == 3


@pytest.mark.platforms("linux", "macos")
def test_denial_is_not_retried_off_windows():
    denied = PermissionError(13, "Permission denied", "jobs.json")
    with patch.object(jobs, "time") as clock, \
            patch.object(jobs, "open", create=True, side_effect=denied) as opening:
        with pytest.raises(PermissionError):
            jobs._parse_jobs_file(Path("jobs.json"))
    assert opening.call_count == 1
    clock.sleep.assert_not_called()
