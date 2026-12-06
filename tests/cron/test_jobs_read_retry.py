"""Reading jobs.json survives the instant a sibling writer's ``os.replace`` is in flight."""
import builtins
import time
from pathlib import Path

import pytest

from cron import jobs
from utils import files as utils_files


def _contended_error() -> PermissionError:
    # What a reader sees on Windows while the target is delete-pending: ERROR_ACCESS_DENIED (5).
    err = PermissionError(13, "Permission denied")
    err.winerror = 5
    return err


@pytest.fixture()
def flaky_jobs_open(monkeypatch):
    """Patch ``open`` so jobs.json raises contention ``fail_times`` times; returns the controls."""
    monkeypatch.setattr(utils_files, "_IS_WINDOWS", True)
    real_open = builtins.open
    state = {"attempts": 0, "fail_times": 1}

    def flaky_open(file, *args, **kwargs):
        if str(file).endswith("jobs.json"):
            state["attempts"] += 1
            if state["attempts"] <= state["fail_times"]:
                raise _contended_error()
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", flaky_open)
    return state


def test_load_jobs_retries_transient_contention(tmp_path, monkeypatch, flaky_jobs_open):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with jobs.use_cron_store(tmp_path / "cron"):
        jobs.save_jobs([{"id": "abc123", "name": "canary", "prompt": "p",
                         "schedule": {"kind": "interval", "minutes": 60}, "enabled": True}])
        flaky_jobs_open["attempts"] = 0
        loaded = jobs.load_jobs()

    assert [j["id"] for j in loaded] == ["abc123"]
    assert flaky_jobs_open["attempts"] == 2  # one contended open, one that recovered


def test_load_jobs_fails_after_bounded_retries(tmp_path, monkeypatch, flaky_jobs_open):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    with jobs.use_cron_store(tmp_path / "cron"):
        jobs.save_jobs([{"id": "abc123", "name": "canary", "prompt": "p",
                         "schedule": {"kind": "interval", "minutes": 60}, "enabled": True}])
        flaky_jobs_open["attempts"] = 0
        flaky_jobs_open["fail_times"] = 10**6
        with pytest.raises(RuntimeError, match=r"^Failed to read cron database: .*Permission denied"):
            jobs.load_jobs()

    assert flaky_jobs_open["attempts"] <= utils_files._REPLACE_RETRY_ATTEMPTS + 2
