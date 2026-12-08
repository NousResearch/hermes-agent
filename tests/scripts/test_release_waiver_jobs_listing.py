"""The release gates' job listing survives GitHub's transient page errors.

A release run lists ~700 jobs over several pages; the 1.0.0 gates died on one 502 page each.
"""
import subprocess

import pytest

from scripts.releases import waiver


def _flaky(failures):
    calls = []

    def run(argv):
        calls.append(argv)
        if len(calls) <= failures:
            raise subprocess.CalledProcessError(1, argv)
        return '["Stable release is green", "success"]\n["Full CI pipeline / Python tests / e2e", "failure"]'
    return run, calls


def test_latest_jobs_retries_a_transient_listing_failure():
    run, calls = _flaky(failures=2)
    jobs = waiver.latest_jobs("o/r", 1, run, sleep=lambda _s: None)
    assert jobs == {"Stable release is green": "success", "Full CI pipeline / Python tests / e2e": "failure"}
    assert len(calls) == 3


def test_latest_jobs_still_fails_when_the_listing_never_answers():
    run, _calls = _flaky(failures=99)
    with pytest.raises(subprocess.CalledProcessError):
        waiver.latest_jobs("o/r", 1, run, attempts=3, sleep=lambda _s: None)
