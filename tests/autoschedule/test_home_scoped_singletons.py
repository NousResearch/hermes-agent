"""Per-home singletons: the workload manager must not be shared across profiles.

Same invariant as the AutoSchedule job queue (iteration 5): a plain
process-global lets a multiplexed process charge profile A's jobs against
profile B's capacity and leaves another profile's agents visible to a
scheduling decision. One instance per resolved home, like the plugin managers.
"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def two_homes(monkeypatch, tmp_path):
    """Two REAL, distinct homes (the JobQueue constructor writes its DB)."""
    import hermes_constants

    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    home_a.mkdir()
    home_b.mkdir()
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: home_a)
    return home_a, home_b


def _switch_home(monkeypatch, home: Path) -> None:
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: home)


def test_workload_manager_is_per_home(monkeypatch, two_homes):
    from autoschedule.intelligence.workload_manager import get_workload_manager

    home_a, home_b = two_homes

    manager_a = get_workload_manager()
    # Same home: the same instance (no per-call churn).
    assert get_workload_manager() is manager_a

    _switch_home(monkeypatch, home_b)
    manager_b = get_workload_manager()
    assert manager_b is not manager_a
    # And back: home A's instance (with its state) is still there.
    _switch_home(monkeypatch, home_a)
    assert get_workload_manager() is manager_a


def test_workload_state_does_not_leak_across_homes(monkeypatch, two_homes):
    """Profile A's load must not consume profile B's capacity."""
    from autoschedule.intelligence.workload_manager import get_workload_manager

    home_a, home_b = two_homes

    manager_a = get_workload_manager()
    manager_a._project_job_counts["shared-project"] = 99

    _switch_home(monkeypatch, home_b)
    manager_b = get_workload_manager()
    assert manager_b._project_job_counts.get("shared-project", 0) == 0

    _switch_home(monkeypatch, home_a)
    assert get_workload_manager()._project_job_counts["shared-project"] == 99


def test_job_queue_is_per_home(monkeypatch, two_homes):
    """The queue invariant from iteration 5, pinned at the same seam."""
    from autoschedule.scheduling.job_queue import get_job_queue

    home_a, home_b = two_homes

    # Both homes' DB paths stay under their own home.
    _switch_home(monkeypatch, home_a)
    queue_a = get_job_queue()
    _switch_home(monkeypatch, home_b)
    queue_b = get_job_queue()

    assert queue_a is not queue_b
    _switch_home(monkeypatch, home_a)
    assert get_job_queue() is queue_a
