"""Regression test for `usable_beside_prompt_cache()` when `commit_room_bytes` is None."""

from __future__ import annotations

import pytest

from hermes_cli.local_runtime.estimator import HardwareBudget
from hermes_cli.local_runtime.hardware import usable_beside_prompt_cache


def test_usable_beside_prompt_cache_handles_unknown_commit_room() -> None:
    """`usable_beside_prompt_cache` falls back to usable_vram_bytes when commit_room_bytes is None."""
    budget = HardwareBudget(
        usable_vram_bytes=8 * 1024**3,
        total_device_bytes=16 * 1024**3,
        ram_available_bytes=32 * 1024**3,
        commit_room_bytes=None,
    )
    assert usable_beside_prompt_cache(budget) == 8 * 1024**3


@pytest.mark.platforms("linux")
def test_local_model_ram_is_clamped_to_the_cgroup(monkeypatch) -> None:
    """Meminfo reports the host's RAM; a container's limit and remaining budget bound a local model."""
    from hermes_cli.local_runtime import hardware

    monkeypatch.setattr(hardware, "cgroup_memory_limit_bytes", lambda: 4 * 1024**3)
    monkeypatch.setattr(hardware, "cgroup_memory_available_bytes", lambda: 2 * 1024**3)
    assert hardware._cgroup_clamped_ram(16 * 1024**3, 11 * 1024**3) == (4 * 1024**3, 2 * 1024**3)

    monkeypatch.setattr(hardware, "cgroup_memory_limit_bytes", lambda: None)
    assert hardware._cgroup_clamped_ram(16 * 1024**3, 11 * 1024**3) == (16 * 1024**3, 11 * 1024**3)
