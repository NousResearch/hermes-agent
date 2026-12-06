"""Regression test for `usable_beside_prompt_cache()` when `commit_room_bytes` is None."""

from __future__ import annotations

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
