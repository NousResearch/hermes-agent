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


def test_probe_budget_applies_configured_ceilings(monkeypatch) -> None:
    from hermes_cli.local_runtime import hardware

    base = HardwareBudget(
        usable_vram_bytes=10 * 1024**3,
        total_device_bytes=12 * 1024**3,
        ram_available_bytes=32 * 1024**3,
    )
    monkeypatch.setattr(hardware, "_probe_budget_raw", lambda *, planning=False: base)
    monkeypatch.setattr("hermes_cli.local_runtime.limits.vram_cap_bytes", lambda: 11 * 1024**3)
    monkeypatch.setattr("hermes_cli.local_runtime.limits.ram_cap_bytes", lambda: 25 * 1024**3)

    budget = hardware.probe_budget(planning=True)
    assert budget.usable_vram_bytes == 10 * 1024**3  # the auto budget is already below 11
    assert budget.ram_available_bytes == 25 * 1024**3

    monkeypatch.setattr("hermes_cli.local_runtime.limits.vram_cap_bytes", lambda: 6 * 1024**3)
    assert hardware.probe_budget(planning=True).usable_vram_bytes == 6 * 1024**3
