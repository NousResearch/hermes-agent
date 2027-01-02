"""Automatic recommendations require residency; manual choices may spill."""

from __future__ import annotations

from hermes_cli.local_runtime.catalog import recommended_entry, select_variant
from hermes_cli.local_runtime.estimator import HardwareBudget

_GIB = 1 << 30


def _discrete(size_gb: int, ram_gb: int = 64) -> HardwareBudget:
    total = size_gb * _GIB
    margin = max(2 * _GIB, int(total * 0.09))
    return HardwareBudget(
        usable_vram_bytes=max(0, total - margin),
        total_device_bytes=total,
        ram_available_bytes=ram_gb * _GIB,
        uma=False,
    )


def test_spilled_model_remains_explicitly_browseable_on_16gb():
    from hermes_cli.local_runtime.catalog import CATALOG

    entry = next(e for e in CATALOG if e.id == "qwen3.8-27b")
    choice = select_variant(entry, _discrete(16))
    assert choice is not None
    assert not choice.zero_spill
    picked = recommended_entry(_discrete(16))
    assert picked is None or picked[0].id != entry.id
