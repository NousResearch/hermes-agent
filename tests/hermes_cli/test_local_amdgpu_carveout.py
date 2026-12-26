"""A Linux APU with a firmware carve-out budgets from the carve-out, not OS-visible RAM.

amdgpu reserves the carve-out from physical RAM before boot, so /proc/meminfo never sees it:
a Strix Halo split 24/8 in firmware reads MemTotal 7.5 GiB while the sysfs counter
``mem_info_vram_total`` holds 24 GiB. Budgeting an integrated GPU "from RAM as unified
memory" there undersold the GPU 3x and labelled disjoint memory unified. The sysfs counter
is kernel-accounted dedicated memory — the honest device budget, with the leftover OS RAM
as spill, the same rule as a discrete card. A small stolen-memory counter (512 MiB typical)
must not claim the budget: GTT, dynamic borrow from RAM, is the real pool on those machines,
and the RAM budget stays.
"""

from __future__ import annotations

from pathlib import Path

import hermes_cli.local_runtime.hardware as hw
from hermes_cli.local_runtime.devices import GGML_DEVICE_IGPU

GIB = 1 << 30
# The measured machine: 32 GiB physical, firmware split 24/8; the OS sees the 8 GiB side.
RAM_TOTAL = 8_079_634_432  # MemTotal 7882108 kB
RAM_AVAIL = 1_703_904 * 1024  # MemAvailable 1703904 kB
CARVEOUT = 25_769_803_776  # card1 mem_info_vram_total, bytes
# ggml-vulkan sums every heap of an integrated GPU (host-visible GTT included).
ENGINE_8050S = {"description": "AMD Radeon 8050S Graphics", "type": GGML_DEVICE_IGPU,
                "total": int(27.8 * GIB), "free": int(26 * GIB)}


def _machine(monkeypatch, *, carveout=CARVEOUT, ram=(RAM_TOTAL, RAM_AVAIL), device=None,
             engine_backend=None, gpu="amd"):
    """No NVIDIA, no CUDA pool, the given RAM and engine state. The sysfs reader is stubbed
    because CI hosts have no amdgpu; its own contract is tested against a tree below."""
    monkeypatch.setattr(hw, "_nvidia_vram", lambda: None)
    monkeypatch.setattr(hw, "_device_pool_view", lambda: None)
    monkeypatch.setattr(hw, "_ram_bytes", lambda: ram)
    monkeypatch.setattr(hw, "_accelerator_device", lambda **_: device)
    monkeypatch.setattr(hw, "_model_engine_backend", lambda: engine_backend)
    monkeypatch.setattr(hw, "gpu_class", lambda: gpu)
    monkeypatch.setattr(hw, "_linux_dedicated_vram_bytes",
                        lambda ram_total, root=None: carveout)


def _drm_tree(tmp_path: Path, cards: dict[str, int]) -> Path:
    root = tmp_path / "drm"
    for card, vram in cards.items():
        node = root / card / "device"
        node.mkdir(parents=True)
        (node / "mem_info_vram_total").write_text(f"{vram}\n", encoding="utf-8")
    return root


# ── probe_budget wiring ──────────────────────────────────────


def test_a_dominant_carveout_is_dedicated_memory_with_os_ram_spill(monkeypatch):
    _machine(monkeypatch)  # detection-only install: no engine installed yet

    capacity = hw.probe_budget(planning=True)
    live = hw.probe_budget(planning=False)

    assert capacity.total_device_bytes == CARVEOUT
    margin = max(hw._MARGIN_FLOOR, int(CARVEOUT * hw._MARGIN_FRACTION))
    assert capacity.usable_vram_bytes == CARVEOUT - margin
    assert capacity.ram_available_bytes == RAM_TOTAL
    assert capacity.uma is False
    assert live.ram_available_bytes == RAM_AVAIL
    # An AMD integrated GPU still loads its tensors up front (#28160).
    assert capacity.lazy_reads is False


def test_the_engine_named_igpu_is_budgeted_from_the_carveout_not_its_heaps(monkeypatch):
    _machine(monkeypatch, device=ENGINE_8050S)

    budget = hw.probe_budget(planning=True)
    assert budget.total_device_bytes == CARVEOUT  # not the engine's GTT-inclusive 27.8 GiB
    assert budget.uma is False


def test_a_cpu_engine_keeps_the_ram_budget(monkeypatch):
    _machine(monkeypatch, engine_backend="cpu")

    budget = hw.probe_budget(planning=True)
    assert budget.uma is True
    assert budget.total_device_bytes == RAM_TOTAL
    assert budget.cpu_engine is True


# ── the sysfs reader ─────────────────────────────────────────


def test_the_reader_returns_the_dominant_counter_across_cards(tmp_path):
    root = _drm_tree(tmp_path, {"card1": CARVEOUT, "card0": 512 << 20})
    assert hw._linux_dedicated_vram_bytes(RAM_TOTAL, root) == CARVEOUT
    assert hw._linux_dedicated_vram_bytes(0, root) is None  # RAM unknowable: no verdict


def test_the_reader_claims_nothing_below_dominance(tmp_path):
    # A typical stolen-memory APU: 512 MiB carved out of 15.5 GiB — GTT is the real pool.
    root = _drm_tree(tmp_path, {"card0": 512 << 20})
    assert hw._linux_dedicated_vram_bytes(int(15.5 * GIB), root) is None


def test_the_reader_tolerates_a_missing_or_unreadable_tree(tmp_path):
    assert hw._linux_dedicated_vram_bytes(RAM_TOTAL, tmp_path / "nowhere") is None
    node = tmp_path / "card0" / "device"
    node.mkdir(parents=True)
    (node / "mem_info_vram_total").write_text("not-a-number", encoding="utf-8")
    assert hw._linux_dedicated_vram_bytes(int(15.5 * GIB), tmp_path) is None
