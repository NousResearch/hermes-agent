"""The CPU engine's decode speed is predicted from what CPU engines measured.

Every unified-memory budget was predicted with the figure measured on unified-memory NVIDIA
hardware, the CPU engine's included. On a 24-core workstation (quad-channel DDR5-4800) and a
28-core desktop (dual-channel DDR5-8000), b12969's CPU build decoded 384-token turns at 49 to 79%
of that prediction. Qwen3.8 Flash Next, predicted at 28 tok/s, ran at 13.7 to 14.5 on the
workstation, and the recommendation offered it to every CPU-engine machine with room for it. The
Qwen3.6 35B-A3B ran at 33.0 to 34.3 there and at 38.1 to 39.2 on the desktop.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import hermes_cli.local_runtime.hardware as hw
from hermes_cli.local_runtime import binaries
from hermes_cli.local_runtime.binaries import Engine
from hermes_cli.local_runtime.catalog import (
    PLEASANT_FLOOR_TOK_S,
    catalog_by_id,
    predicted_decode_tok_s,
    recommended_entry,
    select_variant,
)
from hermes_cli.local_runtime.estimator import HardwareBudget
from hermes_platform.host import gpu_adapters

GIB = 1 << 30
# Short-turn decode on the slower of the two machines measured, tok/s (slowest, fastest reading).
WORKSTATION_TOK_S = {"qwen3.8-flash-next": (13.7, 14.5), "qwen3.6-35b-a3b": (33.0, 34.3)}


def _machine(gb: float, *, cpu_engine: bool) -> HardwareBudget:
    """A machine that runs the model in ``gb`` of system memory: on the CPU engine, or on a GPU that
    shares that memory."""
    total = int(gb * GIB)
    return HardwareBudget(usable_vram_bytes=int(total * 0.8), total_device_bytes=total,
                          ram_available_bytes=0, uma=True, platform="win32", cpu_engine=cpu_engine)


def _predicted(entry_id: str, budget: HardwareBudget) -> float:
    entry = catalog_by_id()[entry_id]
    return predicted_decode_tok_s(entry, select_variant(entry, budget).variant, budget)


@pytest.mark.parametrize("entry_id", sorted(WORKSTATION_TOK_S))
def test_a_cpu_engine_prediction_stays_within_what_the_workstation_measured(entry_id):
    slowest, fastest = WORKSTATION_TOK_S[entry_id]

    assert slowest * 0.8 <= _predicted(entry_id, _machine(128, cpu_engine=True)) <= fastest


def test_a_cpu_engine_machine_with_room_for_flash_next_is_not_recommended_it():
    """Flash Next ranks highest and fits 128 GB, and it decoded under the pleasant floor there."""
    on_cpu = recommended_entry(_machine(128, cpu_engine=True))
    on_gpu = recommended_entry(_machine(128, cpu_engine=False))

    assert _predicted("qwen3.8-flash-next", _machine(128, cpu_engine=True)) < PLEASANT_FLOOR_TOK_S
    assert on_cpu is not None and on_cpu[0].id != "qwen3.8-flash-next"
    assert on_cpu[1] == "speed-gated-quality"
    assert on_gpu is not None and on_gpu[0].id == "qwen3.8-flash-next"


@pytest.mark.parametrize(("gpu", "installed", "planned", "on_cpu"), [
    ("none", "cpu", "cpu", True),               # no GPU an engine can use
    ("intel", "cpu", "cpu", True),              # local_runtime.backend: cpu beside Intel graphics
    ("amd", None, "cpu", True),                 # the same choice before the engine is installed
    ("intel", "vulkan", "vulkan", False),
    ("apple_silicon", "metal", "metal", False),
    ("intel", None, None, False),               # no engine to ask
], ids=["no-gpu", "intel-graphics", "amd-before-setup", "intel-vulkan", "apple-metal", "engine-unresolved"])
def test_the_probe_says_when_the_cpu_engine_runs_the_model(monkeypatch, gpu, installed, planned, on_cpu):
    def resolve(*_, **__):
        if planned is None:
            raise binaries.BinaryResolutionError("no build for this machine")
        return planned

    monkeypatch.setattr(hw, "_nvidia_vram", lambda: None)
    monkeypatch.setattr(hw, "_device_pool_view", lambda: None)
    monkeypatch.setattr(hw, "_ram_bytes", lambda: (128 * GIB, 100 * GIB))
    monkeypatch.setattr(hw, "_accelerator_device", lambda **_: None)
    monkeypatch.setattr(hw, "gpu_class", lambda: gpu)
    monkeypatch.setattr(gpu_adapters, "windows_gpu_adapters", lambda: ())
    engine = None if installed is None else Engine(installed, "b12969", Path("llama-server"))
    monkeypatch.setattr(hw, "_configured_engine", lambda: engine)
    monkeypatch.setattr(binaries, "resolve_backend", resolve)

    assert hw.probe_budget(planning=True).cpu_engine is on_cpu
    assert hw.probe_budget(planning=False).cpu_engine is on_cpu


@pytest.mark.parametrize(("pool", "backend", "on_cpu"), [
    ((96 * GIB, False), "cpu", True),     # local_runtime.backend: cpu beside a discrete NVIDIA card
    ((128 * GIB, True), "cpu", True),     # the same on a unified-memory NVIDIA machine
    ((96 * GIB, False), "cuda", False),
    ((128 * GIB, True), "cuda", False),
], ids=["discrete-cpu", "unified-cpu", "discrete-cuda", "unified-cuda"])
def test_the_cpu_engine_beside_an_nvidia_gpu_is_budgeted_from_system_memory(monkeypatch, pool, backend,
                                                                            on_cpu):
    """nvidia-smi lists the card whichever engine runs; the CPU engine keeps the model in RAM."""
    monkeypatch.setattr(hw, "_nvidia_vram", lambda: (96 * GIB, 90 * GIB, "NVIDIA RTX PRO 6000", None))
    monkeypatch.setattr(hw, "_device_pool_view", lambda: pool)
    monkeypatch.setattr(hw, "_ram_bytes", lambda: (64 * GIB, 50 * GIB))
    monkeypatch.setattr(hw, "_accelerator_device", lambda **_: None)
    monkeypatch.setattr(hw, "gpu_class", lambda: "nvidia")
    monkeypatch.setattr(gpu_adapters, "windows_gpu_adapters", lambda: ())
    monkeypatch.setattr(hw, "_configured_engine", lambda: Engine(backend, "b12969", Path("llama-server")))

    for planning in (True, False):
        budget = hw.probe_budget(planning=planning)
        assert budget.cpu_engine is on_cpu
        if on_cpu:
            assert budget.uma and budget.total_device_bytes == 64 * GIB
            assert budget.usable_vram_bytes <= (64 if planning else 50) * GIB
