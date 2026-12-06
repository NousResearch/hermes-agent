"""The shared nvidia-smi query: multi-row summing, N/A tolerance, unknown-vs-zero.

On multi-GPU hosts llama.cpp splits layers across every card, so the budget must see summed
memory. One N/A field must not discard the other cards' data — but a query whose MEMORY
CAPACITY is all N/A (vGPU, MIG without an instance, WSL1) is unknown, not zero-capacity:
synthesizing total_bytes=0 would outrank the RAM-backed budget and force a spilled floor
launch on exactly the hosts this parser is meant to accommodate.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

from hermes_cli.local_runtime import hardware


def _run_query(monkeypatch, stdout: str):
    """Drive ``_cached_nvidia_gpu_query`` over a scripted nvidia-smi stdout."""
    monkeypatch.setattr(hardware, "_nvidia_smi_path", lambda: "nvidia-smi-fake")
    monkeypatch.setattr(hardware, "_gpu_query_cache", None)
    monkeypatch.setattr(hardware, "subprocess", SimpleNamespace(
        run=lambda *a, **k: SimpleNamespace(returncode=0, stdout=stdout),
        TimeoutExpired=subprocess.TimeoutExpired,
    ))
    return hardware._cached_nvidia_gpu_query()


# Column order matches the query: memory.total, memory.free, name, pci.device_id,
# memory.used, utilization.gpu.
_TWO_CARD = ("24576, 24000, NVIDIA GeForce RTX 4090, 10de2684, 576, 37\n"
             "8192, 8000, NVIDIA L4, N/A, 192, N/A\n")


def test_two_cards_sum_memory_and_keep_the_primary_identity(monkeypatch):
    data = _run_query(monkeypatch, _TWO_CARD)
    assert data is not None
    assert data["total_bytes"] == 32768 << 20        # 24576 + 8192 MiB
    assert data["free_bytes"] == 32000 << 20         # 24000 + 8000 MiB
    assert data["used_bytes"] == 768 << 20           # 576 + 192 MiB (N/A used would add 0)
    assert data["gpu_util_percent"] == 37            # primary row; second card prints N/A
    assert data["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert data["gpu_pci_id"] == int("10de2684", 16)


def test_na_utilization_keeps_the_card(monkeypatch):
    """The old parser discarded the ENTIRE query on one unparsable field, silently dropping
    the GPU budget to RAM; a single N/A util must keep the memory data."""
    data = _run_query(
        monkeypatch,
        "24576, 24000, NVIDIA GeForce RTX 4090, 10de2684, 576, [N/A]\n")
    assert data is not None
    assert data["total_bytes"] == 24576 << 20
    assert data["free_bytes"] == 24000 << 20
    assert data["used_bytes"] == 576 << 20
    assert data["gpu_util_percent"] == 0


def test_all_na_capacity_is_unknown_not_zero(monkeypatch):
    """Regression (review F1): every row N/A -> None, restoring the RAM-backed budget path.
    A zero-capacity record outranks 'unknown' downstream and would force a spilled floor
    launch where the base code launched a comfortable zero-spill window."""
    data = _run_query(
        monkeypatch,
        "N/A, N/A, NVIDIA Tesla T4, N/A, N/A, N/A\n"
        "N/A, N/A, NVIDIA Tesla T4, N/A, N/A, N/A\n")
    assert data is None
    assert hardware._nvidia_vram() is None
