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

import pytest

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
# memory.used, utilization.gpu, index, uuid.
_TWO_CARD = ("24576, 24000, NVIDIA GeForce RTX 4090, 10de2684, 576, 37, 0, GPU-4090-uuid\n"
             "8192, 8000, NVIDIA L4, N/A, 192, N/A, 1, GPU-l4-uuid\n")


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
        "24576, 24000, NVIDIA GeForce RTX 4090, 10de2684, 576, [N/A], 0, GPU-4090-uuid\n")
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
        "N/A, N/A, NVIDIA Tesla T4, N/A, N/A, N/A, 0, GPU-t4-uuid\n"
        "N/A, N/A, NVIDIA Tesla T4, N/A, N/A, N/A, 1, GPU-t4-uuid\n")
    assert data is None
    assert hardware._nvidia_vram() is None


def test_cuda_visible_devices_restricts_the_budget_to_exposed_cards(monkeypatch):
    """The server child inherits CUDA_VISIBLE_DEVICES untouched, so a two-card host with
    only card 0 exposed must budget only card 0: summing every nvidia-smi row grants
    memory the engine cannot allocate. Identity follows the first *visible* row."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    data = _run_query(monkeypatch, _TWO_CARD)
    assert data is not None
    assert data["total_bytes"] == 24576 << 20
    assert data["free_bytes"] == 24000 << 20
    assert data["used_bytes"] == 576 << 20
    assert data["gpu_name"] == "NVIDIA GeForce RTX 4090"
    assert data["gpu_util_percent"] == 37


def test_cuda_visible_devices_by_uuid(monkeypatch):
    """UUID form: only the named card budgets, and it becomes the primary row."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-l4-uuid")
    data = _run_query(monkeypatch, _TWO_CARD)
    assert data is not None
    assert data["total_bytes"] == 8192 << 20
    assert data["gpu_name"] == "NVIDIA L4"
    assert data["gpu_util_percent"] == 0  # card 1 prints N/A util


def test_cuda_visible_devices_none_is_unknown(monkeypatch):
    """'none' exposes no card: the query answers None (RAM-backed path), never a
    zero-capacity card synthesised from hidden rows."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "none")
    assert _run_query(monkeypatch, _TWO_CARD) is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        (None, None),
        ("", (set(), set())),
        ("-1", (set(), set())),
        ("0,-1,1", ({0}, set())),
        ("0,1", ({0, 1}, set())),
    ],
)
def test_visible_gpu_filter_cuda_visibility_edges(monkeypatch, raw, expected):
    """NVIDIA visibility semantics: unset exposes every device, explicitly empty
    exposes none, and enumeration stops at the first invalid index."""
    if raw is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", raw)
    assert hardware._visible_gpu_filter() == expected
