"""Inkling 2 Mini's 3-bit build on the memory tier it was added for: 16 GB cards and the 32 GB
RTX Spark.

Measured with llama.cpp b12969 (CUDA, x64) on an RTX 5090, automatic slots, the Q8_0 projector,
q8_0 cache. The launch a 16 GB card gets (64K window, default microbatch, backend sampling) held
13.66 GiB of dedicated memory after the load and 13.82 after a tool call, an image and a
51K-token prompt; the arm64 RTX Spark held 13.44. At every window rung the card held, the engine's
own buffer lines grow by the bytes per window token below.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from hermes_cli.local_runtime import bootstrap, presets
from hermes_cli.local_runtime.catalog import (
    PLEASANT_FLOOR_TOK_S, catalog_by_id, predicted_decode_tok_s, recommended_entry, select_variant)
from hermes_cli.local_runtime.context_policy import FLOOR, launch_args, posture_profile
from hermes_cli.local_runtime.estimator import HardwareBudget, ctx_bytes, footprint_bytes

GIB = 1 << 30
MIB = 1 << 20
_N1X_PCI_ID = 0x2E1210DE
MEASURED_64K = int(13.82 * GIB)
KV_PER_TOKEN = 17408                                   # K and V, eight full-attention layers
DEVICE_COMPUTE_PER_TOKEN = {512: 7168, 2048: 16384}    # by microbatch
HOST_COMPUTE_PER_TOKEN = {512: 3072, 2048: 12288}


def _card(total_mib: int) -> HardwareBudget:
    """A discrete card as hardware.probe_budget budgets it: the total less max(2 GiB, 9%)."""
    total = total_mib * MIB
    return HardwareBudget(usable_vram_bytes=total - max(2 * GIB, int(total * 0.09)),
                          total_device_bytes=total, ram_available_bytes=32 * GIB)


def _unified(size_gib: float) -> HardwareBudget:
    total = int(size_gib * GIB)
    return HardwareBudget(usable_vram_bytes=int(total * 0.80), total_device_bytes=total,
                          ram_available_bytes=0, uma=True)


def _inkling():
    entry = catalog_by_id()["inkling-2-mini"]
    return entry, entry.variants[0]


@pytest.mark.parametrize("total_mib", [16303, 16380])   # two totals that 16 GB cards report
def test_a_16_gb_card_holds_it_at_the_floor_window_with_the_default_microbatch(total_mib):
    entry, variant = _inkling()
    card = _card(total_mib)

    plan = entry.launch_plan(variant, card)
    priced = footprint_bytes(plan.profile, plan.decision.window, overhead_bytes=plan.overhead_bytes)

    assert plan.decision.window == FLOOR and not plan.decision.spilled
    assert "-ub" not in launch_args(plan.profile, plan.decision, prefill=plan.prefill)
    assert MEASURED_64K <= priced <= card.usable_vram_bytes
    picked = recommended_entry(card)
    assert picked is not None and picked[0].id == entry.id


@pytest.mark.parametrize("microbatch", [512, 2048])
def test_its_price_grows_with_the_window_as_fast_as_the_engines_buffers(microbatch):
    """Device and host buffers both: on unified memory they come out of one pool."""
    entry, variant = _inkling()
    profile = posture_profile(entry.profile(variant), mtp_capable=False, prefill=microbatch == 2048)
    engine = KV_PER_TOKEN + DEVICE_COMPUTE_PER_TOKEN[microbatch] + HOST_COMPUTE_PER_TOKEN[microbatch]

    for window in (98304, 497664, 1048576):
        assert ctx_bytes(profile, window) - ctx_bytes(profile, FLOOR) >= engine * (window - FLOOR)


def test_a_larger_card_gets_a_larger_window_before_the_larger_microbatch():
    entry, variant = _inkling()
    card = _card(24564)

    plan = entry.launch_plan(variant, card)

    assert plan.decision.window > FLOOR and not plan.decision.spilled
    assert not plan.prefill
    assert footprint_bytes(plan.profile, plan.decision.window,
                           overhead_bytes=plan.overhead_bytes) <= card.usable_vram_bytes


def test_its_preset_carries_the_projector_and_backend_sampling(tmp_path, monkeypatch):
    entry, variant = _inkling()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(presets, "read_gguf_header", lambda path: SimpleNamespace(
        sampling_defaults={"temp": "1", "top-p": "1", "top-k": "0", "min-p": "0"}))
    monkeypatch.setattr(presets, "profile_from_gguf", lambda header: entry.profile(variant))
    projector = bootstrap.assets_dir() / entry.mmproj.local_name
    projector.parent.mkdir(parents=True, exist_ok=True)
    projector.touch()

    preset = presets.preset_for_model(tmp_path / f"{variant.model_id}.gguf", _card(16380), set())

    assert preset.window == FLOOR and not preset.spilled
    assert "ubatch-size" not in preset.keys and "batch-size" not in preset.keys
    assert preset.keys["backend-sampling"] == "on"
    assert preset.keys["mmproj"] == str(projector)
    assert (preset.keys["temp"], preset.keys["top-k"]) == ("1", "0")   # the file's own sampling


def test_the_32_gb_rtx_spark_gets_it_as_the_product_default():
    """A 32 GB unit with a 16 GB carve-out holds neither Qwen4 nor the 27B. The pool is modelled
    from the 64 GB unit's reading; no 32 GB unit has been read."""
    spark = replace(_unified(22.7), platform="win32", gpu_pci_id=_N1X_PCI_ID)

    for bigger in ("qwen4-35b-a3b", "qwen3.8-27b"):
        choice = select_variant(catalog_by_id()[bigger], spark)
        assert choice is None or not choice.zero_spill
    picked = recommended_entry(spark)
    assert (picked[0].id, picked[1]) == ("inkling-2-mini", "product-default")


def test_other_unified_memory_machines_are_not_told_to_run_it():
    """It fits a 24 GB pool, and no run on Metal, Vulkan or an integrated GPU stands behind it:
    priced as a dense model of its size it stays under the floor there."""
    entry, variant = _inkling()
    machine = _unified(24)

    choice = select_variant(entry, machine)
    assert choice is not None and choice.zero_spill
    assert predicted_decode_tok_s(entry, variant, machine) < PLEASANT_FLOOR_TOK_S
    assert recommended_entry(machine) is None
    # The RTX Spark's GPU under Linux is another product, with no default of its own.
    assert recommended_entry(replace(machine, platform="linux", gpu_pci_id=_N1X_PCI_ID)) is None
