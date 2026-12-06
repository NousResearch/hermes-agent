"""Compute buffers that grow with the window are priced at the launch posture.

Qwen4Exp's QSA attention scores the whole window each microbatch. Under the router's unified KV
(``--parallel`` auto: every slot sees the full window) llama.cpp b11370 reserved ~46 bytes per
microbatch token per window token for each context, device plus host, and an MTP head is a second
context. At 256K that is 5.9 GiB per context at ``-ub 512`` and ~23 GiB at ``-ub 2048``; priced as
logits alone, the prefill posture loaded the target and then ran out of memory creating the MTP
context on a 128 GB DGX Spark.
"""

from __future__ import annotations

from dataclasses import replace

from hermes_cli.local_runtime.catalog import catalog_by_id
from hermes_cli.local_runtime.context_policy import (
    WINDOW_SCORED_UBATCHES, launch_args, plan_launch, posture_profile)
from hermes_cli.local_runtime.estimator import (
    HardwareBudget, LayerKind, ModelProfile, footprint_bytes)

GIB = 1 << 30
MIB = 1 << 20
# A 128 GB GB10 (DGX Spark) as the probe budgets it: the CUDA pool, 20% headroom, lazy reads.
SPARK = HardwareBudget(usable_vram_bytes=int(121.7 * GIB * 0.8), total_device_bytes=int(121.7 * GIB),
                       ram_available_bytes=0, uma=True)
# What b11370 allocated for Flash Next UD-IQ4_XS + ggml-org's Q8_0 head + the BF16 projector at
# -c 262144, -ub 512, unified KV, q8_0 cache, --lazy-mode on (MiB, from its own buffer logs).
MEASURED_256K_LEAN = (61222.13 + 644.14              # target weights, device + host
                      + 3291.18 + 644.14             # MTP head weights
                      + 865.5 + 248.1                # projector + its compute buffer
                      + 3264 + 816 + 512 + 128       # target and head KV
                      + 5111.55 + 798.45             # target compute, device + host
                      + 5053.94 + 808.15) * MIB      # head compute, device + host


def test_flash_next_on_a_128_gb_spark_runs_256k_at_the_lean_microbatch_and_is_priced_as_measured():
    entry = catalog_by_id()["qwen3.8-flash-next"]
    variant = entry.variants[0]

    plan = entry.launch_plan(variant, SPARK)
    args = launch_args(plan.profile, plan.decision, mtp_capable=True, uma=True,
                       mtp_prefill=plan.mtp_prefill)
    priced = footprint_bytes(plan.profile, plan.decision.window, overhead_bytes=plan.overhead_bytes)

    assert plan.decision.window == 262144 and not plan.decision.spilled
    assert "-ub" not in args
    assert MEASURED_256K_LEAN <= priced <= MEASURED_256K_LEAN * 1.1


def test_the_prefill_microbatch_pays_four_times_the_window_compute_of_the_lean_one():
    entry = catalog_by_id()["qwen3.8-flash-next"]
    profile = entry.profile(entry.variants[0])

    lean = posture_profile(profile, mtp_capable=True, mtp_prefill=False)
    stacked = posture_profile(profile, mtp_capable=True, mtp_prefill=True)

    assert stacked.window_compute_per_token == 4 * lean.window_compute_per_token
    assert lean.window_compute_per_token == 46 * 512 * 2


# Inkling 2 Mini (inkling2_loop) Q8_0 as profile_from_gguf reads it: 20 sliding-window layers
# (1024-token window) and 4 full-attention layers, 4 KiB of f16 KV per token each, MoE, 1M trained
# context. Its attention also scores the whole window each microbatch; on b12833 Metal llama.cpp
# reserved ~208 bytes per microbatch token per window token (14.4 GiB at 144K, -ub 512).
def _inkling2_mini() -> ModelProfile:
    return ModelProfile(
        name="Inkling-2-Mini-Q8_0", weights_bytes=27_808_121_856, embd_table_bytes=492_106_752,
        n_ctx_train=1_048_576, layers=[(LayerKind.SWA, 4096)] * 20 + [(LayerKind.FULL, 4096)] * 4,
        swa_window=1024, moe=True, architecture="inkling2_loop", n_vocab=201_024)


# A 48 GB Apple M-series machine as probe_budget(planning=True) reports it.
M_SERIES_48 = HardwareBudget(usable_vram_bytes=int(38.4 * GIB), total_device_bytes=48 * GIB,
                             ram_available_bytes=0, uma=True)


def test_inkling2_window_compute_is_priced():
    assert _inkling2_mini().window_compute_bytes == 208


def test_inkling2_on_48_gb_keeps_a_resident_window_by_shrinking_the_microbatch():
    profile = _inkling2_mini()

    plan = plan_launch(profile, M_SERIES_48)
    args = launch_args(plan.profile, plan.decision, uma=True, ubatch=plan.ubatch)
    priced = footprint_bytes(plan.profile, plan.decision.window, overhead_bytes=plan.overhead_bytes)

    # Priced at -ub 2048 the window buffer alone would be 208 x 2048 bytes per token (~26 GiB at
    # 64K); the plan instead drops the microbatch and keeps a wide window fully resident.
    assert not plan.decision.spilled
    assert plan.ubatch in WINDOW_SCORED_UBATCHES and plan.ubatch < 512
    assert plan.decision.window >= 192 * 1024
    assert priced <= M_SERIES_48.usable_vram_bytes
    assert args[args.index("-ub") + 1] == str(plan.ubatch)
    assert plan.profile.window_compute_per_token == 208 * plan.ubatch


def test_inkling2_keeps_the_default_microbatch_when_a_smaller_one_buys_nothing():
    # With a short trained context every candidate microbatch fits the whole window, so the
    # first (largest) is kept: a smaller -ub only trades prefill speed for nothing.
    profile = replace(_inkling2_mini(), n_ctx_train=32 * 1024)

    plan = plan_launch(profile, M_SERIES_48)

    assert plan.ubatch == WINDOW_SCORED_UBATCHES[0] == 512
    assert plan.decision.window == 32 * 1024 and not plan.decision.spilled


def test_architectures_without_window_compute_keep_the_prefill_microbatch():
    profile = replace(_inkling2_mini(), architecture="llama")

    plan = plan_launch(profile, M_SERIES_48)
    args = launch_args(plan.profile, plan.decision, uma=True, ubatch=plan.ubatch)

    assert args[args.index("-ub") + 1] == "2048"
