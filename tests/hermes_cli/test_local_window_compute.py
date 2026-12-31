"""Compute buffers that grow with the window are priced at the launch posture.

Qwen4Exp's QSA attention scores the whole window each microbatch. Under the router's unified KV
(``--parallel`` auto: every slot sees the full window) llama.cpp b11370 reserved ~46 bytes per
microbatch token per window token for each context, device plus host, and an MTP head is a second
context. At 256K that is 5.9 GiB per context at ``-ub 512`` and ~23 GiB at ``-ub 2048``; priced as
logits alone, the prefill posture loaded the target and then ran out of memory creating the MTP
context on a 128 GB DGX Spark.
"""

from __future__ import annotations

from hermes_cli.local_runtime.catalog import catalog_by_id
from hermes_cli.local_runtime.context_policy import launch_args, plan_launch, posture_profile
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
                       prefill=plan.prefill)
    priced = footprint_bytes(plan.profile, plan.decision.window, overhead_bytes=plan.overhead_bytes)

    assert plan.decision.window == 262144 and not plan.decision.spilled
    assert "-ub" not in args
    assert MEASURED_256K_LEAN <= priced <= MEASURED_256K_LEAN * 1.1


def test_the_prefill_microbatch_pays_four_times_the_window_compute_of_the_lean_one():
    entry = catalog_by_id()["qwen3.8-flash-next"]
    profile = entry.profile(entry.variants[0])

    lean = posture_profile(profile, mtp_capable=True, prefill=False)
    stacked = posture_profile(profile, mtp_capable=True, prefill=True)

    assert stacked.window_compute_per_token == 4 * lean.window_compute_per_token


# Inkling 2 Mini Q8_0 as profile_from_gguf reads a build the catalog does not carry.
INKLING_Q8 = ModelProfile(
    name="Inkling-2-Mini-Q8_0", weights_bytes=27_808_121_856, embd_table_bytes=492_106_752,
    n_ctx_train=1_048_576, layers=[(LayerKind.SWA, 4096)] * 40 + [(LayerKind.FULL, 4096)] * 8,
    swa_window=1024, moe=True, architecture="inkling2_loop", n_vocab=201_024)
# A 48 GB M5 Pro as the probe budgets it: unified memory, 20% headroom.
M5_PRO_48 = HardwareBudget(usable_vram_bytes=int(48 * GIB * 0.8), total_device_bytes=48 * GIB,
                           ram_available_bytes=0, uma=True)
# What b12969 on Metal reserved for that file with a q8_0 cache at -c 331776, -ub 512 (MiB).
MEASURED_INKLING_324K = (26050 + 469       # weights, device + host
                         + 5642            # KV
                         + 787 + 3459      # compute, device + host
                         ) * MIB


def test_an_inkling_build_outside_the_catalog_is_priced_for_its_window_compute():
    """Unpriced, the plan was a 486K window at -ub 2048, for which b12969 reserves 51.3 GiB."""
    plan = plan_launch(INKLING_Q8, M5_PRO_48)
    priced = footprint_bytes(plan.profile, plan.decision.window, overhead_bytes=plan.overhead_bytes)

    assert plan.decision.window == 331776 and not plan.decision.spilled and not plan.prefill
    assert MEASURED_INKLING_324K <= priced <= MEASURED_INKLING_324K * 1.1
