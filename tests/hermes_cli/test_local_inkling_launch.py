"""Inkling 2 Mini launches as NVIDIA's 32 GB RTX Spark recipe does.

A catalog entry's microbatch is what the launch passes and what the plan prices.

The logits buffer is microbatch x vocab x 4 bytes. Inkling 2 Mini's 201K vocab at the policy's
2048 costs 1.6 GB, which is why NVIDIA's 16 GB recipe runs -ub 256. The launch flags and the
memory plan must agree on the number, before download (the catalog's own profile) and after (the
header read from disk, with the entry applied). The recipe's other controls reach the preset
llama-server reads: one slot and one context checkpoint (the server's defaults, four slots of 32
checkpoints, each holding the 40 sliding-window layers' KV, are memory Hermes does not price), the
256-token image cap, and backend sampling.
"""

from __future__ import annotations

from dataclasses import replace

from hermes_cli.local_runtime.catalog import catalog_by_id
from hermes_cli.local_runtime.context_policy import (
    PREFILL_UBATCH, RUNTIME_OVERHEAD_BYTES, LaunchPlan, WindowDecision, launch_args, plan_launch)
from hermes_cli.local_runtime.estimator import HardwareBudget, LayerKind, ModelProfile

_GIB = 1 << 30
_BUDGET = HardwareBudget(usable_vram_bytes=40 * _GIB, total_device_bytes=48 * _GIB,
                         ram_available_bytes=0, uma=True)


def _ubatch_flags(args: list[str]) -> tuple[int, int]:
    return int(args[args.index("-b") + 1]), int(args[args.index("-ub") + 1])


def _plan(profile: ModelProfile) -> tuple[LaunchPlan, list[str]]:
    plan = plan_launch(profile, _BUDGET, fixed_overhead=RUNTIME_OVERHEAD_BYTES)
    assert isinstance(plan.decision, WindowDecision)
    return plan, launch_args(profile, plan.decision)


def test_launch_flags_and_logits_price_follow_the_profile_microbatch():
    base = ModelProfile(name="m", weights_bytes=4 * _GIB, embd_table_bytes=0, n_ctx_train=262144,
                        layers=[(LayerKind.FULL, 4096)] * 8, n_vocab=200_000)
    for ubatch, expected in ((0, PREFILL_UBATCH), (256, 256)):
        plan, args = _plan(replace(base, ubatch=ubatch))
        batch, micro = _ubatch_flags(args)
        assert micro == expected
        assert batch >= micro
        assert plan.overhead_bytes - RUNTIME_OVERHEAD_BYTES == expected * 200_000 * 4


def test_inkling_launches_at_its_entry_microbatch_before_and_after_download():
    entry = catalog_by_id()["inkling-2-mini"]
    from_catalog = entry.profile(entry.variants[0])
    # A header read from disk carries no microbatch; the entry supplies it.
    from_disk = entry.as_measured(replace(from_catalog, ubatch=0))
    for profile in (from_catalog, from_disk):
        _, args = _plan(profile)
        assert _ubatch_flags(args) == (512, 256)


def test_inkling_preset_carries_the_recipe_controls(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hermes_cli.local_runtime import bootstrap, presets

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    entry = catalog_by_id()["inkling-2-mini"]
    variant = entry.variants[0]
    projector = bootstrap.assets_dir() / entry.mmproj.local_name
    projector.parent.mkdir(parents=True, exist_ok=True)
    projector.touch()
    monkeypatch.setattr(presets, "read_gguf_header", lambda p: SimpleNamespace(sampling_defaults={}))
    monkeypatch.setattr(presets, "profile_from_gguf",
                        lambda h: replace(entry.profile(variant), ubatch=0))
    spark = HardwareBudget(usable_vram_bytes=int(30 * _GIB * 0.8), total_device_bytes=30 * _GIB,
                           ram_available_bytes=0, uma=True, platform="win32")
    preset = presets.preset_for_model(tmp_path / f"{variant.model_id}.gguf", spark, set())
    assert preset is not None and preset.refusal is None and not preset.spilled
    keys = preset.keys
    assert (keys["ubatch-size"], keys["parallel"], keys["ctx-checkpoints"]) == ("256", "1", "1")
    assert (keys["image-max-tokens"], keys["backend-sampling"]) == ("256", "on")
    assert keys["mmproj"] == str(projector)
