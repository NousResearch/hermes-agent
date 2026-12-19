"""Which microbatch a model without MTP launches at.

The larger microbatch reads prompts faster and holds more memory. llama.cpp's default one is taken
where it keeps the model on the GPU and the larger one does not, or where it buys a larger window:
Inkling 2 Mini at a 64K window held 13.66 GiB at the default microbatch and 14.83 at 2048 on an RTX
5090 (b12969), which decides whether it fits a 16 GB card.
"""

from __future__ import annotations

from dataclasses import replace

from hermes_cli.local_runtime.context_policy import (
    DEFAULT_UBATCH, FLOOR, PREFILL_UBATCH, RUNTIME_OVERHEAD_BYTES, fit_to_free_memory,
    launch_args, plan_launch, ub_logits_bytes)
from hermes_cli.local_runtime.estimator import (
    HardwareBudget, LayerKind, ModelProfile, footprint_bytes)

GIB = 1 << 30
VOCAB = 201024


def _model(native: int = 1024 * 1024) -> ModelProfile:
    return ModelProfile(name="big-vocab", weights_bytes=10 * GIB, embd_table_bytes=0,
                        n_ctx_train=native, layers=[(LayerKind.FULL, 4096)] * 8, n_vocab=VOCAB)


def _card(usable: int) -> HardwareBudget:
    return HardwareBudget(usable_vram_bytes=usable, total_device_bytes=usable + 2 * GIB,
                          ram_available_bytes=32 * GIB)


def _floor_price(prefill: bool) -> int:
    overhead = RUNTIME_OVERHEAD_BYTES + ub_logits_bytes(VOCAB, mtp_capable=False, prefill=prefill)
    return footprint_bytes(_model(), FLOOR, overhead_bytes=overhead)


def _microbatch(plan) -> str | None:
    args = launch_args(plan.profile, plan.decision, prefill=plan.prefill)
    return args[args.index("-ub") + 1] if "-ub" in args else None


def test_the_logits_buffer_is_priced_at_the_microbatch_launched():
    assert ub_logits_bytes(VOCAB, mtp_capable=False, prefill=True) == PREFILL_UBATCH * VOCAB * 4
    assert ub_logits_bytes(VOCAB, mtp_capable=False) == DEFAULT_UBATCH * VOCAB * 4


def test_a_model_that_gets_the_same_window_either_way_keeps_the_larger_microbatch():
    plan = plan_launch(_model(native=FLOOR), _card(_floor_price(prefill=True) + 6 * GIB))

    assert plan.decision.window == FLOOR and not plan.decision.spilled
    assert _microbatch(plan) == str(PREFILL_UBATCH)


def test_the_default_microbatch_is_taken_where_it_buys_a_larger_window():
    card = _card(_floor_price(prefill=True))
    large_only = plan_launch(_model(), card, prefill_only=True)

    plan = plan_launch(_model(), card)

    assert large_only.decision.window == FLOOR and not large_only.decision.spilled
    assert plan.decision.window > FLOOR and not plan.decision.spilled
    assert _microbatch(plan) is None    # llama.cpp's own default
    assert footprint_bytes(plan.profile, plan.decision.window,
                           overhead_bytes=plan.overhead_bytes) <= card.usable_vram_bytes


def test_a_model_only_the_default_microbatch_keeps_on_the_gpu_launches_with_it():
    card = _card(_floor_price(prefill=True) - 1)
    assert _floor_price(prefill=False) < card.usable_vram_bytes

    plan = plan_launch(_model(), card)

    assert not plan.decision.spilled and plan.decision.window >= FLOOR
    assert _microbatch(plan) is None
    assert footprint_bytes(plan.profile, FLOOR, overhead_bytes=plan.overhead_bytes) == _floor_price(prefill=False)


def test_a_model_that_spills_either_way_keeps_the_larger_microbatch():
    plan = plan_launch(_model(), _card(_floor_price(prefill=False) - 1))

    assert plan.decision.spilled
    assert _microbatch(plan) == str(PREFILL_UBATCH)


def test_a_launch_measured_at_the_larger_microbatch_never_takes_the_default_one():
    """A DFlash draft runs beside its target at the larger microbatch or not at all."""
    card = _card(_floor_price(prefill=True) - 1)

    plan = plan_launch(_model(), card, prefill_only=True)
    assert plan.decision.spilled and _microbatch(plan) == str(PREFILL_UBATCH)

    roomy = plan_launch(_model(), _card(_floor_price(prefill=True) + 6 * GIB), prefill_only=True)
    narrowed = fit_to_free_memory(roomy, _model(), replace(card, usable_vram_bytes=_floor_price(prefill=True)),
                                  prefill_only=True)
    assert narrowed.decision.window == FLOOR and _microbatch(narrowed) == str(PREFILL_UBATCH)


def test_live_memory_that_holds_only_the_default_microbatch_switches_to_it():
    """Both microbatches reach the native window on an idle card, so the larger one is planned;
    when other programs leave room for the default one only, the launch must follow."""
    model = _model(native=FLOOR)
    idle = _card(_floor_price(prefill=True) + 6 * GIB)
    busy = _card(_floor_price(prefill=True) - 1)
    assert _floor_price(prefill=False) < busy.usable_vram_bytes
    plan = plan_launch(model, idle)
    assert _microbatch(plan) == str(PREFILL_UBATCH)

    fitted = fit_to_free_memory(plan, model, busy)

    assert not fitted.decision.spilled and fitted.decision.window == FLOOR
    assert _microbatch(fitted) is None
    assert footprint_bytes(fitted.profile, fitted.decision.window,
                           overhead_bytes=fitted.overhead_bytes) <= busy.usable_vram_bytes
