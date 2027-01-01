"""What free memory may change about a launch planned for the whole card.

A capacity plan assumes other programs hold no more than the fixed margin. Beside a busier desktop
the launch is fitted to what is free: the window narrows, and at the planned window the microbatch
drops to llama.cpp's default when that is what fits. The second half holds for a model with MTP as
for one without: both price a larger logits buffer at the larger microbatch.
"""

from __future__ import annotations

from hermes_cli.local_runtime.context_policy import (
    FLOOR, PREFILL_UBATCH, fit_to_free_memory, launch_args, plan_launch)
from hermes_cli.local_runtime.estimator import (
    HardwareBudget, LayerKind, ModelProfile, footprint_bytes)

GIB = 1 << 30


def _model() -> ModelProfile:
    """Native window at the floor, so every card that holds the model reaches it."""
    return ModelProfile(name="floor-native", weights_bytes=10 * GIB, embd_table_bytes=0,
                        n_ctx_train=FLOOR, layers=[(LayerKind.FULL, 4096)] * 8, n_vocab=201024)


def _card(usable: int) -> HardwareBudget:
    return HardwareBudget(usable_vram_bytes=usable, total_device_bytes=usable + 2 * GIB,
                          ram_available_bytes=32 * GIB)


def _price(plan) -> int:
    return footprint_bytes(plan.profile, plan.decision.window, overhead_bytes=plan.overhead_bytes)


def _microbatch(plan, *, mtp: bool) -> str | None:
    args = launch_args(plan.profile, plan.decision, mtp_capable=mtp, prefill=plan.prefill)
    return args[args.index("-ub") + 1] if "-ub" in args else None


def test_an_mtp_launch_takes_the_default_microbatch_when_free_memory_holds_only_that():
    model = _model()
    planned = plan_launch(model, _card(64 * GIB), mtp_capable=True)
    assert planned.decision.window == FLOOR and _microbatch(planned, mtp=True) == str(PREFILL_UBATCH)
    busy = _card(_price(planned) - 1)
    offered = plan_launch(model, busy, mtp_capable=True)
    assert offered.decision.window == FLOOR and not offered.decision.spilled

    fitted = fit_to_free_memory(planned, model, busy, mtp_capable=True)

    assert fitted.decision.window == FLOOR and not fitted.decision.spilled
    assert _microbatch(fitted, mtp=True) is None    # llama.cpp's own default
    assert _price(fitted) <= busy.usable_vram_bytes


def test_a_card_with_room_for_the_planned_launch_keeps_it_whole():
    model = _model()
    planned = plan_launch(model, _card(64 * GIB), mtp_capable=True)

    fitted = fit_to_free_memory(planned, model, _card(_price(planned)), mtp_capable=True)

    assert fitted == planned
