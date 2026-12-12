"""A granted (override) window survives the boot-time re-fit continuously, not rung-quantized.

fit_to_free_memory re-tries the grant against the live card; when it does not fit zero-spill the
plan falls back to the ladder answer and then climbs to the largest window the card actually
holds — a binary search at the engine's 64-token n_ctx granularity, not the nearest rung below.
"""
from __future__ import annotations

from hermes_cli.local_runtime import context_policy
from hermes_cli.local_runtime.context_policy import (
    LaunchPlan, WindowDecision, _largest_fitting_window, fit_to_free_memory)
from hermes_cli.local_runtime.estimator import HardwareBudget, LayerKind, ModelProfile

GIB = 1 << 30
CAPACITY_TOKENS = 100_000  # synthetic: what the busy card actually holds
LADDER_ANSWER = 65_536     # synthetic: the rung-quantized ladder answer below the grant
GRANT = 130_000            # synthetic: the override that does not fit


def _profile() -> ModelProfile:
    return ModelProfile(
        name="m", weights_bytes=2 * GIB, embd_table_bytes=0, n_ctx_train=1 << 20,
        layers=[(LayerKind.FULL, 4096)] * 16 + [(LayerKind.RECURRENT, 0)] * 48)


def _budget() -> HardwareBudget:
    return HardwareBudget(usable_vram_bytes=32 * GIB, total_device_bytes=32 * GIB,
                          ram_available_bytes=0, commit_room_bytes=None)


def _fake_planner(monkeypatch, *, ladder=LADDER_ANSWER):
    """plan_launch stand-in: a requested window prices zero-spill iff it fits the card; the
    no-request re-plan returns the rung-quantized ladder answer."""
    def plan_launch(profile, budget, *, mtp_capable=False, fixed_overhead=0, requested_window=None):
        if requested_window is None:
            return LaunchPlan(WindowDecision(window=ladder, spill_bytes=0, kv_on_gpu=True), False, 0)
        fits = requested_window <= CAPACITY_TOKENS
        return LaunchPlan(
            WindowDecision(window=requested_window, spill_bytes=0 if fits else GIB, kv_on_gpu=fits),
            False, 0)
    monkeypatch.setattr(context_policy, "plan_launch", plan_launch)


def test_largest_fitting_window_lands_on_the_top_multiple_of_64(monkeypatch):
    """The search converges on the largest 64-token multiple that still prices zero-spill —
    never the midpoint of the probe grid, never the rung below."""
    _fake_planner(monkeypatch)
    found = _largest_fitting_window(_profile(), _budget(), mtp_capable=False, fixed_overhead=0,
                                    lo=LADDER_ANSWER, hi=GRANT)
    assert found == (CAPACITY_TOKENS // 64) * 64
    assert found % 64 == 0 and found <= CAPACITY_TOKENS < found + 64


def test_largest_fitting_window_returns_none_when_even_the_floor_fails(monkeypatch):
    """A ladder answer that no longer prices zero-spill leaves nothing to climb from."""
    _fake_planner(monkeypatch)
    found = _largest_fitting_window(_profile(), _budget(), mtp_capable=False, fixed_overhead=0,
                                    lo=CAPACITY_TOKENS + 64, hi=GRANT)
    assert found is None


def test_fit_climbs_continuously_toward_a_grant_that_does_not_fit(monkeypatch):
    """The grant does not fit the busy card: fall back to the ladder answer, then climb to the
    largest window the card holds — the space between rungs, not the rung below the grant."""
    _fake_planner(monkeypatch)
    capacity_plan = LaunchPlan(
        WindowDecision(window=GRANT, spill_bytes=0, kv_on_gpu=True), False, 0)
    out = fit_to_free_memory(capacity_plan, _profile(), _budget(), requested_window=GRANT)
    assert isinstance(out.decision, WindowDecision)
    assert not out.decision.spilled
    assert LADDER_ANSWER < out.decision.window <= CAPACITY_TOKENS
    assert out.decision.window == (CAPACITY_TOKENS // 64) * 64


def test_a_grant_that_fits_zero_spill_survives_untouched(monkeypatch):
    """A grant the live card holds is restored as-is: no re-plan, no shrink."""
    _fake_planner(monkeypatch)
    grant = 90_112  # below the card's hold, not a multiple of 64 either
    capacity_plan = LaunchPlan(WindowDecision(window=grant, spill_bytes=0, kv_on_gpu=True), False, 0)
    out = fit_to_free_memory(capacity_plan, _profile(), _budget(), requested_window=grant)
    assert isinstance(out.decision, WindowDecision)
    assert out.decision.window == grant and not out.decision.spilled
