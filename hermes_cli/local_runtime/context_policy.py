"""Context policy — the window ladder for managed local models.

One contract: any model runs at any window up to its native max; hardware and session depth only
change tokens/s. Constants, not knobs — nothing in this module reads config. The policy encodes
behavior measured on real hardware (llama.cpp, discrete NVIDIA on Windows/WDDM, unified-memory).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from hermes_cli.local_runtime.estimator import (
    HardwareBudget, LayerKind, ModelProfile, PhysicsRefusal, ctx_bytes, footprint_bytes,
    physics_check)

FLOOR = 64 * 1024                     # = target; one internal constant
_LADDER_GROWTH = 1.5
_GROW_AT_OCCUPANCY = 0.85             # of the current window, at turn boundary
SPEED_FLOOR_TOK_S = 6.0               # deepest measured spill bottomed near this
_EARLY_COST_CTX_FRACTION = 0.15       # bounded early cost when weights spill

# The smallest ladder rung at which compression becomes the exception rather than the routine.
# Measured over 161 real agentic sessions: 66% complete uncompressed in 64K, 82% in 96K, 91% in
# 144K — and the marginal gain past 144K (+6 points for 216K) falls below the quality cost of
# stepping down another quant. The FLOOR remains the guarantee.
TARGET_WINDOW = 144 * 1024

# What a load really costs beyond weights + KV: CUDA contexts and compute buffers at the DEFAULT
# microbatch (-ub 512, no MTP). Measured on a 32 GiB card: a model estimated at 29.3 GiB loaded at
# ~31.2 GiB resident and fit still shaved a layer to CPU. Microbatch/MTP logits buffers are priced
# separately per model (ub_logits_bytes — they scale with vocab and once packed a card 3.9 GiB
# past this constant). Callers add mmproj bytes on top.
RUNTIME_OVERHEAD_BYTES = int(1.5 * (1 << 30))

# llama.cpp's default microbatch, and the larger one launch_args passes for faster prefill.
DEFAULT_UBATCH = 512
PREFILL_UBATCH = 2048


def ladder(native: int) -> list[int]:
    """64K -> 96K -> 128K -> ... -> native (native always the last rung)."""
    rungs: list[int] = []
    step = float(FLOOR)
    while step < native:
        rungs.append(int(step))
        step *= _LADDER_GROWTH
    rungs.append(native)
    return rungs


@dataclass
class WindowDecision:
    window: int
    spill_bytes: int              # weights displaced to host at this window
    kv_on_gpu: bool
    reasons: list[str] = field(default_factory=list)

    @property
    def spilled(self) -> bool:
        return self.spill_bytes > 0


def initial_window(profile: ModelProfile, budget: HardwareBudget, *, flash_attention: bool = True,
                   overhead_bytes: int = 0) -> WindowDecision | PhysicsRefusal:
    """The launch decision: largest cheap rung, never below the floor.

    Zero-spill rung: weights + ctx + overhead fit usable VRAM entirely. Bounded-early-cost rung
    (weights already exceed VRAM): largest rung whose ctx stays <= ~15% of usable VRAM. Floor
    everywhere, capped at native. ``overhead_bytes`` is runtime cost beyond weights+KV; zero keeps
    this pure physics for decision-table tests, production callers pass it.
    """
    refusal = physics_check(profile, budget, FLOOR, flash_attention=flash_attention,
                            overhead_bytes=overhead_bytes)
    if refusal:
        return refusal

    native = profile.n_ctx_train or FLOOR
    rungs = ladder(native)

    def kv(rung: int) -> int:
        return ctx_bytes(profile, rung, flash_attention=flash_attention)

    def need(rung: int) -> int:
        return footprint_bytes(profile, rung, flash_attention=flash_attention,
                               overhead_bytes=overhead_bytes)

    best_zero_spill: int | None = None
    for rung in rungs:
        if need(rung) > budget.usable_vram_bytes:
            break
        best_zero_spill = rung

    if best_zero_spill is not None and best_zero_spill >= min(FLOOR, native):
        window = best_zero_spill
        reason = f"largest zero-spill rung ({window // 1024}K)"
    else:
        # Weights spill from turn one (steep-curve model on a small card) — hold the floor, bound
        # the early ctx cost.
        cap = int(budget.usable_vram_bytes * _EARLY_COST_CTX_FRACTION)
        window = min(FLOOR, native)
        for rung in rungs:
            if rung < window:
                continue
            if (kv(rung) > cap
                    or need(rung) > budget.usable_vram_bytes + budget.ram_available_bytes):
                break
            window = rung
        reason = f"floor held at {window // 1024}K; weights spill (deliberate price of the guarantee)"

    kv_bytes = kv(window)
    return WindowDecision(window=window, reasons=[reason],
                          spill_bytes=max(0, need(window) - budget.usable_vram_bytes),
                          kv_on_gpu=kv_bytes + overhead_bytes <= budget.usable_vram_bytes)


@dataclass
class LaunchPlan:
    decision: WindowDecision | PhysicsRefusal
    prefill: bool                 # launches at PREFILL_UBATCH; otherwise llama.cpp's default
    overhead_bytes: int
    profile: ModelProfile | None = None   # as priced at the chosen posture (posture_profile)


def posture_profile(profile: ModelProfile, *, mtp_capable: bool, prefill: bool) -> ModelProfile:
    """``profile`` at one launch posture: window-scaled compute buffers grow with the microbatch
    launch_args passes, and MTP runs a second context beside the target."""
    ubatch = PREFILL_UBATCH if prefill else DEFAULT_UBATCH
    contexts = 2 if mtp_capable else 1
    return replace(profile, window_compute_per_token=profile.window_compute_bytes * ubatch * contexts)


def plan_launch(profile: ModelProfile, budget: HardwareBudget, *, mtp_capable: bool = False,
                fixed_overhead: int = RUNTIME_OVERHEAD_BYTES,
                requested_window: int | None = None, prefill_only: bool = False) -> LaunchPlan:
    """Window first, then prefill; price both postures at the effective window.

    A restored window may fit only under lean MTP. Evaluate it before discarding it because
    stacked exceeds memory, and keep deliberate spill when neither posture is resident.

    A model without MTP takes llama.cpp's default microbatch where that keeps it on the GPU and
    the larger one does not, or where it buys a larger window; otherwise the larger one.
    ``prefill_only`` is for a launch measured at the larger microbatch alone (a DFlash draft
    beside its target).
    """
    if mtp_capable and profile.kv_scale == 1.0:
        profile = replace(profile, kv_scale=1.2)

    initial: dict[bool, WindowDecision | PhysicsRefusal] = {}

    def candidate(stacked: bool) -> LaunchPlan:
        posture = posture_profile(profile, mtp_capable=mtp_capable, prefill=stacked)
        overhead = fixed_overhead + ub_logits_bytes(
            profile.n_vocab, mtp_capable=mtp_capable, prefill=stacked)
        decision = initial_window(posture, budget, overhead_bytes=overhead)
        initial[stacked] = decision
        if isinstance(decision, WindowDecision) and requested_window:
            target = min(requested_window, profile.n_ctx_train or requested_window)
            if target > decision.window and physics_check(
                    posture, budget, target, overhead_bytes=overhead) is None:
                need = footprint_bytes(posture, target, overhead_bytes=overhead)
                decision = WindowDecision(
                    window=target, spill_bytes=max(0, need - budget.usable_vram_bytes),
                    kv_on_gpu=ctx_bytes(posture, target) + overhead <= budget.usable_vram_bytes,
                    reasons=[f"grown window restored ({target // 1024}K)"])
        return LaunchPlan(decision, stacked, overhead, posture)

    if not mtp_capable:
        large = candidate(True)
        if prefill_only:
            return large
        default = candidate(False)
        if isinstance(large.decision, PhysicsRefusal):
            return default
        if isinstance(default.decision, PhysicsRefusal) or default.decision.spilled:
            return large
        if large.decision.spilled or large.decision.window < default.decision.window:
            return default
        return large
    lean = candidate(False)
    stacked = candidate(True)
    if isinstance(stacked.decision, PhysicsRefusal):
        return lean
    if isinstance(lean.decision, PhysicsRefusal):
        return stacked
    if stacked.decision.window < lean.decision.window:
        return lean
    if not stacked.decision.spilled:
        return stacked
    # A previously granted window keeps its spill policy unless lean can make it resident.
    stacked_initial, lean_initial = initial[True], initial[False]
    if (requested_window and isinstance(stacked_initial, WindowDecision)
            and isinstance(lean_initial, WindowDecision) and not stacked_initial.spilled
            and stacked_initial.window >= lean_initial.window
            and stacked.decision.window > stacked_initial.window and lean.decision.spilled):
        return stacked
    return lean


def _largest_fitting_window(profile: ModelProfile, live: HardwareBudget, *, mtp_capable: bool,
                            fixed_overhead: int, lo: int, hi: int,
                            prefill_only: bool = False) -> int | None:
    """The largest multiple of 64 in (lo, hi] that ``plan_launch`` prices as zero-spill against
    ``live``, or None if even ``lo`` fails a re-pricing.

    ``lo`` must fit (the ladder's answer); ``hi`` is the bounded grant -- probed first, since
    the request can itself fit when the physics check, not the spill test, is what rejected
    it. A probe counts as fitting only when plan_launch adopts the window itself
    (``decision.window >= window``) non-spilled: a smaller non-spill fallback is a rejection,
    not a fit. Memory grows monotonically with the window, so the binary search at the
    engine's 64-token n_ctx granularity converges in ~log2(range/64) pure-arithmetic probes.
    Rung-quantized fallbacks leave the space between rungs on the table: a pinned window can
    fall a full rung short of what the live card actually holds (2026-12-06).
    """
    def fits(window: int) -> bool:
        decision = plan_launch(profile, live, mtp_capable=mtp_capable,
                               fixed_overhead=fixed_overhead, requested_window=window,
                               prefill_only=prefill_only).decision
        return (isinstance(decision, WindowDecision) and not decision.spilled
                and decision.window >= window)

    lo = (lo // 64) * 64
    hi = (hi // 64) * 64
    if hi > lo and fits(hi):
        return hi
    while hi - lo > 64:
        mid = ((lo + hi) // 2 // 64) * 64
        if fits(mid):
            lo = mid
        else:
            hi = mid
    return lo if fits(lo) else None


def fit_to_free_memory(plan: LaunchPlan, profile: ModelProfile, live: HardwareBudget, *,
                       mtp_capable: bool = False,
                       fixed_overhead: int = RUNTIME_OVERHEAD_BYTES,
                       requested_window: int | None = None,
                       prefill_only: bool = False) -> LaunchPlan:
    """Narrow a resident capacity plan to what the card's free memory holds now.

    The window moves down, to the floor at most. At the planned window the microbatch follows the
    free-memory plan, so a launch planned at the larger one takes llama.cpp's default where other
    programs leave room for that alone. A plan that already spills keeps its placement, and so
    does a card too busy to hold even the floor: moving weights to the CPU on a live reading is
    how a launch once pinned a fitting model to the CPU, because the reading still counted memory
    the outgoing server was about to free. A granted (override) window is re-tried against the
    live card as well: it survives while it fits zero-spill, and otherwise falls back to the
    largest window that does — continuous, not rung-quantized: a ladder-only re-plan once dropped
    a pinned window at every boot because it never saw the grant.
    """
    decision = plan.decision
    if not isinstance(decision, WindowDecision) or decision.spilled:
        return plan
    now = plan_launch(profile, live, mtp_capable=mtp_capable, fixed_overhead=fixed_overhead,
                      requested_window=requested_window, prefill_only=prefill_only)
    if isinstance(now.decision, WindowDecision) and requested_window is not None:
        # The grant is bounded by what the capacity plan itself would grant, the request, and
        # the model's native training length.
        grant_ceiling = min(requested_window, profile.n_ctx_train or requested_window,
                            decision.window)
        if now.decision.spilled or now.decision.window < grant_ceiling:
            # The grant did not survive the live card: it either spilled (re-plan on the
            # ladder alone so a spilled "restored" window cannot drag the plan into the
            # floor-hold branch), or the physics check rejected it and returned a smaller
            # NON-spilled rung — the RAM-poor variant a spill-only trigger never sees. Either
            # way, climb continuously from the fitted rung toward the ceiling: rung
            # quantization alone can drop a pinned window a full rung short (2026-12-06).
            if now.decision.spilled:
                now = plan_launch(profile, live, mtp_capable=mtp_capable,
                                  fixed_overhead=fixed_overhead, prefill_only=prefill_only)
            if (isinstance(now.decision, WindowDecision) and not now.decision.spilled
                    and grant_ceiling > now.decision.window):
                climbed = _largest_fitting_window(
                    profile, live, mtp_capable=mtp_capable,
                    fixed_overhead=fixed_overhead, prefill_only=prefill_only,
                    lo=now.decision.window, hi=grant_ceiling)
                if climbed is not None and climbed > now.decision.window:
                    now = plan_launch(profile, live, mtp_capable=mtp_capable,
                                      fixed_overhead=fixed_overhead, requested_window=climbed,
                                      prefill_only=prefill_only)
    if isinstance(now.decision, WindowDecision) and not now.decision.spilled:
        if now.decision.window >= decision.window:
            if now.prefill == plan.prefill:
                return plan
            # Same window, other microbatch: the planned one no longer fits beside other programs.
            return LaunchPlan(replace(now.decision, window=decision.window, reasons=[
                f"{decision.window // 1024}K held at the default microbatch beside other "
                "programs' GPU memory"]), now.prefill, now.overhead_bytes, now.profile)
        return LaunchPlan(replace(now.decision, reasons=[
            f"{now.decision.window // 1024}K fits beside other programs' GPU memory "
            f"({decision.window // 1024}K would not)"]), now.prefill, now.overhead_bytes, now.profile)
    floor = min(FLOOR, profile.n_ctx_train or FLOOR)
    if decision.window <= floor:
        return plan
    return LaunchPlan(WindowDecision(window=floor, spill_bytes=0, kv_on_gpu=True, reasons=[
        f"floor held at {floor // 1024}K; other programs hold most of the GPU memory"]),
        plan.prefill, plan.overhead_bytes, plan.profile)


@dataclass
class GrowthDecision:
    action: str                   # "grow" | "hold" | "compress-default"
    next_window: int | None = None
    reason: str = ""


def growth_decision(profile: ModelProfile, budget: HardwareBudget, *,
                    current_window: int, session_tokens: int, measured_decode_tok_s: float | None,
                    server_idle: bool, flash_attention: bool = True,
                    occupancy_confirmed: bool = False) -> GrowthDecision:
    """One growth evaluation, END-OF-TURN ONLY (recurrent state cannot rewind mid-sequence).

    Gate order: occupancy (~85%) → native cap → idleness (growth only on an otherwise-idle
    server) → speed floor (below it compression is the default) → re-fit against LIVE free memory
    (the rung must fit NOW, not at launch). ``occupancy_confirmed`` skips gate 1 when the caller's
    own compression gate already fired, so two edge definitions can't deadlock into
    compress-before-grow.
    """
    if not occupancy_confirmed and session_tokens < current_window * _GROW_AT_OCCUPANCY:
        return GrowthDecision("hold", reason="session below growth occupancy")

    native = profile.n_ctx_train or current_window
    if current_window >= native:
        return GrowthDecision("compress-default", reason="at native window; compression is the only move")

    if not server_idle:
        return GrowthDecision("hold", reason="server busy; re-grant deferred to idle")

    if measured_decode_tok_s is not None and measured_decode_tok_s < SPEED_FLOOR_TOK_S:
        return GrowthDecision(
            "compress-default",
            reason=(f"decode {measured_decode_tok_s:.1f} tok/s below the "
                    f"~{SPEED_FLOOR_TOK_S:.0f} tok/s floor; growth is now an "
                    "explicit per-session choice"))

    next_rung = next((r for r in ladder(native) if r > current_window), native)

    # Re-fit against live free memory: allocation beyond residency is the slow path, so a rung
    # that no longer fits doesn't get granted.
    kv = ctx_bytes(profile, next_rung, flash_attention=flash_attention)
    if profile.weights_bytes + kv > budget.usable_vram_bytes + budget.ram_available_bytes:
        return GrowthDecision("compress-default", reason="next rung exceeds physics; compression instead")

    return GrowthDecision("grow", next_window=next_rung,
                          reason=f"rung {current_window // 1024}K -> {next_rung // 1024}K")


def recurrent_spill_blocks(profile: ModelProfile, spill_bytes: int | None = None) -> list[int]:
    """Recurrent (n_head_kv==0) block indices whose FFN weights cover ``spill_bytes``.

    Takes the fewest blocks, lowest index first (llama.cpp's -ngl also keeps the front blocks on
    the host). Every recurrent block when ``spill_bytes`` is None, when any recurrent block's FFN
    size is unknown, or when all of them together still fall short (fit spills the rest).
    """
    recurrent = [i for i, (kind, _) in enumerate(profile.layers) if kind == LayerKind.RECURRENT]
    if spill_bytes is None or any(i not in profile.ffn_block_bytes for i in recurrent):
        return recurrent
    chosen: list[int] = []
    covered = 0
    for i in recurrent:
        if covered >= spill_bytes:
            break
        chosen.append(i)
        covered += profile.ffn_block_bytes[i]
    return chosen


def spill_overrides(profile: ModelProfile, spill_bytes: int | None = None) -> list[str]:
    """-ot placement for spilled configs: expert/FFN weights to host so attention + KV stay
    GPU-resident. MoE gets the expert pattern; hybrids push the FFNs of just enough recurrent
    blocks to cover ``spill_bytes`` (their n_head_kv==0 layers carry no KV worth protecting, and
    full-attention FFNs stay on the GPU)."""
    if profile.moe:
        return ["-ot", r"blk\.\d+\.ffn_.*_exps\.weight=CPU"]
    blocks = recurrent_spill_blocks(profile, spill_bytes)
    if blocks:
        return ["-ot", r"blk\.({})\.ffn_.*\.weight=CPU".format("|".join(map(str, blocks)))]
    return []  # dense: fit's back-to-front layer cut is the only axis


def launch_args(profile: ModelProfile, decision: WindowDecision, *, flash_attention: bool = True,
                mtp_capable: bool = False, mtp_draft_depth: int = 3, uma: bool = False,
                prefill: bool = False) -> list[str]:
    """Per-model launch flags from a window decision. Explicit -c puts fit into
    spill-weights-and-hold-ctx; q8 KV cache wherever flash attention exists; -ot placement on
    spilled configs — DISCRETE cards only. Without ``prefill`` the engine keeps its own batch
    sizes."""
    args = ["-c", str(decision.window)]
    if mtp_capable:
        args += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp_draft_depth),
                 "--backend-sampling", "--spec-draft-backend-sampling"]
    if prefill:
        args += ["-b", "4096" if mtp_capable else str(PREFILL_UBATCH), "-ub", str(PREFILL_UBATCH)]
    if flash_attention:
        # q8_0 blocks are 32 elements and cannot serve head dims that 32 does not divide.
        kv_type = "q8_0" if profile.kv_q8_ok else "f16"
        args += ["-ctk", kv_type, "-ctv", kv_type, "-fa", "on"]
    if decision.spilled and not uma:
        args += spill_overrides(profile, decision.spill_bytes)
    return args


def ub_logits_bytes(n_vocab: int, *, mtp_capable: bool, prefill: bool = False) -> int:
    """GPU logits/compute-buffer cost of the microbatch posture chosen by launch_args, priced from
    the model's own vocab and calibrated against measured server RSS (Qwen3.8 Q4, both postures,
    three windows). Without MTP it is microbatch x vocab x 4 bytes."""
    v = max(0, int(n_vocab))
    if not mtp_capable:
        return (PREFILL_UBATCH if prefill else DEFAULT_UBATCH) * v * 4
    if prefill:
        return int(2048 * v * 4 * 1.5)
    return 512 * v * 4 * 2
