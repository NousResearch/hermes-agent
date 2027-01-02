"""Hypothesis property tests for CompactionPolicy, stated_window, and lazy package imports (zero mocks)."""

from __future__ import annotations

import subprocess
import sys

from hypothesis import given
from hypothesis import strategies as st

from agent.compaction.policy import (
    FALLBACK_CONTEXT_LENGTH,
    CompactionPolicy,
    compute_tail_budget,
    compute_threshold,
    effective_threshold_ratio,
    stated_window,
)


@given(
    window=st.integers(min_value=2_000, max_value=2_000_000),
    reserve=st.integers(min_value=0, max_value=64_000),
    ratio=st.floats(min_value=0.05, max_value=0.99, allow_nan=False, allow_infinity=False),
)
def test_policy_invariants_across_windows(window: int, reserve: int, ratio: float):
    cfg = {
        "model": {"context_length": window},
        "agent": {"max_tokens": reserve},
        "compression": {"threshold": ratio},
    }
    pol = CompactionPolicy.from_config(cfg)
    assert pol.context_length == window
    assert 1 <= pol.input_window <= window
    assert 1 <= pol.threshold < pol.input_window or pol.input_window == 1
    assert pol.tail_budget >= 1
    assert pol.soft_ceiling >= pol.tail_budget
    assert pol.max_summary_tokens <= 10_000


@given(
    window=st.integers(min_value=4_000, max_value=1_000_000),
    stated=st.integers(min_value=4_000, max_value=1_000_000),
)
def test_stated_window_overrides_config_and_route(window: int, stated: int):
    pol = CompactionPolicy.from_config({"model": {"context_length": window}}, window=window * 2, stated=stated)
    assert pol.context_length == stated


@given(
    limit=st.integers(min_value=1024, max_value=2_000_000),
    template=st.sampled_from([
        "maximum context length is {n} tokens",
        "max_model_len={n}",
        "prompt is 999999 > {n} maximum",
        "model supports up to {n} tokens",
    ]),
)
def test_stated_window_extracts_provider_limits(limit: int, template: str):
    assert stated_window(template.format(n=limit)) == limit


def test_stated_window_ignores_output_only_limits():
    assert stated_window("exceeded output token limit of 8192") is None
    assert stated_window("output limit is 16384") is None


@given(input_tokens=st.integers(min_value=0, max_value=1_000_000))
def test_summary_budget_respects_floor_and_ceiling(input_tokens: int):
    pol = CompactionPolicy.from_config(None)
    assert pol.context_length == FALLBACK_CONTEXT_LENGTH
    budget = pol.summary_budget(input_tokens)
    assert 2_000 <= budget <= pol.max_summary_tokens


@given(
    effective=st.integers(min_value=2_000, max_value=1_000_000),
    ratio=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_compute_threshold_and_tail_budget_are_strictly_bounded(effective: int, ratio: float):
    th = compute_threshold(effective, ratio)
    assert 1 <= th < effective
    tail = compute_tail_budget(effective, th)
    assert 1 <= tail <= th or tail == 10_000


def test_from_config_respects_explicit_threshold_and_floors_default_under_512k():
    assert effective_threshold_ratio(256_000, 0.50) == 0.75
    assert effective_threshold_ratio(256_000, 0.30) == 0.30
    assert effective_threshold_ratio(256_000, 0.60) == 0.60
    assert effective_threshold_ratio(1_000_000, 0.50) == 0.50
    assert CompactionPolicy.from_config({"model": {"context_length": 256_000}}).threshold == int(256_000 * 0.75)
    assert CompactionPolicy.from_config({"model": {"context_length": 256_000}, "compression": {"threshold": 0.50}}).threshold == int(256_000 * 0.75)
    assert CompactionPolicy.from_config({"model": {"context_length": 256_000}, "compression": {"threshold": 0.30}}).threshold == int(256_000 * 0.30)
    assert CompactionPolicy.from_config({"model": {"context_length": 400_000}, "compression": {"threshold": 0.60}}).threshold == int(400_000 * 0.60)
    assert CompactionPolicy.from_config({"model": {"context_length": 1_000_000}, "compression": {"threshold": 0.50}}).threshold == int(1_000_000 * 0.50)


def test_lazy_package_import_does_not_load_heavy_engines():
    code = (
        "import sys; "
        "from agent.compaction import CompactionPolicy, GuardDecision, CutPlanFact, RowKind, plan_compaction_cut; "
        "assert 'agent.compaction.context_compressor' not in sys.modules; "
        "assert 'agent.compaction.conversation_compression' not in sys.modules; "
        "assert CompactionPolicy.from_config(None).context_length == 256000"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
