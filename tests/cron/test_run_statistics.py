"""Cron run statistics: duration, tokens and estimated cost on a finished run.

Covers the helpers that render the ``### Run Statistics`` line and price the run, the
``RUN_JOB_FLAGS`` route that carries the stats back from a fire that ran in another
process, the ``mark_job_run`` persistence (``last_run_metadata`` + capped
``run_history``), and the subagent token rollup that makes the parent's counters the
single source of truth for a run's totals.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


# ── rendering ──────────────────────────────────────────────────────────

def test_stats_section_renders_total_and_parts():
    from cron.scheduler import _build_run_stats_section

    line = _build_run_stats_section(
        12.3,
        {"input_tokens": 1000, "output_tokens": 300, "cache_read_tokens": 9000, "reasoning_tokens": 100},
        {"exec": 2},
        0.0042,
    )
    assert line.startswith("### Run Statistics\n")
    assert "12.3s" in line
    assert "10.4k tok" in line          # 1000 + 9000 in, 300 + 100 out
    assert "in:10k (9k=90% cache)" in line
    assert "out:400 (100=25% think)" in line
    assert "blocked: 2 exec" in line
    assert line.rstrip().endswith("≈ $0.0042")
    assert line.endswith("\n")


def test_stats_section_omits_cost_and_annotations_when_absent():
    from cron.scheduler import _build_run_stats_section

    line = _build_run_stats_section(3.0, {"input_tokens": 500, "output_tokens": 20})
    assert "3.0s · 520 tok" in line
    assert "cache" not in line
    assert "think" not in line
    assert "≈" not in line
    assert "blocked" not in line


def test_cost_label_is_empty_without_a_cost_and_marks_the_estimate():
    from cron.scheduler import _cost_label

    assert _cost_label(None) == ""
    assert _cost_label(0.0) == ""
    # Upstream's label carries a leading "~"; the stats line already says "≈".
    assert _cost_label(0.0042) == " ≈ $0.0042"
    assert _cost_label(0.00002) == " ≈ $<0.0001"


# ── cost estimation ────────────────────────────────────────────────────

def test_cost_prefers_the_agents_own_total():
    from cron.scheduler import _estimate_run_cost

    agent = SimpleNamespace(session_estimated_cost_usd=0.0123, model="m", provider=None, base_url=None)
    assert _estimate_run_cost(agent, {"input_tokens": 10}) == 0.0123


def test_cost_falls_back_to_pricing_the_token_dict(monkeypatch):
    from cron import scheduler

    seen = {}

    class _Result:
        amount_usd = 0.5
        status = "estimated"

    def fake_estimate(model, usage, *, provider=None, base_url=None):
        seen.update(model=model, usage=usage, provider=provider)
        return _Result()

    monkeypatch.setattr("agent.usage_pricing.estimate_usage_cost", fake_estimate)
    agent = SimpleNamespace(session_estimated_cost_usd=0.0, model="m", provider="p", base_url=None,
                            session_api_calls=3)
    cost = scheduler._estimate_run_cost(agent, {"input_tokens": 100, "output_tokens": 5})
    assert cost == 0.5
    assert seen["model"] == "m" and seen["provider"] == "p"
    assert seen["usage"].request_count == 3


def test_cost_is_none_for_an_unpriced_route(monkeypatch):
    from cron import scheduler

    class _Result:
        amount_usd = None
        status = "unknown"

    monkeypatch.setattr("agent.usage_pricing.estimate_usage_cost",
                        lambda *a, **k: _Result(), raising=False)
    agent = SimpleNamespace(session_estimated_cost_usd=0.0, model="m")
    assert scheduler._estimate_run_cost(agent, {"input_tokens": 10}) is None


def test_cost_never_raises_when_pricing_blows_up(monkeypatch):
    from cron import scheduler

    def boom(*a, **k):
        raise RuntimeError("pricing provider down")

    monkeypatch.setattr("agent.usage_pricing.estimate_usage_cost", boom, raising=False)
    agent = SimpleNamespace(session_estimated_cost_usd=0.0, model="m")
    assert scheduler._estimate_run_cost(agent, {"input_tokens": 10}) is None


# ── token collection ───────────────────────────────────────────────────

def test_tokens_come_from_the_result_first():
    from cron.scheduler import _collect_run_tokens

    agent = SimpleNamespace(session_input_tokens=999, session_output_tokens=999)
    tokens = _collect_run_tokens(agent, {"input_tokens": 7, "output_tokens": 3})
    assert tokens["input_tokens"] == 7 and tokens["output_tokens"] == 3


def test_tokens_fall_back_to_the_agents_counters():
    from cron.scheduler import _collect_run_tokens

    agent = SimpleNamespace(session_input_tokens=42, session_output_tokens=8,
                            session_cache_read_tokens=10, session_reasoning_tokens=2)
    tokens = _collect_run_tokens(agent, {})
    assert tokens["input_tokens"] == 42
    assert tokens["output_tokens"] == 8
    assert tokens["cache_read_tokens"] == 10
    assert tokens["reasoning_tokens"] == 2


# ── transport: the stats ride RUN_JOB_FLAGS ────────────────────────────

def test_run_metadata_is_a_transported_job_flag():
    from gateway.session_cron import RUN_JOB_FLAGS

    # A plain return value would be lost when the fire ran in another process; the
    # booking caller reads these keys back off its own job dict.
    assert "_run_metadata" in RUN_JOB_FLAGS


# ── persistence ────────────────────────────────────────────────────────

def test_mark_job_run_stores_stats_and_caps_history(hermes_home):
    from cron.jobs import create_job, get_job, mark_job_run

    job = create_job(prompt="x", schedule="every 5m", name="stats")
    for i in range(25):
        mark_job_run(job["id"], success=True,
                     run_metadata={"duration_seconds": float(i), "tokens": {"total_tokens": i}})

    stored = get_job(job["id"])
    assert stored["last_run_metadata"]["duration_seconds"] == 24.0
    history = stored["run_history"]
    assert len(history) == 20                       # last 20 runs retained
    assert history[-1]["duration_seconds"] == 24.0
    assert history[-1]["success"] is True
    assert history[0]["duration_seconds"] == 5.0    # oldest five dropped
    assert "_run_metadata" not in stored            # transient run-side flag never persists


def test_mark_job_run_without_stats_leaves_history_alone(hermes_home):
    from cron.jobs import create_job, get_job, mark_job_run

    job = create_job(prompt="x", schedule="every 5m", name="nostats")
    mark_job_run(job["id"], success=True, run_metadata={"duration_seconds": 1.0, "tokens": {}})
    mark_job_run(job["id"], success=True)  # e.g. a script-only path that produced no stats
    stored = get_job(job["id"])
    assert stored["last_run_metadata"]["duration_seconds"] == 1.0
    assert len(stored["run_history"]) == 1


# ── subagent tokens ────────────────────────────────────────────────────

def test_child_tokens_fold_into_the_parent_counters():
    from agent.subagents.results import _rollup_children_tokens

    parent = SimpleNamespace(session_prompt_tokens=100, session_completion_tokens=10,
                             session_total_tokens=110, session_input_tokens=80,
                             session_output_tokens=10, session_cache_read_tokens=20,
                             session_cache_write_tokens=0, session_reasoning_tokens=0)
    results = [
        {"tokens": {"input": 200, "output": 50}, "cache_read_tokens": 150,
         "cache_write_tokens": 10, "reasoning_tokens": 5},
        {"tokens": None},          # interrupted child: folds zero
        {"no_tokens": True},
    ]
    _rollup_children_tokens(results, parent)

    assert parent.session_prompt_tokens == 300            # 100 + 200
    assert parent.session_completion_tokens == 60         # 10 + 50
    assert parent.session_total_tokens == 360             # 110 + 200 + 50
    assert parent.session_input_tokens == 120             # 80 + (200 - 150 - 10)
    assert parent.session_output_tokens == 60
    assert parent.session_cache_read_tokens == 170        # 20 + 150
    assert parent.session_cache_write_tokens == 10
    assert parent.session_reasoning_tokens == 5


def test_child_token_rollup_never_raises_on_junk():
    from agent.subagents.results import _rollup_children_tokens

    parent = SimpleNamespace(session_prompt_tokens=0)
    _rollup_children_tokens([{"tokens": {"input": "not-a-number"}}, "junk", {}], parent)
    assert parent.session_prompt_tokens == 0


def test_finalize_child_results_rolls_tokens_at_the_chokepoint(monkeypatch):
    """The rollup must run where every delegate path converges, next to the cost rollup."""
    from agent.subagents import results as module

    calls = []
    monkeypatch.setattr(module, "_rollup_children_tokens",
                        lambda entries, parent: calls.append("tokens"))
    monkeypatch.setattr(module, "_rollup_children_cost",
                        lambda parent, total: calls.append("cost"))
    monkeypatch.setattr(module, "_notify_memory_manager", lambda *a, **k: None)
    monkeypatch.setattr(module, "_apply_summary_budget", lambda *a, **k: None)
    monkeypatch.setattr(module, "_fire_subagent_stop_hooks", lambda *a, **k: 0.0)

    module._finalize_child_results([], [], [], SimpleNamespace())
    assert calls == ["tokens", "cost"]
