"""Agent selection logic — who gets routed the task, and why.

The line-coverage baseline put this module at 38%. The interesting behavior is
all pure: preferred-type expansion from the task type, the general fallback
behind `prefer_specialized`, dedup, the `max_candidates` cap, the configuration
flags actually reaching the score, and the refusal when nobody matches. Real
AgentProfiles and Tasks, no subprocess.
"""

from __future__ import annotations

import pytest

from autoschedule.intelligence.agent_resolver import (
    AgentResolver,
    AgentResolverConfig,
)
from autoschedule.intelligence.workload_manager import WorkloadManager
from autoschedule.models import AgentProfile, AgentType, Task, TaskSource, TaskType


def _agent(
    agent_id: str,
    agent_type: AgentType,
    *,
    skills=("coding",),
    success_rate: float = 1.0,
    workload_score: float = 0.0,
    current_jobs: int = 0,
    max_jobs: int = 2,
    project: str = "",
) -> AgentProfile:
    return AgentProfile(
        agent_id=agent_id,
        name=agent_id,
        type=agent_type,
        available_skills=list(skills),
        max_concurrent_jobs=max_jobs,
        current_jobs=current_jobs,
        success_rate=success_rate,
        workload_score=workload_score,
        current_project=project,
        status="available",
    )


def _task(task_type: TaskType = TaskType.FEATURE, *, skills=("coding",)) -> Task:
    return Task.create(
        project_id="project_1",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
        task_type=task_type,
        required_skills=list(skills),
    )


def _resolver(monkeypatch, config=None) -> AgentResolver:
    resolver = AgentResolver(config or AgentResolverConfig())
    resolver.workload_manager = WorkloadManager()  # isolate from the real home
    return resolver


def test_no_agents_is_a_refusal_not_a_guess(monkeypatch):
    resolver = _resolver(monkeypatch)

    assert resolver.resolve_agent(_task()) is None


def test_preferred_type_for_feature_gets_the_specialist(monkeypatch):
    resolver = _resolver(monkeypatch)
    resolver.workload_manager.register_agent(_agent("coder", AgentType.CODING))
    general = _agent("general", AgentType.GENERAL)
    resolver.workload_manager.register_agent(general)

    best = resolver.resolve_agent(_task(TaskType.FEATURE))

    assert best is not None
    assert best.agent.agent_id == "coder"  # specialization bonus wins


def test_no_specialist_and_prefer_specialized_false_is_a_refusal(monkeypatch):
    """OFF means OFF: no silent general-agent salvage."""
    resolver = _resolver(monkeypatch, AgentResolverConfig(prefer_specialized=False))
    resolver.workload_manager.register_agent(_agent("general", AgentType.GENERAL))

    assert resolver.resolve_agent(_task(TaskType.BUG)) is None


def test_no_specialist_falls_back_to_general_by_default(monkeypatch):
    resolver = _resolver(monkeypatch)  # prefer_specialized=True
    resolver.workload_manager.register_agent(_agent("general", AgentType.GENERAL))

    best = resolver.resolve_agent(_task(TaskType.BUG))

    assert best is not None
    assert best.agent.agent_id == "general"


def test_skill_match_beats_availability(monkeypatch):
    resolver = _resolver(monkeypatch)
    resolver.workload_manager.register_agent(
        _agent("idle_no_skills", AgentType.CODING, skills=())
    )
    resolver.workload_manager.register_agent(
        _agent(
            "busy_matching",
            AgentType.CODING,
            current_jobs=1,
            max_jobs=2,
        )
    )

    best = resolver.resolve_agent(_task(skills=("coding",)))

    assert best is not None
    assert best.agent.agent_id == "busy_matching"
    assert any("skills matched" in reason for reason in best.reasons)


def test_dedup_across_preferred_types(monkeypatch):
    """One agent matched by two preferred types is ONE candidate."""
    resolver = _resolver(monkeypatch)
    resolver.workload_manager.register_agent(_agent("coding", AgentType.CODING))
    # CODING appears first in FEATURE and also in BUG's list.
    candidates = resolver._get_candidates(_task(TaskType.FEATURE, skills=()))

    ids = [a.agent_id for a in candidates]
    assert len(ids) == len(set(ids))


def test_max_candidates_is_honored(monkeypatch):
    resolver = _resolver(monkeypatch, AgentResolverConfig(max_candidates=2))
    for i in range(5):
        resolver.workload_manager.register_agent(_agent(f"coder_{i}", AgentType.CODING))

    candidates = resolver._get_candidates(_task(TaskType.FEATURE, skills=()))

    assert len(candidates) == 2


def test_consider_success_rate_reaches_the_score(monkeypatch):
    """A config flag nobody reads is a fail-open lie; prove this one is read."""
    resolver = _resolver(monkeypatch, AgentResolverConfig(consider_success_rate=False))
    high = _agent("high", AgentType.CODING, success_rate=1.0)
    low = _agent("low", AgentType.CODING, success_rate=0.1)
    resolver.workload_manager.register_agent(high)
    resolver.workload_manager.register_agent(low)

    scored = {
        c.agent.agent_id: c.score
        for c in resolver._score_candidates([high, low], _task(skills=()))
    }

    # With the flag off, success_rate is NOT a differentiator.
    assert scored["high"] == scored["low"]


def test_consider_workload_penalty_reaches_the_score(monkeypatch):
    resolver = _resolver(monkeypatch, AgentResolverConfig(consider_workload=False))
    clean = _agent("clean", AgentType.CODING, workload_score=90.0)
    busy = _agent("busy", AgentType.CODING, workload_score=0.0)
    resolver.workload_manager.register_agent(clean)
    resolver.workload_manager.register_agent(busy)

    scored = {
        c.agent.agent_id: c.score
        for c in resolver._score_candidates([clean, busy], _task(skills=()))
    }

    assert scored["clean"] == scored["busy"]


def test_explain_selection_renders_the_reasons(monkeypatch):
    resolver = _resolver(monkeypatch)
    agent = _agent("coder", AgentType.CODING)
    resolver.workload_manager.register_agent(agent)

    best = resolver.resolve_agent(_task())
    assert best is not None  # narrows Optional for explain_selection
    explanation = resolver.explain_selection(best)

    assert agent.agent_id in explanation
    assert "High availability" in explanation
