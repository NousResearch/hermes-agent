"""Agent routing contracts the existing suite left unmeasured.

The existing test_agent_resolver.py pinned the happy paths: preferred-type
expansion, the general fallback, dedup, the cap, the config flags, and the
refusal. Every behavior here was MEASURED first with a probe against the real
module (scores and reasons quoted from the probe output), because the reading
of the source disagreed with itself in three places:

- ``TASK_TYPE_AGENT_MAP.get`` has DIFFERENT defaults in selection
  (``[AgentType.GENERAL]``) and scoring (``[]``): an unmapped task type — and
  ``TaskType.UNKNOWN`` is the dataclass default — still routes to a general
  agent, but earns no specialization bonus.
- The partial-skill reason fires only on a ratio STRICTLY above one half; an
  exact half (1 of 2) is silent while two of three is not.
- ``resolve_agent``'s explicit ``required_skills`` filters CANDIDATES but the
  score is computed from the task's own ``required_skills``.

Real AgentProfiles and Tasks, no subprocess, no sleeps.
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
    project=None,
    performance_history=None,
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
        performance_history=performance_history or {},
    )


def _task(
    task_type: TaskType = TaskType.FEATURE,
    *,
    skills=("coding",),
    estimated: int = 60,
) -> Task:
    return Task.create(
        project_id="project_1",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
        task_type=task_type,
        required_skills=list(skills),
        estimated_duration_minutes=estimated,
    )


def _resolver(config=None) -> AgentResolver:
    resolver = AgentResolver(config or AgentResolverConfig())
    resolver.workload_manager = WorkloadManager()  # isolate from the real home
    return resolver


def test_unknown_task_type_routes_to_general_without_a_specialization_bonus():
    """UNKNOWN is the Task default and is NOT in the map — selection falls back
    to GENERAL while scoring finds no preferred type, so a general agent is
    routable yet never earns the specialization bonus. MEASURED: best.agent_id
    == 'gen' and no 'Specialized for' reason appears."""
    resolver = _resolver()
    resolver.workload_manager.register_agent(_agent("gen", AgentType.GENERAL))

    best = resolver.resolve_agent(_task(TaskType.UNKNOWN))

    assert best is not None
    assert best.agent.agent_id == "gen"
    assert not any("Specialized for" in reason for reason in best.reasons)


def test_unknown_task_type_selects_general_even_with_the_fallback_off():
    """The SELECTION default itself must map an unmapped task type to GENERAL —
    the general fallback cannot be the only route, because prefer_specialized=
    False switches it off. A mutation that empties the default survives the
    companion test (the fallback masks it there) and dies here. MEASURED: with
    the fallback off an UNKNOWN task still resolves the general agent."""
    resolver = _resolver(AgentResolverConfig(prefer_specialized=False))
    resolver.workload_manager.register_agent(_agent("gen", AgentType.GENERAL))

    best = resolver.resolve_agent(_task(TaskType.UNKNOWN))

    assert best is not None
    assert best.agent.agent_id == "gen"


def test_general_fallback_filters_on_the_explicitly_requested_skills():
    """The fallback query passes the caller's required_skills through — a general
    agent without the requested skill is NOT salvaged, and a None filter means
    'no filter' rather than a crash. MEASURED: ['python'] -> refusal,
    ['coding'] and None -> the general agent."""
    resolver = _resolver()
    resolver.workload_manager.register_agent(
        _agent("gen", AgentType.GENERAL, skills=("coding",))
    )

    assert (
        resolver.resolve_agent(_task(TaskType.BUG), required_skills=["python"]) is None
    )
    best = resolver.resolve_agent(_task(TaskType.BUG), required_skills=["coding"])
    assert best is not None
    assert best.agent.agent_id == "gen"
    unfiltered = resolver.resolve_agent(_task(TaskType.BUG), required_skills=None)
    assert unfiltered is not None
    assert unfiltered.agent.agent_id == "gen"


def test_partial_skill_match_scores_proportionally_and_names_the_ratio():
    """The skill bonus is 25 * matched/required, and the named reason needs a
    ratio STRICTLY above one half: an exact half (1 of 2) is silent while two of
    three reports '2/3 skills matched'. MEASURED: full 85.0 vs 2-of-3 77.5 vs
    silent 1-of-2, deltas of 25 * ratio."""
    resolver = _resolver()
    full = _agent("full", AgentType.CODING, skills=("coding", "testing", "docs"))
    two_of_three = _agent("two", AgentType.CODING, skills=("coding", "testing"))
    one_of_two = _agent("half", AgentType.CODING, skills=("coding",))
    three_skills = ("coding", "testing", "docs")

    scored = {
        c.agent.agent_id: (c.score, c.reasons)
        for c in resolver._score_candidates(
            [full, two_of_three, one_of_two], _task(TaskType.BUG, skills=three_skills)
        )
    }

    assert "All required skills matched" in scored["full"][1]
    assert "2/3 skills matched" in scored["two"][1]
    assert not any("skills matched" in r for r in scored["half"][1])
    assert scored["full"][0] - scored["two"][0] == pytest.approx(25 / 3)
    assert scored["full"][0] - scored["half"][0] == pytest.approx(50 / 3)


def test_project_familiarity_adds_ten_points_and_names_the_reason():
    """An agent already on the task's project gets +10 and says so. MEASURED:
    105.0 with the reason vs 95.0 without."""
    resolver = _resolver()
    here = _agent("here", AgentType.CODING, project="project_1")
    there = _agent("there", AgentType.CODING, project="other_project")

    scored = {
        c.agent.agent_id: (c.score, c.reasons)
        for c in resolver._score_candidates([here, there], _task())
    }

    assert scored["here"][0] - scored["there"][0] == pytest.approx(10.0)
    assert "Already working on this project" in scored["here"][1]


def test_performance_history_pays_five_only_when_strictly_faster():
    """'Historically faster than estimated' is a STRICT '<': an average exactly
    equal to the estimate earns nothing. MEASURED: 75.0 (avg 30 < est 60) vs
    70.0 for avg 60, avg 90, and no history at all."""
    resolver = _resolver()
    fast = _agent(
        "fast",
        AgentType.CODING,
        performance_history={"feature": {"avg_duration_minutes": 30}},
    )
    equal = _agent(
        "equal",
        AgentType.CODING,
        performance_history={"feature": {"avg_duration_minutes": 60}},
    )
    slow = _agent(
        "slow",
        AgentType.CODING,
        performance_history={"feature": {"avg_duration_minutes": 90}},
    )
    no_history = _agent("nohist", AgentType.CODING)

    scored = {
        c.agent.agent_id: (c.score, c.reasons)
        for c in resolver._score_candidates(
            [fast, equal, slow, no_history],
            _task(TaskType.FEATURE, skills=(), estimated=60),
        )
    }

    assert scored["fast"][0] - scored["equal"][0] == pytest.approx(5.0)
    assert "Historically faster than estimated" in scored["fast"][1]
    for agent_id in ("equal", "slow", "nohist"):
        assert not any("faster than estimated" in r for r in scored[agent_id][1])


def test_get_agent_recommendations_caps_at_top_n_and_sorts_desc():
    """The recommendation surface returns the top-N slice, best first, and a
    top_n larger than the candidate count degrades to the whole list instead of
    erroring. MEASURED: top_n=2 -> 2 entries (66.0, 64.0); top_n=99 -> all 4."""
    resolver = _resolver()
    for i in range(4):
        resolver.workload_manager.register_agent(
            _agent(f"c{i}", AgentType.CODING, success_rate=0.5 + 0.1 * i)
        )
    task = _task(TaskType.FEATURE, skills=())

    top = resolver.get_agent_recommendations(task, top_n=2)
    assert [c.agent.agent_id for c in top] == ["c3", "c2"]
    assert [c.score for c in top] == sorted((c.score for c in top), reverse=True)
    assert all(c.reasons for c in top)
    assert len(resolver.get_agent_recommendations(task, top_n=99)) == 4


def test_score_never_goes_negative_for_an_awful_agent():
    """An overbooked, skill-less, zero-success, max-workload agent is floored at
    zero — a negative 'score' would sort below every other candidate for the
    wrong reason. MEASURED: capacity penalty 30 * (1 - 5/2) = -45, workload
    penalty 15, floored to 0."""
    resolver = _resolver()
    awful = _agent(
        "awful",
        AgentType.CODING,
        current_jobs=5,
        success_rate=0.0,
        workload_score=100.0,
        skills=(),
    )

    scored = resolver._score_candidates([awful], _task(TaskType.FEATURE, skills=()))

    assert len(scored) == 1
    assert scored[0].score == 0


def test_explicit_required_skills_filter_candidates_but_not_the_score():
    """MEASURED asymmetry, pinned deliberately: the caller's required_skills
    filter WHICH agents become candidates, but the score is computed from the
    task's own required_skills — so an explicitly-requested skill earns no skill
    points. Changing either half changes routing behavior, so this pins the
    contract instead of proposing a fix."""
    resolver = _resolver()
    python_agent = _agent("py", AgentType.CODING, skills=("python",))
    resolver.workload_manager.register_agent(python_agent)
    task = _task(TaskType.FEATURE, skills=("coding",))

    candidates = resolver._get_candidates(task, required_skills=["python"])
    assert [a.agent_id for a in candidates] == ["py"]

    scored = resolver._score_candidates(candidates, task)
    assert not any("skills matched" in reason for reason in scored[0].reasons)


def test_explain_selection_renders_load_and_success_rate():
    """The explanation is the operator-facing surface: it must show the agent
    identity, the score, every reason, the current load and the success rate.
    MEASURED: 'Current Load: 1/2' and 'Success Rate: 95%'."""
    resolver = _resolver()
    resolver.workload_manager.register_agent(
        _agent("coder", AgentType.CODING, current_jobs=1, success_rate=0.95)
    )

    best = resolver.resolve_agent(_task())
    assert best is not None  # narrows Optional for explain_selection
    explanation = resolver.explain_selection(best)

    assert "Selected Agent: coder (coding)" in explanation
    assert "Score:" in explanation
    assert "Reasons:" in explanation
    assert "Current Load: 1/2" in explanation
    assert "Success Rate: 95%" in explanation
