"""The job planner's pure decision layer — the dependency graph, the level
topological sort (with its circular break), and the small policy helpers that
decide approval, rollback, execution mode, and duration. These are exported
public API (build_dependency_graph / find_execution_order ship in
autoschedule.__all__), yet the coverage baseline put job_planner at 50%.
"""

from __future__ import annotations

from autoschedule.models import Task, TaskSource, TaskType
from autoschedule.scheduling.job_planner import (
    JobPlanner,
    build_dependency_graph,
    find_execution_order,
)


def _task(**ov) -> Task:
    kw = dict(
        project_id="p",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="m:1",
    )
    kw.update(ov)
    return Task.create(**kw)


# --- build_dependency_graph ------------------------------------------------------


def test_graph_maps_dependency_to_dependent():
    root = _task(title="root")
    leaf = _task(title="leaf", dependencies=[root.task_id])

    graph = build_dependency_graph([root, leaf])

    # dep -> [dependents]: root points AT its dependent.
    assert graph[root.task_id] == [leaf.task_id]
    assert graph[leaf.task_id] == []


def test_graph_ignores_dependencies_outside_the_set():
    task = _task(title="lonely", dependencies=["not-a-task-here"])

    graph = build_dependency_graph([task])

    assert graph[task.task_id] == []


def test_graph_is_empty_for_no_tasks():
    assert build_dependency_graph([]) == {}


# --- find_execution_order ----------------------------------------------------------


def test_levels_put_dependencies_before_dependents():
    root = _task(title="root")
    middle = _task(title="middle", dependencies=[root.task_id])
    leaf = _task(title="leaf", dependencies=[middle.task_id])

    levels = find_execution_order([root, middle, leaf])

    assert levels == [[root.task_id], [middle.task_id], [leaf.task_id]]


def test_independent_tasks_share_one_level():
    a = _task(title="a")
    b = _task(title="b")

    levels = find_execution_order([a, b])

    assert len(levels) == 1
    assert set(levels[0]) == {a.task_id, b.task_id}


def test_diamond_dependency_produces_three_levels():
    base = _task(title="base")
    left = _task(title="left", dependencies=[base.task_id])
    right = _task(title="right", dependencies=[base.task_id])
    join = _task(title="join", dependencies=[left.task_id, right.task_id])

    levels = find_execution_order([base, left, right, join])

    assert levels[0] == [base.task_id]
    assert set(levels[1]) == {left.task_id, right.task_id}
    assert levels[2] == [join.task_id]


def test_a_cycle_still_terminates_and_breaks():
    """A circular dependency cannot be topologically sorted; the break takes
    one node forward rather than looping forever."""
    a = _task(title="a")
    b = _task(title="b", dependencies=[a.task_id])
    # Make it a cycle: a depends on b, b depends on a.
    a.dependencies = [b.task_id]

    levels = find_execution_order([a, b])

    flat = [tid for level in levels for tid in level]
    assert sorted(flat) == sorted([a.task_id, b.task_id])
    assert len(levels) >= 1


def test_every_task_appears_exactly_once():
    tasks = [_task(title=f"t{i}") for i in range(5)]
    tasks[1].dependencies = [tasks[0].task_id]
    tasks[2].dependencies = [tasks[1].task_id]

    flat = [tid for level in find_execution_order(tasks) for tid in level]

    assert len(flat) == 5
    assert len(set(flat)) == 5


# --- the policy helpers --------------------------------------------------------------


def test_approval_required_for_the_sensitive_types():
    planner = JobPlanner()

    assert (
        planner._check_approval_required(_task(task_type=TaskType.DEPLOYMENT)) is True
    )
    assert planner._check_approval_required(_task(task_type=TaskType.SECURITY)) is True


def test_approval_required_for_high_risk_even_without_the_flag():
    planner = JobPlanner()

    assert planner._check_approval_required(_task(risk_level="high")) is True
    assert planner._check_approval_required(_task(risk_level="critical")) is True


def test_approval_required_in_a_production_project():
    planner = JobPlanner()

    assert (
        planner._check_approval_required(
            _task(task_type=TaskType.FEATURE), {"is_production": True}
        )
        is True
    )


def test_a_plain_feature_in_a_normal_project_needs_no_approval():
    planner = JobPlanner()

    assert planner._check_approval_required(_task(task_type=TaskType.FEATURE)) is False


def test_rollback_strategy_per_type():
    planner = JobPlanner()

    assert (
        planner._determine_rollback_strategy(_task(task_type=TaskType.FEATURE))
        == "git revert to previous commit"
    )
    assert (
        planner._determine_rollback_strategy(_task(task_type=TaskType.REFACTORING))
        == "git revert to previous commit"
    )
    assert (
        planner._determine_rollback_strategy(_task(task_type=TaskType.BUG))
        == "git revert to previous commit"
    )
    assert (
        planner._determine_rollback_strategy(_task(task_type=TaskType.DEPLOYMENT))
        == "rollback deployment to previous version"
    )


def test_rollback_strategy_is_none_for_the_reversible_types():
    planner = JobPlanner()

    assert (
        planner._determine_rollback_strategy(_task(task_type=TaskType.DOCUMENTATION))
        is None
    )
    assert (
        planner._determine_rollback_strategy(_task(task_type=TaskType.RESEARCH)) is None
    )


def test_execution_mode_is_hybrid_only_with_frontend_and_backend_steps():
    planner = JobPlanner()

    hybrid_steps = [
        {"type": "implement", "skills": ["frontend"]},
        {"type": "test", "skills": ["backend"]},
    ]
    frontend_only = [
        {"type": "implement", "skills": ["frontend"]},
        {"type": "test", "skills": ["frontend"]},
    ]

    assert planner._determine_execution_mode(_task(), hybrid_steps) == "hybrid"
    # REGRESSION PIN: two frontend-only steps used to count as "parallel" (one
    # counter, two +=1) and reported hybrid. Hybrid needs BOTH halves.
    assert planner._determine_execution_mode(_task(), frontend_only) == "sequential"


def test_execution_mode_sequential_for_pure_research_steps():
    planner = JobPlanner()

    steps = [{"type": "analyze", "skills": ["research"]}]

    assert (
        planner._determine_execution_mode(_task(task_type=TaskType.RESEARCH), steps)
        == "sequential"
    )


def test_duration_estimate_adds_the_twenty_percent_buffer():
    planner = JobPlanner()

    steps = [{"estimated_minutes": 50}, {"estimated_minutes": 25}]

    # 75 * 1.2 = 90
    assert planner._estimate_duration(_task(), steps) == 90


def test_duration_estimate_of_no_steps_is_zero():
    planner = JobPlanner()

    assert planner._estimate_duration(_task(), []) == 0


# --- acceptance criteria ------------------------------------------------------------


def test_acceptance_criteria_come_from_an_explicit_section():
    planner = JobPlanner()
    task = _task(
        description="Build the exporter.\n\nAcceptance criteria:\n- writes CSV\n- handles empty input"
    )

    criteria = planner._extract_acceptance_criteria(task)

    assert "writes CSV" in criteria
    assert "handles empty input" in criteria


def test_acceptance_criteria_come_from_must_should_sentences():
    planner = JobPlanner()
    task = _task(
        description="The exporter must write CSV. It should also log failures."
    )

    criteria = planner._extract_acceptance_criteria(task)

    assert any("must write CSV" in c for c in criteria)


def test_acceptance_criteria_fall_back_to_the_documented_defaults():
    planner = JobPlanner()
    task = _task(description="just do the thing")

    criteria = planner._extract_acceptance_criteria(task)

    assert len(criteria) >= 3
    assert any("Task '" in c for c in criteria)
    assert "All tests pass" in criteria
