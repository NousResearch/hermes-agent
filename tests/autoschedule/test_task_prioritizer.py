"""Task prioritization — the scoring that decides which discovered work runs
first, and the critical path through a dependency chain. The baseline put
this module at 58%; the weights are all documented defaults, so every tier and
every penalty can be asserted exactly, and the config switches proven off.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from autoschedule.config.schema import PrioritizationConfig
from autoschedule.intelligence.task_prioritizer import (
    PrioritizationWeights,
    TaskPrioritizer,
)
from autoschedule.models import Task, TaskSource, TaskStatus, TaskType


def _task(**overrides) -> Task:
    kwargs = dict(
        project_id="project_1",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
    )
    kwargs.update(overrides)
    return Task.create(**kwargs)


def _prioritizer(**overrides) -> TaskPrioritizer:
    return TaskPrioritizer(PrioritizationConfig(**overrides))


def _score(prioritizer, task, **context) -> float:
    return prioritizer.calculate_priority(task, context)[0]


# --- the base weights ---------------------------------------------------------


def test_the_full_base_breakdown_is_the_documented_formula():
    """The complete default score, every term accounted for — this is the
    anchor every other delta test is measured against."""
    prioritizer = TaskPrioritizer()

    score = _score(prioritizer, _task())

    # impact 5*2.0 + urgency 5*1.5 + project_priority (5/10)*10.0
    #   - complexity (5/10)*5.0 - risk medium 1*5.0 + duration 60min +1.0
    assert score == pytest.approx(10.0 + 7.5 + 5.0 - 2.5 - 5.0 + 1.0)
    assert score == pytest.approx(16.0)


def test_impact_and_urgency_are_the_documented_base():
    prioritizer = TaskPrioritizer()

    score = _score(prioritizer, _task(impact=10, urgency=10))

    # 36.0 of base terms minus the default complexity penalty (2.5).
    assert score == pytest.approx(36.0 - 2.5)


def test_zero_attributes_do_not_score_negatively():
    prioritizer = TaskPrioritizer()

    score = _score(
        prioritizer, _task(impact=0, urgency=0, estimated_duration_minutes=60)
    )

    assert score == 0.0  # clamped floor


def test_score_is_clamped_to_0_100():
    prioritizer = TaskPrioritizer()

    high = _score(
        prioritizer,
        _task(
            impact=10,
            urgency=10,
            task_type=TaskType.SECURITY,
            status=TaskStatus.SCHEDULED,
            estimated_duration_minutes=10,
            dependencies=[],
        ),
        blocking_count=99,
        deadline=datetime.now() - timedelta(days=1),
        project_priority=10,
    )
    assert high == 100.0


# --- config switches (the negative controls) ------------------------------------


def test_security_weight_is_switchable():
    on = _score(_prioritizer(security=True), _task(task_type=TaskType.SECURITY))
    off = _score(_prioritizer(security=False), _task(task_type=TaskType.SECURITY))

    # The weight comes from PrioritizationConfig (25.0), NOT the
    # PrioritizationWeights class default (15.0) — measured, not assumed.
    assert on - off == pytest.approx(25.0)


def test_security_capability_addition():
    on = _score(_prioritizer(security=True), _task(required_capabilities=["security"]))
    off = _score(
        _prioritizer(security=False), _task(required_capabilities=["security"])
    )

    # Half of the CONFIG weight (25.0 * 0.5) for a capability requirement.
    assert on - off == pytest.approx(12.5)


def test_blocker_weight_is_switchable():
    on = _score(_prioritizer(blockers=True), _task(status=TaskStatus.BLOCKED))
    off = _score(_prioritizer(blockers=False), _task(status=TaskStatus.BLOCKED))

    assert on - off == pytest.approx(20.0)  # config default (20.0), measured


def test_deadline_tiers_are_the_documented_multipliers():
    """The tiers are HOURS-based (the working tree fix): a past deadline is the
    only ×2 case; everything under 24h out is ×1.5, under 72h is ×1, under 168h
    is ×0.5, beyond that nothing. Each step down is the 15.0 weight in half."""
    prioritizer = _prioritizer(deadlines=True)
    now = datetime.now()

    overdue = _score(prioritizer, _task(), deadline=now - timedelta(days=1))
    within_day = _score(prioritizer, _task(), deadline=now + timedelta(hours=12))
    within_three = _score(prioritizer, _task(), deadline=now + timedelta(hours=48))
    within_week = _score(prioritizer, _task(), deadline=now + timedelta(hours=120))
    beyond = _score(prioritizer, _task(), deadline=now + timedelta(days=30))

    # The 15.0 deadline weight at ×2 / ×1.5 / ×1 / ×0.5 / nothing.
    assert overdue - within_day == pytest.approx(7.5)
    assert within_day - within_three == pytest.approx(7.5)
    assert within_three - within_week == pytest.approx(7.5)
    assert within_week - beyond == pytest.approx(7.5)


def test_a_future_deadline_is_not_labelled_overdue():
    """REGRESSION PIN for the truncation defect: (delta).days floors toward
    zero, so a deadline 12 hours out read 0 days and got BOTH the OVERDUE
    label and the doubled pressure meant for something already past."""
    prioritizer = _prioritizer(deadlines=True)
    task = _task()

    prioritizer.calculate_priority(
        task, {"deadline": datetime.now() + timedelta(hours=12)}
    )

    assert "Deadline within 24 hours" in task.priority_reasons
    assert "OVERDUE deadline" not in task.priority_reasons


def test_an_actually_overdue_deadline_keeps_the_doubled_pressure():
    prioritizer = _prioritizer(deadlines=True)
    task = _task()

    prioritizer.calculate_priority(
        task, {"deadline": datetime.now() - timedelta(hours=1)}
    )

    assert "OVERDUE deadline" in task.priority_reasons


def test_deadline_switch_off_removes_the_pressure():
    prioritizer = _prioritizer(deadlines=True)
    now = datetime.now()
    on = _score(prioritizer, _task(), deadline=now - timedelta(hours=1))
    off = _score(
        _prioritizer(deadlines=False), _task(), deadline=now - timedelta(hours=1)
    )

    # Off leaves the quiet base score (16.0), not a stripped one; on adds ×2.
    assert on - off == pytest.approx(30.0)
    assert off == pytest.approx(16.0)


# --- the penalties --------------------------------------------------------------


def test_complexity_penalty_is_scaled():
    high = _score(_prioritizer(), _task(complexity=10))
    low = _score(_prioritizer(), _task(complexity=0))

    assert low - high == pytest.approx(5.0)  # (10/10) * 5.0


def test_risk_ladder_is_scaled():
    zero = _score(_prioritizer(), _task(risk_level="low"))
    medium = _score(_prioritizer(), _task(risk_level="medium"))
    high = _score(_prioritizer(), _task(risk_level="high"))
    critical = _score(_prioritizer(), _task(risk_level="critical"))

    # 0/1/2/3 steps of the 5.0 risk penalty.
    assert zero - medium == pytest.approx(5.0)
    assert medium - high == pytest.approx(5.0)
    assert high - critical == pytest.approx(5.0)


def test_unknown_risk_level_falls_to_medium():
    """The default step is 1 — not an assumption of safety, not a crash."""
    stated = _score(_prioritizer(), _task(risk_level="medium"))
    unknown = _score(_prioritizer(), _task(risk_level="whatever"))

    assert stated == unknown


def test_resource_penalty_below_half():
    scarce = _score(_prioritizer(), _task(), resource_availability=0.25)
    plenty = _score(_prioritizer(), _task(), resource_availability=1.0)

    # 5.0 * (1 - 0.25)
    assert plenty - scarce == pytest.approx(3.75)


def test_approval_requirement_costs_a_flat_ten():
    plain = _score(_prioritizer(), _task())
    gate = _score(_prioritizer(), _task(requires_approval=True))

    assert plain - gate == pytest.approx(10.0)


# --- the status and duration bonuses ---------------------------------------------


def test_status_bonus_ladder():
    discovered = _score(_prioritizer(), _task(status=TaskStatus.DISCOVERED))
    pending = _score(_prioritizer(), _task(status=TaskStatus.PENDING))
    scheduled = _score(_prioritizer(), _task(status=TaskStatus.SCHEDULED))
    running = _score(_prioritizer(), _task(status=TaskStatus.RUNNING))

    assert pending - discovered == pytest.approx(2.0)
    assert scheduled - pending == pytest.approx(8.0)
    assert running - scheduled == pytest.approx(5.0)


def test_quick_win_bonuses():
    speedy = _score(_prioritizer(), _task(estimated_duration_minutes=15))
    medium = _score(_prioritizer(), _task(estimated_duration_minutes=45))
    long = _score(_prioritizer(), _task(estimated_duration_minutes=120))

    assert speedy - medium == pytest.approx(2.0)  # +3 vs +1
    assert medium - long == pytest.approx(1.0)


# --- explain, order, critical path ------------------------------------------------


def test_priority_explanation_carries_the_reasons():
    prioritizer = TaskPrioritizer()
    task = _task(impact=9, urgency=9, complexity=9, risk_level="high")

    _score, reasons = prioritizer.calculate_priority(task, {})
    explanation = prioritizer.get_priority_explanation(task)

    assert _score > 0 and reasons

    assert "High impact" in explanation
    assert "High urgency" in explanation
    assert "complexity" in explanation.lower()
    assert "risk" in explanation.lower()


def test_prioritize_tasks_orders_by_score_not_input_order():
    prioritizer = TaskPrioritizer()
    low = _task(impact=1, urgency=1)
    high = _task(impact=10, urgency=10)

    ordered = prioritizer.prioritize_tasks([low, high], {})

    assert ordered[0] is high
    assert ordered[0].priority_score > ordered[-1].priority_score


def test_blocking_count_unlocks_up_to_the_cap():
    prioritizer = TaskPrioritizer()
    few = _score(prioritizer, _task(), blocking_count=1)
    many = _score(prioritizer, _task(), blocking_count=99)

    assert few - _score(prioritizer, _task()) == pytest.approx(5.0)
    # min(99 * 5, 15) = the cap
    assert many - _score(prioritizer, _task()) == pytest.approx(15.0)


def test_all_dependencies_resolved_unlocks():
    prioritizer = TaskPrioritizer()
    task = _task(dependencies=["a", "b"])

    resolved = _score(prioritizer, task, dependencies_resolved=2)
    partial = _score(prioritizer, task, dependencies_resolved=1)

    assert resolved - partial == pytest.approx(15.0)


def test_critical_path_is_the_longest_chain():
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    middle = _task(title="middle", dependencies=[root.task_id])
    leaf = _task(title="leaf", dependencies=[middle.task_id])
    unrelated = _task(title="unrelated")

    # dependencies reference task_id (see the model's '# task_ids' comment and
    # _count_blocked_tasks, which both key on task_id) — stable_id is a
    # DIFFERENT identity and left the graph edgeless in the first draft.
    path = prioritizer.identify_critical_path([root, middle, leaf, unrelated])

    # Only the head of the longest chain sits on the critical path; the
    # unrelated task is a path of length 1 and stays out.
    assert [t.title for t in path] == ["root"]


def test_an_edgeless_set_has_every_task_on_its_own_path():
    """The failure mode that is NOT a defect to hide: with no dependency edges
    every task is its own critical path of length 1 — and dependents expressed
    in the wrong identity (stable_id) silently produce exactly this."""
    prioritizer = TaskPrioritizer()
    a = _task(title="a", stable_id="s1")
    b = _task(title="b", stable_id="s2", dependencies=["s1"])

    path = prioritizer.identify_critical_path([a, b])

    assert {t.title for t in path} == {"a", "b"}
