"""The two real `ty`-gate residues, closed with their own proofs.

Both were found by the repo's type checker in iteration 24 and deliberately
left for a focused pass. One of them (the similarity-threshold zero edge) was
not just a typing gap — it crashed at runtime.
"""

from __future__ import annotations

from autoschedule.discovery.task_normalization import (
    NormalizationConfig,
    TaskNormalizer,
)
from autoschedule.models import (
    Task,
    TaskSource,
    TaskType,
    VerificationType,
)
from autoschedule.scheduling.job_planner import JobPlanner


def _task(title: str, description: str, **kwargs) -> Task:
    return Task.create(
        project_id="p",
        title=title,
        description=description,
        source=TaskSource.TODO_COMMENT,
        source_reference="tests",
        **kwargs,
    )


def test_similarity_threshold_zero_does_not_crash_on_no_match():
    """The threshold=0 edge: the first task has NO candidate assigned.

    Before the fix, ``best_match`` stayed None while ``0 >= 0`` let the merge
    run against None — a runtime TypeError the type checker had flagged as
    ``None | Task`` reaching a ``Task`` parameter. (Threshold 0 also makes the
    LATER tasks merge into the first candidate — that is the documented
    semantics of the knob, not a bug; the no-candidate case is the guard's
    reason to exist.)
    """
    normalizer = TaskNormalizer(NormalizationConfig(similarity_threshold=0.0))
    tasks = [
        _task("alpha", "a completely different subject"),
        _task("beta", "another unrelated topic entirely"),
    ]

    unique, groups = normalizer.deduplicate_tasks(tasks)

    # No crash: the first task was appended, the rest accounted for as
    # duplicates (counts add up, nothing lost or invented).
    assert len(unique) == 1
    assert unique[0].title == "alpha"
    assert len(groups) == 1
    assert len(unique) + len(groups[0].duplicates) == len(tasks)


def test_distinct_tasks_stay_distinct_at_the_default_threshold():
    """Sanity for the above: at 0.85 genuinely different work is NOT merged."""
    normalizer = TaskNormalizer()
    tasks = [
        _task("alpha", "a completely different subject"),
        _task("beta", "another unrelated topic entirely"),
    ]

    unique, groups = normalizer.deduplicate_tasks(tasks)

    assert {t.title for t in unique} == {"alpha", "beta"}
    assert groups == []


def test_verification_plan_keeps_string_spellings_tolerantly():
    """The planner's plan carries canonical STRINGS for unmapped spellings.

    The return annotation now says so (the union), and the runtime keeps the
    tolerant spelling rather than dropping or guessing it.
    """
    planner = JobPlanner()
    task = _task(
        "verify me",
        "a task that asks for a check no VerificationType member maps",
        verification_requirements=["wombat_check"],
    )

    plan = planner._determine_verification_plan(task)

    # The unknown spelling survived as a canonical key (tolerant readers work).
    assert "wombat_check" in plan
    # A known requirement came through as the enum member.
    known = _task(
        "test me",
        "a task asking for tests",
        verification_requirements=["unit-tests"],
    )
    plan_known = planner._determine_verification_plan(known)
    assert VerificationType.UNIT_TESTS in plan_known
