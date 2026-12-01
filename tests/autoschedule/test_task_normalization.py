"""Task normalization — clamping, stable identity, dedup, and the reconcile
that keeps a task's progress across discovery cycles. The line-coverage
baseline put this module at 49%; the interesting behavior (including the
`similarity_threshold=0` None-guard that the live crash proved necessary) is
all pure logic.
"""

from __future__ import annotations

from autoschedule.discovery.task_normalization import (
    NormalizationConfig,
    TaskNormalizer,
)
from autoschedule.models import Task, TaskSource, TaskStatus


def _task(**overrides) -> Task:
    kwargs = dict(
        project_id="project_1",
        title="Implement feature X",
        description="Add feature X to the system",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
    )
    kwargs.update(overrides)
    return Task.create(**kwargs)


def test_priority_fields_clamp_into_the_valid_range():
    normalizer = TaskNormalizer()
    low = _task(priority=0, impact=-5, urgency=99, complexity=0)
    high = _task(priority=99, impact=0, urgency=-1, complexity=100)

    normalizer.normalize_tasks([low, high])

    # The clamp is [1, 10]: 99 -> 10, but 0 -> 1 (not 0, not 10).
    assert (low.priority, low.impact) == (1, 1)
    assert (low.urgency, low.complexity) == (10, 1)
    assert (high.priority, high.complexity) == (10, 10)
    assert (high.impact, high.urgency) == (1, 1)


def test_long_description_is_truncated():
    normalizer = TaskNormalizer(NormalizationConfig(max_description_length=10))
    task = _task(description="a much longer description than the limit")

    normalizer.normalize_tasks([task])

    assert len(task.description) <= 10 + len("...")
    assert task.description.endswith("...")


def test_stable_id_is_generated_and_deterministic():
    normalizer = TaskNormalizer()
    a = _task()
    b = _task()

    normalizer.normalize_tasks([a, b])

    assert a.stable_id and b.stable_id
    assert a.stable_id == b.stable_id  # same content identity


def test_stable_id_separates_projects():
    normalizer = TaskNormalizer()
    p1 = _task(project_id="project_1")
    p2 = _task(project_id="project_2")

    normalizer.normalize_tasks([p1, p2])

    assert p1.stable_id != p2.stable_id


def test_exact_stable_id_dedup_collapses_to_one():
    normalizer = TaskNormalizer()
    task = _task()

    unique, groups = normalizer.deduplicate_tasks([task, _task()])

    assert len(unique) == 1
    assert len(groups) == 1
    assert groups[0].similarity_scores[groups[0].duplicates[0].task_id] == 1.0


def test_merge_records_all_origins():
    normalizer = TaskNormalizer()
    primary = _task(title="Implement feature X")
    duplicate = _task(
        title="Implement feature X",
        description="other wording",
        required_skills=["testing"],
        required_capabilities=["shell"],
    )

    unique, _ = normalizer.deduplicate_tasks([primary, duplicate])

    # The merged primary carries the duplicate's contributions, not just its own.
    assert "testing" in unique[0].required_skills
    assert "shell" in unique[0].required_capabilities


def test_planning_file_source_wins_primary_selection():
    """Score +10 for planning files: the operator's own file outranks a TODO."""
    normalizer = TaskNormalizer()
    todo = _task(source=TaskSource.MANUAL)
    planning = _task(source=TaskSource.PLANNING_FILE)

    unique, _ = normalizer.deduplicate_tasks([todo, planning])

    assert unique[0].source == TaskSource.PLANNING_FILE


def test_semantic_dedup_merges_identical_title_different_reference():
    normalizer = TaskNormalizer()
    a = _task(title="Fix login bug", source_reference="a.py:1")
    b = _task(title="Fix login bug", source_reference="b.py:2")

    unique, groups = normalizer.deduplicate_tasks([a, b])

    assert len(unique) == 1
    assert groups[-1].duplicates


def test_semantic_dedup_can_be_disabled():
    """OFF means OFF: near-identical tasks stay separate when the operator says so."""
    normalizer = TaskNormalizer(NormalizationConfig(enable_semantic_dedup=False))
    a = _task(title="Fix login bug", source_reference="a.py:1")
    b = _task(title="Fix login bug", source_reference="b.py:2")

    unique, groups = normalizer.deduplicate_tasks([a, b])

    assert len(unique) == 2
    assert groups == []


def test_similarity_threshold_zero_does_not_crash_on_the_first_task():
    """The live crash the None-guard fixes: with threshold 0 the score guard
    passes (0.0 >= 0.0) while best_match was never assigned on the first
    candidate (unique still empty). No crash, and nothing merges."""
    normalizer = TaskNormalizer(NormalizationConfig(similarity_threshold=0.0))

    unique, groups = normalizer.deduplicate_tasks([_task()])

    assert len(unique) == 1
    assert groups == []


def test_similarity_threshold_zero_merges_low_scoring_pairs_by_design():
    """Threshold 0 means 'merge everything', the operator's explicit choice —
    documented here so nobody mistakes it for the crash it once guarded."""
    normalizer = TaskNormalizer(NormalizationConfig(similarity_threshold=0.0))
    a = _task(title="Fix login bug")
    b = _task(title="Write documentation", source_reference="b.md:1")

    unique, _ = normalizer.deduplicate_tasks([a, b])

    assert len(unique) == 1


def test_reconcile_preserves_the_higher_priority():
    normalizer = TaskNormalizer()
    existing = _task(priority=9)
    discovered = _task(priority=2)

    reconciled = normalizer.reconcile_task_status([existing], [discovered])

    assert reconciled[0].priority == 9


def test_reconcile_keeps_a_task_that_progressed():
    """A completed task must not regress to discovered on the next scan."""
    normalizer = TaskNormalizer()
    existing = _task(status=TaskStatus.COMPLETED)
    discovered = _task(status=TaskStatus.DISCOVERED)

    reconciled = normalizer.reconcile_task_status([existing], [discovered])

    assert reconciled[0].status == TaskStatus.COMPLETED


def test_reconcile_carries_existing_metadata():
    normalizer = TaskNormalizer()
    existing = _task()
    existing.metadata["sources"] = ["todo", "planning"]
    discovered = _task()

    reconciled = normalizer.reconcile_task_status([existing], [discovered])

    assert "sources" in reconciled[0].metadata


def test_identical_text_scores_maximum_similarity():
    normalizer = TaskNormalizer()
    a = _task(title="Fix login bug", description="The login form breaks")
    b = _task(title="Fix login bug", description="The login form breaks")

    assert normalizer._compute_similarity(a, b) == 1.0


def test_unrelated_text_scores_low_similarity():
    normalizer = TaskNormalizer()
    a = _task(title="Fix login bug", description="Authentication fails")
    b = _task(title="Update readme", description="Typos in the intro")

    score = normalizer._compute_similarity(a, b)

    assert score < normalizer.config.similarity_threshold
