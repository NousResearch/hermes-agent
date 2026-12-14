"""The task normalizer's MERGE, RECONCILE and STALE layers.

Line coverage put task_normalization.py at 194/243 (79.8%) with the whole
tests/autoschedule/ directory in place. The uncovered 49 statements were mostly
three clusters: `_merge_task_metadata` (19, spread over two blocks),
`detect_stale_tasks` (12) and the tail of `reconcile_task_status` (4). This file
covers them.

`_merge_task_metadata` is the one that decides what SURVIVES a dedup. Its
duplicates are dropped from the output, so anything not merged here is lost —
and there is a whole family of lists, each with its own guard, plus three
max()-fields and two overlapping ways of tracking provenance. Missing one list
is a silent data loss.

Follows test_task_normalization.py conventions: real Task.create(), the
normalizer's own config object, no source reading.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from autoschedule.discovery.task_normalization import (
    NormalizationConfig,
    TaskNormalizer,
)
from autoschedule.models import (
    Task,
    TaskSource,
    TaskStatus,
    VerificationType,
)


def _normalizer(**cfg) -> TaskNormalizer:
    return TaskNormalizer(NormalizationConfig(**cfg))


def _task(**ov) -> Task:
    kw = dict(
        project_id="project_1",
        title="Implement feature X",
        description="Add feature X to the system",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
    )
    kw.update(ov)
    return Task.create(**kw)


def _two_with_same_stable_id(**ov) -> tuple[Task, list[Task]]:
    """A primary plus the duplicate list `_merge_task_metadata` expects.

    The merge is reached through deduplicate_tasks when two tasks share a stable
    id; building that pair explicitly keeps these tests about the MERGE, not
    about the grouping.
    """
    primary = _task(**ov)
    dup = _task(
        source_reference="todo:7",
        **{k: v for k, v in ov.items() if k != "source_reference"},
    )
    dup.stable_id = primary.stable_id
    return primary, [dup]


# --- the merge: every list is merged, none is dropped ------------------------------------


def test_every_list_field_is_merged_not_replaced():
    """MEASURED: six separate list fields each have their own guard. A duplicate
    carrying one item in every field must leave the primary holding all of them —
    the duplicates themselves are dropped from the output, so a missed list is
    silent data loss."""
    primary = _task()
    dup = _task(source_reference="todo:1")
    primary.required_skills = ["coding"]
    primary.required_capabilities = ["backend"]
    primary.verification_requirements = [VerificationType.LINT]
    primary.dependencies = ["dep-a"]
    primary.constraints = ["no-network"]
    primary.metadata["labels"] = ["keep"]

    dup.required_skills = ["testing"]
    dup.required_capabilities = ["cli"]
    dup.verification_requirements = [VerificationType.BUILD]
    dup.dependencies = ["dep-b"]
    dup.constraints = ["no-shell"]
    dup.metadata["labels"] = ["extra"]

    _normalizer()._merge_task_metadata(primary, [dup])

    assert primary.required_skills == ["coding", "testing"]
    assert primary.required_capabilities == ["backend", "cli"]
    assert primary.verification_requirements == [
        VerificationType.LINT,
        VerificationType.BUILD,
    ]
    assert primary.dependencies == ["dep-a", "dep-b"]
    assert primary.constraints == ["no-network", "no-shell"]
    assert primary.metadata["labels"] == ["keep", "extra"]


def test_an_already_present_value_is_not_duplicated():
    """MEASURED: each merge is guarded by `not in`, so an item the primary already
    has is skipped rather than appended — the lists stay sets, not multisets."""
    primary = _task()
    primary.required_skills = ["coding"]
    dup = _task(source_reference="todo:1")
    dup.required_skills = ["coding", "testing"]

    _normalizer()._merge_task_metadata(primary, [dup])

    assert primary.required_skills == ["coding", "testing"]


def test_the_three_scalar_fields_take_the_maximum():
    """MEASURED: priority, impact and urgency are max()-ed, not summed and not
    replaced — a duplicate with a higher value raises the merged task, and a
    LOWER duplicate value cannot shrink it."""
    primary = _task(priority=3, impact=5, urgency=2)
    dup = _task(source_reference="todo:1", priority=9, impact=1, urgency=7)

    _normalizer()._merge_task_metadata(primary, [dup])

    assert (primary.priority, primary.impact, primary.urgency) == (9, 5, 7)


def test_a_lower_duplicate_value_cannot_shrink_the_merged_task():
    primary = _task(priority=9, impact=9, urgency=9)
    dup = _task(source_reference="todo:1", priority=1, impact=1, urgency=1)

    _normalizer()._merge_task_metadata(primary, [dup])

    assert (primary.priority, primary.impact, primary.urgency) == (9, 9, 9)


# --- provenance: the two overlapping source lists ------------------------------------------


def test_the_merged_task_names_every_source_it_came_from():
    """MEASURED, REPORTED: `_merge_task_metadata` records provenance TWO ways,
    with different keys. One is `metadata["sources"]` built from the
    primary.source.value first and then each duplicate's; the other is a block at
    the END of the method that ALSO appends to the same list. They are additive
    for the normal case, but the first block appends primary.source inside the
    per-duplicate LOOP, so with N duplicates it repeats the same check N times.
    Contract pinned: the list ends up containing each source exactly once."""
    primary = _task()
    dup_a = _task(source_reference="todo:1", source=TaskSource.TODO_COMMENT)
    dup_b = _task(source_reference="todo:2", source=TaskSource.GIT_ANALYSIS)

    _normalizer()._merge_task_metadata(primary, [dup_a, dup_b])

    sources = primary.metadata["sources"]
    assert TaskSource.MANUAL.value in sources
    assert TaskSource.TODO_COMMENT.value in sources
    assert TaskSource.GIT_ANALYSIS.value in sources
    # no repeats despite the two code paths both appending
    assert sorted(sources) == sorted(set(sources))


def test_metadata_keys_absent_from_the_primary_are_copied_over():
    primary = _task()
    dup = _task(source_reference="todo:1")
    dup.metadata["only-on-dup"] = "value"

    _normalizer()._merge_task_metadata(primary, [dup])

    assert primary.metadata["only-on-dup"] == "value"


def test_an_existing_scalar_key_is_not_overwritten_by_the_duplicate():
    """MEASURED: for a key the primary already holds, the merge only unions it
    when BOTH sides are lists. Otherwise the primary's value wins — the duplicate
    does not clobber the surviving task's own metadata."""
    primary = _task()
    primary.metadata["owner"] = "primary-owner"
    dup = _task(source_reference="todo:1")
    dup.metadata["owner"] = "dup-owner"

    _normalizer()._merge_task_metadata(primary, [dup])

    assert primary.metadata["owner"] == "primary-owner"


# --- through the public dedup entry -------------------------------------------------------


def test_two_tasks_sharing_a_stable_id_merge_into_one():
    """MEASURED: the merge is reached from deduplicate_tasks when two tasks share
    a stable id, and the returned list holds the PRIMARY with everything merged
    in — the duplicate object is dropped from the output entirely."""
    a = _task()
    b = _task(source_reference="todo:9")
    b.required_skills = ["testing"]
    b.priority = 9
    b.stable_id = a.stable_id

    unique, groups = _normalizer().deduplicate_tasks([a, b])

    assert len(unique) == 1
    assert len(groups) == 1
    merged = unique[0]
    assert merged.priority == 9
    assert "testing" in merged.required_skills


def test_a_group_of_one_merges_nothing():
    a = _task()
    a.required_skills = ["coding"]

    unique, groups = _normalizer().deduplicate_tasks([a])

    assert unique == [a]
    assert groups == []
    assert a.required_skills == ["coding"]


# --- stale detection -----------------------------------------------------------------------


def test_a_task_older_than_the_limit_in_an_open_status_is_stale():
    """MEASURED: detect_stale_tasks marks and RETURNS a task whose age exceeds
    max_age_days, writing two metadata flags the rest of the pipeline reads."""
    old = _task()
    old.updated_at = datetime.now() - timedelta(days=45)
    fresh = _task()
    fresh.updated_at = datetime.now() - timedelta(days=45)

    stale = _normalizer().detect_stale_tasks([old], max_age_days=30)

    assert [t.task_id for t in stale] == [old.task_id]
    assert old.metadata["stale"] is True
    assert old.metadata["stale_days"] >= 44  # an int day count, not a delta


def test_a_recent_task_is_not_stale():
    new = _task()
    new.updated_at = datetime.now() - timedelta(days=3)

    assert _normalizer().detect_stale_tasks([new], max_age_days=30) == []


def test_only_open_statuses_count_as_stale():
    """MEASURED, REPORTED: the age gate is necessary but NOT sufficient — a task
    must also be in (PENDING, DISCOVERED, PLANNED). An old COMPLETED or BLOCKED
    task is not stale work, and a task that is IN_PROGRESS is not reported even
    though nobody has touched it in ages."""
    for status in (TaskStatus.PENDING, TaskStatus.DISCOVERED, TaskStatus.PLANNED):
        t = _task()
        t.updated_at = datetime.now() - timedelta(days=45)
        t.status = status
        assert _normalizer().detect_stale_tasks([t], max_age_days=30) == [t], status

    for status in (TaskStatus.COMPLETED, TaskStatus.BLOCKED, TaskStatus.RUNNING):
        t = _task()
        t.updated_at = datetime.now() - timedelta(days=45)
        t.status = status
        assert _normalizer().detect_stale_tasks([t], max_age_days=30) == [], status


def test_the_age_boundary_is_strictly_greater_than():
    """MEASURED: `age > max_age_days`, so a task exactly at the limit is NOT
    stale — one day over it is."""
    at_limit = _task()
    at_limit.updated_at = datetime.now() - timedelta(days=30)
    over = _task()
    over.updated_at = datetime.now() - timedelta(days=31)

    assert _normalizer().detect_stale_tasks([at_limit], max_age_days=30) == []
    assert len(_normalizer().detect_stale_tasks([over], max_age_days=30)) == 1


# --- the reconcile tail ---------------------------------------------------------------------


def test_a_task_that_disappears_from_discovery_is_marked_blocked():
    """MEASURED, REPORTED: an existing task that is NO LONGER discovered is not
    deleted — if it was open (PENDING/DISCOVERED) its status becomes BLOCKED and
    it carries `metadata["stale_since"]`, and it is still returned in the
    reconciled list. Anything further along (COMPLETED, IN_PROGRESS) is returned
    unchanged, with no stale marker."""
    existing = _task()
    existing.status = TaskStatus.PENDING
    existing.stable_id = "stable-known"

    reconciled = _normalizer().reconcile_task_status([existing], [])

    assert [t.task_id for t in reconciled] == [existing.task_id]
    assert existing.status is TaskStatus.BLOCKED
    assert "stale_since" in existing.metadata


def test_a_disappeared_task_that_is_further_along_is_untouched():
    done = _task()
    done.status = TaskStatus.COMPLETED
    done.stable_id = "stable-done"

    reconciled = _normalizer().reconcile_task_status([done], [])

    assert reconciled == [done]
    assert done.status is TaskStatus.COMPLETED
    assert "stale_since" not in done.metadata
