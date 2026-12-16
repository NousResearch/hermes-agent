"""Dependency-graph helpers in TaskPrioritizer — blocking count, resolved deps,
transitive unlock value, and the critical-path family.

The baseline probe left 19 statements uncovered in this module. The uncovered
ranges map to three private helpers (_count_blocked_tasks,
_count_resolved_dependencies, calculate_dependency_unlock_value,
_get_transitive_dependents) plus the prioritize_tasks integration path that
calls them. These tests close the behavioural gaps; the remaining 4 uncovered
ranges are multi-line def signatures that co_lines counts but never fire.
"""

from __future__ import annotations

from autoschedule.intelligence.task_prioritizer import TaskPrioritizer
from autoschedule.models import Task, TaskSource, TaskStatus


def _task(**overrides) -> Task:
    """Create a task with auto-generated task_id. Do NOT pass task_id."""
    kwargs = dict(
        project_id="project_1",
        title="work",
        description="a task needing routing",
        source=TaskSource.MANUAL,
        source_reference="manual:1",
    )
    kwargs.update(overrides)
    return Task.create(**kwargs)


# --- _count_blocked_tasks -----------------------------------------------------


def test_count_blocked_tasks_returns_zero_for_edgeless_set():
    """No dependency edges means nothing blocks anything."""
    prioritizer = TaskPrioritizer()
    a = _task(title="a")
    b = _task(title="b")

    assert prioritizer._count_blocked_tasks(a, [a, b]) == 0
    assert prioritizer._count_blocked_tasks(b, [a, b]) == 0


def test_count_blocked_tasks_counts_direct_dependents():
    """A task that another depends on has blocking_count=1."""
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    leaf = _task(title="leaf", dependencies=[root.task_id])

    assert prioritizer._count_blocked_tasks(root, [root, leaf]) == 1
    assert prioritizer._count_blocked_tasks(leaf, [root, leaf]) == 0


def test_count_blocked_tasks_counts_multiple_direct_dependents():
    """A task can block several downstream tasks."""
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    leaf1 = _task(title="leaf1", dependencies=[root.task_id])
    leaf2 = _task(title="leaf2", dependencies=[root.task_id])
    unrelated = _task(title="unrelated")

    assert prioritizer._count_blocked_tasks(root, [root, leaf1, leaf2, unrelated]) == 2
    assert prioritizer._count_blocked_tasks(leaf1, [root, leaf1, leaf2, unrelated]) == 0


# --- _count_resolved_dependencies --------------------------------------------


def test_count_resolved_dependencies_zero_when_none_completed():
    """No completed deps -> 0."""
    prioritizer = TaskPrioritizer()
    a = _task(title="a")
    b = _task(title="b", status=TaskStatus.PENDING)
    task = _task(dependencies=[a.task_id, b.task_id])

    assert prioritizer._count_resolved_dependencies(task, [a, b]) == 0


def test_count_resolved_dependencies_counts_only_completed():
    """Only COMPLETED dependencies count as resolved."""
    prioritizer = TaskPrioritizer()
    a = _task(title="a", status=TaskStatus.COMPLETED)
    b = _task(title="b", status=TaskStatus.RUNNING)
    c = _task(title="c", status=TaskStatus.PENDING)
    task = _task(dependencies=[a.task_id, b.task_id, c.task_id])

    assert prioritizer._count_resolved_dependencies(task, [a, b, c]) == 1


def test_count_resolved_dependencies_all_completed():
    """All deps completed -> full count."""
    prioritizer = TaskPrioritizer()
    a = _task(title="a", status=TaskStatus.COMPLETED)
    b = _task(title="b", status=TaskStatus.COMPLETED)
    task = _task(dependencies=[a.task_id, b.task_id])

    assert prioritizer._count_resolved_dependencies(task, [a, b]) == 2


# --- calculate_dependency_unlock_value / _get_transitive_dependents ----------


def test_calculate_dependency_unlock_value_single_direct_dependent():
    """One direct dependent -> 5 points."""
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    leaf = _task(title="leaf", dependencies=[root.task_id])

    value = prioritizer.calculate_dependency_unlock_value(root, [root, leaf])
    assert value == 5.0


def test_calculate_dependency_unlock_value_multiple_direct_dependents():
    """Each direct dependent adds 5 points."""
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    leaf1 = _task(title="leaf1", dependencies=[root.task_id])
    leaf2 = _task(title="leaf2", dependencies=[root.task_id])

    value = prioritizer.calculate_dependency_unlock_value(root, [root, leaf1, leaf2])
    assert value == 10.0


def test_calculate_dependency_unlock_value_transitive_chain():
    """Transitive dependents are included (root -> middle -> leaf)."""
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    middle = _task(title="middle", dependencies=[root.task_id])
    leaf = _task(title="leaf", dependencies=[middle.task_id])

    # root has transitive dependents: middle, leaf = 2 * 5 = 10
    value = prioritizer.calculate_dependency_unlock_value(root, [root, middle, leaf])
    assert value == 10.0

    # middle has one transitive dependent: leaf = 5
    value = prioritizer.calculate_dependency_unlock_value(middle, [root, middle, leaf])
    assert value == 5.0

    # leaf has none
    value = prioritizer.calculate_dependency_unlock_value(leaf, [root, middle, leaf])
    assert value == 0.0


def test_get_transitive_dependents_returns_task_ids():
    """The helper returns the set of transitive dependent task_ids."""
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    middle = _task(title="middle", dependencies=[root.task_id])
    leaf = _task(title="leaf", dependencies=[middle.task_id])
    unrelated = _task(title="unrelated")

    deps = prioritizer._get_transitive_dependents(root.task_id, [root, middle, leaf, unrelated])
    assert deps == {middle.task_id, leaf.task_id}

    deps = prioritizer._get_transitive_dependents(middle.task_id, [root, middle, leaf, unrelated])
    assert deps == {leaf.task_id}


# --- prioritize_tasks integration ---------------------------------------------


def test_prioritize_tasks_propagates_blocking_count_to_scoring():
    """prioritize_tasks calls _count_blocked_tasks and feeds it to calculate_priority.

    A task that unblocks others should score higher than an identical task that
    doesn't, purely via the injected blocking_count context.
    """
    prioritizer = TaskPrioritizer()
    root = _task(title="root", impact=5, urgency=5)
    leaf = _task(title="leaf", dependencies=[root.task_id], impact=5, urgency=5)

    ordered = prioritizer.prioritize_tasks([leaf, root], {})  # input: leaf first

    # root blocks leaf -> gets +5 unlock value -> should rank first
    assert ordered[0] is root
    assert ordered[0].priority_score > ordered[1].priority_score
    assert "Unblocks 1 downstream tasks" in ordered[0].priority_reasons


def test_prioritize_tasks_propagates_resolved_dependencies():
    """prioritize_tasks injects dependencies_resolved when all deps are COMPLETED."""
    prioritizer = TaskPrioritizer()
    a = _task(title="a", status=TaskStatus.COMPLETED)
    b = _task(title="b", status=TaskStatus.COMPLETED)
    task = _task(title="task", dependencies=[a.task_id, b.task_id])

    ordered = prioritizer.prioritize_tasks([task, a, b], {})

    # task gets full dependency unlock value (15.0)
    assert any("All dependencies resolved" in r for r in ordered[0].priority_reasons)


def test_prioritize_tasks_partial_deps_no_unlock():
    """Partial resolution does NOT trigger the dependency unlock bonus."""
    prioritizer = TaskPrioritizer()
    a = _task(title="a", status=TaskStatus.COMPLETED)
    b = _task(title="b", status=TaskStatus.PENDING)
    task = _task(title="task", dependencies=[a.task_id, b.task_id])

    ordered = prioritizer.prioritize_tasks([task, a, b], {})

    # No "All dependencies resolved" reason
    assert not any("All dependencies resolved" in r for r in ordered[0].priority_reasons)


# --- critical path edge cases (supplementing existing tests) ------------------


def test_identify_critical_path_handles_diamond_graph():
    """Diamond dependency (root -> a,b -> leaf) has root as critical head."""
    prioritizer = TaskPrioritizer()
    root = _task(title="root")
    a = _task(title="a", dependencies=[root.task_id])
    b = _task(title="b", dependencies=[root.task_id])
    leaf = _task(title="leaf", dependencies=[a.task_id, b.task_id])

    path = prioritizer.identify_critical_path([root, a, b, leaf])
    # Longest chain is root->a->leaf or root->b->leaf (length 3); root is the head
    assert [t.title for t in path] == ["root"]


def test_identify_critical_path_multiple_roots_same_length():
    """Two independent chains of equal length -> both roots on critical path."""
    prioritizer = TaskPrioritizer()
    root1 = _task(title="root1")
    a1 = _task(title="a1", dependencies=[root1.task_id])
    root2 = _task(title="root2")
    a2 = _task(title="a2", dependencies=[root2.task_id])

    path = prioritizer.identify_critical_path([root1, a1, root2, a2])
    assert {t.title for t in path} == {"root1", "root2"}
