"""Task Prioritization Engine - scores tasks by priority, urgency, dependencies, and impact."""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional

from autoschedule.config.schema import PrioritizationConfig, load_autoschedule_config
from autoschedule.models import Task, TaskStatus, TaskType

logger = logging.getLogger(__name__)


@dataclass
class PrioritizationWeights:
    """Weights for priority scoring."""

    business_impact: float = 20.0
    urgency: float = 15.0
    deadline_pressure: float = 15.0
    dependency_unlock_value: float = 15.0
    project_priority: float = 10.0
    security_weight: float = 15.0
    blocker_weight: float = 10.0
    complexity_penalty: float = 5.0
    risk_penalty: float = 5.0
    resource_penalty: float = 5.0


class TaskPrioritizer:
    """Scores and prioritizes tasks."""

    def __init__(self, config: Optional[PrioritizationConfig] = None):
        self.config = config or PrioritizationConfig()
        self.weights = PrioritizationWeights(
            business_impact=20.0,
            urgency=15.0,
            deadline_pressure=15.0,
            dependency_unlock_value=15.0,
            project_priority=10.0,
            security_weight=self.config.security_weight,
            blocker_weight=self.config.blocker_weight,
            complexity_penalty=self.config.complexity_penalty,
            risk_penalty=self.config.risk_penalty,
            resource_penalty=self.config.resource_penalty,
        )

    def calculate_priority(
        self, task: Task, context: dict[str, Any]
    ) -> tuple[float, list[str]]:
        """Calculate priority score for a task with explanation."""
        reasons = []
        score = 0.0

        # Base score from task attributes
        score += task.impact * 2.0  # 0-20
        if task.impact >= 8:
            reasons.append(f"High impact ({task.impact}/10)")

        score += task.urgency * 1.5  # 0-15
        if task.urgency >= 8:
            reasons.append(f"High urgency ({task.urgency}/10)")

        # Security weight
        if self.config.security and task.task_type == TaskType.SECURITY:
            score += self.weights.security_weight
            reasons.append("Security task")

        if self.config.security and "security" in task.required_capabilities:
            score += self.weights.security_weight * 0.5
            reasons.append("Security-related capability required")

        # Blocker weight
        if self.config.blockers and task.status == TaskStatus.BLOCKED:
            score += self.weights.blocker_weight
            reasons.append("Task is blocked")

        # Check if task blocks others
        blocking_count = context.get("blocking_count", 0)
        if blocking_count > 0:
            unlock_score = min(blocking_count * 5, self.weights.dependency_unlock_value)
            score += unlock_score
            reasons.append(f"Unblocks {blocking_count} downstream tasks")

        # Dependency unlock value
        if self.config.dependencies:
            deps_resolved = context.get("dependencies_resolved", 0)
            total_deps = len(task.dependencies)
            if total_deps > 0 and deps_resolved == total_deps:
                score += self.weights.dependency_unlock_value
                reasons.append("All dependencies resolved")

        # Project priority
        if self.config.project_priority:
            project_priority = context.get("project_priority", 5)
            score += (project_priority / 10.0) * self.weights.project_priority
            if project_priority >= 8:
                reasons.append(f"High priority project ({project_priority}/10)")

        # Deadline pressure
        deadline = context.get("deadline")
        if deadline and self.config.deadlines:
            # Compare in HOURS, not truncated days: (delta).days floors toward
            # zero, so a deadline 12 hours out reads 0 days and used to fall
            # into the OVERDUE branch — wrong label AND the doubled pressure
            # meant for something already past. The tier labels below are in
            # hours, so the comparison must be too.
            delta = deadline - datetime.now()
            hours_until = delta.total_seconds() / 3600.0
            if delta.total_seconds() <= 0:
                score += self.weights.deadline_pressure * 2
                reasons.append("OVERDUE deadline")
            elif hours_until <= 24:
                score += self.weights.deadline_pressure * 1.5
                reasons.append("Deadline within 24 hours")
            elif hours_until <= 72:
                score += self.weights.deadline_pressure
                reasons.append("Deadline within 3 days")
            elif hours_until <= 168:
                score += self.weights.deadline_pressure * 0.5
                reasons.append("Deadline within a week")

        # Complexity penalty
        score -= (task.complexity / 10.0) * self.weights.complexity_penalty
        if task.complexity >= 8:
            reasons.append(f"High complexity ({task.complexity}/10) - penalty applied")

        # Risk penalty
        risk_levels = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        risk_score = risk_levels.get(task.risk_level.lower(), 1)
        score -= risk_score * self.weights.risk_penalty
        if risk_score >= 2:
            reasons.append(f"{task.risk_level} risk - penalty applied")

        # Resource penalty
        resource_availability = context.get("resource_availability", 1.0)
        if resource_availability < 0.5:
            score -= self.weights.resource_penalty * (1.0 - resource_availability)
            reasons.append("Limited resource availability")

        # Approval requirement penalty
        if task.requires_approval:
            score -= 10.0
            reasons.append("Requires approval")

        # Status-based adjustments
        status_bonus = {
            TaskStatus.DISCOVERED: 0,
            TaskStatus.PENDING: 2,
            TaskStatus.PLANNED: 5,
            TaskStatus.QUEUED: 8,
            TaskStatus.SCHEDULED: 10,
            TaskStatus.RUNNING: 15,
            TaskStatus.VERIFYING: 12,
            TaskStatus.COMPLETED: 0,
            TaskStatus.FAILED: 5,
            TaskStatus.BLOCKED: 3,
            TaskStatus.CANCELLED: 0,
            TaskStatus.PAUSED: 1,
            TaskStatus.REQUIRES_APPROVAL: 0,
            TaskStatus.RETRYING: 5,
        }
        score += status_bonus.get(task.status, 0)

        # Estimated duration bonus (shorter tasks get slight boost for throughput)
        if task.estimated_duration_minutes <= 30:
            score += 3
            reasons.append("Quick win (< 30 min)")
        elif task.estimated_duration_minutes <= 60:
            score += 1

        # Clamp score to 0-100
        score = max(0.0, min(100.0, score))

        task.priority_score = score
        task.priority_reasons = reasons
        task.updated_at = datetime.now()

        return score, reasons

    def prioritize_tasks(
        self, tasks: list[Task], context: dict[str, Any]
    ) -> list[Task]:
        """Prioritize a list of tasks."""
        # Calculate priority for each task
        for task in tasks:
            task_context = context.copy()
            task_context.update(
                {
                    "blocking_count": self._count_blocked_tasks(task, tasks),
                    "dependencies_resolved": self._count_resolved_dependencies(
                        task, tasks
                    ),
                }
            )
            self.calculate_priority(task, task_context)

        # Sort by priority score (descending)
        tasks.sort(key=lambda t: t.priority_score, reverse=True)

        # Assign priority ranks
        for i, task in enumerate(tasks):
            task.priority = min(10, max(1, 10 - i // max(1, len(tasks) // 10)))

        return tasks

    def _count_blocked_tasks(self, task: Task, all_tasks: list[Task]) -> int:
        """Count how many tasks depend on this task."""
        count = 0
        for other in all_tasks:
            if task.task_id in other.dependencies:
                count += 1
        return count

    def _count_resolved_dependencies(self, task: Task, all_tasks: list[Task]) -> int:
        """Count how many of this task's dependencies are completed."""
        completed_ids = {
            t.task_id for t in all_tasks if t.status == TaskStatus.COMPLETED
        }
        return sum(1 for dep in task.dependencies if dep in completed_ids)

    def get_priority_explanation(self, task: Task) -> str:
        """Get human-readable priority explanation."""
        lines = [
            f"Task priority: {task.priority_score:.1f}/100",
            "Reasons:",
        ]
        for reason in task.priority_reasons:
            lines.append(f"  - {reason}")
        return "\n".join(lines)

    def identify_critical_path(self, tasks: list[Task]) -> list[Task]:
        """Identify tasks on the critical path (longest dependency chain)."""
        # Build adjacency list
        graph = {t.task_id: [] for t in tasks}
        for task in tasks:
            for dep in task.dependencies:
                if dep in graph:
                    graph[dep].append(task.task_id)

        # Find longest path from each node
        memo = {}

        def longest_path(node_id: str) -> int:
            if node_id in memo:
                return memo[node_id]
            if not graph[node_id]:
                memo[node_id] = 1
                return 1
            max_len = 1 + max(longest_path(child) for child in graph[node_id])
            memo[node_id] = max_len
            return max_len

        for task in tasks:
            longest_path(task.task_id)

        # Critical path tasks are those with longest paths
        max_path_len = max(memo.values()) if memo else 0
        critical = [t for t in tasks if memo.get(t.task_id, 0) == max_path_len]

        return critical

    def calculate_dependency_unlock_value(
        self, task: Task, all_tasks: list[Task]
    ) -> float:
        """Calculate the value of unblocking this task."""
        # Count transitive dependents
        dependents = self._get_transitive_dependents(task.task_id, all_tasks)
        return len(dependents) * 5.0  # 5 points per dependent

    def _get_transitive_dependents(
        self, task_id: str, all_tasks: list[Task]
    ) -> set[str]:
        """Get all tasks that transitively depend on the given task."""
        dependents = set()

        def find_dependents(tid: str):
            for task in all_tasks:
                if tid in task.dependencies and task.task_id not in dependents:
                    dependents.add(task.task_id)
                    find_dependents(task.task_id)

        find_dependents(task_id)
        return dependents
