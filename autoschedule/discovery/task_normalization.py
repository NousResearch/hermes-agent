"""Task Normalization and Deduplication - unifies tasks from multiple sources."""

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

from autoschedule.models import Task, TaskSource, TaskStatus, TaskType

logger = logging.getLogger(__name__)


@dataclass
class NormalizationConfig:
    """Configuration for task normalization."""

    similarity_threshold: float = 0.85
    enable_semantic_dedup: bool = True
    max_description_length: int = 5000
    track_history: bool = True


@dataclass
class DuplicateGroup:
    """A group of duplicate tasks."""

    primary: Task
    duplicates: list[Task]
    similarity_scores: dict[str, float]


class TaskNormalizer:
    """Normalizes and deduplicates tasks from multiple sources."""

    def __init__(self, config: Optional[NormalizationConfig] = None):
        self.config = config or NormalizationConfig()
        self._task_index: dict[str, Task] = {}  # stable_id -> Task
        self._source_index: dict[str, list[Task]] = {}  # source_reference -> Tasks

    def normalize_tasks(self, tasks: list[Task]) -> list[Task]:
        """Normalize a list of tasks."""
        normalized = []

        for task in tasks:
            # Normalize fields
            normalized_task = self._normalize_task(task)
            normalized.append(normalized_task)

        return normalized

    def _normalize_task(self, task: Task) -> Task:
        """Normalize a single task."""
        # Trim description
        if len(task.description) > self.config.max_description_length:
            task.description = (
                task.description[: self.config.max_description_length] + "..."
            )

        # Ensure title is reasonable
        if len(task.title) > 200:
            task.title = task.title[:200] + "..."

        # Normalize priority to 1-10 range
        task.priority = max(1, min(10, task.priority))
        task.impact = max(1, min(10, task.impact))
        task.urgency = max(1, min(10, task.urgency))
        task.complexity = max(1, min(10, task.complexity))

        # Generate stable identifier if not present
        if not hasattr(task, "stable_id") or not task.stable_id:
            task.stable_id = self._generate_stable_id(task)

        # Update timestamp
        task.updated_at = datetime.now()

        return task

    def _generate_stable_id(self, task: Task) -> str:
        """Generate a stable identifier for a task based on content."""
        # Use source reference and title for stability
        content = f"{task.source_reference}|{task.title}|{task.project_id}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def deduplicate_tasks(
        self, tasks: list[Task]
    ) -> tuple[list[Task], list[DuplicateGroup]]:
        """Deduplicate tasks using stable IDs and semantic similarity."""
        # First pass: exact stable ID matching
        by_stable_id: dict[str, list[Task]] = {}
        for task in tasks:
            stable_id = getattr(task, "stable_id", None) or self._generate_stable_id(
                task
            )
            task.stable_id = stable_id
            if stable_id not in by_stable_id:
                by_stable_id[stable_id] = []
            by_stable_id[stable_id].append(task)

        unique_tasks = []
        duplicate_groups = []

        for stable_id, group in by_stable_id.items():
            if len(group) == 1:
                unique_tasks.append(group[0])
            else:
                # Keep the most complete task (most metadata, earliest source)
                primary = self._select_primary_task(group)
                duplicates = [t for t in group if t != primary]
                duplicate_groups.append(
                    DuplicateGroup(
                        primary=primary,
                        duplicates=duplicates,
                        similarity_scores={d.task_id: 1.0 for d in duplicates},
                    )
                )
                # Merge metadata from duplicates
                self._merge_task_metadata(primary, duplicates)
                unique_tasks.append(primary)

        # Second pass: semantic similarity for remaining tasks
        if self.config.enable_semantic_dedup:
            unique_tasks, semantic_groups = self._semantic_deduplicate(unique_tasks)
            duplicate_groups.extend(semantic_groups)

        logger.info(
            f"Deduplicated {len(tasks)} tasks to {len(unique_tasks)} unique tasks "
            f"({len(duplicate_groups)} duplicate groups)"
        )
        return unique_tasks, duplicate_groups

    def _select_primary_task(self, tasks: list[Task]) -> Task:
        """Select the primary task from a group of duplicates."""

        # Score tasks by completeness
        def score_task(task: Task) -> int:
            score = 0
            score += len(task.description) > 100  # Has good description
            score += len(task.required_skills) > 0  # Has skills
            score += len(task.verification_requirements) > 0  # Has verification
            score += task.estimated_duration_minutes > 0  # Has estimate
            score += task.priority > 0  # Has priority
            # Prefer planning file source over TODO comments
            if task.source == TaskSource.PLANNING_FILE:
                score += 10
            elif task.source == TaskSource.GIT_ANALYSIS:
                score += 5
            elif task.source == TaskSource.DIAGNOSTICS:
                score += 3
            return score

        return max(tasks, key=score_task)

    def _merge_task_metadata(self, primary: Task, duplicates: list[Task]):
        """Merge metadata from duplicate tasks into primary."""
        for dup in duplicates:
            # Merge skills
            for skill in dup.required_skills:
                if skill not in primary.required_skills:
                    primary.required_skills.append(skill)

            # Merge capabilities
            for cap in dup.required_capabilities:
                if cap not in primary.required_capabilities:
                    primary.required_capabilities.append(cap)

            # Merge verification requirements
            for vr in dup.verification_requirements:
                if vr not in primary.verification_requirements:
                    primary.verification_requirements.append(vr)

            # Merge dependencies
            for dep in dup.dependencies:
                if dep not in primary.dependencies:
                    primary.dependencies.append(dep)

            # Merge constraints
            for const in dup.constraints:
                if const not in primary.constraints:
                    primary.constraints.append(const)

            # Take highest priority
            primary.priority = max(primary.priority, dup.priority)
            primary.impact = max(primary.impact, dup.impact)
            primary.urgency = max(primary.urgency, dup.urgency)

            # Record every origin a merged task came from: a deduplicated task must
            # name all its sources (its duplicates are dropped from the output).
            sources = primary.metadata.setdefault("sources", [])
            if primary.source.value not in sources:
                sources.append(primary.source.value)
            for dup in duplicates:
                if dup.source.value not in sources:
                    sources.append(dup.source.value)

            # Combine metadata
            for key, value in dup.metadata.items():
                if key not in primary.metadata:
                    primary.metadata[key] = value
                elif isinstance(value, list) and isinstance(
                    primary.metadata[key], list
                ):
                    # Merge lists
                    for item in value:
                        if item not in primary.metadata[key]:
                            primary.metadata[key].append(item)

            # Add source tracking
            if "sources" not in primary.metadata:
                primary.metadata["sources"] = [primary.source.value]
            if dup.source.value not in primary.metadata["sources"]:
                primary.metadata["sources"].append(dup.source.value)

    def _semantic_deduplicate(
        self, tasks: list[Task]
    ) -> tuple[list[Task], list[DuplicateGroup]]:
        """Deduplicate using semantic similarity of titles and descriptions."""
        unique = []
        duplicate_groups = []

        for task in tasks:
            is_duplicate = False
            best_match = None
            best_score = 0.0

            for existing in unique:
                score = self._compute_similarity(task, existing)
                if score > best_score:
                    best_score = score
                    best_match = existing

            if (
                best_score >= self.config.similarity_threshold
                and best_match is not None
            ):
                # The None check is real, not decoration: with
                # similarity_threshold=0 the score guard passes while no
                # candidate was ever assigned (best_match stays None), which
                # crashed the merge at runtime.
                is_duplicate = True
                # Merge into best_match
                self._merge_task_metadata(best_match, [task])
                duplicate_groups.append(
                    DuplicateGroup(
                        primary=best_match,
                        duplicates=[task],
                        similarity_scores={task.task_id: best_score},
                    )
                )

            if not is_duplicate:
                unique.append(task)

        return unique, duplicate_groups

    def _compute_similarity(self, task1: Task, task2: Task) -> float:
        """Compute similarity between two tasks."""
        # Title similarity
        title_sim = SequenceMatcher(
            None, task1.title.lower(), task2.title.lower()
        ).ratio()

        # Description similarity (truncated for performance)
        desc1 = task1.description[:500].lower()
        desc2 = task2.description[:500].lower()
        desc_sim = SequenceMatcher(None, desc1, desc2).ratio()

        # Source reference similarity (if same file/location)
        src_sim = 0.0
        if task1.source_reference == task2.source_reference:
            src_sim = 1.0

        # An exact content match (identical title AND description) is a duplicate
        # regardless of where each copy was found — unifying tasks across sources
        # is this normalizer's whole purpose. Weighting source_reference similarity
        # made such pairs score 0.8 (< 0.85 threshold), so a TODO comment and a
        # planning-file entry for the same work never merged.
        if title_sim == 1.0 and desc_sim == 1.0:
            return 1.0

        # Weighted combination
        return (title_sim * 0.5) + (desc_sim * 0.3) + (src_sim * 0.2)

    def reconcile_task_status(
        self, existing_tasks: list[Task], discovered_tasks: list[Task]
    ) -> list[Task]:
        """Reconcile status of existing tasks with newly discovered ones."""
        # Index existing tasks by stable_id
        existing_by_id = {
            getattr(t, "stable_id", None) or self._generate_stable_id(t): t
            for t in existing_tasks
        }

        reconciled = []

        for discovered in discovered_tasks:
            stable_id = getattr(
                discovered, "stable_id", None
            ) or self._generate_stable_id(discovered)
            discovered.stable_id = stable_id

            if stable_id in existing_by_id:
                existing = existing_by_id[stable_id]
                # Preserve existing status if it's further along
                if self._is_status_further_along(existing.status, discovered.status):
                    discovered.status = existing.status
                # Preserve existing priority if higher
                discovered.priority = max(discovered.priority, existing.priority)
                # Preserve metadata
                discovered.metadata.update(existing.metadata)
                reconciled.append(discovered)
            else:
                reconciled.append(discovered)

        # Add tasks that were in existing but not in discovered (potentially completed/removed)
        discovered_ids = {
            getattr(t, "stable_id", None) or self._generate_stable_id(t)
            for t in discovered_tasks
        }
        for stable_id, existing in existing_by_id.items():
            if stable_id not in discovered_ids:
                # Task no longer discovered - could be completed or stale
                if existing.status in (TaskStatus.PENDING, TaskStatus.DISCOVERED):
                    existing.status = TaskStatus.BLOCKED
                    existing.metadata["stale_since"] = datetime.now().isoformat()
                reconciled.append(existing)

        return reconciled

    def _is_status_further_along(
        self, status1: TaskStatus, status2: TaskStatus
    ) -> bool:
        """Check if status1 is further along than status2."""
        order = {
            TaskStatus.DISCOVERED: 0,
            TaskStatus.PENDING: 1,
            TaskStatus.PLANNED: 2,
            TaskStatus.QUEUED: 3,
            TaskStatus.SCHEDULED: 4,
            TaskStatus.RUNNING: 5,
            TaskStatus.VERIFYING: 6,
            TaskStatus.COMPLETED: 7,
            TaskStatus.FAILED: 8,
            TaskStatus.BLOCKED: 9,
            TaskStatus.CANCELLED: 10,
            TaskStatus.PAUSED: 11,
            TaskStatus.REQUIRES_APPROVAL: 12,
            TaskStatus.RETRYING: 13,
        }
        return order.get(status1, 0) > order.get(status2, 0)

    def detect_stale_tasks(
        self, tasks: list[Task], max_age_days: int = 30
    ) -> list[Task]:
        """Detect tasks that haven't been updated in a long time."""
        stale = []
        now = datetime.now()

        for task in tasks:
            age = (now - task.updated_at).days
            if age > max_age_days and task.status in (
                TaskStatus.PENDING,
                TaskStatus.DISCOVERED,
                TaskStatus.PLANNED,
            ):
                task.metadata["stale"] = True
                task.metadata["stale_days"] = age
                stale.append(task)

        return stale
