"""Recovery Engine - handles errors, retries, fallbacks, and escalation."""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Optional

from autoschedule.models import (
    ScheduledJob,
    JobStatus,
    FailureCategory,
    Task,
    AgentProfile,
    ModelProfile,
    HarnessProfile,
)

logger = logging.getLogger(__name__)


class RecoveryStrategy(str, Enum):
    """Recovery strategy."""

    RETRY_SAME = "retry_same"
    RETRY_DIFFERENT_MODEL = "retry_different_model"
    RETRY_DIFFERENT_HARNESS = "retry_different_harness"
    REASSIGN_AGENT = "reassign_agent"
    ADD_DEBUG_SKILL = "add_debug_skill"
    REGENERATE_PLAN = "regenerate_plan"
    SPLIT_TASK = "split_task"
    MARK_BLOCKED = "mark_blocked"
    ESCALATE_HUMAN = "escalate_human"


@dataclass
class RecoveryConfig:
    """Configuration for recovery."""

    max_retries: int = 3
    base_backoff_seconds: int = 60
    max_backoff_seconds: int = 3600
    circuit_breaker_threshold: int = 5
    circuit_breaker_timeout_seconds: int = 300
    enable_fallback_model: bool = True
    enable_fallback_harness: bool = True
    enable_fallback_agent: bool = True
    max_plan_regenerations: int = 2
    max_task_splits: int = 3


@dataclass
class FailureContext:
    """Context about a failure."""

    job: ScheduledJob
    error: str
    category: FailureCategory
    attempt: int
    timestamp: datetime
    execution_logs: list[str] = field(default_factory=list)


@dataclass
class RecoveryAction:
    """A recovery action to take."""

    strategy: RecoveryStrategy
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)
    should_retry: bool = True
    estimated_delay_seconds: int = 0


class RecoveryEngine:
    """Handles job recovery after failures."""

    def __init__(self, config: Optional[RecoveryConfig] = None):
        self.config = config or RecoveryConfig()
        self._circuit_breakers: dict[str, dict[str, Any]] = {}
        self._failure_history: dict[str, list[FailureContext]] = {}

    def analyze_failure(self, job: ScheduledJob, error: str) -> FailureContext:
        """Analyze a job failure and categorize it."""
        category = self._categorize_failure(error)
        attempt = job.retry_count

        context = FailureContext(
            job=job,
            error=error,
            category=category,
            attempt=attempt,
            timestamp=datetime.now(),
            execution_logs=job.logs.copy(),
        )

        # Track failure history
        if job.job_id not in self._failure_history:
            self._failure_history[job.job_id] = []
        self._failure_history[job.job_id].append(context)

        # Update circuit breaker
        self._update_circuit_breaker(job, category)

        logger.warning(
            f"Job {job.job_id} failed (attempt {attempt}): {category.value} - {error[:200]}"
        )
        return context

    def _categorize_failure(self, error: str) -> FailureCategory:
        """Categorize failure from error message."""
        error_lower = error.lower()

        # Transient failures
        if any(
            kw in error_lower
            for kw in ["timeout", "timed out", "connection reset", "temporary"]
        ):
            return FailureCategory.TRANSIENT

        # Rate limiting
        if any(
            kw in error_lower
            for kw in ["rate limit", "429", "quota exceeded", "too many requests"]
        ):
            return FailureCategory.RATE_LIMIT

        # Model failures
        if any(
            kw in error_lower
            for kw in [
                "model",
                "inference",
                "generation",
                "token limit",
                "context length",
            ]
        ):
            return FailureCategory.MODEL_FAILURE

        # Provider failures
        if any(
            kw in error_lower
            for kw in ["provider", "api error", "service unavailable", "503", "502"]
        ):
            return FailureCategory.PROVIDER_FAILURE

        # Harness failures
        if any(
            kw in error_lower
            for kw in ["harness", "executor", "runtime", "container", "docker"]
        ):
            return FailureCategory.HARNESS_FAILURE

        # Agent failures
        if any(kw in error_lower for kw in ["agent", "delegate", "subagent", "worker"]):
            return FailureCategory.AGENT_FAILURE

        # Dependency failures — BEFORE skills: the skill branch below lists
        # "not found" and matches first, which made this branch's own
        # "module not found" unreachable (a missing module is a dependency
        # error, not a missing skill). The single string the reorder also moves
        # is "import error", which is equally a dependency problem and had no
        # test pinning its old routing.
        if any(
            kw in error_lower
            for kw in [
                "dependency",
                "import",
                "module not found",
                "package",
                # the exception NAME: it lowercases to one token with no space,
                # so it matches neither "module not found" nor any keyword
                # above — and "module" does not contain "model", so the MODEL
                # branch misses too. Real tracebacks carry this name.
                "modulenotfounderror",
            ]
        ):
            return FailureCategory.DEPENDENCY_FAILURE

        # Skill failures
        if any(
            kw in error_lower
            for kw in ["skill", "procedure", "not found", "import error"]
        ):
            return FailureCategory.SKILL_FAILURE

        # Test failures
        if any(
            kw in error_lower
            for kw in ["test failed", "assertion", "pytest", "jest", "cargo test"]
        ):
            return FailureCategory.TEST_FAILURE

        # Build failures
        if any(
            kw in error_lower
            for kw in ["build failed", "compilation", "compile error", "syntax error"]
        ):
            return FailureCategory.BUILD_FAILURE

        # Permission failures
        if any(
            kw in error_lower
            for kw in ["permission denied", "unauthorized", "forbidden", "403", "401"]
        ):
            return FailureCategory.PERMISSION_FAILURE

        # Cost limit
        if any(
            kw in error_lower for kw in ["cost", "budget", "quota", "limit exceeded"]
        ):
            return FailureCategory.COST_LIMIT

        return FailureCategory.UNKNOWN

    def _update_circuit_breaker(self, job: ScheduledJob, category: FailureCategory):
        """Update circuit breaker for failure category."""
        key = f"{job.project_id}:{category.value}"
        if key not in self._circuit_breakers:
            self._circuit_breakers[key] = {
                "count": 0,
                "last_failure": None,
                "open": False,
            }

        cb = self._circuit_breakers[key]
        cb["count"] += 1
        # Internal state, read back only as an elapsed interval by
        # is_circuit_open: monotonic at both ends.
        cb["last_failure"] = time.monotonic()

        if cb["count"] >= self.config.circuit_breaker_threshold:
            cb["open"] = True
            logger.warning(f"Circuit breaker opened for {key}")

    def is_circuit_open(self, project_id: str, category: FailureCategory) -> bool:
        """Check if circuit breaker is open."""
        key = f"{project_id}:{category.value}"
        cb = self._circuit_breakers.get(key)
        if not cb or not cb["open"]:
            return False

        # Check if timeout has passed
        if cb["last_failure"]:
            elapsed = time.monotonic() - cb["last_failure"]
            if elapsed > self.config.circuit_breaker_timeout_seconds:
                cb["open"] = False
                cb["count"] = 0
                return False

        return True

    def determine_recovery(self, context: FailureContext) -> RecoveryAction:
        """Determine the best recovery action for a failure."""
        job = context.job
        category = context.category
        attempt = context.attempt

        # Check circuit breaker
        if self.is_circuit_open(job.project_id, category):
            return RecoveryAction(
                strategy=RecoveryStrategy.ESCALATE_HUMAN,
                description=f"Circuit breaker open for {category.value}, escalating to human",
                should_retry=False,
            )

        # Max retries exceeded
        if attempt >= job.max_retries:
            return RecoveryAction(
                strategy=RecoveryStrategy.ESCALATE_HUMAN,
                description=f"Max retries ({job.max_retries}) exceeded",
                should_retry=False,
            )

        # Determine strategy based on category
        if category == FailureCategory.TRANSIENT:
            return self._recover_transient(context)
        elif category == FailureCategory.RATE_LIMIT:
            return self._recover_rate_limit(context)
        elif category == FailureCategory.MODEL_FAILURE:
            return self._recover_model_failure(context)
        elif category == FailureCategory.PROVIDER_FAILURE:
            return self._recover_provider_failure(context)
        elif category == FailureCategory.HARNESS_FAILURE:
            return self._recover_harness_failure(context)
        elif category == FailureCategory.AGENT_FAILURE:
            return self._recover_agent_failure(context)
        elif category == FailureCategory.SKILL_FAILURE:
            return self._recover_skill_failure(context)
        elif category == FailureCategory.TEST_FAILURE:
            return self._recover_test_failure(context)
        elif category == FailureCategory.BUILD_FAILURE:
            return self._recover_build_failure(context)
        elif category == FailureCategory.DEPENDENCY_FAILURE:
            return self._recover_dependency_failure(context)
        elif category == FailureCategory.PERMISSION_FAILURE:
            return self._recover_permission_failure(context)
        elif category == FailureCategory.COST_LIMIT:
            return self._recover_cost_limit(context)

        # Default: retry with backoff
        return RecoveryAction(
            strategy=RecoveryStrategy.RETRY_SAME,
            description="Retry with exponential backoff",
            estimated_delay_seconds=self._calculate_backoff(attempt),
        )

    def _recover_transient(self, context: FailureContext) -> RecoveryAction:
        return RecoveryAction(
            strategy=RecoveryStrategy.RETRY_SAME,
            description="Transient failure, retrying with backoff",
            estimated_delay_seconds=self._calculate_backoff(context.attempt),
        )

    def _recover_rate_limit(self, context: FailureContext) -> RecoveryAction:
        # Longer backoff for rate limits
        delay = max(self._calculate_backoff(context.attempt), 120)
        return RecoveryAction(
            strategy=RecoveryStrategy.RETRY_SAME,
            description="Rate limited, waiting before retry",
            estimated_delay_seconds=delay,
        )

    def _recover_model_failure(self, context: FailureContext) -> RecoveryAction:
        if self.config.enable_fallback_model and context.attempt < 2:
            return RecoveryAction(
                strategy=RecoveryStrategy.RETRY_DIFFERENT_MODEL,
                description="Model failure, trying fallback model",
                parameters={"fallback_model": True},
                estimated_delay_seconds=30,
            )
        return RecoveryAction(
            strategy=RecoveryStrategy.RETRY_SAME,
            description="Model failure, retrying",
            estimated_delay_seconds=self._calculate_backoff(context.attempt),
        )

    def _recover_provider_failure(self, context: FailureContext) -> RecoveryAction:
        if self.config.enable_fallback_model:
            return RecoveryAction(
                strategy=RecoveryStrategy.RETRY_DIFFERENT_MODEL,
                description="Provider failure, trying different provider",
                parameters={"fallback_provider": True},
                estimated_delay_seconds=30,
            )
        return RecoveryAction(
            strategy=RecoveryStrategy.RETRY_SAME,
            description="Provider failure, retrying",
            estimated_delay_seconds=self._calculate_backoff(context.attempt),
        )

    def _recover_harness_failure(self, context: FailureContext) -> RecoveryAction:
        if self.config.enable_fallback_harness and context.attempt < 2:
            return RecoveryAction(
                strategy=RecoveryStrategy.RETRY_DIFFERENT_HARNESS,
                description="Harness failure, trying fallback harness",
                parameters={"fallback_harness": True},
                estimated_delay_seconds=30,
            )
        return RecoveryAction(
            strategy=RecoveryStrategy.RETRY_SAME,
            description="Harness failure, retrying",
            estimated_delay_seconds=self._calculate_backoff(context.attempt),
        )

    def _recover_agent_failure(self, context: FailureContext) -> RecoveryAction:
        if self.config.enable_fallback_agent:
            return RecoveryAction(
                strategy=RecoveryStrategy.REASSIGN_AGENT,
                description="Agent failure, reassigning to different agent",
                parameters={"reassign_agent": True},
                estimated_delay_seconds=30,
            )
        return RecoveryAction(
            strategy=RecoveryStrategy.RETRY_SAME,
            description="Agent failure, retrying",
            estimated_delay_seconds=self._calculate_backoff(context.attempt),
        )

    def _recover_skill_failure(self, context: FailureContext) -> RecoveryAction:
        # Add debugging skill and retry
        if "debugging" not in context.job.plan.required_skills:
            return RecoveryAction(
                strategy=RecoveryStrategy.ADD_DEBUG_SKILL,
                description="Adding debugging skill and regenerating plan",
                parameters={"add_skill": "debugging"},
                estimated_delay_seconds=60,
            )
        return RecoveryAction(
            strategy=RecoveryStrategy.REGENERATE_PLAN,
            description="Skill failure, regenerating execution plan",
            estimated_delay_seconds=60,
        )

    def _recover_test_failure(self, context: FailureContext) -> RecoveryAction:
        if context.attempt < 2:
            return RecoveryAction(
                strategy=RecoveryStrategy.RETRY_SAME,
                description="Test failure, retrying with debug info",
                parameters={"debug_tests": True},
                estimated_delay_seconds=self._calculate_backoff(context.attempt),
            )
        elif context.job.plan.regeneration_count < self.config.max_plan_regenerations:
            return RecoveryAction(
                strategy=RecoveryStrategy.REGENERATE_PLAN,
                description="Repeated test failures, regenerating plan",
                estimated_delay_seconds=60,
            )
        return RecoveryAction(
            strategy=RecoveryStrategy.ESCALATE_HUMAN,
            description="Repeated test failures, escalating to human",
            should_retry=False,
        )

    def _recover_build_failure(self, context: FailureContext) -> RecoveryAction:
        if context.attempt < 2:
            return RecoveryAction(
                strategy=RecoveryStrategy.RETRY_SAME,
                description="Build failure, retrying with debug info",
                parameters={"debug_build": True},
                estimated_delay_seconds=self._calculate_backoff(context.attempt),
            )
        elif context.job.plan.regeneration_count < self.config.max_plan_regenerations:
            return RecoveryAction(
                strategy=RecoveryStrategy.REGENERATE_PLAN,
                description="Repeated build failures, regenerating plan",
                estimated_delay_seconds=60,
            )
        return RecoveryAction(
            strategy=RecoveryStrategy.ESCALATE_HUMAN,
            description="Repeated build failures, escalating to human",
            should_retry=False,
        )

    def _recover_dependency_failure(self, context: FailureContext) -> RecoveryAction:
        return RecoveryAction(
            strategy=RecoveryStrategy.REGENERATE_PLAN,
            description="Dependency failure, regenerating plan with updated dependencies",
            estimated_delay_seconds=60,
        )

    def _recover_permission_failure(self, context: FailureContext) -> RecoveryAction:
        return RecoveryAction(
            strategy=RecoveryStrategy.ESCALATE_HUMAN,
            description="Permission failure, requires human intervention",
            should_retry=False,
        )

    def _recover_cost_limit(self, context: FailureContext) -> RecoveryAction:
        return RecoveryAction(
            strategy=RecoveryStrategy.ESCALATE_HUMAN,
            description="Cost limit exceeded, requires budget approval",
            should_retry=False,
        )

    def _calculate_backoff(self, attempt: int) -> int:
        """Calculate exponential backoff delay."""
        delay = self.config.base_backoff_seconds * (2**attempt)
        return min(delay, self.config.max_backoff_seconds)

    def execute_recovery(self, context: FailureContext, action: RecoveryAction) -> bool:
        """Execute a recovery action."""
        job = context.job

        if not action.should_retry:
            job.status = JobStatus.FAILED
            job.error = action.description
            return False

        job.status = JobStatus.RETRYING
        job.retry_count += 1

        # Apply strategy-specific changes
        if action.strategy == RecoveryStrategy.RETRY_DIFFERENT_MODEL:
            job.model_id = action.parameters.get("fallback_model_id", "fallback")
        elif action.strategy == RecoveryStrategy.RETRY_DIFFERENT_HARNESS:
            job.harness_id = action.parameters.get("fallback_harness_id", "fallback")
        elif action.strategy == RecoveryStrategy.REASSIGN_AGENT:
            job.agent_id = None  # Will be reassigned
        elif action.strategy == RecoveryStrategy.ADD_DEBUG_SKILL:
            if "debugging" not in job.plan.required_skills:
                job.plan.required_skills.append("debugging")
        elif action.strategy == RecoveryStrategy.REGENERATE_PLAN:
            job.plan.regeneration_count = getattr(job.plan, "regeneration_count", 0) + 1
            # Would regenerate plan here
        elif action.strategy == RecoveryStrategy.SPLIT_TASK:
            # Would split task into subtasks
            pass

        logger.info(
            f"Executing recovery for job {job.job_id}: {action.strategy.value} - {action.description}"
        )
        return True

    def get_failure_history(self, job_id: str) -> list[FailureContext]:
        """Get failure history for a job."""
        return self._failure_history.get(job_id, [])

    def get_recovery_stats(self) -> dict[str, Any]:
        """Get recovery statistics."""
        total_failures = sum(
            len(failures) for failures in self._failure_history.values()
        )
        categories = {}
        for failures in self._failure_history.values():
            for f in failures:
                cat = f.category.value
                categories[cat] = categories.get(cat, 0) + 1

        return {
            "total_failures": total_failures,
            "jobs_with_failures": len(self._failure_history),
            "by_category": categories,
            "circuit_breakers_open": sum(
                1 for cb in self._circuit_breakers.values() if cb["open"]
            ),
        }

    def reset_circuit_breaker(self, project_id: str, category: FailureCategory) -> bool:
        """Manually reset a circuit breaker."""
        key = f"{project_id}:{category.value}"
        if key in self._circuit_breakers:
            self._circuit_breakers[key]["open"] = False
            self._circuit_breakers[key]["count"] = 0
            return True
        return False
