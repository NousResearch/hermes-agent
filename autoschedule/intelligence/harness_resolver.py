"""Harness Resolver - selects the appropriate execution harness for tasks."""

import asyncio
import logging
import os
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from autoschedule.config.schema import ExecutionConfig, load_autoschedule_config
from autoschedule.models import (
    Task,
    TaskType,
    verification_key,
)
# NOTE: this module defines its OWN HarnessProfile below. The models' HarnessProfile
# was imported unused and shadowed it, so the base-class annotations resolved to a
# different type than the subclasses' (5 invalid-override diagnostics). It is not
# imported any more — every HarnessProfile here is the resolver's own.

logger = logging.getLogger(__name__)

# Availability probes run short commands (``<tool> --version``, ``docker info``), but
# unbounded and on the event loop they would hang every concurrent resolution: a wedged
# Docker daemon blocks forever and a blocking probe starves the loop.
_PROBE_TIMEOUT_SECONDS = 10.0


async def _probe(command: list[str]) -> subprocess.CompletedProcess:
    """Run a short availability probe off the event loop, bounded and check-free."""
    return await asyncio.to_thread(
        subprocess.run,
        command,
        capture_output=True,
        timeout=_PROBE_TIMEOUT_SECONDS,
        check=False,
    )


@dataclass
class HarnessResolverConfig:
    """Configuration for harness resolution."""

    prefer_isolated: bool = True
    prefer_local: bool = True
    cost_optimization: bool = True


class ExecutionHarness(ABC):
    """Abstract base class for execution harnesses."""

    @property
    @abstractmethod
    def harness_id(self) -> str:
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    async def is_available(self) -> bool:
        pass

    @abstractmethod
    async def get_capabilities(self) -> "HarnessProfile":
        # Forward reference: the resolver's own HarnessProfile (defined below)
        # is the type this returns — the shadows-vs-import confusion is gone.
        pass

    @abstractmethod
    async def estimate_cost(self, task: "ScheduledTask") -> float:
        pass

    async def execute(
        self, task: "ScheduledTask", context: "ExecutionContext"
    ) -> "ExecutionResult":
        """Run the task. The base default REFUSES.

        A harness may never report success without actually running the work:
        the stub adapters used to return canned ``success=True`` results, so a
        job routed to an unimplemented harness would look executed. Adapters
        that cannot execute inherit (or raise) this instead.
        """
        raise NotImplementedError(
            f"{self.name} cannot execute tasks: no execution adapter implemented"
        )

    @abstractmethod
    async def cancel(self, job_id: str) -> None:
        pass

    @abstractmethod
    async def get_status(self, job_id: str) -> "JobStatus":
        pass

    @staticmethod
    def _project_root_issues(project: "ProjectContext") -> list[str]:
        """Return validation issues for the project root path."""
        root = Path(str(getattr(project, "root_path", "") or ""))
        if not root.name:
            return ["project context has no root_path"]
        if not root.exists():
            return [f"project root does not exist: {root}"]
        if not root.is_dir():
            return [f"project root is not a directory: {root}"]
        return []

    async def validate_environment(
        self, project: "ProjectContext"
    ) -> "EnvironmentValidation":
        """Honest environment check — reports what this harness cannot run in.

        Several built-in harness overrides used to return ``valid=True``
        unconditionally, so jobs could be routed to a harness whose project
        root was missing or whose tool was not installed, and validation would
        silently approve it. Checks are real and deterministic: the project
        root must exist as a directory, and the harness must report itself
        available. Fail-closed: any real problem invalidates.
        """
        issues = self._project_root_issues(project)
        warnings: list[str] = []

        try:
            available = await self.is_available()
        except (OSError, RuntimeError) as exc:  # a broken probe is not availability
            available = False
            warnings.append(f"availability probe failed: {exc}")
        if not available:
            issues.append(f"harness {self.harness_id} is not available")

        return EnvironmentValidation(valid=not issues, issues=issues, warnings=warnings)


@dataclass
class HarnessProfile:
    """Profile of an execution harness."""

    harness_id: str
    name: str
    capabilities: list[str] = field(default_factory=list)
    supported_languages: list[str] = field(default_factory=list)
    supported_frameworks: list[str] = field(default_factory=list)
    supported_task_types: list[TaskType] = field(default_factory=list)
    has_filesystem_access: bool = True
    has_git_access: bool = True
    has_terminal_access: bool = True
    has_network_access: bool = False
    has_container_support: bool = False
    is_isolated: bool = False
    is_local: bool = True
    estimated_cost_per_minute: float = 0.0
    historical_success_rate: float = 1.0
    max_parallel_jobs: int = 1
    available: bool = True


@dataclass
class ScheduledTask:
    """Task scheduled for execution."""

    job_id: str
    task_id: str
    project_id: str
    plan: "ExecutionPlan"
    required_skills: list[str]
    agent_id: str
    model_id: str


@dataclass
class ExecutionPlan:
    """Execution plan."""

    plan_id: str
    objective: str
    steps: list[dict[str, Any]]
    verification_plan: list[str]


@dataclass
class ExecutionContext:
    """Execution context."""

    project_root: str
    working_dir: str
    environment_vars: dict[str, str]
    credentials: dict[str, str]
    permissions: dict[str, bool]


@dataclass
class ExecutionResult:
    """Execution result."""

    success: bool
    output: str
    error: Optional[str] = None
    artifacts: list[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    cost: float = 0.0


@dataclass
class JobStatus:
    """Job status."""

    status: str
    progress: float = 0.0
    message: str = ""


@dataclass
class EnvironmentValidation:
    """Environment validation result."""

    valid: bool
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class ProjectContext:
    """Project context for harness."""

    project_id: str
    root_path: str
    languages: list[str]
    frameworks: list[str]


class HarnessResolver:
    """Resolves the appropriate execution harness for tasks."""

    def __init__(self, config: Optional[HarnessResolverConfig] = None):
        self.config = config or HarnessResolverConfig()
        self._harnesses: dict[str, ExecutionHarness] = {}
        self._profiles: dict[str, HarnessProfile] = {}
        self._register_default_harnesses()

    def _register_default_harnesses(self):
        """Register default harnesses."""
        # Register built-in harnesses
        self.register_harness(HermesNativeHarness())
        self.register_harness(OpenCodeHarness())
        self.register_harness(CodexHarness())
        self.register_harness(ClaudeCodeHarness())
        self.register_harness(DockerIsolatedHarness())

    def register_harness(self, harness: ExecutionHarness) -> None:
        """Register a harness."""
        self._harnesses[harness.harness_id] = harness
        # Get profile asynchronously would be better, but for now use a default
        profile = self._get_default_profile(harness)
        self._profiles[harness.harness_id] = profile
        logger.info(f"Registered harness: {harness.name} ({harness.harness_id})")

    def _get_default_profile(self, harness: ExecutionHarness) -> HarnessProfile:
        """Get default profile for a harness."""
        profiles = {
            "hermes_native": HarnessProfile(
                harness_id="hermes_native",
                name="Hermes Native Executor",
                capabilities=["coding", "terminal", "file_ops", "git", "shell"],
                supported_languages=[
                    "python",
                    "typescript",
                    "javascript",
                    "rust",
                    "go",
                    "java",
                    "csharp",
                ],
                supported_frameworks=[
                    "django",
                    "flask",
                    "fastapi",
                    "react",
                    "vue",
                    "angular",
                    "express",
                ],
                supported_task_types=[
                    TaskType.FEATURE,
                    TaskType.BUG,
                    TaskType.TECH_DEBT,
                    TaskType.TESTING,
                    TaskType.REFACTORING,
                    TaskType.DOCUMENTATION,
                ],
                has_filesystem_access=True,
                has_git_access=True,
                has_terminal_access=True,
                has_network_access=False,
                has_container_support=False,
                is_isolated=False,
                is_local=True,
                estimated_cost_per_minute=0.0,
                historical_success_rate=0.9,
                max_parallel_jobs=4,
            ),
            "opencode": HarnessProfile(
                harness_id="opencode",
                name="OpenCode",
                capabilities=[
                    "coding",
                    "terminal",
                    "file_ops",
                    "git",
                    "shell",
                    "repository_aware",
                ],
                supported_languages=[
                    "typescript",
                    "javascript",
                    "python",
                    "rust",
                    "go",
                ],
                supported_frameworks=[
                    "react",
                    "vue",
                    "nextjs",
                    "svelte",
                    "express",
                    "fastapi",
                ],
                supported_task_types=[
                    TaskType.FEATURE,
                    TaskType.BUG,
                    TaskType.REFACTORING,
                    TaskType.TESTING,
                    TaskType.TECH_DEBT,
                ],
                has_filesystem_access=True,
                has_git_access=True,
                has_terminal_access=True,
                has_network_access=True,
                has_container_support=False,
                is_isolated=True,
                is_local=True,
                estimated_cost_per_minute=0.0,
                historical_success_rate=0.85,
                max_parallel_jobs=2,
            ),
            "codex": HarnessProfile(
                harness_id="codex",
                name="Codex CLI",
                capabilities=[
                    "coding",
                    "terminal",
                    "file_ops",
                    "git",
                    "shell",
                    "repository_aware",
                ],
                supported_languages=[
                    "python",
                    "typescript",
                    "javascript",
                    "rust",
                    "go",
                    "java",
                ],
                supported_frameworks=[
                    "django",
                    "flask",
                    "fastapi",
                    "react",
                    "vue",
                    "nextjs",
                    "express",
                    "spring",
                ],
                supported_task_types=[
                    TaskType.FEATURE,
                    TaskType.BUG,
                    TaskType.REFACTORING,
                    TaskType.TESTING,
                    TaskType.TECH_DEBT,
                    TaskType.SECURITY,
                ],
                has_filesystem_access=True,
                has_git_access=True,
                has_terminal_access=True,
                has_network_access=True,
                has_container_support=False,
                is_isolated=True,
                is_local=True,
                estimated_cost_per_minute=0.0,
                historical_success_rate=0.88,
                max_parallel_jobs=2,
            ),
            "claude_code": HarnessProfile(
                harness_id="claude_code",
                name="Claude Code",
                capabilities=[
                    "coding",
                    "terminal",
                    "file_ops",
                    "git",
                    "shell",
                    "repository_aware",
                    "analysis",
                ],
                supported_languages=[
                    "python",
                    "typescript",
                    "javascript",
                    "rust",
                    "go",
                    "java",
                    "csharp",
                ],
                supported_frameworks=[
                    "django",
                    "flask",
                    "fastapi",
                    "react",
                    "vue",
                    "nextjs",
                    "express",
                    "spring",
                    "rails",
                ],
                supported_task_types=[
                    TaskType.FEATURE,
                    TaskType.BUG,
                    TaskType.REFACTORING,
                    TaskType.TESTING,
                    TaskType.TECH_DEBT,
                    TaskType.SECURITY,
                    TaskType.RESEARCH,
                ],
                has_filesystem_access=True,
                has_git_access=True,
                has_terminal_access=True,
                has_network_access=True,
                has_container_support=False,
                is_isolated=True,
                is_local=True,
                estimated_cost_per_minute=0.0,
                historical_success_rate=0.9,
                max_parallel_jobs=2,
            ),
            "docker_isolated": HarnessProfile(
                harness_id="docker_isolated",
                name="Docker Isolated Executor",
                capabilities=[
                    "coding",
                    "terminal",
                    "file_ops",
                    "git",
                    "shell",
                    "container",
                    "isolation",
                ],
                supported_languages=[
                    "python",
                    "typescript",
                    "javascript",
                    "rust",
                    "go",
                    "java",
                    "csharp",
                    "cpp",
                    "c",
                ],
                supported_frameworks=["all"],
                supported_task_types=[
                    TaskType.FEATURE,
                    TaskType.BUG,
                    TaskType.REFACTORING,
                    TaskType.TESTING,
                    TaskType.TECH_DEBT,
                    TaskType.SECURITY,
                    TaskType.DEPLOYMENT,
                ],
                has_filesystem_access=True,
                has_git_access=True,
                has_terminal_access=True,
                has_network_access=True,
                has_container_support=True,
                is_isolated=True,
                is_local=True,
                estimated_cost_per_minute=0.001,
                historical_success_rate=0.8,
                max_parallel_jobs=3,
            ),
        }
        return profiles.get(
            harness.harness_id,
            HarnessProfile(
                harness_id=harness.harness_id,
                name=harness.name,
            ),
        )

    def resolve_harness(
        self,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
        execution_config: Optional[ExecutionConfig] = None,
    ) -> HarnessProfile:
        """Resolve the best harness for a task."""
        candidates = self._get_candidates(task, project_context, execution_config)

        if not candidates:
            logger.warning(
                f"No suitable harnesses for task {task.task_id}, using default"
            )
            return self._profiles.get(
                "hermes_native", next(iter(self._profiles.values()))
            )

        # Score candidates
        scored = self._score_candidates(
            candidates, task, project_context, execution_config
        )

        # Sort by score
        scored.sort(key=lambda c: c[1], reverse=True)

        best_profile = scored[0][0]
        logger.info(
            f"Selected harness {best_profile.name} for task {task.task_id} (score: {scored[0][1]:.2f})"
        )
        return best_profile

    def _get_candidates(
        self,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
        execution_config: Optional[ExecutionConfig] = None,
    ) -> list[HarnessProfile]:
        """Get candidate harnesses."""
        candidates = []

        for profile in self._profiles.values():
            if not profile.available:
                continue

            # Check task type support
            if (
                profile.supported_task_types
                and task.task_type not in profile.supported_task_types
            ):
                continue

            # Check language support
            if project_context and project_context.get("languages"):
                langs = project_context["languages"]
                if profile.supported_languages and not any(
                    l in profile.supported_languages for l in langs
                ):
                    continue

            # Check framework support
            if project_context and project_context.get("frameworks"):
                fws = project_context["frameworks"]
                if profile.supported_frameworks and not any(
                    f in profile.supported_frameworks for f in fws
                ):
                    continue

            # Check permissions
            if execution_config:
                if execution_config.allow_network and not profile.has_network_access:
                    continue
                if execution_config.allow_destructive and not profile.is_isolated:
                    # Prefer isolated for destructive operations
                    pass

            candidates.append(profile)

        return candidates

    def _score_candidates(
        self,
        candidates: list[HarnessProfile],
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
        execution_config: Optional[ExecutionConfig] = None,
    ) -> list[tuple[HarnessProfile, float]]:
        """Score harness candidates."""
        scored = []

        for profile in candidates:
            score = 0.0

            # Isolation preference
            if self.config.prefer_isolated and profile.is_isolated:
                score += 20
            elif self.config.prefer_isolated and not profile.is_isolated:
                score -= 10

            # Local preference
            if self.config.prefer_local and profile.is_local:
                score += 15

            # Cost optimization
            if self.config.cost_optimization:
                cost_score = max(0, 15 - profile.estimated_cost_per_minute * 1000)
                score += cost_score

            # Historical success rate
            score += profile.historical_success_rate * 20

            # Language/framework match
            if project_context:
                langs = project_context.get("languages", [])
                if langs and profile.supported_languages:
                    matched = sum(1 for l in langs if l in profile.supported_languages)
                    score += (matched / len(langs)) * 15

                fws = project_context.get("frameworks", [])
                if fws and profile.supported_frameworks:
                    matched = sum(1 for f in fws if f in profile.supported_frameworks)
                    score += (matched / len(fws)) * 10

            # Capability match
            required_caps = self._get_required_capabilities(task)
            if required_caps:
                matched = sum(1 for cap in required_caps if cap in profile.capabilities)
                score += (matched / len(required_caps)) * 20

            # Parallel capacity
            score += min(profile.max_parallel_jobs, 4) * 2

            scored.append((profile, max(0, score)))

        return scored

    def _get_required_capabilities(self, task: Task) -> list[str]:
        """Get required capabilities for a task."""
        caps = ["coding", "terminal", "file_ops", "git"]

        if task.task_type in (TaskType.FEATURE, TaskType.BUG, TaskType.REFACTORING):
            caps.append("repository_aware")
        if task.task_type == TaskType.TESTING:
            caps.append("terminal")
        if task.task_type == TaskType.DEPLOYMENT:
            caps.extend(["container", "isolation", "network"])
        if task.task_type == TaskType.SECURITY:
            caps.append("isolation")

        # Check verification requirements
        for vr in task.verification_requirements:
            if verification_key(vr) in ("type_check", "lint", "build"):
                caps.append("terminal")

        return caps

    def get_harness_profile(self, harness_id: str) -> Optional[HarnessProfile]:
        """Get harness profile by ID."""
        return self._profiles.get(harness_id)

    def list_harnesses(self) -> list[HarnessProfile]:
        """List all registered harnesses."""
        return list(self._profiles.values())


# Built-in harness implementations


class HermesNativeHarness(ExecutionHarness):
    """Hermes native execution harness."""

    @property
    def harness_id(self) -> str:
        return "hermes_native"

    @property
    def name(self) -> str:
        return "Hermes Native Executor"

    async def is_available(self) -> bool:
        return True

    async def get_capabilities(self) -> HarnessProfile:
        return HarnessProfile(
            harness_id=self.harness_id,
            name=self.name,
            capabilities=["coding", "terminal", "file_ops", "git", "shell"],
        )

    async def estimate_cost(self, task: ScheduledTask) -> float:
        return 0.0

    async def cancel(self, job_id: str) -> None:
        pass

    async def get_status(self, job_id: str) -> JobStatus:
        return JobStatus(status="unknown")


class OpenCodeHarness(ExecutionHarness):
    """OpenCode execution harness."""

    @property
    def harness_id(self) -> str:
        return "opencode"

    @property
    def name(self) -> str:
        return "OpenCode"

    async def is_available(self) -> bool:
        # Check if opencode is installed
        try:
            result = await _probe(["opencode", "--version"])
            return result.returncode == 0
        except (OSError, RuntimeError):
            return False

    async def get_capabilities(self) -> HarnessProfile:
        return HarnessProfile(
            harness_id=self.harness_id,
            name=self.name,
            capabilities=[
                "coding",
                "terminal",
                "file_ops",
                "git",
                "shell",
                "repository_aware",
            ],
        )

    async def estimate_cost(self, task: ScheduledTask) -> float:
        return 0.0

    async def cancel(self, job_id: str) -> None:
        pass

    async def get_status(self, job_id: str) -> JobStatus:
        return JobStatus(status="unknown")


class CodexHarness(ExecutionHarness):
    """Codex CLI execution harness."""

    @property
    def harness_id(self) -> str:
        return "codex"

    @property
    def name(self) -> str:
        return "Codex CLI"

    async def is_available(self) -> bool:
        try:
            result = await _probe(["codex", "--version"])
            return result.returncode == 0
        except (OSError, RuntimeError):
            return False

    async def get_capabilities(self) -> HarnessProfile:
        return HarnessProfile(
            harness_id=self.harness_id,
            name=self.name,
            capabilities=[
                "coding",
                "terminal",
                "file_ops",
                "git",
                "shell",
                "repository_aware",
            ],
        )

    async def estimate_cost(self, task: ScheduledTask) -> float:
        return 0.0

    async def cancel(self, job_id: str) -> None:
        pass

    async def get_status(self, job_id: str) -> JobStatus:
        return JobStatus(status="unknown")


class ClaudeCodeHarness(ExecutionHarness):
    """Claude Code execution harness."""

    @property
    def harness_id(self) -> str:
        return "claude_code"

    @property
    def name(self) -> str:
        return "Claude Code"

    async def is_available(self) -> bool:
        try:
            result = await _probe(["claude", "--version"])
            return result.returncode == 0
        except (OSError, RuntimeError):
            return False

    async def get_capabilities(self) -> HarnessProfile:
        return HarnessProfile(
            harness_id=self.harness_id,
            name=self.name,
            capabilities=[
                "coding",
                "terminal",
                "file_ops",
                "git",
                "shell",
                "repository_aware",
                "analysis",
            ],
        )

    async def estimate_cost(self, task: ScheduledTask) -> float:
        return 0.0

    async def cancel(self, job_id: str) -> None:
        pass

    async def get_status(self, job_id: str) -> JobStatus:
        return JobStatus(status="unknown")


class DockerIsolatedHarness(ExecutionHarness):
    """Docker isolated execution harness."""

    @property
    def harness_id(self) -> str:
        return "docker_isolated"

    @property
    def name(self) -> str:
        return "Docker Isolated Executor"

    async def is_available(self) -> bool:
        try:
            result = await _probe(["docker", "version"])
            return result.returncode == 0
        except (OSError, RuntimeError):
            return False

    async def get_capabilities(self) -> HarnessProfile:
        return HarnessProfile(
            harness_id=self.harness_id,
            name=self.name,
            capabilities=[
                "coding",
                "terminal",
                "file_ops",
                "git",
                "shell",
                "container",
                "isolation",
            ],
        )

    async def estimate_cost(self, task: ScheduledTask) -> float:
        return 0.001  # Small cost for container overhead

    async def cancel(self, job_id: str) -> None:
        pass

    async def get_status(self, job_id: str) -> JobStatus:
        return JobStatus(status="unknown")

    async def validate_environment(
        self, project: ProjectContext
    ) -> EnvironmentValidation:
        issues = self._project_root_issues(project)
        try:
            result = await _probe(["docker", "info"])
            if result.returncode != 0:
                issues.append("Docker daemon not running")
        except (OSError, RuntimeError):
            issues.append("Docker not available")

        return EnvironmentValidation(valid=len(issues) == 0, issues=issues)
