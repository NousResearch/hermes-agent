"""AutoSchedule Jobs configuration schema and validation."""

from dataclasses import dataclass, field
from typing import Any, Optional
from pathlib import Path


@dataclass
class ProjectConfig:
    """Configuration for a single project."""

    path: str
    enabled: bool = True
    priority: int = 5
    max_concurrent_jobs: int = 1
    budget: float = 0.0
    scan_depth: int = 10
    max_scan_depth: int = 10
    excluded_dirs: list[str] = field(
        default_factory=lambda: [
            "node_modules",
            ".git",
            "vendor",
            "dist",
            "build",
            ".next",
            ".venv",
            "virtualenv",
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "cache",
            "target",
        ]
    )
    excluded_files: list[str] = field(
        default_factory=lambda: ["*.min.js", "*.map", "*.lock", "*.log"]
    )
    file_size_limit_mb: int = 10
    git_aware: bool = True
    change_detection: bool = True
    cache_scans: bool = True


@dataclass
class PrioritizationConfig:
    """Configuration for task prioritization weights."""

    security: bool = True
    blockers: bool = True
    deadlines: bool = True
    project_priority: bool = True
    dependencies: bool = True
    security_weight: float = 25.0
    blocker_weight: float = 20.0
    deadline_weight: float = 15.0
    project_priority_weight: float = 10.0
    dependency_weight: float = 15.0
    impact_weight: float = 10.0
    complexity_penalty: float = 5.0
    risk_penalty: float = 5.0
    resource_penalty: float = 5.0


@dataclass
class ExecutionConfig:
    """Configuration for job execution boundaries.

    Defaults are fail-closed (all False): execution boundaries widen only when
    an operator explicitly opts in. The earlier ``allow_shell=True`` /
    ``allow_git_write=True`` defaults contradicted CRON_INTEGRATION.md's
    "execution stays behind the gates" premise and let an unconfigured install
    run shell commands and write repositories.
    """

    allow_shell: bool = False
    allow_network: bool = False
    allow_git_write: bool = False
    allow_git_commit: bool = False
    allow_git_push: bool = False
    allow_deployment: bool = False
    allow_destructive: bool = False
    max_parallel_jobs: int = 4
    max_job_duration_minutes: int = 120
    max_job_cost: float = 2.00
    max_retries: int = 3
    retry_backoff_seconds: int = 60


@dataclass
class VerificationConfig:
    """Configuration for verification requirements."""

    require_tests: bool = True
    require_build: bool = True
    require_typecheck: bool = True
    require_lint: bool = True
    require_security_check: bool = False
    custom_commands: list[str] = field(default_factory=list)


@dataclass
class BudgetConfig:
    """Configuration for cost budgets."""

    daily_budget: float = 10.00
    monthly_budget: float = 100.00
    per_project_budget: dict[str, float] = field(default_factory=dict)
    per_job_budget: float = 2.00
    alert_threshold: float = 0.8


@dataclass
class AutoScheduleConfig:
    """Main AutoSchedule configuration."""

    enabled: bool = True
    mode: str = "autonomous_with_approval"  # fully_autonomous | autonomous_with_approval | planning_only
    scan_interval_minutes: int = 15
    planning_interval_minutes: int = 30
    max_concurrent_jobs: int = 4
    max_jobs_per_project: int = 2
    prioritize: PrioritizationConfig = field(default_factory=PrioritizationConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    projects: list[ProjectConfig] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AutoScheduleConfig":
        """Create config from dictionary (e.g., parsed YAML)."""
        if not data:
            return cls()

        prioritize = PrioritizationConfig(**data.get("prioritize", {}))
        execution = ExecutionConfig(**data.get("execution", {}))
        verification = VerificationConfig(**data.get("verification", {}))
        budget = BudgetConfig(**data.get("budget", {}))

        projects = []
        for p in data.get("projects", []):
            if isinstance(p, dict):
                projects.append(ProjectConfig(**p))

        return cls(
            enabled=data.get("enabled", True),
            mode=data.get("mode", "autonomous_with_approval"),
            scan_interval_minutes=data.get("scan_interval_minutes", 15),
            planning_interval_minutes=data.get("planning_interval_minutes", 30),
            max_concurrent_jobs=data.get("max_concurrent_jobs", 4),
            max_jobs_per_project=data.get("max_jobs_per_project", 2),
            prioritize=prioritize,
            execution=execution,
            verification=verification,
            budget=budget,
            projects=projects,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "scan_interval_minutes": self.scan_interval_minutes,
            "planning_interval_minutes": self.planning_interval_minutes,
            "max_concurrent_jobs": self.max_concurrent_jobs,
            "max_jobs_per_project": self.max_jobs_per_project,
            "prioritize": {
                "security": self.prioritize.security,
                "blockers": self.prioritize.blockers,
                "deadlines": self.prioritize.deadlines,
                "project_priority": self.prioritize.project_priority,
                "dependencies": self.prioritize.dependencies,
                "security_weight": self.prioritize.security_weight,
                "blocker_weight": self.prioritize.blocker_weight,
                "deadline_weight": self.prioritize.deadline_weight,
                "project_priority_weight": self.prioritize.project_priority_weight,
                "dependency_weight": self.prioritize.dependency_weight,
                "impact_weight": self.prioritize.impact_weight,
                "complexity_penalty": self.prioritize.complexity_penalty,
                "risk_penalty": self.prioritize.risk_penalty,
                "resource_penalty": self.prioritize.resource_penalty,
            },
            "execution": {
                "allow_shell": self.execution.allow_shell,
                "allow_network": self.execution.allow_network,
                "allow_git_write": self.execution.allow_git_write,
                "allow_git_commit": self.execution.allow_git_commit,
                "allow_git_push": self.execution.allow_git_push,
                "allow_deployment": self.execution.allow_deployment,
                "allow_destructive": self.execution.allow_destructive,
                "max_parallel_jobs": self.execution.max_parallel_jobs,
                "max_job_duration_minutes": self.execution.max_job_duration_minutes,
                "max_job_cost": self.execution.max_job_cost,
                "max_retries": self.execution.max_retries,
                "retry_backoff_seconds": self.execution.retry_backoff_seconds,
            },
            "verification": {
                "require_tests": self.verification.require_tests,
                "require_build": self.verification.require_build,
                "require_typecheck": self.verification.require_typecheck,
                "require_lint": self.verification.require_lint,
                "require_security_check": self.verification.require_security_check,
                "custom_commands": self.verification.custom_commands,
            },
            "budget": {
                "daily_budget": self.budget.daily_budget,
                "monthly_budget": self.budget.monthly_budget,
                "per_project_budget": self.budget.per_project_budget,
                "per_job_budget": self.budget.per_job_budget,
                "alert_threshold": self.budget.alert_threshold,
            },
            "projects": [
                {
                    "path": p.path,
                    "enabled": p.enabled,
                    "priority": p.priority,
                    "max_concurrent_jobs": p.max_concurrent_jobs,
                    "budget": p.budget,
                    "scan_depth": p.scan_depth,
                    "excluded_dirs": p.excluded_dirs,
                    "excluded_files": p.excluded_files,
                    "file_size_limit_mb": p.file_size_limit_mb,
                }
                for p in self.projects
            ],
        }


def load_autoschedule_config() -> AutoScheduleConfig:
    """Load AutoSchedule configuration from config.yaml."""
    from hermes_cli.config import load_config_readonly

    cfg = load_config_readonly() or {}
    autoschedule_data = cfg.get("autoschedule", {}) if isinstance(cfg, dict) else {}
    return AutoScheduleConfig.from_dict(autoschedule_data)


def validate_autoschedule_config(config: AutoScheduleConfig) -> list[str]:
    """Validate AutoSchedule configuration. Returns list of errors (empty if valid)."""
    errors = []

    if config.scan_interval_minutes < 1:
        errors.append("scan_interval_minutes must be >= 1")
    if config.planning_interval_minutes < 1:
        errors.append("planning_interval_minutes must be >= 1")
    if config.max_concurrent_jobs < 1:
        errors.append("max_concurrent_jobs must be >= 1")
    if config.max_jobs_per_project < 1:
        errors.append("max_jobs_per_project must be >= 1")
    if config.mode not in (
        "fully_autonomous",
        "autonomous_with_approval",
        "planning_only",
    ):
        errors.append(f"Invalid mode: {config.mode}")

    for i, project in enumerate(config.projects):
        path = Path(project.path).expanduser()
        if not path.exists():
            errors.append(f"Project {i}: path does not exist: {project.path}")
        if project.priority < 0 or project.priority > 100:
            errors.append(f"Project {i}: priority must be 0-100")
        if project.max_concurrent_jobs < 1:
            errors.append(f"Project {i}: max_concurrent_jobs must be >= 1")

    if config.budget.daily_budget < 0:
        errors.append("daily_budget must be >= 0")
    if config.budget.monthly_budget < 0:
        errors.append("monthly_budget must be >= 0")
    if config.execution.max_job_cost < 0:
        errors.append("max_job_cost must be >= 0")

    return errors
