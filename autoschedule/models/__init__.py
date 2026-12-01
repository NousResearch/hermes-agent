"""AutoSchedule Jobs data models."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
import uuid


class TaskStatus(str, Enum):
    """Task status."""

    DISCOVERED = "discovered"
    PENDING = "pending"
    PLANNED = "planned"
    QUEUED = "queued"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    PAUSED = "paused"
    REQUIRES_APPROVAL = "requires_approval"
    RETRYING = "retrying"


class TaskType(str, Enum):
    """Task type."""

    FEATURE = "feature"
    BUG = "bug"
    TECH_DEBT = "tech_debt"
    DOCUMENTATION = "documentation"
    TESTING = "testing"
    REFACTORING = "refactoring"
    SECURITY = "security"
    DEPLOYMENT = "deployment"
    RESEARCH = "research"
    UNKNOWN = "unknown"


class TaskSource(str, Enum):
    """Source of task discovery."""

    TODO_COMMENT = "todo_comment"
    PLANNING_FILE = "planning_file"
    GIT_ANALYSIS = "git_analysis"
    DIAGNOSTICS = "diagnostics"
    INTEGRATION = "integration"
    MANUAL = "manual"


class ProjectHealth(str, Enum):
    """Project health status."""

    HEALTHY = "healthy"
    NEEDS_ATTENTION = "needs_attention"
    CRITICAL = "critical"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class JobStatus(str, Enum):
    """Job execution status."""

    DISCOVERED = "discovered"
    PENDING = "pending"
    PLANNED = "planned"
    QUEUED = "queued"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    VERIFYING = "verifying"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"
    PAUSED = "paused"
    REQUIRES_APPROVAL = "requires_approval"
    RETRYING = "retrying"


class FailureCategory(str, Enum):
    """Failure category for recovery."""

    TRANSIENT = "transient"
    MODEL_FAILURE = "model_failure"
    PROVIDER_FAILURE = "provider_failure"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    HARNESS_FAILURE = "harness_failure"
    AGENT_FAILURE = "agent_failure"
    SKILL_FAILURE = "skill_failure"
    DEPENDENCY_FAILURE = "dependency_failure"
    TEST_FAILURE = "test_failure"
    BUILD_FAILURE = "build_failure"
    PERMISSION_FAILURE = "permission_failure"
    COST_LIMIT = "cost_limit"
    UNKNOWN = "unknown"


class SkillTrustLevel(str, Enum):
    """Skill trust level."""

    BUILTIN_TRUSTED = "builtin_trusted"
    USER_APPROVED = "user_approved"
    VERIFIED_THIRD_PARTY = "verified_third_party"
    UNKNOWN = "unknown"
    UNTRUSTED = "untrusted"


class AgentType(str, Enum):
    """Agent specialization type."""

    GENERAL = "general"
    PLANNER = "planner"
    RESEARCH = "research"
    CODING = "coding"
    TESTING = "testing"
    SECURITY = "security"
    REVIEW = "review"
    DOCUMENTATION = "documentation"
    DEPLOYMENT = "deployment"
    DEBUGGING = "debugging"
    DATABASE = "database"
    FRONTEND = "frontend"
    BACKEND = "backend"
    DEVOPS = "devops"
    FULLSTACK = "fullstack"
    REFACTORING = "refactoring"


class ModelTier(str, Enum):
    """Model capability tier."""

    FAST_CHEAP = "fast_cheap"  # Tier 1
    STANDARD = "standard"  # Tier 2
    ADVANCED = "advanced"  # Tier 3
    SPECIALIST = "specialist"  # Tier 4


class VerificationType(str, Enum):
    """Verification check type."""

    UNIT_TESTS = "unit_tests"
    INTEGRATION_TESTS = "integration_tests"
    E2E_TESTS = "e2e_tests"
    TYPE_CHECK = "type_check"
    LINT = "lint"
    BUILD = "build"
    STATIC_ANALYSIS = "static_analysis"
    SECURITY_CHECK = "security_check"
    DEPENDENCY_CHECK = "dependency_check"
    ACCEPTANCE_CRITERIA = "acceptance_criteria"
    GIT_DIFF_REVIEW = "git_diff_review"
    REGRESSION_CHECK = "regression_check"


@dataclass
class Project:
    """Project profile."""

    project_id: str
    name: str
    root_path: str
    repository: str = "git"
    status: str = "active"
    priority: int = 5
    health: ProjectHealth = ProjectHealth.UNKNOWN
    languages: list[str] = field(default_factory=list)
    frameworks: list[str] = field(default_factory=list)
    detected_capabilities: list[str] = field(default_factory=list)
    available_tasks: int = 0
    blocked_tasks: int = 0
    active_jobs: int = 0
    last_scan: Optional[datetime] = None
    last_execution: Optional[datetime] = None
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, name: str, root_path: str, **kwargs) -> "Project":
        """Create a new project with generated ID."""
        return cls(
            project_id=f"project_{uuid.uuid4().hex[:12]}",
            name=name,
            root_path=root_path,
            **kwargs,
        )


@dataclass
class Task:
    """Normalized task model.

    ``verification_requirements`` is normalized in ``__post_init__``: discovery
    stores plain strings ("unit-tests", "typecheck") while the typed API passes
    VerificationType members. Consumers read ``vr.value`` and crashed on the
    string form in three different modules (every planning cycle). Coercing at
    the source fixes all readers at once; unknown spellings keep their canonical
    key so tolerant readers (verification_key) still work.
    """

    task_id: str
    project_id: str
    title: str
    description: str
    source: TaskSource
    source_reference: str
    task_type: TaskType = TaskType.UNKNOWN
    status: TaskStatus = TaskStatus.DISCOVERED
    priority: int = 5
    impact: int = 5
    urgency: int = 5
    complexity: int = 5
    estimated_duration_minutes: int = 60
    required_skills: list[str] = field(default_factory=list)
    required_capabilities: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)  # task_ids
    constraints: list[str] = field(default_factory=list)
    verification_requirements: list[VerificationType | str] = field(
        default_factory=list
    )  # normalized in __post_init__; unknown spellings stay canonical strings
    risk_level: str = "medium"
    requires_approval: bool = False
    priority_score: float = 0.0
    priority_reasons: list[str] = field(default_factory=list)
    stable_id: str = ""  # Stable identifier for deduplication
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.verification_requirements = [
            _coerce_verification_requirement(vr)
            for vr in self.verification_requirements
        ]

    @classmethod
    def create(
        cls,
        project_id: str,
        title: str,
        description: str,
        source: TaskSource,
        source_reference: str,
        **kwargs,
    ) -> "Task":
        """Create a new task with generated ID."""
        return cls(
            task_id=f"task_{uuid.uuid4().hex[:12]}",
            project_id=project_id,
            title=title,
            description=description,
            source=source,
            source_reference=source_reference,
            **kwargs,
        )


_VR_ALIASES = {
    # discovery spellings → canonical VerificationType values
    "typecheck": "type_check",
    "unittests": "unit_tests",
    "securitycheck": "security_check",
    "e2e": "e2e_tests",
}


def verification_key(vr) -> str:
    """Canonical snake_case key for a verification requirement.

    Task discovery stores plain strings ("unit-tests", "typecheck") while the
    typed API passes VerificationType members. Consumers compared with
    ``vr.value`` and crashed on the string form — every planning cycle failed
    with ``'str' object has no attribute 'value'``. Both spellings normalize
    here; the canonical form is the VerificationType value.
    """
    raw = vr.value if hasattr(vr, "value") else str(vr)
    key = raw.strip().replace("-", "_").replace(" ", "_").lower()
    return _VR_ALIASES.get(key, key)


def _coerce_verification_requirement(vr) -> "VerificationType | str":
    """Enum member when the spelling matches, else the canonical key string."""
    key = verification_key(vr)
    try:
        return VerificationType(key)
    except ValueError:
        return key


@dataclass
class AgentProfile:
    """Agent workload profile."""

    agent_id: str
    name: str
    type: AgentType = AgentType.GENERAL
    status: str = "available"  # available, busy, offline
    current_jobs: int = 0
    max_concurrent_jobs: int = 3
    workload_score: float = 0.0
    available_skills: list[str] = field(default_factory=list)
    current_project: Optional[str] = None
    estimated_available_at: Optional[datetime] = None
    success_rate: float = 1.0
    performance_history: dict[str, Any] = field(default_factory=dict)
    capabilities: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelProfile:
    """Model profile for routing."""

    model_id: str
    name: str
    provider: str
    tier: ModelTier = ModelTier.STANDARD
    context_window: int = 32768
    max_output_tokens: int = 8192
    cost_per_1k_input: float = 0.0
    cost_per_1k_output: float = 0.0
    latency_ms: int = 1000
    reliability: float = 1.0
    capabilities: list[str] = field(default_factory=list)
    is_local: bool = False
    available: bool = True
    rate_limit: Optional[int] = None


@dataclass
class HarnessProfile:
    """Execution harness profile."""

    harness_id: str
    name: str
    capabilities: list[str] = field(default_factory=list)
    supported_languages: list[str] = field(default_factory=list)
    supported_frameworks: list[str] = field(default_factory=list)
    has_filesystem_access: bool = True
    has_git_access: bool = True
    has_terminal_access: bool = True
    has_network_access: bool = False
    has_container_support: bool = False
    estimated_cost_per_minute: float = 0.0
    historical_success_rate: float = 1.0
    available: bool = True


@dataclass
class ExecutionPlan:
    """Structured execution plan for a task."""

    plan_id: str
    task_id: str
    project_id: str
    objective: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    required_skills: list[str] = field(default_factory=list)
    selected_agent: Optional[str] = None
    selected_model: Optional[str] = None
    selected_harness: Optional[str] = None
    required_tools: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    acceptance_criteria: list[str] = field(default_factory=list)
    verification_plan: list[VerificationType | str] = field(
        default_factory=list
    )  # normalized in __post_init__ (JSON persistence has no enums)
    risk_assessment: str = "medium"
    cost_estimate: float = 0.0
    time_estimate_minutes: int = 60
    rollback_strategy: Optional[str] = None
    requires_approval: bool = False
    execution_mode: str = "sequential"  # sequential, parallel, hybrid
    regeneration_count: int = 0

    def __post_init__(self) -> None:
        # The queue persists plans as JSON (no enums), so verification_plan
        # comes back as plain strings and verify_job crashed with
        # "'str' object has no attribute 'value'" on the reconstructed plan.
        # Coerce at construction, like Task does — one boundary, all readers.
        self.verification_plan = [
            _coerce_verification_requirement(vr) for vr in self.verification_plan
        ]

    @classmethod
    def create(
        cls, task_id: str, project_id: str, objective: str, **kwargs
    ) -> "ExecutionPlan":
        """Create a new execution plan."""
        return cls(
            plan_id=f"plan_{uuid.uuid4().hex[:12]}",
            task_id=task_id,
            project_id=project_id,
            objective=objective,
            **kwargs,
        )


@dataclass
class ScheduledJob:
    """A scheduled job ready for execution."""

    job_id: str
    task_id: str
    project_id: str
    plan: ExecutionPlan
    priority: float
    status: JobStatus = JobStatus.PENDING
    agent_id: Optional[str] = None
    model_id: Optional[str] = None
    harness_id: Optional[str] = None
    dependencies: list[str] = field(default_factory=list)  # job_ids
    estimated_cost: float = 0.0
    estimated_duration_minutes: int = 60
    actual_cost: float = 0.0
    actual_duration_minutes: int = 0
    retry_count: int = 0
    max_retries: int = 3
    execution_state: dict[str, Any] = field(default_factory=dict)
    verification_state: dict[str, Any] = field(default_factory=dict)
    approval_state: Optional[str] = None
    logs: list[str] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @classmethod
    def create(
        cls,
        task_id: str,
        project_id: str,
        plan: ExecutionPlan,
        priority: float,
        **kwargs,
    ) -> "ScheduledJob":
        """Create a new scheduled job."""
        return cls(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            task_id=task_id,
            project_id=project_id,
            plan=plan,
            priority=priority,
            **kwargs,
        )


@dataclass
class WorkloadSnapshot:
    """Snapshot of system workload."""

    timestamp: datetime
    active_projects: int
    pending_tasks: int
    scheduled_tasks: int
    running_jobs: int
    blocked_jobs: int
    failed_jobs: int
    available_agents: int
    total_agent_capacity: int
    current_agent_workload: float
    model_availability: dict[str, bool]
    provider_quotas: dict[str, dict[str, Any]]
    token_budget_remaining: float
    cost_budget_remaining: dict[str, float]
    cpu_usage: float = 0.0
    memory_usage: float = 0.0


@dataclass
class SchedulerCycle:
    """A single scheduler cycle record."""

    cycle_id: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    projects_scanned: int = 0
    tasks_discovered: int = 0
    tasks_normalized: int = 0
    tasks_deduplicated: int = 0
    jobs_scheduled: int = 0
    # Jobs a DRY-RUN cycle would have queued (planned, not written)
    jobs_planned: int = 0
    jobs_executed: int = 0
    jobs_completed: int = 0
    jobs_failed: int = 0
    jobs_blocked: int = 0
    total_cost: float = 0.0
    total_duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    status: str = "running"  # running, completed, failed
