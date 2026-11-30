"""AutoSchedule Jobs - Autonomous Project-Based Task Discovery, Planning & Execution Engine."""

from autoschedule.config.schema import (
    AutoScheduleConfig,
    ProjectConfig,
    PrioritizationConfig,
    ExecutionConfig,
    VerificationConfig,
    BudgetConfig,
    load_autoschedule_config,
    validate_autoschedule_config,
)

from autoschedule.models import (
    Project,
    Task,
    TaskStatus,
    TaskType,
    TaskSource,
    ProjectHealth,
    JobStatus,
    FailureCategory,
    SkillTrustLevel,
    AgentType,
    ModelTier,
    VerificationType,
    AgentProfile,
    ModelProfile,
    HarnessProfile,
    ExecutionPlan,
    ScheduledJob,
    WorkloadSnapshot,
    SchedulerCycle,
)

from autoschedule.discovery.project_discovery import (
    ProjectDiscoveryEngine,
    ProjectDiscoveryConfig,
    ScanResult,
)

from autoschedule.discovery.task_discovery import (
    TaskDiscoveryEngine,
    TaskDiscoveryConfig,
)

from autoschedule.discovery.task_normalization import (
    TaskNormalizer,
    NormalizationConfig,
    DuplicateGroup,
)

from autoschedule.intelligence.project_intelligence import (
    ProjectIntelligenceEngine,
    ProjectIntelligenceConfig,
    ArchitectureInfo,
    DependencyInfo,
    ConstraintInfo,
    GoalInfo,
)

from autoschedule.intelligence.task_prioritizer import (
    TaskPrioritizer,
    PrioritizationWeights,
)

from autoschedule.intelligence.workload_manager import (
    WorkloadManager,
    WorkloadConfig,
    get_workload_manager,
)

from autoschedule.intelligence.skill_resolver import (
    SkillResolver,
    SkillResolverConfig,
    SkillMatch,
)

from autoschedule.intelligence.agent_resolver import (
    AgentResolver,
    AgentResolverConfig,
    AgentCandidate,
)

from autoschedule.intelligence.model_router import (
    ModelRouter,
    ModelRouterConfig,
    ModelCandidate,
)

from autoschedule.intelligence.harness_resolver import (
    HarnessResolver,
    HarnessResolverConfig,
    HarnessProfile as IntelligenceHarnessProfile,
    ExecutionHarness,
)

from autoschedule.scheduling.job_planner import (
    JobPlanner,
    PlannerConfig,
    build_dependency_graph,
    find_execution_order,
)

from autoschedule.scheduling.job_queue import (
    JobQueue,
    JobQueueConfig,
    get_job_queue,
)

from autoschedule.scheduling.scheduler import (
    AutoScheduleScheduler,
    SchedulerConfig,
    get_scheduler,
)

from autoschedule.verification.verification_engine import (
    VerificationEngine,
    VerificationResult,
    VerificationReport,
)

from autoschedule.recovery.recovery_engine import (
    RecoveryEngine,
    RecoveryConfig,
    RecoveryStrategy,
    FailureCategory,
    FailureContext,
    RecoveryAction,
)

__version__ = "1.0.0"

__all__ = [
    # Config
    "AutoScheduleConfig",
    "ProjectConfig",
    "PrioritizationConfig",
    "ExecutionConfig",
    "VerificationConfig",
    "BudgetConfig",
    "load_autoschedule_config",
    "validate_autoschedule_config",
    # Models
    "Project",
    "Task",
    "TaskStatus",
    "TaskType",
    "TaskSource",
    "ProjectHealth",
    "JobStatus",
    "FailureCategory",
    "SkillTrustLevel",
    "AgentType",
    "ModelTier",
    "VerificationType",
    "AgentProfile",
    "ModelProfile",
    "HarnessProfile",
    "ExecutionPlan",
    "ScheduledJob",
    "WorkloadSnapshot",
    "SchedulerCycle",
    # Discovery
    "ProjectDiscoveryEngine",
    "ProjectDiscoveryConfig",
    "ScanResult",
    "TaskDiscoveryEngine",
    "TaskDiscoveryConfig",
    "TaskNormalizer",
    "NormalizationConfig",
    "DuplicateGroup",
    # Intelligence
    "ProjectIntelligenceEngine",
    "ProjectIntelligenceConfig",
    "ArchitectureInfo",
    "DependencyInfo",
    "ConstraintInfo",
    "GoalInfo",
    "TaskPrioritizer",
    "PrioritizationWeights",
    "WorkloadManager",
    "WorkloadConfig",
    "get_workload_manager",
    "SkillResolver",
    "SkillResolverConfig",
    "SkillMatch",
    "AgentResolver",
    "AgentResolverConfig",
    "AgentCandidate",
    "ModelRouter",
    "ModelRouterConfig",
    "ModelCandidate",
    "HarnessResolver",
    "HarnessResolverConfig",
    "IntelligenceHarnessProfile",
    "ExecutionHarness",
    # Scheduling
    "JobPlanner",
    "PlannerConfig",
    "build_dependency_graph",
    "find_execution_order",
    "JobQueue",
    "JobQueueConfig",
    "get_job_queue",
    "AutoScheduleScheduler",
    "SchedulerConfig",
    "get_scheduler",
    # Verification
    "VerificationEngine",
    "VerificationResult",
    "VerificationReport",
    # Recovery
    "RecoveryEngine",
    "RecoveryConfig",
    "RecoveryStrategy",
    "FailureCategory",
    "FailureContext",
    "RecoveryAction",
]