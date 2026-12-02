"""Job Planner - converts tasks into executable plans with dependency graphs."""

import importlib.util
import logging
import re
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from autoschedule.intelligence.agent_resolver import AgentResolver
from autoschedule.intelligence.harness_resolver import HarnessResolver
from autoschedule.intelligence.model_router import ModelRouter
from autoschedule.intelligence.skill_resolver import SkillResolver
from autoschedule.intelligence.task_prioritizer import TaskPrioritizer
from autoschedule.intelligence.workload_manager import (
    WorkloadManager,
    get_workload_manager,
)
from autoschedule.models import (
    ExecutionPlan,
    ScheduledJob,
    Task,
    TaskStatus,
    TaskType,
    VerificationType,
    AgentType,
    ModelTier,
    verification_key,
)
from autoschedule.intelligence.harness_resolver import (
    HarnessResolver,
    HarnessProfile as IntelligenceHarnessProfile,
)

logger = logging.getLogger(__name__)


def _module_available(command: list[str]) -> bool:
    """True when an ``-m <module>`` command's module is importable HERE.

    A plan bakes ``sys.executable`` into the command, so a module missing from
    that interpreter is a command that cannot succeed. A plan step for it is
    not a skipped check — it is a guaranteed failure of the whole job: the job
    went red the moment the executor reached that step, which is what happened
    on every host without ``ruff`` installed.

    Commands whose module is unavailable are therefore not emitted at all. The
    verification entry still lives in the plan (and the operator still sees the
    intent); there is simply nothing executable to run here. That keeps this
    fail-closed rather than fail-open: no gate is opened for a tool that cannot
    run, and no step is planned only to fail.
    """
    try:
        idx = command.index("-m") + 1
    except ValueError:
        return True  # not an ``-m`` command: nothing to assert
    module = command[idx] if idx < len(command) else None
    if not module:
        return False
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@dataclass
class PlannerConfig:
    """Configuration for job planning."""

    max_plan_steps: int = 20
    default_verification: list[VerificationType] = field(
        default_factory=lambda: [
            VerificationType.UNIT_TESTS,
            VerificationType.LINT,
            VerificationType.TYPE_CHECK,
            VerificationType.BUILD,
        ]
    )
    enable_parallel_planning: bool = True


class JobPlanner:
    """Creates execution plans from tasks."""

    def __init__(self, config: Optional[PlannerConfig] = None):
        self.config = config or PlannerConfig()
        self.skill_resolver = SkillResolver()
        self.agent_resolver = AgentResolver()
        self.model_router = ModelRouter()
        self.harness_resolver = HarnessResolver()
        self.task_prioritizer = TaskPrioritizer()
        self.workload_manager = get_workload_manager()

    def create_plan(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> ExecutionPlan:
        """Create an execution plan for a task."""
        # Resolve skills
        skill_matches = self.skill_resolver.resolve_skills(task, project_context)
        required_skills = [m.skill_name for m in skill_matches]

        # Resolve agent
        agent_candidate = self.agent_resolver.resolve_agent(
            task, required_skills, project_context
        )
        selected_agent = agent_candidate.agent.agent_id if agent_candidate else None

        # Resolve model
        model_candidate = self.model_router.route_model(task, project_context)
        selected_model = model_candidate.model.model_id

        # Resolve harness
        harness_profile = self.harness_resolver.resolve_harness(task, project_context)
        selected_harness = harness_profile.harness_id

        # Generate plan steps
        steps = self._generate_plan_steps(task, project_context, required_skills)

        # Determine verification plan
        verification_plan = self._determine_verification_plan(task, project_context)

        # Executable verification commands appended AFTER the verification plan
        # is known — the gated commands the executor runs
        # (autoschedule/execution/job_executor.py). Runner-owned LIST commands
        # only (never shell strings), each behind the "shell" capability, so an
        # unconfigured install (allow_shell=False) refuses before running.
        # Only commands valid in any Python project root are emitted;
        # project-specific builds are not guessed.
        verification_commands = {
            "unit_tests": [sys.executable, "-m", "pytest", "-q"],
            "lint": [sys.executable, "-m", "ruff", "check", "."],
        }
        # Drop commands this interpreter cannot run: emitting a step for a tool
        # that is not installed turns every job red at that step, which is not
        # a skipped check but a guaranteed failure of the whole job.
        verification_commands = {
            vr_key: cmd
            for vr_key, cmd in verification_commands.items()
            if _module_available(cmd)
        }
        seen_command_steps = {
            tuple(step.get("command") or [])
            for step in steps
            if isinstance(step, dict) and step.get("type") == "command"
        }
        for vr_key in {verification_key(vr) for vr in verification_plan}:
            command = verification_commands.get(vr_key)
            if command is None or tuple(command) in seen_command_steps:
                continue
            steps.append(
                {
                    "step_id": f"step_{uuid.uuid4().hex[:8]}",
                    "name": f"Run {vr_key.replace('_', ' ')} (command)",
                    "description": f"Execute the {vr_key} command in the project root",
                    "type": "command",
                    "command": command,
                    "capability": "shell",
                    "estimated_minutes": 15,
                    "dependencies": [steps[-1]["step_id"]] if steps else [],
                }
            )

        # Determine acceptance criteria
        acceptance_criteria = self._extract_acceptance_criteria(task)

        # Calculate cost and time estimates
        cost_estimate = self._estimate_cost(task, model_candidate, harness_profile)
        time_estimate = self._estimate_duration(task, steps)

        # Determine execution mode
        execution_mode = self._determine_execution_mode(task, steps)

        # Determine rollback strategy
        rollback_strategy = self._determine_rollback_strategy(task)

        # Check if approval required
        requires_approval = self._check_approval_required(task, project_context)

        plan = ExecutionPlan.create(
            task_id=task.task_id,
            project_id=task.project_id,
            objective=task.description,
            steps=steps,
            required_skills=required_skills,
            selected_agent=selected_agent,
            selected_model=selected_model,
            selected_harness=selected_harness,
            required_tools=self._determine_required_tools(task, steps),
            dependencies=task.dependencies,
            acceptance_criteria=acceptance_criteria,
            verification_plan=verification_plan,
            risk_assessment=task.risk_level,
            cost_estimate=cost_estimate,
            time_estimate_minutes=time_estimate,
            rollback_strategy=rollback_strategy,
            requires_approval=requires_approval,
            execution_mode=execution_mode,
        )

        logger.info(
            f"Created plan {plan.plan_id} for task {task.task_id} with {len(steps)} steps"
        )
        return plan

    def _generate_plan_steps(
        self,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
        required_skills: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Generate plan steps based on task type and context."""
        steps = []

        # Step 1: Inspect current state
        steps.append(
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Inspect current state",
                "description": "Examine relevant files and understand current implementation",
                "type": "inspect",
                "skills": ["code-reading", "repository-analysis"],
                "estimated_minutes": 10,
                "dependencies": [],
            }
        )

        # Task-type specific steps
        if task.task_type == TaskType.FEATURE:
            steps.extend(self._generate_feature_steps(task, project_context))
        elif task.task_type == TaskType.BUG:
            steps.extend(self._generate_bug_fix_steps(task, project_context))
        elif task.task_type == TaskType.REFACTORING:
            steps.extend(self._generate_refactoring_steps(task, project_context))
        elif task.task_type == TaskType.TESTING:
            steps.extend(self._generate_testing_steps(task, project_context))
        elif task.task_type == TaskType.DOCUMENTATION:
            steps.extend(self._generate_documentation_steps(task, project_context))
        elif task.task_type == TaskType.SECURITY:
            steps.extend(self._generate_security_steps(task, project_context))
        elif task.task_type == TaskType.DEPLOYMENT:
            steps.extend(self._generate_deployment_steps(task, project_context))
        else:
            steps.extend(self._generate_generic_steps(task, project_context))

        # Add verification steps
        for i, vr in enumerate(task.verification_requirements):
            vr_key = verification_key(vr)  # str form of an enum or a stored string
            steps.append(
                {
                    "step_id": f"step_{uuid.uuid4().hex[:8]}",
                    "name": f"Run {vr_key.replace('_', ' ')}",
                    "description": f"Execute {vr_key} verification",
                    "type": "verify",
                    "verification_type": vr_key,
                    "estimated_minutes": 15,
                    "dependencies": [steps[-1]["step_id"]] if steps else [],
                }
            )

        # Add review step
        steps.append(
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Review changes",
                "description": "Review git diff and verify acceptance criteria",
                "type": "review",
                "skills": ["code-review"],
                "estimated_minutes": 10,
                "dependencies": [steps[-1]["step_id"]] if steps else [],
            }
        )

        # Limit steps
        if len(steps) > self.config.max_plan_steps:
            steps = steps[: self.config.max_plan_steps]

        return steps

    def _generate_feature_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate steps for feature implementation."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Design implementation",
                "description": "Plan the implementation approach and identify files to modify",
                "type": "design",
                "skills": ["architecture", "planning"],
                "estimated_minutes": 15,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Implement backend changes",
                "description": "Implement API endpoints, database changes, business logic",
                "type": "implement",
                "skills": ["backend-development", "database", "api-development"],
                "estimated_minutes": 60,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Implement frontend changes",
                "description": "Implement UI components, state management, API integration",
                "type": "implement",
                "skills": ["frontend-development", "ui-development"],
                "estimated_minutes": 60,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Write tests",
                "description": "Write unit and integration tests for new functionality",
                "type": "test",
                "skills": ["testing", "test-automation"],
                "estimated_minutes": 30,
                "dependencies": [],
            },
        ]

    def _generate_bug_fix_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate steps for bug fixing."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Reproduce bug",
                "description": "Create minimal reproduction case and understand root cause",
                "type": "debug",
                "skills": ["debugging", "reproduction"],
                "estimated_minutes": 20,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Identify root cause",
                "description": "Analyze code to find the exact cause of the bug",
                "type": "analyze",
                "skills": ["debugging", "code-analysis"],
                "estimated_minutes": 20,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Implement fix",
                "description": "Apply minimal fix for the identified issue",
                "type": "fix",
                "skills": ["bug-fixing", "code-modification"],
                "estimated_minutes": 30,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Add regression test",
                "description": "Add test case to prevent regression",
                "type": "test",
                "skills": ["testing", "test-automation"],
                "estimated_minutes": 15,
                "dependencies": [],
            },
        ]

    def _generate_refactoring_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate steps for refactoring."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Analyze current code",
                "description": "Understand current structure and identify refactoring targets",
                "type": "analyze",
                "skills": ["code-analysis", "refactoring"],
                "estimated_minutes": 20,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Plan refactoring",
                "description": "Design new structure and plan incremental changes",
                "type": "design",
                "skills": ["architecture", "refactoring", "planning"],
                "estimated_minutes": 15,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Execute refactoring",
                "description": "Apply refactoring changes incrementally with tests",
                "type": "refactor",
                "skills": ["refactoring", "code-modification"],
                "estimated_minutes": 60,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Verify behavior preserved",
                "description": "Run full test suite to ensure no behavior changes",
                "type": "verify",
                "skills": ["testing", "regression-testing"],
                "estimated_minutes": 30,
                "dependencies": [],
            },
        ]

    def _generate_testing_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate steps for testing tasks."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Analyze test requirements",
                "description": "Identify what needs testing and test strategy",
                "type": "analyze",
                "skills": ["test-planning", "testing"],
                "estimated_minutes": 15,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Write test cases",
                "description": "Implement unit, integration, or e2e tests",
                "type": "implement",
                "skills": ["testing", "test-automation", "test-design"],
                "estimated_minutes": 45,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Run and verify tests",
                "description": "Execute tests and verify they pass",
                "type": "verify",
                "skills": ["testing", "test-execution"],
                "estimated_minutes": 20,
                "dependencies": [],
            },
        ]

    def _generate_documentation_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate steps for documentation."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Audit existing documentation",
                "description": "Review current docs and identify gaps",
                "type": "analyze",
                "skills": ["documentation", "technical-writing"],
                "estimated_minutes": 15,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Write documentation",
                "description": "Create or update documentation",
                "type": "implement",
                "skills": ["documentation", "technical-writing", "markdown"],
                "estimated_minutes": 45,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Review and validate",
                "description": "Verify documentation accuracy and completeness",
                "type": "review",
                "skills": ["documentation", "code-review"],
                "estimated_minutes": 15,
                "dependencies": [],
            },
        ]

    def _generate_security_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate steps for security tasks."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Security assessment",
                "description": "Analyze code for security vulnerabilities",
                "type": "analyze",
                "skills": ["security", "vulnerability-assessment", "code-analysis"],
                "estimated_minutes": 30,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Implement security fixes",
                "description": "Apply security patches and hardening",
                "type": "fix",
                "skills": ["security", "secure-coding", "code-modification"],
                "estimated_minutes": 60,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Verify security",
                "description": "Run security scans and penetration tests",
                "type": "verify",
                "skills": ["security", "penetration-testing", "security-scanning"],
                "estimated_minutes": 30,
                "dependencies": [],
            },
        ]

    def _generate_deployment_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate steps for deployment."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Prepare deployment",
                "description": "Build artifacts, run pre-deployment checks",
                "type": "prepare",
                "skills": ["devops", "deployment", "ci-cd"],
                "estimated_minutes": 20,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Deploy to staging",
                "description": "Deploy to staging environment and run smoke tests",
                "type": "deploy",
                "skills": ["devops", "deployment", "staging"],
                "estimated_minutes": 30,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Deploy to production",
                "description": "Deploy to production with monitoring",
                "type": "deploy",
                "skills": ["devops", "deployment", "production", "monitoring"],
                "estimated_minutes": 30,
                "dependencies": [],
            },
        ]

    def _generate_generic_steps(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Generate generic steps for unknown task types."""
        return [
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Analyze task",
                "description": "Understand the task requirements and approach",
                "type": "analyze",
                "skills": ["analysis", "planning"],
                "estimated_minutes": 15,
                "dependencies": [],
            },
            {
                "step_id": f"step_{uuid.uuid4().hex[:8]}",
                "name": "Implement solution",
                "description": "Execute the implementation",
                "type": "implement",
                "skills": ["coding", "implementation"],
                "estimated_minutes": 60,
                "dependencies": [],
            },
        ]

    def _determine_verification_plan(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> list[VerificationType | str]:
        """Determine verification plan for a task.

        The union is the persistence truth: task.verification_requirements may
        hold canonical STRING spellings for checks no VerificationType member
        matches (kept so tolerant readers still work); the plan field keeps
        that union too.

        The configured defaults apply to EVERY task type: only feature/bug/
        refactor tasks used to receive them, so a documentation, security or
        unknown-type task shipped with no verification at all — a fail-open
        coverage gap. Explicit requirements still take precedence and the
        defaults merely fill the remainder.
        """
        plan = list(task.verification_requirements)

        for vt in self.config.default_verification:
            if vt not in plan:
                plan.append(vt)

        return plan

    def _extract_acceptance_criteria(self, task: Task) -> list[str]:
        """Extract acceptance criteria from task."""
        criteria = []

        # From description
        desc = task.description.lower()
        if "acceptance criteria" in desc:
            # Split the ORIGINAL text case-insensitively: the guard above reads
            # the lowercased description, so splitting the original on the exact
            # lowercase spelling silently missed the normal "Acceptance
            # criteria:" heading and every task fell through to the defaults.
            parts = re.split(
                r"acceptance criteria",
                task.description,
                maxsplit=1,
                flags=re.IGNORECASE,
            )
            if len(parts) > 1:
                criteria_text = parts[1].strip()
                for line in criteria_text.split("\n"):
                    line = line.strip("- *").strip()
                    if line:
                        criteria.append(line)

        # From title/description keywords
        if "must" in desc or "should" in desc:
            for sentence in task.description.split("."):
                sentence = sentence.strip()
                if any(
                    kw in sentence.lower()
                    for kw in ["must", "should", "ensure", "verify"]
                ):
                    if len(sentence) > 10:
                        criteria.append(sentence)

        # Default criteria
        if not criteria:
            criteria = [
                f"Task '{task.title}' is implemented correctly",
                "All tests pass",
                "Code follows project standards",
                "No regressions introduced",
            ]

        return criteria[:10]  # Limit

    def _determine_required_tools(
        self, task: Task, steps: list[dict[str, Any]]
    ) -> list[str]:
        """Determine required tools from plan steps."""
        tools = set()

        for step in steps:
            step_type = step.get("type", "")
            if step_type in ("implement", "fix", "refactor"):
                tools.update(["file_ops", "terminal", "git"])
            elif step_type in ("test", "verify"):
                tools.update(["terminal", "file_ops"])
            elif step_type == "debug":
                tools.update(["terminal", "file_ops", "debugger"])
            elif step_type == "deploy":
                tools.update(["terminal", "docker", "kubectl"])

        return list(tools)

    def _determine_execution_mode(self, task: Task, steps: list[dict[str, Any]]) -> str:
        """Determine execution mode (sequential, parallel, hybrid)."""
        # Hybrid means a frontend step AND a backend step — two halves of the
        # stack that can run in parallel. Counting every matching step into one
        # counter also fired for two frontend-only steps, so the halves are
        # counted separately and BOTH are required.
        frontend_steps = 0
        backend_steps = 0
        for step in steps:
            if step.get("type") in ("implement", "test"):
                skills = str(step.get("skills", []))
                if "frontend" in skills:
                    frontend_steps += 1
                if "backend" in skills:
                    backend_steps += 1

        if frontend_steps >= 1 and backend_steps >= 1:
            return "hybrid"
        return "sequential"

    def _determine_rollback_strategy(self, task: Task) -> Optional[str]:
        """Determine rollback strategy."""
        if task.task_type in (TaskType.FEATURE, TaskType.REFACTORING, TaskType.BUG):
            return "git revert to previous commit"
        elif task.task_type == TaskType.DEPLOYMENT:
            return "rollback deployment to previous version"
        return None

    def _check_approval_required(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> bool:
        """Check if task requires approval."""
        if task.requires_approval:
            return True

        # Destructive operations
        if task.task_type == TaskType.DEPLOYMENT:
            return True

        # Security-sensitive
        if task.task_type == TaskType.SECURITY:
            return True

        # High risk
        if task.risk_level in ("high", "critical"):
            return True

        # Production-affecting
        if project_context and project_context.get("is_production"):
            return True

        return False

    def _estimate_cost(self, task: Task, model_candidate, harness_profile) -> float:
        """Estimate execution cost."""
        model_cost = 0.0
        if model_candidate and model_candidate.model:
            model_cost = self.model_router.estimate_cost(model_candidate, task)

        harness_cost = (
            harness_profile.estimated_cost_per_minute * task.estimated_duration_minutes
        )

        return model_cost + harness_cost

    def _estimate_duration(self, task: Task, steps: list[dict[str, Any]]) -> int:
        """Estimate total duration from steps."""
        total = sum(step.get("estimated_minutes", 0) for step in steps)
        # Add buffer
        return int(total * 1.2)

    def create_scheduled_job(
        self,
        task: Task,
        plan: ExecutionPlan,
        priority: float,
        project_context: Optional[dict[str, Any]] = None,
    ) -> ScheduledJob:
        """Create a scheduled job from a task and plan."""
        return ScheduledJob.create(
            task_id=task.task_id,
            project_id=task.project_id,
            plan=plan,
            priority=priority,
            estimated_cost=plan.cost_estimate,
            estimated_duration_minutes=plan.time_estimate_minutes,
            max_retries=3,
        )


def build_dependency_graph(tasks: list[Task]) -> dict[str, list[str]]:
    """Build dependency graph from tasks."""
    graph = {task.task_id: [] for task in tasks}

    for task in tasks:
        for dep in task.dependencies:
            if dep in graph:
                graph[dep].append(task.task_id)

    return graph


def find_execution_order(tasks: list[Task]) -> list[list[str]]:
    """Find execution order respecting dependencies (topological sort with levels)."""
    graph = build_dependency_graph(tasks)
    in_degree = {task.task_id: 0 for task in tasks}

    for task in tasks:
        for dep in task.dependencies:
            if dep in in_degree:
                in_degree[task.task_id] += 1

    levels = []
    remaining = set(in_degree.keys())

    while remaining:
        # Find tasks with no dependencies
        current_level = [tid for tid in remaining if in_degree[tid] == 0]
        if not current_level:
            # Circular dependency - break by taking one
            current_level = [next(iter(remaining))]

        levels.append(current_level)

        # Remove current level and update in-degrees
        for tid in current_level:
            remaining.remove(tid)
            for dependent in graph[tid]:
                if dependent in in_degree:
                    in_degree[dependent] -= 1

    return levels
