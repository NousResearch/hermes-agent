"""AutoSchedule Scheduler - main orchestrator for autonomous scheduling."""

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from autoschedule.config.schema import AutoScheduleConfig, load_autoschedule_config
from autoschedule.discovery.project_discovery import ProjectDiscoveryEngine
from autoschedule.execution.tick_runner import TickOutcome, run_tick
from autoschedule.discovery.task_discovery import TaskDiscoveryEngine
from autoschedule.discovery.task_normalization import TaskNormalizer
from autoschedule.intelligence.project_intelligence import ProjectIntelligenceEngine
from autoschedule.intelligence.task_prioritizer import TaskPrioritizer
from autoschedule.recovery.recovery_engine import RecoveryEngine
from autoschedule.intelligence.workload_manager import get_workload_manager
from autoschedule.scheduling.job_planner import (
    JobPlanner,
    build_dependency_graph,
    find_execution_order,
)
from autoschedule.scheduling.job_queue import JobQueue, get_job_queue
from autoschedule.models import (
    Project,
    Task,
    ScheduledJob,
    JobStatus,
    SchedulerCycle,
    TaskStatus,
)

logger = logging.getLogger(__name__)


@dataclass
class SchedulerConfig:
    """Configuration for the scheduler."""

    scan_interval_minutes: int = 15
    planning_interval_minutes: int = 30
    max_concurrent_jobs: int = 4
    max_jobs_per_project: int = 2
    tick_interval_seconds: int = 60


class AutoScheduleScheduler:
    """Main scheduler orchestrator."""

    def __init__(self, config: Optional[SchedulerConfig] = None):
        self.config = config or SchedulerConfig()
        self.autoschedule_config = load_autoschedule_config()

        # Initialize components
        self.project_discovery = ProjectDiscoveryEngine()
        self.task_discovery = TaskDiscoveryEngine()
        self.task_normalizer = TaskNormalizer()
        self.project_intelligence = ProjectIntelligenceEngine()
        self.task_prioritizer = TaskPrioritizer()
        self.workload_manager = get_workload_manager()
        self.job_planner = JobPlanner()
        self.job_queue = get_job_queue()

        # State
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._cycles: list[SchedulerCycle] = []
        self._current_cycle: Optional[SchedulerCycle] = None
        self._shutdown_event = threading.Event()

        # Callbacks
        self._on_job_complete: Optional[Callable[[ScheduledJob], None]] = None
        self._on_job_fail: Optional[Callable[[ScheduledJob, str], None]] = None
        self._on_cycle_complete: Optional[Callable[[SchedulerCycle], None]] = None

    def start(self) -> None:
        """Start the scheduler."""
        with self._lock:
            if self._running:
                logger.warning("Scheduler already running")
                return

            if not self.autoschedule_config.enabled:
                logger.info("AutoSchedule is disabled in config")
                return

            self._running = True
            self._shutdown_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            logger.info("AutoSchedule scheduler started")

    def stop(self, timeout: float = 30.0) -> None:
        """Stop the scheduler."""
        with self._lock:
            if not self._running:
                return

            self._running = False
            self._shutdown_event.set()

            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=timeout)

            logger.info("AutoSchedule scheduler stopped")

    def trigger_scan(self) -> list[Project]:
        """Manually trigger project discovery scan."""
        return self.project_discovery.discover_projects(force_refresh=True)

    def trigger_planning(self) -> SchedulerCycle:
        """Manually trigger a planning cycle."""
        return self._run_planning_cycle()

    def get_status(self) -> dict[str, Any]:
        """Get scheduler status."""
        with self._lock:
            return {
                "running": self._running,
                "enabled": self.autoschedule_config.enabled,
                "mode": self.autoschedule_config.mode,
                "cycles_completed": len(self._cycles),
                "current_cycle": self._current_cycle.cycle_id
                if self._current_cycle
                else None,
                "jobs_pending": self.job_queue.count_jobs(JobStatus.PENDING),
                "jobs_queued": self.job_queue.count_jobs(JobStatus.QUEUED),
                "jobs_running": self.job_queue.count_jobs(JobStatus.RUNNING),
                "jobs_completed": self.job_queue.count_jobs(JobStatus.COMPLETED),
                "jobs_failed": self.job_queue.count_jobs(JobStatus.FAILED),
                "last_cycle": self._cycles[-1].started_at.isoformat()
                if self._cycles
                else None,
            }

    def get_recent_cycles(self, limit: int = 10) -> list[SchedulerCycle]:
        """Get recent scheduler cycles."""
        with self._lock:
            return self._cycles[-limit:]

    def set_callbacks(
        self,
        on_job_complete: Optional[Callable] = None,
        on_job_fail: Optional[Callable] = None,
        on_cycle_complete: Optional[Callable] = None,
    ):
        """Set callback functions."""
        self._on_job_complete = on_job_complete
        self._on_job_fail = on_job_fail
        self._on_cycle_complete = on_cycle_complete

    def _run_loop(self) -> None:
        """Main scheduler loop."""
        last_scan = 0
        last_planning = 0

        while self._running and not self._shutdown_event.is_set():
            # Both interval comparisons measure elapsed time, never a
            # stamp: an NTP step backwards would read the interval
            # negative and defer discovery/planning until wall-clock
            # caught up. monotonic cannot step.
            now = time.monotonic()

            # Check if scan is due
            if now - last_scan >= self.config.scan_interval_minutes * 60:
                try:
                    self._run_discovery_cycle()
                    last_scan = now
                except (OSError, RuntimeError) as e:
                    logger.error(f"Discovery cycle failed: {e}")

            # Check if planning is due
            if now - last_planning >= self.config.planning_interval_minutes * 60:
                try:
                    self._run_planning_cycle()
                    last_planning = now
                except (OSError, RuntimeError) as e:
                    logger.error(f"Planning cycle failed: {e}")

            # Tick - check running jobs, timeouts, etc.
            try:
                self._tick()
            except (OSError, RuntimeError) as e:
                logger.error(f"Scheduler tick failed: {e}")

            # Sleep until next tick
            self._shutdown_event.wait(self.config.tick_interval_seconds)

    def _run_discovery_cycle(self) -> None:
        """Run project discovery and task discovery."""
        logger.info("Running discovery cycle")

        # Discover projects
        projects = self.project_discovery.discover_projects()

        # Discover tasks for each project
        all_tasks = []
        for project in projects:
            try:
                tasks = self.task_discovery.discover_tasks(project)
                all_tasks.extend(tasks)
                project.available_tasks = len(tasks)
            except (OSError, RuntimeError) as e:
                logger.error(f"Task discovery failed for {project.name}: {e}")

        # Normalize and deduplicate tasks
        normalized = self.task_normalizer.normalize_tasks(all_tasks)
        unique_tasks, _dup_groups = self.task_normalizer.deduplicate_tasks(normalized)

        logger.info(
            f"Discovery cycle complete: {len(projects)} projects, "
            f"{len(all_tasks)} raw tasks, {len(unique_tasks)} unique tasks"
        )

    def _run_planning_cycle(self, enqueue: bool = True) -> SchedulerCycle:
        """Run a full planning cycle.

        ``enqueue=False`` plans without touching the durable queue: the dry-run
        preview. Everything before the enqueue step is side-effect free, so the
        two runs differ only in queue writes.
        """
        cycle = SchedulerCycle(
            cycle_id=f"cycle_{uuid.uuid4().hex[:12]}",
            started_at=datetime.now(),
        )

        with self._lock:
            self._current_cycle = cycle

        try:
            logger.info(f"Starting planning cycle {cycle.cycle_id}")

            # 1. Discover projects
            projects = self.project_discovery.discover_projects()
            cycle.projects_scanned = len(projects)

            # 2. Discover tasks
            all_tasks = []
            for project in projects:
                tasks = self.task_discovery.discover_tasks(project)
                all_tasks.extend(tasks)
            cycle.tasks_discovered = len(all_tasks)

            # 3. Normalize and deduplicate
            normalized = self.task_normalizer.normalize_tasks(all_tasks)
            unique_tasks, dup_groups = self.task_normalizer.deduplicate_tasks(
                normalized
            )
            cycle.tasks_normalized = len(unique_tasks)
            cycle.tasks_deduplicated = len(dup_groups)

            # 4. Analyze project intelligence
            for project in projects:
                project.metadata["intelligence"] = (
                    self.project_intelligence.analyze_project(project)
                )

            # 5. Prioritize tasks
            # Build context for prioritization
            task_context = self._build_prioritization_context(projects, unique_tasks)
            prioritized = self.task_prioritizer.prioritize_tasks(
                unique_tasks, task_context
            )

            # 6. Find execution order from the dependency graph
            execution_order = find_execution_order(prioritized)

            # 7. Create plans and schedule jobs
            scheduled_count = 0
            planned_count = 0
            for level in execution_order:
                for task_id in level:
                    task = next((t for t in prioritized if t.task_id == task_id), None)
                    if not task:
                        continue

                    # Check if already scheduled
                    existing = self.job_queue.get_jobs_by_project(task.project_id)
                    if any(j.task_id == task.task_id for j in existing):
                        continue

                    # Check workload capacity
                    project_jobs = self.job_queue.count_jobs(project_id=task.project_id)
                    if project_jobs >= self.config.max_jobs_per_project:
                        continue

                    # Create plan
                    project_context = self._get_project_context(
                        task.project_id, projects
                    )
                    plan = self.job_planner.create_plan(task, project_context)

                    # Calculate priority
                    priority = task.priority_score

                    # Create scheduled job
                    job = self.job_planner.create_scheduled_job(
                        task, plan, priority, project_context
                    )

                    # Check if can schedule
                    can_schedule, reason = self.workload_manager.can_schedule_job(job)
                    if not can_schedule:
                        job.status = JobStatus.BLOCKED
                        job.error = reason
                        logger.debug(f"Job {job.job_id} blocked: {reason}")

                    # Enqueue — a dry run stops here: count what WOULD be queued.
                    if not enqueue:
                        planned_count += 1
                        cycle.jobs_planned += 1
                        continue
                    if self.job_queue.enqueue(job):
                        scheduled_count += 1
                        cycle.jobs_scheduled += 1

            if enqueue:
                cycle.jobs_scheduled = scheduled_count
                logger.info(
                    f"Planning cycle {cycle.cycle_id} complete: {scheduled_count} jobs scheduled"
                )
            else:
                logger.info(
                    f"Dry-run planning cycle {cycle.cycle_id} complete: "
                    f"{planned_count} jobs would be scheduled (no queue writes)"
                )

        except (OSError, RuntimeError) as e:
            logger.error(f"Planning cycle failed: {e}")
            cycle.errors.append(str(e))
            cycle.status = "failed"
        finally:
            cycle.completed_at = datetime.now()
            cycle.total_duration_seconds = (
                cycle.completed_at - cycle.started_at
            ).total_seconds()
            # A failed stay failed: the finally block used to overwrite
            # status="failed" with "completed", so a crashed cycle reported
            # success to every caller (and the cron script exited 0).
            if cycle.status != "failed":
                cycle.status = "completed"

            with self._lock:
                self._cycles.append(cycle)
                self._current_cycle = None

            if self._on_cycle_complete:
                try:
                    self._on_cycle_complete(cycle)
                except (OSError, RuntimeError) as e:
                    logger.error(f"Cycle complete callback failed: {e}")

        return cycle

    def run_cycle(self, dry_run: bool = False) -> Optional[SchedulerCycle]:
        """Run ONE planning cycle now and return it — the explicit entry point.

        This is the seam a scheduled (cron) script job drives:
        ``python -m autoschedule.run_cycle``. ``dry_run=True`` plans without
        queue writes, so an operator can preview what WOULD be scheduled.

        Returns ``None`` when AutoSchedule is disabled by configuration — a
        normal state, not an error (the cron job stays a no-op until enabled).
        """
        if not self.autoschedule_config.enabled:
            logger.info("AutoSchedule disabled by config; planning cycle skipped")
            return None
        return self._run_planning_cycle(enqueue=not dry_run)

    def _recover_stuck_job(self, job: ScheduledJob, elapsed_minutes: float) -> None:
        """Route a stuck RUNNING job through the recovery engine, persisted."""
        reason = (
            f"stuck: running for {elapsed_minutes:.0f} min "
            f"(> 2x estimate of {job.estimated_duration_minutes} min)"
        )
        # Persist the cause on the job itself: the operator must see WHY a
        # RUNNING job left the queue, not just find it in RETRYING.
        job.error = reason
        # Persist the cause BEFORE recovery, in its own guard: update_job below
        # sits inside the try, so a recovery engine that explodes used to leave
        # the queue holding the pre-stuck record — a job stuck RUNNING forever
        # with no trace of why. This write is best-effort; a failing queue write
        # must not also stop the recovery attempt.
        try:
            self.job_queue.update_job(job)
        except Exception:
            logger.exception(f"Persisting stuck job {job.job_id} cause failed")
        try:
            engine = RecoveryEngine()
            context = engine.analyze_failure(job, reason)
            action = engine.determine_recovery(context)
            engine.execute_recovery(context, action)
            self.job_queue.update_job(job)
            logger.warning(
                f"Stuck job {job.job_id} routed to recovery: {action.strategy.value} "
                f"({action.description})"
            )
            if job.status == JobStatus.FAILED:
                self._fire_callback(self._on_job_fail, job, job.error or reason)
        except Exception:
            logger.exception(f"Recovery of stuck job {job.job_id} failed")

    def _tick(self) -> None:
        """Scheduler tick - check running jobs, timeouts, etc."""
        # Check for timed out jobs
        running_jobs = self.job_queue.get_running_jobs()
        for job in running_jobs:
            if job.started_at:
                elapsed = (datetime.now() - job.started_at).total_seconds() / 60
                if elapsed > job.estimated_duration_minutes * 2:  # 2x estimated time
                    logger.warning(
                        f"Job {job.job_id} appears stuck (running for {elapsed:.0f} min)"
                    )
                    # A stuck RUNNING job holds capacity forever until something
                    # moves it: hand it to the recovery engine instead of only
                    # logging (the analysis decides retry vs escalate).
                    self._recover_stuck_job(job, elapsed)

        # Check for jobs that can be promoted from QUEUED to SCHEDULED
        queued_jobs = self.job_queue.get_jobs_by_status(JobStatus.QUEUED)
        for job in queued_jobs:
            can_schedule, _ = self.workload_manager.can_schedule_job(job)
            if can_schedule:
                job.status = JobStatus.SCHEDULED
                self.job_queue.update_job(job)

        # Check for jobs that can be moved to RUNNING
        scheduled_jobs = self.job_queue.get_jobs_by_status(JobStatus.SCHEDULED)
        for job in scheduled_jobs:
            # Try to assign agent
            agents = self.workload_manager.get_available_agents(
                job.plan.required_skills
            )
            if agents:
                agent = agents[0]
                if self.workload_manager.assign_job_to_agent(job, agent.agent_id):
                    job.status = JobStatus.RUNNING
                    job.started_at = datetime.now()
                    job.agent_id = agent.agent_id
                    self.job_queue.update_job(job)
                    logger.info(f"Started job {job.job_id} on agent {agent.name}")

        # Execute one runnable job behind all gates (tick-runner module:
        # capacity → gated execution → verification → recovery).
        self._execute_one_job()

    def _execute_one_job(self) -> Optional[TickOutcome]:
        """Run one queued job per tick; planning_only never executes.

        The runner re-checks every execution gate (allow_shell, capacity) per
        job; this method only adds the scheduler-level mode gate and reports
        the outcome through the existing callbacks.
        """
        if self.autoschedule_config.mode == "planning_only":
            return None
        try:
            outcome = run_tick(
                self.autoschedule_config.execution,
                queue=self.job_queue,
                workload=self.workload_manager,
                project_lookup=self._lookup_project,
            )
            if not outcome.ran:
                logger.debug(f"Tick executed no job: {outcome.reason}")
                return outcome

            logger.info(
                f"Tick ran job {outcome.job_id}: status={outcome.status}"
                + (
                    f", verified={outcome.verified}"
                    if outcome.verified is not None
                    else ""
                )
            )
            job = self.job_queue.get_job(outcome.job_id) if outcome.job_id else None
            if job is not None:
                if job.status == JobStatus.COMPLETED:
                    self._fire_callback(self._on_job_complete, job)
                elif job.status in (JobStatus.FAILED, JobStatus.BLOCKED):
                    self._fire_callback(self._on_job_fail, job, job.error or "")
            return outcome
        except Exception as e:
            # Report the crash as an OUTCOME, not as None: `None` is what the
            # planning_only gate above returns, so a caller could not tell
            # "the policy deliberately did not run" from "the pipeline blew up".
            # Both now take distinct return shapes, so the difference is
            # observable in the return value instead of only in the log.
            logger.exception("Tick execution failed")
            return TickOutcome(ran=False, reason=f"tick execution failed: {e}")

    @staticmethod
    def _fire_callback(callback, *args) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except (OSError, RuntimeError) as e:
            logger.error(f"Callback failed: {e}")

    def _lookup_project(self, job: ScheduledJob):
        for project in self.project_discovery.discover_projects():
            if project.project_id == job.project_id:
                return project
        return None

    def _build_prioritization_context(
        self, projects: list[Project], tasks: list[Task]
    ) -> dict[str, Any]:
        """Build context for task prioritization."""
        # Build dependency counts
        task_map = {t.task_id: t for t in tasks}

        for task in tasks:
            # Count blocked tasks
            blocking = sum(1 for t in tasks if task.task_id in t.dependencies)
            task.metadata["blocking_count"] = blocking

            # Count resolved dependencies
            resolved = sum(
                1
                for dep in task.dependencies
                if dep in task_map and task_map[dep].status == TaskStatus.COMPLETED
            )
            task.metadata["dependencies_resolved"] = resolved

        # Get project priorities
        project_priorities = {p.project_id: p.priority for p in projects}

        return {
            "projects": project_priorities,
        }

    def _get_project_context(
        self, project_id: str, projects: list[Project]
    ) -> Optional[dict[str, Any]]:
        """Get project context for planning."""
        project = next((p for p in projects if p.project_id == project_id), None)
        if not project:
            return None

        return {
            "project_id": project.project_id,
            "project_name": project.name,
            "languages": project.languages,
            "frameworks": project.frameworks,
            "capabilities": project.detected_capabilities,
            "architecture": project.metadata.get("intelligence", {}).get(
                "architecture", {}
            ),
            "constraints": project.metadata.get("intelligence", {}).get(
                "constraints", {}
            ),
            "root_path": project.root_path,
            "repository": project.repository,
        }

    def get_job_status(self, job_id: str) -> Optional[dict[str, Any]]:
        """Get detailed job status."""
        job = self.job_queue.get_job(job_id)
        if not job:
            return None

        return {
            "job_id": job.job_id,
            "task_id": job.task_id,
            "project_id": job.project_id,
            "status": job.status.value,
            "priority": job.priority,
            "agent_id": job.agent_id,
            "model_id": job.model_id,
            "harness_id": job.harness_id,
            "estimated_cost": job.estimated_cost,
            "actual_cost": job.actual_cost,
            "estimated_duration_minutes": job.estimated_duration_minutes,
            "actual_duration_minutes": job.actual_duration_minutes,
            "retry_count": job.retry_count,
            "created_at": job.created_at.isoformat(),
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
            "error": job.error,
            "trace_id": job.trace_id,
        }

    def cancel_job(self, job_id: str) -> bool:
        """Cancel a job."""
        job = self.job_queue.get_job(job_id)
        if not job:
            return False

        if job.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            return False

        job.status = JobStatus.CANCELLED
        job.completed_at = datetime.now()

        # Release agent
        if job.agent_id:
            self.workload_manager.release_job(job_id)

        return self.job_queue.update_job(job)

    def retry_job(self, job_id: str) -> bool:
        """Retry a failed job."""
        job = self.job_queue.get_job(job_id)
        if not job:
            return False

        if job.status not in (JobStatus.FAILED, JobStatus.BLOCKED):
            return False

        if job.retry_count >= job.max_retries:
            logger.warning(f"Job {job_id} exceeded max retries")
            return False

        job.retry_count += 1
        job.status = JobStatus.RETRYING
        job.error = None
        job.execution_state = {}
        job.verification_state = {}

        return self.job_queue.update_job(job)

    def approve_job(self, job_id: str) -> bool:
        """Approve a job requiring approval."""
        job = self.job_queue.get_job(job_id)
        if not job:
            return False

        if job.approval_state != "pending":
            return False

        job.approval_state = "approved"
        job.status = JobStatus.QUEUED
        return self.job_queue.update_job(job)

    def reject_job(self, job_id: str, reason: str = "") -> bool:
        """Reject a job requiring approval."""
        job = self.job_queue.get_job(job_id)
        if not job:
            return False

        if job.approval_state != "pending":
            return False

        job.approval_state = "rejected"
        job.status = JobStatus.CANCELLED
        job.completed_at = datetime.now()
        job.error = reason or "Rejected by user"

        return self.job_queue.update_job(job)


# Global scheduler instance
_scheduler: Optional[AutoScheduleScheduler] = None


def get_scheduler() -> AutoScheduleScheduler:
    """Get or create the global scheduler."""
    global _scheduler
    if _scheduler is None:
        _scheduler = AutoScheduleScheduler()
    return _scheduler
