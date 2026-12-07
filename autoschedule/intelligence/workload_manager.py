"""Workload Manager - tracks agent load, active jobs, resources, and concurrency."""

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from autoschedule.config.schema import ExecutionConfig, load_autoschedule_config
from autoschedule.models import (
    AgentProfile,
    AgentType,
    ScheduledJob,
    JobStatus,
    WorkloadSnapshot,
    ModelProfile,
    ModelTier,
)
from autoschedule.paths import active_home_key

logger = logging.getLogger(__name__)


@dataclass
class WorkloadConfig:
    """Configuration for workload management."""

    max_concurrent_jobs: int = 4
    max_jobs_per_project: int = 2
    max_jobs_per_agent: int = 3
    agent_heartbeat_timeout_seconds: int = 300
    workload_rebalance_interval_seconds: int = 60


class WorkloadManager:
    """Manages workload distribution across agents and projects."""

    def __init__(self, config: Optional[WorkloadConfig] = None):
        self.config = config or WorkloadConfig()
        self._agents: dict[str, AgentProfile] = {}
        self._jobs: dict[str, ScheduledJob] = {}
        self._project_job_counts: dict[str, int] = {}
        self._lock = threading.RLock()
        # Monotonic reading: the pair with rebalance_workload()'s `now`
        # measures an interval, and time.time() can step backwards.
        self._last_rebalance = time.monotonic()

    def register_agent(self, agent: AgentProfile) -> None:
        """Register an agent."""
        with self._lock:
            self._agents[agent.agent_id] = agent
            logger.info(f"Registered agent: {agent.name} ({agent.agent_id})")

    def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent."""
        with self._lock:
            if agent_id in self._agents:
                del self._agents[agent_id]
                logger.info(f"Unregistered agent: {agent_id}")

    def update_agent_heartbeat(self, agent_id: str) -> None:
        """Update agent last seen time."""
        with self._lock:
            if agent_id in self._agents:
                self._agents[agent_id].estimated_available_at = (
                    datetime.now()
                    + timedelta(seconds=self.config.agent_heartbeat_timeout_seconds)
                )

    def get_available_agents(
        self,
        required_skills: Optional[list[str]] = None,
        required_type: Optional[AgentType] = None,
    ) -> list[AgentProfile]:
        """Get agents available for work."""
        with self._lock:
            available = []

            for agent in self._agents.values():
                # Check if agent is online
                if agent.status == "offline":
                    continue

                # Check heartbeat
                if agent.estimated_available_at:
                    if datetime.now() > agent.estimated_available_at:
                        agent.status = "offline"
                        continue

                # Check capacity
                if agent.current_jobs >= agent.max_concurrent_jobs:
                    continue

                # Check skills
                if required_skills:
                    if not all(
                        skill in agent.available_skills for skill in required_skills
                    ):
                        continue

                # Check type
                if required_type and agent.type != required_type:
                    continue

                available.append(agent)

            # Sort by workload (least loaded first)
            available.sort(key=lambda a: a.workload_score)
            return available

    def assign_job_to_agent(self, job: ScheduledJob, agent_id: str) -> bool:
        """Assign a job to an agent."""
        with self._lock:
            if agent_id not in self._agents:
                return False

            agent = self._agents[agent_id]
            if agent.current_jobs >= agent.max_concurrent_jobs:
                return False

            # Check project limit
            project_count = self._project_job_counts.get(job.project_id, 0)
            if project_count >= self.config.max_jobs_per_project:
                return False

            # Assign
            job.agent_id = agent_id
            agent.current_jobs += 1
            agent.current_project = job.project_id
            agent.workload_score = self._calculate_workload_score(agent)

            self._project_job_counts[job.project_id] = project_count + 1
            self._jobs[job.job_id] = job

            logger.info(f"Assigned job {job.job_id} to agent {agent.name}")
            return True

    def release_job(self, job_id: str) -> None:
        """Release a job from an agent."""
        with self._lock:
            if job_id not in self._jobs:
                return

            job = self._jobs[job_id]
            if job.agent_id and job.agent_id in self._agents:
                agent = self._agents[job.agent_id]
                agent.current_jobs = max(0, agent.current_jobs - 1)
                agent.workload_score = self._calculate_workload_score(agent)

                if agent.current_jobs == 0:
                    agent.current_project = None
                    agent.estimated_available_at = datetime.now()

            project_count = self._project_job_counts.get(job.project_id, 0)
            self._project_job_counts[job.project_id] = max(0, project_count - 1)

            del self._jobs[job_id]

    def get_workload_snapshot(self) -> WorkloadSnapshot:
        """Get current workload snapshot."""
        with self._lock:
            running_jobs = [
                j for j in self._jobs.values() if j.status == JobStatus.RUNNING
            ]
            queued_jobs = [
                j
                for j in self._jobs.values()
                if j.status in (JobStatus.QUEUED, JobStatus.SCHEDULED)
            ]
            blocked_jobs = [
                j for j in self._jobs.values() if j.status == JobStatus.BLOCKED
            ]
            failed_jobs = [
                j for j in self._jobs.values() if j.status == JobStatus.FAILED
            ]

            available_agents = [
                a for a in self._agents.values() if a.status == "available"
            ]
            total_capacity = sum(a.max_concurrent_jobs for a in available_agents)
            current_load = sum(a.current_jobs for a in available_agents)

            return WorkloadSnapshot(
                timestamp=datetime.now(),
                active_projects=len(self._project_job_counts),
                pending_tasks=len(queued_jobs),
                scheduled_tasks=len(queued_jobs),
                running_jobs=len(running_jobs),
                blocked_jobs=len(blocked_jobs),
                failed_jobs=len(failed_jobs),
                available_agents=len(available_agents),
                total_agent_capacity=total_capacity,
                current_agent_workload=current_load / total_capacity
                if total_capacity > 0
                else 0.0,
                model_availability={},  # Would be populated from model registry
                provider_quotas={},
                token_budget_remaining=0.0,
                cost_budget_remaining={},
            )

    def can_schedule_job(self, job: ScheduledJob) -> tuple[bool, str]:
        """Check if a job can be scheduled given current workload."""
        with self._lock:
            # Check global limit
            running_count = sum(
                1 for j in self._jobs.values() if j.status == JobStatus.RUNNING
            )
            if running_count >= self.config.max_concurrent_jobs:
                return (
                    False,
                    f"Global concurrent job limit reached ({self.config.max_concurrent_jobs})",
                )

            # Check project limit
            project_count = self._project_job_counts.get(job.project_id, 0)
            if project_count >= self.config.max_jobs_per_project:
                return (
                    False,
                    f"Project job limit reached ({self.config.max_jobs_per_project})",
                )

            # Check if suitable agent exists
            agents = self.get_available_agents(job.plan.required_skills)
            if not agents:
                return False, "No available agents with required skills"

            return True, ""

    def rebalance_workload(self) -> dict[str, Any]:
        """Rebalance workload across agents."""
        with self._lock:
            # Measured interval (too soon / due), not a stored instant.
            now = time.monotonic()
            if (
                now - self._last_rebalance
                < self.config.workload_rebalance_interval_seconds
            ):
                return {"rebalanced": False, "reason": "Too soon since last rebalance"}

            self._last_rebalance = now

            # Identify overloaded agents
            overloaded = [
                a
                for a in self._agents.values()
                if a.current_jobs > a.max_concurrent_jobs * 0.8
            ]

            # Identify underloaded agents
            underloaded = [
                a
                for a in self._agents.values()
                if a.current_jobs < a.max_concurrent_jobs * 0.3
                and a.status == "available"
            ]

            rebalanced = 0
            # Could implement job migration here

            return {
                "rebalanced": rebalanced > 0,
                "overloaded_agents": len(overloaded),
                "underloaded_agents": len(underloaded),
                "jobs_migrated": rebalanced,
            }

    def _calculate_workload_score(self, agent: AgentProfile) -> float:
        """Calculate workload score for an agent (0-100)."""
        if agent.max_concurrent_jobs == 0:
            return 0.0

        base_score = (agent.current_jobs / agent.max_concurrent_jobs) * 100

        # Adjust for job complexity
        # (Would need job details to calculate properly)

        return min(100.0, base_score)

    def get_agent_status(self, agent_id: str) -> Optional[dict[str, Any]]:
        """Get detailed agent status."""
        with self._lock:
            if agent_id not in self._agents:
                return None

            agent = self._agents[agent_id]
            return {
                "agent_id": agent.agent_id,
                "name": agent.name,
                "type": agent.type.value,
                "status": agent.status,
                "current_jobs": agent.current_jobs,
                "max_concurrent_jobs": agent.max_concurrent_jobs,
                "workload_score": agent.workload_score,
                "available_skills": agent.available_skills,
                "current_project": agent.current_project,
                "estimated_available_at": agent.estimated_available_at.isoformat()
                if agent.estimated_available_at
                else None,
                "success_rate": agent.success_rate,
            }

    def get_project_workload(self, project_id: str) -> dict[str, Any]:
        """Get workload for a specific project."""
        with self._lock:
            project_jobs = [
                j for j in self._jobs.values() if j.project_id == project_id
            ]

            return {
                "project_id": project_id,
                "total_jobs": len(project_jobs),
                "running": sum(
                    1 for j in project_jobs if j.status == JobStatus.RUNNING
                ),
                "queued": sum(
                    1
                    for j in project_jobs
                    if j.status in (JobStatus.QUEUED, JobStatus.SCHEDULED)
                ),
                "blocked": sum(
                    1 for j in project_jobs if j.status == JobStatus.BLOCKED
                ),
                "completed": sum(
                    1 for j in project_jobs if j.status == JobStatus.COMPLETED
                ),
                "failed": sum(1 for j in project_jobs if j.status == JobStatus.FAILED),
                "limit": self.config.max_jobs_per_project,
                "utilization": len(project_jobs) / self.config.max_jobs_per_project
                if self.config.max_jobs_per_project > 0
                else 0,
            }

    def estimate_wait_time(self, job: ScheduledJob) -> Optional[timedelta]:
        """Estimate how long a job will wait before execution."""
        with self._lock:
            # Check if can run now
            can_run, _ = self.can_schedule_job(job)
            if can_run:
                return timedelta(0)

            # Estimate based on queue
            queued_jobs = [
                j
                for j in self._jobs.values()
                if j.status in (JobStatus.QUEUED, JobStatus.SCHEDULED)
                and j.priority >= job.priority
            ]

            if not queued_jobs:
                return None

            # Average job duration * queue position
            avg_duration = 30 * 60  # 30 minutes default
            position = len(queued_jobs)
            return timedelta(
                seconds=avg_duration
                * position
                / max(1, self.config.max_concurrent_jobs)
            )


# Workload manager instances — one per resolved Hermes home (see get_workload_manager).
_workload_managers_by_home: dict[Path, WorkloadManager] = {}
_workload_managers_lock = threading.RLock()
# Legacy single-slot fallback for an unresolvable home.
_workload_manager: Optional[WorkloadManager] = None


def get_workload_manager() -> WorkloadManager:
    """Get or create the workload manager for the ACTIVE Hermes home.

    Agent capacity and running jobs are per-profile state: one plain global let
    a multiplexed process charge profile A's jobs against profile B's capacity
    (and left another profile's agents visible to a scheduling decision).
    Keyed like the plugin managers and the AutoSchedule job queue.
    """
    global _workload_manager
    key = active_home_key()
    if key is not None:
        with _workload_managers_lock:
            manager = _workload_managers_by_home.get(key)
            if manager is None:
                manager = WorkloadManager()
                _workload_managers_by_home[key] = manager
            return manager
    # Unresolvable home (pathological): keep the legacy single-slot fallback.
    with _workload_managers_lock:
        if _workload_manager is None:
            _workload_manager = WorkloadManager()
        return _workload_manager
