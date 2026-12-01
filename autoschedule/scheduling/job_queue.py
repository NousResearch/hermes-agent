"""Job Queue - durable queue for scheduled jobs."""

import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from autoschedule.models import ScheduledJob, JobStatus
from autoschedule.paths import active_home_key, hermes_subpath

logger = logging.getLogger(__name__)


@dataclass
class JobQueueConfig:
    """Configuration for job queue.

    ``db_path=None`` (default) resolves to ``<active Hermes home>/autoschedule/jobs.db``
    via :func:`autoschedule.paths.hermes_subpath`; a configured absolute path wins.
    """

    db_path: Optional[str] = None
    max_queue_size: int = 10000
    retention_days: int = 30


class JobQueue:
    """Durable job queue with SQLite persistence."""

    def __init__(self, config: Optional[JobQueueConfig] = None):
        self.config = config or JobQueueConfig()
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self):
        """Initialize the database."""
        db_path = hermes_subpath(self.config.db_path, "autoschedule/jobs.db")
        db_path.parent.mkdir(parents=True, exist_ok=True)

        with self._get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    project_id TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    priority REAL NOT NULL,
                    status TEXT NOT NULL,
                    agent_id TEXT,
                    model_id TEXT,
                    harness_id TEXT,
                    dependencies_json TEXT NOT NULL,
                    estimated_cost REAL NOT NULL,
                    estimated_duration_minutes INTEGER NOT NULL,
                    actual_cost REAL NOT NULL DEFAULT 0,
                    actual_duration_minutes INTEGER NOT NULL DEFAULT 0,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    max_retries INTEGER NOT NULL DEFAULT 3,
                    execution_state_json TEXT NOT NULL DEFAULT '{}',
                    verification_state_json TEXT NOT NULL DEFAULT '{}',
                    approval_state TEXT,
                    logs_json TEXT NOT NULL DEFAULT '[]',
                    artifacts_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    completed_at TEXT,
                    error TEXT,
                    trace_id TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_jobs_project ON jobs(project_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_jobs_priority ON jobs(priority DESC)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at)
            """)
            conn.commit()

    @contextmanager
    def _get_connection(self):
        """Get database connection."""
        db_path = hermes_subpath(self.config.db_path, "autoschedule/jobs.db")
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def enqueue(self, job: ScheduledJob) -> bool:
        """Add a job to the queue."""
        with self._lock:
            with self._get_connection() as conn:
                try:
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            job_id, task_id, project_id, plan_json, priority, status,
                            agent_id, model_id, harness_id, dependencies_json,
                            estimated_cost, estimated_duration_minutes, actual_cost,
                            actual_duration_minutes, retry_count, max_retries,
                            execution_state_json, verification_state_json, approval_state,
                            logs_json, artifacts_json, created_at, started_at,
                            completed_at, error, trace_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                        (
                            job.job_id,
                            job.task_id,
                            job.project_id,
                            json.dumps(job.plan.__dict__, default=str),
                            job.priority,
                            job.status.value,
                            job.agent_id,
                            job.model_id,
                            job.harness_id,
                            json.dumps(job.dependencies),
                            job.estimated_cost,
                            job.estimated_duration_minutes,
                            job.actual_cost,
                            job.actual_duration_minutes,
                            job.retry_count,
                            job.max_retries,
                            json.dumps(job.execution_state),
                            json.dumps(job.verification_state),
                            job.approval_state,
                            json.dumps(job.logs),
                            json.dumps(job.artifacts),
                            job.created_at.isoformat(),
                            job.started_at.isoformat() if job.started_at else None,
                            job.completed_at.isoformat() if job.completed_at else None,
                            job.error,
                            job.trace_id,
                        ),
                    )
                    conn.commit()
                    logger.debug(f"Enqueued job {job.job_id}")
                    return True
                except sqlite3.IntegrityError:
                    logger.warning(f"Job {job.job_id} already exists")
                    return False

    def dequeue(
        self, status: JobStatus = JobStatus.QUEUED, limit: int = 10
    ) -> list[ScheduledJob]:
        """Dequeue jobs with given status, ordered by priority."""
        with self._lock:
            with self._get_connection() as conn:
                rows = conn.execute(
                    """
                    SELECT * FROM jobs
                    WHERE status = ?
                    ORDER BY priority DESC, created_at ASC
                    LIMIT ?
                """,
                    (status.value, limit),
                ).fetchall()

                jobs = []
                for row in rows:
                    job = self._row_to_job(row)
                    jobs.append(job)

                return jobs

    def update_job(self, job: ScheduledJob) -> bool:
        """Update a job in the queue."""
        with self._lock:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    """
                    UPDATE jobs SET
                        task_id = ?, project_id = ?, plan_json = ?, priority = ?, status = ?,
                        agent_id = ?, model_id = ?, harness_id = ?, dependencies_json = ?,
                        estimated_cost = ?, estimated_duration_minutes = ?,
                        actual_cost = ?, actual_duration_minutes = ?,
                        retry_count = ?, max_retries = ?,
                        execution_state_json = ?, verification_state_json = ?,
                        approval_state = ?, logs_json = ?, artifacts_json = ?,
                        started_at = ?, completed_at = ?, error = ?
                    WHERE job_id = ?
                """,
                    (
                        job.task_id,
                        job.project_id,
                        json.dumps(job.plan.__dict__, default=str),
                        job.priority,
                        job.status.value,
                        job.agent_id,
                        job.model_id,
                        job.harness_id,
                        json.dumps(job.dependencies),
                        job.estimated_cost,
                        job.estimated_duration_minutes,
                        job.actual_cost,
                        job.actual_duration_minutes,
                        job.retry_count,
                        job.max_retries,
                        json.dumps(job.execution_state),
                        json.dumps(job.verification_state),
                        job.approval_state,
                        json.dumps(job.logs),
                        json.dumps(job.artifacts),
                        job.started_at.isoformat() if job.started_at else None,
                        job.completed_at.isoformat() if job.completed_at else None,
                        job.error,
                        job.job_id,
                    ),
                )
                conn.commit()
                return cursor.rowcount > 0

    def get_job(self, job_id: str) -> Optional[ScheduledJob]:
        """Get a job by ID."""
        with self._lock:
            with self._get_connection() as conn:
                row = conn.execute(
                    "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row:
                    return self._row_to_job(row)
                return None

    def list_recent(self, limit: int = 20) -> list[ScheduledJob]:
        """Recent jobs across ALL statuses, priority first — the operator view.

        Deliberately unfiltered: a queue's interesting state is often the
        BLOCKED/FAILED tail the runnable-only queries never return.
        """
        with self._lock:
            with self._get_connection() as conn:
                rows = conn.execute(
                    """
                        SELECT * FROM jobs
                        ORDER BY priority DESC, created_at ASC
                        LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [self._row_to_job(row) for row in rows]

    def get_jobs_by_status(self, status: JobStatus) -> list[ScheduledJob]:
        """Get all jobs with a given status."""
        with self._lock:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE status = ?", (status.value,)
                ).fetchall()
                return [self._row_to_job(row) for row in rows]

    def get_jobs_by_project(self, project_id: str) -> list[ScheduledJob]:
        """Get all jobs for a project."""
        with self._lock:
            with self._get_connection() as conn:
                rows = conn.execute(
                    "SELECT * FROM jobs WHERE project_id = ?", (project_id,)
                ).fetchall()
                return [self._row_to_job(row) for row in rows]

    def get_next_job(self) -> Optional[ScheduledJob]:
        """The next runnable job: highest-priority PENDING/QUEUED/RETRYING.

        RETRYING counts as runnable so the scheduler tick re-picks a job the
        recovery engine marked for another attempt.
        """
        with self._lock:
            with self._get_connection() as conn:
                row = conn.execute(
                    """
                        SELECT * FROM jobs
                        WHERE status IN (?, ?, ?)
                        ORDER BY priority DESC, created_at ASC
                        LIMIT 1
                    """,
                    (
                        JobStatus.PENDING.value,
                        JobStatus.QUEUED.value,
                        JobStatus.RETRYING.value,
                    ),
                ).fetchone()
                return self._row_to_job(row) if row else None

    def get_pending_jobs(
        self, project_id: Optional[str] = None, limit: int = 100
    ) -> list[ScheduledJob]:
        """Get pending jobs ordered by priority."""
        with self._lock:
            with self._get_connection() as conn:
                if project_id:
                    rows = conn.execute(
                        """
                        SELECT * FROM jobs
                        WHERE status IN (?, ?) AND project_id = ?
                        ORDER BY priority DESC, created_at ASC
                        LIMIT ?
                    """,
                        (
                            JobStatus.PENDING.value,
                            JobStatus.QUEUED.value,
                            project_id,
                            limit,
                        ),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT * FROM jobs
                        WHERE status IN (?, ?)
                        ORDER BY priority DESC, created_at ASC
                        LIMIT ?
                    """,
                        (JobStatus.PENDING.value, JobStatus.QUEUED.value, limit),
                    ).fetchall()

                return [self._row_to_job(row) for row in rows]

    def get_running_jobs(self) -> list[ScheduledJob]:
        """Get all running jobs."""
        return self.get_jobs_by_status(JobStatus.RUNNING)

    def count_jobs(
        self, status: Optional[JobStatus] = None, project_id: Optional[str] = None
    ) -> int:
        """Count jobs."""
        with self._lock:
            with self._get_connection() as conn:
                query = "SELECT COUNT(*) FROM jobs"
                params = []
                conditions = []

                if status:
                    conditions.append("status = ?")
                    params.append(status.value)
                if project_id:
                    conditions.append("project_id = ?")
                    params.append(project_id)

                if conditions:
                    query += " WHERE " + " AND ".join(conditions)

                return conn.execute(query, params).fetchone()[0]

    def cleanup_old_jobs(self) -> int:
        """Remove completed jobs older than retention period."""
        with self._lock:
            with self._get_connection() as conn:
                cutoff = datetime.now().timestamp() - (
                    self.config.retention_days * 86400
                )
                cursor = conn.execute(
                    """
                    DELETE FROM jobs
                    WHERE status IN (?, ?, ?, ?)
                    AND completed_at < ?
                """,
                    (
                        JobStatus.COMPLETED.value,
                        JobStatus.FAILED.value,
                        JobStatus.CANCELLED.value,
                        JobStatus.BLOCKED.value,
                        datetime.fromtimestamp(cutoff).isoformat(),
                    ),
                )
                conn.commit()
                return cursor.rowcount

    def _row_to_job(self, row: sqlite3.Row) -> ScheduledJob:
        """Convert database row to ScheduledJob."""
        plan_data = json.loads(row["plan_json"])
        # Reconstruct ExecutionPlan (simplified)
        from autoschedule.models import ExecutionPlan

        plan = ExecutionPlan(**plan_data)

        return ScheduledJob(
            job_id=row["job_id"],
            task_id=row["task_id"],
            project_id=row["project_id"],
            plan=plan,
            priority=row["priority"],
            status=JobStatus(row["status"]),
            agent_id=row["agent_id"],
            model_id=row["model_id"],
            harness_id=row["harness_id"],
            dependencies=json.loads(row["dependencies_json"]),
            estimated_cost=row["estimated_cost"],
            estimated_duration_minutes=row["estimated_duration_minutes"],
            actual_cost=row["actual_cost"],
            actual_duration_minutes=row["actual_duration_minutes"],
            retry_count=row["retry_count"],
            max_retries=row["max_retries"],
            execution_state=json.loads(row["execution_state_json"]),
            verification_state=json.loads(row["verification_state_json"]),
            approval_state=row["approval_state"],
            logs=json.loads(row["logs_json"]),
            artifacts=json.loads(row["artifacts_json"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            started_at=datetime.fromisoformat(row["started_at"])
            if row["started_at"]
            else None,
            completed_at=datetime.fromisoformat(row["completed_at"])
            if row["completed_at"]
            else None,
            error=row["error"],
            trace_id=row["trace_id"],
        )


# Job queue instances — one per resolved Hermes home (see get_job_queue).
_job_queues_by_home: dict[Path, JobQueue] = {}
_job_queues_lock = threading.RLock()
# Legacy single-slot fallback for an unresolvable home.
_job_queue: Optional[JobQueue] = None


def get_job_queue() -> JobQueue:
    """Get or create the job queue for the ACTIVE Hermes home.

    Keyed by resolved home like the plugin managers (hermes_cli.plugins): a
    single plain global made every profile in a multiplexed process write into
    the FIRST home's database — including the wrong profile's jobs — and left a
    stale path behind after a profile switch.
    """
    global _job_queue
    key = active_home_key()
    if key is not None:
        with _job_queues_lock:
            queue = _job_queues_by_home.get(key)
            if queue is None:
                queue = JobQueue()
                _job_queues_by_home[key] = queue
            return queue
    # Unresolvable home (pathological): keep the legacy single-slot fallback.
    with _job_queues_lock:
        if _job_queue is None:
            _job_queue = JobQueue()
        return _job_queue
