"""The workload capacity gate — every tick's fail-closed decision.

The 49% line-coverage baseline put this module at 22%, which is the most
dangerous place to be uncovered: ``can_schedule_job`` is the refusal the live
queue showed six times ("No available agents with required skills"), and
``release_job`` is what keeps capacity from leaking after a job finishes or is
recovered. Proven on real profiles and real job objects, not mocked verdicts.
"""

from __future__ import annotations

from autoschedule.intelligence.workload_manager import (
    WorkloadConfig,
    WorkloadManager,
)
from autoschedule.models import (
    AgentProfile,
    ExecutionPlan,
    JobStatus,
    ScheduledJob,
)


def _agent(
    agent_id: str = "agent_1", *, skills=("coding",), max_jobs: int = 2
) -> AgentProfile:
    return AgentProfile(
        agent_id=agent_id,
        name=agent_id,
        available_skills=list(skills),
        max_concurrent_jobs=max_jobs,
        status="available",
    )


def _job(project_id: str = "project_1", *, skills=("coding",)) -> ScheduledJob:
    plan = ExecutionPlan.create(
        task_id="task_1",
        project_id=project_id,
        objective="work",
        required_skills=list(skills),
    )
    return ScheduledJob.create(
        task_id="task_1", project_id=project_id, plan=plan, priority=5.0
    )


def test_can_schedule_refuses_without_matching_agents():
    manager = WorkloadManager()
    manager.register_agent(_agent(skills=("documentation",)))

    can, reason = manager.can_schedule_job(_job())

    assert can is False
    assert reason == "No available agents with required skills"


def test_can_schedule_accepts_with_a_matching_agent():
    manager = WorkloadManager()
    manager.register_agent(_agent())

    can, reason = manager.can_schedule_job(_job())

    assert can is True
    assert reason == ""


def test_global_concurrent_limit_refuses():
    manager = WorkloadManager(WorkloadConfig(max_concurrent_jobs=1))
    manager.register_agent(_agent())
    running = _job()
    running.status = JobStatus.RUNNING
    manager.assign_job_to_agent(running, "agent_1")
    manager._jobs[running.job_id].status = JobStatus.RUNNING

    can, reason = manager.can_schedule_job(_job())

    assert can is False
    assert "Global concurrent job limit" in reason


def test_project_limit_refuses():
    manager = WorkloadManager(WorkloadConfig(max_jobs_per_project=1))
    manager.register_agent(_agent())
    manager.assign_job_to_agent(_job(), "agent_1")

    can, reason = manager.can_schedule_job(_job(project_id="project_1"))

    assert can is False
    assert "Project job limit" in reason
    # A different project is still fine: the limit is per-project, not global.
    can_other, _ = manager.can_schedule_job(_job(project_id="project_2"))
    assert can_other is True


def test_assign_fails_at_agent_capacity_and_unknown_agent():
    manager = WorkloadManager()
    single = _agent(max_jobs=1)
    manager.register_agent(single)
    assert manager.assign_job_to_agent(_job(), "agent_1") is True

    # Agent is at its own cap now.
    assert manager.assign_job_to_agent(_job(), "agent_1") is False
    # Unknown agent is a refusal, never a silent no-op.
    assert manager.assign_job_to_agent(_job(), "nobody") is False


def test_assign_records_the_assignment_on_job_and_agent():
    manager = WorkloadManager()
    manager.register_agent(_agent())
    job = _job()

    assert manager.assign_job_to_agent(job, "agent_1") is True

    assert job.agent_id == "agent_1"
    assert manager._agents["agent_1"].current_jobs == 1
    assert manager._project_job_counts["project_1"] == 1


def test_release_frees_the_capacity_it_consumed():
    manager = WorkloadManager()
    manager.register_agent(_agent())
    job = _job()
    manager.assign_job_to_agent(job, "agent_1")
    before = manager._agents["agent_1"].current_jobs

    manager.release_job(job.job_id)

    # Capacity is returned: a released job that kept its slot would leak and
    # eventually refuse everything (the stuck-job rot this subsystem prevents).
    assert manager._agents["agent_1"].current_jobs == before - 1
    assert manager._project_job_counts["project_1"] == 0


def test_release_of_unknown_job_is_a_noop_not_a_crash():
    manager = WorkloadManager()
    manager.register_agent(_agent())

    manager.release_job("job_does_not_exist")

    assert manager._agents["agent_1"].current_jobs == 0


def test_available_agents_skip_unavailable_and_busy():
    manager = WorkloadManager()
    manager.register_agent(_agent("free_one"))
    busy = _agent("busy_one")
    busy.current_jobs = busy.max_concurrent_jobs
    manager.register_agent(busy)
    offline = _agent("offline_one")
    offline.status = "offline"
    manager.register_agent(offline)

    available = manager.get_available_agents(["coding"])

    assert [a.agent_id for a in available] == ["free_one"]
