"""Agent Resolver - selects appropriate agents for tasks."""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from autoschedule.intelligence.workload_manager import get_workload_manager
from autoschedule.models import AgentProfile, AgentType, Task, TaskType

logger = logging.getLogger(__name__)


@dataclass
class AgentResolverConfig:
    """Configuration for agent resolution."""

    prefer_specialized: bool = True
    max_candidates: int = 5
    consider_workload: bool = True
    consider_success_rate: bool = True
    consider_performance_history: bool = True


# Agent type mapping for task types
TASK_TYPE_AGENT_MAP = {
    TaskType.FEATURE: [
        AgentType.CODING,
        AgentType.FULLSTACK,
        AgentType.BACKEND,
        AgentType.FRONTEND,
    ],
    TaskType.BUG: [AgentType.DEBUGGING, AgentType.CODING, AgentType.TESTING],
    TaskType.TECH_DEBT: [AgentType.CODING, AgentType.REFACTORING],
    TaskType.DOCUMENTATION: [AgentType.DOCUMENTATION, AgentType.CODING],
    TaskType.TESTING: [AgentType.TESTING, AgentType.CODING],
    TaskType.REFACTORING: [AgentType.CODING, AgentType.REFACTORING],
    TaskType.SECURITY: [AgentType.SECURITY, AgentType.CODING],
    TaskType.DEPLOYMENT: [AgentType.DEPLOYMENT, AgentType.DEVOPS],
    TaskType.RESEARCH: [AgentType.RESEARCH, AgentType.PLANNER],
}


@dataclass
class AgentCandidate:
    """An agent candidate with scoring."""

    agent: AgentProfile
    score: float
    reasons: list[str] = field(default_factory=list)


class AgentResolver:
    """Selects the best agent for a task."""

    def __init__(self, config: Optional[AgentResolverConfig] = None):
        self.config = config or AgentResolverConfig()
        self.workload_manager = get_workload_manager()

    def resolve_agent(
        self,
        task: Task,
        required_skills: Optional[list[str]] = None,
        project_context: Optional[dict[str, Any]] = None,
    ) -> Optional[AgentCandidate]:
        """Resolve the best agent for a task."""
        # Get candidate agents
        candidates = self._get_candidates(task, required_skills, project_context)

        if not candidates:
            logger.warning(f"No suitable agents found for task {task.task_id}")
            return None

        # Score candidates
        scored = self._score_candidates(candidates, task, project_context)

        # Sort by score
        scored.sort(key=lambda c: c.score, reverse=True)

        # Return top candidate
        best = scored[0]
        logger.info(
            f"Selected agent {best.agent.name} for task {task.task_id} (score: {best.score:.2f})"
        )
        return best

    def _get_candidates(
        self,
        task: Task,
        required_skills: Optional[list[str]] = None,
        project_context: Optional[dict[str, Any]] = None,
    ) -> list[AgentProfile]:
        """Get candidate agents for a task."""
        # Determine preferred agent types
        preferred_types = TASK_TYPE_AGENT_MAP.get(task.task_type, [AgentType.GENERAL])

        candidates = []

        for agent_type in preferred_types:
            agents = self.workload_manager.get_available_agents(
                required_skills=required_skills or [], required_type=agent_type
            )
            candidates.extend(agents)

        # If no specialized agents, try general
        if not candidates and self.config.prefer_specialized:
            general_agents = self.workload_manager.get_available_agents(
                required_skills=required_skills, required_type=AgentType.GENERAL
            )
            candidates.extend(general_agents)

        # Deduplicate
        seen = set()
        unique = []
        for agent in candidates:
            if agent.agent_id not in seen:
                seen.add(agent.agent_id)
                unique.append(agent)

        return unique[: self.config.max_candidates]

    def _score_candidates(
        self,
        candidates: list[AgentProfile],
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
    ) -> list[AgentCandidate]:
        """Score agent candidates."""
        scored = []

        for agent in candidates:
            score = 0.0
            reasons = []

            # Base score from availability
            capacity_ratio = 1.0 - (
                agent.current_jobs / max(1, agent.max_concurrent_jobs)
            )
            score += capacity_ratio * 30
            if capacity_ratio > 0.8:
                reasons.append("High availability")

            # Skill match
            if required_skills := (task.required_skills or []):
                matched = sum(1 for s in required_skills if s in agent.available_skills)
                skill_ratio = matched / len(required_skills)
                score += skill_ratio * 25
                if skill_ratio == 1.0:
                    reasons.append("All required skills matched")
                elif skill_ratio > 0.5:
                    reasons.append(f"{matched}/{len(required_skills)} skills matched")

            # Specialization match
            preferred_types = TASK_TYPE_AGENT_MAP.get(task.task_type, [])
            if agent.type in preferred_types:
                idx = preferred_types.index(agent.type)
                bonus = (len(preferred_types) - idx) * 5
                score += bonus
                reasons.append(
                    f"Specialized for {task.task_type.value} (rank {idx + 1})"
                )

            # Success rate
            if self.config.consider_success_rate:
                score += agent.success_rate * 20
                if agent.success_rate > 0.9:
                    reasons.append(f"High success rate ({agent.success_rate:.0%})")

            # Workload
            if self.config.consider_workload:
                workload_penalty = agent.workload_score / 100.0 * 15
                score -= workload_penalty
                if agent.workload_score < 30:
                    reasons.append("Low current workload")

            # Project familiarity
            if agent.current_project == task.project_id:
                score += 10
                reasons.append("Already working on this project")

            # Performance history
            if self.config.consider_performance_history:
                perf = agent.performance_history.get(task.task_type.value, {})
                avg_duration = perf.get("avg_duration_minutes", 0)
                if avg_duration > 0 and avg_duration < task.estimated_duration_minutes:
                    score += 5
                    reasons.append("Historically faster than estimated")

            scored.append(
                AgentCandidate(agent=agent, score=max(0, score), reasons=reasons)
            )

        return scored

    def get_agent_recommendations(
        self,
        task: Task,
        required_skills: Optional[list[str]] = None,
        project_context: Optional[dict[str, Any]] = None,
        top_n: int = 3,
    ) -> list[AgentCandidate]:
        """Get top N agent recommendations with explanations."""
        candidates = self._get_candidates(task, required_skills, project_context)
        scored = self._score_candidates(candidates, task, project_context)
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_n]

    def explain_selection(self, candidate: AgentCandidate) -> str:
        """Generate human-readable explanation for agent selection."""
        lines = [
            f"Selected Agent: {candidate.agent.name} ({candidate.agent.type.value})",
            f"Score: {candidate.score:.2f}/100",
            "Reasons:",
        ]
        for reason in candidate.reasons:
            lines.append(f"  - {reason}")
        lines.append(
            f"Current Load: {candidate.agent.current_jobs}/{candidate.agent.max_concurrent_jobs}"
        )
        lines.append(f"Success Rate: {candidate.agent.success_rate:.0%}")
        return "\n".join(lines)
