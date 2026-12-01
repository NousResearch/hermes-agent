"""Model Router - selects the best model for a task."""

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

from autoschedule.models import (
    ModelProfile,
    ModelTier,
    Task,
    TaskType,
    verification_key,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelRouterConfig:
    """Configuration for model routing."""

    prefer_local_for_simple: bool = True
    cost_optimization: bool = True
    fallback_enabled: bool = True
    max_fallback_attempts: int = 3


# Model tier requirements by task type
TASK_TYPE_MODEL_TIER = {
    TaskType.FEATURE: ModelTier.STANDARD,
    TaskType.BUG: ModelTier.STANDARD,
    TaskType.TECH_DEBT: ModelTier.STANDARD,
    TaskType.DOCUMENTATION: ModelTier.FAST_CHEAP,
    TaskType.TESTING: ModelTier.STANDARD,
    TaskType.REFACTORING: ModelTier.ADVANCED,
    TaskType.SECURITY: ModelTier.ADVANCED,
    TaskType.DEPLOYMENT: ModelTier.STANDARD,
    TaskType.RESEARCH: ModelTier.ADVANCED,
}


# Model capabilities
MODEL_CAPABILITIES = {
    "coding": ["coding", "debugging", "refactoring", "code-generation", "code-review"],
    "reasoning": [
        "reasoning",
        "planning",
        "architecture",
        "analysis",
        "problem-solving",
    ],
    "multilingual": ["multilingual", "translation", "localization"],
    "long-context": ["long-context", "large-files", "repository-aware"],
    "tool-use": ["tool-use", "function-calling", "api-integration"],
    "structured-output": ["structured-output", "json-mode", "schema-adherence"],
}


@dataclass
class ModelCandidate:
    """A model candidate with scoring."""

    model: ModelProfile
    score: float
    reasons: list[str] = field(default_factory=list)
    fallback: Optional["ModelCandidate"] = None


class ModelRouter:
    """Routes tasks to the best available model."""

    def __init__(self, config: Optional[ModelRouterConfig] = None):
        self.config = config or ModelRouterConfig()
        self._models: dict[str, ModelProfile] = {}
        self._initialize_models()

    def _initialize_models(self):
        """Initialize known models."""
        # This would typically load from provider registry
        # For now, define some defaults
        self._models = {
            "gpt-4o": ModelProfile(
                model_id="gpt-4o",
                name="GPT-4o",
                provider="openai",
                tier=ModelTier.ADVANCED,
                context_window=128000,
                max_output_tokens=16384,
                cost_per_1k_input=0.005,
                cost_per_1k_output=0.015,
                latency_ms=2000,
                reliability=0.99,
                capabilities=[
                    "coding",
                    "reasoning",
                    "tool-use",
                    "structured-output",
                    "long-context",
                ],
            ),
            "gpt-4o-mini": ModelProfile(
                model_id="gpt-4o-mini",
                name="GPT-4o Mini",
                provider="openai",
                tier=ModelTier.STANDARD,
                context_window=128000,
                max_output_tokens=16384,
                cost_per_1k_input=0.00015,
                cost_per_1k_output=0.0006,
                latency_ms=1000,
                reliability=0.98,
                capabilities=["coding", "reasoning", "tool-use", "structured-output"],
            ),
            "claude-3-5-sonnet": ModelProfile(
                model_id="claude-3-5-sonnet",
                name="Claude 3.5 Sonnet",
                provider="anthropic",
                tier=ModelTier.ADVANCED,
                context_window=200000,
                max_output_tokens=8192,
                cost_per_1k_input=0.003,
                cost_per_1k_output=0.015,
                latency_ms=2500,
                reliability=0.99,
                capabilities=[
                    "coding",
                    "reasoning",
                    "tool-use",
                    "structured-output",
                    "long-context",
                ],
            ),
            "claude-3-5-haiku": ModelProfile(
                model_id="claude-3-5-haiku",
                name="Claude 3.5 Haiku",
                provider="anthropic",
                tier=ModelTier.STANDARD,
                context_window=200000,
                max_output_tokens=8192,
                cost_per_1k_input=0.0008,
                cost_per_1k_output=0.004,
                latency_ms=800,
                reliability=0.98,
                capabilities=[
                    "coding",
                    "reasoning",
                    "tool-use",
                    "structured-output",
                    "long-context",
                ],
            ),
            "gemini-1.5-pro": ModelProfile(
                model_id="gemini-1.5-pro",
                name="Gemini 1.5 Pro",
                provider="google",
                tier=ModelTier.ADVANCED,
                context_window=1000000,
                max_output_tokens=8192,
                cost_per_1k_input=0.00125,
                cost_per_1k_output=0.005,
                latency_ms=3000,
                reliability=0.97,
                capabilities=[
                    "coding",
                    "reasoning",
                    "tool-use",
                    "long-context",
                    "multilingual",
                ],
            ),
            "gemini-1.5-flash": ModelProfile(
                model_id="gemini-1.5-flash",
                name="Gemini 1.5 Flash",
                provider="google",
                tier=ModelTier.STANDARD,
                context_window=1000000,
                max_output_tokens=8192,
                cost_per_1k_input=0.000075,
                cost_per_1k_output=0.0003,
                latency_ms=1000,
                reliability=0.97,
                capabilities=[
                    "coding",
                    "reasoning",
                    "tool-use",
                    "long-context",
                    "multilingual",
                ],
            ),
        }

    def register_model(self, model: ModelProfile) -> None:
        """Register a model."""
        self._models[model.model_id] = model

    def get_model(self, model_id: str) -> Optional[ModelProfile]:
        """Get a model by ID."""
        return self._models.get(model_id)

    def list_models(
        self, tier: Optional[ModelTier] = None, available_only: bool = True
    ) -> list[ModelProfile]:
        """List available models."""
        models = list(self._models.values())
        if available_only:
            models = [m for m in models if m.available]
        if tier:
            models = [m for m in models if m.tier == tier]
        return models

    def route_model(
        self,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
        preferred_model: Optional[str] = None,
    ) -> ModelCandidate:
        """Route a task to the best model."""
        # If preferred model specified and available, use it
        if preferred_model and preferred_model in self._models:
            model = self._models[preferred_model]
            if model.available:
                return ModelCandidate(
                    model=model,
                    score=100.0,
                    reasons=[f"Explicitly requested model: {model.name}"],
                )

        # Determine required tier
        required_tier = TASK_TYPE_MODEL_TIER.get(task.task_type, ModelTier.STANDARD)

        # Get candidate models
        candidates = self._get_candidates(required_tier, task, project_context)

        if not candidates:
            logger.warning(f"No suitable models found for task {task.task_id}")
            # Return a default fallback
            return self._get_fallback_candidate(task)

        # Score candidates
        scored = self._score_candidates(candidates, task, project_context)

        # Sort by score
        scored.sort(key=lambda c: c.score, reverse=True)

        best = scored[0]

        # Set up fallback chain
        if self.config.fallback_enabled and len(scored) > 1:
            best.fallback = scored[1]
            if len(scored) > 2:
                best.fallback.fallback = scored[2]

        logger.info(
            f"Selected model {best.model.name} for task {task.task_id} (score: {best.score:.2f})"
        )
        return best

    def _get_candidates(
        self,
        required_tier: ModelTier,
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
    ) -> list[ModelProfile]:
        """Get candidate models."""
        # Start with models at or above required tier
        tier_order = [
            ModelTier.FAST_CHEAP,
            ModelTier.STANDARD,
            ModelTier.ADVANCED,
            ModelTier.SPECIALIST,
        ]
        required_idx = tier_order.index(required_tier)
        acceptable_tiers = tier_order[required_idx:]

        candidates = [
            m
            for m in self._models.values()
            if m.available and m.tier in acceptable_tiers
        ]

        # Filter by capabilities
        required_caps = self._get_required_capabilities(task)
        if required_caps:
            candidates = [
                m
                for m in candidates
                if any(cap in m.capabilities for cap in required_caps)
            ]

        # Filter by context window needs
        context_needed = self._estimate_context_needed(task, project_context)
        candidates = [m for m in candidates if m.context_window >= context_needed]

        return candidates

    def _get_required_capabilities(self, task: Task) -> list[str]:
        """Get required model capabilities for a task."""
        caps = []

        # Task type capabilities
        if task.task_type in (TaskType.FEATURE, TaskType.BUG, TaskType.REFACTORING):
            caps.append("coding")
        if task.task_type in (TaskType.RESEARCH, TaskType.SECURITY):
            caps.append("reasoning")
        if task.task_type == TaskType.DEPLOYMENT:
            caps.append("tool-use")

        # Verification requirements
        for vr in task.verification_requirements:
            if verification_key(vr) in ("type_check", "lint"):
                caps.append("coding")

        # Project context
        # Large repos need long context
        # (Would need project size info)

        return caps

    def _estimate_context_needed(
        self, task: Task, project_context: Optional[dict[str, Any]] = None
    ) -> int:
        """Estimate required context window."""
        base = 32768  # 32K base

        # Add for large projects
        if project_context:
            repo_size = project_context.get("repo_size_mb", 0)
            if repo_size > 100:
                base = 128000
            elif repo_size > 10:
                base = 64000

        # Add for complex tasks
        if task.complexity >= 7:
            base = max(base, 128000)

        return base

    def _score_candidates(
        self,
        candidates: list[ModelProfile],
        task: Task,
        project_context: Optional[dict[str, Any]] = None,
    ) -> list[ModelCandidate]:
        """Score model candidates."""
        scored = []

        for model in candidates:
            score = 0.0
            reasons = []

            # Capability match
            required_caps = self._get_required_capabilities(task)
            if required_caps:
                matched = sum(1 for cap in required_caps if cap in model.capabilities)
                cap_ratio = matched / len(required_caps)
                score += cap_ratio * 30
                if cap_ratio == 1.0:
                    reasons.append("All required capabilities")

            # Tier appropriateness
            required_tier = TASK_TYPE_MODEL_TIER.get(task.task_type, ModelTier.STANDARD)
            tier_order = [
                ModelTier.FAST_CHEAP,
                ModelTier.STANDARD,
                ModelTier.ADVANCED,
                ModelTier.SPECIALIST,
            ]
            model_idx = tier_order.index(model.tier)
            required_idx = tier_order.index(required_tier)

            if model_idx == required_idx:
                score += 25
                reasons.append(f"Appropriate tier ({model.tier.value})")
            elif model_idx > required_idx:
                score += 15
                reasons.append(f"Higher tier than required ({model.tier.value})")
            else:
                score -= 10
                reasons.append(f"Lower tier than recommended ({model.tier.value})")

            # Cost optimization
            if self.config.cost_optimization:
                cost_score = self._calculate_cost_score(model, task)
                score += cost_score
                if cost_score > 10:
                    reasons.append("Cost-effective choice")

            # Reliability
            score += model.reliability * 20
            if model.reliability > 0.98:
                reasons.append("High reliability")

            # Latency (lower is better)
            latency_score = max(0, 10 - (model.latency_ms / 1000))
            score += latency_score
            if model.latency_ms < 1500:
                reasons.append("Low latency")

            # Context window adequacy
            context_needed = self._estimate_context_needed(task, project_context)
            if model.context_window >= context_needed * 2:
                score += 10
                reasons.append("Ample context window")
            elif model.context_window >= context_needed:
                score += 5

            # Prefer local for simple tasks
            if self.config.prefer_local_for_simple and model.is_local:
                if task.complexity <= 4 and task.task_type in (
                    TaskType.DOCUMENTATION,
                    TaskType.TESTING,
                ):
                    score += 15
                    reasons.append("Local model preferred for simple task")

            scored.append(
                ModelCandidate(model=model, score=max(0, score), reasons=reasons)
            )

        return scored

    def _calculate_cost_score(self, model: ModelProfile, task: Task) -> float:
        """Calculate cost efficiency score."""
        # Estimate tokens
        input_tokens = task.estimated_duration_minutes * 100  # rough estimate
        output_tokens = input_tokens // 4

        cost = (
            input_tokens / 1000 * model.cost_per_1k_input
            + output_tokens / 1000 * model.cost_per_1k_output
        )

        # Normalize: lower cost = higher score
        # Assume max acceptable cost per task is $1.00
        max_cost = 1.00
        if cost <= 0:
            return 15
        return max(0, 15 * (1 - cost / max_cost))

    def _get_fallback_candidate(self, task: Task) -> ModelCandidate:
        """Get a fallback model candidate."""
        # Try to find any available model
        for model in self._models.values():
            if model.available:
                return ModelCandidate(
                    model=model, score=50.0, reasons=["Fallback: any available model"]
                )

        # Absolute fallback
        return ModelCandidate(
            model=ModelProfile(
                model_id="fallback",
                name="Fallback Model",
                provider="unknown",
                tier=ModelTier.STANDARD,
                available=True,
            ),
            score=10.0,
            reasons=["No models available - using fallback"],
        )

    def estimate_cost(self, candidate: ModelCandidate, task: Task) -> float:
        """Estimate cost for running a task with a model."""
        model = candidate.model
        input_tokens = task.estimated_duration_minutes * 100
        output_tokens = input_tokens // 4

        return (
            input_tokens / 1000 * model.cost_per_1k_input
            + output_tokens / 1000 * model.cost_per_1k_output
        )

    def explain_selection(self, candidate: ModelCandidate) -> str:
        """Generate human-readable explanation for model selection."""
        lines = [
            f"Selected Model: {candidate.model.name} ({candidate.model.provider})",
            f"Tier: {candidate.model.tier.value}",
            f"Score: {candidate.score:.2f}/100",
            "Reasons:",
        ]
        for reason in candidate.reasons:
            lines.append(f"  - {reason}")
        lines.append(f"Context Window: {candidate.model.context_window:,} tokens")
        lines.append(
            f"Cost: ${candidate.model.cost_per_1k_input:.6f}/1K in, ${candidate.model.cost_per_1k_output:.6f}/1K out"
        )
        lines.append(f"Latency: ~{candidate.model.latency_ms}ms")
        lines.append(f"Reliability: {candidate.model.reliability:.0%}")

        if candidate.fallback:
            lines.append(f"\nFallback: {candidate.fallback.model.name}")

        return "\n".join(lines)
