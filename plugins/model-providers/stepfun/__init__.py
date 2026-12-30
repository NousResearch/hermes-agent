"""StepFun provider profile.

Step-3.7-flash (and later reasoning-capable StepFun models) take a top-level
``reasoning_effort`` (low/medium/high) on the Chat Completions wire. An unset
effort on a main-loop turn is filled with ``medium`` (like the custom / Nous /
OpenRouter profiles) so the model does not silently stay at the server's low
default. Non-reasoning StepFun models are left untouched.
"""

from typing import Any

from agent.reasoning_effort import STEPFUN_EFFORTS, clamp_effort, requested_effort
from providers import register_provider
from providers.base import ProviderProfile


def _model_supports_reasoning_effort(model: str | None) -> bool:
    """Return True for StepFun models that accept reasoning_effort.

    Currently step-3.7-flash and any later ``step-3.7*`` or ``*reasoning*`` model.
    """
    m = (model or "").strip().lower()
    if not m:
        return False
    # Anchor on the ``step-3.7`` token (not a bare ``3.7`` substring) so an
    # unrelated version string like ``step-13.7`` does not match.
    return "step-3.7" in m or "reasoning" in m


class StepFunProfile(ProviderProfile):
    """StepFun Step Plan — top-level ``reasoning_effort`` for capable models."""

    def default_reasoning_config(self, model: str | None = None) -> dict | None:
        """Unset effort on a main-loop turn: ``medium`` (StepFun's server default is low).

        Auxiliary calls never take this default, so an unset aux call sends no effort.
        """
        if not _model_supports_reasoning_effort(model):
            return None
        return {"enabled": True, "effort": "medium"}

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if not _model_supports_reasoning_effort(model):
            return {}, {}
        effort = requested_effort(reasoning_config)
        # No effort (aux call with nothing configured) or deliberately disabled:
        # omit reasoning_effort and let the server default apply.
        if effort is None or effort == "none":
            return {}, {}
        clamped = clamp_effort(effort, STEPFUN_EFFORTS)
        return {}, {"reasoning_effort": clamped if clamped in STEPFUN_EFFORTS else "medium"}


stepfun = StepFunProfile(
    name="stepfun",
    aliases=("step", "stepfun-coding-plan"),
    default_aux_model="step-3.7-flash",
    env_vars=("STEPFUN_API_KEY",),
    base_url="https://api.stepfun.ai/step_plan/v1",
    relay_aware_catalog=True,  # its fetcher reads model.base_url via resolve_api_key_provider_credentials
)

register_provider(stepfun)
