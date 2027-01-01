"""StepFun provider profile.

Step-3.7-flash (the documented reasoning-capable StepFun family) takes a top-level
``reasoning_effort`` (low/medium/high) on the Chat Completions wire, so an explicit
Hermes reasoning setting is forwarded there. An unset effort stays unset and other
StepFun model families are left untouched.
"""

from typing import Any

from agent.reasoning_effort import clamp_effort
from providers import register_provider
from providers.base import ProviderProfile

#: Levels StepFun's top-level ``reasoning_effort`` accepts.
_STEPFUN_EFFORTS: tuple[str, ...] = ("low", "medium", "high")

#: StepFun model families documented to accept ``reasoning_effort``. Only the
#: ``step-3.7`` family is documented today (``step-3.7-flash`` in
#: ``hermes_cli/models_catalog_static.py``); a model name alone never implies wire
#: compatibility, so an undocumented family is left alone until it is listed here.
_REASONING_EFFORT_FAMILIES: tuple[str, ...] = ("step-3.7",)


def _requested_effort(reasoning_config: object) -> str | None:
    """The caller's explicit effort, or None (absent, malformed, or disabled)."""
    if not isinstance(reasoning_config, dict) or reasoning_config.get("enabled") is False:
        return None
    return str(reasoning_config.get("effort") or "").strip().lower() or None


def _model_supports_reasoning_effort(model: str | None) -> bool:
    """True only for the documented StepFun families that accept ``reasoning_effort``.

    Queries the bare model id so a vendor prefix (``stepfun/step-3.7-flash``) still
    resolves, and requires the family at a token boundary so ``step-13.7-flash`` and
    ``step-3.70-flash`` never match.
    """
    name = (model or "").strip().lower().rsplit("/", 1)[-1]
    return any(name == family or name.startswith(f"{family}-") for family in _REASONING_EFFORT_FAMILIES)


class StepFunProfile(ProviderProfile):
    """StepFun Step Plan — top-level ``reasoning_effort`` for documented families."""

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Forward an explicit effort as top-level ``reasoning_effort``.

        Levels are clamped onto StepFun's low/medium/high. Unset, disabled and
        ``none`` send nothing: no effort is invented, so an unconfigured user keeps
        the server default.
        """
        if not _model_supports_reasoning_effort(model):
            return {}, {}
        effort = _requested_effort(reasoning_config)
        if effort is None or effort == "none":
            return {}, {}
        clamped = clamp_effort(effort, _STEPFUN_EFFORTS)
        if clamped not in _STEPFUN_EFFORTS:
            return {}, {}
        return {}, {"reasoning_effort": clamped}


stepfun = StepFunProfile(
    name="stepfun",
    aliases=("step", "stepfun-coding-plan"),
    default_aux_model="step-3.5-flash",
    env_vars=("STEPFUN_API_KEY",),
    base_url="https://api.stepfun.ai/step_plan/v1",
    relay_aware_catalog=True,  # its fetcher reads model.base_url via resolve_api_key_provider_credentials
)

register_provider(stepfun)
