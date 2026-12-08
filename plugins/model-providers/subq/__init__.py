"""SubQ provider profile.

SubQ serves two model families:

* SubQ Snap (``subq-snap-*``) is a Decisions API model (``POST /v1/systemone``)
  and is not a chat model, so it is deliberately absent from the chat catalog.
* SubQ Savant (``subq-savant-*``) is an OpenAI-compatible chat model with a
  4M-token context and always-on reasoning. It accepts reasoning efforts
  ``low``, ``high`` and ``max`` (``medium``/``none`` return HTTP 400) and
  requires temperature to be ``1`` or omitted, so Hermes omits the field.
"""

from providers import register_provider
from providers.base import OMIT_TEMPERATURE, ProviderProfile

_SAVANT_PREFIX = "subq-savant"
_SAVANT_EFFORTS = ("low", "high", "max")


class SubQProfile(ProviderProfile):
    def default_reasoning_config(self, model: str | None = None) -> dict | None:
        """Savant always reasons; use its documented default instead of Hermes' ``medium``."""
        if model and model.lower().startswith(_SAVANT_PREFIX):
            return {"reasoning_effort": "high"}
        return None

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        if model and model.lower().startswith(_SAVANT_PREFIX):
            return _SAVANT_EFFORTS
        return ()

    def setup_reasoning_efforts(self, model: str) -> tuple[str, ...]:
        return self.supported_reasoning_efforts(model) or ()


subq = SubQProfile(
    name="subq",
    aliases=("subquadratic",),
    display_name="SubQ",
    description="SubQ Savant (long-context reasoning model)",
    signup_url="https://console.subq.ai",
    env_vars=("SUBQ_API_KEY",),
    base_url="https://api.subq.ai/v1",
    fallback_models=("subq-savant-1.4",),
    fixed_temperature=OMIT_TEMPERATURE,
    model_capabilities={
        "subq-savant-1.4": {
            "context_window": 4_000_000,
            "supports_tools": True,
            "supports_reasoning": True,
            "unsupported_params": ["temperature"],
        }
    },
)

register_provider(subq)
