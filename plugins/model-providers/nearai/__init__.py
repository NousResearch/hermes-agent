"""NEAR AI Cloud provider profile.

NEAR AI Cloud is an OpenAI-compatible gateway. The models NEAR AI serves
itself (``owned_by: nearai``) and the ones it lists as attested third-party
deployments run inside TEEs; frontier models from Anthropic, OpenAI, Google
and others are relayed to their own vendors. Hermes does not verify any
attestation — it talks to the gateway like any OpenAI-compatible endpoint.
The live catalog at ``https://cloud-api.near.ai/v1/models`` is public (no
key required) and follows the standard ``{"data": [{"id": ...}]}`` shape,
but it is a *product* catalog rather than a chat catalog: alongside the chat
models it lists an image generator, an ASR model, an embedding model, a
reranker, a PII filter, and classifiers that emit decisions rather than text.
The base ``fetch_models`` keeps only
``m["id"]`` and so cannot tell them apart, which puts a diffusion model in the
``hermes model`` picker — hence the override below.
"""

import json
import logging
import urllib.request

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

# Below this, an entry is a utility rather than something you can hold a
# conversation with (whisper-large-v3 is 448). The smallest real chat model in
# the catalog has 16384.
_MIN_CHAT_CONTEXT = 8192

# A declared output ceiling below this marks a utility too. openai/privacy-filter
# advertises text→text with a 128000 window, so the context floor misses it, but
# like the ASR, embedding and reranker entries it caps output at 1024. The
# smallest declared ceiling on a real chat model is 8192. Entries that omit
# ``max_output_length`` are not judged by it.
_MIN_CHAT_OUTPUT = 4096


def _is_chat_model(m: dict) -> bool:
    """Whether a catalog entry is usable as a chat model.

    Driven by the catalog's own per-model metadata rather than an id denylist,
    so new non-chat products are excluded the day they appear:
    ``input_modalities`` drops audio-only ASR, ``output_modalities`` drops the
    image generator, the embedding model and the decision classifiers, and the
    context and output floors drop the remaining utilities.
    """
    inputs = m.get("input_modalities") or []
    outputs = m.get("output_modalities") or []
    if "text" not in inputs or "text" not in outputs:
        return False
    if (m.get("context_length") or 0) < _MIN_CHAT_CONTEXT:
        return False
    max_output = m.get("max_output_length")
    if isinstance(max_output, int) and max_output < _MIN_CHAT_OUTPUT:
        return False
    # ponytail: rerankers advertise text→text like a chat model and carry a
    # normal context window. The output floor catches the current one, but
    # ``max_output_length`` is optional in the catalog, so the id check stays.
    # Widen if NEAR AI ships another scoring model that this misses.
    return "reranker" not in m.get("id", "").lower()


def _chat_ids(items) -> list[str]:
    """Ids of the chat models in a ``/models`` payload."""
    if not isinstance(items, list):
        return []
    return [
        m["id"]
        for m in items
        if isinstance(m, dict) and "id" in m and _is_chat_model(m)
    ]


class NearAIProfile(ProviderProfile):
    """NEAR AI Cloud — filters the product catalog down to chat models."""

    def fetch_models(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 8.0,
    ) -> list[str] | None:
        """Same endpoint and auth rules as ``ProviderProfile.fetch_models``
        (#47009), then keep only the chat models.

        A caller ``base_url`` that differs from this profile's default (a
        proxy or a ``NEAR_AI_BASE_URL`` override) is used as
        ``base_url + "/models"``; otherwise the profile's own catalog URL.
        Bearer auth is sent when ``api_key`` is given.
        """
        if not self.supports_model_listing:
            return None
        caller_base = (base_url or "").strip()
        custom_base = bool(caller_base) and (
            caller_base.rstrip("/") != (self.base_url or "").rstrip("/")
        )
        if custom_base:
            url = caller_base.rstrip("/") + "/models"
        else:
            url = (self.models_url or "").strip() or (
                (self.base_url or "").rstrip("/") + "/models"
            )

        try:
            from hermes_cli.urllib_security import open_credentialed_url
            from hermes_cli.version_info import hermes_user_agent

            req = urllib.request.Request(url)
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            req.add_header("Accept", "application/json")
            req.add_header("User-Agent", hermes_user_agent())
            for k, v in self.default_headers.items():
                req.add_header(k, v)
            with open_credentialed_url(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
            items = data if isinstance(data, list) else data.get("data", [])
            return _chat_ids(items)
        except Exception as exc:
            # Fail soft: None sends the picker to the curated list.
            logger.debug("fetch_models(%s): %s", self.name, exc, exc_info=True)
            return None


nearai = NearAIProfile(
    name="nearai",
    aliases=("near-ai", "near"),
    display_name="NEAR AI",
    description="NEAR AI Cloud — OpenAI-compatible gateway, NEAR-hosted and attested models in TEEs, others relayed",
    signup_url="https://cloud.near.ai",
    env_vars=("NEAR_AI_API_KEY", "NEAR_AI_BASE_URL"),
    base_url="https://cloud-api.near.ai/v1",
    auth_type="api_key",
    # Catalog spans providers with different output ceilings — let each
    # upstream apply its own cap rather than flattening them here.
    default_max_tokens=None,
    # API-shape flag, not a per-model capability: the gateway is OpenAI Chat
    # Completions, so it accepts images inside tool-result messages. Whether a
    # given catalog model can actually see them stays a model-level question,
    # resolved by agent/image_routing.py from the model catalog or an explicit
    # ``providers.nearai.models.<model>.supports_vision`` override.
    supports_vision=True,
    # Resolved against this provider's own catalog (see
    # auxiliary_client._get_aux_model_for_provider) — the id is sent to
    # cloud-api.near.ai, so no separate OpenAI key is involved.
    #
    # Hard constraints, all from how the field is actually consumed:
    #   - multimodal: resolve_provider_client() fills an unset model from this
    #     field on the vision path too (is_vision=True), so a text-only pick
    #     ships the image to a model that cannot see it. Rules out the cheaper
    #     openai/gpt-5-mini, which reports input_modalities=["text"].
    #   - 1M context: context compaction feeds a whole conversation through
    #     this model, and a mid-tier ceiling turns compaction into truncation.
    #   - served by NEAR AI itself (owned_by "nearai"): compaction and image
    #     analysis send conversation content, and a relayed model (Anthropic,
    #     OpenAI, Google ...) would forward it to another vendor that the user
    #     did not pick as their main model.
    #
    # z-ai/glm-5.3-flash is the cheapest catalog entry that clears all three
    # (as of the 2026-12-08 catalog). Re-check when the catalog rotates: NEAR
    # AI retires model ids (google/gemini-2.5-flash was dropped in December
    # 2026).
    default_aux_model="z-ai/glm-5.3-flash",
    # Not fallback-only despite the field name: nearai is absent from
    # models.py::_LIVE_FIRST_PICKER_PROVIDERS, so these are merged *ahead* of
    # the live catalog and lead the `hermes model` picker even on a successful
    # fetch. That is the intent — the live catalog's own order buries the
    # agentic models — so this list must stay a hand-picked front page, ordered
    # best-first, not a grab bag.
    fallback_models=(
        "anthropic/claude-sonnet-5",
        "openai/gpt-6-sol",
        "google/gemini-3.8-flash",
        "moonshotai/kimi-k2.6",
        "z-ai/glm-5.3",
        "Qwen/Qwen3.8-27B",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    ),
)

register_provider(nearai)
