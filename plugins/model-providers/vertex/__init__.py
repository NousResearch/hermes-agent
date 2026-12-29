"""Google Vertex AI provider profile: Gemini via the native ``generateContent`` API, other Model Garden
models via Google Cloud's OpenAI-compatible ``…/endpoints/openapi``.

Auth is OAuth2 (service-account JSON or ADC), not a static key: ``agent/vertex_adapter.py``
mints ``(token, base_url)`` and the token is passed as ``api_key``. ``auth_type="vertex"``
keeps it out of the api_key provider path so a credentials-file path is never mistaken for a key.

The native client belongs to the Google plugin's ``gemini`` profile, reached through the provider
registry. Without a version of it that accepts Vertex OAuth tokens
(``ProviderProfile.supports_vertex_oauth_bearer``), Gemini uses the OpenAI-compatible endpoint as well.
"""

from typing import Any

from agent.gemini_urls import is_native_gemini_base_url
from providers import register_provider
from providers.base import ProviderProfile


def _native_route(base_url: str | None, model: str | None) -> tuple[ProviderProfile | None, str]:
    """``(gemini profile, native base)`` when *model* runs on the native API, else ``(None, base)``. The base
    is re-derived like the client's, so a stale one cannot pair one wire's body with the other's client."""
    # Lazy: provider discovery runs at every start, and the adapter imports google-auth.
    from agent.vertex_adapter import vertex_base_url_for_model, vertex_gemini_profile

    base = vertex_base_url_for_model(base_url, model)
    return (vertex_gemini_profile() if is_native_gemini_base_url(base) else None), base


class VertexProfile(ProviderProfile):
    """Vertex AI: on a native Gemini base, client and request shape come from the ``gemini`` profile."""

    def create_client(self, **client_kwargs: Any) -> Any:
        """The ``gemini`` profile's client on a native base; None (the standard OpenAI client) otherwise.
        The caller has already picked the base with ``vertex_base_url_for_model``."""
        if not is_native_gemini_base_url(str(client_kwargs.get("base_url") or "")):
            return None
        from agent.vertex_adapter import vertex_gemini_profile

        gemini = vertex_gemini_profile()
        return gemini.create_client(**client_kwargs) if gemini is not None else None

    def implicit_max_output_tokens(self, *, model: str | None = None, base_url: str = "") -> int | None:
        """The native client sends ``maxOutputTokens`` even when ``max_tokens`` is unset."""
        gemini, base = _native_route(base_url, model)
        return gemini.implicit_max_output_tokens(model=model, base_url=base) if gemini is not None else None

    def build_extra_body(self, *, session_id: str | None = None, **context: Any) -> dict[str, Any]:
        """Native base: the ``gemini`` profile's body. OpenAI-compatible: ``extra_body.google.thinking_config``."""
        gemini, base = _native_route(context.get("base_url"), context.get("model"))
        if gemini is not None:
            return gemini.build_extra_body(session_id=session_id, **{**context, "base_url": base})
        from agent.gemini_model_family import build_gemini_thinking_config, snake_case_gemini_thinking_config
        from agent.reasoning_effort import gemini_top_thinking_level

        raw = build_gemini_thinking_config(context.get("model") or "", context.get("reasoning_config"))
        raw = gemini_top_thinking_level(context.get("model"), context.get("reasoning_config"), raw) if raw else raw
        thinking_config = snake_case_gemini_thinking_config(raw) if raw else None
        return {"extra_body": {"google": {"thinking_config": thinking_config}}} if thinking_config else {}


vertex = VertexProfile(
    name="vertex", aliases=("google-vertex", "vertex-ai", "gcp-vertex", "vertexai"), api_mode="chat_completions",
    env_vars=(),  # OAuth2 via service account / ADC — not a static key env var
    base_url="https://aiplatform.googleapis.com",  # real base_url computed at runtime
    auth_type="vertex", default_aux_model="google/gemini-3.6-flash",
    models_dev_id="google-vertex",
    supports_model_listing=False,  # no /models route; setup ships a curated list
    strict_client=True,  # a native client that fails to build must not become an OpenAI client on the native base
)

register_provider(vertex)
