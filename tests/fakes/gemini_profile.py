"""Stand-in for the Google plugin's ``gemini`` profile, which core only reaches through the provider registry."""

from __future__ import annotations

from typing import Any

from providers.base import ProviderProfile


class FakeNativeClient:
    """What ``GeminiProfile.create_client`` returned, with the kwargs core passed."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs, self.api_key, self.base_url = kwargs, kwargs.get("api_key"), kwargs.get("base_url")


class LegacyGeminiProfile(ProviderProfile):
    """A Google plugin from before ``supports_vertex_oauth_bearer``. As the released one did, it takes any
    native base and calls ``.strip()`` on the key, so a callable key is an AttributeError."""

    def create_client(self, **client_kwargs: Any) -> Any:
        client_kwargs["api_key"].strip()
        return FakeNativeClient(**client_kwargs)


class CapableGeminiProfile(ProviderProfile):
    supports_vertex_oauth_bearer: bool = True

    def create_client(self, **client_kwargs: Any) -> Any:
        return FakeNativeClient(**client_kwargs)

    def build_extra_body(self, *, session_id: str | None = None, **context: Any) -> dict[str, Any]:
        return {"thinking_config": {"native": context["base_url"]}}

    def implicit_max_output_tokens(self, *, model: str | None = None, base_url: str = "") -> int | None:
        return 65_535


GEMINI_PLUGINS = {"capable": CapableGeminiProfile, "legacy": LegacyGeminiProfile, "absent": None}


def install_gemini_plugin(monkeypatch, kind: str) -> None:
    """Make ``get_provider_profile("gemini")`` answer as with a *kind* Google plugin installed."""
    import providers

    providers.get_provider_profile("vertex")  # finish discovery first, or it would run over the patched registry
    if (profile := GEMINI_PLUGINS[kind]) is None:
        monkeypatch.delitem(providers._REGISTRY, "gemini", raising=False)
    else:
        monkeypatch.setitem(providers._REGISTRY, "gemini", profile(name="gemini", strict_client=True))
