"""Auxiliary ``vertex`` clients: native Gemini when the Google plugin can take the token, else OpenAI-compatible."""

from __future__ import annotations

import pytest
from openai import AsyncOpenAI, OpenAI

from agent.auxiliary_client import resolve_provider_client
from tests.fakes.gemini_profile import FakeNativeClient, install_gemini_plugin

_ROOT = "https://aiplatform.googleapis.com/v1beta1/projects/my-gcp-project/locations/global"
_NATIVE, _OPENAPI = f"{_ROOT}/publishers/google", f"{_ROOT}/endpoints/openapi"


@pytest.fixture(autouse=True)
def _vertex_credentials(monkeypatch):
    import agent.vertex_adapter as va

    monkeypatch.setattr(va, "has_vertex_credentials", lambda: True)
    monkeypatch.setattr(va, "get_vertex_config",
                        lambda: ("ya29.token", va.build_vertex_base_url("my-gcp-project", "global")))


@pytest.mark.parametrize("model", ["google/gemini-3.1-pro-preview", "gemini-3.1-pro-preview", None])
def test_gemini_uses_the_plugin_client_on_the_native_base(monkeypatch, model):
    install_gemini_plugin(monkeypatch, "capable")
    client, resolved = resolve_provider_client("vertex", model)
    assert isinstance(client, FakeNativeClient)
    assert (client.api_key, client.base_url) == ("ya29.token", _NATIVE)
    assert "gemini" in resolved


@pytest.mark.parametrize("plugin", ["legacy", "absent"])
@pytest.mark.parametrize("async_mode,client_type", [(False, OpenAI), (True, AsyncOpenAI)])
def test_gemini_stays_openai_compatible_without_a_capable_plugin(monkeypatch, plugin, async_mode, client_type):
    install_gemini_plugin(monkeypatch, plugin)
    client, model = resolve_provider_client("vertex", "google/gemini-3.1-pro-preview", async_mode=async_mode)
    assert isinstance(client, client_type)
    assert client.api_key == "ya29.token"
    assert str(client.base_url).rstrip("/") == _OPENAPI
    assert model == "google/gemini-3.1-pro-preview"


@pytest.mark.parametrize("plugin", ["capable", "legacy", "absent"])
def test_other_model_garden_models_are_always_openai_compatible(monkeypatch, plugin):
    install_gemini_plugin(monkeypatch, plugin)
    client, _ = resolve_provider_client("vertex", "meta/llama-4-maverick")
    assert isinstance(client, OpenAI)
    assert str(client.base_url).rstrip("/") == _OPENAPI
