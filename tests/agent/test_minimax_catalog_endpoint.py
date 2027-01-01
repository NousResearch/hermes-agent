"""MiniMax discovery must use the catalog endpoint, without changing inference."""
from io import BytesIO

import pytest

from providers import get_provider_profile


@pytest.mark.parametrize(
    "provider,host",
    [("minimax", "api.minimax.io"), ("minimax-oauth", "api.minimax.io"), ("minimax-cn", "api.minimaxi.com")],
)
def test_minimax_discovers_models_on_anthropic_v1_catalog(provider, host, monkeypatch):
    profile = get_provider_profile(provider)
    assert profile is not None
    seen = []

    def catalog(request, **kwargs):
        seen.append(request.full_url)
        return BytesIO(b'{"data":[{"id":"example-chat-model"}]}')

    monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", catalog)
    assert profile.fetch_models(api_key="dummy", base_url=profile.base_url) == ["example-chat-model"]
    assert seen == [f"https://{host}/anthropic/v1/models"]
    assert profile.base_url == f"https://{host}/anthropic"


def test_minimax_custom_catalog_base_is_respected(monkeypatch):
    profile = get_provider_profile("minimax")
    assert profile is not None
    seen = []

    def catalog(request, **kwargs):
        seen.append(request.full_url)
        return BytesIO(b'{"data":[{"id":"example-chat-model"}]}')

    monkeypatch.setattr("hermes_cli.urllib_security.open_credentialed_url", catalog)
    assert profile.fetch_models(api_key="dummy", base_url="https://proxy.example/v1") == ["example-chat-model"]
    assert seen == ["https://proxy.example/v1/models"]


@pytest.mark.parametrize("provider", ("minimax", "minimax-cn", "minimax-oauth"))
def test_minimax_flash_remains_selectable_without_changing_current_default(provider):
    from hermes_cli.models import get_default_model_for_provider, static_catalog

    catalog = static_catalog(provider)
    assert {"MiniMax-M3.1-Flash", "MiniMax-M3", "MiniMax-M2.7"} <= set(catalog)
    assert get_default_model_for_provider(provider) == "MiniMax-M4"
