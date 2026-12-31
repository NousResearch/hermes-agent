"""Desktop provider import with synthetic catalogs and the test runner's isolated home."""

import json
from contextlib import contextmanager

import httpx
import pytest
from fastapi import HTTPException

from hermes_cli.provider_import import ProviderImport, fetch_catalog, plan_import
from hermes_cli.web_routers import config_env

KEY = "sk-example-only"
ROOT = "https://example.org/proxy"
CATALOG = [
    {"id": "text", "supported_endpoint_types": ["openai", "openai-response"]},
    {"id": "messages", "supported_endpoint_types": ["anthropic"]},
    {"id": "generate", "supported_endpoint_types": ["gemini"]},
    {"id": "image", "supported_endpoint_types": ["image-generation"]},
    {"id": "../other", "supported_endpoint_types": ["gemini"]},
    {"id": "unknown"},
]


def draft(root=ROOT):
    return ProviderImport(base_url=root, api_key=KEY, protocols=[
        "openai-chat", "openai-responses", "anthropic-messages", "gemini-generate-content",
    ])


def test_capabilities_determine_membership_and_native_roots():
    from agent.transports import get_transport
    from hermes_cli.runtime_provider import _parse_api_mode

    plans = plan_import(draft(), CATALOG)
    assert [(p.api_mode, p.base_url, p.models) for p in plans] == [
        ("chat_completions", ROOT + "/v1", ["text"]),
        ("codex_responses", ROOT + "/v1", ["text"]),
        ("anthropic_messages", ROOT, ["messages"]),
        ("gemini_generate_content", ROOT + "/v1beta", ["generate"]),
    ]
    for p in plans:
        assert p.api_key == KEY and not p.discover_models and not p.make_default
        assert _parse_api_mode(p.api_mode) == p.api_mode
        assert get_transport(p.api_mode) is not None


@pytest.mark.parametrize("address", ["http://example.org", "https://x@y", ROOT + "#x", ROOT + "?key=x", ROOT + "/%2F"])
def test_bad_addresses_fail_before_fetch(address, monkeypatch):
    monkeypatch.setattr(httpx, "stream", lambda *a, **kw: pytest.fail("unexpected network"))
    with pytest.raises(HTTPException) as error:
        fetch_catalog(draft(address))
    assert error.value.status_code == 400


def test_no_inference_or_discovery_redirect(monkeypatch):
    @contextmanager
    def redirect(method, url, **kwargs):
        assert (method, url) == ("GET", ROOT + "/v1/models")
        assert kwargs["headers"]["Authorization"] == "Bearer " + KEY
        assert kwargs["follow_redirects"] is False
        yield httpx.Response(302, headers={"Location": "https://other.invalid"}, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "stream", redirect)
    with pytest.raises(HTTPException) as error:
        fetch_catalog(draft())
    assert error.value.status_code == 502 and KEY not in error.value.detail


def test_import_does_not_replace_defaults_or_existing_keys(monkeypatch):
    from hermes_cli.config import load_config
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(config_env, "fetch_catalog", lambda _: CATALOG)
    previous = load_config().get("model")
    result = config_env.import_custom_endpoints(draft())
    assert len(result["names"]) == 4 and KEY not in json.dumps(result)
    saved = load_config()
    assert saved.get("model") == previous
    for p in plan_import(draft(), CATALOG):
        row = saved["providers"][p.id]
        assert row["key_env"] and row["api_mode"] == p.api_mode
        assert row["base_url"] == p.base_url
    home = get_hermes_home()
    assert KEY not in (home / "config.yaml").read_text()
    before = (home / ".env").read_bytes()
    assert KEY.encode() in before
    retry = draft()
    retry.api_key = type(retry.api_key)("sk-other")
    with pytest.raises(HTTPException) as error:
        config_env.import_custom_endpoints(retry)
    assert error.value.status_code == 409
    assert (home / ".env").read_bytes() == before


def test_no_inferred_compatibility():
    with pytest.raises(HTTPException) as error:
        plan_import(draft(), [{"id": "gpt-test"}, {"id": "video", "supported_endpoint_types": ["openai-video"]}])
    assert error.value.status_code == 422


def test_failed_batch_removes_only_new_secrets(monkeypatch):
    from hermes_cli.config import get_env_value, save_env_value
    from hermes_cli.config_secret_refs import dashboard_endpoint_key_env

    save_env_value("HERMES_PROVIDER_EXAMPLE", "keep")
    monkeypatch.setattr(config_env, "fetch_catalog", lambda _: CATALOG)

    def stop(_):
        raise RuntimeError("write failed")

    monkeypatch.setattr(config_env, "save_config", stop)
    with pytest.raises(RuntimeError, match="write failed"):
        config_env.import_custom_endpoints(draft())
    for p in plan_import(draft(), CATALOG):
        assert not get_env_value(dashboard_endpoint_key_env({}, p.id))
    assert get_env_value("HERMES_PROVIDER_EXAMPLE") == "keep"


def test_native_gemini_fails_closed_without_google_plugin(monkeypatch):
    from agent.transports.chat_completions import native_gateway_client

    monkeypatch.setattr("providers.get_provider_profile", lambda _: None)
    with pytest.raises(RuntimeError, match="Google plugin"):
        native_gateway_client(base_url=ROOT + "/v1beta", api_key=KEY)
