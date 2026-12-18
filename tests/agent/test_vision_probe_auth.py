"""Exercise the saved named route through fingerprinting and repeated vision lookups."""

import json
from unittest.mock import patch

import httpx
import pytest

from agent.image_routing import _lookup_supports_vision
from hermes_cli.config import load_config, save_config
from hermes_constants import get_hermes_home


@pytest.mark.parametrize("port,credential,legacy", [
    (19120, "key_env", None), (19121, "key_env", "other"), (19128, "key_env", "studio"),
    (19122, "api_key_env", None), (19123, "api_key_env", "other"),
    (19124, "pool", None), (19125, "pool", "other"),
    (19126, "paired_default", None), (19127, "paired_default", "other"),
])
def test_named_vision_probe_keeps_own_credential(monkeypatch, port, credential, legacy):
    url = f"http://127.0.0.1:{port}/v1"
    key = "example-local-value"
    row = {"base_url": url}
    if credential == "paired_default":
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        monkeypatch.setenv("OPENAI_API_KEY", key)
    elif credential == "pool":
        pool = [{"id": "k1", "label": "primary", "auth_type": "api_key", "priority": 0,
                 "source": "manual", "access_token": key, "base_url": url}]
        (get_hermes_home() / "auth.json").write_text(json.dumps({
            "version": 1, "providers": {}, "credential_pool": {"studio": pool},
        }), encoding="utf-8")
    else:
        monkeypatch.setenv("LOCAL_VISION_KEY", key)
        row[credential] = "LOCAL_VISION_KEY"
    cfg = {"model": {"provider": "custom:studio"}, "providers": {"studio": row}}
    if legacy:
        cfg["custom_providers"] = [{"name": legacy, "base_url": url, "api_key": "other-account"}]
    save_config(cfg)
    saved = load_config()
    seen = []

    def respond(request):
        seen.append(request.url.path)
        if request.headers.get("authorization") != f"Bearer {key}":
            return httpx.Response(401)
        if request.url.path in ("/api/tags", "/api/show"):
            return httpx.Response(200, json={"models": [], "capabilities": ["vision"]})
        return httpx.Response(404)

    client = httpx.Client
    with patch("agent.models_dev.get_model_capabilities", return_value=None), \
         patch("httpx.Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)):
        for _ in range(2):
            assert _lookup_supports_vision("custom:studio", "some-model", saved) is True
    assert "/api/tags" in seen and seen.count("/api/show") == 2
