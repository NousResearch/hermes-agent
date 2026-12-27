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
    _assert_vision_requests(load_config(), url, key)


@pytest.mark.parametrize("port,same_url", [(19129, True), (19130, False)])
def test_paired_default_survives_same_named_legacy_row(monkeypatch, port, same_url):
    url = f"http://127.0.0.1:{port}/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", "paired-example")
    save_config({
        "model": {"provider": "custom:studio"},
        "providers": {"studio": {"base_url": url}},
        "custom_providers": [{"name": "studio", "base_url": url if same_url else "http://127.0.0.1:19899/v1"}],
    })
    _assert_vision_requests(load_config(), url, "paired-example")


@pytest.mark.parametrize("port,declared", [(19132, True), (19133, False)])
def test_legacy_row_cannot_supply_an_unpaired_or_unset_key(monkeypatch, port, declared):
    url = f"http://127.0.0.1:{port}/v1"
    other = "http://127.0.0.1:19899/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", url if declared else other)
    monkeypatch.setenv("OPENAI_API_KEY", "other-example")
    monkeypatch.delenv("MISSING_STUDIO_KEY", raising=False)
    row = {"base_url": url}
    if declared:
        row["key_env"] = "MISSING_STUDIO_KEY"
    save_config({
        "model": {"provider": "custom:studio"},
        "providers": {"studio": row},
        "custom_providers": [{"name": "studio", "base_url": other, "api_key": "legacy-example"}],
    })
    _assert_vision_requests(load_config(), url, None)


def test_vision_probe_uses_supplied_snapshot_after_live_edit():
    url = "http://127.0.0.1:19131/v1"

    def config(key):
        return {"model": {"provider": "custom:studio"}, "providers": {"studio": {"base_url": url, "api_key": key}}}

    save_config(config("example-first"))
    saved = load_config()
    save_config(config("example-second"))
    assert load_config()["providers"]["studio"]["api_key"] == "example-second"
    _assert_vision_requests(saved, url, "example-first")


@pytest.mark.parametrize("port,key", [(19134, "current-example"), (19135, None)])
def test_vision_probe_skips_disabled_legacy_twin(port, key):
    url = f"http://127.0.0.1:{port}/v1"
    row = {"name": "studio", "base_url": url}
    save_config({
        "model": {"provider": "custom:studio"},
        "custom_providers": [
            {**row, "enabled": False, "api_key": "retired-example"},
            {**row, "api_key": key} if key else row,
        ],
    })
    saved = load_config()
    _assert_vision_requests(saved, url, key)
    assert saved["custom_providers"][0]["enabled"] is False


@pytest.mark.parametrize("alias,port", [("url", 19136), ("api", 19138), ("baseUrl", 19140)])
@pytest.mark.parametrize("key", ["chosen-example", None])
def test_vision_probe_pairs_legacy_alias_headers_and_key(monkeypatch, alias, port, key):
    url = f"http://127.0.0.1:{port + int(key is None)}/v1"
    monkeypatch.setenv("OLD_STUDIO_KEY", "other-example")
    selected = {"name": "studio", "base_url": url, "extra_headers": {"X-Row": "selected"}}
    if key:
        selected["api_key"] = key
    save_config({
        "model": {"provider": "custom:studio"},
        "custom_providers": [
            {"name": "studio", alias: url, "key_env": "OLD_STUDIO_KEY", "extra_headers": {"X-Row": "old"}},
            selected,
        ],
    })
    _assert_vision_requests(load_config(), url, key, row="selected")


def _assert_vision_requests(saved, url, key, *, row=None):
    seen = []
    expected = f"Bearer {key}" if key else None

    def respond(request):
        seen.append(request.url.path)
        assert request.headers.get("X-Row") == row
        if request.url.port != httpx.URL(url).port or request.headers.get("authorization") != expected:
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
