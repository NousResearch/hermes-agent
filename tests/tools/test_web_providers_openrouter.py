"""Tests for the OpenRouter Web Search provider (plugins/web/openrouter/).

Covers:
- OpenRouterWebSearchProvider.is_available() — cheap, profile-scoped env probe
- search() happy paths — JSON response, fenced JSON, annotation enrichment,
  url_citation annotation fallback, top-level citations fallback, empty results
- search() request payload — model, openrouter:web_search tool spec, tool_choice,
  engine, max_results clamping, search_context_size, allowed/excluded domains,
  OPENROUTER_BASE_URL override, attribution headers
- search() error paths — missing OPENROUTER_API_KEY, invalid engine / context size,
  HTTP error, request error, malformed JSON body, HTTP 200 error envelope
- Opt-in / non-autodetect invariant with tools.web_tools:
  OPENROUTER_API_KEY alone must NOT auto-select openrouter or light check_web_api_key()
  when keyless_fallback is disabled; explicit web.backend / web.search_backend MUST.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx


def _mock_resp(json_data, status_code: int = 200) -> MagicMock:
    m = MagicMock()
    m.status_code = status_code
    m.json.return_value = json_data
    m.raise_for_status = MagicMock()
    return m


def _chat_payload(content: str = "", annotations=None, citations=None) -> dict:
    msg: dict = {"role": "assistant", "content": content}
    if annotations is not None:
        msg["annotations"] = annotations
    payload: dict = {"choices": [{"index": 0, "message": msg}]}
    if citations is not None:
        payload["citations"] = citations
    return payload


class TestOpenRouterProviderIdentityAndAvailability:
    def test_identity_and_capabilities(self):
        from plugins.web.openrouter.provider import OpenRouterWebSearchProvider

        p = OpenRouterWebSearchProvider()
        assert p.name == "openrouter"
        assert p.display_name == "OpenRouter Web Search"
        assert p.supports_search() is True
        assert p.supports_extract() is False

    def test_is_available_tracks_openrouter_api_key(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "")
        assert mod.OpenRouterWebSearchProvider().is_available() is False

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        assert mod.OpenRouterWebSearchProvider().is_available() is True

    def test_setup_schema_reuses_openrouter_key(self):
        from plugins.web.openrouter.provider import OpenRouterWebSearchProvider

        schema = OpenRouterWebSearchProvider().get_setup_schema()
        assert schema["name"] == "OpenRouter Web Search"
        assert schema["badge"] == "paid"
        assert schema["env_vars"][0]["key"] == "OPENROUTER_API_KEY"


class TestOpenRouterProviderSearchParsing:
    _JSON_BODY = json.dumps({
        "results": [
            {"title": "Hermes Agent", "url": "https://github.com/NousResearch/hermes-agent", "description": "Official repo."},
            {"title": "Hermes Docs", "url": "https://hermesagent.com", "description": "Documentation site."},
        ]
    })

    def test_happy_path_normalizes_json_results(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", return_value=_mock_resp(_chat_payload(self._JSON_BODY))):
            res = mod.OpenRouterWebSearchProvider().search("hermes agent", limit=5)

        assert res["success"] is True
        web = res["data"]["web"]
        assert web == [
            {"title": "Hermes Agent", "url": "https://github.com/NousResearch/hermes-agent", "description": "Official repo.", "position": 1},
            {"title": "Hermes Docs", "url": "https://hermesagent.com", "description": "Documentation site.", "position": 2},
        ]

    def test_fenced_json_and_annotation_title_enrichment(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        fenced = 'Here are the results:\n```json\n{"results":[{"title":"","url":"https://example.com/a","description":""}]}\n```'
        anns = [{
            "type": "url_citation",
            "url_citation": {
                "url": "https://example.com/a",
                "title": "Grounded Title",
                "content": "Grounded snippet text from OpenRouter search.",
            },
        }]
        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", return_value=_mock_resp(_chat_payload(fenced, annotations=anns))):
            res = mod.OpenRouterWebSearchProvider().search("example", limit=5)

        assert res["success"] is True
        assert res["data"]["web"] == [{
            "title": "Grounded Title",
            "url": "https://example.com/a",
            "description": "Grounded snippet text from OpenRouter search.",
            "position": 1,
        }]

    def test_falls_back_to_url_citation_annotations_when_content_not_json(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        anns = [
            {
                "type": "url_citation",
                "url_citation": {
                    "url": "https://example.com/1",
                    "title": "First",
                    "content": "Line one\n\nLine two",
                },
            },
            {
                "type": "url_citation",
                "url_citation": {
                    "url": "https://example.com/1",
                    "title": "Duplicate",
                    "content": "Ignored duplicate",
                },
            },
            {
                "type": "url_citation",
                "url_citation": {
                    "url": "https://example.com/2",
                    "title": "Second",
                    "content": "x" * 400,
                },
            },
        ]
        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", return_value=_mock_resp(_chat_payload("Plain prose without JSON", annotations=anns))):
            res = mod.OpenRouterWebSearchProvider().search("example", limit=5)

        assert res["success"] is True
        web = res["data"]["web"]
        assert len(web) == 2
        assert web[0] == {"title": "First", "url": "https://example.com/1", "description": "Line one Line two", "position": 1}
        assert web[1]["url"] == "https://example.com/2"
        assert web[1]["description"].endswith("…")
        assert len(web[1]["description"]) <= 300

    def test_falls_back_to_top_level_citations(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        payload = _chat_payload("Prose answer", citations=["https://a.example", "https://a.example", "https://b.example"])
        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", return_value=_mock_resp(payload)):
            res = mod.OpenRouterWebSearchProvider().search("q", limit=5)

        assert res["success"] is True
        assert res["data"]["web"] == [
            {"title": "", "url": "https://a.example", "description": "", "position": 1},
            {"title": "", "url": "https://b.example", "description": "", "position": 2},
        ]

    def test_empty_results_list_is_success(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", return_value=_mock_resp(_chat_payload('{"results": []}'))):
            res = mod.OpenRouterWebSearchProvider().search("q", limit=5)

        assert res == {"success": True, "data": {"web": []}}


class TestOpenRouterProviderPayloadAndErrors:
    def test_payload_honors_config_knobs_and_base_url(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        env = {"OPENROUTER_API_KEY": "sk-or-secret", "OPENROUTER_BASE_URL": "https://eu.openrouter.ai/api/v1/"}
        monkeypatch.setattr(mod, "get_provider_env", lambda k: env.get(k, ""))
        cfg = {
            "model": "openai/gpt-5.4-mini",
            "engine": "exa",
            "search_context_size": "high",
            "allowed_domains": ["docs.python.org", "  github.com  "],
            "excluded_domains": ["spam.example"],
            "timeout": 45,
        }
        captured: dict = {}

        def fake_post(url, *, headers, json, timeout):
            captured.update(url=url, headers=headers, json=json, timeout=timeout)
            return _mock_resp(_chat_payload('{"results": []}'))

        with patch.object(mod, "_load_openrouter_web_config", return_value=cfg), \
             patch("httpx.post", side_effect=fake_post):
            res = mod.OpenRouterWebSearchProvider().search("python typing", limit=99)

        assert res["success"] is True
        assert captured["url"] == "https://eu.openrouter.ai/api/v1/chat/completions"
        assert captured["timeout"] == 45.0
        assert captured["headers"]["Authorization"] == "Bearer sk-or-secret"
        assert captured["headers"]["X-Title"] == "Hermes Agent"
        body = captured["json"]
        assert body["model"] == "openai/gpt-5.4-mini"
        assert body["tool_choice"] == "required"
        assert body["tools"] == [{
            "type": "openrouter:web_search",
            "parameters": {
                "engine": "exa",
                "max_results": 25,
                "search_context_size": "high",
                "allowed_domains": ["docs.python.org", "github.com"],
                "excluded_domains": ["spam.example"],
            },
        }]

    def test_missing_api_key_fails_clearly(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "")
        res = mod.OpenRouterWebSearchProvider().search("q")
        assert res["success"] is False
        assert "OPENROUTER_API_KEY" in res["error"]

    def test_invalid_engine_or_context_size_rejected_before_network(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        with patch("httpx.post", side_effect=AssertionError("must not hit network")):
            with patch.object(mod, "_load_openrouter_web_config", return_value={"engine": "bogus"}):
                res = mod.OpenRouterWebSearchProvider().search("q")
            assert res["success"] is False
            assert "engine" in res["error"]

            with patch.object(mod, "_load_openrouter_web_config", return_value={"search_context_size": "giant"}):
                res2 = mod.OpenRouterWebSearchProvider().search("q")
            assert res2["success"] is False
            assert "search_context_size" in res2["error"]

    def test_http_200_error_envelope_fails(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", return_value=_mock_resp({"error": {"message": "Insufficient credits"}})):
            res = mod.OpenRouterWebSearchProvider().search("q")

        assert res["success"] is False
        assert "Insufficient credits" in res["error"]

    def test_http_status_error_and_request_error(self, monkeypatch):
        from plugins.web.openrouter import provider as mod

        monkeypatch.setattr(mod, "get_provider_env", lambda k: "sk-or-test" if k == "OPENROUTER_API_KEY" else "")
        resp = MagicMock()
        resp.status_code = 402
        resp.text = "Payment Required"
        http_err = httpx.HTTPStatusError("402", request=MagicMock(), response=resp)

        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", side_effect=http_err):
            res = mod.OpenRouterWebSearchProvider().search("q")
        assert res["success"] is False
        assert "HTTP 402" in res["error"]

        with patch.object(mod, "_load_openrouter_web_config", return_value={}), \
             patch("httpx.post", side_effect=httpx.ConnectError("refused")):
            res2 = mod.OpenRouterWebSearchProvider().search("q")
        assert res2["success"] is False
        assert "Could not reach OpenRouter" in res2["error"]


class TestOpenRouterOptInAndWebToolsGate:
    """Having OPENROUTER_API_KEY for chat inference must NEVER auto-route web_search
    to paid OpenRouter search or light check_web_api_key() when keyless_fallback is off."""

    def test_openrouter_key_alone_does_not_autodetect_or_light_gate(self, monkeypatch, tmp_path):
        from agent import web_search_registry as registry
        from plugins.web.openrouter.provider import OpenRouterWebSearchProvider

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        for k in ("PERPLEXITY_API_KEY", "SEARXNG_URL", "BRAVE_SEARCH_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY", "XAI_API_KEY"):
            monkeypatch.delenv(k, raising=False)

        with registry._lock:
            saved = dict(registry._providers)
            registry._providers.clear()
        registry.register_provider(OpenRouterWebSearchProvider())
        try:
            with patch("tools.web_tools._load_web_config", return_value={}), \
                 patch("tools.web_tools._ensure_web_plugins_loaded", lambda: None), \
                 patch("tools.web_tools.check_firecrawl_api_key", return_value=False), \
                 patch("tools.web_tools._ddgs_package_importable", return_value=False), \
                 patch("agent.web_search_registry._keyless_tier_enabled", return_value=False):
                from tools.web_tools import _get_backend, check_web_api_key

                assert _get_backend() == "firecrawl"
                assert check_web_api_key() is False
        finally:
            with registry._lock:
                registry._providers.clear()
                registry._providers.update(saved)

    def test_explicit_search_backend_openrouter_lights_gate(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        for k in ("PERPLEXITY_API_KEY", "SEARXNG_URL", "BRAVE_SEARCH_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY", "XAI_API_KEY"):
            monkeypatch.delenv(k, raising=False)

        with patch("tools.web_tools._load_web_config", return_value={"search_backend": "openrouter"}), \
             patch("tools.web_tools._ensure_web_plugins_loaded", lambda: None), \
             patch("tools.web_tools.check_firecrawl_api_key", return_value=False), \
             patch("tools.web_tools._ddgs_package_importable", return_value=False), \
             patch("agent.web_search_registry._keyless_tier_enabled", return_value=False):
            from tools.web_tools import _get_search_backend, check_web_api_key

            assert _get_search_backend() == "openrouter"
            assert check_web_api_key() is True
