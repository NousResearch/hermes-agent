"""Keyless free-tier web search/extract fallback (Parallel + Exa MCP).

Covers:
- keyless_mcp response parsing (SSE + plain JSON, error shapes)
- provider keyless routing: no key -> keyless path; key present -> SDK path
- registry keyless walk: fires only when nothing is keyed; respects
  web.keyless_fallback: false
- _get_backend() keyless tier: strictly after every keyed candidate
- check_web_api_key() lights up on a zero-credential install
"""

import json
from unittest.mock import patch

import pytest

from tools import web_tools
from agent import web_search_registry as registry
from plugins.web import keyless_mcp
from plugins.web.exa.provider import ExaWebSearchProvider
from plugins.web.parallel.provider import ParallelWebSearchProvider


@pytest.fixture(autouse=True)
def _no_web_env(monkeypatch):
    """Blank every web credential and neutralize config lookups."""
    for var in (
        "EXA_API_KEY", "PARALLEL_API_KEY", "KEENABLE_API_KEY", "TAVILY_API_KEY",
        "FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "BRAVE_SEARCH_API_KEY",
        "SEARXNG_URL", "TOOL_GATEWAY_USER_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        "agent.web_search_provider.get_provider_env", lambda name: "", raising=True
    )
    monkeypatch.setattr(web_tools, "_env_value", lambda name: "", raising=True)
    monkeypatch.setattr(web_tools, "_load_web_config", dict, raising=True)
    monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False, raising=True)
    monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: False, raising=True)
    yield


@pytest.fixture()
def fresh_registry():
    """Isolated registry snapshot with real exa/parallel providers."""
    with registry._lock:
        saved = dict(registry._providers)
        saved_scoped = {k: dict(v) for k, v in registry._scoped_providers.items()}
        registry._providers.clear()
        registry._scoped_providers.clear()
    registry.register_provider(ParallelWebSearchProvider())
    registry.register_provider(ExaWebSearchProvider())
    yield registry
    with registry._lock:
        registry._providers.clear()
        registry._providers.update(saved)
        registry._scoped_providers.clear()
        registry._scoped_providers.update(saved_scoped)


# ---------------------------------------------------------------------------
# keyless_mcp parsing
# ---------------------------------------------------------------------------


class TestParseMcpBody:
    def test_sse_body(self):
        payload = {"result": {"content": [{"type": "text", "text": "hello"}]}}
        body = f"event: message\ndata: {json.dumps(payload)}\n\n"
        assert keyless_mcp._parse_mcp_body(body) == "hello"

    def test_plain_json_body(self):
        payload = {"result": {"content": [{"type": "text", "text": "hi"}]}}
        assert keyless_mcp._parse_mcp_body(json.dumps(payload)) == "hi"

    def test_jsonrpc_error_raises(self):
        body = json.dumps({"error": {"code": -32000, "message": "rate limit"}})
        with pytest.raises(keyless_mcp.KeylessMCPError, match="rate limit"):
            keyless_mcp._parse_mcp_body(body)

    def test_is_error_result_raises(self):
        body = json.dumps(
            {"result": {"isError": True, "content": [{"type": "text", "text": "boom"}]}}
        )
        with pytest.raises(keyless_mcp.KeylessMCPError, match="boom"):
            keyless_mcp._parse_mcp_body(body)

    def test_garbage_raises(self):
        with pytest.raises(keyless_mcp.KeylessMCPError):
            keyless_mcp._parse_mcp_body("<html>nope</html>")

    def test_cjk_sse_body_survives_charset_less_event_stream(self):
        """Exa answers ``text/event-stream`` without a charset; ``requests`` then decodes ``.text`` as
        ISO-8859-1, and the U+0085 inside CJK UTF-8 sequences split the ``data:`` line under
        ``splitlines()`` — a valid CJK result surfaced as "Unrecognized MCP response shape"."""
        import requests

        title = "光伏发电站组件清洗与性能监测规范"
        payload = {"result": {"content": [{"type": "text", "text": f"Title: {title}\nURL: https://x.example"}]}}
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "text/event-stream"
        response.encoding = "ISO-8859-1"  # what the adapter picks for text/* without a charset
        response._content = f"event: message\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
        assert "\x85" in response.text  # the vendor body really does decode to mojibake via .text
        with patch.object(requests, "post", return_value=response):
            text = keyless_mcp.mcp_call(keyless_mcp.EXA_MCP_URL, "web_search_exa", {"query": title})
        assert title in text

    def test_parsed_envelope_without_text_names_the_condition(self):
        body = json.dumps({"result": {"content": []}})
        with pytest.raises(keyless_mcp.KeylessMCPError, match="no text content"):
            keyless_mcp._parse_mcp_body(body)

    @pytest.mark.parametrize("terminator", ["\r", "\r\n"])
    def test_sse_frames_split_on_every_spec_line_terminator(self, terminator):
        """SSE permits CR, LF and CRLF as line terminators; splitting on ``\\n`` alone lost bare-CR frames."""
        payload = json.dumps({"result": {"content": [{"type": "text", "text": "Title: hello"}]}})
        body = f"event: message{terminator}data: {payload}{terminator}{terminator}"
        assert keyless_mcp._parse_mcp_body(body) == "Title: hello"

    def test_declared_charset_wins_over_utf8_default(self):
        import requests

        title = "你好"
        payload = json.dumps({"result": {"content": [{"type": "text", "text": f"Title: {title}"}]}}, ensure_ascii=False)
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "text/event-stream; charset=gbk"
        response.encoding = "gbk"
        response._content = f"event: message\ndata: {payload}\n\n".encode("gbk")
        with patch.object(requests, "post", return_value=response):
            assert keyless_mcp.mcp_call(keyless_mcp.EXA_MCP_URL, "web_search_exa", {"query": title}) == f"Title: {title}"

    @pytest.mark.parametrize("call", ["mcp", "keenable"])
    def test_non_ascii_error_body_without_charset_is_decoded_as_utf8(self, call):
        import requests

        response = requests.Response()
        response.status_code = 429
        response.headers["Content-Type"] = "text/plain"
        response.encoding = "ISO-8859-1"  # what the adapter picks for text/* without a charset
        response._content = "请求过多".encode()
        with patch.object(requests, "post", return_value=response), patch.object(requests, "get", return_value=response):
            with pytest.raises(keyless_mcp.KeylessMCPError, match="请求过多"):
                if call == "mcp":
                    keyless_mcp.mcp_call(keyless_mcp.EXA_MCP_URL, "web_search_exa", {"query": "q"})
                else:
                    keyless_mcp._keenable_request("get", "/v1/search/public")

    def test_keenable_error_keeps_status_and_reason(self):
        import requests

        response = requests.Response()
        response.status_code = 403
        response.headers["Content-Type"] = "text/plain; charset=utf-8"
        response._content = b"anonymous access disabled"
        with patch.object(requests, "post", return_value=response):
            with pytest.raises(keyless_mcp.KeylessMCPError, match="^HTTP 403: anonymous access disabled$"):
                keyless_mcp._keenable_request("post", "/v1/search/public", json={"query": "q"})

    def test_keyless_firecrawl_error_keeps_status_and_reason(self, monkeypatch):
        import httpx

        from plugins.web.firecrawl import provider as firecrawl_provider

        def _forbidden(url, **_kwargs):
            return httpx.Response(403, text="your IP address looks suspicious\n", request=httpx.Request("POST", url))

        monkeypatch.setattr(firecrawl_provider.httpx, "post", _forbidden)
        with pytest.raises(httpx.HTTPStatusError, match="^HTTP 403: your IP address looks suspicious$"):
            firecrawl_provider._KeylessFirecrawlClient().search(query="q", limit=1)


class TestExaTextParsing:
    def test_parses_blocks(self):
        text = (
            "Title: First\nURL: https://a.example\nPublished: N/A\n"
            "Highlights:\nsome highlight\nmore\n"
            "\n---\n"
            "Title: Second\nURL: https://b.example\nHighlights:\nother\n"
        )
        results = keyless_mcp._parse_exa_search_text(text, limit=5)
        assert [r["url"] for r in results] == ["https://a.example", "https://b.example"]
        assert results[0]["description"] == "some highlight more"
        assert results[0]["position"] == 1

    def test_limit_respected(self):
        text = "\n---\n".join(
            f"Title: T{i}\nURL: https://x{i}.example" for i in range(6)
        )
        assert len(keyless_mcp._parse_exa_search_text(text, limit=2)) == 2


class TestKeylessCalls:
    def test_parallel_search_shapes_results(self):
        payload = json.dumps(
            {
                "results": [
                    {"url": "https://a", "title": "A", "excerpts": ["x", "y"]},
                    {"url": "https://b", "title": "B", "excerpts": []},
                ]
            }
        )
        with patch.object(keyless_mcp, "mcp_call", return_value=payload) as call:
            out = keyless_mcp.parallel_search_keyless("query", limit=5)
        assert out["success"] is True
        assert out["data"]["web"][0] == {
            "url": "https://a", "title": "A", "description": "x y", "position": 1,
        }
        args = call.call_args[0]
        assert args[0] == keyless_mcp.PARALLEL_MCP_URL
        assert args[1] == "web_search"
        assert "model_name" not in args[2]  # analytics field deliberately omitted

    def test_parallel_search_failure_mentions_key_setup(self):
        with patch.object(
            keyless_mcp, "mcp_call", side_effect=keyless_mcp.KeylessMCPError("429")
        ):
            out = keyless_mcp.parallel_search_keyless("q")
        assert out["success"] is False
        assert "PARALLEL_API_KEY" in out["error"]

    def test_parallel_extract_covers_missing_urls(self):
        payload = json.dumps({"results": [{"url": "https://a", "title": "A", "excerpts": ["c"]}]})
        with patch.object(keyless_mcp, "mcp_call", return_value=payload):
            out = keyless_mcp.parallel_extract_keyless(["https://a", "https://gone"])
        assert out[0]["content"] == "c"
        assert out[1]["url"] == "https://gone"
        assert "error" in out[1]

    def test_exa_search_rate_limit_is_soft_error(self):
        with patch.object(
            keyless_mcp, "mcp_call",
            side_effect=keyless_mcp.KeylessMCPError("free MCP rate limit"),
        ):
            out = keyless_mcp.exa_search_keyless("q")
        assert out["success"] is False
        assert "EXA_API_KEY" in out["error"]

    def test_exa_extract_per_url(self):
        with patch.object(
            keyless_mcp, "mcp_call", return_value="# Page Title\nbody text"
        ) as call:
            out = keyless_mcp.exa_extract_keyless(["https://a", "https://b"])
        assert call.call_count == 2
        assert out[0]["title"] == "Page Title"
        assert out[0]["content"].startswith("# Page Title")


# ---------------------------------------------------------------------------
# Provider routing: keyless vs keyed
# ---------------------------------------------------------------------------


class TestProviderRouting:
    def test_parallel_keyless_path_when_no_key(self, monkeypatch):
        # Pin parallel so the ring deterministically starts there.
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda n: n == "parallel")
        provider = ParallelWebSearchProvider()
        with patch.dict(
            keyless_mcp._KEYLESS_SEARCHERS,
            {"parallel": lambda q, l: {"success": True, "data": {"web": []}}},
        ):
            out = provider.search("q", limit=3)
        assert out["success"] is True

    def test_exa_keyless_path_when_no_key(self, monkeypatch):
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda n: n == "exa")
        provider = ExaWebSearchProvider()
        with patch.dict(
            keyless_mcp._KEYLESS_SEARCHERS,
            {"exa": lambda q, l: {"success": True, "data": {"web": []}}},
        ):
            out = provider.search("q", limit=3)
        assert out["success"] is True

    def test_parallel_keyed_path_skips_keyless(self, monkeypatch):
        monkeypatch.setattr(
            "agent.web_search_provider.get_provider_env",
            lambda name: "sk-real" if name == "PARALLEL_API_KEY" else "",
        )
        provider = ParallelWebSearchProvider()
        with patch.object(keyless_mcp, "parallel_search_keyless") as keyless, \
                patch("plugins.web.parallel.provider._get_sync_client") as client:
            client.return_value.beta.search.return_value.results = []
            out = provider.search("q")
        keyless.assert_not_called()
        assert out["success"] is True

    def test_keyless_disabled_falls_through_to_key_error(self, monkeypatch):
        monkeypatch.setattr(registry, "_keyless_tier_enabled", lambda: False)
        provider = ParallelWebSearchProvider()
        out = provider.search("q")
        assert out["success"] is False
        assert "PARALLEL_API_KEY" in out["error"]

    def test_is_available_stays_false_keyless(self):
        # Keyless tier must NOT leak into is_available() (legacy walk order).
        assert ParallelWebSearchProvider().is_available() is False
        assert ExaWebSearchProvider().is_available() is False
        assert ParallelWebSearchProvider().is_keyless_available() is True
        assert ExaWebSearchProvider().is_keyless_available() is True

    def test_tier_free_forces_keyless_even_with_key(self, monkeypatch):
        monkeypatch.setattr(
            "agent.web_search_provider.get_provider_env",
            lambda name: "sk-real" if name == "PARALLEL_API_KEY" else "",
        )
        monkeypatch.setattr(keyless_mcp, "provider_tier", lambda name: "free")
        provider = ParallelWebSearchProvider()
        with patch.object(
            keyless_mcp, "parallel_search_keyless",
            return_value={"success": True, "data": {"web": []}},
        ) as keyless:
            out = provider.search("q")
        keyless.assert_called_once()
        assert out["success"] is True

    def test_tier_paid_forces_keyed_without_key(self, monkeypatch):
        monkeypatch.setattr(keyless_mcp, "provider_tier", lambda name: "paid")
        provider = ParallelWebSearchProvider()
        with patch.object(keyless_mcp, "parallel_search_keyless") as keyless:
            out = provider.search("q")
        keyless.assert_not_called()
        assert out["success"] is False
        assert "PARALLEL_API_KEY" in out["error"]

    def test_tier_paid_disables_keyless_availability(self, monkeypatch):
        monkeypatch.setattr(keyless_mcp, "provider_tier", lambda name: "paid")
        assert ParallelWebSearchProvider().is_keyless_available() is False
        assert ExaWebSearchProvider().is_keyless_available() is False

    def test_provider_tier_reads_config(self, monkeypatch):
        monkeypatch.setattr(
            "hermes_cli.config.load_config",
            lambda: {"web": {"provider_tier": {"exa": "FREE", "parallel": "bogus"}}},
        )
        assert keyless_mcp.provider_tier("exa") == "free"
        assert keyless_mcp.provider_tier("parallel") == "auto"  # invalid → auto
        assert keyless_mcp.provider_tier("keenable") == "auto"  # unset → auto

    @pytest.mark.asyncio
    async def test_parallel_keyless_extract(self, monkeypatch):
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda n: n == "parallel")
        provider = ParallelWebSearchProvider()
        with patch.dict(
            keyless_mcp._KEYLESS_EXTRACTORS,
            {"parallel": lambda urls: [{"url": "https://a", "title": "", "content": "c"}]},
        ):
            out = await provider.extract(["https://a"])
        assert out[0]["content"] == "c"


# ---------------------------------------------------------------------------
# Registry + _get_backend resolution order
# ---------------------------------------------------------------------------


class TestResolutionOrder:
    def test_registry_falls_back_to_keyless(self, fresh_registry, monkeypatch):
        monkeypatch.setattr(registry, "_read_config_key", lambda *p: None)
        provider = registry.get_active_search_provider()
        assert provider is not None
        # Ring: resolution picks the first REGISTERED vendor in ring order
        # (only exa/parallel are registered in this fixture).
        expected = next(
            v for v in registry._keyless_preference() if v in ("exa", "parallel")
        )
        assert provider.name == expected

    def test_keyless_ring_rotates_and_covers_all_vendors(self, fresh_registry, monkeypatch):
        monkeypatch.setattr(registry, "_read_config_key", lambda *p: None)
        # The ring order always contains all four vendors, starting at the
        # current cursor and wrapping.
        order = registry._keyless_preference()
        assert sorted(order) == sorted(keyless_mcp._KEYLESS_RING)
        # Unpinned dispatch rotates: consecutive _ring_order calls start at
        # successive vendors (round-robin cursor advances per request).
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda name: False)
        starts = [keyless_mcp._ring_order("exa")[0] for _ in range(len(keyless_mcp._KEYLESS_RING))]
        assert sorted(starts) == sorted(keyless_mcp._KEYLESS_RING)  # full cycle
        # Pinned dispatch starts at the pinned vendor every time.
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda name: name == "keenable")
        assert keyless_mcp._ring_order("keenable")[0] == "keenable"
        assert keyless_mcp._ring_order("keenable")[0] == "keenable"

    def test_tavily_is_not_a_ring_member(self):
        """Tavily is opt-in keyless; zero-config rotation must not include it."""
        from plugins.web import keyless_mcp

        assert "tavily" not in keyless_mcp._KEYLESS_RING
        assert "tavily" not in keyless_mcp._KEYLESS_SEARCHERS
        assert "tavily" not in keyless_mcp._KEYLESS_EXTRACTORS
        assert "tavily" not in registry._KEYLESS_PREFERENCE

    def test_registry_keyless_disabled_returns_none(self, fresh_registry, monkeypatch):
        monkeypatch.setattr(registry, "_read_config_key", lambda *p: None)
        monkeypatch.setattr(registry, "_keyless_tier_enabled", lambda: False)
        assert registry.get_active_search_provider() is None

    def test_keyed_provider_beats_keyless(self, fresh_registry, monkeypatch):
        # Exa keyed, Parallel keyless: legacy walk must pick exa (keyed)
        # even though parallel precedes exa in _KEYLESS_PREFERENCE.
        monkeypatch.setattr(registry, "_read_config_key", lambda *p: None)
        monkeypatch.setattr(
            "agent.web_search_provider.get_provider_env",
            lambda name: "sk-real" if name == "EXA_API_KEY" else "",
        )
        provider = registry.get_active_search_provider()
        assert provider is not None and provider.name == "exa"

    def test_get_backend_keyless_last(self, monkeypatch):
        # No creds at all -> a keyless vendor per the process-stable split.
        monkeypatch.setattr(
            web_tools, "_registered_web_provider",
            lambda name: {"parallel": ParallelWebSearchProvider(),
                          "exa": ExaWebSearchProvider()}.get(name),
        )
        monkeypatch.setattr(web_tools, "_list_registered_web_providers", list)
        from agent.web_search_registry import _keyless_preference
        expected = next(
            v for v in _keyless_preference() if v in ("exa", "parallel")
        )
        assert web_tools._get_backend() == expected

    def test_get_backend_key_beats_keyless(self, monkeypatch):
        monkeypatch.setattr(
            web_tools, "_env_value",
            lambda name: "sk-x" if name == "EXA_API_KEY" else "",
        )
        assert web_tools._get_backend() == "exa"

    def test_get_backend_keyless_disabled(self, monkeypatch):
        monkeypatch.setattr(
            web_tools, "_registered_web_provider",
            lambda name: {"parallel": ParallelWebSearchProvider(),
                          "exa": ExaWebSearchProvider()}.get(name),
        )
        monkeypatch.setattr(web_tools, "_list_registered_web_providers", list)
        monkeypatch.setattr(registry, "_keyless_tier_enabled", lambda: False)
        assert web_tools._get_backend() == "firecrawl"  # legacy sentinel

    def test_check_web_api_key_true_on_keyless_install(self, fresh_registry, monkeypatch):
        monkeypatch.setattr(registry, "_read_config_key", lambda *p: None)
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(web_tools, "check_firecrawl_api_key", lambda: False)
        assert web_tools.check_web_api_key() is True

    def test_check_web_api_key_false_when_disabled(self, fresh_registry, monkeypatch):
        monkeypatch.setattr(registry, "_read_config_key", lambda *p: None)
        monkeypatch.setattr(registry, "_keyless_tier_enabled", lambda: False)
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(web_tools, "check_firecrawl_api_key", lambda: False)
        assert web_tools.check_web_api_key() is False


# ---------------------------------------------------------------------------
# hermes tools picker: tier variant rows
# ---------------------------------------------------------------------------


class TestPickerTierRows:
    def test_variant_schemas_flatten_to_tier_rows(self, fresh_registry, monkeypatch):
        from hermes_cli import tools_config

        monkeypatch.setattr(
            "hermes_cli.plugins._ensure_plugins_discovered", lambda: None
        )
        rows = tools_config._plugin_web_search_providers()
        by_backend_tier = {
            (r["web_backend"], r.get("web_tier")): r["name"] for r in rows
        }
        assert ("parallel", "free") in by_backend_tier
        assert ("parallel", "paid") in by_backend_tier
        assert ("exa", "free") in by_backend_tier
        assert ("exa", "paid") in by_backend_tier
        # Free rows must not prompt for a key; paid rows must.
        for r in rows:
            if r.get("web_tier") == "free":
                assert r["env_vars"] == []
            if r.get("web_tier") == "paid":
                assert r["env_vars"], r

    def test_selection_persists_tier(self):
        from hermes_cli.tools_config import _write_provider_config

        config: dict = {}
        _write_provider_config(
            {"web_backend": "exa", "web_tier": "free", "env_vars": []},
            config,
            managed_feature=None,
        )
        assert config["web"]["backend"] == "exa"
        assert config["web"]["provider_tier"]["exa"] == "free"
        # Re-selecting a tier-agnostic row clears the stale tier.
        _write_provider_config(
            {"web_backend": "exa", "env_vars": []}, config, managed_feature=None
        )
        assert "exa" not in config["web"]["provider_tier"]

    def test_tier_match_highlights_correct_row(self):
        from hermes_cli.tools_config import _web_tier_matches

        free_row = {"web_backend": "parallel", "web_tier": "free"}
        paid_row = {"web_backend": "parallel", "web_tier": "paid"}
        cfg_free = {"web": {"backend": "parallel", "provider_tier": {"parallel": "free"}}}
        cfg_paid = {"web": {"backend": "parallel", "provider_tier": {"parallel": "paid"}}}
        assert _web_tier_matches(free_row, cfg_free) is True
        assert _web_tier_matches(paid_row, cfg_free) is False
        assert _web_tier_matches(paid_row, cfg_paid) is True
        assert _web_tier_matches(free_row, cfg_paid) is False
        # Auto (unset tier, no key in the hermetic env): free row highlights.
        cfg_auto = {"web": {"backend": "parallel"}}
        assert _web_tier_matches(free_row, cfg_auto) is True
        assert _web_tier_matches(paid_row, cfg_auto) is False


# ---------------------------------------------------------------------------
# Cross-vendor keyless failover
# ---------------------------------------------------------------------------


class TestKeylessFailover:
    def _ok(self, vendor):
        return {"success": True, "data": {"web": [{"url": f"https://{vendor}.example"}]}}

    def _throttled(self, vendor):
        return {"success": False, "error": f"Keyless {vendor} search failed: free MCP rate limit."}

    def _pin(self, monkeypatch, name):
        """Pin *name* so the ring starts there deterministically."""
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda n: n == name)

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            ("free MCP rate limit", True),
            ("Client error '403 Forbidden'", True),
            ("HTTP status 401: unauthorized", True),
            ("status code=403", True),
            ("HTTP 2403", False),
            ("error 4031", False),
            ("FORBIDDEN", False),
            ("extract failed for 'forbidden kingdom trailer': connection timeout", False),
            ("HTTP 400: malformed request", False),
            ("HTTP 402: free credits exhausted", True),
            ("HTTP 503: upstream unavailable", True),
            ("HTTP 404: not found", False),
            ("Keyless Firecrawl search failed: HTTP 403: your IP address looks suspicious", True),
            # A terminal error that echoes the query is judged by the status it starts with.
            ("HTTP 400: invalid query 'http 503'", False),
            ("HTTP 422: query contains 'status=500'", False),
            ("search failed for 'HTTP 503 error codes': timeout", False),
            ("error: 500 results max exceeded", False),
            ("Keyless Exa search failed: HTTP 400: invalid query 'http 403'", False),
            ("", False),
        ],
    )
    def test_search_failover_eligibility_requires_structured_status(
        self, message, expected
    ):
        assert keyless_mcp._is_search_failover_eligible(message) is expected

    def test_search_fails_over_on_rate_limit(self, monkeypatch):
        self._pin(monkeypatch, "exa")
        monkeypatch.setitem(keyless_mcp._KEYLESS_SEARCHERS, "exa", lambda q, l: self._throttled("Exa"))
        monkeypatch.setitem(keyless_mcp._KEYLESS_SEARCHERS, "parallel", lambda q, l: self._ok("parallel"))
        out = keyless_mcp.search_with_failover("exa", "q", 3)
        assert out["success"] is True
        assert out["data"]["served_by"] == "parallel"

    def test_search_fails_over_on_anonymous_provider_forbidden(self, monkeypatch):
        self._pin(monkeypatch, "firecrawl")
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_SEARCHERS,
            "firecrawl",
            lambda q, l: {
                "success": False,
                "error": "Keyless Firecrawl search failed: Client error '403 Forbidden'",
            },
        )
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_SEARCHERS,
            "keenable",
            lambda q, l: self._ok("keenable"),
        )

        out = keyless_mcp.search_with_failover("firecrawl", "q")

        assert out["success"] is True
        assert out["data"]["served_by"] == "keenable"

    def test_search_no_failover_on_non_throttle_error(self, monkeypatch):
        self._pin(monkeypatch, "exa")
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_SEARCHERS, "exa",
            lambda q, l: {"success": False, "error": "Unrecognized MCP response shape"},
        )
        called = []
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_SEARCHERS, "parallel",
            lambda q, l: called.append(1) or self._ok("parallel"),
        )
        out = keyless_mcp.search_with_failover("exa", "q")
        assert out["success"] is False
        assert not called  # peer never tried

    def test_search_all_throttled_reports_ring(self, monkeypatch):
        self._pin(monkeypatch, "exa")
        for vendor in keyless_mcp._KEYLESS_RING:
            monkeypatch.setitem(
                keyless_mcp._KEYLESS_SEARCHERS, vendor,
                lambda q, l, v=vendor: self._throttled(v),
            )
        out = keyless_mcp.search_with_failover("exa", "q")
        assert out["success"] is False
        assert "all keyless vendors unavailable" in out["error"]

    def test_search_walks_ring_past_multiple_throttles(self, monkeypatch):
        # exa -> parallel all throttled; firecrawl serves.
        self._pin(monkeypatch, "exa")
        for vendor in ("exa", "parallel"):
            monkeypatch.setitem(
                keyless_mcp._KEYLESS_SEARCHERS, vendor,
                lambda q, l, v=vendor: self._throttled(v),
            )
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_SEARCHERS, "firecrawl",
            lambda q, l: self._ok("firecrawl"),
        )
        out = keyless_mcp.search_with_failover("exa", "q")
        assert out["success"] is True
        assert out["data"]["served_by"] == "firecrawl"

    def test_failover_respects_peer_paid_pin(self, monkeypatch):
        # Every vendor except exa throttles; exa is pinned paid so its free
        # endpoint must never be used.
        monkeypatch.setattr(
            keyless_mcp, "provider_tier",
            lambda name: "paid" if name == "exa" else "auto",
        )
        monkeypatch.setattr(keyless_mcp, "_vendor_pinned", lambda n: n == "parallel")
        called = []
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_SEARCHERS, "exa",
            lambda q, l: called.append(1) or self._ok("exa"),
        )
        for vendor in ("parallel", "firecrawl", "keenable"):
            monkeypatch.setitem(
                keyless_mcp._KEYLESS_SEARCHERS, vendor,
                lambda q, l, v=vendor: self._throttled(v),
            )
        out = keyless_mcp.search_with_failover("parallel", "q")
        assert out["success"] is False
        assert not called  # exa pinned paid: its free tier is opted out

    def test_extract_fails_over_when_all_urls_throttled(self, monkeypatch):
        self._pin(monkeypatch, "exa")
        throttled = [
            {"url": "https://a", "title": "", "content": "", "error": "rate limit hit"},
            {"url": "https://b", "title": "", "content": "", "error": "429 too many requests"},
        ]
        good = [
            {"url": "https://a", "title": "A", "content": "x"},
            {"url": "https://b", "title": "B", "content": "y"},
        ]
        monkeypatch.setitem(keyless_mcp._KEYLESS_EXTRACTORS, "exa", lambda urls: throttled)
        monkeypatch.setitem(keyless_mcp._KEYLESS_EXTRACTORS, "parallel", lambda urls: good)
        out = keyless_mcp.extract_with_failover("exa", ["https://a", "https://b"])
        assert out == good

    def test_extract_all_forbidden_stays_on_primary(self, monkeypatch):
        self._pin(monkeypatch, "firecrawl")
        forbidden = [
            {"url": url, "title": "", "content": "", "error": "HTTP 403"}
            for url in ("https://a", "https://b")
        ]
        called = []
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_EXTRACTORS,
            "firecrawl",
            lambda urls: forbidden,
        )
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_EXTRACTORS,
            "keenable",
            lambda urls: called.append(1) or [],
        )

        out = keyless_mcp.extract_with_failover(
            "firecrawl", ["https://a", "https://b"]
        )

        assert out == forbidden
        assert not called

    def test_extract_partial_failure_stays_on_primary(self, monkeypatch):
        self._pin(monkeypatch, "exa")
        partial = [
            {"url": "https://a", "title": "A", "content": "x"},
            {"url": "https://b", "title": "", "content": "", "error": "rate limit"},
        ]
        called = []
        monkeypatch.setitem(keyless_mcp._KEYLESS_EXTRACTORS, "exa", lambda urls: partial)
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_EXTRACTORS, "parallel",
            lambda urls: called.append(1) or [],
        )
        out = keyless_mcp.extract_with_failover("exa", ["https://a", "https://b"])
        assert out == partial
        assert not called


class _AnonymousPlugin(registry.WebSearchProvider):
    name = "example-plugin"

    def is_available(self):
        return False

    def is_keyless_available(self):
        return True

    def supports_extract(self):
        return True

    def search(self, query, limit=5):
        return {"success": True, "data": {"web": [{"title": query, "url": "https://plugin.test"}]}}

    async def extract(self, urls, **kwargs):
        return [{"url": url, "content": "plugin", "format": kwargs.get("format")} for url in urls]


@pytest.fixture
def anonymous_plugin(fresh_registry, monkeypatch):
    monkeypatch.setattr(registry, "_read_config_key", lambda *p: None)
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(keyless_mcp, "_ring_cursor", len(keyless_mcp._KEYLESS_RING))
    provider = _AnonymousPlugin()
    registry.register_provider(provider)
    return provider


def test_enabled_plugin_leads_one_real_search_then_rotates(anonymous_plugin):
    assert registry.get_active_search_provider() is anonymous_plugin
    assert web_tools._get_search_backend() == anonymous_plugin.name
    result = json.loads(web_tools.web_search_tool("plugin-first-search"))
    assert result["data"]["web"][0]["url"] == "https://plugin.test"
    assert web_tools._get_search_backend() == "exa"
    assert registry.get_active_search_provider().name == "exa"


@pytest.mark.asyncio
async def test_async_plugin_extract_ignores_search_pin_and_advances(anonymous_plugin, monkeypatch):
    from tools.web_tools_extract import _fetch_with_rescue

    monkeypatch.setattr(registry, "_read_config_key", lambda _, key: anonymous_plugin.name if key == "search_backend" else None)
    assert registry.get_active_extract_provider() is anonymous_plugin
    assert web_tools._get_extract_backend() == anonymous_plugin.name
    rows, rescued = await _fetch_with_rescue(anonymous_plugin, ["https://page.test"], "markdown")
    assert not rescued and rows[0]["content"] == "plugin" and rows[0]["format"] == "markdown"
    assert web_tools._get_extract_backend() == "exa"


def test_search_only_plugin_never_handles_extract(anonymous_plugin, monkeypatch):
    monkeypatch.setattr(anonymous_plugin, "supports_extract", lambda: False)
    assert web_tools._get_search_backend() == anonymous_plugin.name
    assert web_tools._get_extract_backend() == "exa"
    assert registry.get_active_extract_provider().name == "exa"
    assert keyless_mcp.ring_plugins("exa", "extract") == {}


@pytest.mark.parametrize("mode", ["disabled", "paid", "keyed", "not-keyless", "broken", "unloaded"])
def test_ineligible_plugin_excluded_from_rotation(anonymous_plugin, monkeypatch, mode):
    if mode == "disabled":
        monkeypatch.setattr(registry, "_keyless_tier_enabled", lambda: False)
        assert web_tools._keyless_backend() is None
    if mode == "paid":
        monkeypatch.setattr(keyless_mcp, "provider_tier", lambda name: "paid" if name == anonymous_plugin.name else "auto")
    if mode == "keyed":
        monkeypatch.setattr(anonymous_plugin, "is_available", lambda: True)
        assert registry.get_active_search_provider() is anonymous_plugin
    if mode == "not-keyless":
        monkeypatch.setattr(anonymous_plugin, "is_keyless_available", lambda: False)
    if mode == "broken":
        monkeypatch.setattr(anonymous_plugin, "is_available", lambda: 1 / 0)
    if mode == "unloaded":
        registry.restore_registration(anonymous_plugin.name, anonymous_plugin, None)
    assert keyless_mcp.ring_plugins("exa", "search") == {}
    assert not keyless_mcp.plugin_turn(anonymous_plugin, "search")


def test_bundled_opt_in_and_other_profiles_stay_out(fresh_registry, tmp_path):
    from plugins.web.tavily.provider import TavilyWebSearchProvider

    registry.register_provider(TavilyWebSearchProvider())
    registry.register_provider(_AnonymousPlugin(), scope=str(tmp_path / "elsewhere"))
    assert registry._keyless_plugins("search") == {}


def test_explicit_plugin_and_builtin_pins_keep_direct_routes(anonymous_plugin, monkeypatch):
    for name in (anonymous_plugin.name, "exa"):
        monkeypatch.setattr(registry, "_read_config_key", lambda *p: name)
        assert registry.get_active_search_provider().name == name
        assert keyless_mcp.ring_plugins(name, "search") == {}


@pytest.mark.parametrize("failure", ["quota", "host"])
def test_plugin_failover_to_bundled_once(anonymous_plugin, monkeypatch, failure):
    def _fail(*args):
        if failure == "host":
            raise RuntimeError("private host detail")
        return {"success": False, "error": "rate limit"}

    monkeypatch.setattr(anonymous_plugin, "search", _fail)
    monkeypatch.setitem(keyless_mcp._KEYLESS_SEARCHERS, "exa", lambda *a: {"success": True, "data": {"web": []}})
    result = json.loads(web_tools.web_search_tool("failed-plugin-" + failure))
    assert result["success"] and result["data"]["served_by"] == "exa"
    assert "private host detail" not in str(result)
    assert web_tools._get_search_backend() == "exa"


def test_bundled_quota_can_reach_plugin(anonymous_plugin, monkeypatch):
    monkeypatch.setattr(keyless_mcp, "_ring_cursor", 0)
    for name in keyless_mcp._KEYLESS_RING:
        monkeypatch.setitem(keyless_mcp._KEYLESS_SEARCHERS, name, lambda *a: {"success": False, "error": "HTTP 429"})
    result = json.loads(web_tools.web_search_tool("all-bundled-throttled"))
    assert result["success"] and result["data"]["served_by"] == anonymous_plugin.name


@pytest.mark.asyncio
async def test_plugin_host_disconnect_during_extract(anonymous_plugin, monkeypatch):
    from tools.web_tools_extract import _fetch_with_rescue

    async def _offline(*args, **kwargs):
        raise ConnectionError("private host detail")

    monkeypatch.setattr(anonymous_plugin, "extract", _offline)
    monkeypatch.setitem(keyless_mcp._KEYLESS_EXTRACTORS, "exa", lambda urls: [{"url": urls[0], "content": "ok"}])
    rows, rescued = await _fetch_with_rescue(anonymous_plugin, ["https://page.test"], None)
    assert not rescued and rows == [{"url": "https://page.test", "content": "ok"}]


def test_last_plugin_offline_ends_walk_without_retry_or_rpc_details(anonymous_plugin, monkeypatch):
    calls = []

    def _offline(*args):
        calls.append(anonymous_plugin.name)
        raise ConnectionError("private host detail")

    monkeypatch.setattr(anonymous_plugin, "search", _offline)
    monkeypatch.setattr(keyless_mcp, "_ring_cursor", 0)
    for name in keyless_mcp._KEYLESS_RING:
        monkeypatch.setitem(keyless_mcp._KEYLESS_SEARCHERS, name, lambda *a: {"success": False, "error": "HTTP 429"})
    result = json.loads(web_tools.web_search_tool("no-vendors-left"))
    assert not result["success"] and "all keyless vendors unavailable" in result["error"]
    assert "private host detail" not in str(result) and calls == [anonymous_plugin.name]
