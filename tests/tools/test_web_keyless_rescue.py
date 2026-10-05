"""One-shot keyless rescue: keyed/configured backend fails → THIS call rides
the keyless ring; the NEXT call attempts the chosen backend again.

Covers:
- eligibility: keyed ring vendors and non-ring backends are eligible;
  keyless-mode ring calls are not (they already walked the ring); config
  gates (keyless_rescue / keyless_fallback) turn it off
- search dispatcher: failure-result and raised-exception paths both rescue,
  result annotated with rescued_from + backend_error
- statelessness: the very next dispatch calls the chosen backend again
- extract dispatcher: whole-batch failure rescues; partial failure passes
  through untouched
- rescue failure: original backend error survives, rescue note appended
- key shapes are masked in the backend's error on every one of these paths
- top-level ``degraded`` signal (#133473): a rescued/fallback-served response
  must be distinguishable from a healthy one without reading nested keys
"""

import json
from unittest.mock import patch

import pytest

from tools import web_tools
from tools import web_tools_rescue
from plugins.web import keyless_mcp
from plugins.web.keenable.provider import KeenableWebSearchProvider


class _KeyedBoomProvider:
    """Minimal keyed provider double that always fails."""

    name = "keenable"
    display_name = "Keenable"

    def supports_search(self):
        return True

    def supports_extract(self):
        return True

    def is_available(self):
        return True

    def search(self, query, limit=5):
        return {"success": False, "error": "HTTP 500 upstream exploded"}

    def extract(self, urls, **kwargs):
        return [
            {"url": u, "title": "", "content": "", "error": "HTTP 500 upstream exploded"}
            for u in urls
        ]


class _RaisingProvider(_KeyedBoomProvider):
    def search(self, query, limit=5):
        raise RuntimeError("connection reset by peer")


class _GatewayFirecrawlBoomProvider(_KeyedBoomProvider):
    """Managed-gateway Firecrawl double with no direct provider key."""

    name = "firecrawl"
    display_name = "Firecrawl"


@pytest.fixture(autouse=True)
def _keyed_keenable_env(monkeypatch):
    """Simulate a keyed Keenable setup with rescue enabled."""
    monkeypatch.setattr(
        "agent.web_search_provider.get_provider_env",
        lambda name: "kn-real" if name == "KEENABLE_API_KEY" else "",
    )
    monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "keenable"})
    monkeypatch.setattr(
        "agent.web_search_registry._keyless_tier_enabled", lambda: True
    )
    yield


def _ring_ok(vendor="exa"):
    return {"success": True, "data": {"web": [{"url": f"https://{vendor}.example"}]}}


class TestEligibility:
    def test_keyed_ring_vendor_is_eligible(self):
        assert web_tools_rescue._rescue_eligible(_KeyedBoomProvider()) is True

    def test_keyless_mode_ring_vendor_not_eligible(self, monkeypatch):
        # No key: the keenable call already rode the ring; no double-walk.
        monkeypatch.setattr(
            "agent.web_search_provider.get_provider_env", lambda name: ""
        )
        assert web_tools_rescue._rescue_eligible(KeenableWebSearchProvider()) is False

    def test_gateway_selected_ring_vendor_is_eligible_without_direct_key(self, monkeypatch):
        # The persisted Nous route uses its subscriber token, not the keyless ring — eligible.
        # The same keyless Firecrawl selected directly DID walk the ring — not eligible.
        monkeypatch.setattr(
            "agent.web_search_provider.get_provider_env", lambda name: ""
        )
        monkeypatch.setattr("plugins.web.firecrawl.provider._env", lambda name: "")
        monkeypatch.setattr("plugins.web.firecrawl.provider._is_tool_gateway_ready", lambda: True)
        monkeypatch.setattr(
            "tools.tool_backend_helpers.read_selection", lambda kind: "nous"
        )
        assert web_tools_rescue._rescue_eligible(_GatewayFirecrawlBoomProvider()) is True
        monkeypatch.setattr(
            "tools.tool_backend_helpers.read_selection", lambda kind: "firecrawl"
        )
        monkeypatch.setattr("plugins.web.keyless_mcp._web_config_selects", lambda name: name == "firecrawl")
        assert web_tools_rescue._rescue_eligible(_GatewayFirecrawlBoomProvider()) is False

    def test_non_ring_backend_is_eligible(self):
        class _SearxProvider(_KeyedBoomProvider):
            name = "searxng"

        assert web_tools_rescue._rescue_eligible(_SearxProvider()) is True

    def test_config_gate_disables(self, monkeypatch):
        monkeypatch.setattr(
            web_tools, "_load_web_config",
            lambda: {"backend": "keenable", "keyless_rescue": False},
        )
        assert web_tools_rescue._rescue_eligible(_KeyedBoomProvider()) is False

    def test_keyless_fallback_off_disables(self, monkeypatch):
        monkeypatch.setattr(
            "agent.web_search_registry._keyless_tier_enabled", lambda: False
        )
        assert web_tools_rescue._rescue_eligible(_KeyedBoomProvider()) is False


class TestSearchRescue:
    def _dispatch(self, monkeypatch, provider):
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(
            "agent.web_search_registry.get_provider", lambda name: provider
        )
        return json.loads(web_tools.web_search_tool("q", limit=2))

    def test_failure_result_rescued_and_annotated(self, monkeypatch):
        with patch.object(
            keyless_mcp, "search_with_failover", return_value=_ring_ok()
        ) as ring:
            out = self._dispatch(monkeypatch, _KeyedBoomProvider())
        assert out["success"] is True
        assert out["data"]["rescued_from"] == "keenable"
        assert "HTTP 500" in out["data"]["backend_error"]
        assert "next call" in out["data"]["backend_error"].lower()
        ring.assert_called_once()

    def test_raised_exception_rescued(self, monkeypatch):
        with patch.object(
            keyless_mcp, "search_with_failover", return_value=_ring_ok()
        ):
            out = self._dispatch(monkeypatch, _RaisingProvider())
        assert out["success"] is True
        assert "connection reset" in out["data"]["backend_error"]

    def test_gateway_selected_firecrawl_failure_is_rescued(self, monkeypatch):
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "firecrawl"})
        monkeypatch.setattr(
            "agent.web_search_provider.get_provider_env", lambda name: ""
        )
        monkeypatch.setattr(
            "tools.tool_backend_helpers.read_selection", lambda kind: "nous"
        )
        with patch.object(
            keyless_mcp, "search_with_failover", return_value=_ring_ok()
        ) as ring:
            out = self._dispatch(monkeypatch, _GatewayFirecrawlBoomProvider())
        assert out["success"] is True
        assert out["data"]["rescued_from"] == "firecrawl"
        ring.assert_called_once()

    def test_stateless_next_call_uses_chosen_backend(self, monkeypatch):
        calls = {"backend": 0}

        class _Counting(_KeyedBoomProvider):
            def search(self, query, limit=5):
                calls["backend"] += 1
                return {"success": False, "error": "HTTP 500 upstream exploded"}

        provider = _Counting()
        with patch.object(
            keyless_mcp, "search_with_failover", return_value=_ring_ok()
        ) as ring:
            self._dispatch(monkeypatch, provider)
            self._dispatch(monkeypatch, provider)
        # The chosen backend was attempted on BOTH calls (no sticky failover),
        # and each failure triggered its own one-shot rescue.
        assert calls["backend"] == 2
        assert ring.call_count == 2

    def test_rescue_failure_keeps_original_error(self, monkeypatch):
        with patch.object(
            keyless_mcp, "search_with_failover",
            return_value={"success": False, "error": "all throttled"},
        ):
            out = self._dispatch(monkeypatch, _KeyedBoomProvider())
        assert out["success"] is False
        assert "HTTP 500 upstream exploded" in out["error"]
        assert "keyless rescue also failed" in out["error"]

    def test_no_rescue_when_disabled(self, monkeypatch):
        monkeypatch.setattr(
            web_tools, "_load_web_config",
            lambda: {"backend": "keenable", "keyless_rescue": False},
        )
        with patch.object(keyless_mcp, "search_with_failover") as ring:
            out = self._dispatch(monkeypatch, _KeyedBoomProvider())
        assert out["success"] is False
        ring.assert_not_called()


class TestExtractRescue:
    async def _dispatch(self, monkeypatch, provider, urls):
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(
            "agent.web_search_registry.get_provider", lambda name: provider
        )

        async def _allow_all(url, **kwargs):
            return True

        monkeypatch.setattr(web_tools, "async_is_safe_url", _allow_all)
        raw = await web_tools.web_extract_tool(list(urls))
        data = json.loads(raw)
        return data["results"] if isinstance(data, dict) and "results" in data else data

    @pytest.mark.asyncio
    async def test_whole_batch_failure_rescued(self, monkeypatch):
        good = [
            {"url": "https://a", "title": "A", "content": "x" * 50,
             "raw_content": "x" * 50, "metadata": {"sourceURL": "https://a"}},
            {"url": "https://b", "title": "B", "content": "y" * 50,
             "raw_content": "y" * 50, "metadata": {"sourceURL": "https://b"}},
        ]
        with patch.object(
            keyless_mcp, "extract_with_failover", return_value=good
        ) as ring:
            results = await self._dispatch(
                monkeypatch, _KeyedBoomProvider(), ["https://a", "https://b"]
            )
        assert all(not r.get("error") for r in results)
        assert results[0]["content"].startswith("x")
        ring.assert_called_once()

    def test_rescue_extract_annotates_results(self, monkeypatch):
        good = [
            {"url": "https://a", "title": "A", "content": "x",
             "raw_content": "x", "metadata": {"sourceURL": "https://a"}},
        ]
        failed = [{"url": "https://a", "title": "", "content": "", "error": "HTTP 500"}]
        with patch.object(
            keyless_mcp, "extract_with_failover", return_value=good
        ):
            out = web_tools_rescue._rescue_extract("keenable", ["https://a"], failed)
        assert out[0]["metadata"]["rescued_from"] == "keenable"
        assert "HTTP 500" in out[0]["metadata"]["backend_error"]

    @pytest.mark.asyncio
    async def test_partial_failure_not_rescued(self, monkeypatch):
        class _Partial(_KeyedBoomProvider):
            def extract(self, urls, **kwargs):
                return [
                    {"url": urls[0], "title": "A", "content": "fine",
                     "raw_content": "fine", "metadata": {}},
                    {"url": urls[1], "title": "", "content": "", "error": "404"},
                ]

        with patch.object(keyless_mcp, "extract_with_failover") as ring:
            results = await self._dispatch(
                monkeypatch, _Partial(), ["https://a", "https://b"]
            )
        assert results[1].get("error")
        ring.assert_not_called()

    @pytest.mark.asyncio
    async def test_rescue_failure_keeps_original_errors(self, monkeypatch):
        still_bad = [
            {"url": "https://a", "title": "", "content": "", "error": "ring dead"},
            {"url": "https://b", "title": "", "content": "", "error": "ring dead"},
        ]
        with patch.object(
            keyless_mcp, "extract_with_failover", return_value=still_bad
        ):
            results = await self._dispatch(
                monkeypatch, _KeyedBoomProvider(), ["https://a", "https://b"]
            )
        assert all("HTTP 500" in r.get("error", "") for r in results)


KEY = "pplx-" + "Q7" * 12


class _QuotingProvider(_KeyedBoomProvider):
    """Builds its error by hand or raises it, as a third-party provider may; the text quotes the request key."""

    def __init__(self, how, padding=0):
        self.how, self.message = how, f"{'.' * padding}Invalid credentials: Bearer {KEY}. Upgrade your plan"

    def search(self, query, limit=5):
        if self.how == "raised":
            raise RuntimeError(self.message)
        return {"success": False, "error": self.message}

    def extract(self, urls, **kwargs):
        if self.how == "raised":
            raise RuntimeError(self.message)
        return [{"url": u, "title": "", "content": "", "error": self.message} for u in urls]


class TestKeyMasking:
    @pytest.fixture(autouse=True)
    def _redaction_preference_off(self, monkeypatch):
        monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)

    @pytest.mark.parametrize("how", ["returned", "raised"])
    @pytest.mark.parametrize("rescue", ["off", "served", "failed"])
    @pytest.mark.asyncio
    async def test_backend_error_reaches_the_model_without_the_key(self, monkeypatch, how, rescue):
        monkeypatch.setattr(web_tools_rescue, "_keyless_rescue_enabled", lambda: rescue != "off")
        served = rescue == "served"
        page = {"url": "https://a", "title": "A", "content": "x" if served else "", "error": None if served else "ring dead"}
        provider = _QuotingProvider(how)
        with patch.object(keyless_mcp, "search_with_failover",
                          return_value=_ring_ok() if served else {"success": False, "error": "ring dead"}), \
             patch.object(keyless_mcp, "extract_with_failover", return_value=[page]):
            search = TestSearchRescue()._dispatch(monkeypatch, provider)
            extract = await TestExtractRescue()._dispatch(monkeypatch, provider, ["https://a"])

        assert KEY[:12] not in json.dumps([search, extract])
        shown = [search["data"]["backend_error"]] if served else [search["error"], json.dumps(extract)]
        for error in shown:
            assert "Invalid credentials: Bearer " in error
            assert "Upgrade your plan" in error  # the vendor's own words still reach the model

    @pytest.mark.parametrize("how", ["returned", "raised"])
    def test_key_across_the_backend_error_cut_leaves_no_fragment(self, monkeypatch, how):
        """backend_error keeps 300 characters: masked after the cut, a short rest of the key has no known shape."""
        provider = _QuotingProvider(how, padding=300 - len(f"Invalid credentials: Bearer {KEY[:13]}"))
        with patch.object(keyless_mcp, "search_with_failover", return_value=_ring_ok()):
            out = TestSearchRescue()._dispatch(monkeypatch, provider)
        assert KEY[:13] not in out["data"]["backend_error"]


class TestDegradedSignal:
    """#133473: a rescued/fallback-served call must be distinguishable at the TOP level.

    Consumers gate on ``success`` (or read the extract top level only) and never look at
    nested ``data.backend_error`` / per-entry ``metadata`` — without a top-level signal a
    rescued call reports as fully healthy and outages read as "no results"."""

    def test_search_rescue_mirrors_signal_to_top_level(self):
        with patch.object(keyless_mcp, "search_with_failover", return_value=_ring_ok()):
            out = web_tools_rescue._rescue_search("keenable", "HTTP 500 upstream exploded", "q", 5)
        assert out["success"] is True
        assert out["degraded"] is True
        assert out["rescued_from"] == "keenable"
        assert "HTTP 500" in out["backend_error"]
        # data-level keys kept for existing consumers.
        assert out["data"]["rescued_from"] == "keenable"

    def test_search_rescue_signal_survives_full_dispatch(self, monkeypatch):
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(
            "agent.web_search_registry.get_provider", lambda name: _KeyedBoomProvider()
        )
        with patch.object(keyless_mcp, "search_with_failover", return_value=_ring_ok()):
            out = json.loads(web_tools.web_search_tool("q", limit=2))
        assert out["success"] is True
        assert out["degraded"] is True
        assert out["rescued_from"] == "keenable"

    def test_search_rescue_failure_has_no_degraded(self):
        with patch.object(
            keyless_mcp, "search_with_failover",
            return_value={"success": False, "error": "all throttled"},
        ):
            out = web_tools_rescue._rescue_search("keenable", "HTTP 500", "q", 5)
        assert out["success"] is False
        assert "degraded" not in out

    def test_managed_fallback_mirrors_signal_to_top_level(self, monkeypatch):
        class _PerplexityBoom(_KeyedBoomProvider):
            name = "perplexity"

        class _FirecrawlOk:
            def search(self, query, limit=5):
                return {"success": True, "data": {"web": [{"url": "https://f.example"}]}}

        monkeypatch.setattr(web_tools, "_managed_web_search", lambda: True)
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: True)
        monkeypatch.setattr(
            "agent.web_search_registry.get_provider", lambda name: _FirecrawlOk()
        )
        out = web_tools_rescue._managed_search_fallback(
            _PerplexityBoom(), "HTTP 429 quota exhausted", "q", 5
        )
        assert out is not None and out["success"] is True
        assert out["degraded"] is True
        assert out["fallback_from"] == "managed_primary"
        assert "HTTP 429" in out["backend_error"]
        assert out["data"]["fallback_from"] == "managed_primary"

    @pytest.mark.asyncio
    async def test_extract_rescue_sets_top_level_degraded(self, monkeypatch):
        good = [
            {"url": "https://a", "title": "A", "content": "x" * 50,
             "raw_content": "x" * 50, "metadata": {"sourceURL": "https://a"}},
        ]
        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(
            "agent.web_search_registry.get_provider", lambda name: _KeyedBoomProvider()
        )

        async def _allow_all(url, **kwargs):
            return True

        monkeypatch.setattr(web_tools, "async_is_safe_url", _allow_all)
        with patch.object(keyless_mcp, "extract_with_failover", return_value=good):
            raw = await web_tools.web_extract_tool(["https://a"])
        out = json.loads(raw)
        assert out["degraded"] is True
        assert out["rescued_from"] == "keenable"
        assert "HTTP 500 upstream exploded" in out["backend_error"]
        assert isinstance(out["results"], list) and out["results"]

    @pytest.mark.asyncio
    async def test_healthy_extract_has_no_degraded(self, monkeypatch):
        class _Ok(_KeyedBoomProvider):
            def extract(self, urls, **kwargs):
                return [
                    {"url": u, "title": "T", "content": "c" * 50,
                     "raw_content": "c" * 50, "metadata": {"sourceURL": u}}
                    for u in urls
                ]

        monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
        monkeypatch.setattr(
            "agent.web_search_registry.get_provider", lambda name: _Ok()
        )

        async def _allow_all(url, **kwargs):
            return True

        monkeypatch.setattr(web_tools, "async_is_safe_url", _allow_all)
        with patch.object(keyless_mcp, "extract_with_failover") as ring:
            raw = await web_tools.web_extract_tool(["https://a"])
        out = json.loads(raw)
        assert "degraded" not in out
        assert "rescued_from" not in out and "backend_error" not in out
        ring.assert_not_called()
