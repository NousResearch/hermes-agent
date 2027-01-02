"""Tests for the SearXNG web search provider.

Covers:
- SearXNGWebSearchProvider.is_available() env var gating
- SearXNGWebSearchProvider.search() — JSON path (happy path, score sort, HTTP and
  request errors), HTML fallback on a refused JSON API, result normalization
  (title, url, description, position), limit truncation
- HTML parsing details: tag stripping, entity decoding (text and href), the
  empty-snippet placeholder, genuine no-results pages vs. unparseable pages
- _is_backend_available("searxng") integration
- _get_backend() recognizes "searxng" as a valid configured backend
- check_web_api_key() includes searxng in availability check
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest

from tests.tools.conftest import register_all_web_providers


# ---------------------------------------------------------------------------
# SearXNGWebSearchProvider unit tests
# ---------------------------------------------------------------------------


class TestSearXNGSearchProviderIsConfigured:
    def test_configured_when_url_set(self, monkeypatch):
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        assert SearXNGWebSearchProvider().is_available() is True




class TestSearXNGSearchProviderSearch:
    """JSON path, HTML fallback, and error handling for SearXNGWebSearchProvider.search().

    The provider asks for ``format=json`` first. An instance that does not list
    ``json`` in ``search.formats`` answers 403; the provider then requests
    ``format=html`` and parses the rendered result list.
    """

    _SAMPLE_RESPONSE = {
        "results": [
            {"title": "Result A", "url": "https://a.example.com", "content": "Desc A", "score": 0.9},
            {"title": "Result B", "url": "https://b.example.com", "content": "Desc B", "score": 0.7},
            {"title": "Result C", "url": "https://c.example.com", "content": "Desc C", "score": 0.5},
        ]
    }

    # Rendered result page: hits live inside <div id="urls" role="main">.
    _SAMPLE_HTML = (
        '<html><body><div id="urls" role="main">'
        '<article class="result result-default">'
        '<h3><a href="https://a.example.com">Result <em>A</em></a></h3>'
        '<p class="content">Desc A</p>'
        '</article>'
        '<article class="result result-default">'
        '<h3><a href="https://b.example.com">Result B</a></h3>'
        '<p class="content">Desc B</p>'
        '</article>'
        '<article class="result result-default">'
        '<h3><a href="https://c.example.com">Result C</a></h3>'
        '<p class="content">Desc C</p>'
        '</article>'
        '</div></body></html>'
    )

    # What SearXNG renders for a query with zero hits: the same container, no
    # <article>, and the alert block inside it.
    _NO_RESULTS_HTML = (
        '<html><body><div id="urls" role="main">'
        '<div class="dialog-error-block" role="alert">'
        '<p><strong>Sorry!</strong></p>'
        '<p>No results were found. You can try to:</p>'
        '</div></div></body></html>'
    )

    def _make_mock_response(self, json_data, status_code=200):
        mock_resp = MagicMock()
        mock_resp.status_code = status_code
        mock_resp.json.return_value = json_data
        mock_resp.raise_for_status = MagicMock()
        return mock_resp

    def _make_html_response(self, text, status_code=200):
        mock_resp = MagicMock()
        mock_resp.status_code = status_code
        mock_resp.text = text
        if status_code >= 400:
            mock_resp.raise_for_status.side_effect = httpx.HTTPStatusError(
                f"{status_code}", request=MagicMock(), response=mock_resp,
            )
        else:
            mock_resp.raise_for_status = MagicMock()
        return mock_resp

    def _json_rejected_then_html(self, html_text):
        """side_effect for httpx.get: JSON answers 403, HTML serves ``html_text``."""
        json_resp = self._make_mock_response({}, status_code=403)
        html_resp = self._make_html_response(html_text)
        calls = []

        def _get(url, **kwargs):
            calls.append(kwargs.get("params", {}))
            return json_resp if kwargs.get("params", {}).get("format") == "json" else html_resp

        return _get, calls

    # --- JSON path ---------------------------------------------------------

    def test_happy_path_returns_normalized_results(self, monkeypatch):
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        mock_resp = self._make_mock_response(self._SAMPLE_RESPONSE)

        with patch("httpx.get", return_value=mock_resp) as mock_get:
            result = SearXNGWebSearchProvider().search("test query", limit=5)

        assert result["success"] is True
        web = result["data"]["web"]
        assert len(web) == 3
        assert web[0]["title"] == "Result A"
        assert web[0]["url"] == "https://a.example.com"
        assert web[0]["description"] == "Desc A"
        assert web[0]["position"] == 1
        # The JSON API answered, so no HTML request is made.
        assert mock_get.call_count == 1

    def test_results_sorted_by_score_descending(self, monkeypatch):
        """Results should be sorted by score before limit is applied."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        unordered = {
            "results": [
                {"title": "Low",  "url": "https://low.example.com",  "content": "", "score": 0.1},
                {"title": "High", "url": "https://high.example.com", "content": "", "score": 0.99},
                {"title": "Mid",  "url": "https://mid.example.com",  "content": "", "score": 0.5},
            ]
        }
        mock_resp = self._make_mock_response(unordered)

        with patch("httpx.get", return_value=mock_resp):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["success"] is True
        assert result["data"]["web"][0]["title"] == "High"
        assert result["data"]["web"][1]["title"] == "Mid"
        assert result["data"]["web"][2]["title"] == "Low"

    def test_json_request_asks_for_json_format(self, monkeypatch):
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        mock_resp = self._make_mock_response(self._SAMPLE_RESPONSE)
        captured = {}

        def capture_get(url, **kwargs):
            captured.update(kwargs)
            return mock_resp

        with patch("httpx.get", side_effect=capture_get):
            SearXNGWebSearchProvider().search("query", limit=5)

        assert captured["params"]["format"] == "json"
        assert captured["params"]["q"] == "query"

    # --- fallback trigger --------------------------------------------------

    def test_json_403_falls_back_to_html(self, monkeypatch):
        """A private instance without ``json`` in search.formats answers 403;
        the provider must then parse the rendered result page."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        get, calls = self._json_rejected_then_html(self._SAMPLE_HTML)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("test query", limit=5)

        assert [c["format"] for c in calls] == ["json", "html"]
        assert result["success"] is True
        web = result["data"]["web"]
        assert [r["url"] for r in web] == [
            "https://a.example.com", "https://b.example.com", "https://c.example.com",
        ]
        assert web[0]["title"] == "Result A"          # <em> stripped
        assert web[0]["description"] == "Desc A"
        assert [r["position"] for r in web] == [1, 2, 3]

    def test_non_json_body_falls_back_to_html(self, monkeypatch):
        """An instance that answers format=json with a non-JSON body gets the
        same fallback treatment as a 403."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        json_resp = self._make_mock_response({})
        json_resp.json.side_effect = ValueError("Expecting value")
        html_resp = self._make_html_response(self._SAMPLE_HTML)

        def _get(url, **kwargs):
            return json_resp if kwargs.get("params", {}).get("format") == "json" else html_resp

        with patch("httpx.get", side_effect=_get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["success"] is True
        assert len(result["data"]["web"]) == 3

    # --- HTML request ------------------------------------------------------

    def test_html_request_asks_for_html_format_and_sends_no_language_header(self, monkeypatch):
        """The fallback requests format=html and leaves the language to the
        instance — a fixed Accept-Language would bias every user's results."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        json_resp = self._make_mock_response({}, status_code=403)
        html_resp = self._make_html_response(self._SAMPLE_HTML)
        seen = []

        def _get(url, **kwargs):
            seen.append(kwargs)
            return json_resp if kwargs.get("params", {}).get("format") == "json" else html_resp

        with patch("httpx.get", side_effect=_get):
            SearXNGWebSearchProvider().search("query", limit=5)

        html_call = seen[-1]
        assert html_call["params"]["format"] == "html"
        assert html_call["params"]["q"] == "query"
        assert "text/html" in html_call["headers"]["Accept"]
        assert "Accept-Language" not in html_call["headers"]

    def test_html_limit_is_respected(self, monkeypatch):
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        get, _ = self._json_rejected_then_html(self._SAMPLE_HTML)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=2)

        assert result["success"] is True
        assert [r["url"] for r in result["data"]["web"]] == [
            "https://a.example.com", "https://b.example.com",
        ]
        assert [r["position"] for r in result["data"]["web"]] == [1, 2]

    # --- HTML parsing details ---------------------------------------------

    def test_html_tags_stripped_from_title_and_snippet(self, monkeypatch):
        """Inline markup must not leak into the normalized fields."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default">'
            '<h3><a href="https://x.example.com"><em>bold</em> and <strong>strong</strong></a></h3>'
            '<p class="content">plain <b>bold</b> text</p>'
            '</article></div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        web = result["data"]["web"]
        assert web[0]["title"] == "bold and strong"
        assert web[0]["description"] == "plain bold text"
        assert "  " not in web[0]["title"]
        assert "  " not in web[0]["description"]

    def test_html_entities_are_decoded(self, monkeypatch):
        """SearXNG renders title/snippet with `|safe`, so entity-encoded text
        must be decoded rather than passed through as &quot; / &#x27;."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default">'
            '<h3><a href="https://q.example.com">Quotes &amp; &#x27;apostrophes&#x27;</a></h3>'
            '<p class="content">He said &quot;hello&quot; &amp; left &mdash; done.</p>'
            '</article></div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        web = result["data"]["web"]
        assert web[0]["title"] == "Quotes & 'apostrophes'"
        assert web[0]["description"] == 'He said "hello" & left \u2014 done.'

    def test_href_entities_are_decoded(self, monkeypatch):
        """The href is attribute-encoded in the markup: an ``&amp;`` left in
        place would silently change the target URL's second query parameter."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default">'
            '<h3><a href="https://video.example.com/watch?v=abc&amp;t=42&amp;list=PL1">Video</a></h3>'
            '<p class="content">desc</p>'
            '</article></div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["data"]["web"][0]["url"] == "https://video.example.com/watch?v=abc&t=42&list=PL1"

    def test_engine_supplied_markup_escapes_survive_as_text(self, monkeypatch):
        """A literal &lt;b&gt; from the engine must not be stripped as markup."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default">'
            '<h3><a href="https://t.example.com">Escaped tag</a></h3>'
            '<p class="content">Use &lt;b&gt;bold&lt;/b&gt; in HTML.</p>'
            '</article></div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["data"]["web"][0]["description"] == "Use <b>bold</b> in HTML."

    def test_result_type_variants_all_parsed(self, monkeypatch):
        """``result-default``, ``result-images``, ``result-videos`` all match
        the tolerant ``result[^"]*`` class regex."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default"><h3><a href="https://d.example.com">D</a></h3><p class="content">d</p></article>'
            '<article class="result result-images"><h3><a href="https://i.example.com">I</a></h3><p class="content">i</p></article>'
            '<article class="result result-videos"><h3><a href="https://v.example.com">V</a></h3><p class="content">v</p></article>'
            '</div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert [r["url"] for r in result["data"]["web"]] == [
            "https://d.example.com", "https://i.example.com", "https://v.example.com",
        ]

    def test_article_without_title_link_is_skipped(self, monkeypatch):
        """A container with no <h3><a> is skipped, not fatal."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default"><h3><a href="https://ok.example.com">OK</a></h3><p class="content">ok</p></article>'
            '<article class="result result-default"><p class="content">no title link</p></article>'
            '<article class="result result-default"><h3><a href="https://ok2.example.com">OK2</a></h3><p class="content">ok2</p></article>'
            '</div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert [r["url"] for r in result["data"]["web"]] == ["https://ok.example.com", "https://ok2.example.com"]

    def test_article_without_snippet_is_kept(self, monkeypatch):
        """A hit with no <p class="content"> is returned with an empty description."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default"><h3><a href="https://n.example.com">No Snippet</a></h3></article>'
            '</div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert len(result["data"]["web"]) == 1
        assert result["data"]["web"][0]["description"] == ""

    def test_empty_element_placeholder_is_not_a_description(self, monkeypatch):
        """SearXNG fills a missing snippet with ``content empty_element`` and a
        UI placeholder; the placeholder must not surface as the description."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default">'
            '<h3><a href="https://e.example.com">No Desc</a></h3>'
            '<p class="content empty_element">This site did not provide any description.</p>'
            '</article></div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert len(result["data"]["web"]) == 1
        assert result["data"]["web"][0]["description"] == ""

    # --- empty results vs. unparseable pages ------------------------------

    def test_genuine_no_results_page_is_an_empty_success(self, monkeypatch):
        """Zero hits render the results container with the alert block — that
        is a successful empty search, not a failure."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        get, _ = self._json_rejected_then_html(self._NO_RESULTS_HTML)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("nothing", limit=5)

        assert result["success"] is True
        assert result["data"]["web"] == []

    def test_result_articles_that_all_fail_to_parse_are_a_failure(self, monkeypatch):
        """Result containers that yield no title link must not be reported as
        an empty success — the caller's failure handling has to see an error."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        page = (
            '<div id="urls" role="main">'
            '<article class="result result-default"><p class="content">no title link</p></article>'
            '<article class="result result-default"><p class="content">still no link</p></article>'
            '</div>'
        )
        get, _ = self._json_rejected_then_html(page)

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["success"] is False
        assert "could not be parsed" in result["error"]

    def test_page_that_is_not_a_result_page_is_a_failure(self, monkeypatch):
        """A 200 body without the results container (proxy page, bot challenge,
        error page) must fail instead of caching an empty success."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        get, _ = self._json_rejected_then_html(
            '<!doctype html><html><head><title>403 Forbidden</title></head>'
            '<body><h1>Forbidden</h1></body></html>'
        )

        with patch("httpx.get", side_effect=get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["success"] is False
        assert "did not return a result page" in result["error"]

    # --- errors ------------------------------------------------------------

    def test_http_error_on_json_returns_failure(self, monkeypatch):
        import httpx
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider

        mock_resp = MagicMock()
        mock_resp.status_code = 500
        http_err = httpx.HTTPStatusError("500", request=MagicMock(), response=mock_resp)

        with patch("httpx.get", side_effect=http_err):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["success"] is False
        assert "500" in result["error"]

    def test_request_error_returns_failure(self, monkeypatch):
        import httpx
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider

        with patch("httpx.get", side_effect=httpx.RequestError("connection refused")):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["success"] is False
        assert "localhost:8080" in result["error"] or "connection" in result["error"].lower()

    def test_html_fallback_http_error_returns_failure(self, monkeypatch):
        """JSON refused and the HTML page also refuses: the HTTP status is the error."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        json_resp = self._make_mock_response({}, status_code=403)
        html_resp = self._make_html_response("", status_code=403)

        def _get(url, **kwargs):
            return json_resp if kwargs.get("params", {}).get("format") == "json" else html_resp

        with patch("httpx.get", side_effect=_get):
            result = SearXNGWebSearchProvider().search("query", limit=5)

        assert result["success"] is False
        assert "403" in result["error"]

    def test_missing_url_returns_failure(self, monkeypatch):
        monkeypatch.setattr("plugins.web.searxng.provider.provider_env", lambda name: "")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider

        result = SearXNGWebSearchProvider().search("query", limit=5)
        assert result["success"] is False
        assert "SEARXNG_URL" in result["error"]

    def test_trailing_slash_stripped_from_url(self, monkeypatch):
        """Base URL trailing slash should not produce double-slash in endpoint."""
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080/")
        from plugins.web.searxng.provider import SearXNGWebSearchProvider
        mock_resp = self._make_mock_response({"results": []})

        calls = []
        def capture_get(url, **kwargs):
            calls.append(url)
            return mock_resp

        with patch("httpx.get", side_effect=capture_get):
            SearXNGWebSearchProvider().search("query", limit=5)

        assert calls[0] == "http://localhost:8080/search", f"Got: {calls[0]}"



# ---------------------------------------------------------------------------
# Integration: _is_backend_available recognizes "searxng"
# ---------------------------------------------------------------------------


class TestIsBackendAvailable:
    def test_searxng_available_when_url_set(self, monkeypatch):
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        from tools.web_tools import _is_backend_available
        assert _is_backend_available("searxng") is True


    def test_unknown_backend_still_false(self):
        from tools.web_tools import _is_backend_available
        assert _is_backend_available("unknownbackend") is False


# ---------------------------------------------------------------------------
# Integration: _get_backend() accepts "searxng" as configured value
# ---------------------------------------------------------------------------


class TestGetBackendSearXNG:
    def test_configured_searxng_returns_searxng(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "searxng"})
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        assert web_tools._get_backend() == "searxng"


    def test_searxng_does_not_override_higher_priority_provider(self, monkeypatch):
        """Exa (higher priority than searxng) should win in auto-detect."""
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", dict)
        monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
        monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
        monkeypatch.delenv("PARALLEL_API_KEY", raising=False)
        monkeypatch.setenv("EXA_API_KEY", "exa_test_key")
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        assert web_tools._get_backend() == "exa"

    def test_auto_detect_picks_searxng_when_url_only_in_hermes_config(self, monkeypatch):
        """#34290 follow-up: a config-only SEARXNG_URL (absent from process env)
        must still drive auto-detect via the now config-aware ``_has_env``."""
        from hermes_cli import config as hermes_config
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", dict)
        monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
        monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
        monkeypatch.delenv("PARALLEL_API_KEY", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("SEARXNG_URL", raising=False)
        monkeypatch.setattr(
            hermes_config,
            "get_env_value",
            lambda key: "http://config-only:8080" if key == "SEARXNG_URL" else None,
        )
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        assert web_tools._get_backend() == "searxng"


# ---------------------------------------------------------------------------
# Integration: check_web_api_key includes searxng
# ---------------------------------------------------------------------------


class TestCheckWebApiKey:
    def test_searxng_satisfies_check_web_api_key(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "searxng"})
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        assert web_tools.check_web_api_key() is True

    def test_searxng_config_only_satisfies_check_web_api_key(self, monkeypatch):
        """#34290 follow-up: config-only SEARXNG_URL satisfies the credential check."""
        from hermes_cli import config as hermes_config
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "searxng"})
        monkeypatch.delenv("SEARXNG_URL", raising=False)
        monkeypatch.setattr(
            hermes_config,
            "get_env_value",
            lambda key: "http://config-only:8080" if key == "SEARXNG_URL" else None,
        )
        assert web_tools.check_web_api_key() is True

    def test_no_credentials_fails(self, monkeypatch):
        from tools import web_tools
        from agent import web_search_registry
        monkeypatch.setattr(web_tools, "_load_web_config", dict)
        monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
        monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)
        monkeypatch.delenv("PARALLEL_API_KEY", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        monkeypatch.delenv("SEARXNG_URL", raising=False)
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        monkeypatch.setattr(web_tools, "check_firecrawl_api_key", lambda: False)
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: False)
        # Disable the keyless free tier — with it on, zero credentials still
        # resolves (Parallel/Exa anonymous MCP; see test_web_keyless_fallback.py).
        monkeypatch.setattr(web_search_registry, "_keyless_tier_enabled", lambda: False)
        assert web_tools.check_web_api_key() is False


# ---------------------------------------------------------------------------
# searxng-only: web_extract returns a clear error
# ---------------------------------------------------------------------------


class TestSearXNGOnlyExtractCrawlErrors:
    """When searxng is the active backend, extract/crawl must return clear errors."""

    _register_providers = staticmethod(register_all_web_providers)

    @pytest.fixture(autouse=True)
    def _populate_web_registry(self):
        self._register_providers()
        yield
        from agent.web_search_registry import _reset_for_tests
        _reset_for_tests()

    def test_web_extract_searxng_returns_clear_error(self, monkeypatch):
        import asyncio
        from tools import web_tools

        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "searxng"})
        monkeypatch.setenv("SEARXNG_URL", "http://localhost:8080")
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        async def _allow_ssrf(_url: str) -> bool:
            return True

        monkeypatch.setattr(web_tools, "async_is_safe_url", _allow_ssrf)
        monkeypatch.setattr("tools.context.is_interrupted", lambda: False, raising=False)

        result_str = asyncio.get_event_loop().run_until_complete(
            web_tools.web_extract_tool(["https://example.com"])
        )
        result = json.loads(result_str)
        assert result["success"] is False
        assert "search-only" in result["error"].lower() or "SearXNG" in result["error"]
