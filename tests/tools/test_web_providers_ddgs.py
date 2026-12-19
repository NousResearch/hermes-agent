"""Tests for the DuckDuckGo (ddgs) web search provider.

Covers:
- DDGSWebSearchProvider.is_available() — reflects package importability
- DDGSWebSearchProvider.search() — happy path, missing package, runtime error
- DDGSWebSearchProvider.extract() — happy path, format mapping, per-URL error, missing package
- Result normalization (title, url, description, position)
- Process-isolated timeout / interrupt / GIL-hold / reap (#68096)
- _is_backend_available("ddgs") / _get_backend() integration
- web_extract_tool dispatch to ddgs and the SSRF gate before the provider is called
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
import types

import pytest

from tests.tools.conftest import register_all_web_providers


def _install_fake_ddgs(
    monkeypatch,
    *,
    text_results=None,
    text_raises=None,
    text_sleep=None,
    extract_results=None,
    extract_raises=None,
):
    """Install a stub ``ddgs`` module in sys.modules for the duration of a test.

    ``text_results``: iterable of dicts to yield from DDGS().text(...).
    ``text_raises``: if set, DDGS().text raises this exception instead.
    ``text_sleep``: if set, DDGS().text blocks for this many seconds before
        yielding — simulates a hung/slow search for the timeout test.
    ``extract_results``: dict mapping URL -> dict returned from DDGS().extract().
    ``extract_raises``: exception raised for every URL, or a dict mapping
        URL -> exception raised for that URL only.
    Calls to ``extract`` are recorded on ``fake.extract_calls`` as
    ``(url, fmt)`` tuples.
    """
    import time as _time

    fake = types.ModuleType("ddgs")
    extract_calls = []
    fake.extract_calls = extract_calls

    class _FakeDDGS:
        def __init__(self, **kwargs):
            # Accept timeout= (and any other constructor kwargs) — the provider
            # now passes DDGS(timeout=10).
            pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            return False
        def text(self, query, max_results=5):
            if text_sleep is not None:
                _time.sleep(text_sleep)
            if text_raises is not None:
                raise text_raises
            yield from (text_results or [])
        def extract(self, url, fmt=None):
            extract_calls.append((url, fmt))
            if isinstance(extract_raises, dict):
                if url in extract_raises:
                    raise extract_raises[url]
            elif extract_raises is not None:
                raise extract_raises
            if extract_results and url in extract_results:
                return extract_results[url]
            # Real ddgs raises DDGSException on non-200; a miss yields empty content.
            return {"url": url, "content": ""}

    fake.DDGS = _FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", fake)
    return fake


def _force_inprocess_search(monkeypatch, prov):
    """Route bounded search through the in-process helper.

    Happy-path unit tests install a fake ``ddgs`` in the parent interpreter;
    spawn workers would not see that fake. Isolation behavior is covered by
    dedicated process tests below.
    """
    monkeypatch.setattr(
        prov,
        "_run_ddgs_search_bounded",
        lambda query, safe_limit: prov._run_ddgs_search(query, safe_limit),
        raising=True,
    )


# ---------------------------------------------------------------------------
# DDGSWebSearchProvider unit tests
# ---------------------------------------------------------------------------


class TestDDGSProviderIsConfigured:
    def test_configured_when_package_importable(self, monkeypatch):
        _install_fake_ddgs(monkeypatch)
        # Drop any cached ``plugins.web.ddgs.provider`` so is_configured re-imports ddgs fresh
        monkeypatch.delitem(sys.modules, "plugins.web.ddgs.provider", raising=False)
        from plugins.web.ddgs.provider import DDGSWebSearchProvider
        assert DDGSWebSearchProvider().is_available() is True




class TestDDGSProviderSearch:
    def test_happy_path_normalizes_results(self, monkeypatch):
        _install_fake_ddgs(monkeypatch, text_results=[
            {"title": "A", "href": "https://a.example.com", "body": "desc A"},
            {"title": "B", "href": "https://b.example.com", "body": "desc B"},
            {"title": "C", "href": "https://c.example.com", "body": "desc C"},
        ])
        import plugins.web.ddgs.provider as prov
        _force_inprocess_search(monkeypatch, prov)

        result = prov.DDGSWebSearchProvider().search("q", limit=5)

        assert result["success"] is True
        web = result["data"]["web"]
        assert len(web) == 3
        assert web[0] == {"title": "A", "url": "https://a.example.com", "description": "desc A", "position": 1}
        assert web[2]["position"] == 3


    def test_empty_results(self, monkeypatch):
        _install_fake_ddgs(monkeypatch, text_results=[])
        import plugins.web.ddgs.provider as prov
        _force_inprocess_search(monkeypatch, prov)

        result = prov.DDGSWebSearchProvider().search("nothing", limit=5)
        assert result["success"] is True
        assert result["data"]["web"] == []

    @pytest.mark.live_system_guard_bypass
    def test_hung_search_times_out_and_returns_failure(self, monkeypatch):
        """#36776 / #68096: a hung worker must be bounded by the wall-clock
        timeout and reaped — even when the child never returns to Python."""
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        monkeypatch.setattr(prov, "_test_hook", "sleep", raising=True)
        monkeypatch.setattr(prov, "_SEARCH_TIMEOUT_SECS", 0.4, raising=True)
        monkeypatch.setattr(prov, "_TERMINATE_GRACE_SECS", 0.5, raising=True)
        monkeypatch.setattr("tools.context.is_interrupted", lambda: False)

        start = time.monotonic()
        result = prov.DDGSWebSearchProvider().search("hangs forever", limit=5)
        elapsed = time.monotonic() - start

        assert result["success"] is False
        assert "timed out" in result["error"].lower()
        assert elapsed < 5.0, f"search did not return promptly ({elapsed:.1f}s)"
        _assert_worker_reaped(prov)

    def test_fast_search_not_affected_by_timeout_wrapper(self, monkeypatch):
        """Happy-path guard: the timeout wrapper must not break a normal,
        fast search — results flow through unchanged."""
        _install_fake_ddgs(
            monkeypatch,
            text_results=[{"title": "T", "href": "https://e.com", "body": "B"}],
        )
        import plugins.web.ddgs.provider as prov
        _force_inprocess_search(monkeypatch, prov)

        result = prov.DDGSWebSearchProvider().search("q", limit=5)
        assert result["success"] is True
        assert result["data"]["web"][0]["url"] == "https://e.com"
        assert result["data"]["web"][0]["title"] == "T"


# ---------------------------------------------------------------------------
# Process isolation (#68096)
# ---------------------------------------------------------------------------


def _assert_worker_reaped(prov) -> None:
    """Assert the last DDGS worker process has exited."""
    proc = prov._last_worker_proc
    assert proc is not None, "expected a DDGS worker process to have been started"
    assert proc.poll() is not None, (
        f"DDGS worker still alive (pid={proc.pid}, returncode={proc.returncode})"
    )


@pytest.mark.live_system_guard_bypass
class TestDDGSProcessIsolation:
    def test_gil_holding_worker_times_out_and_is_reaped(self, monkeypatch):
        """#68096: parent deadline still fires when the child holds its GIL."""
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        monkeypatch.setattr(prov, "_test_hook", "gil", raising=True)
        monkeypatch.setattr(prov, "_SEARCH_TIMEOUT_SECS", 0.5, raising=True)
        monkeypatch.setattr(prov, "_TERMINATE_GRACE_SECS", 0.5, raising=True)
        monkeypatch.setattr("tools.context.is_interrupted", lambda: False)

        start = time.monotonic()
        result = prov.DDGSWebSearchProvider().search("gil hold", limit=5)
        elapsed = time.monotonic() - start

        assert result["success"] is False
        assert "timed out" in result["error"].lower()
        assert elapsed < 5.0, f"GIL-hold search did not time out promptly ({elapsed:.1f}s)"
        _assert_worker_reaped(prov)

    def test_interrupt_terminates_worker_promptly(self, monkeypatch):
        """TUI/gateway interrupt must kill the DDGS child before the deadline."""
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        # Flip interrupt after the first poll so the wait loop observes it.
        calls = {"n": 0}

        def _interrupt_after_poll():
            calls["n"] += 1
            return calls["n"] >= 2

        monkeypatch.setattr(prov, "_test_hook", "sleep", raising=True)
        monkeypatch.setattr(prov, "_SEARCH_TIMEOUT_SECS", 30, raising=True)
        monkeypatch.setattr(prov, "_TERMINATE_GRACE_SECS", 0.5, raising=True)
        monkeypatch.setattr("tools.context.is_interrupted", _interrupt_after_poll)

        start = time.monotonic()
        result = prov.DDGSWebSearchProvider().search("interrupt me", limit=5)
        elapsed = time.monotonic() - start

        assert result["success"] is False
        assert "interrupted" in result["error"].lower()
        assert elapsed < 5.0, f"interrupt did not return promptly ({elapsed:.1f}s)"
        _assert_worker_reaped(prov)


    def test_no_orphan_after_successful_search(self, monkeypatch):
        _install_fake_ddgs(monkeypatch)
        import plugins.web.ddgs.provider as prov

        monkeypatch.setattr(prov, "_test_hook", "empty", raising=True)
        monkeypatch.setattr("tools.context.is_interrupted", lambda: False)

        result = prov.DDGSWebSearchProvider().search("q", limit=5)
        assert result["success"] is True
        _assert_worker_reaped(prov)

# ---------------------------------------------------------------------------
# Integration: _is_backend_available / _get_backend / check_web_api_key
# ---------------------------------------------------------------------------


class TestDDGSBackendWiring:
    def test_is_backend_available_true_when_package_importable(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        assert web_tools._is_backend_available("ddgs") is True


    def test_auto_detect_picks_ddgs_as_last_resort(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", dict)
        for key in ("FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "PARALLEL_API_KEY",
                    "EXA_API_KEY", "SEARXNG_URL", "BRAVE_SEARCH_API_KEY", "KEENABLE_API_KEY"):
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        assert web_tools._get_backend() == "ddgs"

    def test_check_web_api_key_true_when_ddgs_configured(self, monkeypatch):
        from tools import web_tools
        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "ddgs"})
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        assert web_tools.check_web_api_key() is True


# ---------------------------------------------------------------------------
# ddgs extract() — happy path, per-URL error, missing package
# ---------------------------------------------------------------------------


class TestDDGSExtract:
    """DDGS now exposes extract() — verify the plugin wires it correctly."""

    def test_extract_happy_path_normalizes_to_document_shape(self, monkeypatch):
        from plugins.web.ddgs import provider as ddgs_provider

        fake = _install_fake_ddgs(
            monkeypatch,
            extract_results={
                "https://example.com/a": {"url": "https://example.com/a", "content": "# A\n\nAAA body"},
                "https://example.com/b": {"url": "https://example.com/b", "content": "BBB body"},
            },
        )
        prov = ddgs_provider.DDGSWebSearchProvider()
        assert prov.supports_extract() is True
        results = prov.extract(["https://example.com/a", "https://example.com/b"])

        assert results == [
            {
                "url": "https://example.com/a",
                "title": "",
                "content": "# A\n\nAAA body",
                "raw_content": "# A\n\nAAA body",
                "metadata": {"sourceURL": "https://example.com/a", "title": ""},
            },
            {
                "url": "https://example.com/b",
                "title": "",
                "content": "BBB body",
                "raw_content": "BBB body",
                "metadata": {"sourceURL": "https://example.com/b", "title": ""},
            },
        ]
        # One ddgs client context, one extract() call per URL (ddgs 9.x has no batch call).
        assert fake.extract_calls == [
            ("https://example.com/a", "text_markdown"),
            ("https://example.com/b", "text_markdown"),
        ]

    def test_extract_format_kwarg_maps_to_ddgs_fmt(self, monkeypatch):
        from plugins.web.ddgs import provider as ddgs_provider

        fake = _install_fake_ddgs(monkeypatch)
        prov = ddgs_provider.DDGSWebSearchProvider()
        prov.extract(["https://example.com/a"], format="text_plain")
        prov.extract(["https://example.com/b"], format="html")  # unknown -> markdown, never raw HTML
        prov.extract(["https://example.com/c"], format="text_markdown")
        assert fake.extract_calls == [
            ("https://example.com/a", "text_plain"),
            ("https://example.com/b", "text_markdown"),
            ("https://example.com/c", "text_markdown"),
        ]

    def test_extract_empty_content_is_not_an_error(self, monkeypatch):
        from plugins.web.ddgs import provider as ddgs_provider

        _install_fake_ddgs(monkeypatch, extract_results={})
        prov = ddgs_provider.DDGSWebSearchProvider()
        results = prov.extract(["https://example.com/empty"])

        assert len(results) == 1
        assert results[0]["url"] == "https://example.com/empty"
        assert results[0]["content"] == ""
        assert "error" not in results[0]

    def test_extract_per_url_exception_names_class_only(self, monkeypatch):
        """Per-URL failures become error entries; raw exception text must not reach the model."""
        from plugins.web.ddgs import provider as ddgs_provider

        fake = _install_fake_ddgs(
            monkeypatch,
            extract_results={"https://example.com/ok": {"url": "https://example.com/ok", "content": "fine"}},
            extract_raises={"https://example.com/bad": RuntimeError("secret-token=abc upstream detail")},
        )
        prov = ddgs_provider.DDGSWebSearchProvider()
        results = prov.extract(["https://example.com/ok", "https://example.com/bad"])

        assert len(results) == 2
        assert results[0]["content"] == "fine"
        assert results[1] == {
            "url": "https://example.com/bad",
            "title": "",
            "content": "",
            "error": "DuckDuckGo extract failed: RuntimeError",
        }
        assert "secret-token" not in json.dumps(results)
        assert len(fake.extract_calls) == 2  # one failure does not drop the rest

    def test_extract_missing_package_returns_error_per_url(self, monkeypatch):
        """If ``ddgs`` isn't installed, each URL gets an explicit error entry."""
        from plugins.web.ddgs import provider as ddgs_provider

        monkeypatch.setitem(sys.modules, "ddgs", None)
        prov = ddgs_provider.DDGSWebSearchProvider()
        results = prov.extract(["https://example.com/a", "https://example.com/b"])

        assert len(results) == 2
        for url, entry in zip(("https://example.com/a", "https://example.com/b"), results):
            assert entry == {
                "url": url,
                "title": "",
                "content": "",
                "error": "ddgs package is not installed — run `pip install ddgs`",
            }


class TestDDGSExtractDispatch:
    """web_extract_tool dispatch through the real ddgs provider."""

    _register_providers = staticmethod(register_all_web_providers)

    @pytest.fixture(autouse=True)
    def _populate_web_registry(self):
        self._register_providers()
        yield
        from agent.web_search_registry import _reset_for_tests
        _reset_for_tests()

    def _wire_tool(self, monkeypatch, *, allow_ssrf):
        from tools import web_tools

        monkeypatch.setattr(web_tools, "_load_web_config", lambda: {"backend": "ddgs", "cache_enabled": False})
        monkeypatch.setattr(web_tools, "_ddgs_package_importable", lambda: True)
        monkeypatch.setattr(web_tools, "_is_tool_gateway_ready", lambda: False)
        monkeypatch.setattr(web_tools, "async_is_safe_url", allow_ssrf)
        monkeypatch.setattr("tools.context.is_interrupted", lambda: False, raising=False)

    def test_web_extract_dispatches_to_ddgs_provider(self, monkeypatch):
        from tools import web_tools

        fake = _install_fake_ddgs(
            monkeypatch,
            extract_results={"https://example.com": {"url": "https://example.com", "content": "Hello page"}},
        )

        async def _allow_ssrf(_url: str) -> bool:
            return True

        self._wire_tool(monkeypatch, allow_ssrf=_allow_ssrf)
        result = json.loads(asyncio.run(web_tools.web_extract_tool(["https://example.com"])))

        assert fake.extract_calls == [("https://example.com", "text_markdown")]
        assert len(result["results"]) == 1
        assert result["results"][0]["url"] == "https://example.com"
        assert result["results"][0]["content"] == "Hello page"
        assert result["results"][0]["error"] is None

    def test_ssrf_gate_blocks_private_url_before_provider_is_called(self, monkeypatch):
        """The safe-URL gate runs in web_extract_tool BEFORE the provider; a private
        address never reaches ddgs."""
        from tools import web_tools

        fake = _install_fake_ddgs(monkeypatch)
        seen: list[str] = []

        async def _only_public(url: str) -> bool:
            seen.append(url)
            return "127.0.0.1" not in url

        self._wire_tool(monkeypatch, allow_ssrf=_only_public)
        result = json.loads(asyncio.run(web_tools.web_extract_tool(["http://127.0.0.1/secret"])))

        assert seen == ["http://127.0.0.1/secret"]
        assert fake.extract_calls == []
        assert "results" in result
        entry = result["results"][0]
        assert entry["url"] == "http://127.0.0.1/secret"
        assert "Blocked: URL targets a private or internal network address" in entry["error"]
        assert "content" not in entry or not entry["content"]
