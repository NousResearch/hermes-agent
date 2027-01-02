"""Shared fixtures for tests/tools/ web-provider tests.

Per-file subprocess isolation means each test file gets a fresh interpreter,
so module-level state (like the web-search-provider registry) is empty when
a file starts.  The ``web_registry_populated`` fixture registers all bundled
providers before each test and resets the registry afterwards — tests that
depend on the registry being populated should use it explicitly or via
``@pytest.mark.usefixtures("web_registry_populated")``.
"""

import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _no_host_browser_use_cli():
    """Keep the host's browser-harness install out of tests.

    browser_exec is advertised whenever browser-harness is importable, so a developer machine
    would expose (and could spawn) the real harness in every tool-surface test. Pin discovery to
    "not installed"; tests that exercise the CLI path monkeypatch ``bu_cli._find_cli`` themselves.
    """
    try:
        import tools.browser_use_cli as bu_cli
    except Exception:
        yield
        return
    # Keep a handle to the real discovery function so TestFindCli (and any
    # test that wants genuine PM discovery) can restore it explicitly.
    if not hasattr(bu_cli, "_find_cli_unpatched"):
        bu_cli._find_cli_unpatched = bu_cli._find_cli
    with patch.object(bu_cli, "_find_cli", lambda: None):
        yield


@pytest.fixture(autouse=True)
def _no_refused_bearers_across_tests():
    """A fake gateway's 401 refuses its fixture bearer for the process; the next test starts clean."""
    yield
    if (gateway := sys.modules.get("tools.managed_tool_gateway")) is not None:
        gateway._REFUSED_BEARERS.clear()


@pytest.fixture(autouse=True)
def _no_chromium_download():
    """A test that reaches the launcher without a fake binary must never start PM's ~170 MB Chromium
    download; the one-shot auto-install is pinned to "declined"."""
    try:
        from browser import launcher
    except Exception:
        yield
        return
    with patch.object(launcher, "_maybe_autoinstall_chromium", lambda: False):
        yield


@pytest.fixture(autouse=True)
def _no_shared_temp_socket_dirs():
    """A served profile's over-budget harness runtime dir is moved to a private ``hbh-<hash>`` dir
    in the shared temp root (sun_path budget). Unit tests never claim one there: fake CLIs would
    leave latch files behind. The dir keeps its long path; tests of the claim restore the real one."""
    try:
        import tools.browser_harness_dirs as harness_dirs
    except Exception:
        yield
        return
    with patch.object(harness_dirs, "claim_private_dir", lambda path: False):
        yield


@pytest.fixture(autouse=True)
def _no_host_bot_desktop_autostart():
    """Keep the host's TigerVNC/Xfce install out of tests.

    ``computer_use`` auto-starts the profile's Bot Desktop on a headless Linux
    host with the packages installed, so a developer box that has them would
    launch a real Xvnc + Xfce session per test. Pin the binaries to "missing";
    tests that exercise the desktop path monkeypatch ``runtime`` themselves.
    """
    try:
        from bots.desktop import runtime as bd_runtime
    except Exception:
        yield
        return
    with patch.object(bd_runtime, "missing_binaries", lambda: ["Xvnc"]):
        yield


@pytest.fixture(autouse=True)
def _materialize_mcp_sdk_symbols():
    """Materialize the lazily-imported MCP SDK before each tools test.

    ``tools/mcp/client.py`` defers the ~260ms ``mcp`` SDK import until first
    real use (CLI startup perf). Tests in this directory patch SDK symbols
    (``ClientSession``, ``stdio_client``, ``_MCP_HTTP_AVAILABLE``, ...) on
    the module and expect the pre-lazy eager-import world: symbols bound,
    availability flags reflecting the installed SDK. Ensure that state up
    front so ``mock.patch`` sees real originals and ``_ensure_mcp_sdk()``
    can never clobber a patched flag mid-test (it no-ops once attempted).
    """
    try:
        from tools.mcp import connection as mcp_tool
        mcp_tool._ensure_mcp_sdk()
    except Exception:
        pass
    yield


@pytest.fixture(autouse=True)
def _clear_web_result_cache():
    """Reset the web_search TTL memo between tests.

    The memo is module-global state in tools/web_result_cache.py; without
    this, a test that exercised web_search_tool leaves a cached response
    that a later test with the same query would receive instead of its own
    mocked provider result.
    """
    from tools.web_result_cache import search_memo
    search_memo.clear()
    yield
    search_memo.clear()


def register_all_web_providers():
    """Register all bundled web-search providers into the global registry.

    This is the single source of truth for the provider list used by
    test classes that need the registry populated for dispatch checks.
    """
    from agent.web_search_registry import register_provider, _reset_for_tests
    from plugins.web.brave_free.provider import BraveFreeWebSearchProvider
    from plugins.web.ddgs.provider import DDGSWebSearchProvider
    from plugins.web.exa.provider import ExaWebSearchProvider
    from plugins.web.firecrawl.provider import FirecrawlWebSearchProvider
    from plugins.web.parallel.provider import ParallelWebSearchProvider
    from plugins.web.keenable.provider import KeenableWebSearchProvider
    from plugins.web.tavily.provider import TavilyWebSearchProvider
    from plugins.web.perplexity.provider import PerplexityWebSearchProvider
    from plugins.web.searxng.provider import SearXNGWebSearchProvider
    from plugins.web.xai.provider import XAIWebSearchProvider

    _reset_for_tests()
    for cls in (
        BraveFreeWebSearchProvider,
        DDGSWebSearchProvider,
        ExaWebSearchProvider,
        FirecrawlWebSearchProvider,
        ParallelWebSearchProvider,
        KeenableWebSearchProvider,
        TavilyWebSearchProvider,
        PerplexityWebSearchProvider,
        SearXNGWebSearchProvider,
        XAIWebSearchProvider,
    ):
        register_provider(cls())


@pytest.fixture
def grant_computer_use_approvals(monkeypatch):
    """Answer every computer_use approval prompt with "once" through the shared gate.

    computer_use fails CLOSED when nobody can answer (no interactive user, no
    gateway), so dispatch tests that only care about routing must present an
    interactive CLI with a granting callback. "once" persists nothing, so no
    grant leaks into ``approval.gate``'s session/permanent stores.
    """
    from tools.computer_use import tool as cu_tool

    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    cu_tool.set_approval_callback(lambda command, description, **kw: "once")
    yield
    cu_tool.set_approval_callback(None)


@pytest.fixture
def web_registry_populated():
    """Populate the web-search-provider registry for one test, then reset."""
    register_all_web_providers()
    yield
    from agent.web_search_registry import _reset_for_tests
    _reset_for_tests()


@pytest.fixture(autouse=True)
def _isolate_file_tool_state():
    """Give each test in tests/tools/ a clean FileLedger, ops cache, and read tracker."""
    from agent import redact
    from tools.builtin.files import state as file_state, tool as file_tools, tracking as file_tools_read_tracking

    ledger = file_state.FileLedger()
    file_tools.clear_file_ops_cache()
    file_tools_read_tracking.reset_file_dedup()
    redact._ENV_POLICY_BY_HOME.clear()
    redact._CONFIG_POLICY_BY_HOME.clear()
    with file_state.use_ledger(ledger):
        yield ledger
    file_tools.clear_file_ops_cache()
    file_tools_read_tracking.reset_file_dedup()
    redact._ENV_POLICY_BY_HOME.clear()
    redact._CONFIG_POLICY_BY_HOME.clear()
    assert not ledger._path_locks, f"leaked path locks after test: {list(ledger._path_locks)}"


@pytest.fixture
def schema_server():
    """Loopback server that records every request and serves a string schema."""
    requests = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = b'{"type": "string"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", requests
    server.shutdown()
    server.server_close()
