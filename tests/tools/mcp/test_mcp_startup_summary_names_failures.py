"""The MCP startup summary names every failing server with its reason (#114746).

``MCP: registered N tool(s) from M server(s) (2 failed)`` left the failing identity diagnosable
only by elimination from the per-server ``registered`` lines, and a candidate skipped for its
retry cooldown never got a per-server WARNING at all.
"""

from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
_mcp_store = _get_mcp_runtime_store()
from tools.mcp import models as _mcp_models
import logging
from types import SimpleNamespace

import pytest

from tools.mcp.models import _server_key


@pytest.fixture
def _clean_registry():
    from tools.mcp import connection as mcp_tool

    yield
    with _mcp_store.lock:
        for name in ("ghost", "cooled", "ok"):
            _mcp_store.servers.pop(_server_key(name), None)
            _mcp_store.connect_errors.pop(_server_key(name), None)
            _mcp_store.connect_retry_after.pop(_server_key(name), None)
            _mcp_store.connecting.discard(_server_key(name))


def _summaries(caplog):
    return [r.getMessage() for r in caplog.records if "tool(s) from" in r.getMessage()]


@pytest.mark.no_isolate
def test_register_summary_names_failed_server_with_reason(monkeypatch, tmp_path, caplog, _clean_registry):
    """Production path: ``register_mcp_servers`` with a stdio command that cannot start. The
    summary line itself carries the server name and the recorded connect error."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools.mcp import connection as mcp_tool
    from tools.mcp.manager import register_mcp_servers

    monkeypatch.setattr(_mcp_models, "_MAX_INITIAL_CONNECT_RETRIES", 1)
    monkeypatch.setattr(_mcp_models, "_MAX_BACKOFF_SECONDS", 0.1)
    missing = str(tmp_path / "no-such-mcp-binary")

    with caplog.at_level(logging.INFO, logger="tools.mcp.client"):
        register_mcp_servers({"ghost": {"command": missing, "connect_timeout": 15}})

    summaries = _summaries(caplog)
    assert len(summaries) == 1, summaries
    assert "ghost" in summaries[0]
    assert "no-such-mcp-binary" in summaries[0]


def test_summary_marks_candidate_skipped_for_cooldown(caplog, _clean_registry):
    """A candidate this pass never attempted (still inside its retry cooldown) has no fresh
    connect error: it is named with an explicit "not attempted" reason instead of vanishing
    into the count; a healthy server keeps the summary unchanged."""
    from tools.mcp import connection as mcp_tool
    from tools.mcp.manager import _log_summary

    with _mcp_store.lock:
        _mcp_store.servers[_server_key("ok")] = SimpleNamespace(_registered_tool_names=["t1", "t2"])
    with caplog.at_level(logging.INFO, logger="tools.mcp.client"):
        _log_summary("  MCP:", ["ok", "cooled"])

    summaries = _summaries(caplog)
    assert len(summaries) == 1 and "cooled" in summaries[0] and "cooldown" in summaries[0], summaries
