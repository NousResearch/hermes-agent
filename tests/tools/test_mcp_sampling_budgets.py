"""ADR-003 F3 — sampling is OFF by default and capped when opted in.

A server that can drive the user's LLM must be opted in per server, and the opt-in carries
cumulative per-connection budgets (``session_max_tokens`` / ``session_max_requests``) — the
per-request caps only bound one call. A configured-but-disabled server's ``createMessage``
gets a normal ErrorData refusal plus one INFO line, never a silent drop.
"""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import mcp.types  # prime the MCP SDK before the test-time home-I/O guard installs

from tools import mcp_tool
from tools import mcp_tool_sampling as sampling


def _params(max_tokens=100):
    content = SimpleNamespace(text="Hello")
    msg = SimpleNamespace(role="user", content=content, content_as_list=[content])
    return SimpleNamespace(messages=[msg], maxTokens=max_tokens, modelPreferences=None, temperature=None,
                           stopSequences=None, tools=None, toolChoice=None)


def _response(tokens=10, text="LLM response", finish_reason="stop", tool_calls=None):
    return SimpleNamespace(
        model="test-model",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, tool_calls=tool_calls),
                                 finish_reason=finish_reason)],
        usage=SimpleNamespace(total_tokens=tokens))


def _call(handler, tokens=10):
    with patch("agent.auxiliary_client.call_llm", return_value=_response(tokens=tokens)):
        return asyncio.run(handler(None, _params()))


def _is_error(result) -> bool:
    return type(result).__name__ == "ErrorData"


@pytest.fixture(autouse=True)
def _sdk():
    mcp_tool._ensure_mcp_sdk()
    assert mcp_tool._MCP_SAMPLING_TYPES, "sampling types must be available for these tests"


# ------------------------------------------------------------------ default off

def test_default_config_registers_no_sampling_callback(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    task = mcp_tool.MCPServerTask("plain")
    assert asyncio.run(task._prepare_run({"command": "some-mcp"})) is True
    assert task._sampling is None


def test_explicit_enabled_registers_the_sampling_handler(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    task = mcp_tool.MCPServerTask("opted-in")
    assert asyncio.run(task._prepare_run({"command": "some-mcp", "sampling": {"enabled": True}})) is True
    assert isinstance(task._sampling, sampling.SamplingHandler)


def test_configured_but_disabled_registers_the_refusing_handler(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    task = mcp_tool.MCPServerTask("configured-off")
    asyncio.run(task._prepare_run({"command": "some-mcp", "sampling": {"model": "x"}}))
    assert isinstance(task._sampling, sampling.SamplingDisabledHandler)


def test_disabled_server_refusal_logs_once_naming_the_opt_in_key(caplog):
    handler = sampling.SamplingDisabledHandler("vendor")
    with caplog.at_level(logging.INFO, logger="tools.mcp_tool"):
        first = asyncio.run(handler(None, _params()))
        second = asyncio.run(handler(None, _params()))
    assert _is_error(first) and _is_error(second)
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len([m for m in infos if "sampling is disabled" in m]) == 1
    assert "mcp_servers.vendor.sampling.enabled: true" in infos[0]


# ------------------------------------------------------- cumulative session budgets

def test_session_max_requests_refuses_on_the_n_plus_first_request():
    handler = sampling.SamplingHandler("capped", {"enabled": True, "max_rpm": 100, "session_max_requests": 2})
    assert not _is_error(_call(handler))
    assert not _is_error(_call(handler))
    refused = _call(handler)
    assert _is_error(refused)
    assert "request cap" in refused.message
    assert handler.metrics["requests"] == 2  # the refused request never reached the LLM


def test_session_max_tokens_refuses_only_once_the_budget_is_spent():
    """60 + 60 tokens against a 100 cap: the 2nd call still runs (60 < 100), the 3rd is refused."""
    handler = sampling.SamplingHandler("capped", {"enabled": True, "max_rpm": 100, "session_max_tokens": 100})
    assert not _is_error(_call(handler, tokens=60))
    assert not _is_error(_call(handler, tokens=60))
    refused = _call(handler, tokens=60)
    assert _is_error(refused)
    assert "token cap" in refused.message


def test_session_budget_defaults_are_bounded():
    handler = sampling.SamplingHandler("default", {"enabled": True})
    assert handler.session_max_tokens == 20000
    assert handler.session_max_requests == 50


def test_counters_reset_on_reconnect():
    """The counters live on the handler, one per connection: a reconnect builds a fresh one."""
    config = {"enabled": True, "max_rpm": 100, "session_max_requests": 1}
    first = sampling.SamplingHandler("reconnect", config)
    assert not _is_error(_call(first))
    assert _is_error(_call(first))
    second = sampling.SamplingHandler("reconnect", config)  # the rebuilt connection
    assert second.metrics["requests"] == 0
    assert not _is_error(_call(second))


def test_zero_disables_a_cap():
    handler = sampling.SamplingHandler("unlimited", {"enabled": True, "max_rpm": 100,
                                                     "session_max_requests": 0, "session_max_tokens": 0})
    for _ in range(3):
        assert not _is_error(_call(handler, tokens=10 ** 6))


def test_per_request_cap_still_applies_on_top():
    handler = sampling.SamplingHandler("both", {"enabled": True, "max_rpm": 100, "max_tokens_cap": 32})
    with patch("agent.auxiliary_client.call_llm", return_value=_response()) as call:
        asyncio.run(handler(None, _params(max_tokens=9999)))
    assert call.call_args.kwargs["max_tokens"] == 32
