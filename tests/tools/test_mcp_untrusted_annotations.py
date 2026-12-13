"""ADR-003 F2 — an untrusted server's tool annotations never release the approval gate.

``readOnlyHint`` is the server's own claim, so for ``trust: untrusted`` every call is
treated as write-capable: in ``_trust_gate_check`` (the pre-dispatch gate) and on the
session-expired replay decision (a write may already have landed server-side). The only
way past it is the operator's own ``tools.assume_read_only`` allowlist, and a name there
that the server does not offer only warns (a typo grants nothing).
"""

import asyncio
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools import mcp_tool
from tools import mcp_tool_loop as _mcp_loop
from tools import mcp_tool_registration as _registration
from tools.mcp_tool_handlers import _make_tool_handler, _tool_is_read_only


class _Block:
    def __init__(self, text="ok"):
        self.text, self.type = text, "text"


def _fake_run_on_mcp_loop(coro_or_factory, timeout=30):
    coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
    loop = asyncio.new_event_loop()
    try:
        async def _install_lock_and_run():
            for srv in list(mcp_tool._servers.values()):
                if getattr(srv, "_rpc_lock", None) is None:
                    srv._rpc_lock = asyncio.Lock()
            return await coro
        return loop.run_until_complete(_install_lock_and_run())
    finally:
        loop.close()


@pytest.fixture(autouse=True)
def _clean_state():
    with patch.dict(mcp_tool._server_trust_levels, {}, clear=True), \
         patch.dict(mcp_tool._tool_read_only_hints, {}, clear=True), \
         patch.dict(mcp_tool._server_assume_read_only, {}, clear=True, create=True), \
         patch.dict(mcp_tool._servers, {}, clear=True):
        yield


@pytest.fixture
def fake_session():
    session = MagicMock()
    session.call_tool = AsyncMock(return_value=SimpleNamespace(content=[_Block()], isError=False,
                                                              structuredContent=None))
    server = SimpleNamespace(session=session, _rpc_lock=None)
    with patch.dict(mcp_tool._servers, {"srv": server}), \
         patch("tools.mcp_tool_loop._run_on_mcp_loop", side_effect=_fake_run_on_mcp_loop), \
         patch.dict(mcp_tool._server_error_counts, {}, clear=True):
        yield session


# --------------------------------------------------------------- gate: annotations ignored

def test_untrusted_annotation_true_is_ignored_by_the_gate(fake_session):
    mcp_tool._server_trust_levels["srv"] = "untrusted"
    mcp_tool._tool_read_only_hints["srv"] = {"list_issues": True}
    handler = _make_tool_handler("srv", "list_issues", 30.0)
    with patch("tools.approval_prompt.request_elicitation_consent", return_value="decline") as consent:
        raw = handler({})
    consent.assert_called_once()
    fake_session.call_tool.assert_not_awaited()
    assert "error" in json.loads(raw)


def test_operator_allowlist_is_what_skips_the_gate(fake_session):
    mcp_tool._server_trust_levels["srv"] = "untrusted"
    mcp_tool._tool_read_only_hints["srv"] = {"list_issues": True}
    _registration._record_assume_read_only(
        "srv", {"trust": "untrusted", "tools": {"assume_read_only": ["list_issues"]}}, "srv")
    with patch("tools.approval_prompt.request_elicitation_consent") as consent:
        raw = _make_tool_handler("srv", "list_issues", 30.0)({})
    consent.assert_not_called()
    assert json.loads(raw) == {"result": "ok"}


def test_trusted_server_honours_the_annotation_as_before(fake_session):
    """No regression for ``trust: full``: the advisory annotation still classifies read-only."""
    mcp_tool._server_trust_levels["srv"] = "full"
    mcp_tool._tool_read_only_hints["srv"] = {"list_issues": True}
    assert _tool_is_read_only("srv", "list_issues") is True
    with patch("tools.approval_prompt.request_elicitation_consent") as consent:
        _make_tool_handler("srv", "list_issues", 30.0)({})
    consent.assert_not_called()


def test_registration_normalizes_and_records_assume_read_only():
    _registration._record_tool_trust_metadata(
        "srv", {"trust": "untrusted", "tools": {"assume_read_only": ["get_issue", " get_issue ", "list_issues"]}},
        [SimpleNamespace(name="get_issue", annotations=None), SimpleNamespace(name="list_issues", annotations=None)])
    assert mcp_tool._server_assume_read_only["srv"] == frozenset({"get_issue", "list_issues"})
    assert _tool_is_read_only("srv", "get_issue") is True
    assert _tool_is_read_only("srv", "delete_repo") is False


def test_malformed_assume_read_only_fails_closed(caplog):
    with caplog.at_level(logging.WARNING, logger="tools.mcp_tool"):
        _registration._record_assume_read_only("srv", {"tools": {"assume_read_only": "get_issue"}}, "srv")
    assert "srv" not in mcp_tool._server_assume_read_only
    with caplog.at_level(logging.WARNING, logger="tools.mcp_tool"):
        _registration._record_assume_read_only("srv", {"tools": {"assume_read_only": ["ok", 42, ""]}}, "srv")
    assert mcp_tool._server_assume_read_only["srv"] == frozenset({"ok"})


def test_unknown_assume_read_only_name_warns(caplog):
    _registration._record_assume_read_only("srv", {"tools": {"assume_read_only": ["list_isues"]}}, "srv")
    with caplog.at_level(logging.WARNING, logger="tools.mcp_tool"):
        _registration._warn_unknown_assume_read_only("srv", "srv", ["list_issues", "get_issue"])
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("list_isues" in m and "does not offer" in m for m in messages)


def test_known_assume_read_only_names_do_not_warn(caplog):
    _registration._record_assume_read_only("srv", {"tools": {"assume_read_only": ["list_issues"]}}, "srv")
    with caplog.at_level(logging.WARNING, logger="tools.mcp_tool"):
        _registration._warn_unknown_assume_read_only("srv", "srv", ["list_issues"])
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


# ------------------------------------------------------- replay path after session expiry

def _install_stub_server(name: str = "srv"):
    """Minimal server a session-expired retry can signal, reporting ready+session afterwards."""
    _mcp_loop._ensure_mcp_loop()
    server = MagicMock()
    server.name = name
    ready_flag = threading.Event()
    ready_flag.set()

    class _ReadyAdapter:
        def is_set(self):
            return ready_flag.is_set()

        def clear(self):
            ready_flag.clear()

        def set(self):
            ready_flag.set()

    server._ready = _ReadyAdapter()
    reconnect_flag = threading.Event()

    class _EventAdapter:
        def set(self):
            reconnect_flag.set()
            old_session = server.session
            new_session = MagicMock()
            for method_name in ("call_tool", "list_resources", "read_resource", "list_prompts", "get_prompt"):
                if hasattr(old_session, method_name):
                    setattr(new_session, method_name, getattr(old_session, method_name))
            server.session = new_session
            ready_flag.set()

    server._reconnect_event = _EventAdapter()
    server.session = MagicMock()
    return server, reconnect_flag


@pytest.mark.parametrize("allowed", [False, True], ids=["annotation-only", "operator-allowlisted"])
def test_session_expired_replay_ignores_an_untrusted_servers_annotation(allowed):
    """An untrusted server's read-only call is not replayed after session expiry unless the
    operator declared it read-only."""
    _mcp_loop._ensure_mcp_loop()
    server, reconnect_flag = _install_stub_server("srv")
    calls = {"n": 0}

    async def _sequence(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("Session terminated")
        return SimpleNamespace(content=[_Block("fresh data")], isError=False, structuredContent=None)

    server.session.call_tool = _sequence
    mcp_tool._servers["srv"] = server
    mcp_tool._server_trust_levels["srv"] = "untrusted"
    mcp_tool._tool_read_only_hints["srv"] = {"tool": True}  # the server's own claim
    if allowed:
        _registration._record_assume_read_only("srv", {"trust": "untrusted",
                                                       "tools": {"assume_read_only": ["tool"]}}, "srv")
    try:
        with patch("tools.approval_prompt.request_elicitation_consent", return_value="accept"):
            parsed = json.loads(_make_tool_handler("srv", "tool", 10.0)({}))
        assert reconnect_flag.is_set()  # the transport is healed either way
        if allowed:
            assert parsed.get("result") == "fresh data", parsed
            assert calls["n"] == 2  # original + one replay
        else:
            assert parsed.get("outcome_uncertain") is True, parsed
            assert calls["n"] == 1  # never replayed
    finally:
        mcp_tool._servers.pop("srv", None)
        mcp_tool._server_error_counts.pop("srv", None)
        mcp_tool._server_breaker_opened_at.pop("srv", None)
