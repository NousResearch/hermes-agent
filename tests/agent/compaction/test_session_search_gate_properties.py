"""Compaction names ``session_search`` only to a session that can call it (#177109), zero mocks.

Every case drives shipped code end to end: a real ``ContextCompressor`` (or a real ``AIAgent`` and the compressor
its init builds) runs ``compress()``, and the summary model is a real loopback HTTP server speaking the chat
completions stream. The contract:

1. The recovery footer, the anchor index and every demoted tail stub name ``session_search`` iff the session's
   callable tools include it, or the toolset is unknown (``None``).
2. Without the tool the footer still states how many messages were compacted (clients read that count) and every
   archive is still named by the session id.
3. An agent's callable tools are its direct tools plus the deferred tools its ``tool_call`` bridge reaches; the
   compressor reads them live, so a toolset change after init is honoured. A stand-in that compacts a live session
   with a reduced toolset (gateway hygiene, manual ``/compress``) reports unknown and keeps the pointers.
"""

from __future__ import annotations

import contextlib
import json
import tempfile
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Optional

import pytest

import hermes_scope

from hypothesis import HealthCheck, given, settings, strategies as st

from agent.compaction.context_compressor import ContextCompressor
from session_rules.turns import _content_text_for_contains, is_compaction_summary_message

Row = dict[str, Any]
SETTINGS = settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow,
                                                                          HealthCheck.function_scoped_fixture])
SUMMARY_REPLY = "## Goal\nKeep fixing the failing build.\n## Progress\nRan the listed steps."
_FOOTER_COUNT = "compacted message(s) remain fully preserved in session history."
_DEMOTED = "output demoted at compaction"
_SID = "sess-gate"


# -- the summary model: a real loopback chat-completions server ------------------------------------------------


class _SummaryModel(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if self.path.endswith("/chat/completions") and request.get("stream"):
            base = {"id": "gate", "object": "chat.completion.chunk", "created": 0, "model": "test-model"}
            chunks = [
                {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": SUMMARY_REPLY},
                                      "finish_reason": None}]},
                {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                {**base, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}},
            ]
            body = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
            content_type = "text/event-stream"
        elif self.path.endswith("/chat/completions"):
            body = json.dumps({"id": "gate", "object": "chat.completion", "created": 0, "model": "test-model",
                               "choices": [{"index": 0, "finish_reason": "stop",
                                            "message": {"role": "assistant", "content": SUMMARY_REPLY}}],
                               "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}}).encode()
            content_type = "application/json"
        else:
            body, content_type = b"{}", "application/json"
        self.send_response(200)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture(scope="module")
def summary_url() -> Iterator[str]:
    server = HTTPServer(("127.0.0.1", 0), _SummaryModel)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()


@contextlib.contextmanager
def _example_home() -> Iterator[Path]:
    """Each generated example in its own Hermes home: ``compress()`` writes archives under ``<home>/cache``."""
    with tempfile.TemporaryDirectory(prefix="ss-gate-") as home, hermes_scope.push_state(home=home):
        yield Path(home)


# -- transcripts ------------------------------------------------------------------------------------------------


def _transcript(rounds: int, size: int, pr: int) -> list[Row]:
    """A user ask full of exact identifiers (so the anchor index is written) and *rounds* terminal rounds whose
    outputs are big enough to be demoted once they fall behind the newest kept rounds."""
    rows: list[Row] = [{"role": "system", "content": "sys"},
                       {"role": "user", "content": f"Fix PR #{pr}: /tmp/proj/main.py and /tmp/proj/util.py fail."}]
    for i in range(rounds):
        cid = f"call_{i}"
        rows.append({"role": "assistant", "content": f"step {i} on /tmp/proj/main.py", "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": "terminal", "arguments": json.dumps({"command": f"make step{i}"})}}]})
        unit = f"step {i} output line\n"
        rows.append({"role": "tool", "tool_call_id": cid, "content": (unit * (size // len(unit) + 1))[:size]})
    rows.append({"role": "user", "content": "keep going"})
    return rows


def _texts(rows: list[Row]) -> list[str]:
    return [_content_text_for_contains(r.get("content")) for r in rows]


def _summary_text(rows: list[Row]) -> str:
    return "\n".join(_content_text_for_contains(r.get("content")) for r in rows if is_compaction_summary_message(r))


def _demoted(rows: list[Row]) -> list[str]:
    return [t for r, t in zip(rows, _texts(rows)) if r.get("role") == "tool" and _DEMOTED in t]


def _archives(home: Path) -> list[Path]:
    root = home / "cache" / "pruned"
    return sorted(root.iterdir()) if root.is_dir() else []


# -- 1 + 2. the compressor's gate --------------------------------------------------------------------------------

_NAMES = st.one_of(st.none(), st.frozensets(st.sampled_from(
    ["read_file", "terminal", "search_files", "session_search", "tool_call", "todo"])))


@SETTINGS
@given(names=_NAMES, rounds=st.integers(10, 22), size=st.sampled_from([1_600, 2_400]),
       pr=st.integers(1_000, 99_999))
def test_recovery_text_names_session_search_iff_the_session_can_call_it(
        summary_url: str, names: Optional[frozenset[str]], rounds: int, size: int, pr: int) -> None:
    with _example_home() as home:
        _check_gate(summary_url, names, rounds, size, pr, home)


def _check_gate(summary_url: str, names: Optional[frozenset[str]], rounds: int, size: int, pr: int,
                home: Path) -> None:
    c = ContextCompressor(model="test-model", base_url=summary_url, api_key="test-key-1234567890",
                          provider="custom", quiet_mode=True, config_context_length=100_000,
                          protect_first_n=1, protect_last_n=2, tail_mode="lean")
    c.on_session_start(_SID)
    c.bind_tool_names(lambda: names)
    allowed = names is None or "session_search" in names

    out = c.compress(_transcript(rounds, size, pr), force=True)

    summary = _summary_text(out)
    assert SUMMARY_REPLY.splitlines()[1] in summary  # the loopback model answered; no fallback summary
    assert ("session_search" in summary) == allowed
    assert ("session_search query anchors" in summary) == allowed
    assert _FOOTER_COUNT in summary  # the count clients read survives without the tool
    demoted = _demoted(out)
    assert demoted, "the transcript must demote tail tool results"
    assert all(("session_search(" in t) == allowed for t in demoted)
    assert all(_DEMOTED in t for t in demoted)
    archives = _archives(home)
    assert archives and all(a.name.startswith(_SID) for a in archives)  # named by the session either way
    assert any("session_search" in t for t in _texts(out)) == allowed


@SETTINGS
@given(names=_NAMES)
def test_fixed_names_and_bound_reader_agree(names: Optional[frozenset[str]]) -> None:
    """Setting ``available_tool_names`` and binding a reader returning the same names are one contract."""
    fixed = ContextCompressor(model="test-model", quiet_mode=True, config_context_length=100_000)
    fixed.available_tool_names = names
    bound = ContextCompressor(model="test-model", quiet_mode=True, config_context_length=100_000)
    bound.bind_tool_names(lambda: names)
    assert fixed.available_tool_names == bound.available_tool_names == names
    assert fixed._session_search_available() == bound._session_search_available() == (
        names is None or "session_search" in names)


def test_a_failing_reader_is_unknown_and_keeps_the_pointers() -> None:
    c = ContextCompressor(model="test-model", quiet_mode=True, config_context_length=100_000)

    def broken() -> frozenset[str]:
        raise RuntimeError("tool registry unavailable")

    c.bind_tool_names(broken)
    assert c.available_tool_names is None and c._session_search_available()


# -- 3. a real AIAgent wires its callable tools into the compressor it builds --------------------------------------


def _agent(home: Path, summary_url: str, toolsets: list[str], tool_search: str) -> Any:
    (home / "config.yaml").write_text(
        "compression:\n  enabled: true\n  tail_mode: lean\n"
        f"tools:\n  tool_search:\n    enabled: {tool_search}\n", encoding="utf-8")
    from run_agent import AIAgent

    agent = AIAgent(api_key="test-key-1234567890", base_url=summary_url, model="test-model", provider="custom",
                    quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=toolsets,
                    session_id=_SID)
    agent.save_trajectories = False
    return agent


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    root = tmp_path / "hermes_home"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    with hermes_scope.push_state(home=str(root)):
        yield root


@pytest.mark.parametrize(("toolsets", "tool_search", "direct", "bridge", "allowed"), [
    pytest.param(["file", "terminal"], "off", False, False, False, id="no-session_search"),
    pytest.param(["file", "terminal", "todo"], "on", False, True, False, id="bridge-without-session_search"),
    pytest.param(["file", "terminal", "session_search"], "off", True, False, True, id="session_search-direct"),
    pytest.param(["file", "terminal", "session_search"], "on", False, True, True, id="session_search-via-tool_search"),
])
def test_agent_compaction_follows_the_agents_callable_tools(
        home: Path, summary_url: str, toolsets: list[str], tool_search: str, direct: bool, bridge: bool,
        allowed: bool) -> None:
    agent = _agent(home, summary_url, toolsets, tool_search)
    assert ("session_search" in agent.valid_tool_names) == direct
    assert ("tool_call" in agent.valid_tool_names) == bridge

    out = agent.context_compressor.compress(_transcript(16, 2_000, 4242), force=True)

    summary = _summary_text(out)
    assert ("session_search" in summary) == allowed
    assert _FOOTER_COUNT in summary
    demoted = _demoted(out)
    assert demoted and all(("session_search(" in t) == allowed for t in demoted)
    archives = _archives(home)
    assert archives and all(a.name.startswith(_SID) for a in archives)


def test_agent_toolset_change_after_init_reaches_the_compressor(home: Path, summary_url: str) -> None:
    agent = _agent(home, summary_url, ["file", "terminal", "session_search"], "off")
    assert agent.context_compressor._session_search_available()
    agent.valid_tool_names = agent.valid_tool_names - {"session_search"}
    assert not agent.context_compressor._session_search_available()
    summary = _summary_text(agent.context_compressor.compress(_transcript(12, 2_000, 777), force=True))
    assert "session_search" not in summary and _FOOTER_COUNT in summary


def test_reduced_toolset_stand_in_keeps_the_live_sessions_pointers(home: Path, summary_url: str) -> None:
    """Gateway hygiene and manual /compress compact a live session through a memory-only agent seeded with the
    live prompt; that agent's tools are not the ones the summary's reader has."""
    from gateway.run import _seed_hygiene_system_prompt

    agent = _agent(home, summary_url, ["memory"], "on")
    assert "session_search" not in agent.valid_tool_names
    _seed_hygiene_system_prompt(agent, None)
    assert agent.context_compressor.available_tool_names is None
    summary = _summary_text(agent.context_compressor.compress(_transcript(12, 2_000, 555), force=True))
    assert "session_search(query=" in summary


class _SlottedOwner:
    """An owner that cannot be weakly referenced, like the gateway's resident stand-ins."""

    __slots__ = ("disabled_toolsets", "enabled_toolsets", "valid_tool_names")

    def __init__(self, names: Optional[set[str]]) -> None:
        self.valid_tool_names, self.enabled_toolsets, self.disabled_toolsets = names, None, None


@pytest.mark.parametrize(("names", "expected"), [
    pytest.param({"read_file", "session_search"}, frozenset({"read_file", "session_search"}), id="declared"),
    pytest.param(None, None, id="undeclared-is-unknown"),
])
def test_reader_over_an_owner_without_weak_references(names: Optional[set[str]],
                                                      expected: Optional[frozenset[str]]) -> None:
    from agent.context_engine.host import callable_tool_names_reader

    assert callable_tool_names_reader(_SlottedOwner(names))() == expected
