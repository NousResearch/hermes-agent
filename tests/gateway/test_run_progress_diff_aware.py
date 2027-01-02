"""Diff-aware tool-progress truncation + raw-identity dedup (PR #24304, teknium1 review).

These integration tests drive the PRODUCTION progress path in
``gateway/run_turn_runner.py`` end-to-end (agent thread -> progress queue ->
editable bubble) via the same fixtures as ``test_run_progress_topics.py``.

They pin the two review points:

1. Truncation must not make DISTINCT commands render identically and then
   collapse to ``(×N)``: dedup keys on RAW tool identity, and the diff-aware
   renderer reveals the differing tail of a shared-prefix follow-up.
2. A TRUE repeat (identical raw command) still collapses to ``(×N)``.

Agents pace between emits with delivery-based synchronization (``_wait_render_advance``,
per tests/AGENTS.md / HX013) rather than fixed sleeps: they block until the in-flight
run's adapter has actually rendered the previous emit.
"""

import pytest

from gateway.config import Platform
from tests.gateway.test_run_progress_topics import (
    _ACTIVE_ADAPTER,
    ProgressCaptureAdapter,
    _run_with_agent,
)
from tests.waiting import wait_until


def _all_progress_text(adapter) -> str:
    """Every byte of progress the adapter ever rendered (sends + edits)."""
    parts = [call["content"] for call in adapter.sent]
    parts += [edit["content"] for edit in adapter.edits]
    return "\n".join(parts)


def _progress_renders(adapter) -> list:
    """Each rendered progress chunk (every send and every edit), newest last."""
    return [call["content"] for call in adapter.sent] + [edit["content"] for edit in adapter.edits]


def _render_count(adapter) -> int:
    return len(adapter.sent) + len(adapter.edits)


def _wait_render_advance(prev: int) -> int:
    """Delivery-based pacing (HX013, tests/AGENTS.md): block until the in-flight run's adapter has
    emitted another send/edit, instead of a fixed ``time.sleep``. Every tool emit yields at least
    one render (a new bubble, or the ``(×N)`` edit), so this both flushes the previous bubble before
    the next emit and lets the final render land before the turn ends. Returns the new count."""
    adapter = _ACTIVE_ADAPTER.get("adapter")
    wait_until(lambda: adapter is not None and _render_count(adapter) > prev,
               what="the next tool-progress render")
    return _render_count(adapter)


class CodeBlockProgressCaptureAdapter(ProgressCaptureAdapter):
    """A markdown platform that renders fenced code blocks (Slack/Discord/Matrix shape),
    so terminal progress takes the ``_progress_terminal_blocks`` code-block path."""

    supports_code_blocks = True


# Long SHARED prefix so both commands exceed the 40-char preview cap and must be
# truncated; only the trailing verb (``alpha`` / ``beta``) differs.
_SHARED_PREFIX = "cd /very/long/shared/prefix/directory/here && "


class DistinctTerminalPrefixAgent:
    """Two DISTINCT terminal commands sharing a long prefix (code-block path)."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        assert cb is not None
        n = 0
        cb("tool.started", "terminal", None, {"command": _SHARED_PREFIX + "alpha"})
        n = _wait_render_advance(n)
        cb("tool.started", "terminal", None, {"command": _SHARED_PREFIX + "beta"})
        _wait_render_advance(n)
        return {"final_response": "done", "messages": [], "api_calls": 1}


class RepeatTerminalAgent:
    """The SAME terminal command twice — a genuine repeat that MUST collapse to (×N)."""

    CMD = _SHARED_PREFIX + "alpha"

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        assert cb is not None
        n = 0
        cb("tool.started", "terminal", self.CMD, {"command": self.CMD})
        n = _wait_render_advance(n)
        cb("tool.started", "terminal", self.CMD, {"command": self.CMD})
        _wait_render_advance(n)
        return {"final_response": "done", "messages": [], "api_calls": 1}


# Long shared-prefix web_search queries: distinct raw previews, non-terminal path.
_QUERY_PREFIX = "the quick brown fox jumps over the very lazy dog number "


class DistinctPreviewAgent:
    """Two DISTINCT non-terminal previews sharing a long prefix (preview path)."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        assert cb is not None
        n = 0
        cb("tool.started", "web_search", _QUERY_PREFIX + "one", {"query": _QUERY_PREFIX + "one"})
        n = _wait_render_advance(n)
        cb("tool.started", "web_search", _QUERY_PREFIX + "two", {"query": _QUERY_PREFIX + "two"})
        _wait_render_advance(n)
        return {"final_response": "done", "messages": [], "api_calls": 1}


class SamePreviewDistinctArgsAgent:
    """Two non-terminal tool.started with the SAME preview string but DIFFERENT args
    (kvnloo review): the dedup identity must come from the raw args, so these must NOT
    collapse to (×N) even though the supplied preview text is identical."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        assert cb is not None
        n = 0
        cb("tool.started", "web_search", "Searching", {"query": "cats"})
        n = _wait_render_advance(n)
        cb("tool.started", "web_search", "Searching", {"query": "dogs"})
        _wait_render_advance(n)
        return {"final_response": "done", "messages": [], "api_calls": 1}


class SamePreviewSameArgsAgent:
    """Identical preview AND identical args twice — a genuine repeat that MUST still collapse to (×N)."""

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        cb = self.tool_progress_callback
        assert cb is not None
        n = 0
        cb("tool.started", "web_search", "Searching", {"query": "cats"})
        n = _wait_render_advance(n)
        cb("tool.started", "web_search", "Searching", {"query": "cats"})
        _wait_render_advance(n)
        return {"final_response": "done", "messages": [], "api_calls": 1}


@pytest.mark.asyncio
async def test_distinct_terminal_commands_do_not_collapse_and_show_tails(monkeypatch, tmp_path):
    """Code-block path: two commands with a shared long prefix must NOT collapse to (×N),
    and the diff-aware renderer must reveal each differing tail (alpha / beta)."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        DistinctTerminalPrefixAgent,
        session_id="sess-diff-distinct-terminal",
        config_data={"display": {"tool_progress": "all", "tool_preview_length": 40}},
        platform=Platform.SLACK,
        chat_id="C1",
        chat_type="group",
        thread_id="thread-1",
        adapter_cls=CodeBlockProgressCaptureAdapter,
    )

    assert result["final_response"] == "done"
    text = _all_progress_text(adapter)
    assert "alpha" in text, f"first command tail missing: {text!r}"
    assert "beta" in text, f"diff-aware tail of second command missing: {text!r}"
    # Distinct raw commands must never be deduped into a repeat count.
    assert "(×" not in text, f"distinct commands wrongly collapsed: {text!r}"


@pytest.mark.asyncio
async def test_true_repeat_terminal_command_collapses(monkeypatch, tmp_path):
    """The same raw command twice still collapses to a (×N) repeat count."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        RepeatTerminalAgent,
        session_id="sess-diff-repeat-terminal",
        config_data={"display": {"tool_progress": "all", "tool_preview_length": 40}},
        platform=Platform.TELEGRAM,
        chat_id="123",
        chat_type="dm",
        thread_id=None,
    )

    assert result["final_response"] == "done"
    text = _all_progress_text(adapter)
    assert "(×2)" in text, f"true repeat did not collapse to a repeat count: {text!r}"


@pytest.mark.asyncio
async def test_true_repeat_terminal_command_collapses_code_block(monkeypatch, tmp_path):
    """Same as above but on teknium1's code-block path (supports_code_blocks=True):
    a genuine repeat of the same raw command must still collapse to (×N) there too —
    the raw-key dedup keeps working when the rendered message is a fenced block."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        RepeatTerminalAgent,
        session_id="sess-diff-repeat-terminal-cb",
        config_data={"display": {"tool_progress": "all", "tool_preview_length": 40}},
        platform=Platform.SLACK,
        chat_id="C1",
        chat_type="group",
        thread_id="thread-1",
        adapter_cls=CodeBlockProgressCaptureAdapter,
    )

    assert result["final_response"] == "done"
    text = _all_progress_text(adapter)
    assert "(×2)" in text, f"true repeat on code-block path did not collapse: {text!r}"


@pytest.mark.asyncio
async def test_repeat_count_preserves_original_header(monkeypatch, tmp_path):
    """A genuine repeat of the FIRST terminal command (code-block path) must keep the original
    rendering's header in the ``(×2)`` line. The count applies to the saved original render, not a
    re-render — consecutive-terminal header suppression strips the header from a re-render, which
    would erase the ``terminal`` header the count sits on (hermes-sweeper review, point 3)."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        RepeatTerminalAgent,
        session_id="sess-diff-repeat-header",
        config_data={"display": {"tool_progress": "all", "tool_preview_length": 40}},
        platform=Platform.SLACK,
        chat_id="C1",
        chat_type="group",
        thread_id="thread-1",
        adapter_cls=CodeBlockProgressCaptureAdapter,
    )

    assert result["final_response"] == "done"
    # The chunk carrying the repeat count must still carry the "terminal" header from the original
    # render; a header-suppressed re-render would drop it.
    assert any("(×2)" in chunk and "terminal" in chunk for chunk in _progress_renders(adapter)), \
        f"repeat count lost the original header: {_progress_renders(adapter)!r}"


@pytest.mark.asyncio
async def test_distinct_nonterminal_previews_do_not_collapse(monkeypatch, tmp_path):
    """Non-terminal preview path: distinct shared-prefix previews stay distinct (no (×N))
    and the second reveals its differing tail via the threaded prev."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        DistinctPreviewAgent,
        session_id="sess-diff-distinct-preview",
        config_data={"display": {"tool_progress": "all", "tool_preview_length": 40}},
        platform=Platform.TELEGRAM,
        chat_id="123",
        chat_type="dm",
        thread_id=None,
    )

    assert result["final_response"] == "done"
    text = _all_progress_text(adapter)
    assert "two" in text, f"diff-aware tail of second preview missing: {text!r}"
    assert "(×" not in text, f"distinct previews wrongly collapsed: {text!r}"


@pytest.mark.asyncio
async def test_same_preview_distinct_args_do_not_collapse(monkeypatch, tmp_path):
    """Constant preview, different args (kvnloo review): two web_search calls both previewed
    as "Searching" but with different queries must NOT be counted as a repeat — the dedup
    identity derives from the raw args, not the shared preview string."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        SamePreviewDistinctArgsAgent,
        session_id="sess-diff-same-preview-distinct-args",
        config_data={"display": {"tool_progress": "all", "tool_preview_length": 40}},
        platform=Platform.TELEGRAM,
        chat_id="123",
        chat_type="dm",
        thread_id=None,
    )

    assert result["final_response"] == "done"
    text = _all_progress_text(adapter)
    assert "(×" not in text, f"distinct args wrongly collapsed on a shared preview: {text!r}"


@pytest.mark.asyncio
async def test_true_repeat_nonterminal_same_args_collapses(monkeypatch, tmp_path):
    """Identical preview AND identical args twice still collapses to a (×2) repeat count —
    deriving the key from args must not break genuine repeats."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        SamePreviewSameArgsAgent,
        session_id="sess-diff-repeat-nonterminal",
        config_data={"display": {"tool_progress": "all", "tool_preview_length": 40}},
        platform=Platform.TELEGRAM,
        chat_id="123",
        chat_type="dm",
        thread_id=None,
    )

    assert result["final_response"] == "done"
    text = _all_progress_text(adapter)
    assert "(×2)" in text, f"true non-terminal repeat did not collapse: {text!r}"


def test_last_preview_raw_records_uncapped_text():
    """``_progress_build_message`` must record the UNCAPPED preview as ``last_preview_raw`` (threaded
    as ``prev`` next call), not the already-capped render — else the diff-aware divergence anchors at
    the old 40-char cut (hermes-sweeper review, point 1)."""
    from types import SimpleNamespace

    from gateway.run_turn_runner import TurnRunner

    long_query = "supercalifragilistic-" + "x" * 200
    capped_preview = long_query[:40]  # what tool_executor passes in: already cut to the preview cap
    ctx = SimpleNamespace(source=None, progress_mode="all", last_was_terminal_block=[False],
                          last_preview_raw=[None])
    runner = SimpleNamespace(_delivery_adapter_for=lambda source: None)
    # Incoming preview is already capped, but the full args rebuild the uncapped text.
    TurnRunner(runner, ctx)._progress_build_message("web_search", capped_preview, {"query": long_query})

    stored = ctx.last_preview_raw[0]
    assert stored is not None and len(stored) > 40, f"preview was stored capped: {stored!r}"
    assert long_query in stored, f"stored preview is the capped render, not the uncapped text: {stored!r}"
