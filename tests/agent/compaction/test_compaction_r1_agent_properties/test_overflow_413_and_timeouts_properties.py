"""Zero-mock properties: provider overflow (413 / context-length 400 / long-context 429) recovery, the compaction
lifecycle status contract, automatic-compaction status engines, the turn-start preflight gate, interrupts before
the first request, overflow recovery after a turn-start compaction, the native-checkpoint usage latch, and the
compression time budgets (owned idle/total timeout,
opt-in hard ceiling over a prompt-reading summariser, deterministic-fallback budget, deadline-before-start, the
caller-fence direct path, the thread-local timeout outcome).

Replaces (legacy mock suites, to be deleted):

* ``tests/agent/test_413_compression.py``
* ``tests/agent/test_compression_hard_ceiling.py``
* ``tests/agent/test_compress_context_progress_timeout.py``

Every agent example drives a real ``AIAgent`` routed to the loopback ``FakeLLMServer`` with a private real SQLite
store opened per example inside its own ``TemporaryDirectory``, a real ``ContextCompressor`` and a real
``config.yaml`` in the isolated ``HERMES_HOME``. Failures are real failure modes: HTTP 413/400/429 bodies, a
summariser that ``Hang``s or stalls mid-stream, a summary route that errors, a compression lease held in the store
by another holder, an interrupt requested through ``AIAgent.interrupt``. No ``unittest.mock``, no ``patch``, no
monkeypatching of production code.

Stand-ins, each at a boundary:

* ``FakeLLMServer`` (network boundary): main and auxiliary chat completions; ``Raw`` sends a provider error body
  (or a streamed answer without ``usage``) verbatim. ``_PromptReadingSummariser`` is a second loopback server
  that streams llama-server ``prompt_progress`` chunks (FakeLLMServer cannot), the only way to make prompt
  reading extend the compaction deadline.
* ``_LcmEngine`` is a ``ContextCompressor`` subclass (plugin boundary: the ``ContextEngine`` status contract) that
  only overrides ``get_automatic_compaction_status_message``; the silent engine sets the contract attribute
  ``emit_automatic_compaction_status = False`` on the real compressor. ``_RecordingEngine`` overrides only
  ``compress`` to record the thread it ran on and change nothing.
* Worker callables handed to ``run_compress_context_with_progress_timeout`` are inputs of that public helper; a
  ``CompressionCommitFence(monotonic=...)`` clock is a constructor input (here: later on every thread but the
  caller's, i.e. the deadline passed before the pooled job started).
* ``_Holder`` is a plain object for the thread-local timeout-outcome helpers, which accept any object with a
  ``__dict__``; its ``_YieldingDict`` attribute dict yields the GIL when the timeout state is read, so the other
  thread's first write lands inside this thread's check-then-create on every round.
* State inputs the way a model switch / a previous turn leaves them: the compressor's ``context_length`` /
  ``threshold_tokens`` / ``last_prompt_tokens``, ``agent._cached_system_prompt`` (a previous turn's prompt),
  ``note_usage_less_response`` / ``note_native_compaction_checkpoint`` (the engine's own public latches).

Not reachable here (left to the legacy file): the restored Codex native-checkpoint latch needs the chatgpt.com
Responses route, which neither loopback server speaks; the "insufficient progress" block on a second mid-turn pass is
shadowed in every real flow by the post-compaction wait for real usage.
"""

from __future__ import annotations

import contextvars
import json
import os
import sqlite3
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest
from hypothesis import HealthCheck, Phase, event, example, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import ContextCompressor
from agent.compaction.conversation_compression import (
    COMPACTION_DONE_STATUS,
    COMPACTION_STATUS,
    COMPACTION_STATUS_MARKER,
    COMPACTION_UNCHANGED_STATUS,
    CompressionCommitFence,
)
from agent.compaction.persistence.locks import (
    context_compression_timed_out,
    mark_context_compression_timed_out,
    reset_context_compression_timeout_outcome,
    run_compress_context_with_progress_timeout,
)
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import (
    Error, FakeLLMServer, Hang, Raw, StallMidStream, Text, ToolCall, write_hermes_home,
)
from tests.fixtures.storage_seed import seed_messages, seed_session

_SID = "r1w1"
_SUMMARY = "## Goal\nKeep going.\n## Progress\nEarlier turns were summarised.\n"
_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)


def _slow(n: int) -> settings:
    return settings(max_examples=n, deadline=None, phases=_PHASES, suppress_health_check=[HealthCheck.too_slow])


# -- harness ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(autouse=True)
def _home(_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))


def _configure(srv: FakeLLMServer, extra: str = "", *, model_extra: str = "") -> None:
    """The profile's config.yaml, written before the agent (and any config read) exists."""
    # Durability is not under test: skip fsync on the per-example stores (the runner's TMPDIR is on disk).
    home = write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url,
                             extra_config="database:\n  synchronous: 'off'\n" + extra)
    text = (home / "config.yaml").read_text(encoding="utf-8").replace("api_max_retries: 1", "api_max_retries: 3")
    text = text.replace("  context_length: 128000\n", "  context_length: 128000\n" + model_extra)
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _is_title(record: dict) -> bool:
    return "You name chat sessions" in json.dumps(record["body"].get("messages"))


def _aux(events: list, answer: Any = None, *, first_only: bool = False) -> Callable[[dict], Any]:
    """Answer session-title requests at once; log each summary request into ``events`` and answer it with
    ``answer`` (only the first one when ``first_only``: a client retry behind a stall must not wedge a pool worker)."""
    def respond(record: dict) -> Any:
        if _is_title(record):
            return Text("A title")
        events.append(("summary", ""))
        if answer is None or (first_only and len(events) > 1):
            return Text(_SUMMARY)
        return answer
    return respond


def _drain_pool(timeout: float = 15.0) -> None:
    """Wait until every compression admission slot is free (read-only on the shared pool's admission counter), so a
    budget is never charged for a previous example's unwinding worker."""
    import agent.compaction.conversation_compression as cc

    deadline = time.monotonic() + timeout
    while cc._compress_admitted_count:
        assert time.monotonic() < deadline, "compression admission slots never drained"
        time.sleep(0.02)


@dataclass
class _Session:
    agent: Any
    store: Any
    home: Path
    events: list = field(default_factory=list)
    rows: list = field(default_factory=list)

    def stored(self) -> list[dict]:
        return [m.as_openai_message() for m in self.store.messages.read_conversation(self.agent.session_id)]

    def lifecycle(self) -> list[str]:
        return [msg for kind, msg in self.events if kind == "lifecycle"]

    def kinds(self) -> list[str]:
        return [kind for kind, _ in self.events]


@contextmanager
def _session(srv: FakeLLMServer, history: list[dict] = (), *, window: int = 128_000, threshold: int = 96_000,
             toolsets: tuple[str, ...] = ("todo",), engine: Any = None) -> Iterator[_Session]:
    from run_agent import AIAgent

    with tempfile.TemporaryDirectory(prefix="r1w1-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        seed_session(store, _SID, "cli")
        if history:
            seed_messages(store, _SID, *history)
        agent = AIAgent(base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=list(toolsets),
                        session_id=_SID, persistence=store, max_iterations=6)
        if engine is not None:
            agent.context_compressor = engine
            engine.bind_session_state(agent._session_db, _SID, persistence=store)
        agent.context_compressor.prepared_compaction = None  # summaries inline, in one order
        agent.context_compressor.context_length = window
        agent.context_compressor.threshold_tokens = threshold
        s = _Session(agent, store, Path(tmp))
        agent.status_callback = lambda kind, msg: s.events.append((kind, str(msg)))
        s.rows = [m.as_openai_message() for m in store.messages.read_conversation(_SID)]
        try:
            yield s
        finally:
            from agent.title_generator import wait_for_title_upgrades

            wait_for_title_upgrades()  # a background title write must land before the store goes away
            srv.drop_unconsumed()
            agent.close()
            store.close()


def _history(n: int, chars: int) -> list[dict]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"record {i} " + "x" * chars} for i in range(n)]


def _tokens_of(body: dict) -> int:
    return len(json.dumps(body)) // 4


# -- 1. provider overflow recovery, end to end -----------------------------------------------------------------

_VISION_HISTORY = [
    {"role": "user", "content": "please inspect this page"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_vision", "type": "function", "function": {"name": "browser_vision", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "call_vision", "name": "browser_vision", "content": [
        {"type": "text", "text": "Screenshot of the dashboard"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "a" * 2000}}]},
]
_TOO_LARGE = json.dumps({"error": {"message": "Request entity too large", "type": "invalid_request_error"}})
_LIMIT_400 = ("This model's maximum context length is 262144 tokens. However, your messages resulted in "
              "271877 tokens.")


def _usage_less_answer(text: str) -> Raw:
    """A streamed answer with no ``usage`` at all (some OpenAI-compatible endpoints omit it)."""
    chunks = [{"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "fake-model",
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
              for delta, finish in (({"role": "assistant", "content": text}, None), ({}, "stop"))]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return Raw(body, status=200, content_type="text/event-stream")


@_slow(1)
@example(kind="413_vision")
@example(kind="400_limit")
@given(kind=st.sampled_from(["413_vision", "400_limit"]))
def test_provider_overflow_recovers_the_turn(_llm: FakeLLMServer, kind: str) -> None:
    """A 413 that compression cannot shrink (too few rows) strips the retained vision payload and retries with the
    text kept. A context-length 400 naming a smaller window
    persists that limit (before the retry, which reports no usage) and compresses once. Either way the turn
    completes and the store keeps the user turn once and the recovered answer last."""
    vision = kind == "413_vision"
    _configure(_llm, model_extra="  supports_vision: true\n" if vision else "")
    events: list = []
    first = Raw(_TOO_LARGE, status=413) if vision else Error(400, _LIMIT_400)
    answer = "Recovered after image eviction" if vision else "Recovered without usage metadata"
    _llm.reset(script=[first, Text(answer) if vision else _usage_less_answer(answer)], aux=_aux(events))
    history = [] if vision else _history(30, 3_000)
    window = 128_000 if vision else 1_000_000
    with _session(_llm, history, window=window, threshold=int(window * 0.75)) as s:
        result = s.agent.run_conversation("continue", conversation_history=_VISION_HISTORY if vision else s.rows)
        event(kind)
        assert result.get("completed") is True and result.get("final_response") == answer, result.get("final_response")
        rejected, retried = _llm.main_requests()
        if vision:
            first_tool = next(m for m in rejected["messages"] if m["role"] == "tool")
            retried_tool = next(m for m in retried["messages"] if m["role"] == "tool")
            assert "data:image" in str(first_tool["content"])
            assert "data:image" not in str(retried_tool["content"])
            assert "Screenshot of the dashboard" in str(retried_tool["content"])
        else:
            from agent.model_metadata import get_cached_context_length

            assert events == [("summary", "")], events
            # A local endpoint's row belongs to the credential that probed it (the session's own key).
            assert get_cached_context_length("fake-model", _llm.base_url, api_key=s.agent.api_key) == 262_144
            assert get_cached_context_length("fake-model", _llm.base_url, api_key="other-route") is None
            assert s.agent.context_compressor.context_length == 262_144
            assert len(json.dumps(retried)) < len(json.dumps(rejected))
        stored = s.stored()
        assert stored[-1]["role"] == "assistant" and stored[-1]["content"] == answer, stored[-2:]
        assert [m["content"] for m in stored if m["role"] == "user"].count("continue") == 1


# -- 2. the turn's user message is durable before the provider is called ----------------------------------------


@_slow(1)
@example(prior=0)
@given(prior=st.integers(0, 4))
def test_user_turn_is_saved_before_the_provider_call(_llm: FakeLLMServer, prior: int) -> None:
    """When the provider is first called the new user message is already a row in ``state.db`` (read through a
    second connection), so a provider that then fails cannot lose it."""
    _configure(_llm)
    seen: list[list[str]] = []
    db: list[Path] = []

    def provider(_record: dict) -> Any:
        with sqlite3.connect(f"file:{db[0]}?mode=ro", uri=True) as conn:
            seen.append([row[0] for row in conn.execute("SELECT content FROM messages ORDER BY id")])
        return Error(400, "Invalid value for 'temperature': unsupported")

    _llm.reset(script=provider, aux=_aux([]))
    message = f"new message {prior} that must survive a crash"
    with _session(_llm, _history(2 * prior, 40)) as s:
        db.append(s.home / "state.db")
        result = s.agent.run_conversation(message, conversation_history=s.rows)
        assert result.get("failed") is True and not result.get("completed")
        assert seen and message in seen[0], seen[:1]
        assert [m["content"] for m in s.stored() if m["role"] == "user"][-1] == message


# -- 3. one lifecycle per _compress_context ---------------------------------------------------------------------

_SCENARIOS = ["commits", "commits_prompt_drifted", "lock_held", "summary_aborts", "summariser_too_small",
              "summariser_clamps"]


def _scenario_config(srv: FakeLLMServer, scenario: str) -> str:
    aux_window = {"summariser_too_small": 32_000, "summariser_clamps": 100_000}.get(scenario)
    if aux_window is not None:
        return (f"auxiliary:\n  compression:\n    provider: custom\n    base_url: {srv.base_url}\n"
                f"    model: fake-model\n    api_key: sk-fake-e2e\n    context_length: {aux_window}\n")
    return "compression:\n  abort_on_summary_failure: true\n" if scenario == "summary_aborts" else ""


@_slow(1)
@example(scenario="commits")
@example(scenario="commits_prompt_drifted")
@example(scenario="lock_held")
@example(scenario="summary_aborts")
@example(scenario="summariser_too_small")
@example(scenario="summariser_clamps")
@given(scenario=st.sampled_from(_SCENARIOS))
def test_compress_context_reports_one_lifecycle(_llm: FakeLLMServer, scenario: str) -> None:
    """``_compress_context`` announces "Compacting context" before any work (the summariser feasibility probe and
    the summary call included) and retires it exactly once: ``compacted`` after a commit, a lock skip or a
    feasibility refusal (which still raises); an aborted summary closes with the unchanged text. A rebuilt
    prompt byte-equal to the cached one keeps the cached object; a drifted one is replaced by the rebuild."""
    _drain_pool()
    _configure(_llm, _scenario_config(_llm, scenario))
    events: list = []
    answer = Error(400, "summary route unavailable") if scenario == "summary_aborts" else None
    _llm.reset(aux=_aux(events, answer))
    window = 200_000 if scenario == "summariser_clamps" else 128_000
    with _session(_llm, window=window, threshold=int(window * 0.75)) as s:
        s.events = events
        agent = s.agent
        agent._compression_feasibility_checked = False
        cached = agent._build_system_prompt("system prompt")
        agent._cached_system_prompt = "a stale prompt" if scenario == "commits_prompt_drifted" else cached
        if scenario == "lock_held":
            assert s.store.coordination.try_acquire_compression_lock(session_id=_SID, holder="other", ttl_seconds=60)
        messages = _history(12, 3_000)
        if scenario == "summariser_too_small":
            with pytest.raises(ValueError):
                agent._compress_context(messages, "system prompt", approx_tokens=9_000)
            assert s.kinds() == ["lifecycle", "compacted"], s.events
            return
        out, prompt = agent._compress_context(messages, "system prompt", approx_tokens=9_000)
        kinds = s.kinds()
        assert events[0] == ("lifecycle", COMPACTION_STATUS), events
        if scenario == "lock_held":
            assert out is messages and prompt is agent._cached_system_prompt
            assert kinds == ["lifecycle", "warn", "compacted"], events
        elif scenario == "summary_aborts":
            assert out is messages and prompt == cached
            assert kinds[-2:] == ["warn", "compacted"] and set(kinds[1:-2]) == {"summary"}, events
            assert events[-1] == ("compacted", COMPACTION_UNCHANGED_STATUS), "closes without claiming success"
        else:
            assert len(out) < len(messages) and events[-1] == ("compacted", COMPACTION_DONE_STATUS)
            if scenario == "summariser_clamps":
                assert kinds == ["lifecycle", "warn", "summary", "compacted"], events
                assert "Auto-lowered" in events[1][1] and agent._compression_feasibility_checked is True
            else:
                assert kinds == ["lifecycle", "summary", "compacted"], events
            if scenario == "commits_prompt_drifted":
                assert prompt == cached and prompt != "a stale prompt"
            else:
                assert prompt is cached and agent._cached_system_prompt is cached  # the same object, not a copy
        assert kinds.count("compacted") == 1


# -- 4. automatic compaction status follows the engine ---------------------------------------------------------


class _LcmEngine(ContextCompressor):
    """A plugin-style engine that rewords every automatic compaction status."""

    def get_automatic_compaction_status_message(self, *, phase: str, default_message: str, **context: Any) -> str:
        return f"🔧 LCM maintenance ({phase})"


def _lcm_engine(srv: FakeLLMServer) -> _LcmEngine:
    return _LcmEngine(model="fake-model", base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom",
                      config_context_length=128_000, quiet_mode=True)


_DEFAULT_MARKERS = ("Preflight compression", "Pre-API compression", COMPACTION_STATUS_MARKER)


@_slow(1)
@example(mode="default", phase="preflight")
@example(mode="silent", phase="preflight")
@example(mode="silent", phase="tool_result")
@example(mode="custom", phase="tool_result")
@given(mode=st.sampled_from(["default", "silent", "custom"]), phase=st.sampled_from(["preflight", "tool_result"]))
def test_automatic_compaction_status_follows_the_engine(_llm: FakeLLMServer, mode: str, phase: str) -> None:
    """Automatic compaction (turn-start preflight over the threshold, or a large tool result mid-turn) compresses
    once and completes the turn. Its status lines are the defaults, nothing at all for an engine that opts out,
    or the engine's own wording (never the built-in text) for an engine that rewords them."""
    _configure(_llm)
    events: list = []
    preflight = phase == "preflight"
    script: list = [Text("done")] if preflight else [ToolCall("terminal", {"command": "cat big.txt"}), Text("done")]
    if not preflight:
        Path("big.txt").write_text("\n".join(f"line {i} " + "y" * 90 for i in range(600)), encoding="utf-8")
    _llm.reset(script=script, aux=_aux(events), prompt_tokens_fn=_tokens_of)
    history = _history(30, 6_000) if preflight else _history(20, 17_000)
    engine = _lcm_engine(_llm) if mode == "custom" else None
    with _session(_llm, history, threshold=40_000 if preflight else 96_000, toolsets=("terminal",),
                  engine=engine) as s:
        compressor = s.agent.context_compressor
        if preflight:
            compressor.note_usage_less_response()  # the provider omits usage: the estimate decides
        if mode == "silent":
            compressor.emit_automatic_compaction_status = False
        result = s.agent.run_conversation("continue", conversation_history=s.rows)
        assert result.get("completed") is True and result.get("final_response") == "done"
        assert events.count(("summary", "")) == 1, events
        lifecycle = s.lifecycle()
        compaction_lines = [m for m in lifecycle if any(k in m for k in _DEFAULT_MARKERS) or "LCM" in m]
        if mode == "silent":
            assert compaction_lines == [], lifecycle
        elif mode == "custom":
            assert compaction_lines and all(m.startswith("🔧 LCM maintenance") for m in compaction_lines), lifecycle
        else:
            wanted = "Preflight compression" if preflight else COMPACTION_STATUS_MARKER
            assert any(wanted in m for m in compaction_lines), lifecycle


# -- 5. the turn-start gate --------------------------------------------------------------------------------------


@_slow(1)
@example(case="under_threshold")
@example(case="disabled")
@example(case="estimate_then_usage_over")
@example(case="estimate_then_usage_under")
@given(case=st.sampled_from(["under_threshold", "disabled", "estimate_then_usage_over", "estimate_then_usage_under"]))
def test_turn_start_gate(_llm: FakeLLMServer, case: str) -> None:
    """No summary for a history under the threshold, or for any history with ``compression.enabled: false``. A rough
    estimate over the threshold with no provider count yet waits for one request; the provider's real prompt count
    then decides the next turn: over the threshold compresses before its first request, under does not."""
    _configure(_llm, "compression:\n  enabled: false\n" if case == "disabled" else "")
    events: list = []
    usage = 42_000 if case.endswith("over") else 20_000
    _llm.reset(script=[Text("first", prompt_tokens=usage), Text("second", prompt_tokens=usage)], aux=_aux(events))
    history = _history(2, 10) if case == "under_threshold" else _history(30, 6_000)
    with _session(_llm, history, threshold=850_000 if case == "under_threshold" else 40_000,
                  window=1_000_000 if case == "under_threshold" else 128_000) as s:
        first = s.agent.run_conversation("hello", conversation_history=s.rows)
        assert first.get("completed") is True and events == [], events
        if not case.startswith("estimate"):
            return
        before = len(_llm.main_requests())
        second = s.agent.run_conversation("again", conversation_history=first["messages"])
        assert second.get("completed") is True
        compressed = events == [("summary", "")]
        assert compressed is (usage > 40_000), (case, events)
        sent = _llm.main_requests()[before]["messages"]
        assert (len(sent) < len(first["messages"])) is compressed


# -- 6. an interrupt before the first request --------------------------------------------------------------------


@_slow(1)
@example(compacts=False)
@example(compacts=True)
@given(compacts=st.booleans())
def test_interrupt_before_the_first_request(_llm: FakeLLMServer, compacts: bool) -> None:
    """An interrupt before the first request sends nothing. Pending at turn start, the speculative preflight display
    seed (no compaction ran: the estimate waits for real usage) is rolled back to the previous count; arriving while
    a preflight compaction writes its summary, the completed compaction keeps its post-compaction state (the ``-1``
    sentinel, awaiting real usage)."""
    _configure(_llm)
    events: list = []
    agents: list = []

    def summarise_then_interrupt(record: dict) -> Any:
        answer = _aux(events)(record)
        if not _is_title(record):
            agents[0].interrupt()  # the user stops while the summary is being written
        return answer

    _llm.reset(script=[Text("never sent")], aux=summarise_then_interrupt)
    with _session(_llm, _history(30, 6_000), threshold=40_000) as s:
        agents.append(s.agent)
        compressor = s.agent.context_compressor
        compressor.last_prompt_tokens = 7_400
        if compacts:
            compressor.note_usage_less_response()
        else:
            s.agent.interrupt()
        result = s.agent.run_conversation("hello", conversation_history=s.rows)
        assert result.get("interrupted") is True
        assert _llm.main_requests() == []
        assert events == ([("summary", "")] if compacts else []), events
        if compacts:
            assert compressor.last_prompt_tokens == -1 and compressor.awaiting_real_usage_after_compression is True
        else:
            assert compressor.last_prompt_tokens == 7_400


# -- 7. overflow recovery re-measures the rebuilt request ---------------------------------------------------------


@_slow(1)
@example(kind="llama_400")
@example(kind="long_context_429")
@given(kind=st.sampled_from(["llama_400", "long_context_429"]))
def test_overflow_recovery_rechecks_the_rebuilt_request(_llm: FakeLLMServer, kind: str) -> None:
    """A provider-proven overflow whose compacted request still exceeds the (reduced) window fails closed as
    ``compression_exhausted`` instead of re-sending it: the provider sees exactly one request."""
    _configure(_llm, "compression:\n  max_attempts: 2\n")
    events: list = []
    llama = kind == "llama_400"
    error = (Error(400, "request (90000 tokens) exceeds the available context size (65536 tokens)") if llama
             else Error(429, "Extra usage is required for long context requests."))
    _llm.reset(script=[error, Text("must not be sent")], aux=_aux(events))
    window = 131_072 if llama else 1_000_000
    current = "please read: " + "z" * (320_000 if llama else 850_000)
    with _session(_llm, _history(10, 2_000), window=window, threshold=int(window * 0.9)) as s:
        result = s.agent.run_conversation(current, conversation_history=s.rows)
        event(kind)
        assert result.get("completed") is False and result.get("compression_exhausted") is True, result.get(
            "final_response")
        assert len(_llm.main_requests()) == 1


# -- 7b. a turn-start compaction does not use up the provider-overflow recovery ------------------------------------


@_slow(1)
@example(pairs=15)
@given(pairs=st.integers(14, 17))
def test_turn_start_compaction_leaves_overflow_recovery_available(_llm: FakeLLMServer, pairs: int) -> None:
    """A turn-start preflight compaction followed by the provider's 413 on the compacted request: the overflow
    recovery still compacts (a second summary) and the resend completes the turn."""
    _configure(_llm)
    events: list = []
    _llm.reset(script=[Raw(_TOO_LARGE, status=413), Text("done")], aux=_aux(events), prompt_tokens_fn=_tokens_of)
    with _session(_llm, _history(2 * pairs, 6_000), threshold=40_000) as s:
        s.agent.context_compressor.note_usage_less_response()
        result = s.agent.run_conversation("continue", conversation_history=s.rows)
        assert result.get("completed") is True and result.get("final_response") == "done", result.get("final_response")
        assert events == [("summary", ""), ("summary", "")], events
        rejected, resent = _llm.main_requests()
        assert len(json.dumps(resent)) < len(json.dumps(rejected))


# -- 8. the native-checkpoint latch survives a failed turn ---------------------------------------------------------


@_slow(1)
@example(failure="interrupt")
@example(failure="provider_error")
@given(failure=st.sampled_from(["interrupt", "provider_error"]))
def test_native_checkpoint_latch_survives_a_failed_turn(_llm: FakeLLMServer, failure: str) -> None:
    """With a native checkpoint pending real usage, a turn that fails (interrupt or provider error) keeps the latch
    armed. The next turn bypasses local compaction despite an over-threshold estimate, reaches the provider, and the
    real count consumes the latch."""
    _configure(_llm)
    events: list = []
    interrupt = failure == "interrupt"
    first = [] if interrupt else [Error(400, "Invalid value for 'temperature': unsupported")]
    _llm.reset(script=[*first, Text("Recovered", prompt_tokens=65_000)], aux=_aux(events))
    with _session(_llm, _history(30, 6_000), threshold=40_000) as s:
        compressor = s.agent.context_compressor
        compressor.note_native_compaction_checkpoint()
        if interrupt:
            s.agent.interrupt()
        failed = s.agent.run_conversation("first request", conversation_history=s.rows)
        assert failed.get("interrupted" if interrupt else "failed") is True
        assert compressor.awaiting_real_usage_after_compression is True
        sent = len(_llm.main_requests())
        recovered = s.agent.run_conversation("retry after failure", conversation_history=failed["messages"])
        assert recovered.get("completed") is True and recovered.get("final_response") == "Recovered"
        assert events == [] and len(_llm.main_requests()) == sent + 1
        assert compressor.awaiting_real_usage_after_compression is False
        assert compressor.last_prompt_tokens == 65_000


# -- 9. the owned timeout -------------------------------------------------------------------------------------------

_HARD_CEILING = "compression:\n  context_timeout_seconds: 0\n  context_hard_ceiling_seconds: 1\n"


@_slow(1)
@example(summariser="silent", cached=True)
@example(summariser="stalls_mid_stream", cached=True)
@example(summariser="silent", cached=False)
@given(summariser=st.sampled_from(["silent", "stalls_mid_stream"]), cached=st.booleans())
def test_owned_timeout_keeps_the_transcript_and_says_why(_llm: FakeLLMServer, summariser: str, cached: bool) -> None:
    """A summariser that never answers within the budget: ``_compress_context`` returns the caller's own list and the
    cached prompt (or a fresh build when none is cached), marks this thread's attempt timed out, stamps the
    compression-timeout activity, and warns once; only a summariser that streamed some text first is reported as
    "total ceiling ... after summary output was observed"."""
    _drain_pool()
    _configure(_llm, _HARD_CEILING)
    events: list = []
    stall = Hang(8) if summariser == "silent" else StallMidStream(seconds=8)
    _llm.reset(aux=_aux(events, stall, first_only=True))
    try:
        with _session(_llm) as s:
            agent = s.agent
            prompt_before = agent._build_system_prompt("system prompt")
            agent._cached_system_prompt = prompt_before if cached else None
            messages = _history(12, 3_000)
            started = time.monotonic()
            out, prompt = agent._compress_context(messages, "system prompt")
            assert time.monotonic() - started < 4
            assert out is messages and prompt == prompt_before
            assert context_compression_timed_out(agent) is True
            assert agent._last_activity_desc == "context compression timed out"
            warnings = [m for k, m in s.events if k == "warn"]
            assert len(warnings) == 1, s.events
            if summariser == "silent":  # idle and hard ceiling coincide here, so either wording may win
                assert "summary output was observed" not in warnings[0]
            else:
                assert "total ceiling" in warnings[0] and "summary output was observed" in warnings[0]
                assert "no output" not in warnings[0]
    finally:
        _llm._stop.set()  # drop the stalled summary connection now
        time.sleep(0.2)  # health: allow HX013 -- grace for the loopback server to drop the stalled connection
        _llm._stop.clear()


# -- 10. a caller-owned fence runs compression in place ------------------------------------------------------------


class _RecordingEngine(ContextCompressor):
    """The shipped compressor; ``compress`` records where it ran and what it was handed, then changes nothing."""

    seen: list

    def compress(self, messages, *args: Any, **kwargs: Any):  # type: ignore[override]
        self.seen.append((threading.get_ident(), messages))
        return messages


@_slow(1)
@example(caller_fence=True)
@example(caller_fence=False)
@given(caller_fence=st.booleans())
def test_caller_fence_bypasses_the_owned_wrapper(_llm: FakeLLMServer, caller_fence: bool) -> None:
    """With a caller-supplied commit fence (gateway hygiene owns the wait) compression runs directly on the caller's
    thread; without one the owned wrapper runs it on a pooled worker. Neither path reports a timeout."""
    _configure(_llm)
    engine = _RecordingEngine(model="fake-model", base_url=_llm.base_url, api_key="sk-fake-e2e", provider="custom",
                              config_context_length=128_000, quiet_mode=True)
    engine.seen = []
    _llm.reset(aux=_aux([]))
    with _session(_llm, engine=engine) as s:
        messages = _history(12, 300)
        fence = CompressionCommitFence() if caller_fence else None
        out, _prompt = s.agent._compress_context(messages, "system prompt", commit_fence=fence)
        (thread, handed), = engine.seen
        assert (thread == threading.get_ident()) is caller_fence
        assert handed == messages and out == messages
        assert context_compression_timed_out(s.agent) is False


# -- 11. a job whose deadline passed before it started never runs -----------------------------------------------

_MARK: contextvars.ContextVar[str] = contextvars.ContextVar("r1w1_mark", default="unset")


@settings(max_examples=4, deadline=None, phases=_PHASES)
@example(idle=0.3, lazy=True)
@given(idle=st.floats(0.05, 0.5), lazy=st.booleans())
def test_job_past_its_deadline_at_start_is_skipped(idle: float, lazy: bool) -> None:
    """The pooled job checks its deadline before doing anything: when the deadline already passed as the job
    starts, the worker never runs, the input comes back unchanged with the (lazily resolved) fallback prompt, and
    the timeout is reported exactly once."""
    _drain_pool()
    caller = threading.get_ident()
    fence = CompressionCommitFence(monotonic=lambda: time.monotonic() + (0 if threading.get_ident() == caller else 1e4))
    ran, timeouts, builds = [], [], []
    messages = [{"role": "user", "content": "keep-me"}]

    def fallback() -> str:
        builds.append(1)
        return "fallback prompt"

    out, prompt = run_compress_context_with_progress_timeout(
        worker=lambda f: ran.append(f) or ([], "worker"), messages=messages,
        system_prompt_fallback=fallback if lazy else "fallback prompt", idle_timeout_seconds=idle,
        total_ceiling_seconds=idle, fence=fence, stall_fallback=False,
        on_timeout=lambda *a: timeouts.append(a))
    assert ran == [] and out is messages and prompt == "fallback prompt"
    assert len(timeouts) == 1 and builds == ([1] if lazy else [])


# -- 12. the thread-local timeout outcome: first use is atomic ----------------------------------------------------


class _YieldingDict(dict):
    """An attribute dict whose read of the timeout state yields the GIL: the other thread then runs its own first
    write in the middle of this thread's check-then-create (a deterministic interleaving, not a patch)."""

    def get(self, key: Any, default: Any = None) -> Any:
        value = super().get(key, default)
        if key == "_context_compression_timeout_state":
            time.sleep(0.002)  # health: allow HX013 -- yields the GIL between this thread's read and its create
        return value


class _Holder:
    """Any object with a ``__dict__`` (the helpers' whole contract)."""

    def __init__(self) -> None:
        self.__dict__ = _YieldingDict()


@settings(max_examples=3, deadline=None, phases=_PHASES)
@example(rounds=20)
@given(rounds=st.integers(5, 20))
def test_first_timeout_write_on_two_threads_is_atomic(rounds: int) -> None:
    """Two threads write their first outcome on a fresh object at the same moment (one resets, one marks): each
    reads back its own write. A lazily created state published without the per-object lock would let one thread
    replace the other's state and lose its mark."""
    lost: list[tuple] = []
    for _ in range(rounds):
        holder, gate, wrote = _Holder(), threading.Barrier(2), threading.Barrier(2)
        seen: dict[str, bool] = {}

        def run(name: str, write: Callable[[Any], None]) -> None:
            gate.wait()
            write(holder)
            wrote.wait()
            seen[name] = context_compression_timed_out(holder)

        threads = [threading.Thread(target=run, args=("reset", reset_context_compression_timeout_outcome)),
                   threading.Thread(target=run, args=("mark", mark_context_compression_timed_out))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)
        if seen != {"reset": False, "mark": True}:
            lost.append(tuple(sorted(seen.items())))
    assert lost == [], lost[:5]


# -- 13. the hard ceiling over a prompt-reading summariser ----------------------------------------------------------

_READING_SECONDS = 3.0


class _PromptReadingSummariser:
    """Loopback OpenAI-compatible server: a summary request streams llama-server ``prompt_progress`` for
    ``_READING_SECONDS`` before one summary token; other requests (titles) answer at once."""

    def __init__(self) -> None:
        self.summaries = 0
        self.finished = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                reading = "You name chat sessions" not in json.dumps(body.get("messages"))
                owner.summaries += reading
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "stub"}
                started, processed = time.monotonic(), 0
                try:
                    while reading and time.monotonic() - started < _READING_SECONDS:
                        processed += 1_000
                        self._send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                                    "prompt_progress": {"total": 1_000_000, "cache": 0, "processed": processed,
                                                        "time_ms": int((time.monotonic() - started) * 1000)}})
                        time.sleep(0.1)
                    self._send({**base, "choices": [{"index": 0, "delta": {"content": _SUMMARY},
                                                     "finish_reason": "stop"}]})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    pass
                finally:
                    if reading:
                        owner.finished.set()

            def _send(self, payload: dict) -> None:
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def wait_until_cancelled(fence: CompressionCommitFence) -> None:
    deadline = time.monotonic() + 10
    while not fence.is_cancelled and time.monotonic() < deadline:
        time.sleep(0.02)


@_slow(1)
@example(route="primary")
@example(route="fallback_retry")
@given(route=st.sampled_from(["primary", "fallback_retry"]))
def test_hard_ceiling_stops_prompt_reading_and_keeps_history(_llm: FakeLLMServer, route: str) -> None:
    """``compression.context_hard_ceiling_seconds`` is an outer limit prompt-reading progress cannot extend: whether
    the slow local summariser is the configured route or the stall-fallback retry behind a silent primary,
    compaction stops at the ceiling (not when reading would finish), the caller's transcript and the stored session
    are unchanged, and the late summary never commits."""
    _drain_pool()
    from agent.compaction.conversation_compression import compress_context

    reader = _PromptReadingSummariser()
    primary = route == "primary"
    route_keys = f"provider: custom\n{{pad}}base_url: {reader.base_url}\n{{pad}}model: stub\n{{pad}}api_key: k\n"
    aux = (f"auxiliary:\n  compression:\n    {route_keys.format(pad=' ' * 4)}" if primary else
           f"auxiliary:\n  compression:\n    fallback_chain:\n      - {route_keys.format(pad=' ' * 8)}"
           "        timeout: 0.4\n")
    # The idle window has a 300 s floor through config, so the fallback variant (idle 0.4 s < hard 1.2 s, the
    # primary stalls first) drives the public wrapper with the real compaction as its fallback worker.
    _configure(_llm, "compression:\n  context_timeout_seconds: 0\n  context_hard_ceiling_seconds: 1\n" + aux)
    _llm.reset(aux=_aux([]))
    try:
        with _session(_llm, _history(12, 3_000)) as s:
            rows_before = s.stored()
            messages = [dict(m) for m in s.rows]
            started = time.monotonic()
            if primary:
                out, _prompt = s.agent._compress_context(messages, "system prompt")
                ceiling, bound = 1.0, 2.6  # a total-ceiling stop grants the worker up to one ceiling to unwind
            else:
                ceiling, bound = 1.2, 1.8
                out, _prompt = run_compress_context_with_progress_timeout(
                    worker=lambda fence: (wait_until_cancelled(fence), (messages, ""))[1],
                    fallback_worker=lambda fence: compress_context(s.agent, messages, "system prompt",
                                                                   commit_fence=fence),
                    messages=messages, system_prompt_fallback="prior prompt", idle_timeout_seconds=0.4,
                    total_ceiling_seconds=0.8, stall_fallback=True, hard_deadline_monotonic=started + ceiling)
            elapsed = time.monotonic() - started
            assert reader.summaries == 1, reader.summaries
            assert out is messages and 0.6 <= elapsed < bound < _READING_SECONDS, elapsed
            assert reader.finished.wait(_READING_SECONDS + 3)  # the late summary arrived ...
            time.sleep(0.3)  # health: allow HX013 -- a late commit would land here; absence needs a window
            assert s.agent.session_id == _SID and s.stored() == rows_before  # ... and never committed
    finally:
        _llm._stop.set()
        time.sleep(0.2)  # health: allow HX013 -- grace for the loopback server to drop the stalled connection
        _llm._stop.clear()
        reader.close()


# -- 14. the deterministic fallback keeps its own budget ----------------------------------------------------------


@settings(max_examples=3, deadline=None, phases=_PHASES)
@example(hard=0.15, work=0.4)
@given(hard=st.floats(0.1, 0.3), work=st.floats(0.35, 0.6))
def test_deterministic_fallback_keeps_its_own_budget(hard: float, work: float) -> None:
    """After a short hard ceiling stops a silent primary, the over-window deterministic fallback runs with the
    configured idle window and ceiling, not with what the hard ceiling left: its (slower than the leftover) commit
    is returned. The pooled workers see the caller's context."""
    _drain_pool()
    release = threading.Event()
    seen: list[tuple[int, str]] = []
    recovered = [{"role": "user", "content": "recovered"}]

    def silent(fence: CompressionCommitFence) -> tuple[list, str]:
        seen.append((threading.get_ident(), _MARK.get()))
        release.wait(5)
        return messages, "late"

    def deterministic(fence: CompressionCommitFence) -> tuple[list, str]:
        seen.append((threading.get_ident(), _MARK.get()))
        release.wait(work)
        assert fence.begin_commit()
        fence.finish_commit()
        return recovered, "sys"

    messages = [{"role": "user", "content": "orig"}]
    token = _MARK.set("caller")
    try:
        out, _prompt = run_compress_context_with_progress_timeout(
            worker=silent, fallback_worker=deterministic, messages=messages, system_prompt_fallback="sys",
            idle_timeout_seconds=12.0, total_ceiling_seconds=30.0, stall_fallback=True, request_exceeds_window=True,
            hard_deadline_monotonic=time.monotonic() + hard)
    finally:
        _MARK.reset(token)
        release.set()
    assert out is recovered
    assert len(seen) == 2 and all(t != threading.get_ident() and mark == "caller" for t, mark in seen), seen
