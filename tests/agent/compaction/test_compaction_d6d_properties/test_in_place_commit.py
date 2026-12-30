"""Zero-mock properties for the in-place compaction commit (``compress_context`` on a real store).

Every example builds a real ``AIAgent`` routed to a loopback ``FakeLLMServer`` over a private real store opened with
``open_persistence`` inside its own ``TemporaryDirectory``, seeds a generated transcript through the storage
interface, and binds a scripted compressor that returns a generated candidate. The commit path under test is the
production one: lease, anti-growth guard and salvage, prompt rebuild, ``archive_and_compact``, flush-cursor reset.

Stand-ins (each at the engine boundary, never inside the commit decision):

* ``_C4Compressor`` is a real ``ContextCompressor`` SUBCLASS overriding only ``compress`` (it returns the generated
  candidate). It is constructed with the agent's model route and bound with the production ``bind_session_state``
  on the agent's own store, then installed via ``agent.context_compressor = engine``.
* The loopback ``FakeLLMServer`` (module-scoped) + ``write_hermes_home`` route the agent; no request reaches it.
* ``agent._memory_store`` / ``agent._memory_enabled`` are set on the ONE real agent instance (a real ``MemoryStore``)
  so the prompt builder embeds memory; a second real ``MemoryStore`` saves a fact on disk "from another session".
  The memories dir is wiped after each example (per-example isolation of the shared ``HERMES_HOME``).
* ``agent._last_flushed_db_idx`` / ``agent._flushed_db_message_ids`` are pre-dirtied on the one agent instance so the
  commit's flush-cursor reset is observable.
* ``test_unmeasurable_candidate_after_a_delivered_reply_is_a_failed_attempt`` is a strict ``xfail`` witness of a
  production bug: when the engine folds away the delivered reply AND returns an unmeasurable row, the reply re-anchor
  (``transcript_anchors._insert_missing_reply_slice``) sizes the candidate before the anti-growth guard's
  try/except, so ``TypeError`` escapes ``compress_context`` instead of a failed attempt with a cooldown. The
  property cells therefore keep the delivered reply in the unmeasurable candidate.

Properties:

1. Commit (shrink candidate, or near-break-even growth salvaged by stubbing fat retained tool outputs, force on/off):
   same session id, no child row, end_reason/title unchanged, active transcript == returned list,
   ``message_count`` == len(returned), every original row preserved at active=0 and still searchable, flush cursor
   reset, ``_last_compaction_in_place`` True, prompt rebuilt from disk (other session's fact present) and stored ==
   returned == cached. Salvage: smaller than the input, the two newest tool outputs verbatim, older fat ones stubbed,
   todo snapshot kept.
2. Refusal (grown candidate, or a content part the size estimator cannot read, force on/off): the original list is
   returned, nothing archived or inserted, the prompt/tools/static-prompt objects are the same objects and the stored
   prompt is unchanged, in-place flag not set, session untouched, lease released; exactly the unmeasurable case
   arms the failure cooldown.
3. Rewind/undo rows (active=0, compacted=0) are hidden from default message search but recoverable with
   ``include_inactive``, whereas compaction-archived rows stay searchable (property 1).

Each (kind x force) cell is pinned with ``parametrize``; Hypothesis varies the transcript, title, sizes and words.
Shrinking is off (real agent per example).
"""

from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from hypothesis import Phase, given, settings
from hypothesis import strategies as st

from agent.compaction.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home
from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.memory_tool import MemoryStore, get_memory_dir

Row = dict[str, Any]
_C4_SID = "20260619_120000_c4inplace"
_C4_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_C4_STUB = "cleared to save context space"


@pytest.fixture(scope="module")
def c4_llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


@pytest.fixture(autouse=True)
def _c4_route_home(c4_llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_hermes_home(Path(os.environ["HERMES_HOME"]), c4_llm.base_url)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))


class _C4Compressor(ContextCompressor):
    """The shipped compressor with its ``compress`` boundary answering the generated candidate."""

    candidate: list[Row] = []

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context="",
                 bypass_cooldown=False, fresh_summary=False):
        self._last_compress_aborted = False
        self.compression_count += 1
        return [dict(m) for m in self.candidate]


@contextmanager
def _c4_agent(llm: FakeLLMServer, rows: list[Row], title: str) -> Iterator[tuple[Any, Any]]:
    from run_agent import AIAgent

    with tempfile.TemporaryDirectory(prefix="c4-store-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, _C4_SID, "cli", model="fake-model", title=title)
            seed_messages(store, _C4_SID, *rows)
            agent = AIAgent(
                base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                session_id=_C4_SID, persistence=store,
            )
            engine = _C4Compressor(model="fake-model", base_url=llm.base_url, api_key="sk-fake-e2e",
                                   provider="custom", quiet_mode=True, config_context_length=200_000)
            engine.bind_session_state(session_db=agent._session_db, session_id=_C4_SID, persistence=store)
            agent.context_compressor = engine
            yield agent, store
        finally:
            store.close()
            shutil.rmtree(get_memory_dir(), ignore_errors=True)


_C4_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=6, max_size=12).map(lambda w: "zq" + w)


@st.composite
def _c4_transcripts(draw: st.DrawFn) -> list[Row]:
    """Alternating user/assistant rows ending in the delivered assistant reply; every row has a unique word."""
    words = draw(st.lists(_C4_WORD, min_size=4, max_size=12, unique=True))
    if len(words) % 2:
        words = words[:-1]
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{w} turn {i}" + " pad" * draw(
        st.integers(0, 40))} for i, w in enumerate(words)]


def _c4_salvage_case(draw: st.DrawFn) -> tuple[list[Row], list[Row]]:
    """Fat older tool outputs + two newest kept ones; the candidate swaps in a bigger summary and a todo snapshot."""
    fat = draw(st.lists(st.integers(3_000, 9_000), min_size=2, max_size=4))
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
             for i in range(len(fat) + 1)]
    tools = [{"role": "tool", "tool_call_id": f"c{i}", "content": f"OLD{i} " + "x" * n} for i, n in enumerate(fat)]
    tools.append({"role": "tool", "tool_call_id": f"c{len(fat)}", "content": "keep-me " + "z" * draw(st.integers(10, 150))})
    head = {"role": "user", "content": "do the work"}
    call_row = {"role": "assistant", "content": "calling tools", "tool_calls": calls}
    original = [head, call_row, *tools, {"role": "user", "content": "thanks"}]
    summary = {"role": "user", "content": "[CONTEXT COMPACTION] " + "S" * draw(st.integers(200, 800))}
    todo = {"role": "user", "content": "Current todos:\n- [ ] leftover", "_todo_snapshot_synthetic": True}
    candidate = [summary, call_row, *tools, todo]
    assert estimate_messages_tokens_rough(candidate) > estimate_messages_tokens_rough(original)
    return original, candidate


def _c4_candidate(kind: str, messages: list[Row]) -> list[Row]:
    if kind == "shrink":
        return [{"role": "user", "content": "[CONTEXT COMPACTION] summary of prior turns"}, dict(messages[-1])]
    if kind == "grow":
        size = 8 * sum(len(m["content"]) for m in messages) + 4_000
        return [{"role": "user", "content": "X" * size}, dict(messages[-1])]
    # Unmeasurable: a content part the estimator cannot read; the delivered reply is kept (see the xfail witness).
    return [{"role": "user", "content": [{"type": ["text"], "text": "bad part"}]}, dict(messages[-1])]


def _c4_pairs(rows: list[Row]) -> list[tuple[str, Any]]:
    return [(m["role"], m.get("content")) for m in rows]


@pytest.mark.parametrize("force", [False, True], ids=["auto", "force"])
@pytest.mark.parametrize("kind", ["shrink", "salvage", "grow", "unmeasurable"])
@settings(max_examples=2, deadline=None, phases=_C4_PHASES)
@given(data=st.data(), title=st.text(alphabet="abcdefghij-", min_size=3, max_size=20))
def test_in_place_commit_or_refusal(c4_llm, kind, force, data, title):
    if kind == "salvage":
        messages, candidate = _c4_salvage_case(data.draw)
    else:
        messages = data.draw(_c4_transcripts())
        candidate = _c4_candidate(kind, messages)
    commits = kind in ("shrink", "salvage")
    with _c4_agent(c4_llm, messages, title) as (agent, store):
        agent.context_compressor.candidate = candidate
        agent._last_flushed_db_idx = len(messages)
        agent._flushed_db_message_ids = {1, 2}
        agent._memory_store, agent._memory_enabled = MemoryStore(), True
        before = agent._cached_system_prompt = agent._build_system_prompt("sys")
        static, tools = agent._cached_system_prompt_static, agent.tools
        store.sessions.update_system_prompt(_C4_SID, before)
        fact = f"fact saved elsewhere {uuid.uuid4().hex[:8]}"
        other = MemoryStore()
        other.load_from_disk()
        assert other.add("memory", fact)["success"]
        live = [dict(m) for m in messages]

        returned, prompt = agent._compress_context(live, "sys", approx_tokens=100_000, force=force)

        row = session_row(store, _C4_SID)
        assert agent.session_id == _C4_SID
        assert (row["end_reason"], row["title"]) == (None, title)
        assert [e.session.session_id for e in store.sessions.search_sessions()] == [_C4_SID]  # no continuation row
        all_rows = transcript_rows(store, _C4_SID, TranscriptRead(view=TranscriptView.ALL))
        assert prompt == agent._cached_system_prompt == row["system_prompt"]
        assert bool(agent.context_compressor.get_active_compression_failure_cooldown()) == (kind == "unmeasurable")
        assert store.coordination.get_compression_lock_holder(session_id=_C4_SID) is None
        if not commits:
            assert _c4_pairs(returned) == _c4_pairs(messages)
            assert _c4_pairs(conversation(store, _C4_SID)) == _c4_pairs(messages)
            assert len(all_rows) == len(messages) and all(m.get("active", 1) for m in all_rows)
            assert prompt is before and fact not in prompt
            assert agent._cached_system_prompt_static is static and agent.tools is tools
            assert agent._last_compaction_in_place is not True
            return

        assert agent._last_compaction_in_place is True
        assert _c4_pairs(conversation(store, _C4_SID)) == _c4_pairs(returned)
        assert row["message_count"] == len(returned)
        archived = [m for m in all_rows if not m.get("active", 1)]
        assert _c4_pairs(archived) == _c4_pairs(messages) and len(all_rows) == len(messages) + len(returned)
        assert (agent._last_flushed_db_idx, agent._flushed_db_message_ids) == (0, set())
        assert fact in prompt
        for word in {m["content"].split()[0] for m in messages if m["role"] != "tool"} - {"do", "thanks", "calling"}:
            assert store.search.search_messages(word, role_filter=["user", "assistant"]), word  # archived, visible
        if kind == "shrink":
            assert _c4_pairs(returned) == _c4_pairs(candidate)
            return
        assert estimate_messages_tokens_rough(returned) < estimate_messages_tokens_rough(messages)
        bodies = [m["content"] for m in returned if m["role"] == "tool"]
        assert bodies[-2:] == [m["content"] for m in candidate if m["role"] == "tool"][-2:]
        assert all(_C4_STUB in b for b in bodies[:-2]) and bodies[:-2]
        assert any(m.get("_todo_snapshot_synthetic") for m in returned)


@settings(max_examples=10, deadline=None, phases=_C4_PHASES)
@given(words=st.lists(_C4_WORD, min_size=2, max_size=10, unique=True), data=st.data())
def test_rewound_turns_are_hidden_from_default_search_but_recoverable(words, data):
    """Rewind/undo rows (active=0, compacted=0) leave default search; ``include_inactive`` still finds each once."""
    pairs = len(words) // 2 or 1
    rows = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{w} remember {i}"}
            for i, w in enumerate(words[: 2 * pairs])]
    target = data.draw(st.integers(0, pairs - 1))
    with tempfile.TemporaryDirectory(prefix="c4-rewind-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, _C4_SID, "cli", model="fake-model")
            seed_messages(store, _C4_SID, *rows)
            store.messages.rewind_user_turn(_C4_SID, target)
            roles = ["user", "assistant"]
            for i, row in enumerate(rows):
                word = row["content"].split()[0]
                visible = store.search.search_messages(word, role_filter=roles)
                recovered = store.search.search_messages(word, role_filter=roles, include_inactive=True)
                assert len(recovered) == 1, word
                assert len(visible) == (1 if i < 2 * target else 0), (i, target)
            assert len(conversation(store, _C4_SID)) == 2 * target
        finally:
            store.close()


@pytest.mark.xfail(strict=True, raises=TypeError, reason="production bug: the delivered-reply re-anchor sizes the "
                   "candidate before the anti-growth guard, so an unmeasurable engine row fails the turn")
def test_unmeasurable_candidate_after_a_delivered_reply_is_a_failed_attempt(c4_llm):
    messages = [{"role": "user", "content": "zqask turn 0"}, {"role": "assistant", "content": "zqreply turn 1"}]
    with _c4_agent(c4_llm, messages, "witness") as (agent, _store):
        agent.context_compressor.candidate = [{"role": "user", "content": [{"type": ["text"], "text": "bad"}]}]
        returned, _ = agent._compress_context([dict(m) for m in messages], "sys", approx_tokens=100_000)
        assert _c4_pairs(returned) == _c4_pairs(messages)
        assert agent.context_compressor.get_active_compression_failure_cooldown()
