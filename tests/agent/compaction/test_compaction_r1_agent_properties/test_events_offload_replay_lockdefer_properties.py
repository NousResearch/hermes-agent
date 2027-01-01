"""Zero-mock properties for compaction offload, summary-carrier replay and lock-contended overflow deferral.

Replaces these legacy mock suites (deleted whole):

* ``tests/agent/test_compaction_offload.py``: every compaction summarizes the ORIGINAL tool results, then
  archives byte-exact what it dropped under ``$HERMES_HOME/cache/pruned``; the prepared pass writes nothing; a
  backend whose ``read_file`` cannot open the folder keeps plain stubs; a sandboxed backend's stub names its path.
* ``tests/agent/test_compaction_reloaded_summary_calls.py``: a tool batch that reload joined to the previous
  summary survives the next compaction (calls kept with their results, archives named, one summary).
* ``tests/agent/test_compaction_summary_replay_sidecars.py``: the summary merged into a carried tail row reaches
  the Anthropic / Bedrock / Codex Responses wire through the row's native replay sidecar, keeping interleaved
  signed thinking in order, cited blocks and both Codex phases.
* ``tests/agent/test_compression_lock_defer.py``: an overflow pass that loses the session's compression lock
  ends the turn ``compression_deferred`` (never ``compression_exhausted``), and a lock-loser pre-API pass does not
  spend the shared attempt budget the provider-proven retry needs.
* ``tests/agent/test_compaction_events.py``: every behavior it pinned (v1 field set and enums, ``compaction`` vs
  ``compaction.attempt``, deterministic fallback, aborted/empty/blocked/stale attempts, overflow reason, Codex
  route exits, Codex-native observation, proactive prune record, detached fork silence, split failure after the
  archive, raising publisher and no-consumer short cut) is guarded by the real-sink properties in
  ``tests/agent/compaction/test_compaction_d6d_properties/test_telemetry_sinks.py`` (mutation-proven there); this
  module adds no duplicate.

Everything is real: ``AIAgent`` routed to the loopback ``FakeLLMServer`` (which also answers every summary call,
so the summarizer prompt is read off the wire), ``ContextCompressor``, the converters, ``compress_now`` and
``maybe_prepare``, and a private SQLite store (``open_persistence``) plus a private ``HERMES_HOME`` per example.

Stand-ins, each at a boundary:

* ``FakeLLMServer``: the model provider (main turns scripted per example: a 413 ``Error``, then a reply).
* ``_HostEngine``: a ``ContextEngine`` subclass (the plugin-engine boundary) for the lock properties, whose
  ``compress`` keeps the newest row, so the overflow handler's byte-progress check passes on a short transcript
  and its threshold places the pre-API gate exactly.
* The competing compressor is a second real holder of the store's compression lock; it is released from the
  provider thread when the oversized request arrives (the "other path finished" moment).
* A claim that fails once and then frees: a real SQLite ``TEMP TRIGGER`` on the store's writer connection raises
  on the agent's first ``compression_locks`` insert, so the holder lookup finds nobody and the re-claim wins
  (the unconfirmed-holder ``True`` signal).
* ``TERMINAL_ENV`` selects the terminal backend (process environment, restored after each example).
* ``agent.compaction.turn.deferral._MAX_WAITS`` is 0 for the lock-contended overflow property, so the turn returns the
  pass's own deferral instead of waiting the rival out (it holds a 300 s lease the test never releases) and
  retrying; that wait is pinned in ``tests/agent/compaction/test_prepared_and_fence_state_machine_properties.py``.
* ``deferral._other_compaction_runs`` is wrapped (the real probe still answers) so the rival lets go during the
  overflow pass's wait, and ``deferral._POLL_SECONDS`` is shortened, for the wait-then-compact property.
* ``agent.max_compression_attempts`` / ``prepared_compaction`` / ``last_prompt_tokens`` are set on one real
  instance (the config values those attributes hold).
"""

from __future__ import annotations

import copy
import json
import logging
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hypothesis import Phase, example, given, settings
from hypothesis import strategies as st

from agent.anthropic_message_convert import convert_messages_to_anthropic
from agent.bedrock_adapter import convert_messages_to_converse
from agent.codex_responses_adapter import _chat_messages_to_responses_input
from agent.compaction.turn import deferral
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.context_engine import ContextEngine
from hermes_logging import release_profile_log_handlers
from persistence.conversation.messages import ConversationRequest
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import SUMMARY_PREFIX, _SUMMARY_END_MARKER
from tests.e2e.core.compaction._helpers import assert_db_recoverable, db_rows
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.results import ARCHIVE_POINTER_SEP, pruned_archive_refs

Row = dict[str, Any]

# Each example builds a real agent, store and loopback exchange: shrinking would replay dozens of them.
_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_SLOW = settings(max_examples=2, deadline=None, phases=_PHASES)
_CONTEXT = 200_000
_TITLE_PROBE = "You name chat sessions"
_SUMMARY = "## Goal\nRead the files.\n## Progress\nRead them."


# -- loopback provider and per-example homes -------------------------------------------------------------------


@pytest.fixture(scope="module")
def llm() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as srv:
        yield srv


def _write_home(home: Path, llm: FakeLLMServer) -> Path:
    write_hermes_home(home, llm.base_url)
    config = home / "config.yaml"
    config.write_text(config.read_text(encoding="utf-8").replace("context_length: 128000", f"context_length: {_CONTEXT}"),
                      encoding="utf-8")
    return home


@pytest.fixture(autouse=True)
def _route_to_loopback(llm: FakeLLMServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    _write_home(Path(os.environ["HERMES_HOME"]), llm)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    yield
    llm.reset()


@contextmanager
def _fresh_home(llm: FakeLLMServer, backend: str = "local") -> Iterator[Path]:
    """A private ``HERMES_HOME`` (config routed to the loopback) and terminal backend for one example."""
    saved = {k: os.environ.get(k) for k in ("HERMES_HOME", "TERMINAL_ENV")}
    with tempfile.TemporaryDirectory(prefix="r1w4-") as tmp:
        home = _write_home(Path(tmp) / "home", llm)
        os.environ["HERMES_HOME"], os.environ["TERMINAL_ENV"] = str(home), backend
        try:
            yield home
        finally:
            release_profile_log_handlers(home)  # queued log lines land before the directory is removed
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _archived(home: Path) -> list[Path]:
    folder = home / "cache" / "pruned"
    return sorted(folder.iterdir()) if folder.exists() else []


@dataclass
class _Summarizer:
    """The summary model behind the loopback: records each prompt and how many archives existed at that moment."""

    home: Path
    reply: str = _SUMMARY
    prompts: list[str] = field(default_factory=list)
    archived_at_call: list[int] = field(default_factory=list)

    def __call__(self, record: dict[str, Any]) -> Text:
        text = "\n".join(str(m.get("content")) for m in record["body"]["messages"])
        if _TITLE_PROBE in text:  # session auto-title: answered at once, never counted
            return Text("Title")
        self.prompts.append(text)
        self.archived_at_call.append(len(_archived(self.home)))
        return Text(self.reply)


def _agent(llm: FakeLLMServer, store: Any, session_id: str) -> Any:
    from run_agent import AIAgent

    return AIAgent(base_url=llm.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                   quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                   session_id=session_id, persistence=store)


def _compressor(llm: FakeLLMServer, **kwargs: Any) -> ContextCompressor:
    kwargs.setdefault("config_context_length", _CONTEXT)
    return ContextCompressor(model="fake-model", provider="custom", base_url=llm.base_url, api_key="sk-fake-e2e",
                             quiet_mode=True, **kwargs)


# -- 1. offload: summarize the originals first, archive byte-exact after ------------------------------------------


def _read_round(i: int, content: str, name: str = "read_file") -> list[Row]:
    cid = f"call_{i}"
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps({"path": f"f{i}.py"})}}]},
        {"role": "tool", "tool_call_id": cid, "content": content}]


@st.composite
def _read_transcripts(draw: st.DrawFn) -> list[Row]:
    """A read-heavy turn: alternating plain-text and JSON results, each large enough to archive."""
    rounds, chars = draw(st.integers(20, 26)), draw(st.integers(9_000, 13_000))
    letters = draw(st.lists(st.sampled_from("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), min_size=rounds, max_size=rounds))
    msgs: list[Row] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i, letter in enumerate(letters):
        body = json.dumps({"content": f"{i}|" + letter * chars}) if i % 2 else f"line {i}\n" + letter.lower() * chars
        msgs += _read_round(i, body)
    return msgs + [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]


def _legacy_reads() -> list[Row]:
    msgs: list[Row] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(24):
        msgs += _read_round(i, json.dumps({"content": f"{i}|" + chr(65 + i % 26) * 12_000}) if i % 2
                            else f"line {i}\n" + "x" * 12_000)
    return msgs + [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]


def _results(msgs: list[Row]) -> dict[str, str]:
    return {m["tool_call_id"]: m["content"] for m in msgs if m.get("role") == "tool"}


def _texts(msgs: list[Row]) -> list[str]:
    return [m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"), ensure_ascii=False)
            for m in msgs]


def _check_offload(originals: dict[str, str], out: list[Row], summarizer: _Summarizer, home: Path,
                   visible: str | None) -> None:
    """One summary read the original results of every row it replaced, before any archive existed; afterwards each
    result the compaction removed or shortened is archived byte-exact and named in the transcript (``visible`` is
    the folder the stub names; None: the backend cannot open archives, so nothing is written or named)."""
    [prompt] = summarizer.prompts
    assert summarizer.archived_at_call == [0]  # archive only once a summary exists
    assert ARCHIVE_POINTER_SEP not in prompt
    kept = _results(out)
    gone = [cid for cid in originals if cid not in kept]
    shortened = [cid for cid, body in originals.items() if cid in kept and kept[cid] != body]
    assert gone, "the compaction summarized no tool results"
    for cid in gone:  # the summarizer read the result itself, never a stub or pointer
        assert originals[cid][:200] in prompt, cid
    files, texts = _archived(home), _texts(out)
    if visible is None:
        assert files == [] and not any(ARCHIVE_POINTER_SEP in t for t in texts)
        return
    assert sorted(f.read_bytes() for f in files) == sorted(originals[c].encode("utf-8") for c in gone + shortened)
    assert pruned_archive_refs(out) == {f"cache/pruned/{f.name}" for f in files}  # every archive named, none dangling
    assert all(f"{ARCHIVE_POINTER_SEP}{visible}" in kept[cid] for cid in shortened)


# backend -> the folder its stubs name (None: the model's read_file cannot open cache/pruned there)
_BACKENDS = {"local": "", "docker": "/root/.hermes/cache/pruned/", "ssh": "~/.hermes/cache/pruned/",
             "some_plugin_backend": None}


@pytest.mark.parametrize("backend", list(_BACKENDS))
@_SLOW
@example(msgs=_legacy_reads())
@given(msgs=_read_transcripts())
def test_threshold_compaction_summarizes_originals_then_archives_where_the_backend_can_read(llm, backend, msgs):
    with _fresh_home(llm, backend) as home:
        summarizer = _Summarizer(home)
        llm.reset(aux=summarizer)
        comp = _compressor(llm, protect_first_n=2, protect_last_n=4)
        comp._session_id = "s1"
        before = copy.deepcopy(msgs)
        out = comp.compress(msgs, current_tokens=comp.threshold_tokens + 1)
        assert msgs == before  # the caller's transcript is never rewritten
        assert any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in out)
        _check_offload(_results(msgs), out, summarizer, home, _BACKENDS[backend])


@_SLOW
@example(history=_legacy_reads()[1:])
@given(history=_read_transcripts().map(lambda m: m[1:]))
def test_manual_compress_now_summarizes_originals_then_archives_what_it_drops(llm, history):
    from agent.compaction.modes.manual import compress_now, parse_compress_args

    with _fresh_home(llm) as home:
        summarizer = _Summarizer(home)
        llm.reset(aux=summarizer)
        store = open_persistence(profile_scope(home=home), eager=True)
        try:
            seed_session(store, "sid", "cli", model="fake-model")
            seed_messages(store, "sid", *history)
            agent = _agent(llm, store, "sid")
            stored = conversation(store, "sid")
            result = compress_now(agent, stored, parse_compress_args(""), system_message="")
            assert result.status == "compressed"
            _check_offload(_results(stored), list(result.after_messages), summarizer, home, "")
            agent.close()
        finally:
            store.close()


@_SLOW
@example(msgs=_legacy_reads())
@given(msgs=_read_transcripts())
def test_the_prepared_pass_summarizes_the_original_results_and_writes_nothing(llm, msgs):
    from agent.compaction.modes import prepared as pc

    with _fresh_home(llm) as home:
        summarizer = _Summarizer(home)
        llm.reset(aux=summarizer)
        agent = _agent(llm, None, "prepared-session")
        comp = agent.context_compressor
        comp.prepared_compaction = pc.PreparedCompaction()
        comp.last_prompt_tokens = comp.threshold_tokens - 1  # the next compaction is near
        before = copy.deepcopy(msgs)
        thread = pc.maybe_prepare(agent, msgs, origin="tool-batch")
        assert thread is not None
        thread.join(30.0)
        assert not thread.is_alive()
        agent.close()
        [prompt] = summarizer.prompts
        read = [cid for cid, body in _results(msgs).items() if body[:200] in prompt]
        assert len(read) >= len(_results(msgs)) // 2, "the pass did not read the original results"
        assert ARCHIVE_POINTER_SEP not in prompt and "chars)" not in prompt
        assert _archived(home) == []  # the splicing compaction archives, after adopting the summary
        assert msgs == before  # the live transcript is untouched


# -- 2. a tool batch reload joined to the summary survives the next compaction ------------------------------------

_RELOAD_SID = "20261224_000000_reload"


def _batch(*ids: str, chars: int = 48_000, text: str = "") -> list[Row]:
    calls = [{"id": i, "type": "function", "function": {"name": "web_extract", "arguments": json.dumps({"urls": [i]})}}
             for i in ids]
    return [{"role": "assistant", "content": text, "tool_calls": calls},
            *({"role": "tool", "tool_call_id": i, "content": f"RESULT {i}\n" + "x " * (chars // 2)} for i in ids)]


def _reloaded(home: Path) -> list[Row]:
    """The stored chat as every surface loads it to continue it (adjacent assistant rows joined)."""
    request = ConversationRequest(repair_alternation=True, include_row_ids=True)
    with open_persistence(profile_scope(home=home)) as db:
        return [m.as_openai_message() for m in db.messages.read_conversation(_RELOAD_SID, request)]


def _compact_reopened(llm: FakeLLMServer, home: Path, new_rows: list[Row]) -> None:
    """One process: load the stored chat, append ``new_rows``, persist, compact in place, close."""
    from agent.compaction.conversation_compression import compress_context

    history = _reloaded(home)
    llm.reset(aux=_Summarizer(home, reply="## Goal\nRead the pages.\n## Progress\nSeveral read."))
    with open_persistence(profile_scope(home=home)) as db:
        agent = _agent(llm, db, _RELOAD_SID)
        messages = [*history, *new_rows]
        agent._persist_session(messages, conversation_history=history)
        compress_context(agent, messages, approx_tokens=agent.context_compressor.threshold_tokens + 1,
                         system_message="sys")
        agent.close()


_CARRIER_TEXTS = st.sampled_from(["", "Reading three more.", "Reading one more.", "Reading one more.\n"])


@_SLOW
@example(text="", size=3)
@example(text="Reading three more.", size=3)
@given(text=_CARRIER_TEXTS, size=st.integers(2, 4))
def test_a_batch_joined_to_the_summary_on_reload_survives_the_next_compaction(llm, text, size):
    batch = [f"call_k{i}" for i in range(1, size + 1)]
    with _fresh_home(llm) as home:
        with open_persistence(profile_scope(home=home)) as db:
            seed_session(db, _RELOAD_SID, "cli", model="fake-model")
        _compact_reopened(llm, home, [
            {"role": "user", "content": "read them"}, *_batch("call_a", chars=2000),
            *_batch("call_b1", "call_b2", "call_b3"), {"role": "assistant", "content": "first pages read"},
            {"role": "user", "content": "read the rest"}, *_batch("call_b4"), *_batch(*batch, text=text)])
        loaded = _reloaded(home)
        joined = [m for m in loaded if [c["id"] for c in m.get("tool_calls") or ()] == batch]
        assert len(joined) == 1 and "## Goal" in joined[0]["content"], "setup: the summary and the batch did not join"

        _compact_reopened(llm, home, [{"role": "assistant", "content": "part one done"},
                                      {"role": "user", "content": "go on"}, *_batch("call_c", chars=2000)])
        rows = _reloaded(home)
        files = {f"cache/pruned/{f.name}" for f in _archived(home)}

    results = {m["tool_call_id"] for m in rows if m.get("role") == "tool"}
    calls = {c["id"] for m in rows for c in m.get("tool_calls") or ()}
    assert set(batch) <= results and calls == results, "the batch left the chat unsummarized"
    assert files - pruned_archive_refs(loaded) <= pruned_archive_refs(rows), "an archived output is named nowhere"
    assert json.dumps(rows).count("## Goal") == 1, "the old summary was kept beside the new one"
    if text.strip():
        assert text.strip() in json.dumps(rows)


@_SLOW
@example(text="")
@example(text="Reading one more.\n")
@given(text=_CARRIER_TEXTS)
def test_a_row_that_carried_the_old_summary_loses_only_that_summary(llm, text):
    """The first compaction merges its summary into the kept tool call; the second carries the call without it."""
    with _fresh_home(llm) as home:
        with open_persistence(profile_scope(home=home)) as db:
            seed_session(db, _RELOAD_SID, "cli", model="fake-model")
        _compact_reopened(llm, home, [
            {"role": "user", "content": "read them"}, *_batch("call_a", chars=20_000),
            *_batch("call_b1", "call_b2", "call_b3"), *_batch("call_k", chars=2000, text=text),
            {"role": "assistant", "content": "first pages read"}, {"role": "user", "content": "read the rest"},
            *_batch("call_c", chars=2000)])
        _compact_reopened(llm, home, _batch("call_d", chars=2000))
        rows = db_rows(home / "state.db", _RELOAD_SID)

    kept_call = [r for r in rows if "call_k" in (r["tool_calls"] or "")]
    live = [r for r in kept_call if r["active"]]
    assert ["## Goal" in r["content"] for r in kept_call] == [False, True, False], "setup: the call never held a summary"
    assert [r["content"] for r in live] == [text.strip()]
    assert_db_recoverable(rows, [], "after the second compaction")
    # The recoverability check itself still sees each way the carrier could have lost something.
    (summary,) = [r for r in rows if r["active"] and "## Goal" in r["content"]]
    carrier, unmerged_gone = kept_call[1], [r for r in rows if r is not kept_call[0]]
    losses = [
        [{**r, "tool_calls": None} if r is live[0] else r for r in unmerged_gone],
        [r for r in rows if r is not summary],
        [{**r, "_compressed_summary": 1} if r is live[0] else r for r in rows if r is not summary],
        [{**r, "id": carrier["id"] - 1} if r is summary else r for r in rows],
        [{**r, "content": f"{SUMMARY_PREFIX}\n\n{_SUMMARY_END_MARKER}"} if r is summary else r for r in rows],
        [{**r, "role": "tool", "tool_calls": None} if r is carrier else r for r in rows if r is not summary],
    ]
    if text.strip():
        losses.append([{**r, "content": ""} if r is live[0] else r for r in unmerged_gone])
        losses.append([{**r, "_compressed_summary": 1,
                        "content": summary["content"].replace("## Goal", f"{text} ## Goal", 1)}
                       if r is live[0] else r for r in unmerged_gone])
    for lost in losses:
        with pytest.raises(AssertionError, match="was retired"):
            assert_db_recoverable(lost, [], "loss")


# -- 3. the merged summary reaches the wire through the carrier's replay sidecar ----------------------------------

_MARKER = "SUMMARY_MARKER_7f3a"
_ANTHROPIC = {"base_url": "https://api.anthropic.com", "model": "claude-sonnet-5-5"}


def _compress_with_marker(llm: FakeLLMServer, history: list[Row]) -> list[Row]:
    with _fresh_home(llm) as home:
        llm.reset(aux=_Summarizer(home, reply=f"{_MARKER}: earlier tasks done; nothing pending."))
        return _compressor(llm, protect_first_n=3, protect_last_n=6, config_context_length=100_000).compress(history)


def _interleaved_turn(i: int) -> list[Row]:
    """One Anthropic response with signed thinking interleaved between two tool calls."""
    ids = [f"call_{i:02d}a", f"call_{i:02d}b"]
    blocks = [
        {"type": "thinking", "thinking": f"plan {i}", "signature": f"sigA{i:02d}"},
        {"type": "text", "text": f"Reading slice {i}"},
        {"type": "tool_use", "id": ids[0], "name": "read_file", "input": {"n": i}},
        {"type": "thinking", "thinking": f"then {i}", "signature": f"sigB{i:02d}"},
        {"type": "tool_use", "id": ids[1], "name": "read_file", "input": {"n": -i}},
    ]
    calls = [{"id": cid, "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"n": n})}}
             for cid, n in zip(ids, (i, -i))]
    return [{"role": "assistant", "content": f"Reading slice {i}", "tool_calls": calls,
             "reasoning_details": [blocks[0], blocks[3]], "anthropic_content_blocks": blocks},
            *({"role": "tool", "tool_call_id": cid, "content": f"slice {cid} " + "x" * 200} for cid in ids)]


@_SLOW
@example(tasks=3)
@given(tasks=st.integers(3, 5))
def test_merged_summary_keeps_interleaved_signed_thinking_order(llm, tasks):
    history: list[Row] = [{"role": "system", "content": "system prompt"}]
    for i in range(1, tasks + 1):
        history += [{"role": "user", "content": f"task {i}"}, *_interleaved_turn(i),
                    {"role": "assistant", "content": f"done {i}"}]
    history += [{"role": "user", "content": "task last"}, *_interleaved_turn(tasks + 1)]
    compressed = _compress_with_marker(llm, history)
    row = next(m for m in compressed if _MARKER in json.dumps(m))
    i = int(row["tool_calls"][0]["id"][-3:-1])
    results = [m for m in compressed if m.get("role") == "tool" and m["tool_call_id"].startswith(f"call_{i:02d}")]
    in_flight = convert_messages_to_anthropic(copy.deepcopy([{"role": "user", "content": "q"}, row, *results]),
                                              **_ANTHROPIC)[1]
    # Where the carrier's thinking still replays (its tool loop is in flight) it keeps the signed order.
    assert [(b["type"], b.get("signature") or b.get("id")) for b in in_flight[1]["content"]] == [
        ("thinking", f"sigA{i:02d}"), ("text", None), ("tool_use", f"call_{i:02d}a"),
        ("thinking", f"sigB{i:02d}"), ("tool_use", f"call_{i:02d}b")]
    assert _MARKER in in_flight[1]["content"][1]["text"]
    # Once a later user turn closes the loop, the summary-carrying turn sends no thinking at all.
    closed = next(m for m in convert_messages_to_anthropic(copy.deepcopy(compressed), **_ANTHROPIC)[1]
                  if _MARKER in json.dumps(m))
    assert [(b["type"], b.get("id")) for b in closed["content"]] == [
        ("text", None), ("tool_use", f"call_{i:02d}a"), ("tool_use", f"call_{i:02d}b")]


def _sidecar(wire: str, i: int) -> Row:
    """A cited Anthropic text block; a Codex commentary item then the final answer; Bedrock text + toolUse."""
    sidecars = {
        "anthropic": {"anthropic_content_blocks": [
            {"type": "thinking", "thinking": f"thought {i}", "signature": f"sig{i:02d}"},
            {"type": "text", "text": f"Reading slice {i}", "citations": [{
                "type": "char_location", "cited_text": "slice", "document_index": 0,
                "start_char_index": 0, "end_char_index": 5}]},
            {"type": "tool_use", "id": f"call_{i:02d}", "name": "read_file", "input": {"n": i}}]},
        "codex": {"codex_message_items": [
            {"type": "message", "role": "assistant", "id": f"msg_c{i:02d}", "status": "completed", "phase": "commentary",
             "content": [{"type": "output_text", "text": f"Checking slice {i}"}]},
            {"type": "message", "role": "assistant", "id": f"msg_f{i:02d}", "status": "completed",
             "phase": "final_answer", "content": [{"type": "output_text", "text": f"Reading slice {i}"}]}]},
        "bedrock": {"bedrock_content_blocks": [
            {"text": f"Reading slice {i}"},
            {"toolUse": {"toolUseId": f"call_{i:02d}", "name": "read_file", "input": {"n": i}}}]},
    }
    return sidecars[wire]


_WIRES = {
    "anthropic": lambda m: convert_messages_to_anthropic(m, **_ANTHROPIC),
    "bedrock": lambda m: convert_messages_to_converse(m),
    "codex": lambda m: _chat_messages_to_responses_input(m, current_issuer_kind="openai", current_issuer_model="gpt-5"),
}


def _check_anthropic(sent: Any, n: int) -> None:
    blocks = sent[1][1]["content"]
    assert _sidecar("anthropic", n)["anthropic_content_blocks"][1] in blocks  # the cited block, unchanged
    assert _MARKER in json.dumps(blocks)


def _check_codex(sent: Any, n: int) -> None:
    replies = [item for item in sent if item.get("role") == "assistant"]
    assert [r.get("phase") for r in replies] == ["commentary", "final_answer"]
    assert f"Checking slice {n}" in replies[0]["content"][0]["text"] and _MARKER in replies[1]["content"][0]["text"]


def _check_bedrock(sent: Any, n: int) -> None:
    text = json.dumps(sent, default=str)
    assert _MARKER in text and f"call_{n:02d}" in text


_WIRE_CHECKS = {"anthropic": _check_anthropic, "codex": _check_codex, "bedrock": _check_bedrock}


@pytest.mark.parametrize("wire", list(_WIRES))
@_SLOW
@example(tasks=3)
@given(tasks=st.integers(3, 5))
def test_merged_summary_keeps_the_carriers_native_blocks(llm, wire, tasks):
    """Carrying the summary only adds its text: native blocks still reach the wire, now with the summary."""
    def call(i: int) -> Row:
        tool_call = {"id": f"call_{i:02d}", "type": "function",
                     "function": {"name": "read_file", "arguments": json.dumps({"n": i})}}
        return {"role": "assistant", "content": f"Reading slice {i}", "tool_calls": [tool_call], **_sidecar(wire, i)}

    def result(i: int) -> Row:
        return {"role": "tool", "tool_call_id": f"call_{i:02d}", "content": f"slice {i} " + "x" * 200}

    history: list[Row] = [{"role": "system", "content": "system prompt"}]
    for i in range(1, tasks + 1):
        history += [{"role": "user", "content": f"task {i}"}, call(i), result(i), {"role": "assistant", "content": f"done {i}"}]
    history += [{"role": "user", "content": "task last"}, call(tasks + 1), result(tasks + 1)]
    carrier = next(m for m in _compress_with_marker(llm, history) if _MARKER in json.dumps(m) and m.get("tool_calls"))
    n = int(carrier["tool_calls"][0]["id"][-2:])
    _WIRE_CHECKS[wire](json.loads(json.dumps(_WIRES[wire](copy.deepcopy([{"role": "user", "content": "q"}, carrier])),
                                             default=str)), n)


# -- 4. a lock-contended overflow pass defers; a lock loser keeps the attempt ------------------------------------

_SID = "lock-session"
# A made-up PID can be reclaimed as dead when the turn appends its first message.
_RIVAL = f"pid={os.getpid()}:tid=1:agent=deadbeef:nonce=abcd1234"
_SKIP_LOG = "compression skipped: another path is compressing"


class _HostEngine(ContextEngine):
    """A plugin engine: compaction keeps the newest row; ``threshold_tokens`` places the pre-API gate."""

    def __init__(self, threshold: int) -> None:
        self.threshold_tokens, self.context_length = threshold, 1_000_000
        self.protect_first_n, self.protect_last_n = 3, 20  # a short history never crosses the turn-start cheap gate
        self.calls: list[int] = []

    @property
    def name(self) -> str:
        return "r1-host-engine"

    def update_from_response(self, usage: dict[str, Any]) -> None:
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        return (prompt_tokens or 0) >= self.threshold_tokens

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls.append(len(messages))
        return [dict(messages[-1])]


class _Log(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@dataclass
class _LockWorld:
    store: Any
    agent: Any
    engine: _HostEngine
    failed_claims: list[str] = field(default_factory=list)

    def hold_rival(self) -> str:
        assert self.store.coordination.try_acquire_compression_lock(session_id=_SID, holder=_RIVAL, ttl_seconds=300)
        return _RIVAL

    def release_rival(self) -> None:
        self.store.coordination.release_compression_lock(session_id=_SID, holder=_RIVAL)

    def fail_first_claim(self) -> None:
        """A real trigger fails the first lock insert (a storage error, so nobody is on record) and then frees."""
        def fail_once(holder: str) -> int:
            if self.failed_claims:
                return 0
            self.failed_claims.append(holder)
            return 1

        def install(conn: sqlite3.Connection) -> None:
            conn.create_function("r1_fail_once", 1, fail_once)
            conn.execute("CREATE TEMP TRIGGER r1_claim_fails BEFORE INSERT ON compression_locks "
                         "WHEN r1_fail_once(NEW.holder) BEGIN SELECT RAISE(FAIL, 'injected claim failure'); END")

        raw_holder(self.store)._execute_write(install)

    def lock_holder(self) -> str | None:
        return self.store.coordination.get_compression_lock_holder(session_id=_SID)


@contextmanager
def _lock_world(llm: FakeLLMServer, threshold: int) -> Iterator[tuple[_LockWorld, _Log]]:
    log, logger = _Log(), logging.getLogger("agent.compaction.conversation_compression")
    with tempfile.TemporaryDirectory(prefix="r1w4-lock-") as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        seed_session(store, _SID, "cli")
        agent = _agent(llm, store, _SID)
        engine = _HostEngine(threshold)
        agent.context_compressor = engine
        logger.addHandler(log)
        try:
            yield _LockWorld(store, agent, engine), log
        finally:
            from agent.title_generator import wait_for_title_upgrades

            logger.removeHandler(log)
            # The auto-title thread holds the store open past our close and would write here while it is removed.
            wait_for_title_upgrades()
            agent.close()
            store.close()


@st.composite
def _prefills(draw: st.DrawFn) -> list[Row]:
    """Completed exchanges before the turn: one large early answer (the bytes a compaction frees), small later ones,
    all under the engine threshold so only the gates the property names fire."""
    rows: list[Row] = [{"role": "user", "content": "first question"},
                       {"role": "assistant", "content": "first answer " + "v" * draw(st.integers(1_000, 1_600))}]
    for i in range(draw(st.integers(1, 3))):
        rows += [{"role": "user", "content": f"question {i}"}, {"role": "assistant", "content": f"answer {i}"}]
    return rows


@pytest.mark.parametrize("pressure,window,provider_rejects", [
    (264_936, 262_144, False),  # #170623
    (262_144, 262_144, False),
    (200_000, 262_144, False),
    (264_936, 0, False),
    (262_144, 262_144, True),
])
@_SLOW
@given(prefill=_prefills())
def test_lock_skip_defers_before_send_only_above_a_known_window(llm, pressure, window, provider_rejects, prefill):
    with pytest.MonkeyPatch.context() as mp, _lock_world(llm, threshold=196_608) as (w, log):
        mp.setattr("agent.compaction.turn.deferral._MAX_WAITS", 0)
        def estimate(*_):
            # Another pass takes the lock after the user turn is durable.
            if w.lock_holder() is None:
                w.hold_rival()
            return pressure

        mp.setattr("agent.turn_request_assembly.anchored_context_tokens", estimate)
        w.engine.context_length = window
        reply = Error(400, "the prompt does not fit: it is 264933 tokens and the context is 262144")
        llm.reset(script=[reply if provider_rejects else Text("ok")], aux=_Summarizer(Path(os.environ["HERMES_HOME"])))
        result = w.agent.run_conversation("hello", conversation_history=copy.deepcopy(prefill))
        assert w.lock_holder() == _RIVAL
        assert any(_SKIP_LOG in m for m in log.messages)
        assert w.engine.calls == []
        over = 0 < window < pressure
        assert len(llm.main_requests()) == (0 if over else 1)
        if over or provider_rejects:
            assert result["compression_deferred"] is True and result["failed"] is False
            assert not result.get("compression_exhausted")
            assert result["messages"][-1]["content"] == "hello"
        else:
            assert result["completed"] is True and result["final_response"] == "ok"


@pytest.mark.parametrize("contention", ["rival-holds", "claim-lost-then-free"])
@_SLOW
@given(prefill=_prefills(), ask=st.sampled_from(["hello", "continue the review", "and the next file?"]))
def test_a_lock_contended_overflow_pass_defers_the_turn_and_never_exhausts(llm, contention, prefill, ask):
    with pytest.MonkeyPatch.context() as mp, _lock_world(llm, threshold=10**9) as (w, log):
        mp.setattr("agent.compaction.turn.deferral._MAX_WAITS", 0)  # the pass's verdict, not the wait after it
        if contention == "rival-holds":
            w.hold_rival()
        else:
            w.fail_first_claim()
        llm.reset(script=[Error(413, "Request entity too large")], aux=_Summarizer(Path(os.environ["HERMES_HOME"])))
        result = w.agent.run_conversation(ask, conversation_history=copy.deepcopy(prefill))
        signal, holder_after = w.agent._compression_skipped_due_to_lock, w.lock_holder()

    assert (result.get("compression_deferred"), result.get("compression_exhausted"), result.get("failed")) == (
        True, None, False)
    assert result.get("completed") is False and "already running" in result["final_response"]
    assert w.engine.calls == [] and len(llm.main_requests()) == 1  # nothing compacted, nothing re-sent
    if contention == "rival-holds":
        assert signal == _RIVAL and holder_after == _RIVAL  # never released a lock it did not own
        assert any(_SKIP_LOG in m and _RIVAL in m for m in log.messages)
    else:
        # The claim failed, nobody was on record, the re-claim won and was released: unconfirmed contention.
        assert signal is True and holder_after is None
        assert len(w.failed_claims) == 1 and w.failed_claims[0].startswith("pid=")


@_SLOW
@given(prefill=_prefills(), reply=st.sampled_from(["Recovered after lock release", "done: the retry fit"]))
def test_a_lock_loser_pre_api_pass_keeps_the_attempt_for_the_provider_proven_retry(llm, prefill, reply):
    with _lock_world(llm, threshold=500) as (w, log):
        w.agent.max_compression_attempts = 1  # one shared attempt: a lock loser must not spend it
        w.hold_rival()
        skipped_before_send: list[int] = []

        def provider(record: dict[str, Any]) -> Error | Text:
            if len(llm.main_requests()) == 1:  # the oversized request: the other path has just finished
                skipped_before_send.append(sum(_SKIP_LOG in m for m in log.messages))
                w.release_rival()
                return Error(413, "Request entity too large")
            return Text(reply)

        llm.reset(script=provider, aux=_Summarizer(Path(os.environ["HERMES_HOME"])))
        result = w.agent.run_conversation("hello", conversation_history=copy.deepcopy(prefill))
        holder_after = w.lock_holder()

    first, retry = llm.main_requests()
    assert skipped_before_send == [1]  # the pre-API pass ran and lost the lock before the request was sent
    assert len(w.engine.calls) == 1  # only the provider-proven overflow pass reached the engine
    assert len(retry["messages"]) < len(first["messages"])
    assert (result.get("completed"), result.get("final_response")) == (True, reply)
    assert not result.get("compression_exhausted") and not result.get("compression_deferred")
    assert holder_after is None  # the committed pass released its own lock


@_SLOW
@given(prefill=_prefills(), reply=st.sampled_from(["Answered once compacted", "done: no second 413"]))
def test_an_overflow_pass_that_waits_out_the_lock_sends_only_the_compacted_request(llm, prefill, reply):
    """A 413 whose recovery pass loses the lock waits for the holder and compacts BEFORE the next send: the
    rejected request is never re-sent uncompacted (no duplicate 413), and the turn answers on its second request."""
    with _lock_world(llm, threshold=10**9) as (w, _log):
        w.hold_rival()
        released: list[int] = []
        runs = deferral._other_compaction_runs

        def rival_finishes(agent: Any, store: Any) -> bool:
            """The holder lets go while the turn waits on it (the wait's first probe still sees it)."""
            running = runs(agent, store)
            if running and not released:
                released.append(len(llm.main_requests()))
                w.release_rival()
            return running

        def provider(record: dict[str, Any]) -> Error | Text:
            uncompacted = record["body"]["messages"] == llm.main_requests()[0]["messages"]
            return Error(413, "Request entity too large") if uncompacted else Text(reply)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(deferral, "_other_compaction_runs", rival_finishes)
            mp.setattr(deferral, "_POLL_SECONDS", 0.01)
            llm.reset(script=provider, aux=_Summarizer(Path(os.environ["HERMES_HOME"])))
            result = w.agent.run_conversation("hello", conversation_history=copy.deepcopy(prefill))
        holder_after = w.lock_holder()

    sent = llm.main_requests()
    assert released == [1]  # the holder finished while the turn waited after the one rejected send
    assert len(sent) == 2, "the rejected request was re-sent before the turn compacted"
    assert len(sent[1]["messages"]) < len(sent[0]["messages"]) and len(w.engine.calls) == 1
    assert (result.get("completed"), result.get("final_response")) == (True, reply)
    assert not result.get("compression_exhausted") and not result.get("compression_deferred")
    assert holder_after is None  # the turn's own pass released the lease it took after the wait
