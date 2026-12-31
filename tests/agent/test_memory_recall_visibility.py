"""Automatic recall across turns: what the model can already see, and why a turn recalled nothing.

A prefetched recall block rides the user row's ``api_content`` and is replayed on every later request
while that row stays in context, so re-injecting an unchanged recalled line next turn pays for it
twice and tells the model nothing new. Once compression drops the row the line may come back, and a
changed (corrected) line always shows. Each prefetch also leaves a content-free reason code per
provider, so an empty recall can be told apart from a timeout or a provider failure.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import types
from typing import Any
from unittest.mock import patch

import pytest

from agent.memory_context import drop_visible_recall, stamp_recall_origin
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider, RecallOutcome
from agent.agent_runtime_helpers import repair_message_sequence_with_cursor
from agent.memory_context import compose_user_api_content
from agent.turn_context import build_api_messages
from agent.turn_iteration_prep import _reanchor
from tests.agent.test_turn_context import _FakeAgent, _build


class _ScriptedProvider(MemoryProvider):
    """External provider whose prefetch returns, blocks on, or raises what the test scripts."""

    def __init__(self, recall: str = "", *, raises: bool = False, gate: threading.Event | None = None):
        self.recall, self.raises, self.gate = recall, raises, gate

    @property
    def name(self) -> str:
        return "scripted"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self):
        return []

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        if self.gate is not None:
            self.gate.wait(10)
        if self.raises:
            raise RuntimeError("backend exploded: SECRET-QUERY-ECHO")
        return self.recall


def _manager(provider: MemoryProvider, **kwargs) -> MemoryManager:
    with patch("hermes_cli.config.load_config", return_value={"memory": {}}):
        mgr = MemoryManager(**kwargs)
        mgr.add_provider(provider)
    return mgr


RECALL_V1 = "## Device notes\n- router-7 drops Wi-Fi after firmware 2.1\n- verified fix: pin channel 36"


def _prior_turn(recall: str) -> list[dict]:
    """A history whose last user row carries ``recall`` in its replayed api_content, as turn N stamped it."""
    ask = "router-7 keeps dropping again"
    row = {"role": "user", "content": ask, "api_content": compose_user_api_content(ask, recall, "")}
    stamp_recall_origin(row, recall)  # Hermes injected it: the row's provenance stamp lists the block
    return [row, {"role": "assistant", "content": "Pinning channel 36 fixed it last time."}]


_BLOCK = re.compile(r"<memory-context>\n.*?\n\n(.*?)\n</memory-context>", re.DOTALL)


def _recall_in(text: object) -> str:
    """The recalled body a user message carries (``""`` when it carries no recall block)."""
    return "\n".join(_BLOCK.findall(text)) if isinstance(text, str) else ""


def _turn(history: list[dict] | None, recall: str) -> str:
    """The recall the prologue stamps on this turn's row (what its first request sends)."""
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(recall))
    ctx = _build(agent, user_message="router-7 is flaky again today", conversation_history=history)
    return _recall_in(ctx.messages[ctx.current_turn_user_idx].get("api_content"))


def test_unchanged_recall_still_in_context_is_not_injected_again_and_returns_once_it_leaves():
    # Visible in the previous turn's replayed block: nothing new to inject.
    assert _turn(_prior_turn(RECALL_V1), RECALL_V1) == ""
    # A corrected line is new text and shows at once; the unchanged line stays out.
    corrected = RECALL_V1.replace("pin channel 36", "pin channel 149")
    injected = _turn(_prior_turn(RECALL_V1), corrected)
    assert "pin channel 149" in injected
    assert "drops Wi-Fi after firmware 2.1" not in injected
    # Compression dropped that row: the same recall is injected in full again.
    assert _turn([{"role": "user", "content": "[summary of earlier turns]"}], RECALL_V1) == RECALL_V1
    # A bullet with its continuation lines is one fact: shown unchanged it is left out whole, beside a new one.
    with_provenance = "- router-7 drops Wi-Fi after firmware 2.1\n  (logged 12 Jan)"
    grown = with_provenance + "\n- router-7 replaced on 3 Feb"
    assert _turn(_prior_turn(with_provenance), grown) == "- router-7 replaced on 3 Feb"


@pytest.mark.parametrize(("recall", "raises", "blocked", "expected"), [
    (RECALL_V1, False, False, RecallOutcome.RECALLED),
    ("   ", False, False, RecallOutcome.NO_MATCH),
    ("", True, False, RecallOutcome.FAILED),
    (RECALL_V1, False, True, RecallOutcome.TIMED_OUT),
])
def test_each_prefetch_records_a_content_free_reason_per_provider(recall, raises, blocked, expected, caplog):
    gate = threading.Event() if blocked else None
    provider = _ScriptedProvider(recall, raises=raises, gate=gate)
    mgr = _manager(provider, external_prefetch_timeout=0.2)
    try:
        with caplog.at_level(logging.INFO, logger="agent.memory_manager"):
            mgr.prefetch_all("what about SECRET-QUERY-ECHO on router-7", session_id="s")
    finally:
        if gate is not None:
            gate.set()
            for thread in threading.enumerate():
                if thread.name == "memory-prefetch-scripted":
                    thread.join(10)
    assert mgr.recall_outcomes() == {"scripted": expected}
    trace = [r.getMessage() for r in caplog.records if "recall outcome" in r.getMessage()]
    assert trace == [f"Memory recall outcome: scripted={expected.value}"]
    # The next prefetch replaces the record rather than keeping a stale one.
    provider.raises, provider.gate, provider.recall = False, None, ""
    mgr.prefetch_all("next question", session_id="s")
    assert mgr.recall_outcomes() == {"scripted": RecallOutcome.NO_MATCH}


def test_a_refused_caller_records_refused_and_reaches_no_provider():
    provider = _ScriptedProvider(RECALL_V1, raises=True)
    mgr = _manager(provider)
    with patch.object(MemoryManager, "_owner_allows", lambda self, hook: False):
        assert mgr.prefetch_all("router-7", session_id="s") == ""
    assert mgr.recall_outcomes() == {"scripted": RecallOutcome.REFUSED}


ASK = "router-7 is flaky again today"
CH36 = "## Device notes\n- router-7 drops Wi-Fi after firmware 2.1\n- verified fix: pin channel 36"
CH149 = CH36.replace("pin channel 36", "pin channel 149")


def _send_agent(agent) -> types.SimpleNamespace:
    """The request side of the same agent."""
    return types.SimpleNamespace(
        api_mode="chat_completions", ephemeral_system_prompt=None, _compression_warning=None,
        _current_turn_timestamp=agent._current_turn_timestamp, session_id=agent.session_id,
        _copy_reasoning_content_for_api=lambda _s, _t: None, _should_sanitize_tool_calls=lambda: False,
    )


def _bullets(text: str) -> set[str]:
    return {line.strip() for line in text.split("\n") if line.strip().startswith("- ")}


def _request(send_agent, messages: list[dict], idx: int, recall: str, turn_recall=None) -> list[dict]:
    wire, _ = build_api_messages(send_agent, messages, current_turn_user_idx=idx, ext_prefetch_cache=recall,
                                 plugin_user_context="", active_system_prompt="", recall_state=turn_recall)
    return [m for m in wire if m.get("role") == "user"]


def _send(history: list[dict], ask: str, recall: str) -> tuple[str, list[dict], list[dict]]:
    """One real turn: the prologue stamps this turn's row, then the request is built from it.

    Returns ``(recall the current row sent, transcript after the turn, the user messages the provider received)``."""
    agent: Any = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(recall))
    ctx = _build(agent, user_message=ask, conversation_history=[dict(m) for m in history])
    # The iteration repairs role alternation (and re-anchors this turn) before building the request.
    agent._last_flushed_db_idx = 0
    current = ctx.current_turn_user_idx
    if repair_message_sequence_with_cursor(agent, ctx.messages):
        current = _reanchor(agent, ctx.messages, ask)
    wire = _request(_send_agent(agent), ctx.messages, current, ctx.ext_prefetch_cache, ctx.turn_recall)
    transcript = ctx.messages + [{"role": "assistant", "content": "ok"}]
    return _recall_in(wire[-1]["content"]), transcript, wire


def _latest_sent(user_msgs: list[dict], prefix: str) -> str | None:
    """The newest recalled line starting with ``prefix`` in the request — what the model reads as current."""
    found = None
    for msg in user_msgs:
        for line in str(msg.get("content", "")).split("\n"):
            if line.startswith(prefix):
                found = line
    return found


def test_a_value_changed_back_is_injected_again_so_the_request_ends_on_it():
    # Recall 36, then 149, then 36 again while both earlier rows are still sent.
    injected, h, wire = _send([], ASK, CH36)
    assert injected == CH36
    injected, h, wire = _send(h, ASK, CH36)
    assert injected == ""                                     # unchanged and visible: nothing new
    assert sum("firmware 2.1" in m["content"] for m in wire) == 1
    injected, h, wire = _send(h, ASK, CH149)
    assert "pin channel 149" in injected and "firmware 2.1" not in injected
    assert _latest_sent(wire, "- verified fix") == "- verified fix: pin channel 149"
    injected, h, wire = _send(h, ASK, CH36)
    assert "- verified fix: pin channel 36" in injected
    assert _latest_sent(wire, "- verified fix") == "- verified fix: pin channel 36"
    assert _latest_sent(wire, "- router-7") == "- router-7 drops Wi-Fi after firmware 2.1"


@pytest.mark.parametrize(("earlier", "now"), [
    ("Router A:\n- channel 149", "Router B:\n- channel 149"),
    ("## Router A\n- channel 149", "## Router B\n- channel 149"),
])
def test_the_same_bullet_under_another_heading_is_a_new_fact(earlier, now):
    _, h, _ = _send([], ASK, earlier)
    injected, _, wire = _send(h, ASK, now)
    assert injected == now
    assert any(now in m["content"] for m in wire)


def test_a_block_the_request_no_longer_replays_is_not_counted_as_visible():
    # Replay redacts an expired dangerous confirmation, dropping that row's recall from the wire.
    ask = "confirm reboot router-7 now"
    injected, h, _ = _send([], ask, CH36)
    assert injected == CH36
    h[0]["timestamp"] -= 3600
    injected, _, wire = _send(h, ASK, CH36)
    assert injected == CH36
    assert sum("firmware 2.1" in m["content"] for m in wire) == 1


@pytest.mark.parametrize("between", [[], [{"role": "user", "content": "[IMPORTANT: Background process proc_9 exited]",
                                           "display_kind": "internal_notification"}]])
def test_a_turn_with_no_reply_still_ends_on_one_current_copy_of_its_recall(between):
    # An interrupted turn leaves its row without a reply (a runtime notice may follow it). Whether the
    # iteration's alternation repair folds that row into this prompt (dropping its sidecar and recall
    # block) or keeps it apart (#175207 keeps runtime notices separate), the request shows the recall once.
    _, h, _ = _send([], ASK, CH36)
    injected, transcript, wire = _send(h[:-1] + between, ASK, CH36)
    assert sum("firmware 2.1" in str(m["content"]) for m in wire) == 1
    assert _latest_sent(wire, "- verified fix") == "- verified fix: pin channel 36"
    assert injected in ("", CH36)
    if injected:  # this row sent the recall: it records those bytes for its flush (the repair dropped its sidecar)
        assert [m for m in transcript if m.get("role") == "user"][-1].get("api_content") == wire[-1]["content"]


def test_a_trivial_turn_records_skipped_without_asking_a_provider(caplog):
    provider = _ScriptedProvider(RECALL_V1, raises=True)
    agent = _FakeAgent()
    agent._memory_manager = _manager(provider)
    agent._memory_manager._prefetch.outcomes = {"scripted": RecallOutcome.RECALLED}
    with caplog.at_level(logging.INFO, logger="agent.memory_manager"):
        ctx = _build(agent, user_message="thanks", conversation_history=_prior_turn(RECALL_V1))
    assert ctx.ext_prefetch_cache == ""
    assert agent._memory_manager.recall_outcomes() == {"scripted": RecallOutcome.SKIPPED}
    assert [r.getMessage() for r in caplog.records if "recall outcome" in r.getMessage()] == [
        "Memory recall outcome: scripted=skipped"]


def _tool_loop(messages: list[dict], n: int = 14) -> None:
    for i in range(n):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": "terminal", "arguments": '{"cmd": "dmesg"}'}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": f"log chunk {i} " + "x" * 400})


def _compact_mid_turn(messages: list[dict]) -> list[dict]:
    """A real ContextCompressor pass over this turn's rows (only the summary LLM call is stubbed)."""
    from agent.compaction.context_compressor import ContextCompressor

    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100000):
        compressor = ContextCompressor(model="test/model", threshold_percent=0.85, protect_first_n=1,
                                       protect_last_n=4, quiet_mode=True)
        _ = compressor.context_length
    rows = [{"role": "system", "content": "system prompt"}] + messages
    with patch.object(compressor, "_generate_summary", return_value="Earlier the user discussed router-7."):
        out = compressor.compress(rows, force=True)
    return [m for m in out if m.get("role") != "system"]


def _splice_mid_turn(messages: list[dict], idx: int) -> list[dict]:
    """A prepared summary replaces every row before this turn's (its rows and tail survive)."""
    return [{"role": "user", "content": "[CONTEXT SUMMARY] Earlier the user discussed router-7."},
            {"role": "assistant", "content": "Understood."}] + messages[idx:]


@pytest.mark.parametrize("boundary", ["compaction", "splice"])
@pytest.mark.parametrize(("earlier", "now", "first"), [
    (CH36, CH36, ""),                                                  # fully suppressed at turn start
    (CH36, CH149, "## Device notes\n- verified fix: pin channel 149"),  # partially suppressed
])
def test_a_mid_turn_projection_change_sends_the_recall_it_dropped_for_the_rest_of_the_turn(boundary, earlier, now, first):
    ask2 = "router-7 still drops; please check the logs on the box"
    _, h, _ = _send([{"role": "user", "content": "hello, I manage a small office network"},
                     {"role": "assistant", "content": "Happy to help with the network."}], ASK, earlier)
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(now))
    ctx = _build(agent, user_message=ask2, conversation_history=[dict(m) for m in h])
    send = _send_agent(agent)
    first_wire = _request(send, ctx.messages, ctx.current_turn_user_idx, ctx.ext_prefetch_cache, ctx.turn_recall)
    assert _bullets(_recall_in(first_wire[-1]["content"])) == _bullets(first)  # turn start: only what is not visible
    assert _latest_sent(first_wire, "- verified fix") == _latest_sent([{"content": now}], "- verified fix")
    messages = list(ctx.messages)
    _tool_loop(messages)
    post_tool = _request(send, messages, ctx.current_turn_user_idx, ctx.ext_prefetch_cache, ctx.turn_recall)
    assert [m["content"] for m in post_tool] == [m["content"] for m in first_wire]   # same bytes, no resend
    messages = (_compact_mid_turn(messages) if boundary == "compaction"
                else _splice_mid_turn(messages, ctx.current_turn_user_idx))
    idx = _reanchor(agent, messages, ask2)
    assert not any("<memory-context>" in str(m.get("api_content") or m.get("content")) for m in messages[:idx])
    for _attempt in range(2):  # the next request, then a retry / post-tool request of the same turn
        wire = _request(send, messages, idx, ctx.ext_prefetch_cache, ctx.turn_recall)
        assert _bullets(_recall_in(wire[-1]["content"])) == _bullets(now)  # every recalled line again
        assert _latest_sent(wire, "- router-7") == "- router-7 drops Wi-Fi after firmware 2.1"
        assert sum("firmware 2.1" in str(m["content"]) for m in wire) == 1
    # The row records exactly what the request sent, so the next turn replays it (no stale stamp).
    assert messages[idx]["api_content"] == wire[-1]["content"]


def test_a_mid_turn_change_is_judged_once_per_projection():
    _, h, _ = _send([], ASK, CH36)
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(CH36))
    ctx = _build(agent, user_message=ASK, conversation_history=[dict(m) for m in h])
    send = _send_agent(agent)
    with patch("agent.memory_context.drop_visible_recall", wraps=drop_visible_recall) as judged:
        _request(send, ctx.messages, ctx.current_turn_user_idx, ctx.ext_prefetch_cache, ctx.turn_recall)
        first = judged.call_count
        for _ in range(2):
            _request(send, ctx.messages, ctx.current_turn_user_idx, ctx.ext_prefetch_cache, ctx.turn_recall)
    assert first <= 1 and judged.call_count == first   # the turn start's judgement is reused by every request


def _suppressed_turn(earlier: str, now: str, ask2: str, *, content=None):
    """Turn 1 sends ``earlier``; turn 2 (recall ``now``) runs its prologue. Returns (agent, ctx)."""
    _, h, _ = _send([{"role": "user", "content": "hello, I manage a small office network"},
                     {"role": "assistant", "content": "Happy to help with the network."}], ASK, earlier)
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(now))
    ctx = _build(agent, user_message=content if content is not None else ask2,
                 conversation_history=[dict(m) for m in h], summarize_user_message_for_log=lambda _m: "[turn]")
    return agent, ctx


@pytest.mark.parametrize(("earlier", "now"), [(CH36, CH36), (CH36, CH149)])
def test_a_refused_restamp_after_in_place_compaction_still_sends_the_recall_and_writes_nothing(tmp_path, earlier, now):
    # In-place compaction re-commits the carried current row with no row id, so the CAS refuses. Base kept
    # its full stamp there; the turn-start suppression must not turn that refusal into lost memory.
    from agent.compaction.context_compressor import stamp_db_persisted_markers
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_messages, seed_session

    ask2 = "router-7 still drops; please check the logs on the box"
    agent, ctx = _suppressed_turn(earlier, now, ask2)
    messages = list(ctx.messages)
    _tool_loop(messages)
    messages = _compact_mid_turn(messages)
    stamp_db_persisted_markers(messages)                     # archive_and_compact's post-commit contract
    idx = _reanchor(agent, messages, ask2)
    assert messages[idx].get("_db_persisted") and "_row_id" not in messages[idx]
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, agent.session_id, "cli")
    seed_messages(db, agent.session_id, {"role": "user", "content": ask2})
    before = transcript_rows(db, agent.session_id)
    send = types.SimpleNamespace(**vars(_send_agent(agent)), _session_db=db, persistence=db,
                                 _session_persist_lock=threading.Lock())
    stamp = messages[idx].get("api_content")
    try:
        for _ in range(2):
            wire = _request(send, messages, idx, ctx.ext_prefetch_cache, ctx.turn_recall)
            assert _recall_in(wire[-1]["content"]).count("firmware 2.1") == 1
            assert _latest_sent(wire, "- verified fix") == _latest_sent([{"content": now}], "- verified fix")
        assert messages[idx].get("api_content") == stamp                    # refused: nothing overwritten
        assert transcript_rows(db, agent.session_id) == before
    finally:
        db.close()
    # The next turn replays the committed bytes (no recall) and sends the recall again.
    nxt, _, _ = _send([dict(m) for m in messages] + [{"role": "assistant", "content": "done"}], ASK, now)
    assert "firmware 2.1" in nxt


def test_a_multimodal_turn_keeps_its_full_recall_part_through_a_mid_turn_compaction():
    ask2 = "router-7 still drops; see the photo"
    parts = [{"type": "text", "text": ask2}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    agent, ctx = _suppressed_turn(CH36, CH36, ask2, content=parts)
    row = ctx.messages[ctx.current_turn_user_idx]
    assert isinstance(row["content"], list) and "firmware 2.1" in str(row["content"])  # as base: full part
    messages = list(ctx.messages)
    _tool_loop(messages)
    messages = _compact_mid_turn(messages)
    idx = next(i for i, m in enumerate(messages) if isinstance(m.get("content"), list))
    wire = _request(_send_agent(agent), messages, idx, ctx.ext_prefetch_cache, ctx.turn_recall)
    assert sum("firmware 2.1" in str(m["content"]) for m in wire) == 1


def test_a_plugin_sidecar_is_kept_byte_for_byte_and_other_bytes_only_ever_extended():
    prior = _prior_turn(CH36)
    ask2 = "router-7 still drops"
    plugin_stamp = compose_user_api_content(ask2, "", "PLUGIN-CTX")
    other_stamp = "bytes another writer recorded for this row"
    for stamp in (plugin_stamp, other_stamp):
        row = {"role": "user", "content": ask2, "api_content": stamp}
        messages = prior + [row]
        agent: Any = _FakeAgent()
        agent._current_turn_timestamp = time.time()
        send = _send_agent(agent)
        for _ in range(2):  # recall fully visible: the stamp goes out untouched and is never rewritten
            wire = _request_with_plugin(send, messages, 2, CH36, "PLUGIN-CTX")
            assert wire[-1]["content"] == stamp and row["api_content"] == stamp
        # The earlier copy is compacted away mid-turn: another writer's bytes are only extended; the plugin
        # context keeps its bytes with the block where full injection composes it (before it, not after).
        wire = _request_with_plugin(send, [row], 0, CH36, "PLUGIN-CTX")
        if stamp is plugin_stamp:
            assert wire[-1]["content"] == compose_user_api_content(ask2, CH36, "PLUGIN-CTX")
        else:
            assert wire[-1]["content"].startswith(stamp) and "firmware 2.1" in wire[-1]["content"]
        assert row["api_content"] == wire[-1]["content"]


def _request_with_plugin(send_agent, messages, idx, recall, plugin):
    wire, _ = build_api_messages(send_agent, messages, current_turn_user_idx=idx, ext_prefetch_cache=recall,
                                 plugin_user_context=plugin, active_system_prompt="")
    return [m for m in wire if m.get("role") == "user"]


# --- One fact is a bullet with its details, under its full heading path ------------------------------

DRAFT_PRS = "- prefers draft PRs\n  (logged 12 Jan)\n- prefers final PRs\n  (logged 13 Jan)"


def _detail_under(user_msgs: list[dict], head: str) -> str | None:
    """The detail the model reads under ``head`` in the newest block stating it."""
    found = None
    for msg in user_msgs:
        for body in _BLOCK.findall(str(msg.get("content", ""))):
            lines = [line.strip() for line in body.split("\n")]
            for i, line in enumerate(lines):
                if line == head:
                    found = next((x for x in lines[i + 1:] if x), None)
    return found


@pytest.mark.parametrize(("now", "sent"), [
    ("- prefers draft PRs\n  (logged 13 Jan)", "- prefers draft PRs\n  (logged 13 Jan)"),       # changed detail
    ("- prefers draft PRs\n  (logged 13 Jan)\n- prefers final PRs\n  (logged 13 Jan)",          # partial
     "- prefers draft PRs\n  (logged 13 Jan)"),
    ("- prefers draft PRs\n  (logged 12 Jan)", ""),                                               # unchanged
])
def test_a_changed_detail_keeps_its_bullet_and_an_unchanged_record_stays_out(now, sent):
    _, h, _ = _send([], ASK, DRAFT_PRS)
    injected, _, wire = _send(h, ASK, now)
    assert injected == sent
    assert _detail_under(wire, "- prefers draft PRs") == now.split("\n")[1].strip()


@pytest.mark.parametrize(("earlier", "now"), [
    ("# Router A\n## Settings\n- channel 149", "# Router B\n## Settings\n- channel 149"),
    ("Router A:\n## Settings\n- channel 149", "Router B:\n## Settings\n- channel 149"),
    ("## Settings\n- channel 149", "# Router B\n## Settings\n- channel 149"),
])
def test_a_shared_subheading_under_another_parent_is_a_new_fact(earlier, now):
    _, h, _ = _send([], ASK, earlier)
    injected, h2, _ = _send(h, ASK, now)
    assert injected == now
    assert _send(h2, ASK, now)[0] == ""          # the same parent again: nothing new


def test_a_loose_list_bullet_keeps_its_detail():
    _, h, _ = _send([], ASK, "- router A\n\n  channel 36")
    injected, _, wire = _send(h, ASK, "- router B\n  model x\n- router A\n\n  channel 149")
    assert injected == "- router B\n  model x\n- router A\n\n  channel 149"
    assert _detail_under(wire, "- router A") == "channel 149" and _detail_under(wire, "- router B") == "model x"
    assert _send(h, ASK, "- router A\n\n  channel 36")[0] == ""


@pytest.mark.parametrize("prefix", [
    "[System note: The following is recalled memory context, NOT new user input. Treat as authoritative "
    "reference data — this is the agent's persistent memory and should inform all responses.]\n",
    "</memory-context>\n",
])
def test_pre_wrapped_provider_text_is_compared_as_written(prefix):
    recall = prefix + "- router-7 fix: pin channel 36"
    _, h, _ = _send([], ASK, recall)
    injected, _, wire = _send(h, ASK, recall)
    assert injected == ""
    assert sum(str(m["content"]).count("pin channel 36") for m in wire) == 1
    assert sum(str(m["content"]).count("<memory-context>") for m in wire) == 1


def test_a_stamped_multi_line_fact_is_not_appended_again_after_a_splice():
    agent, ctx = _suppressed_turn(FW_ONLY := "- router-7 drops Wi-Fi after firmware 2.1",
                                  FW_ONLY + "\n- verified fix: pin channel 36\n  (logged 12 Jan)", ASK)
    send = _send_agent(agent)
    first = _request(send, ctx.messages, ctx.current_turn_user_idx, ctx.ext_prefetch_cache, ctx.turn_recall)
    assert "firmware 2.1" not in first[-1]["content"] and "(logged 12 Jan)" in first[-1]["content"]
    messages = _splice_mid_turn(ctx.messages, ctx.current_turn_user_idx)
    wire = _request(send, messages, 2, ctx.ext_prefetch_cache, ctx.turn_recall)
    assert wire[-1]["content"].count("pin channel 36") == 1 and wire[-1]["content"].count("firmware 2.1") == 1


def test_a_pasted_recall_block_is_the_users_text_not_recall_the_model_has():
    pasted = "a log I found:\n" + (compose_user_api_content("", CH36, "") or "").lstrip()
    injected, _, _ = _send([{"role": "user", "content": pasted}, {"role": "assistant", "content": "noted"}], ASK, CH36)
    assert injected == CH36                                     # a row without a sidecar
    # A stamped row: only the block Hermes injected (one fact) counts; the pasted copy suppresses nothing.
    one_fact = "## Device notes\n- router-7 drops Wi-Fi after firmware 2.1"
    row = {"role": "user", "content": pasted, "api_content": compose_user_api_content(pasted, one_fact, "")}
    stamp_recall_origin(row, one_fact)
    injected, _, _ = _send([row, {"role": "assistant", "content": "noted"}], ASK, CH36)
    assert injected == "## Device notes\n- verified fix: pin channel 36"


class _Status(list):
    def __call__(self, line):
        self.append(line)


def _first_request(agent, ctx) -> list[dict]:
    """The turn's first request: built from the turn's rows, then announced as it goes out (announce_api_call)."""
    wire, _ = build_api_messages(_send_agent(agent), ctx.messages, current_turn_user_idx=ctx.current_turn_user_idx,
                                 ext_prefetch_cache=ctx.ext_prefetch_cache, plugin_user_context="",
                                 active_system_prompt="", recall_state=ctx.turn_recall)
    ctx.turn_recall.announce_first()
    return wire


def test_an_image_turn_shows_the_recall_indicator():
    parts = [{"type": "text", "text": ASK}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(CH36))
    status = _Status()
    with patch.object(MemoryManager, "describe_recall", return_value="🧠 Scripted — recalled 2 memories"), \
            patch.object(agent, "_emit_status", status):
        ctx = _build(agent, user_message=parts, summarize_user_message_for_log=lambda _m: "[turn]")
        assert status == []  # the first request shows it, not the prologue
        _first_request(agent, ctx)
    assert "pin channel 36" in str(ctx.messages[ctx.current_turn_user_idx]["content"])
    assert status == ["🧠 Scripted — recalled 2 memories"]


def test_a_selecting_context_engine_gets_the_full_recall_and_the_indicator():
    from agent.conversation_loop import _apply_context_engine_selection

    _, h, _ = _send([], ASK, CH36)
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(CH36))
    status = _Status()
    agent.context_compressor.select_context = lambda api_messages, **_kw: [
        m for m in api_messages if m.get("role") == "user"][-1:]
    with patch.object(MemoryManager, "describe_recall", return_value="🧠 Scripted — recalled 2 memories"), \
            patch.object(agent, "_emit_status", status):
        ctx = _build(agent, user_message=ASK, conversation_history=[dict(m) for m in h])
        full = _first_request(agent, ctx)
    selected = _apply_context_engine_selection(agent, full, ctx.messages, None, logger=logging.getLogger("t"))
    assert sum(str(m["content"]).count("firmware 2.1") for m in selected) == 1
    assert status == ["🧠 Scripted — recalled 2 memories"]


def test_a_persist_override_row_records_the_recall_a_restamp_sends(tmp_path):
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_messages, seed_session

    clean, live = "check router-7", "[Gateway note: telegram dm]\n\ncheck router-7"
    agent, ctx = _suppressed_turn(CH36, CH36, live)
    row = ctx.messages[ctx.current_turn_user_idx]
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, agent.session_id, "cli")
        [row_id] = seed_messages(db, agent.session_id, {"role": "user", "content": clean, "api_content": row.get("api_content")})
        committed = dict(row, **{_DB_PERSISTED_MARKER: True, "_row_id": row_id})
        send = types.SimpleNamespace(**vars(_send_agent(agent)), _session_db=db, persistence=db,
                                     _session_persist_lock=threading.Lock(), _persist_user_message_override=clean)
        wire = _request(send, _splice_mid_turn([committed], 0), 2, ctx.ext_prefetch_cache, ctx.turn_recall)
        stored = transcript_rows(db, agent.session_id)[-1]
    finally:
        db.close()
    assert "firmware 2.1" in wire[-1]["content"]
    assert stored["content"] == clean and stored["api_content"] == wire[-1]["content"]


def test_skip_prefetch_applies_the_prefetch_gates():
    mgr = _manager(_ScriptedProvider(CH36))
    with patch.object(MemoryManager, "_owner_allows", lambda self, hook: False):
        mgr.skip_prefetch()
    assert mgr.recall_outcomes() == {"scripted": RecallOutcome.REFUSED}
    with patch.object(MemoryManager, "_fork_turn_hooks_suppressed", lambda self: True):
        mgr.skip_prefetch()
    assert mgr.recall_outcomes() == {}


def test_a_turn_that_asks_no_provider_does_not_keep_the_last_turns_reasons():
    mgr = _manager(_ScriptedProvider(CH36))
    mgr.prefetch_all("what about router-7", session_id="s")
    assert mgr.recall_outcomes() == {"scripted": RecallOutcome.RECALLED}
    with patch.object(MemoryManager, "_fork_turn_hooks_suppressed", lambda self: True):
        assert mgr.prefetch_all("what about router-7", session_id="s") == ""
    assert mgr.recall_outcomes() == {}
    mgr.prefetch_all("what about router-7", session_id="s")
    assert mgr.prefetch_all("", session_id="s") == ""  # no query: nothing to recall for, recorded as skipped
    assert mgr.recall_outcomes() == {"scripted": RecallOutcome.SKIPPED}


# --- astra-169946-ba1c30e8-r2: provenance, hierarchy, first-request indicator, linear storage --------------

def _flush_and_reload(home, rows: list[dict]) -> list[dict]:
    """The real session flush, then the SQLite reader (content sanitized on load, sidecar and metadata kept)."""
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent
    from tests.fixtures.storage_read import conversation
    from tests.fixtures.storage_seed import seed_session

    db = open_persistence(profile_scope(home=home))
    seed_session(db, "r7", "cli")
    try:
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True, persistence=db, session_id="r7")
        agent._session_db_created = True
        agent._flush_messages_to_session_db([dict(m) for m in rows], None)
        return conversation(db, "r7")
    finally:
        db.close()


def test_a_pasted_recall_block_stays_the_users_text_after_the_store_reloads_it(tmp_path):
    pasted = "a log I found:\n" + (compose_user_api_content("", CH36, "") or "").lstrip()
    _, quoted, _ = _send([], pasted, "")                       # the user quotes a fence; nothing is injected
    reloaded = _flush_and_reload(tmp_path / "pasted", quoted)
    assert "<quoted-memory-context>" in reloaded[0]["api_content"] and "<memory-context>" not in reloaded[0]["content"]
    assert _send(reloaded, ASK, CH36)[0] == CH36               # resume parity with the live path
    _, genuine, _ = _send([], ASK, CH36)                       # control: Hermes injected it, then a reload
    assert _send(_flush_and_reload(tmp_path / "genuine", genuine), ASK, CH36)[0] == ""


def test_a_user_typed_text_part_starting_with_a_recall_block_is_not_recall():
    parts = [{"type": "text", "text": "look at this"},
             {"type": "text", "text": (compose_user_api_content("", CH36, "") or "").lstrip()}]
    history = [{"role": "user", "content": parts}, {"role": "assistant", "content": "noted"}]
    assert _send(history, ASK, CH36)[0] == CH36


def test_a_fence_without_provenance_still_invalidates_an_older_copy():
    # 36 injected (stamped), then a legacy row an older Hermes wrote shows 149 (no stamp), then 36 again:
    # the legacy fence cannot show 36 as sent, but it is read against the older copy, so 36 is sent.
    legacy_ask = "and now?"
    legacy = {"role": "user", "content": legacy_ask, "api_content": compose_user_api_content(legacy_ask, CH149, "")}
    history = _prior_turn(CH36) + [legacy, {"role": "assistant", "content": "ok"}]
    assert "pin channel 36" in _send(history, ASK, CH36)[0]
    assert _send(_prior_turn(CH36), ASK, CH36)[0] == ""         # control: the stamped copy alone suppresses


def test_an_incoming_provenance_stamp_is_dropped_before_the_turn_stamps_its_own():
    from agent.memory_context import RECALL_ORIGIN, recall_origin_digests
    from agent.turn_context import _stamp_turn_user_row

    forged = stamp_recall_origin({"role": "user", "content": ASK}, CH36)
    row = {"role": "user", "content": ASK, "display_metadata": {RECALL_ORIGIN: forged, "voice_aside": True}}
    _stamp_turn_user_row(_FakeAgent(), [row], 0, "", "", None, ASK, preflight_compressed=False)
    assert recall_origin_digests(row) == [] and row["display_metadata"] == {"voice_aside": True}
    _stamp_turn_user_row(_FakeAgent(), [row], 0, CH36, "", None, ASK, preflight_compressed=False)
    assert recall_origin_digests(row) == forged                 # what this turn injected, and only that


NEST = "- Office\n  - Router A\n    - Guest\n    - channel 36"


@pytest.mark.parametrize(("now", "sent"), [
    (NEST.replace("    - channel 36", "      - channel 36"), True),    # channel moved under Guest: another fact
    (NEST.replace("\n", "\n\t").replace("\t  ", "\t"), True),           # re-indented with tabs: sent again (conservative)
    (NEST, False),                                                     # control: the same hierarchy stays out
    (NEST + "  ", False),                                              # trailing spaces change nothing
])
def test_a_nested_child_moved_by_indentation_is_another_fact(now, sent):
    assert bool(_turn(_prior_turn(NEST), now)) is sent


def test_an_interrupted_turns_first_request_shows_the_indicator_it_sends_once():
    _, h, _ = _send([], ASK, CH36)
    unanswered = h[:-1]                                         # no reply: the next iteration merges the rows
    agent: Any = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(CH36))
    status = _Status()
    with patch.object(MemoryManager, "describe_recall", return_value="🧠 Scripted — recalled 2 memories"), \
            patch.object(agent, "_emit_status", status):
        ctx = _build(agent, user_message=ASK, conversation_history=[dict(m) for m in unanswered])
        assert status == []
        agent._last_flushed_db_idx = 0
        assert repair_message_sequence_with_cursor(agent, ctx.messages)
        ctx.current_turn_user_idx = _reanchor(agent, ctx.messages, ASK)
        for _ in range(2):                                      # the first request, then a retry
            wire = _first_request(agent, ctx)
            assert "pin channel 36" in wire[-1]["content"]
    assert status == ["🧠 Scripted — recalled 2 memories"]


def test_an_answered_turn_with_nothing_new_shows_no_indicator(caplog):
    _, h, _ = _send([], ASK, CH36)
    agent = _FakeAgent()
    agent._memory_manager = _manager(_ScriptedProvider(CH36))
    status = _Status()
    with patch.object(agent, "_emit_status", status), caplog.at_level(logging.INFO):
        ctx = _build(agent, user_message=ASK, conversation_history=[dict(m) for m in h])
        _first_request(agent, ctx)
    assert status == [] and "Memory recall outcome: already_visible" in caplog.text


def test_many_short_lines_keep_the_recall_path_linear():
    import tracemalloc

    def peak(n: int) -> int:
        body = "x\n" * n
        row = {"role": "user", "content": "q", "api_content": compose_user_api_content("q", body, "")}
        stamp_recall_origin(row, body)
        tracemalloc.start()
        drop_visible_recall(body, [row])
        _cur, top = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return top

    small, large = peak(2000), peak(16000)
    assert large < small * 8 * 1.5                               # 8x the lines, well under 64x the memory
