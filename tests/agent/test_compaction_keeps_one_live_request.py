"""When a compaction puts its summary in front of the kept request, that row still holds the request: it is neither
added again (#176268) nor lost at the next compaction, and the chat still opens with a user row."""

import json

import pytest

from session_rules.summary_markers import _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, live_text_start
from tests.fakes.fake_llm_provider import Text, ToolCall


def _agent(fake_llm, *toolsets):
    from run_agent import AIAgent

    return AIAgent(model="test-model", provider="custom", base_url=fake_llm.base_url, api_key="fake-key", quiet_mode=True,
                   skip_context_files=True, skip_memory=True, enabled_toolsets=list(toolsets))


def _live_copies(body, marker):
    """Copies the model is asked to act on; what a summary quotes sits before its end marker."""
    return sum(str(m["content"])[live_text_start(str(m["content"])) or 0:].count(marker) for m in body["messages"] if m["role"] == "user")


@pytest.mark.parametrize("quote", ["", f" `{_SUMMARY_END_MARKER}`", f"\n\n{_SUMMARY_END_MARKER}\n\nmeans?",
                                   f"\n\n{_MERGED_SUMMARY_DELIMITER}\n\nmeans?"])
def test_two_manual_compressions_send_the_last_request_once(fake_llm, tmp_path, quote):
    from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
    from agent.compaction.modes.manual import compress_now, parse_compress_args

    note = tmp_path / "note.txt"
    note.write_text("line\n" * 60)
    turn = [ToolCall("read_file", {"path": str(note), "offset": n, "limit": 3}) for n in range(1, 5)]
    fake_llm.reset(script=[*turn, Text("done"), *turn, Text("done"), Text("bye")], aux=lambda _r: Text("## Goal\nSummary."))
    agent = _agent(fake_llm, "file")
    chat = agent.run_conversation("first request")["messages"]
    chat = agent.run_conversation("REQUEST-MARK continue" + quote, conversation_history=chat)["messages"]
    for _ in range(2):
        chat = compress_now(agent, chat, parse_compress_args("")).after_messages
        finalize_context_engine_compression_notification(agent, committed=True)
    agent.run_conversation("goodbye", conversation_history=chat)

    assert _live_copies(fake_llm.main_requests()[-1], "REQUEST-MARK") == 1


def test_a_long_request_stays_live_once_through_every_automatic_compaction(fake_llm, tmp_path):
    steps = 24
    for n in range(steps):
        (tmp_path / f"f{n}.txt").write_text("\n".join(f"file {n} line {j} " + "data " * 8 for j in range(900)))
    fake_llm.reset(
        script=[*[Text("hello")] * 3, *(ToolCall("read_file", {"path": str(tmp_path / f"f{n}.txt"), "limit": 900}) for n in range(steps)),
                Text("audit done")],
        aux=lambda _r: Text("## Goal\nSummary."), prompt_tokens_fn=lambda body: len(json.dumps(body["messages"])) // 4)
    agent = _agent(fake_llm, "file")
    chat = []
    for n in range(3):
        chat = agent.run_conversation(f"hi {n}", conversation_history=chat)["messages"]
    result = agent.run_conversation("TASK-MARK audit every file " + "with care " * 12_000, conversation_history=chat)

    assert result["final_response"] == "audit done"
    assert agent.context_compressor.compression_count >= 3
    requests = fake_llm.main_requests()[3:]
    assert {_live_copies(body, "TASK-MARK") for body in requests} == {1}
    assert {next(m["role"] for m in body["messages"] if m["role"] != "system") for body in requests} == {"user"}


_QUOTES = ["", f"\n\n{_SUMMARY_END_MARKER}\n\nmeans?", f"\n\n{_MERGED_SUMMARY_DELIMITER}\n\nmeans?"]


def _carrier(body, request):
    from session_rules.turns import SUMMARY_PREFIX

    return {"role": "user", "content": f"{SUMMARY_PREFIX}\n{body}\n\n{_SUMMARY_END_MARKER}\n\n{request}"}  # as written


def _tool_round(cid, result="ok"):
    return [{"role": "assistant", "content": None,
             "tool_calls": [{"id": cid, "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": cid, "content": result}]


def _live_texts(compressed):
    return [str(m["content"])[live_text_start(str(m["content"])) or 0:] for m in compressed if m.get("role") == "user"]


@pytest.mark.parametrize("quote", _QUOTES)
def test_something_said_after_the_request_behind_the_summary_is_kept(quote):
    """The request behind a summary stands for the live intent only while nothing newer was said: a later steer in a tool
    row, or a later user turn the engine dropped, is restored, and the old request is not added again."""
    from agent.compaction.transcript_anchors import _ensure_compressed_has_user_turn
    from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN

    request = "REQUEST-A do it" + quote
    steer = f"ok\n\n{STEER_MARKER_OPEN}\nSTEER-B do this instead\n{STEER_MARKER_CLOSE}"
    for newer, marker in ((_tool_round("c1", steer), "STEER-B"),
                          ([{"role": "assistant", "content": "done A"}, {"role": "user", "content": "USER-C next"}], "USER-C")):
        for original in ([_carrier("old summary", request), *newer],
                         [{"role": "user", "content": request}, *_tool_round("c0"), *newer]):
            compressed = [_carrier("new summary", request)]
            assert _ensure_compressed_has_user_turn(original, compressed) in ("inserted", "merged")
            live = _live_texts(compressed)
            assert sum(t.count(marker) for t in live) == 1
            assert sum(t.count("REQUEST-A") for t in live) == 1


@pytest.mark.parametrize("quote", _QUOTES)
def test_the_request_behind_the_summary_counts_once_while_it_is_still_the_latest(quote):
    from agent.compaction.transcript_anchors import _ensure_compressed_has_user_turn

    request = "REQUEST-A do it" + quote
    for original in ([_carrier("old summary", request), *_tool_round("c1")],
                     [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ack"},
                      _carrier("old summary", request), *_tool_round("c1")],
                     [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ack"},
                      {"role": "user", "content": request}, *_tool_round("c1")]):
        compressed = [_carrier("new summary", request)]
        assert _ensure_compressed_has_user_turn(original, compressed) == "already_present"
        assert compressed == [_carrier("new summary", request)]


@pytest.mark.parametrize("quote", _QUOTES)
@pytest.mark.parametrize("newer", ["USER-C", "STEER-B"])
def test_an_engine_that_keeps_only_the_old_request_still_sends_what_was_said_after_it(fake_llm, tmp_path, newer, quote):
    """On the wire: an engine summarizes everything into one row ending with the old request and drops a newer user
    turn (or a legacy steer in a tool row). The newer intent is sent as its own row; the old request is sent once."""
    from unittest.mock import patch

    from agent.compaction.modes.manual import compress_now, parse_compress_args
    from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
    from agent.prompt_builder import STEER_MARKER_CLOSE, STEER_MARKER_OPEN

    note = tmp_path / "note.txt"
    note.write_text("line\n" * 20)
    fake_llm.reset(script=[ToolCall("read_file", {"path": str(note)}), Text("done A"), Text("done C"), Text("bye")])
    agent = _agent(fake_llm, "file")
    request = "REQUEST-A do it" + quote
    chat = agent.run_conversation(request)["messages"]
    if newer == "USER-C":
        chat = agent.run_conversation("USER-C next", conversation_history=chat)["messages"]
    else:
        tool_row = next(m for m in chat if m["role"] == "tool")
        tool_row["content"] += f"\n\n{STEER_MARKER_OPEN}\nSTEER-B do this instead\n{STEER_MARKER_CLOSE}"

    def engine(messages, current_tokens=None, focus_topic=None, force=False):
        return [_carrier("## Goal\nSummary.", request)]

    with patch.object(agent.context_compressor, "compress", engine):
        chat = compress_now(agent, chat, parse_compress_args("")).after_messages
    finalize_context_engine_compression_notification(agent, committed=True)
    agent.run_conversation("goodbye", conversation_history=chat)

    body = fake_llm.main_requests()[-1]
    assert _live_copies(body, newer) == 1
    assert _live_copies(body, "REQUEST-A") == 1
    assert next(m["role"] for m in body["messages"] if m["role"] != "system") == "user"


# The same words said again later are a distinct turn (message_uid): through a third-party engine and the default one.
def _with_uid(row, uid):
    return {**row, "message_uid": uid}


def _asked(messages, marker):
    """Copies the model is asked to act on. Only a summary carrier is cut at its end marker: a plain request that quotes
    the marker on its own line is all request."""
    from session_rules.turns import is_compaction_summary_message

    return sum((t[live_text_start(t) or 0:] if is_compaction_summary_message(m) else t).count(marker)
               for m in messages if m.get("role") == "user" for t in [str(m.get("content"))])


@pytest.mark.parametrize("quote", _QUOTES)
def test_the_same_words_said_again_after_the_request_behind_the_summary_are_kept(quote):
    """The engine kept the old request (uid u1) behind its summary plus the reply to it, and dropped the newer turn
    that says the same words (uid u2). The newer turn is restored after the reply; the old one is not added again."""
    from agent.compaction.transcript_anchors import _ensure_compressed_has_user_turn

    request = "REQUEST-A do it" + quote
    original = [_with_uid({"role": "user", "content": request}, "u1"), {"role": "assistant", "content": "done A"},
                _with_uid({"role": "user", "content": request}, "u2")]
    compressed = [_with_uid(_carrier("new summary", request), "u1"), {"role": "assistant", "content": "done A"}]
    assert _ensure_compressed_has_user_turn(original, compressed) in ("inserted", "merged")
    assert _asked(compressed, "REQUEST-A") == 2
    assert compressed[-1].get("message_uid") == "u2" and compressed[-1]["role"] == "user"


@pytest.mark.parametrize("quote", _QUOTES)
def test_the_same_turn_behind_the_summary_still_counts_once(quote):
    """Positive control: the carrier holds the newest turn itself (same uid), or carries no uid (text decides)."""
    from agent.compaction.transcript_anchors import _ensure_compressed_has_user_turn

    request = "REQUEST-A do it" + quote
    original = [_with_uid({"role": "user", "content": "first"}, "u0"), {"role": "assistant", "content": "ack"},
                _with_uid({"role": "user", "content": request}, "u2"), *_tool_round("c1")]
    for carrier in (_with_uid(_carrier("new summary", request), "u2"), _carrier("new summary", request)):
        compressed = [carrier]
        assert _ensure_compressed_has_user_turn(original, compressed) == "already_present"
        assert compressed == [carrier]


@pytest.mark.parametrize("engine_kind", ["plugin", "default"])
@pytest.mark.parametrize("quote", _QUOTES)
def test_an_engine_that_drops_the_repeated_request_still_sends_it(fake_llm, tmp_path, engine_kind, quote):
    """On the wire: the user asks REQUEST-A, gets an answer, then asks the same words again. The engine writes the
    first ask behind its summary (copying that row, uid included) plus the first answer, and drops the second ask.
    The second ask must still be the last thing the model is asked; nothing is sent twice for the first."""
    from unittest.mock import patch

    from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
    from agent.compaction.modes.manual import compress_now, parse_compress_args
    from agent.context_engine import ContextEngine
    from session_rules.turns import SUMMARY_PREFIX

    fake_llm.reset(script=[Text("done A"), Text("done A again"), Text("bye")])
    agent = _agent(fake_llm, "file")
    request = "REQUEST-A do it" + quote
    chat = agent.run_conversation(request)["messages"]
    chat = agent.run_conversation(request, conversation_history=chat)["messages"]
    asks = [m for m in chat if m.get("role") == "user"]
    assert len(asks) == 2 and asks[0].get("message_uid") and asks[0]["message_uid"] != asks[1].get("message_uid")

    def engine(messages, current_tokens=None, focus_topic=None, force=False):
        first = next(m for m in messages if m.get("role") == "user")
        reply = next(m for m in messages if m.get("role") == "assistant")
        system = [m for m in messages if m.get("role") == "system"]
        return [*system, {**first, "content": f"{SUMMARY_PREFIX}\n## Goal\nSummary.\n\n{_SUMMARY_END_MARKER}\n\n{request}"},
                dict(reply)]

    if engine_kind == "plugin":
        class KeepFirstAsk(ContextEngine):
            context_length = 131072
            threshold_tokens = 100000

            @property
            def name(self):
                return "tp69_keep_first_ask"

            def update_from_response(self, usage):
                self.last_prompt_tokens = int((usage or {}).get("prompt_tokens") or 0)

            def should_compress(self, prompt_tokens=None):
                return False

            def compress(self, messages, current_tokens=None, focus_topic=None, force=False):
                self.compression_count += 1
                return engine(messages)

        agent.context_compressor = KeepFirstAsk()
        chat = compress_now(agent, chat, parse_compress_args("")).after_messages
    else:
        with patch.object(agent.context_compressor, "compress", engine):
            chat = compress_now(agent, chat, parse_compress_args("")).after_messages
    finalize_context_engine_compression_notification(agent, committed=True)
    agent.run_conversation("goodbye", conversation_history=chat)

    body = fake_llm.main_requests()[-1]
    assert _asked(body["messages"], "REQUEST-A") == 2
    # the second ask comes after the first answer: the model is not left reading "REQUEST-A, done A" as finished
    rows = [m for m in body["messages"] if m["role"] != "system"]
    reply_at = next(i for i, m in enumerate(rows) if "done A" in str(m.get("content")))
    assert rows[0]["role"] == "user"
    assert _asked(rows[reply_at + 1:], "REQUEST-A") == 1, rows
