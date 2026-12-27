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
