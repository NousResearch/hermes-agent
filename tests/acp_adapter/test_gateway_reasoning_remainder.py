"""``_final_remainder`` returns only the reply text the editor has not seen (#161152).

An ACP launch keeps the gateway's projected reasoning block in the final text
(``_acp_launch``) while the reply's deltas are also streamed as message chunks.
``_final_remainder`` used to compare the whole final text with the streamed reply,
miss, and re-send the block plus the entire reply.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from gateway.config import Platform
from gateway.runtime_footer import FooteredReply

REASONING_BLOCK = "💭 **Reasoning:**\n```\nTHINKING\n```\n\n"
REASONING_WITH_REPLY_PREFIX = (
    "💭 **Reasoning:**\n```\nLet me think.\n\nI should inspect the file.\n```\n\n")


def _remainder(agent, aid, streamed, text):
    agent._streamed[aid] = streamed
    agent._segments[aid] = []
    agent._cut[aid] = None
    return agent._final_remainder(
        aid, {"text": text, "outcome": "completed", "reasoning": "weigh it"})


def test_a_fully_streamed_reply_is_not_replayed_from_the_reasoning_block():
    agent = GatewayACPAgent()

    assert _remainder(agent, "a1", "THE-ANSWER", REASONING_BLOCK + "THE-ANSWER") == ""


def test_only_the_unseen_tail_of_a_partially_streamed_reply_is_sent():
    agent = GatewayACPAgent()

    assert _remainder(agent, "a2", "AN", REASONING_BLOCK + "ANSWER") == "SWER"


def test_a_reply_that_repeats_the_streamed_prefix_keeps_its_tail():
    agent = GatewayACPAgent()

    assert _remainder(agent, "a3", "HA", REASONING_BLOCK + "HAHA") == "HA"


def test_a_reasoning_line_that_starts_with_the_streamed_prefix_is_not_the_boundary():
    agent = GatewayACPAgent()

    assert _remainder(agent, "a4", "I", REASONING_WITH_REPLY_PREFIX + "I inspected the file.") == (
        " inspected the file.")


@pytest.mark.parametrize("block", [
    "> 💭 **Reasoning:**\n> weigh it\n\n",
    "-# 💭 Reasoning\n-# weigh it\n\n",
])
def test_quote_style_blocks_align_on_the_blank_line_after_the_block(block):
    agent = GatewayACPAgent()

    assert _remainder(agent, "a5", "AN", block + "ANSWER") == "SWER"


def test_a_code_fence_in_a_quote_style_reply_is_not_the_block_terminator():
    agent = GatewayACPAgent()
    block = "> 💭 **Reasoning:**\n> weigh it\n\n"
    reply = "Here it is.\n\n```python\nx=1\n```\n\nHere it is. Done."

    assert _remainder(agent, "a6", "Here it is.", block + reply) == (
        "\n\n```python\nx=1\n```\n\nHere it is. Done.")


def test_a_transformed_final_without_a_block_is_not_suppressed():
    agent = GatewayACPAgent()
    rewritten = "Rewritten with a preamble:\n\nRAW ANSWER"

    assert _remainder(agent, "a7", "RAW ANSWER", rewritten) == "\n\n" + rewritten


def test_a_rewritten_reply_after_the_block_is_not_replaced_by_reasoning_text():
    agent = GatewayACPAgent()
    rewritten = REASONING_BLOCK + "Actually, no."

    assert _remainder(agent, "a8", "I", rewritten) == "\n\n" + rewritten


def test_a_stream_longer_than_the_final_sends_nothing():
    agent = GatewayACPAgent()

    assert _remainder(agent, "a9", "THE-ANSWER\n\nNO_REPLY", REASONING_BLOCK + "THE-ANSWER") == ""


def test_a_replay_gap_after_the_block_does_not_repeat_the_reply():
    agent = GatewayACPAgent()
    agent._streamed["a10"] = ""
    agent._segments["a10"] = []
    agent._cut["a10"] = "THE-ANSWER"

    assert agent._final_remainder(
        "a10", {"text": REASONING_BLOCK + "THE-ANSWER", "outcome": "completed",
                "reasoning": "weigh it"}) == ""


def test_an_interim_showing_the_bare_reply_dedupes_the_block_prefixed_final():
    agent = GatewayACPAgent()
    agent._streamed["a11"] = ""
    agent._segments["a11"] = ["THE-ANSWER"]
    agent._cut["a11"] = None

    assert agent._final_remainder(
        "a11", {"text": REASONING_BLOCK + "THE-ANSWER", "outcome": "completed",
                "reasoning": "weigh it"}) == ""


def test_a_post_gap_interim_dedupes_the_block_prefixed_final():
    agent = GatewayACPAgent()
    agent._streamed["a12"] = ""
    agent._segments["a12"] = ["THE-ANSWER"]
    agent._cut["a12"] = ""

    assert agent._final_remainder(
        "a12", {"text": REASONING_BLOCK + "THE-ANSWER", "outcome": "completed",
                "reasoning": "weigh it"}) == ""


def test_the_post_tool_paragraph_break_does_not_hide_the_replay():
    agent = GatewayACPAgent()

    assert _remainder(agent, "a13", "\n\nTHE-ANSWER", REASONING_BLOCK + "THE-ANSWER") == ""
    assert _remainder(agent, "a14", "\n\nAN", REASONING_BLOCK + "ANSWER") == "SWER"


def test_a_block_shaped_final_without_the_gateway_reasoning_is_not_parsed():
    agent = GatewayACPAgent()
    text = "💭 **Note:**\n```\nfoo\n```\n\nDone."
    agent._streamed["a15"] = "Done."
    agent._segments["a15"] = []
    agent._cut["a15"] = None

    assert agent._final_remainder(
        "a15", {"text": text, "outcome": "completed"}) == "\n\n" + text


def test_the_gateway_rendered_block_is_recognised(monkeypatch):
    import gateway.run as gateway_run
    from gateway import session_setting_commands
    from gateway.run_turn_persistence import GatewayTurnPersistenceMixin

    monkeypatch.setattr(gateway_run, "_load_gateway_config",
                        lambda: {"display": {"show_reasoning": True}})
    monkeypatch.setattr(session_setting_commands, "local_policy",
                        lambda runner, source: SimpleNamespace(source="acp"))
    text = GatewayTurnPersistenceMixin()._hmwa_prepend_reasoning(
        {"last_reasoning": "weigh it"}, "THE-ANSWER", SimpleNamespace(platform=Platform.LOCAL), False)

    assert text.startswith("💭 **")
    assert _remainder(GatewayACPAgent(), "a12", "THE-ANSWER", text) == ""


def test_without_streaming_the_whole_final_is_still_sent():
    agent = GatewayACPAgent()

    assert _remainder(agent, "a13", "", REASONING_BLOCK + "THE-ANSWER") == (
        REASONING_BLOCK + "THE-ANSWER")


@pytest.mark.asyncio
@pytest.mark.parametrize("with_reasoning", [False, True], ids=["plain", "with-reasoning-block"])
@pytest.mark.parametrize("streamed, remainder", [
    ("\n\nAnswer.", "\n\nmodel-x"),
    ("\n\nAnswer.\n", "\nmodel-x"),
    ("\n\nAnswer. ", "\n\nmodel-x"),
    ("\n\nAnswer. \n", "\n\nmodel-x"),
    ("\n\nAns", "wer.\n\nmodel-x"),
])
async def test_runtime_footer_appends_once_after_streamed_answer_with_trailing_whitespace(
    with_reasoning, streamed, remainder,
):
    agent = GatewayACPAgent()
    agent._snapshots["s"] = {}
    agent._gateway = AsyncMock()
    agent._conn = AsyncMock()
    await agent._project({"session_id": "s", "type": "message.delta", "admission_id": "a",
                          "payload": {"text": streamed}})
    final = str(FooteredReply("Answer.", "model-x"))
    payload = {"outcome": "completed", "text": (REASONING_BLOCK + final) if with_reasoning else final}
    if with_reasoning:
        payload["reasoning"] = "weigh it"
    await agent._project({"session_id": "s", "type": "message.complete", "admission_id": "a",
                          "payload": payload})
    updates = [call.kwargs["update"] for call in agent._conn.session_update.await_args_list]
    assert len(updates) == 2
    assert updates[0].message_id and updates[1].message_id == updates[0].message_id
    assert [u.content.text for u in updates] == [streamed, remainder]


@pytest.mark.parametrize("with_reasoning", [False, True], ids=["plain", "with-reasoning-block"])
def test_trailing_space_does_not_truncate_a_word_rewrite(with_reasoning):
    agent = GatewayACPAgent()
    final = (REASONING_BLOCK + "Planet Earth") if with_reasoning else "Planet Earth"
    agent._streamed["a16"] = "\n\nPlan "
    agent._segments["a16"] = []
    agent._cut["a16"] = None
    payload = {"text": final, "outcome": "completed"}
    if with_reasoning:
        payload["reasoning"] = "weigh it"

    assert agent._final_remainder("a16", payload) == "\n\n" + final
