"""A long Telegram reply that splits inside a code block still arrives as code, and the emphasis after it as emphasis."""

import asyncio

import pytest

from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig
from tests.gateway.test_telegram_split_entities import _adapter, _BotApi, _styled_everywhere

CODE = "\n".join(f"line_{i} = compute({i})" for i in range(420))
REPLY = f"Here is the file:\n\n```python\n{CODE}\n```\n\nThat is all of it."


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["final-edit", "stream"])
async def test_split_inside_code_keeps_every_part_a_code_block(streamed):
    bot = _BotApi()
    if streamed:
        consumer = GatewayStreamConsumer(_adapter(bot), "4242", StreamConsumerConfig(cursor=""))
        consumer.on_delta(REPLY)
        consumer.finish()
        await asyncio.wait_for(consumer.run(), timeout=60)
    else:
        assert (await _adapter(bot).edit_message("4242", "99", REPLY, finalize=True)).success
    assert len(bot.calls) > 2 and all(mode == "MarkdownV2" for mode, _ in bot.calls)
    for _, text in bot.calls:
        assert "\\`" not in text, text[-60:]  # an escaped fence is shown as literal backticks
        assert sum(line.startswith("```") for line in text.split("\n")) == 2, text[-60:]


@pytest.mark.asyncio
async def test_emphasis_after_code_survives_a_cut_just_before_the_closing_fence():
    """That cut lost the splitter's place in the reply, so italics cut later showed literal asterisks."""
    for pad in range(0, 60, 6):
        bot = _BotApi()
        code = "x" * pad + ("\n" + "x" * 59) * 100
        content = f"```python\n{code}\n```\n\n" + "Now *a long italic stretch of words that goes on* then. " * 160
        assert (await _adapter(bot).edit_message("4242", "99", content, finalize=True)).success
        assert _styled_everywhere(bot.calls), (pad, [text[-40:] for _, text in bot.calls])
