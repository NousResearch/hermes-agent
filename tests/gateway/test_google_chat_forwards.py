"""A message forwarded to Hermes in Google Chat arrives as a forward, not as a reply or the user's words."""

import pytest

from plugins.platforms.google_chat.adapter import GoogleChatAdapter
from tests.gateway.test_google_chat import _base_config, _make_chat_envelope


def _meta(**extra):
    return {"name": "spaces/OTHER/messages/ORIG.1", **extra, "quotedMessageSnapshot": {
        "sender": "Ana", "text": "roll back 4.2, see runbook",
        "formattedText": "roll back 4.2, see <https://wiki.example/r|runbook>",
        "attachments": [{"contentName": "trace.log"}]}}


async def _event(text, meta):
    env = _make_chat_envelope(text=text, quoted_message_metadata=meta)
    return await GoogleChatAdapter(_base_config())._build_message_event(env["chat"]["messagePayload"]["message"], env)


@pytest.mark.asyncio
@pytest.mark.parametrize("comment", ["", "summarize this"])
async def test_a_forward_is_labelled_with_its_author_and_space(comment):
    event = await _event(comment, _meta(quoteType="FORWARD", forwardedMetadata={"spaceDisplayName": "SRE"}))
    assert (event.text, event.reply_to_text, event.reply_to_message_id) == (comment, None, None)
    assert event.attachment_note == (
        "[Forwarded message from Ana in SRE]\nroll back 4.2, see <https://wiki.example/r|runbook>\n"
        "Files (not downloaded): trace.log\n[End of forwarded message]")


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{}, {"quoteType": "REPLY"}])
async def test_a_quote_reply_is_still_a_reply(extra):
    event = await _event("why?", _meta(**extra))
    assert (event.reply_to_text, event.attachment_note) == ("roll back 4.2, see runbook", None)
