"""A labelled link in an inbound Google Chat message keeps its URL, on the words it was put on."""

import pytest

from plugins.platforms.google_chat.adapter import GoogleChatAdapter
from plugins.platforms.google_chat.inbound_links import restore_link_urls
from tests.gateway.test_google_chat import _base_config, _make_chat_envelope


@pytest.mark.asyncio
async def test_the_agent_receives_a_labelled_link_with_its_url():
    env = _make_chat_envelope(text="see (AIG-1646) and Docs please")
    msg = env["chat"]["messagePayload"]["message"]
    msg["formattedText"] = "see (<https://jira.example/AIG-1646|AIG-1646>) and <https://docs.example/a|Docs> please"
    event = await GoogleChatAdapter(_base_config())._build_message_event(msg, env)
    assert event.text == "see ([AIG-1646](https://jira.example/AIG-1646)) and [Docs](https://docs.example/a) please"
    # A command's arguments stay the words that were typed, as its handler expects.
    msg["text"] = msg["argumentText"] = "/title AIG-1646"
    msg["formattedText"] = "/title <https://jira.example/AIG-1646|AIG-1646>"
    assert (await GoogleChatAdapter(_base_config())._build_message_event(msg, env)).text == "/title AIG-1646"
    msg["text"] = msg["argumentText"] = "/var/log/app.log is full, see Docs"  # a file path is no command
    msg["formattedText"] = "/var/log/app.log is full, see <https://docs.example/a|Docs>"
    event = await GoogleChatAdapter(_base_config())._build_message_event(msg, env)
    assert event.text == "/var/log/app.log is full, see [Docs](https://docs.example/a)"


def test_a_link_lands_on_the_linked_words_only():
    # The same word earlier, unlinked: the URL must not land on "do not use Docs".
    assert restore_link_urls(
        "Do not use Docs; use Docs", "Do not use Docs; use <https://docs.example/new|Docs>",
    ) == "Do not use Docs; use [Docs](https://docs.example/new)"
    # Nor may the bot mention that argumentText strips shift it to a later "users".
    assert restore_link_urls(
        "Open the users page, not the users sheet",
        "<users/1064> Open the <https://app.example|users> page, not the users sheet",
    ) == "Open the [users](https://app.example) page, not the users sheet"
    # A person's mention shows as a name in the plain text only, so the occurrences no longer line up.
    assert restore_link_urls(
        "@Docs Team see Docs", "<users/77> see <https://docs.example/a|Docs>",
    ) == "@Docs Team see Docs\n[Docs](https://docs.example/a)"
    # Overlapping matches count, and two links never end up inside each other.
    assert restore_link_urls(
        "See Python 3.3.3", "See <https://a.example|Python 3>.<https://b.example|3.3>",
    ) == "See [Python 3](https://a.example).[3.3](https://b.example)"
    # A label the plain text lost still leaves its URL; bare links and plain messages are untouched.
    assert restore_link_urls("hi", "hi <https://x.example/a|there>") == "hi\n[there](https://x.example/a)"
    assert restore_link_urls("https://x.example", "<https://x.example|https://x.example>") == "https://x.example"
    assert restore_link_urls("plain", None) == "plain"
