"""Google Chat text states the dialect it is written in, and converting to that dialect keeps code and indentation."""

import pytest

from tests.gateway import test_google_chat

GoogleChatAdapter, adapter = test_google_chat.GoogleChatAdapter, test_google_chat.adapter  # the shared fixture


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["send", "edit"])
async def test_text_declares_the_chat_dialect_it_is_written_in(adapter, op):
    """An app created with the console's Markdown default would show an undeclared ``*bold*`` as italic."""
    messages = adapter._chat_api.spaces.return_value.messages.return_value
    if op == "send":
        await adapter.send("spaces/S", "**bold**")
        body = messages.create.call_args.kwargs["body"]
    else:
        await adapter.edit_message("spaces/S", "spaces/S/messages/M", "**bold**")
        assert messages.patch.call_args.kwargs["updateMask"] == "text"
        body = messages.patch.call_args.kwargs["body"]
    assert body == {"text": "*bold*", "markupSyntax": "MARKUP_SYNTAX_CHAT"}


@pytest.mark.parametrize("markdown, chat", [
    ("**Use `--dry-run`**", "*Use `--dry-run`*"), ("## Run `hermes update`", "*Run `hermes update`*"),
    ("[`x`](http://b)", "<http://b|`x`>"), ("- a\n    - b", "- a\n    - b"),
    ("2**8 + 3**2", "2**8 + 3**2"), ("a ** 2 + b ** 2", "a ** 2 + b ** 2"),
    ("(x + 1)**2 + a[0]**2", "(x + 1)**2 + a[0]**2"), ("f(**a, **b)", "f(**a, **b)"), ("ls src/**/*.py tests/**/*.py", "ls src/**/*.py tests/**/*.py"),
    ("2**8 is **big**, 这是**重点**内容, **PR**s", "2**8 is *big*, 这是*重点*内容, *PR*s")])
def test_format_message_keeps_nested_code_indentation_and_literal_stars(markdown, chat):
    assert GoogleChatAdapter.format_message(markdown) == chat
