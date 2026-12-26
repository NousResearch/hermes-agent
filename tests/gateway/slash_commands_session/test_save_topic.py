import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.slash_commands_session import GatewaySessionCommandsMixin


@pytest.mark.parametrize("thread", ["topic", None])
def test_save_document_preserves_topic(monkeypatch, thread):
    monkeypatch.setattr("hermes_cli.session_export.load_save_snapshot", Mock(return_value={"id": "s"}))
    monkeypatch.setattr("hermes_cli.session_export.render_session_for_save", Mock(return_value="text"))
    source = SimpleNamespace(chat_id="chat", thread_id=thread, profile="secondary")
    event = SimpleNamespace(source=source, get_command_args=lambda: "md session.md")
    adapter = SimpleNamespace(send_document=AsyncMock())
    runner = Mock(persistence=object())
    runner.async_session_store.get_or_create_session = AsyncMock(return_value=SimpleNamespace(session_id="s"))
    runner._delivery_adapter_for.return_value = adapter
    runner._reply_metadata.return_value = {"thread_id": thread}

    asyncio.run(GatewaySessionCommandsMixin._handle_save_command(runner, event))
    runner._delivery_adapter_for.assert_called_once_with(source)
    adapter.send_document.assert_awaited_once()
    kwargs = adapter.send_document.await_args.kwargs
    assert (kwargs["chat_id"], kwargs["file_name"]) == ("chat", "session.md")
    assert kwargs.get("metadata") == ({"thread_id": thread} if thread else None)
