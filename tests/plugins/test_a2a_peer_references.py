"""A remote A2A peer's ``@`` references stay literal: the gateway reads no host file for them.

The peer's message reaches the gateway as the event text the adapter frames (``wrap_inbound``),
and the inbound prepare step expands references in the event text."""
import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from plugins.platforms.a2a import security
from tests.gateway.test_context_ref_expansion_runtime import _make_runner, _patch_runtime_resolution


@pytest.mark.asyncio
async def test_peer_file_and_folder_references_attach_nothing(tmp_path, monkeypatch):
    (tmp_path / "notes.txt").write_text("host-notes-content\n")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    _patch_runtime_resolution(monkeypatch)
    source = SessionSource(platform=Platform("a2a"), chat_id="ctx-1", chat_name="a2a:peer1",
                           chat_type="dm", user_id="peer1", user_name="peer1")
    event = MessageEvent(text=security.wrap_inbound("peer1", "Summarise @file:notes.txt and @folder:."),
                         source=source)

    text = await _make_runner()._prepare_inbound_message_text(event=event, source=source, history=[])

    assert "host-notes-content" not in text
    assert "Attached Context" not in text
    assert "Summarise" in text and "notes.txt" in text
