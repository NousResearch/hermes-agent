"""Tests for the document context note prepended to user turns with attachments.

A user who attaches a PDF / DOCX in chat used to see the agent treat it as
"unreadable" because the context note told the model to "Ask the user what
they'd like you to do with it" — steering it away from extracting the text it
is perfectly capable of reading. These tests pin the contract:

- text documents: note confirms the (adapter-)inlined content + records path.
- binary documents (PDF/DOCX/…): note tells the agent to extract the text
  itself and never tells it to punt back to the user.
"""

import importlib

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource

gateway_run = importlib.import_module("gateway.run")
_build_document_context_note = gateway_run._build_document_context_note


class TestTextDocumentNote:

    def test_non_inlined_text_note_tells_agent_to_read_cached_path(self):
        note = _build_document_context_note(
            "notes.txt",
            "/cache/doc_notes.txt",
            "text/plain",
            content_inlined=False,
        )
        assert "included below" not in note
        assert "/cache/doc_notes.txt" in note
        assert "read" in note.lower()

    @pytest.mark.asyncio
    async def test_event_contract_marks_non_inlined_text_and_preserves_path(self):
        runner = object.__new__(GatewayRunner)
        runner.config = GatewayConfig(
            platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")}
        )
        runner.adapters = {}
        runner._session_model_overrides = {}
        source = SessionSource(
            platform=Platform.TELEGRAM,
            chat_id="text-document",
            chat_type="dm",
            user_id="42",
            user_name="Tester",
        )
        event = MessageEvent(
            text="summarize this",
            message_type=MessageType.DOCUMENT,
            source=source,
            media_urls=["/cache/notes.txt"],
            media_types=["text/plain"],
            media_text_inlined=[False],
        )

        prepared = await runner._prepare_inbound_message_text(
            event=event,
            source=source,
            history=[],
        )

        assert prepared is not None
        assert "/cache/notes.txt" in prepared
        assert "included below" not in prepared
        assert "read the cached file" in prepared.lower()


class TestBinaryDocumentNote:
    def test_inlined_binary_mime_note_says_content_is_included(self):
        note = _build_document_context_note("scripts.zip", "/cache/doc_scripts.zip", "application/zip", content_inlined=True)
        assert "included below" in note
        assert "/cache/doc_scripts.zip" in note
        assert "extract" not in note.lower()

    @pytest.mark.parametrize(
        "mtype",
        [
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/octet-stream",
        ],
    )
    def test_binary_note_guides_extraction(self, mtype):
        note = _build_document_context_note("contract.pdf", "/cache/doc_contract.pdf", mtype, content_inlined=False)
        # Records the path so the agent can open it.
        assert "/cache/doc_contract.pdf" in note
        # Tells the agent to read it by extracting the text...
        assert "extract" in note.lower()
        # ...and does NOT steer it into punting back to the user (the bug).
        assert "ask the user" not in note.lower()



@pytest.mark.asyncio
async def test_unflagged_text_document_is_not_claimed_inlined():
    """An adapter that never sets ``media_text_inlined`` (LINE, Signal, ...) did not inject the text."""
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform("line"): PlatformConfig(enabled=True, token="fake")})
    runner.adapters = {}
    runner._session_model_overrides = {}
    source = SessionSource(platform=Platform("line"), chat_id="u1", chat_type="dm", user_id="u1", user_name="u1")
    event = MessageEvent(text="[file]", message_type=MessageType.DOCUMENT, source=source,
                         media_urls=["/cache/doc_items.csv"], media_types=["text/csv"])

    prepared = await runner._prepare_inbound_message_text(event=event, source=source, history=[])

    assert "included below" not in prepared
    assert "/cache/doc_items.csv" in prepared
    assert "read the cached file" in prepared.lower()
