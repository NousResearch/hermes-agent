"""A photo turn's stored user row is the user's words plus ``@image:`` refs, never the model input.

``prompt.submit`` writes the user's row at send time (#111868) and the turn adopts it, so a native-vision
turn's row already exists (``_row_id``) when the prologue appends the turn's injected context (recalled
memory, gateway/voice notes) to the parts. The backfill of that row (``agent.turn_context.
_append_multimodal_context``) wrote the flattened live parts -- the voice-live note, ``[Image attached at:
...]`` and the whole ``<memory-context>`` block -- over the ``@image:`` form the turn's persist override
asked for, so every client that reloads history showed the model input as the user's message. Photo-less
turns were fine: their string content takes the ``api_content`` sidecar and keeps a clean ``content``.
"""

from __future__ import annotations

import base64
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.fixtures.storage_read import transcript_rows
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import wait_until
from tui_gateway import server

# 1x1 PNG: real bytes, so native image routing reads and encodes them.
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000a49444154789c6360000002000100ffff03000006000557bfab"
    "d40000000049454e44ae426082"
)
RECALL = "The user prefers short answers and owns a OnePlus phone."
WORDS = "what is wrong with this screen?"
VOICE_NOTE = "[Note: this message is a delegation from a live spoken conversation."
MODEL_ONLY_MARKERS = ("<memory-context>", VOICE_NOTE, "[Image attached at:", RECALL)


class _Completions:
    def __init__(self):
        self.requests: list[dict] = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        message = SimpleNamespace(content="It looks fine.", reasoning=None, tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None)


@pytest.fixture
def photo_chat(monkeypatch, tmp_path):
    """A Desktop chat whose turn runs a real AIAgent on a real store: native-vision route, memory recall on.
    Only the provider client and the memory provider are fakes."""
    from run_agent import AIAgent

    db = storage_handle(tmp_path)
    monkeypatch.setattr(server, "_get_db", lambda: db)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda _sid: None)
    monkeypatch.setattr(server, "_start_agent_build", lambda *_a: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda *_a, **_kw: None)
    monkeypatch.setattr(server, "_register_session_cwd", lambda _session: None)
    monkeypatch.setattr(server, "_emit", lambda *_a, **_kw: None)
    monkeypatch.setattr("agent.image_routing.decide_image_input_mode", lambda *_a, **_kw: "native")
    completions = _Completions()
    monkeypatch.setattr(
        "agent.process_bootstrap.OpenAI",
        lambda **_kw: SimpleNamespace(chat=SimpleNamespace(completions=completions)))

    created = server.handle_request(
        {"id": "c", "method": "session.create", "params": {"cols": 96, "source": "desktop"}})["result"]
    sid, key = created["session_id"], created["stored_session_id"]
    session = server._sessions[sid]
    agent = AIAgent(
        model="test/vision-model", api_key="fixture-only", base_url="http://127.0.0.1:9/v1",
        platform="desktop", quiet_mode=True, persistence=db, session_id=key,
        skip_context_files=True, skip_memory=True, enabled_toolsets=[], max_iterations=2)
    agent._disable_streaming = True
    agent._model_supports_vision = lambda: True  # the photo reaches the wire as an image part
    memory = MagicMock()
    memory.prefetch_all.return_value = RECALL
    memory.describe_recall.return_value = ""
    agent._memory_manager = memory
    session["agent"] = agent
    session["agent_error"] = None
    session["agent_ready"].set()
    try:
        yield SimpleNamespace(sid=sid, key=key, session=session, db=db, completions=completions)
    finally:
        server._sessions.pop(sid, None)


def _submit(chat, params: dict) -> None:
    reply = server.handle_request({"id": "p", "method": "prompt.submit", "params": {
        "session_id": chat.sid, "text": WORDS, **params}})
    assert "result" in reply, reply
    wait_until(lambda: chat.completions.requests and not chat.session.get("running"), timeout=60,
               what="the turn to finish")


def _stored_user_rows(chat) -> list[str]:
    return [row["content"] for row in transcript_rows(chat.db, chat.key) if row["role"] == "user"]


@pytest.mark.parametrize("params", [
    pytest.param({}, id="typed"),
    pytest.param({"voice_turn": True, "surface": "voice-live"}, id="voice-live"),
])
def test_photo_turn_stores_only_the_words_and_image_ref(photo_chat, params):
    from agent.context_references import format_reference_value

    attached = server.handle_request({"id": "a", "method": "image.attach_bytes", "params": {
        "session_id": photo_chat.sid, "content_base64": base64.b64encode(PNG_BYTES).decode(),
        "filename": "screen.png"}})
    path = attached["result"]["path"]
    _submit(photo_chat, params)

    # The model still gets everything: the photo, the recalled memory, the image hint and the voice note.
    parts = photo_chat.completions.requests[0]["messages"][-1]["content"]
    assert isinstance(parts, list), parts
    wire = "\n".join(p["text"] for p in parts if p.get("type") == "text")
    assert any(p.get("type") == "image_url" for p in parts)
    assert "<memory-context>" in wire and RECALL in wire and "[Image attached at:" in wire
    assert (VOICE_NOTE in wire) == (params.get("surface") == "voice-live")

    # The transcript keeps what the user sent. The trailing ``[screenshot]`` line is the store's text
    # projection of the image part the persist override keeps (the live session keeps the pixels).
    [row] = _stored_user_rows(photo_chat)
    assert re.sub(r"(?:\n\[screenshot\])+\Z", "", row) == f"{WORDS}\n@image:{format_reference_value(path)}", row[:400]
    for marker in MODEL_ONLY_MARKERS:
        assert marker not in row, f"{marker!r} leaked into the stored user row"


def test_photo_less_voice_turn_still_stores_only_the_words(photo_chat):
    """Control: the string path keeps a clean ``content`` (the injections ride the ``api_content`` sidecar)."""
    _submit(photo_chat, {"voice_turn": True, "surface": "voice-live"})

    assert _stored_user_rows(photo_chat) == [WORDS]
