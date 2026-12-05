"""Photo-turn rows stored as their flattened MODEL input show only the words + ``@image:`` refs.

Before the backfill fix in ``agent.turn_context._append_multimodal_context``, a native-vision photo turn
(Desktop, voice-live) could persist what was sent to the model instead of what the user sent: the
voice-live note in front, the ``[Image attached at: …]`` routing hint with one ``[screenshot]`` per image
part, then a ``[System note: …]`` gateway note and the recalled ``<memory-context>`` block (often tens of
KB). Desktop and every client that reloads history showed that wall of text as the user's message. Both
display reads (``session.resume``'s ``_history_to_messages`` and ``GET /api/sessions/{id}/messages``) now
show the words; the stored row is never rewritten, and rows without any of those markers come back
byte-identical.
"""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.memory_context import build_memory_context_block
from tools.tts_streaming import SPEECH_INTERRUPTED_NOTE
from tools.voice_live import VOICE_LIVE_TURN_NOTE, voice_live_turn_note
from tui_gateway import server
from tui_gateway.session_history import _model_input_user_display_text

MEMORY = build_memory_context_block(
    "## User profile\n- Name: Test User\n- Prefers short answers\n" + "- an old recalled fact\n" * 400)
FIRST_MESSAGE_NOTE = (
    "[System note: This is the user's very first message ever. If this message is itself a real request or "
    "task, DO THE TASK FIRST, then introduce yourself in one closing sentence.]")
SKILLS_NOTE = (
    "[System: The skills available in this conversation changed after its system prompt was built.\n"
    "Now available (load with skill_view(name) when relevant, like the skills listed in the system prompt):\n"
    "    - example-skill: Use when testing. Does nothing.]")
IMG = "/home/user/.hermes/images/upload_s_hgj5me.png"
IMG2 = "/home/user/.hermes/images/upload 2.png"
SPOKEN = "user: look at this\nhermes: okay, show me"

# (stored content, what a transcript shows)
LEGACY_ROWS = {
    "desktop_photo": (
        f"I only see this\n\n[Image attached at: {IMG}]\n[screenshot]\n{MEMORY}",
        f"I only see this\n\n@image:{IMG}"),
    "desktop_first_message": (
        f"what is wrong with this screen?\n\n[Image attached at: {IMG}]\n[screenshot]\n{FIRST_MESSAGE_NOTE}\n{MEMORY}",
        f"what is wrong with this screen?\n\n@image:{IMG}"),
    "photo_only": (
        f"[Image attached at: {IMG}]\n[screenshot]\n{MEMORY}",
        f"@image:{IMG}"),
    "skills_note": (
        f"it still works but yeah\n\n[Image attached at: {IMG}]\n[screenshot]\n{SKILLS_NOTE}",
        f"it still works but yeah\n\n@image:{IMG}"),
    "voice_live_photo": (
        f"{VOICE_LIVE_TURN_NOTE}\nWhat do you see in this photo\n\n[Image attached at: {IMG}]\n[screenshot]\n{MEMORY}",
        f"What do you see in this photo\n\n@image:{IMG}"),
    "voice_live_barge_in_with_transcript": (
        f"{SPEECH_INTERRUPTED_NOTE}\n\n{voice_live_turn_note(SPOKEN)}\n"
        f"and this one too\n\n[Image attached at: {IMG}]\n[Image attached at: {IMG2}]\n[screenshot]\n[screenshot]\n{MEMORY}",
        f"and this one too\n\n@image:{IMG}\n@image:`{IMG2}`"),
    "voice_live_memory_after_refs": (
        f"{VOICE_LIVE_TURN_NOTE}\n\nwhat about now\n@image:{IMG}\n[screenshot]\n{MEMORY}",
        f"what about now\n\n@image:{IMG}"),
    "memory_block_only": (
        f"plain words\n{MEMORY}",
        "plain words"),
}

# Rows that carry none of the markers (or only lookalikes): byte-identical everywhere.
NORMAL_ROWS = [
    "hello there",
    "  spaced words, kept exactly as typed  \n\n\n",
    "den hier?\n@image:/home/user/.hermes/images/upload_t0qcbt98.jpg\n[screenshot]",
    "Which one is the best?\n@image:/a/1.png\n@image:/a/2.png\n[screenshot]\n[screenshot]",
    "I typed <memory-context>inline tags</memory-context> mid-sentence",
    f"see the log line [Image attached at: {IMG}] in my paste",
    "quoting: [Note: this message is a delegation from a live spoken conversation.] is what Hermes adds",
    "[screenshot]",
    "an unclosed\n<memory-context>\nblock stays",
]
# A parts-list row (never flattened by the store): the list projection owns it, this sanitizer never runs.
PARTS_ROW = [{"type": "text", "text": f"Caption\n\n[Image attached at: {IMG}]"},
             {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGVsbG8="}},
             {"type": "text", "text": MEMORY}]


@pytest.mark.parametrize("name", sorted(LEGACY_ROWS))
def test_model_input_row_projects_to_words_and_refs(name):
    stored, shown = LEGACY_ROWS[name]
    assert _model_input_user_display_text(stored) == shown
    for leftover in ("<memory-context>", "[Note:", "[Image attached", "[screenshot]", "[System", "[Recent spoken"):
        assert leftover not in shown


@pytest.mark.parametrize("stored", NORMAL_ROWS)
def test_row_without_markers_is_not_projected(stored):
    assert _model_input_user_display_text(stored) is None
    assert server._history_to_messages([{"role": "user", "content": stored}]) == (
        [{"role": "user", "text": stored}] if stored.strip() else [])


def test_non_string_and_non_user_rows_are_left_alone():
    assert _model_input_user_display_text(None) is None
    assert _model_input_user_display_text([{"type": "text", "text": f"x\n{MEMORY}"}]) is None
    stored = LEGACY_ROWS["desktop_photo"][0]
    assert server._history_to_messages([{"role": "assistant", "content": stored}]) == [
        {"role": "assistant", "text": stored}]


def test_session_resume_projection_shows_words_and_keeps_stored_row():
    """``_history_to_messages`` (session.resume, session.history) shows the words; history is not mutated."""
    stored, shown = LEGACY_ROWS["voice_live_photo"]
    history = [{"role": "user", "content": stored, "timestamp": 1.0, "_row_id": 7},
               {"role": "assistant", "content": "A cat on a sofa."},
               {"role": "user", "content": "thanks"}]
    assert server._history_to_messages(history) == [
        {"role": "user", "text": shown, "timestamp": 1.0, "row_id": 7},
        {"role": "assistant", "text": "A cat on a sofa."},
        {"role": "user", "text": "thanks"}]
    assert history[0]["content"] == stored


def test_session_resume_projection_of_loader_sanitized_row():
    """The store's replay already drops the memory block (sanitize_context); the note and hints went through."""
    stored, shown = LEGACY_ROWS["voice_live_photo"]
    loaded = stored.replace(MEMORY, "").strip()
    assert "<memory-context>" not in loaded
    assert server._history_to_messages([{"role": "user", "content": loaded}]) == [{"role": "user", "text": shown}]


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real ``/api/sessions`` router on a temp HERMES_HOME store holding legacy + normal rows."""
    from persistence.conversation.messages import NewMessage
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))

    rows = []
    for name in sorted(LEGACY_ROWS):
        rows += [{"role": "user", "content": LEGACY_ROWS[name][0]}, {"role": "assistant", "content": f"re {name}"}]
    for stored in NORMAL_ROWS:
        rows += [{"role": "user", "content": stored}, {"role": "assistant", "content": "ok"}]
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "photo-chat", "desktop")
        store.messages.append_batch("photo-chat", [NewMessage.from_live(message) for message in rows])
        seed_session(store, "parts-chat", "desktop")
        store.messages.append_batch("parts-chat", [NewMessage.from_live(message) for message in (
            {"role": "user", "content": PARTS_ROW}, {"role": "assistant", "content": "ok"})])

    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)
    with TestClient(app) as test_client:
        yield test_client


def _user_rows(client, query=""):
    response = client.get(f"/api/sessions/photo-chat/messages?limit=100&order=oldest{query}")
    assert response.status_code == 200
    return [m for m in response.json()["messages"] if m["role"] == "user"]


@pytest.mark.parametrize("query", ["", "&inline_images=false", "&include_compacted=true"])
def test_messages_endpoint_returns_only_the_words(client, query):
    users = _user_rows(client, query)
    legacy, normal = users[:len(LEGACY_ROWS)], users[len(LEGACY_ROWS):]
    assert [m["display_content"] for m in legacy] == [LEGACY_ROWS[name][1] for name in sorted(LEGACY_ROWS)]
    # Display only: the stored content is still served as is.
    assert [m["content"] for m in legacy] == [LEGACY_ROWS[name][0] for name in sorted(LEGACY_ROWS)]
    assert [m["content"] for m in normal] == NORMAL_ROWS
    assert all("display_content" not in m for m in normal)


def test_messages_endpoint_keeps_an_existing_display_content(client, monkeypatch):
    """A row another projection already rewrote (veto placeholder, steer) keeps that text."""
    from session_rules import turns

    monkeypatch.setattr(turns, "withheld_prompt_text",
                        lambda message: "typed words" if "I only see this" in str(message.get("content")) else None)
    rows = {m["content"]: m for m in _user_rows(client)}
    assert rows[LEGACY_ROWS["desktop_photo"][0]]["display_content"] == "typed words"


@pytest.mark.parametrize("query", ["", "&inline_images=false"])
def test_messages_endpoint_leaves_parts_list_rows_to_their_own_projection(client, query):
    """``inline_images=false`` flattens a parts list to text first; the sanitizer still reads the stored list."""
    response = client.get(f"/api/sessions/parts-chat/messages?limit=10&order=oldest{query}")
    user = next(m for m in response.json()["messages"] if m["role"] == "user")
    assert "display_content" not in user
