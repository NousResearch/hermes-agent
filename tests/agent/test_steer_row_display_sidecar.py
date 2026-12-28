"""A stored mid-turn steer shows the user's own words, even when its ``content`` holds the turn's prompt.

Rows written while the current-turn anchor sat on a steer (#132165) carry the opening prompt in ``content``
and the steer marker only in the ``api_content`` sidecar. The Desktop projection and the TUI history read the
steer text from the sidecar then, so those rows read right without a migration.
"""

import json
import shutil
import tempfile
from pathlib import Path

import pytest

from agent.prompt_builder import format_steer_marker
from hermes_cli.web_routers.sessions import _project_for_display
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session

PROMPT = "Continue the work on the two open epics from the kanban boards"
STEER = "reassign all the cards on the first board to the second agent"


@pytest.fixture()
def db():
    tmp = tempfile.mkdtemp(prefix="steer_sidecar_")
    store = open_persistence(profile_scope(home=Path(tmp)))
    try:
        yield store
    finally:
        store.close()
        shutil.rmtree(tmp, ignore_errors=True)


def _seed_overwritten_steer(db, session_id):
    seed_session(db, session_id, "desktop", model="test-model")
    seed_messages(
        db, session_id,
        {"role": "user", "content": PROMPT},
        {"role": "assistant", "content": "on it"},
        {"role": "user", "content": PROMPT, "display_kind": "steer",
         "api_content": format_steer_marker(STEER).lstrip()},
    )


def test_desktop_projection_shows_the_steer_text_from_the_sidecar(db):
    _seed_overwritten_steer(db, "stored")

    projected = _project_for_display(transcript_rows(db, "stored"))

    assert projected[2]["display_content"] == STEER


def test_tui_history_shows_the_steer_text_from_the_sidecar(db):
    from tui_gateway import server  # session_history's bodies are bound onto server's globals

    _seed_overwritten_steer(db, "stored-tui")

    shown = json.dumps(server._history_to_messages(conversation(db, "stored-tui")))

    assert STEER in shown
    assert shown.count(PROMPT) == 1


def test_a_steer_row_with_its_marker_in_content_is_unchanged(db):
    seed_session(db, "intact", "desktop", model="test-model")
    seed_messages(
        db, "intact",
        {"role": "user", "content": PROMPT},
        {"role": "user", "content": format_steer_marker(STEER).lstrip(), "display_kind": "steer"},
    )

    assert _project_for_display(transcript_rows(db, "intact"))[1]["display_content"] == STEER


STILL_WORKING = "are we still working?"
ANYONE_THERE = "hello, anyone there?"
_ACTIVE_READS = ("desktop /messages active", "session.history")
_DISPLAY_READS = ("desktop /messages include_compacted", "session.resume display", "cli --resume recap")


def _overwritten_steer(prompt, timestamp, steer):
    """A steer row the turn's persist override wrote over: the prompt and its time, the marker kept as sidecar."""
    return {"role": "user", "content": prompt, "timestamp": timestamp, "display_kind": "steer",
            "api_content": format_steer_marker(steer).lstrip()}


def _typed_rows(db, session_id, *words):
    """Each user-visible read's typed rows: the ones showing the request (also inside a frame) or a steer. No read
    shows the model-facing steer marker."""
    from agent.prompt_builder import STEER_MARKER_OPEN
    from tests.agent.test_compaction_inflight_restatement_display import _surface_texts

    surfaces = _surface_texts(db, session_id)
    assert not [(name, text) for name, texts in surfaces.items() for text in texts if STEER_MARKER_OPEN[:25] in text]
    return {name: [text for text in texts if words[0][:40] in text or text in words[1:]]
            for name, texts in surfaces.items()}


def test_steers_a_mid_turn_compaction_overwrote_each_show_once_on_every_read(db, monkeypatch):
    """A compaction moved the request into its summary mid-turn; two steers typed after it were then written
    with the request's text and time, their markers kept only in the sidecar. The three rows share role,
    content and timestamp, so the display fold took them for copies of one message and showed one of them."""
    from agent.compaction.conversation_compression import _ensure_compressed_has_user_turn
    from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
    from tests.agent.test_in_place_preflight_rewind import _aux_llm
    from tests.agent.test_split_turn_compaction import (
        _ACTIVE_REQUEST, _make_compressor, _oversized_active_turn, _tool_group)

    seed_session(db, "sid", "cli")
    seed_messages(db, "sid", *_oversized_active_turn())
    original = conversation(db, "sid")
    monkeypatch.setattr("agent.compaction.context_compressor.call_llm", _aux_llm)
    compacted = _make_compressor().compress(original, current_tokens=90_000, force=True)
    _ensure_compressed_has_user_turn(original, compacted)
    db.messages.compact("sid", [NewMessage.from_live(m) for m in compacted])
    request = next(row for row in transcript_rows(db, "sid", TranscriptRead(view=TranscriptView.ALL))
                   if row["role"] == "user" and row["content"] == _ACTIVE_REQUEST)
    assert (bool(request["active"]), bool(request["compacted"])) == (False, True)  # archived by the compaction
    seed_messages(db, "sid", *_tool_group(10), _overwritten_steer(_ACTIVE_REQUEST, request["timestamp"], STILL_WORKING),
                  *_tool_group(11), _overwritten_steer(_ACTIVE_REQUEST, request["timestamp"], ANYONE_THERE),
                  {"role": "assistant", "content": "DONE"})

    shown = _typed_rows(db, "sid", _ACTIVE_REQUEST, STILL_WORKING, ANYONE_THERE)

    # The timeline never loads the sidecar payload: a steer row holding the request is no entry there.
    assert shown == {**{name: [_ACTIVE_REQUEST, STILL_WORKING, ANYONE_THERE] for name in (*_ACTIVE_READS, *_DISPLAY_READS)},
                     "timeline": [_ACTIVE_REQUEST]}


@pytest.mark.parametrize("overwritten", [False, True], ids=["marker-in-content", "marker-in-sidecar"])
def test_compaction_generations_of_a_steer_show_it_once(db, overwritten):
    """Each compaction copies the steer row into its tail (same content, sidecar and timestamp): one message."""
    from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView

    seed_session(db, "gens", "desktop", model="test-model")
    steer_row = (_overwritten_steer(PROMPT, 1_700_000_000.0, STEER) if overwritten else
                 {"role": "user", "content": format_steer_marker(STEER).lstrip(), "display_kind": "steer",
                  "timestamp": 1_700_000_002.0})
    seed_messages(db, "gens", {"role": "user", "content": PROMPT, "timestamp": 1_700_000_000.0},
                  {"role": "assistant", "content": "on it", "timestamp": 1_700_000_001.0}, steer_row)
    steer = conversation(db, "gens")[-1]
    for _ in range(2):
        db.messages.compact("gens", [NewMessage.from_live(dict(steer))])

    physical = transcript_rows(db, "gens", TranscriptRead(view=TranscriptView.ALL))
    assert len([row for row in physical if row["display_kind"] == "steer"]) == 3
    assert _typed_rows(db, "gens", PROMPT, STEER) == {
        **{name: [STEER] for name in _ACTIVE_READS}, **{name: [PROMPT, STEER] for name in _DISPLAY_READS},
        "timeline": [PROMPT] if overwritten else [PROMPT, STEER]}
