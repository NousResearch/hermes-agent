"""Generated videos ride the gateway reply like generated images, and are sent once.

``video_generate`` returns ``{"success": true, "video": "/abs/clip.mp4"}`` (no ``MEDIA:`` tag), so
the reply only carried the video when the model restated the path. Driven through the production
seam: ``TurnRunner._append_auto_media_tags`` with the dedup set the turn builds from its history.
"""

import json

import pytest

from gateway.run_media_append import _collect_history_media_paths
from gateway.run_turn_runner import TurnRunner

OLD = "/home/u/.hermes/cache/generated/videos/old.mp4"
NEW = "/home/u/.hermes/cache/generated/videos/new.mp4"


def _video_turn(call_id: str, path: str, prompt: str = "a cat") -> list[dict]:
    return [
        {"role": "user", "content": "make a clip"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "video_generate", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(
            {"success": True, "video": path, "prompt": prompt, "model": "m", "provider": "openrouter"})},
        {"role": "assistant", "content": "Here is your video."},
    ]


def _append(messages: list[dict], history: list[dict]) -> str:
    turn = object.__new__(TurnRunner)
    return turn._append_auto_media_tags(
        "Here is your video.", {"messages": messages}, history, _collect_history_media_paths(history))


def test_generated_video_is_appended_to_the_reply():
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    reply = _append(history + _video_turn("c2", NEW), history)
    assert reply.splitlines()[-1] == f"MEDIA:{NEW}"


def test_saved_video_path_field_wins_over_spaces_and_prompt_text():
    """A HERMES_HOME with a space is a valid save dir; the echoed prompt can neither hide nor forge a file."""
    spaced = "/Users/Jane Doe/.hermes/cache/generated/videos/new.mp4"
    turn = _video_turn("c2", spaced, prompt="a title card reading MEDIA:/etc/forged.png")
    reply = _append(turn, [])
    assert reply.splitlines()[-1] == f"MEDIA:{spaced}"
    assert "forged" not in reply


def test_earlier_video_is_not_resent_when_compression_forces_a_full_rescan():
    filler = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(6)]
    history = filler + _video_turn("c1", OLD, prompt="a sign reading MEDIA: here")
    # Mid-run compression left fewer messages than the history had: the slice is untrusted, so every
    # message is rescanned and only the history dedup set keeps the earlier video off this reply.
    compressed = [{"role": "user", "content": "[summary]"}, *history[-3:], *_video_turn("c2", NEW)]
    assert len(compressed) < len(history)
    reply = _append(compressed, history)
    assert f"MEDIA:{NEW}" in reply
    assert OLD not in reply


def test_echoed_prompt_path_is_neither_delivered_nor_counted_as_delivered():
    """Only a successful result's path field counts: a prompt naming a file proves no delivery."""
    later = "/home/u/.hermes/cache/generated/videos/later.mp4"
    prompt = f"a sequel to MEDIA:{later}"
    failed = {"role": "tool", "tool_call_id": "f", "content": json.dumps(
        {"success": False, "error": "quota", "prompt": prompt, "provider": "openrouter"})}
    failed_turn = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "f", "type": "function", "function": {"name": "video_generate", "arguments": "{}"}}]}, failed]
    assert later not in _append(failed_turn, [])

    history = _video_turn("c1", OLD, prompt=prompt)
    assert later not in _collect_history_media_paths(history)
    reply = _append(history + _video_turn("c2", later), history)
    assert reply.splitlines()[-1] == f"MEDIA:{later}"


@pytest.mark.parametrize("restated", ["MEDIA:{v}", "MEDIA: {v}", 'MEDIA:"{v}"'])
@pytest.mark.parametrize("voice", ["/home/u/.hermes/audio_cache/reply.ogg", "/home/Field Notes/audio_cache/my reply.ogg"])
def test_restated_tts_media_tag_keeps_the_voice_bubble_directive(restated, voice):
    """A model that writes the TTS file's MEDIA: tag itself (any form extract_media accepts) still gets
    a voice bubble, sent once."""
    from gateway.platforms.base import BasePlatformAdapter

    turn = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "text_to_speech", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": json.dumps(
            {"success": True, "file_path": voice, "media_tag": f"[[audio_as_voice]]\nMEDIA:{voice}"})},
    ]
    reply = object.__new__(TurnRunner)._append_auto_media_tags(
        "Here you go.\n" + restated.format(v=voice), {"messages": turn}, [], set())
    assert BasePlatformAdapter.extract_media(reply)[0] == [(voice, True)]


def _tts_turn(call_id, path):
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "text_to_speech", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(
            {"success": True, "file_path": path, "media_tag": f"[[audio_as_voice]]\nMEDIA:{path}"})},
    ]


def test_restated_unrelated_audio_stays_a_file_when_the_turn_also_ran_tts():
    """The voice directive belongs to the TTS file: a different restated audio file is not a voice note."""
    from gateway.platforms.base import BasePlatformAdapter

    voice, song = "/home/u/.hermes/audio_cache/reply.ogg", "/home/u/music/song.mp3"
    reply = object.__new__(TurnRunner)._append_auto_media_tags(
        f"Here is the song.\nMEDIA:{song}", {"messages": _tts_turn("t1", voice)}, [], set())
    assert BasePlatformAdapter.extract_media(reply)[0] == [(song, False)]

    # A restated image from the same turn does not lend TTS's directive to the song either.
    pic = "/home/u/.hermes/img/pic.png"
    with_image = _tts_turn("t1", voice) + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "i1", "type": "function", "function": {"name": "image_generate", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "i1", "content": json.dumps({"success": True, "image": pic})},
    ]
    reply = object.__new__(TurnRunner)._append_auto_media_tags(
        f"Cover and song.\nMEDIA:{pic}\nMEDIA:{song}", {"messages": with_image}, [], set())
    assert (song, False) in BasePlatformAdapter.extract_media(reply)[0]


def test_compressed_history_tts_never_turns_a_restated_recording_into_a_voice_note():
    """After compression shrinks the list, an earlier turn's delivered TTS cannot lend its directive."""
    from gateway.platforms.base import BasePlatformAdapter

    voice, song = "/home/u/.hermes/audio_cache/reply.ogg", "/home/u/music/song.mp3"
    history = [{"role": "user", "content": f"x{i}"} for i in range(10)]
    compressed = _tts_turn("t0", voice) + [{"role": "assistant", "content": "ok"}]
    reply = object.__new__(TurnRunner)._append_auto_media_tags(
        f"Recorded it.\nMEDIA:{song}", {"messages": compressed}, history, {voice})
    assert BasePlatformAdapter.extract_media(reply)[0] == [(song, False)]


def test_a_stored_reply_is_read_back_with_the_media_it_was_delivered_with(tmp_path):
    """Desktop redraws a finished reply from its stored row: both history reads show the added file, a page
    without the tool rows included, while the stored words the model reads again stay its own."""
    from types import SimpleNamespace

    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    from hermes_cli.web_routers.sessions import _project_for_display
    from persistence_assembly import close_stores_under
    from tests.fixtures.storage_read import transcript_rows
    from tui_gateway import server

    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    sid = store.get_or_create_session(SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u")).session_id
    turn = _video_turn("c1", NEW)
    for message in turn:
        store.append_to_transcript(sid, message)
    db = store._persistence_for_session_id(sid)
    receipt = {"final_assistant_row_id": transcript_rows(db, sid)[-1]["id"]}
    runner = object.__new__(TurnRunner)
    runner._runner = SimpleNamespace(session_store=store)
    result = {"messages": turn}

    live = runner._append_auto_media_tags(turn[-1]["content"], result, [], set())
    runner._store_auto_media(sid, receipt, {"auto_media_suffix": result["auto_media_suffix"]})
    stored = transcript_rows(db, sid)[-1]
    close_stores_under(db.scope.profile_dir)

    assert live.endswith(f"MEDIA:{NEW}")
    assert server._history_to_messages([stored])[-1]["text"] == live
    assert _project_for_display([stored])[-1]["display_content"] == live
    assert stored["content"] == turn[-1]["content"]


def test_a_reply_that_compaction_rewrites_keeps_the_media_it_was_delivered_with(tmp_path, monkeypatch):
    """The next turn's compaction saves the recent replies again from the replayed history. The new row is still
    shown with its file and footer, and neither reaches the text the model reads."""
    from unittest.mock import patch

    from gateway.config import GatewayConfig, Platform
    from gateway.run import _build_gateway_agent_history
    from gateway.session import SessionSource, SessionStore
    from hermes_cli.web_routers.sessions import _project_for_display
    from persistence_assembly import close_stores_under
    from run_agent import AIAgent
    from tests.fixtures.storage_read import transcript_rows
    from tui_gateway import server

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    store = SessionStore(tmp_path / "sessions", GatewayConfig())
    sid = store.get_or_create_session(SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u")).session_id
    filler = [{"role": role, "content": f"{role} {i} " + "context " * 200}
              for i in range(10) for role in ("user", "assistant")]
    for message in filler + _video_turn("c1", NEW):
        store.append_to_transcript(sid, message)
    db = store._persistence_for_session_id(sid)
    before = transcript_rows(db, sid)[-1]
    shown = {"auto_media_suffix": f"\nMEDIA:{NEW}", "runtime_footer": "model · 12%"}
    assert store.set_reply_display(sid, before["id"], shown)

    history, _ = _build_gateway_agent_history(store.load_transcript(sid))
    agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
                    persistence=db, session_id=sid, skip_context_files=True, skip_memory=True)
    agent.compression_in_place = True
    agent.context_compressor.tail_token_budget = 10
    try:
        with patch.object(agent.context_compressor, "_generate_summary", return_value="SUMMARY"):
            agent._compress_context(history, "sys", approx_tokens=80_000, trigger="pre_api")
        rows = transcript_rows(db, sid)
    finally:
        agent.close()
        close_stores_under(db.scope.profile_dir)

    [reply] = [row for row in rows if row["content"] == before["content"]]
    assert reply["id"] != before["id"] and any(row.get("_compressed_summary") for row in rows)
    assert reply["display_metadata"] == shown
    assert server._history_to_messages([reply])[-1]["text"] == f"{before['content']}\nMEDIA:{NEW}"
    assert _project_for_display([reply])[-1]["display_content"] == f"{before['content']}\nMEDIA:{NEW}"
