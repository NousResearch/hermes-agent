"""Generated videos ride the gateway reply like generated images, and are sent once.

``video_generate`` returns ``{"success": true, "video": "/abs/clip.mp4"}`` (no ``MEDIA:`` tag), so
the reply only carried the video when the model restated the path. Driven through the production
seam: ``TurnRunner._append_auto_media_tags`` with the dedup set the turn builds from its history.
"""

import copy
import json

import pytest

from gateway.run_media_append import _JSON_MEDIA_TOOL_PATH_FIELDS, _collect_history_media_paths
from gateway.run_turn_runner import TurnRunner
from hermes_cli.web_routers.sessions import _project_for_display
from persistence.conversation.messages import WHOLE_CARD_TOOL_NAMES
from session_rules.turns import PARTIAL_FAILED_TURN_NOTICE, SUMMARY_PREFIX, _EMPTY_TOOL_RESPONSE_NUDGE
from tui_gateway.server import _history_to_messages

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
def test_restated_tts_media_tag_keeps_the_voice_bubble_directive(restated):
    """A model that writes the TTS file's MEDIA: tag itself (any form extract_media accepts) still gets
    a voice bubble, sent once."""
    from gateway.platforms.base import BasePlatformAdapter

    voice = "/home/u/.hermes/audio_cache/reply.ogg"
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


# The stored answer never gets the appended tag, so the history projections restore it (#178215).

def _rest_answers(rows: list[dict]) -> list[str]:
    return [row.get("display_content", row["content"]) for row in _project_for_display(rows)
            if row["role"] == "assistant" and not row.get("tool_calls") and row.get("display_kind") != "hidden"]


def _resume_answers(rows: list[dict]) -> list[str]:
    return [row["text"] for row in _history_to_messages(rows) if row["role"] == "assistant"]


def _user(content: str = "send a voice note", **extra) -> dict:
    return {"role": "user", "content": content, **extra}


def _answer(content: str, **extra) -> dict:
    return {"role": "assistant", "content": content, **extra}


def _made(path: str, call_id: str = "c1", tool: str = "text_to_speech") -> list[dict]:
    result = {"success": True, "video": path} if tool == "video_generate" else {
        "success": True, "media_tag": f"[[audio_as_voice]]\nMEDIA:{path}"}
    return [{"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": tool, "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call_id, "content": json.dumps(result)}]


A, B = "/tmp/a.mp3", "/tmp/b.mp3"


@pytest.mark.parametrize("answers", [_rest_answers, _resume_answers], ids=["rest", "resume"])
@pytest.mark.parametrize("rows, expected", [
    pytest.param([_user(), *_made(A), _answer("ok")], [f"ok\nMEDIA:{A}"], id="voice-note"),
    pytest.param([_user(), *_made(NEW, tool="video_generate"), _answer("ok")], [f"ok\nMEDIA:{NEW}"], id="video"),
    pytest.param([_user(), *_made(B), *_made(A, "c2"), *_made(B, "c3"), _answer("ok")],
                 [f"ok\nMEDIA:{B}\nMEDIA:{A}"], id="several-in-order-once"),
    pytest.param([_user(), *_made(f"{A}\nMEDIA:{B}"), _answer("ok")], [f"ok\nMEDIA:{A}\nMEDIA:{B}"], id="split-clip"),
    pytest.param([_user(), *_made(A), _answer(f"MEDIA:{A}")], [f"MEDIA:{A}"], id="model-wrote-the-tag"),
    pytest.param([_user(), *_made(A), _answer("one"), _user("thanks"), _answer("two"), _user(), *_made(B), _answer("three")],
                 [f"one\nMEDIA:{A}", "two", f"three\nMEDIA:{B}"], id="call-id-reused-by-a-later-turn"),
    pytest.param([_user(), *_made(A), _user("never mind"), _answer("ok")], ["ok"], id="interrupted"),
    pytest.param([_user(), *_made(A, tool="terminal"), *_made(B, "c2")[:1], _answer("ok")], ["ok"], id="not-a-producer"),
    pytest.param([_made(A)[1], _answer("ok")], ["ok"], id="page-starts-after-the-call"),
    pytest.param([_user(), *_made(A), _user(f"{SUMMARY_PREFIX}\nold turns"), _answer("ok")], ["ok"], id="after-a-summary"),
    pytest.param([_user(), *_made(A), _answer("one"), _user("[IMPORTANT: Background process p1 completed.]"), _answer("two")],
                 [f"one\nMEDIA:{A}", "two"], id="wake-after-the-answer"),
    pytest.param([_user(), *_made(A), _user(_EMPTY_TOOL_RESPONSE_NUDGE), _answer("ok")], [f"ok\nMEDIA:{A}"], id="re-prompt"),
    pytest.param([_user(), *_made(A), _user("shorter", display_kind="steer"), _answer("ok")], [f"ok\nMEDIA:{A}"], id="steer"),
    pytest.param([_user(), *_made(A), _answer(PARTIAL_FAILED_TURN_NOTICE)], [PARTIAL_FAILED_TURN_NOTICE], id="failed-turn"),
])
def test_history_restores_the_media_a_stored_answer_left_out(answers, rows, expected):
    before = copy.deepcopy(rows)
    assert answers(rows) == expected
    assert rows == before


def test_history_reads_keep_whole_every_result_whose_path_we_parse():
    """A cut or dropped result has no path left to restore."""
    assert _JSON_MEDIA_TOOL_PATH_FIELDS.keys() <= WHOLE_CARD_TOOL_NAMES


def test_projecting_a_page_twice_adds_the_player_once():
    page = _project_for_display([_user(), *_made(A), _answer("ok")])
    assert _project_for_display(page) == page


def test_restored_media_leaves_an_answer_that_quotes_its_commentary_alone():
    items = [{"type": "message", "role": "assistant", "phase": phase, "content": [{"type": "output_text", "text": text}]}
             for phase, text in (("commentary", "Done"), ("final", "Done, listen"))]
    rows = [_user(), *_made(A), _answer("Done, listen", codex_message_items=items)]
    assert _project_for_display(rows)[-1]["display_commentary"] == ["Done"]
    assert _history_to_messages(rows)[-1]["display_commentary"] == ["Done"]
