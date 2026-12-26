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
    """The voice directive belongs to the TTS file: a different restated audio file is not a voice note.
    The turn's TTS file is still delivered (#165831), as a file card so the directive is not lent."""
    from gateway.platforms.base import BasePlatformAdapter

    voice, song = "/home/u/.hermes/audio_cache/reply.ogg", "/home/u/music/song.mp3"
    reply = object.__new__(TurnRunner)._append_auto_media_tags(
        f"Here is the song.\nMEDIA:{song}", {"messages": _tts_turn("t1", voice)}, [], set())
    assert BasePlatformAdapter.extract_media(reply)[0] == [(song, False), (voice, False)]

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


def _image_turn(call_id: str, path: str) -> list[dict]:
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "image_generate", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": call_id, "content": json.dumps(
            {"success": True, "image": path, "prompt": "a cat", "model": "m", "provider": "openai"})},
    ]


@pytest.mark.parametrize("final", [
    "Here is your image.\nMEDIA:/home/u/stale_preview.png",
    "Here is your image. (the MEDIA: tag is attached below)",
])
def test_generated_image_is_appended_despite_a_media_mention_in_the_reply(final):
    """Regression for #165831: a hand-written/stale MEDIA: tag (or a prose mention) in the final
    reply must not short-circuit auto-append of this turn's generated image."""
    from gateway.platforms.base import BasePlatformAdapter

    new = "/home/u/.hermes/cache/generated/images/new.png"
    reply = object.__new__(TurnRunner)._append_auto_media_tags(
        final, {"messages": _image_turn("i1", new)}, [], set())
    paths = [path for path, _is_voice in BasePlatformAdapter.extract_media(reply)[0]]
    assert paths.count(new) == 1


def test_restated_generated_image_is_not_appended_twice():
    from gateway.platforms.base import BasePlatformAdapter

    new = "/home/u/.hermes/cache/generated/images/new.png"
    reply = object.__new__(TurnRunner)._append_auto_media_tags(
        f"Here is your image.\nMEDIA:{new}", {"messages": _image_turn("i1", new)}, [], set())
    paths = [path for path, _is_voice in BasePlatformAdapter.extract_media(reply)[0]]
    assert paths == [new]
