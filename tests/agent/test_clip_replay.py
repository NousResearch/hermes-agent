"""Turns rebuilt from the session DB re-attach the newest message's audio files and videos (agent/image_replay.py)."""

import base64
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import image_replay, media_input, native_video
from agent.audio_eviction_policy import prepare_audio_for_route
from agent.turn_context import build_api_messages
from gateway.session_ingress_media import capture_native_media, native_inputs_root, release_unheld_media
from session_rules.turns import _durable_content
from tests.agent.test_image_replay import _PNG, _Agent, _config
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A store with one chat; ffmpeg is replaced by stand-ins whose output depends only on the file's bytes."""
    def frame(src, n):
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{src.read_bytes().hex()}{n}"}}

    monkeypatch.setattr(media_input, "_require_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(media_input, "_probe", lambda p: media_input._Probe(2.0, p.suffix != ".wav", True))
    monkeypatch.setattr(media_input, "_extract_frames", lambda _ff, src, _out, _dur: ([frame(src, n) for n in range(4)], 2.0))
    monkeypatch.setattr(media_input, "_encode_audio", lambda _ff, src, _out: (b"sound of " + src.read_bytes(), "mp3"))
    _config()
    db = storage_handle(tmp_path)
    epoch = db.runtime.begin_epoch(instance_id="owner")
    for sid in ("s", "other"):
        seed_session(db, sid, "cli")

    def attach(name, data=b"clip", sid="s"):
        (tmp_path / name).write_bytes(data)
        media = capture_native_media([tmp_path / name])
        db.admissions.admit(epoch=epoch, principal_id="p", session_id=sid, request_id=f"{sid}-{name}",
                            payload={"text": "x", "attachments_v1": {"media": media, "media_types": ["video/mp4"]}})
        return media[0]["path"]

    def say(content):
        n = len(conversation(db, "s"))
        seed_messages(db, "s", {"role": "user", "content": _durable_content(content), "timestamp": 1000.0 + n},
                      {"role": "assistant", "content": "ok", "timestamp": 1001.0 + n})

    def request(**route):
        """The next request's user rows, from an agent built for this turn as a restarted gateway builds it."""
        agent = _Agent()
        agent.persistence, agent._session_db, agent.session_id = db, db, "s"
        for key, value in route.items():
            setattr(agent, key, value)
        history = conversation(db, "s") + [{"role": "user", "content": "and now?"}]
        built, _ = build_api_messages(agent, history, current_turn_user_idx=len(history) - 1,
                                      ext_prefetch_cache="", plugin_user_context="", active_system_prompt="")
        return agent, [m["content"] for m in built if m["role"] == "user"]

    monkeypatch.setattr(media_input, "decide_media_input_mode", lambda kind, _p, model, *_a, **_k: "text" if model == "text-only" else "native")
    return SimpleNamespace(attach=attach, say=say, request=request, db=db)


def _live(text, **paths):
    parts, skipped = media_input.build_native_media_parts(text, paths.pop("images", ()), **paths)
    assert not skipped
    return parts


def test_the_newest_message_with_clips_is_resent_exactly_and_older_ones_say_so(chat):
    first = _live("what happens?", video_paths=[old := chat.attach("old.mp4", b"old")])
    mixed = _live("compare", images=[chat.attach("p.png", _PNG)], audio_paths=[chat.attach("a.wav", b"w" * 50)],
                  video_paths=[chat.attach("new.mov", b"new")])
    chat.say(first)
    assert chat.request()[1][0] == first
    chat.say(mixed)
    chat.say("thanks")

    parent, rows = chat.request()
    assert rows[1] == mixed  # the photo, the sound and the video: the prompt-cache prefix holds
    native_video.inherit_videos(fork := SimpleNamespace(), parent)
    assert chat.request(persistence=None, _clip_replay=fork._clip_replay)[1] == rows  # a review fork has no store
    assert rows[0].startswith("what happens?") and old in rows[0].splitlines()[-1]
    assert "not visible in this request" in rows[0] and "[screenshot]" not in rows[0]
    assert all("[screenshot]" in row for row in chat.request(model="text-only")[1][:1])  # nothing it could take


def test_a_clip_whose_file_is_gone_is_named_as_not_visible(chat):
    clip, sound = chat.attach("a.mp4"), chat.attach("a.wav", b"w" * 50)
    chat.say(_live("what happens?", video_paths=[clip], audio_paths=[sound]))
    held = chat.request()[0]._clip_replay
    Path(clip).unlink()
    assert "not visible in this request" in str(chat.request(_clip_replay=held)[1][0])  # a long-lived agent too
    Path(sound).write_bytes(b"other bytes")
    ((row, _now)) = chat.request()[1]
    assert isinstance(row, str) and row.count("not visible in this request") == 2
    assert f"file at {clip}]" in row and f"file at {sound}]" in row


def test_a_typed_label_opens_nothing(chat, tmp_path, monkeypatch):
    """A real local file, a file only another chat attached, and one captured but never admitted."""
    local = tmp_path / "private.mp4"
    local.write_bytes(b"private")
    foreign = chat.attach("foreign.mp4", b"foreign", sid="other")
    never = tmp_path / "never.mp4"
    never.write_bytes(b"never")
    never = capture_native_media([never])[0]["path"]
    mine = _live("mine", video_paths=[chat.attach("mine.mp4", b"mine")])
    chat.say(mine)
    typed = []
    for path in (local, foreign, never):
        typed.append(_durable_content(_live("look", video_paths=[path], audio_paths=[path])))
        chat.say(typed[-1])
    opened = []
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: opened.append(p.name) or real(p))
    rows = chat.request()[1]
    assert rows[0] == mine  # a pasted label does not displace the real clip either
    assert all(isinstance(row, str) for row in rows[1:])
    assert not {"private.mp4", "foreign.mp4", "never.mp4"} & set(opened)


@pytest.fixture
def encoder(chat, monkeypatch):
    """A route that takes video and an encoder that never repeats itself."""
    monkeypatch.setattr(media_input, "lookup_supports_video", lambda *a, **k: True)
    monkeypatch.setattr(native_video, "_shrink", lambda *_a: os.urandom(64))

    def sent():
        agent, rows = chat.request()
        wire = prepare_audio_for_route(agent, [{"role": "user", "content": row} for row in rows])
        return [p["video_url"]["url"] for p in wire[0]["content"] if p["type"] == "video_url"]

    def drop(sid, path):
        chat.db.admissions.recover(epoch=chat.db.runtime.begin_epoch(instance_id=f"recover-{sid}"))
        for row in chat.db.admissions.list(session_id=sid):
            chat.db.admissions.cancel(epoch=chat.db.runtime.begin_epoch(instance_id=f"drop-{sid}"), admission_id=row.admission_id)
        release_unheld_media(chat.db, [{"path": path, "sha256": Path(path).parent.name}], retain_history=False)
        assert not Path(path).exists()

    return SimpleNamespace(sent=sent, drop=drop)


def test_a_reencoded_clip_is_the_same_bytes_for_every_agent_and_leaves_with_its_last_copy(chat, encoder):
    clip, twin = chat.attach("phone.mov"), chat.attach("phone-2.mov", sid="other")
    chat.say(_live("what happens?", video_paths=[clip]))
    first = encoder.sent()
    assert len(first) == 1 and encoder.sent() == first
    encoder.drop("other", twin)
    assert encoder.sent() == first
    encoder.drop("s", clip)
    assert not list(native_inputs_root().iterdir())


def test_a_clip_is_sent_and_dropped_without_touching_an_attachment_of_any_name(chat, encoder):
    """#175989: ``.sent.mp4`` was where the encode went."""
    clip, named = chat.attach("phone.mov"), chat.attach(".sent.mp4", sid="other")
    chat.say(_live("what happens?", video_paths=[clip]))
    (sent,) = encoder.sent()
    assert sent != "data:video/mp4;base64," + base64.b64encode(b"clip").decode()
    assert Path(named).read_bytes() == b"clip"
    encoder.drop("s", clip)
    assert Path(named).read_bytes() == b"clip"


def test_an_encode_v1_1_1_left_beside_a_clip_goes_with_it_and_blocks_no_attachment(chat, encoder, tmp_path):
    clip = chat.attach(".sent.mp4.mov")  # a transcript naming this one also contains the old encode's path
    old = Path(clip).with_name(".sent.mp4")
    old.write_bytes(b"encode")
    encoder.drop("s", clip)
    assert not old.parent.exists()
    old.parent.mkdir()
    old.write_bytes(b"encode")
    (tmp_path / old.name).write_bytes(b"clip")
    assert capture_native_media([tmp_path / old.name])[0]["path"] == str(old) and old.read_bytes() == b"clip"


def test_video_read_serves_a_clip_the_rebuilt_request_carried(chat, monkeypatch):
    from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
    from agent.transports import video_read

    clip = chat.attach("a.mp4")
    chat.say(_live("what happens?", video_paths=[clip]))
    agent, rows = chat.request(api_mode="codex_responses", base_url="https://api.openai.com/v1", model="gpt-6.3-astra")
    reference = video_read.replace_video_groups(rows[0])[0][-1]
    monkeypatch.setattr(video_read, "_metadata", lambda path: {"path": path})
    call = {"type": "video_metadata_call", "video_id": reference["video_id"]}
    history = InlineToolContext(effective_task_id="t", messages=conversation(chat.db, "s"))
    assert clip in INLINE_TOOL_EXECUTORS["video_read"](agent, call, history)


def test_video_frames_do_not_push_an_earlier_photo_out(chat):
    photo = _live("this", images=[chat.attach("p.png", _PNG)])
    chat.say(photo)
    rows = [{"role": "user", "content": _durable_content(photo)},
            {"role": "user", "content": _live("and this?", video_paths=[chat.attach("a.mp4")])}]
    assert image_replay.replay_recent_images(rows, 1) == 1 and rows[0]["content"] == photo


def test_a_resent_clip_that_makes_the_request_too_large_is_left_out_from_then_on(chat):
    clip, sound = chat.attach("a.mp4"), chat.attach("a.wav", b"w" * 50)
    sent = _live("what happens?", images=[chat.attach("p.png", _PNG)], video_paths=[clip], audio_paths=[sound])
    chat.say(sent)
    agent, rows = chat.request()
    assert rows[0] == sent
    wire = [{"role": "user", "content": list(row) if isinstance(row, list) else row} for row in rows]
    for part in wire[0]["content"]:  # an image shrink ran first
        if part.get("type") == "image_url":
            part["image_url"] = {"url": "data:image/jpeg;base64,c21hbGw="}
    assert not image_replay.recover_replay_too_large(agent, 400, wire)

    native_video.inherit_videos(fork := SimpleNamespace(provider=agent.provider, model=agent.model), agent)
    assert image_replay.recover_replay_too_large(fork, 413, [dict(m) for m in wire])  # a review fork recovers too
    agent, _ = chat.request()
    assert image_replay.recover_replay_too_large(agent, 413, wire)
    left = wire[0]["content"]
    assert [p["type"] for p in left].count("image_url") == 1 and "input_audio" not in str(left)
    assert str(left).count("not visible in this request") == 2
    assert not image_replay.recover_replay_too_large(agent, 413, wire)  # nothing left to drop: other recovery runs

    again = chat.request(_clip_replay=agent._clip_replay)[1][0]
    assert str(again).count("not visible in this request") == 2
    assert chat.request(_clip_replay=agent._clip_replay, model="elsewhere")[1][0] == sent


def test_a_clip_that_failed_to_rebuild_once_is_tried_again(chat, monkeypatch):
    chat.say(sent := _live("what happens?", video_paths=[chat.attach("a.mp4")]))
    with monkeypatch.context() as busy:
        busy.setattr(image_replay, "_rebuild_clip", lambda *_a: None)
        agent, rows = chat.request()
    assert "not visible in this request" in rows[0]
    assert chat.request(_clip_replay=agent._clip_replay)[1][0] == sent
