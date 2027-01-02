"""Media every request repeats is read, hashed and encoded once, and never sent stale."""
import base64
import os
import sys
from types import SimpleNamespace

import pytest

from agent import audio_eviction_policy, image_replay, media_input, native_video
from agent.audio_eviction_policy import retire_outbound_audio
from agent.image_replay import replay_newest_clips, replay_recent_images
from agent.media_input import MediaDigests, audio_payload_digest, frames_digest
from agent.compaction.context_accounting import capture_usage_anchor, set_usage_anchor
from session_rules.turns import _durable_content
from tests.agent.test_image_replay import _PNG, _live_turn
from tests.agent.test_session_reset_fix import _make_minimal_agent
from tests.waiting import wait_for_ctime_tick


@pytest.fixture
def settled(monkeypatch):
    """Files count as settled at once, so a test does not wait out the clock-tick margin."""
    monkeypatch.setattr(image_replay, "_SETTLED_NS", -1)


@pytest.fixture
def photo(tmp_path):
    live, path = _live_turn(tmp_path, "a.png", "what is this?")
    return live["content"], _durable_content(live["content"]), path


def _replay(saved, held):
    rows = [{"role": "user", "content": saved}]
    replay_recent_images(rows, 3, held)
    return rows[0]["content"]


def _count_reads(monkeypatch, path):
    reads, real = [], type(path).read_bytes
    monkeypatch.setattr(type(path), "read_bytes", lambda self: (reads.append(self) if self == path else None) or real(self))
    return reads


def test_a_replayed_image_is_read_once(photo, settled, monkeypatch):
    live, saved, path = photo
    reads, held = _count_reads(monkeypatch, path), {}
    assert [_replay(saved, held) for _ in range(3)] == [live] * 3
    assert reads == [path]


def test_a_young_file_is_not_kept(photo, monkeypatch):
    live, saved, path = photo
    reads, held = _count_reads(monkeypatch, path), {}
    assert _replay(saved, held) == _replay(saved, held) == live
    assert held == {} and reads == [path] * 2


def _overwrite(path, _other):
    path.write_bytes(b"other bytes")


def _same_size_and_mtime(path, other):
    before = path.stat()
    path.write_bytes(other)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    while path.stat().st_ctime_ns == before.st_ctime_ns:  # still the clock tick of the first read, which the margin covers
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (path.stat().st_size, path.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)


def _delete(path, _other):
    path.unlink()


def _symlink(path, _other):
    path.rename(path.with_name("moved.png"))
    path.symlink_to(path.with_name("moved.png"))


def _replace(path, other):
    path.with_name("new.png").write_bytes(other)
    os.replace(path.with_name("new.png"), path)


@pytest.mark.parametrize("change", [_overwrite, _same_size_and_mtime, _delete, _symlink, _replace])
def test_a_changed_file_is_never_sent_from_the_kept_copy(photo, settled, change):
    live, saved, path = photo
    held = {}
    assert _replay(saved, held) == live and held
    path.chmod(0o600)
    # ``settled`` turns off the guard for a write in the clock tick of an earlier one, so leave that tick.
    wait_for_ctime_tick(path.parent.parent, path.stat().st_ctime_ns)
    change(path, bytes([*_PNG[:-1], _PNG[-1] ^ 1]))
    assert _replay(saved, held) == _replay(saved, {}) != live
    assert held == {}


def test_images_out_of_the_window_are_let_go(photo, settled):
    _live, saved, _path = photo
    held = {}
    _replay(saved, held)
    assert held
    replay_recent_images([{"role": "user", "content": "no photo"}], 3, held)
    assert held == {}


def test_clip_guard_skips_only_chats_without_a_saved_clip(monkeypatch):
    split, real = [], image_replay._saved_clips
    monkeypatch.setattr(image_replay, "_saved_clips", lambda text, takes: split.append(text) or real(text, takes))
    agent = SimpleNamespace(provider="p", model="m", base_url="")
    plain = [{"role": "user", "content": "hi"}, {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "image_url"}]},
             {"role": "user", "content": None}]
    replay_newest_clips(agent, plain)
    assert split == [] and not hasattr(agent, "_clip_replay")
    video = "[Video frames from /v.mp4 | 1 frame in order, silent]\n[screenshot]"
    audio = f"[Audio attached at: /a.mp3 | 3.0s]\n{image_replay._AUDIO_MARKER}"
    for saved in (video, audio):
        assert real(saved, {"audio": True, "video": True})
        for content in (saved, [{"type": "text", "text": "x"}, {"type": "text", "text": saved}]):
            split.clear()
            replay_newest_clips(SimpleNamespace(provider="p", model="m", base_url=""), [{"role": "user", "content": content}])
            assert split


def _audio(data):
    return {"type": "input_audio", "input_audio": {"data": data, "format": "mp3"}}


def test_an_audio_clip_is_hashed_once_and_an_edited_one_again(monkeypatch):
    hashed, real = [], media_input.audio_payload_digest
    monkeypatch.setattr(media_input, "audio_payload_digest", lambda part: hashed.append(part) or real(part))
    clips = [_audio(c * 400) for c in "ABC"]
    messages, digests = [{"role": "user", "content": [clip]} for clip in clips], MediaDigests()
    for _ in range(3):
        digests.next_request()
        assert audio_eviction_policy._clips(messages, digests) == audio_eviction_policy._clips(messages)
    assert len(hashed) == 3 + 3 * 3  # once for all requests with the kept digests; once per clip and call without
    clips[0]["input_audio"]["data"] = "Z" * 400
    digests.next_request()
    assert audio_eviction_policy._clips(messages, digests)[0].key == f"{real(clips[0])}#1"
    assert retire_outbound_audio(messages, set(), budget_seconds=0.01, digests=digests) == retire_outbound_audio(
        messages, set(), budget_seconds=0.01)


def test_digests_let_go_of_media_the_last_request_did_not_carry():
    digests, frame = MediaDigests(), {"type": "image_url", "image_url": {"url": "data:,x"}}
    assert digests.audio(_audio("AAAA")) == audio_payload_digest(_audio("AAAA"))
    assert digests.frames([frame, frame, {"type": "text"}, frame]) == frames_digest([frame, frame])
    assert digests.frames([]) == frames_digest([]) == digests.audio({"type": "text"}) == ""
    digests.next_request()
    digests.next_request()
    assert digests._held == digests._used == {}


def test_a_native_video_is_encoded_once(tmp_path, monkeypatch):
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"A" * 40)
    frame = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/"}}
    media_input.remember_video_frames(clip, [frame])
    messages = [{"role": "user", "content": [
        {"type": "text", "text": f"[Video frames from {clip} | 1 frame in order, silent]"}, frame]}]
    monkeypatch.setattr(native_video, "route_takes_video", lambda *_: True)
    monkeypatch.setattr(media_input, "_probe", lambda _path: media_input._Probe(4.0, True, True))
    encoded, real = [], base64.b64encode
    monkeypatch.setattr(native_video.base64, "b64encode", lambda data: encoded.append(data) or real(data))
    agent = SimpleNamespace(provider="p", model="m", base_url="")
    first, second = (native_video.attach_native_videos(agent, messages, {}) for _ in range(2))
    assert first == second and first[0]["content"][1]["video_url"]["url"] == "data:video/mp4;base64," + real(b"A" * 40).decode()
    assert encoded == [b"A" * 40]


@pytest.mark.parametrize("release", [lambda agent: agent.reset_session_state(), lambda agent: set_usage_anchor(agent, None)],
                         ids=["session reset", "compaction"])
def test_an_idle_agent_lets_go_of_the_old_transcripts_media(release, monkeypatch):
    monkeypatch.setattr(media_input, "decide_media_input_mode", lambda *_a, **_k: "native")
    monkeypatch.setattr(native_video, "route_takes_video", lambda *_: False)
    image, clip = (base64.b64encode(os.urandom(3000)).decode() for _ in range(2))  # not constants: those are never freed
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}, _audio(clip)]}]
    agent = _make_minimal_agent()
    agent._persist_disabled = True
    before = sys.getrefcount(image), sys.getrefcount(clip)
    audio_eviction_policy.prepare_audio_for_route(agent, messages)
    anchor = capture_usage_anchor(1000, 5, messages)
    set_usage_anchor(agent, anchor, turn_base=True)
    agent._current_response_anchor = anchor  # as ``record_response_usage`` leaves it
    del anchor
    held = sys.getrefcount(image), sys.getrefcount(clip)
    assert held[0] > before[0] and held[1] > before[1] + 1  # the anchor's rows, and the clip's digest key too
    release(agent)
    assert (sys.getrefcount(image), sys.getrefcount(clip)) == before
