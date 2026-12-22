"""``/refine`` evidence reaches its tool-less review fork natively, or the command refuses.

The review fork's dispatch whitelist is skills/memory plus read-only file tools: no ``vision_analyze``,
no transcription. A path note to an image therefore reached an agent that could not look at it, while the
reply said the review started and Desktop dropped the chips. Images, audio and video now ride the fork's
request as native parts when its route takes them; a route that cannot take one refuses before anything
starts, and ``attachments_used`` stays false so the client keeps the files. Other files stay path notes
(the fork reads them with ``read_file``). ``slash.exec attachments: []`` asks whether a quick alias
resolves to an attachment command without carrying media.
"""
import asyncio
import base64
from types import SimpleNamespace

import pytest

from agent import background_review as br
from gateway.platforms.event import MessageEvent, MessageType
from gateway.session_command_sink import capture
from gateway.slash_commands_goals import GatewayGoalCommandsMixin

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def _modes(**native):
    return lambda *_a, **_k: {k: ("native" if native.get(k) else "text") for k in br._NATIVE_MEDIA_KINDS}


def _runtime(monkeypatch, **native):
    monkeypatch.setattr(br, "_resolve_review_runtime", lambda agent, task_cfg=None: {
        "provider": "p", "model": "m", "api_mode": "chat_completions", "routed": False})
    monkeypatch.setattr(br, "_review_media_modes", _modes(**native))


def test_check_refuses_media_the_route_cannot_take(monkeypatch):
    _runtime(monkeypatch, image=False)
    with pytest.raises(br.ReviewMediaUnsupported, match="image"):
        br.check_review_media(SimpleNamespace(), [("/x/a.png", "image/png")])


def test_check_passes_native_media_and_ignores_documents(monkeypatch):
    _runtime(monkeypatch, image=True)
    br.check_review_media(SimpleNamespace(), [("/x/a.png", "image/png"), ("/x/b.pdf", "application/pdf")])
    _runtime(monkeypatch)  # nothing native, but a document is not media: no refusal
    br.check_review_media(SimpleNamespace(), [("/x/b.pdf", "application/pdf")])


def test_fork_message_carries_the_image_natively(tmp_path, monkeypatch):
    monkeypatch.setattr(br, "_review_media_modes", _modes(image=True))
    image = tmp_path / "shot.png"
    image.write_bytes(_PNG)
    msg = br._review_user_message(SimpleNamespace(provider="p", model="m"), "review prompt",
                                  [(str(image), "image/png")])
    assert isinstance(msg, list) and msg[0]["type"] == "text" and "review prompt" in msg[0]["text"]
    assert any(part.get("type") == "image_url" for part in msg)
    assert br._review_user_message(SimpleNamespace(), "plain", None) == "plain"


def test_spawn_threads_media_to_the_fork(monkeypatch):
    seen = {}
    monkeypatch.setattr(br, "_run_review_in_thread", lambda *a, **k: seen.update(k))
    target, _ = br.spawn_background_review_thread(SimpleNamespace(), [], review_memory=True, focus="f",
                                                  task_cfg={}, explicit=True, media=[("/a.png", "image/png")])
    target()
    assert seen["media"] == [("/a.png", "image/png")]


class _Runner(GatewayGoalCommandsMixin):
    def __init__(self, agent):
        self._running_agents = {}
        self._agent = agent

    def _session_key_for_source(self, source):
        return "k"

    def _cached_agent_for(self, key):
        return self._agent


class _Agent:
    valid_tool_names = {"skill_manage"}

    def __init__(self):
        self._session_messages = [{"role": "user", "content": "hi"}]
        self.spawned = []

    def _spawn_background_review(self, **kwargs):
        self.spawned.append(kwargs)
        self._background_review_run = object()


def _event(*files):
    return MessageEvent(text="/refine look here", source=SimpleNamespace(platform=None),
                        message_type=MessageType.DOCUMENT, media_urls=[p for p, _m in files],
                        media_types=[m for _p, m in files])


def _refine(agent, event):
    async def run():
        with capture() as sink:
            reply = await _Runner(agent)._handle_refine_command(event)
        return reply, sink.attachments_used
    return asyncio.run(run())


def test_refine_refuses_and_keeps_files_when_the_route_cannot_see_them(monkeypatch):
    _runtime(monkeypatch, image=False)
    agent = _Agent()
    reply, used = _refine(agent, _event(("/x/a.png", "image/png")))
    assert "cannot take image" in reply and not used and agent.spawned == []


def _wav(path, monkeypatch, seconds=1):
    """A short WAV whose length is read from its header (no ffprobe subprocess in tests)."""
    import wave
    from agent import media_input
    monkeypatch.setattr(media_input, "_probe", lambda _p: media_input._Probe(None, False, True))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\x00\x00" * 8000 * seconds)
    return str(path)


def test_refine_hands_prepared_native_media_to_the_fork(tmp_path, monkeypatch):
    _runtime(monkeypatch, image=True, audio=True)
    image = tmp_path / "a.png"
    image.write_bytes(_PNG)
    clip = _wav(tmp_path / "v.wav", monkeypatch)
    agent = _Agent()
    _reply, used = _refine(agent, _event((str(image), "image/png"), (clip, "audio/wav")))
    assert used and len(agent.spawned) == 1
    spawned = agent.spawned[0]
    assert spawned["media"] == [(str(image), "image/png"), (clip, "audio/wav")]
    assert isinstance(spawned["media"], br.PreparedReviewMedia)  # built before the acknowledgment
    kinds = [part["type"] for part in spawned["media"].parts]
    assert kinds.count("image_url") == 1 and kinds.count("input_audio") == 1
    assert str(image) not in spawned["focus"]  # no vision_analyze path note for a fork without the tool


def test_refine_refuses_everything_and_keeps_files_when_one_file_is_skipped(tmp_path, monkeypatch):
    _runtime(monkeypatch, image=True)
    image = tmp_path / "a.png"
    image.write_bytes(_PNG)
    agent = _Agent()
    reply, used = _refine(agent, _event((str(image), "image/png"), (str(tmp_path / "gone.png"), "image/png")))
    assert "gone.png" in reply and "nothing was started" in reply
    assert not used and agent.spawned == []


def test_fork_sends_the_prepared_parts_without_rereading(tmp_path, monkeypatch):
    _runtime(monkeypatch, image=True)
    image = tmp_path / "a.png"
    image.write_bytes(_PNG)
    prepared = br.prepare_review_media(SimpleNamespace(), [(str(image), "image/png")])
    image.unlink()  # the file is gone by the time the fork runs: the prepared bytes still go out
    monkeypatch.setattr(br, "_review_media_modes", lambda *a, **k: pytest.fail("re-resolved the route"))
    msg = br._review_user_message(SimpleNamespace(), "review prompt", prepared)
    assert msg[0]["text"].startswith("review prompt\n\n[Image attached at: ")
    assert msg[1:] == prepared.parts and msg[1]["type"] == "image_url"
    target, _ = br.spawn_background_review_thread(SimpleNamespace(), [], focus="f", task_cfg={}, explicit=True,
                                                  media=prepared)
    seen = {}
    monkeypatch.setattr(br, "_run_review_in_thread", lambda *a, **k: seen.update(k))
    target()
    assert seen["media"] is prepared


def test_clip_only_hints_follow_the_prompt(tmp_path, monkeypatch):
    _runtime(monkeypatch, audio=True)
    clip = _wav(tmp_path / "v.wav", monkeypatch)
    prepared = br.prepare_review_media(SimpleNamespace(), [(clip, "audio/wav")])
    msg = br._review_user_message(SimpleNamespace(), "P", prepared)
    assert msg[0]["text"].startswith("P\n\n[Audio attached at: ") and msg[1]["type"] == "input_audio"


def test_cold_refine_prepares_before_spawning_and_refuses_on_skip(tmp_path, monkeypatch):
    import contextlib
    from gateway import session_cold_review as cold
    _runtime(monkeypatch, image=True)
    parent = _Agent()

    @contextlib.contextmanager
    def fake_parent(*_a):
        yield parent
    monkeypatch.setattr(cold, "cold_review_parent", fake_parent)
    import sys
    import types
    fake_run = types.ModuleType("gateway.run")  # the real module's import touches the live hermes home
    fake_run._interim_metadata = lambda m: m
    fake_run._non_conversational_metadata = lambda m, platform=None: m
    monkeypatch.setitem(sys.modules, "gateway.run", fake_run)
    runner = SimpleNamespace(_delivery_adapter_for=lambda s: None, _thread_metadata_for_source=lambda s: {})
    src = SimpleNamespace(platform=None, chat_id="c")
    image = tmp_path / "a.png"
    image.write_bytes(_PNG)

    async def run(media):
        return await cold.start_cold_refine(runner, src, "k", "sid", [{"role": "user", "content": "hi"}], "f",
                                            media=media)
    with pytest.raises(br.ReviewMediaUnavailable):
        asyncio.run(run([(str(image), "image/png"), (str(tmp_path / "gone.png"), "image/png")]))
    assert parent.spawned == []
    asyncio.run(run([(str(image), "image/png")]))
    assert isinstance(parent.spawned[0]["media"], br.PreparedReviewMedia) and parent.spawned[0]["media"].parts


def test_refine_without_files_is_unchanged(monkeypatch):
    agent = _Agent()
    _reply, used = _refine(agent, MessageEvent(text="/refine x", source=SimpleNamespace(platform=None)))
    assert not used and "media" not in agent.spawned[0]


def test_empty_attachments_probe_only_passes_attachment_commands():
    from gateway.session_commands import _command_files
    from persistence.core.errors import AuthorityRefusal
    assert asyncio.run(_command_files(None, {"attachments": []}, "review", True)) == []
    with pytest.raises(AuthorityRefusal):
        asyncio.run(_command_files(None, {"attachments": []}, "status", True))
    with pytest.raises(AuthorityRefusal):
        asyncio.run(_command_files(None, {"attachments": []}, "my-exec", False))
