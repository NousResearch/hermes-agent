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


def test_refine_hands_native_media_to_the_fork(monkeypatch):
    _runtime(monkeypatch, image=True, audio=True)
    agent = _Agent()
    _reply, used = _refine(agent, _event(("/x/a.png", "image/png"), ("/x/v.ogg", "audio/ogg")))
    assert used and len(agent.spawned) == 1
    spawned = agent.spawned[0]
    assert spawned["media"] == [("/x/a.png", "image/png"), ("/x/v.ogg", "audio/ogg")]
    assert "/x/a.png" not in spawned["focus"]  # no vision_analyze path note for a fork without the tool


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
