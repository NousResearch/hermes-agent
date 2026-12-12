"""Opt-in Astra video routes; never use live credentials in unit tests."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tools import vision_tools as vt


@pytest.fixture
def clip(tmp_path, monkeypatch):
    path = tmp_path / "private-name.mp4"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(vt, "_cfg_auxiliary", lambda *a, **kw: {"model": "gpt-6.3-astra", "provider": "openai"})
    monkeypatch.setattr(vt, "async_call_llm", AsyncMock(side_effect=AssertionError("unexpected fallback")))
    return str(path)


@pytest.mark.parametrize("fail", [False, True])
def test_server_reference_and_cleanup(clip, monkeypatch, fail):
    client = SimpleNamespace(base_url="https://api.openai.com/v1/", files=AsyncMock(), responses=AsyncMock())
    client.files.create.return_value = SimpleNamespace(id="file-test")
    client.responses.create.return_value = SimpleNamespace(status="completed", output_text="answer")
    if fail:
        client.responses.create.side_effect = RuntimeError("provider failed")
    monkeypatch.setattr("agent.auxiliary_client.resolve_vision_provider_client",
                        lambda **kw: ("custom", client, "gpt-6.3-astra"))
    result = json.loads(asyncio.run(vt.video_analyze_tool(clip, "What happened?")))
    client.files.delete.assert_awaited_once_with("file-test", timeout=15)
    upload = client.files.create.await_args.kwargs
    assert upload["purpose"] == "user_data" and upload["file"] == ("clip.mp4", b"fixture", "video/mp4")
    request = client.responses.create.await_args.kwargs
    assert request["tools"] == [{"type": "video_read", "execution": "server"}]
    assert request["input"][0]["content"][0] == {
        "type": "input_video_reference", "execution": "server", "file_id": "file-test"}
    assert result["success"] is not fail


def test_subscription_samples(clip, monkeypatch):
    monkeypatch.setattr(vt, "_cfg_auxiliary", lambda *a, **kw: {"model": "gpt-6.3-astra", "provider": "openai-codex"})
    monkeypatch.setattr("tools.astra_video._sample", lambda data: [{"type": "input_image"}])
    monkeypatch.setattr("tools.astra_video._codex", lambda content: content[-1]["text"])
    result = json.loads(asyncio.run(vt.video_analyze_tool(clip, "What happened?")))
    assert result["success"] and "sampled" in result["analysis"]
    assert "What happened?" in result["analysis"]


def test_no_upload_to_other_base(clip, monkeypatch):
    client = SimpleNamespace(base_url="https://example.org/v1", files=AsyncMock())
    monkeypatch.setattr("agent.auxiliary_client.resolve_vision_provider_client",
                        lambda **kw: ("custom", client, "gpt-6.3-astra"))
    assert not json.loads(asyncio.run(vt.video_analyze_tool(clip, "test")))["success"]
    client.files.create.assert_not_called()


@pytest.mark.parametrize("audio", [True, False])
def test_real_mp4_sampling(tmp_path, audio):
    import shutil
    import subprocess

    from tools.astra_video import _sample

    if not shutil.which("ffmpeg"):
        pytest.skip("requires FFmpeg")
    path = tmp_path / "sample.mp4"
    args = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:d=2"]
    if audio:
        args.extend(["-f", "lavfi", "-i", "sine=duration=2"])
    subprocess.run([*args, "-c:v", "mpeg4", str(path)], check=True, timeout=15)
    parts = _sample(path.read_bytes())
    assert [p["type"] for p in parts] == ["input_image"] * 2 + (["input_audio"] if audio else [])
    if audio:
        assert parts[-1]["audio_url"].startswith("data:audio/wav;base64,")


def test_stream_must_complete(monkeypatch):
    from unittest.mock import MagicMock

    from tools.astra_video import MODEL, _codex

    client = MagicMock(base_url="https://chatgpt.com/backend-api/codex/")
    monkeypatch.setattr("agent.auxiliary_client.resolve_provider_client", lambda *a, **kw: (client, MODEL))
    events = [SimpleNamespace(type="response.output_text.delta", delta="hello")]
    client.responses.create.return_value.__enter__.return_value = events
    with pytest.raises(ValueError, match="did not complete"):
        _codex([])
    events.append(SimpleNamespace(type="response.completed"))
    assert _codex([]) == "hello"
