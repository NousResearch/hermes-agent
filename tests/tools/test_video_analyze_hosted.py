"""video_analyze on GPT-6.3 Astra over the OpenAI API uploads the file and always deletes it."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import OpenAIError

from tools.vision_tools_video_prep import _hosted_read, is_codex_video_unsupported_error


def _client(monkeypatch, output, base_url="https://api.openai.com/v1/", model="gpt-6.3-astra"):
    client = MagicMock(base_url=base_url)
    client.files.create.return_value = SimpleNamespace(id="file-1")
    client.responses.create.return_value = SimpleNamespace(status="completed", output=output, output_text="red, then blue", usage=None)
    monkeypatch.setattr("agent.auxiliary_client.resolve_vision_provider_client",
                        lambda **kw: ("custom", SimpleNamespace(_real_client=client), model))
    return client


@pytest.mark.parametrize("model, read, answer", [
    ("gpt-6.3-astra", {"frames": []}, "red, then blue"),
    ("gpt-6.3-astra-900k", {"frames": []}, "red, then blue"),
    ("gpt-6.3-astra", "The video is unavailable.", None),
])
def test_upload_is_read_then_deleted_and_an_unread_file_is_not_an_answer(tmp_path, monkeypatch, model, read, answer):
    clip = tmp_path / "private name.mp4"
    clip.write_bytes(b"x")
    client = _client(monkeypatch, [SimpleNamespace(type="video_read_call_output", output=read)], model=model)
    assert _hosted_read(clip, "what happens?", None) == answer
    client.files.create.assert_called_once()
    assert client.responses.create.call_args.kwargs["model"] == "gpt-6.3-astra"
    client.files.delete.assert_called_once_with("file-1", timeout=15)
    client.responses.create.side_effect = OpenAIError("down")
    assert _hosted_read(clip, "what happens?", None) is None
    assert client.files.delete.call_count == 2


def test_nothing_is_uploaded_off_the_openai_api(tmp_path, monkeypatch):
    for kw in ({"base_url": "https://chatgpt.com/backend-api/codex"}, {"base_url": "https://api.openai.com.example.org/v1"}, {"model": "gpt-6.1-terra"}):
        client = _client(monkeypatch, [], **kw)
        assert _hosted_read(tmp_path / "a.mp4", "q", None) is None
        client.files.create.assert_not_called()


def test_openai_chat_refusing_video_url_falls_back_to_frames():
    assert is_codex_video_unsupported_error(RuntimeError("Error code: 400 - Invalid value: 'video_url'. Supported values are: 'text'"))
