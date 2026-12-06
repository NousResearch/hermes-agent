"""Tests for video_analyze tool in tools/vision_tools.py."""

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools.vision_tools import (
    _detect_video_mime_type,
    _video_to_base64_data_url,
    _handle_video_analyze,
    video_analyze_tool,
)

# ---------------------------------------------------------------------------
# _detect_video_mime_type
# ---------------------------------------------------------------------------

class TestDetectVideoMimeType:
    """Extension-based MIME detection for video files."""

    def test_mp4(self, tmp_path):
        p = tmp_path / "clip.mp4"
        p.write_bytes(b"\x00" * 10)
        assert _detect_video_mime_type(p) == "video/mp4"

    def test_webm(self, tmp_path):
        p = tmp_path / "clip.webm"
        p.write_bytes(b"\x00" * 10)
        assert _detect_video_mime_type(p) == "video/webm"

    def test_case_insensitive(self, tmp_path):
        p = tmp_path / "clip.MP4"
        p.write_bytes(b"\x00" * 10)
        assert _detect_video_mime_type(p) == "video/mp4"

# ---------------------------------------------------------------------------
# _video_to_base64_data_url
# ---------------------------------------------------------------------------

class TestVideoToBase64DataUrl:
    """Base64 encoding of video files."""

    def test_produces_data_url(self, tmp_path):
        p = tmp_path / "test.mp4"
        p.write_bytes(b"\x00\x01\x02\x03")
        result = _video_to_base64_data_url(p)
        assert result.startswith("data:video/mp4;base64,")

    def test_default_mime_for_unknown_ext(self, tmp_path):
        p = tmp_path / "test.xyz"
        p.write_bytes(b"\x00\x01\x02\x03")
        result = _video_to_base64_data_url(p)
        # Falls back to video/mp4
        assert result.startswith("data:video/mp4;base64,")

# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# _handle_video_analyze handler
# ---------------------------------------------------------------------------

class TestHandleVideoAnalyze:
    """Tests for the registry handler wrapper."""

    def test_falls_back_to_vision_model_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AUXILIARY_VIDEO_MODEL", "")
        monkeypatch.setenv("AUXILIARY_VISION_MODEL", "google/gemini-flash")

        with patch("tools.vision_tools.video_analyze_tool", new_callable=AsyncMock) as mock_tool:
            mock_tool.return_value = json.dumps({"success": True, "analysis": "ok"})
            asyncio.get_event_loop().run_until_complete(
                _handle_video_analyze({"video_url": "/tmp/test.mp4", "question": "test"})
            )
            args = mock_tool.call_args[0]
            assert args[2] == "google/gemini-flash"

# ---------------------------------------------------------------------------
# video_analyze_tool — integration-style tests with mocked LLM
# ---------------------------------------------------------------------------

class TestVideoAnalyzeTool:
    """Core video analysis function tests."""

    def _run(self, coro):
        return asyncio.get_event_loop().run_until_complete(coro)

    def test_local_file_success(self, tmp_path, monkeypatch):
        """Analyze a local video file — happy path."""
        video = tmp_path / "demo.mp4"
        video.write_bytes(b"\x00" * 1024)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "A short video showing a demo."

        with patch("tools.vision_tools.async_call_llm", new_callable=AsyncMock, return_value=mock_response):
            with patch("tools.vision_tools.extract_content_or_reasoning", return_value="A short video showing a demo."):
                result = self._run(video_analyze_tool(str(video), "What is this?"))

        data = json.loads(result)
        assert data["success"] is True
        assert "demo" in data["analysis"].lower()

    @pytest.mark.require_symlinks
    def test_local_file_read_guard_blocks_env_via_video_extension(self, tmp_path):
        """A .env file symlinked with a video extension must still be blocked.

        _detect_video_mime_type only checks the file extension, not file
        content, so without a read guard a model could point video_url at
        any credential-store file (renamed/symlinked to look like a video)
        and have its raw bytes base64-encoded and sent to the vision
        provider. Regression for the shared agent.file_safety chokepoint
        added to video_analyze_tool's local-file branch.
        """
        secret = tmp_path / ".env"
        secret.write_text("OPENAI_API_KEY=sk-super-secret\n", encoding="utf-8")
        disguised = tmp_path / "video.mp4"
        disguised.symlink_to(secret)

        with patch("tools.vision_tools.async_call_llm", new_callable=AsyncMock) as mock_llm:
            result = self._run(video_analyze_tool(str(disguised), "What is this?"))

        data = json.loads(result)
        assert data["success"] is False
        assert "secret-bearing environment file" in data["error"]
        mock_llm.assert_not_awaited()

    def test_unsupported_format(self, tmp_path):
        """Unsupported extension raises error."""
        video = tmp_path / "clip.flv"
        video.write_bytes(b"\x00" * 100)

        result = self._run(video_analyze_tool(str(video), "What is this?"))
        data = json.loads(result)
        assert data["success"] is False
        assert "unsupported video format" in data["analysis"].lower()

    def test_api_message_format(self, tmp_path):
        """Verify the message sent to LLM uses video_url content type."""
        video = tmp_path / "test.mp4"
        video.write_bytes(b"\x00" * 100)

        captured_kwargs = {}

        async def capture_llm(**kwargs):
            captured_kwargs.update(kwargs)
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = "OK"
            return mock_response

        with patch("tools.vision_tools.async_call_llm", side_effect=capture_llm):
            with patch("tools.vision_tools.extract_content_or_reasoning", return_value="OK"):
                self._run(video_analyze_tool(str(video), "Describe this"))

        messages = captured_kwargs["messages"]
        assert len(messages) == 1
        content = messages[0]["content"]
        assert len(content) == 2
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "video_url"
        assert "video_url" in content[1]
        assert content[1]["video_url"]["url"].startswith("data:video/mp4;base64,")
        # No hardcoded output cap — the aux client omits max_tokens so the
        # provider uses its full output budget (max-tokens-knob policy).
        assert "max_tokens" not in captured_kwargs

    def test_non_local_backend_reads_video_from_terminal_backend(self, tmp_path, monkeypatch):
        """Non-local terminal backends must not read local host video paths.

        The read routes through the shared media resolver
        (tools.image_source, ``permitted=("video",)``) which exec-reads the
        bytes inside the sandbox — so the analyzed video is the container's
        file, never the host's.
        """
        host_video = tmp_path / "clip.mp4"
        host_video.write_bytes(b"HOST-VIDEO")
        remote_bytes = b"REMOTE-SANDBOX-VIDEO"
        remote_b64 = base64.b64encode(remote_bytes).decode("ascii")
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))

        import tools.image_source as isrc
        import tools.terminal_tool as tt

        env_lookups = []

        def fake_get_active(task_id):
            env_lookups.append(task_id)
            return SimpleNamespace(
                execute=lambda cmd, **kw: {"returncode": 0, "output": remote_b64}
            )

        monkeypatch.setattr(tt, "ensure_task_env", lambda *a, **k: None)
        monkeypatch.setattr(isrc, "_get_active_env", fake_get_active)

        captured_kwargs = {}

        async def capture_llm(**kwargs):
            captured_kwargs.update(kwargs)
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = "sandbox video"
            return mock_response

        with (
            patch("tools.vision_tools.async_call_llm", side_effect=capture_llm),
            patch("tools.vision_tools.extract_content_or_reasoning", return_value="sandbox video"),
        ):
            result = self._run(
                video_analyze_tool(str(host_video), "Describe this", task_id="task-123")
            )

        data = json.loads(result)
        assert data["success"] is True
        assert env_lookups == ["task-123"]
        video_url = captured_kwargs["messages"][0]["content"][1]["video_url"]["url"]
        uploaded_bytes = base64.b64decode(video_url.split(",", 1)[1])
        assert uploaded_bytes == remote_bytes
        assert uploaded_bytes != host_video.read_bytes()

# ---------------------------------------------------------------------------
# Toolset registration
# ---------------------------------------------------------------------------

class TestVideoToolsetRegistration:
    """Verify the tool is registered correctly."""

    def test_registered_in_video_toolset(self):
        from tools.registry import registry
        entry = registry.get_entry("video_analyze")
        assert entry is not None
        assert entry.toolset == "video"
        assert entry.is_async is True


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "override"), [
    ("auto", "MiniMax-M3"), ("AUTO", "MiniMax-M3"), ("auto", "auto"),
])
async def test_video_override_requires_a_provider(tmp_path, hermes_home, monkeypatch, provider, override):
    from agent import auxiliary_client as aux

    hermes_home.write_config({
        "model": {"provider": "openai-codex", "default": "gpt-5.6-sol"},
        "auxiliary": {"video": {"model": override},
                      "vision": {"provider": provider, "model": "MiniMax-M3"}},
    })
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video fixture")
    from tools.vision_tools import check_video_requirements

    choose = MagicMock(return_value=(object(), "gpt-5.6-sol"))
    monkeypatch.setattr(aux, "_vision_main_provider_client", choose)
    monkeypatch.setattr(aux, "_resolve_strict_vision_backend", choose)
    assert check_video_requirements() is False

    result = json.loads(await _handle_video_analyze(
        {"video_url": str(clip), "question": "What happened?"},
    ))

    assert result["success"] is False
    assert "auxiliary.vision.provider" in result["error"]
    choose.assert_not_called()


@pytest.mark.asyncio
async def test_video_bound_model_is_not_reused_when_provider_is_unavailable(tmp_path, hermes_home, monkeypatch):
    from agent import auxiliary_client as aux

    hermes_home.write_config({"auxiliary": {"vision": {"provider": "minimax-cn", "model": "MiniMax-M3"}}})
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video fixture")
    choose = MagicMock(return_value=(None, None, None))
    monkeypatch.setattr(aux, "_get_cached_client", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(aux, "_vision_auto_route", choose)

    result = json.loads(await _handle_video_analyze(
        {"video_url": str(clip), "question": "What happened?"},
    ))

    assert result["success"] is False
    assert "minimax-cn" in result["error"]
    choose.assert_not_called()


def test_video_explicit_route_preserves_model_and_video_over_http(tmp_path, hermes_home, fake_llm):
    from tests.fakes.fake_llm_provider import Text
    from tools.registry import registry

    # For an explicit aggregator/custom provider, slash-separated model IDs belong to that endpoint.
    model = "google/gemini-flash"
    hermes_home.write_config({"auxiliary": {"vision": {
        "provider": "custom", "model": model, "base_url": fake_llm.base_url, "api_key": "sk-fake-test",
    }}})
    fake_llm.push_aux(Text("red, then blue"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video fixture")

    result = json.loads(registry.dispatch(
        "video_analyze", {"video_url": str(clip), "question": "First and second colors?"},
    ))

    assert result == {"success": True, "analysis": "red, then blue"}
    request, = fake_llm.aux_requests()
    assert request["model"] == model
    block = request["messages"][0]["content"][1]
    assert base64.b64decode(block["video_url"]["url"].split(",", 1)[1]) == clip.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("second_answer", ["", "The video shows a red screen."])
async def test_video_reasoning_only_retries_for_final_answer(tmp_path, monkeypatch, second_answer):
    from agent.auxiliary_client import extract_content_or_reasoning
    from tools import vision_tools

    def response(content):
        message = SimpleNamespace(content=content, reasoning_content="I need to inspect the video.")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video fixture")
    llm = AsyncMock(side_effect=[response(" "), response(second_answer)])
    monkeypatch.setattr(vision_tools, "async_call_llm", llm)
    monkeypatch.setattr(vision_tools, "extract_content_or_reasoning", extract_content_or_reasoning)

    result = json.loads(await video_analyze_tool(str(clip), "What happened?"))

    assert llm.await_count == 2
    assert result["success"] is bool(second_answer)
    if second_answer:
        assert result["analysis"] == second_answer
    else:
        assert "could not be analyzed" in result["analysis"]


@pytest.mark.parametrize("source", ["env", "vision", "default"])
def test_video_coherent_openrouter_auto_route(tmp_path, hermes_home, fake_llm, monkeypatch, source):
    from agent import auxiliary_client as aux, models_dev
    from tests.fakes.fake_llm_provider import Text
    from tools.vision_tools import check_video_requirements, registry

    model = "google/gemini-2.5-flash"
    main_model = "openai/gpt-5.4-mini"
    cfg = {"model": {"provider": "openrouter", "default": main_model, "base_url": ""}}
    if source == "env":
        monkeypatch.setenv("AUXILIARY_VIDEO_MODEL", model)
    elif source != "default":
        cfg["auxiliary"] = {"vision": {"model": model}}
    hermes_home.write_config(cfg, merge=False)
    hermes_home.write_env({"OPENROUTER_API_KEY": "fake-router-key"}, export=True)
    create_client = aux._create_openai_client

    def local_openrouter(*args, **kwargs):
        if str(kwargs.get("base_url", "")).startswith("https://openrouter.ai/"):
            kwargs["base_url"] = fake_llm.base_url
        return create_client(*args, **kwargs)

    monkeypatch.setattr(aux, "_create_openai_client", local_openrouter)
    monkeypatch.setattr(aux, "OPENROUTER_BASE_URL", fake_llm.base_url)
    monkeypatch.setattr(models_dev, "_get_provider_models", lambda *a, **kw: {})
    fake_llm.push_aux(Text("red, then blue"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video fixture")

    with aux.scoped_runtime_main({"provider": "openrouter", "model": main_model}):
        assert check_video_requirements()
        result = json.loads(registry.dispatch("video_analyze", {
            "video_url": str(clip), "question": "First and second colors?",
        }))

    assert result == {"success": True, "analysis": "red, then blue"}
    request, = fake_llm.aux_requests()
    if source != "default":
        assert request["model"] == model
    assert request["messages"][0]["content"][1]["type"] == "video_url"
