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
from tools.vision_tools_history_budget import _repeat_counts, _repeat_lock


@pytest.fixture(autouse=True)
def _isolate_video_repeat_counts():
    with _repeat_lock:
        _repeat_counts.clear()
    yield
    with _repeat_lock:
        _repeat_counts.clear()

# ---------------------------------------------------------------------------
# _detect_video_mime_type
# ---------------------------------------------------------------------------

class TestDetectVideoMimeType:
    """Extension-based MIME detection for video files."""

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
            asyncio.run(
                _handle_video_analyze({"video_url": str(tmp_path / "test.mp4"), "question": "test"})
            )
            args = mock_tool.call_args[0]
            assert args[2] == "google/gemini-flash"

# ---------------------------------------------------------------------------
# video_analyze_tool — integration-style tests with mocked LLM
# ---------------------------------------------------------------------------

class TestVideoAnalyzeTool:
    """Core video analysis function tests."""

    def _run(self, coro):
        return asyncio.run(coro)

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


# ---------------------------------------------------------------------------
# Native video & YouTube fast-path (Fixes #88141)
# ---------------------------------------------------------------------------

class TestNativeVideoFastPath:
    """Behavior-contract & E2E tests for native video routing (#88141)."""

    def test_native_fast_path_local_mp4_via_registry_dispatch(self, tmp_path, monkeypatch):
        """Real registry.dispatch returns a _multimodal envelope for a native Gemini 3+/4.x main model."""
        from tools.registry import registry

        video = tmp_path / "demo.mp4"
        video.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

        with patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True):
            result = registry.dispatch(
                "video_analyze",
                {"video_url": str(video), "question": "What happens in this clip?"},
            )

        assert isinstance(result, dict)
        assert result.get("_multimodal") is True
        assert result["meta"]["native_video"] is True
        assert result["content"][1]["type"] == "video_url"
        assert result["content"][1]["video_url"]["url"].startswith("data:video/mp4;base64,")

    def test_native_youtube_fast_path_zero_download(self):
        """Gemini native route passes YouTube URL directly without downloading the webpage."""
        from tools.registry import registry

        with (
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True),
            patch("tools.vision_tools_native_fast_path.materialize_media", side_effect=AssertionError("must not download YouTube")),
        ):
            result = registry.dispatch(
                "video_analyze",
                {"video_url": "https://youtu.be/dQw4w9WgXcQ?t=15", "question": "Summarize"},
            )

        assert isinstance(result, dict)
        assert result.get("_multimodal") is True
        assert result["meta"]["native_youtube"] is True
        assert result["content"][1] == {
            "type": "video_url",
            "video_url": {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
        }

    def test_non_gemini_or_openai_compat_route_falls_back_to_auxiliary_for_youtube(self, monkeypatch):
        """Non-Gemini models (Claude/OpenAI) and OpenRouter/OpenAI-compat Vertex never take the native YouTube path."""
        from agent.native_media_routing import is_native_gemini_video_route

        assert is_native_gemini_video_route("anthropic", "claude-sonnet-4-6", {}) is False
        assert is_native_gemini_video_route("openai", "gpt-5", {}) is False
        assert is_native_gemini_video_route("openrouter", "google/gemini-3.8-flash", {}) is False
        assert is_native_gemini_video_route(
            "vertex",
            "gemini-3.8-flash",
            {"model": {"base_url": "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/p/locations/us-central1/endpoints/openapi"}},
        ) is False
        assert is_native_gemini_video_route("gemini", "gemini-2.5-flash", {}) is False
        assert is_native_gemini_video_route("gemini", "gemini-3.8-flash", {}) is True
        assert is_native_gemini_video_route("gemini", "gemini-4-neon", {}) is True
        assert is_native_gemini_video_route("gemini", "gemini-flash-latest", {}) is True
        assert is_native_gemini_video_route(
            "gemini",
            "gemini-3.8-flash",
            {"model": {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}},
        ) is True
        assert is_native_gemini_video_route(
            "gemini",
            "gemini-3.8-flash",
            {},
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        ) is False

        with (
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=False),
            patch("tools.vision_tools.video_analyze_tool", new_callable=AsyncMock) as mock_aux,
        ):
            mock_aux.return_value = json.dumps({"success": True, "analysis": "aux summary"})
            out = asyncio.run(
                _handle_video_analyze({"video_url": "https://youtu.be/dQw4w9WgXcQ", "question": "Summarize"})
            )
        mock_aux.assert_awaited_once()
        assert json.loads(out)["analysis"] == "aux summary"

    def test_native_youtube_enforces_website_policy_and_host_feature(self):
        """Native YouTube fast-path respects both host_feature_enabled('media_processing') and check_website_access."""
        from tools.registry import registry

        with (
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True),
            patch("tools.context.host_feature_enabled", return_value=False),
        ):
            res_hosted = registry.dispatch(
                "video_analyze",
                {"video_url": "https://youtu.be/dQw4w9WgXcQ", "question": "Summarize"},
            )
        assert isinstance(res_hosted, str)
        assert json.loads(res_hosted)["success"] is False

        with (
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True),
            patch("tools.vision_tools_native_fast_path.check_website_access", return_value={"message": "Blocked by website policy"}),
        ):
            res_blocked = registry.dispatch(
                "video_analyze",
                {"video_url": "https://youtu.be/dQw4w9WgXcQ", "question": "Summarize"},
            )
        assert isinstance(res_blocked, str)
        parsed = json.loads(res_blocked)
        assert parsed["success"] is False
        assert "Blocked by website policy" in parsed["error"]

    def test_html_disguised_as_mp4_rejected_on_both_native_and_auxiliary_paths(self, tmp_path):
        """HTML webpages masquerading as .mp4 fail loudly on both native and auxiliary paths."""
        from tools.registry import registry

        fake_mp4 = tmp_path / "webpage.mp4"
        fake_mp4.write_bytes(b"<!DOCTYPE html><html><body>Not a video</body></html>")

        with patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True):
            native_res = registry.dispatch(
                "video_analyze",
                {"video_url": str(fake_mp4), "question": "Describe"},
            )
        assert isinstance(native_res, str)
        native_data = json.loads(native_res)
        assert native_data["success"] is False
        assert "html" in native_data["error"].lower()

        with patch("tools.vision_tools.async_call_llm", new_callable=AsyncMock) as mock_llm:
            aux_res = asyncio.run(video_analyze_tool(str(fake_mp4), "Describe"))
        aux_data = json.loads(aux_res)
        assert aux_data["success"] is False
        assert "html" in (aux_data.get("error") or aux_data.get("analysis") or "").lower()
        mock_llm.assert_not_awaited()

    def test_native_inline_video_enforces_20mb_cap(self, tmp_path):
        """Native inline videos exceeding _MAX_NATIVE_VIDEO_BASE64_BYTES (20 MB) fail loudly."""
        from tools.registry import registry

        clip = tmp_path / "big.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

        with (
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True),
            patch("tools.vision_tools_native_fast_path._MAX_NATIVE_VIDEO_BASE64_BYTES", 10),
        ):
            res = registry.dispatch(
                "video_analyze",
                {"video_url": str(clip), "question": "Describe"},
            )
        assert isinstance(res, str)
        data = json.loads(res)
        assert data["success"] is False
        assert "too large" in data["error"].lower()

    def test_check_video_requirements_true_for_native_gemini_without_aux_client(self):
        """#47149 parity: video_analyze stays registered when main model supports native video even without an aux client."""
        from tools.vision_tools import check_video_requirements

        with (
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True),
            patch("tools.vision_tools._has_aux_vision_client", return_value=False),
        ):
            assert check_video_requirements() is True

    def test_profile_isolation_a_b_a_video_input_mode_e2e(self, tmp_path, monkeypatch):
        """Real-import E2E across two isolated HERMES_HOME profiles (A -> B -> A) verifying agent.video_input_mode and 'text' alias."""
        from agent.runtime_scope import bind_profile_scope
        from tools.registry import registry

        home_a = tmp_path / "profile_a"
        home_b = tmp_path / "profile_b"
        home_a.mkdir()
        home_b.mkdir()
        (home_a / "config.yaml").write_text(
            "model:\n  provider: gemini\n  default: gemini-3.8-flash\nagent:\n  video_input_mode: native\n",
            encoding="utf-8",
        )
        (home_b / "config.yaml").write_text(
            "model:\n  provider: gemini\n  default: gemini-3.8-flash\nagent:\n  video_input_mode: text\n",
            encoding="utf-8",
        )
        clip = tmp_path / "sample.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")

        with (
            patch("agent.auxiliary_client._read_main_provider", return_value="gemini"),
            patch("agent.auxiliary_client._read_main_model", return_value="gemini-3.8-flash"),
            patch("tools.vision_tools.video_analyze_tool", new_callable=AsyncMock) as mock_aux,
        ):
            mock_aux.return_value = json.dumps({"success": True, "analysis": "aux-b"})

            with bind_profile_scope(home_a):
                res_a1 = registry.dispatch("video_analyze", {"video_url": str(clip), "question": "q"})
            assert isinstance(res_a1, dict) and res_a1.get("_multimodal") is True

            with bind_profile_scope(home_b):
                res_b = registry.dispatch("video_analyze", {"video_url": str(clip), "question": "q"})
            assert isinstance(res_b, str) and json.loads(res_b)["analysis"] == "aux-b"

            with bind_profile_scope(home_a):
                res_a2 = registry.dispatch("video_analyze", {"video_url": str(clip), "question": "q"})
            assert isinstance(res_a2, dict) and res_a2.get("_multimodal") is True

    def test_auto_mode_unmocked_models_dev_capabilities_and_history_budget(self, tmp_path, monkeypatch):
        """Default auto mode works end-to-end against a real seeded models.dev cache & model_overrides, real website_blocklist, and canonical YouTube repeat budget."""
        from agent import models_dev
        from agent.native_media_routing import _lookup_supports_video, decide_video_input_mode
        from agent.runtime_scope import bind_profile_scope
        from hermes_cli.config import set_config_value
        from tools.registry import registry
        from tools.vision_tools import check_video_requirements
        from tools.vision_tools_history_budget import _image_key, reserve_embed

        monkeypatch.delenv("AUXILIARY_VIDEO_MODEL", raising=False)
        home = tmp_path / "seeded_home"
        home.mkdir()
        (home / "config.yaml").write_text(
            "model:\n  provider: gemini\n  default: gemini-3.8-flash\n"
            "security:\n  website_blocklist:\n    enabled: true\n    domains:\n      - youtu.be\n",
            encoding="utf-8",
        )
        fake_catalog = {
            "google": {
                "models": {
                    "gemini-3.8-flash": {"modalities": {"input": ["text", "image", "video"], "output": ["text"]}, "tool_call": True},
                    "gemini-text-only": {"modalities": {"input": ["text"], "output": ["text"]}, "tool_call": True},
                }
            }
        }
        monkeypatch.setattr(models_dev, "_models_dev_cache", fake_catalog)
        monkeypatch.setattr(models_dev, "_models_dev_cache_time", float("inf"))

        with bind_profile_scope(home):
            # Real unmocked models.dev catalog lookup -> native vs auxiliary
            assert decide_video_input_mode("gemini", "gemini-3.8-flash", {}, allow_network=False) == "native"
            assert decide_video_input_mode(
                "gemini",
                "gemini-3.8-flash",
                {"auxiliary": {"vision": {"provider": "", "model": "auto"}}},
                allow_network=False,
            ) == "native"
            assert decide_video_input_mode("gemini", "gemini-text-only", {}, allow_network=False) == "text"
            # Strict bool override ("false" must not coerce to True)
            assert _lookup_supports_video(
                "gemini",
                "gemini-3.8-flash",
                {"model_overrides": {"google": {"gemini-3.8-flash": {"supports_video": "false"}}}},
                allow_network=False,
            ) is False

            # Real check_video_requirements without mocking _should_use_native_video_fast_path
            with patch("tools.vision_tools._has_aux_vision_client", return_value=False):
                assert check_video_requirements() is True

            # Real website_blocklist blocks raw youtu.be URL before normalization bypasses it
            blocked_res = registry.dispatch(
                "video_analyze",
                {"video_url": "https://youtu.be/dQw4w9WgXcQ", "question": "Summarize"},
            )
            assert isinstance(blocked_res, str)
            assert json.loads(blocked_res)["success"] is False

            # file:// URI with spaces + data:video rejection
            spaced = tmp_path / "my clip.mp4"
            spaced.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
            file_uri_res = registry.dispatch(
                "video_analyze",
                {"video_url": spaced.as_uri(), "question": "q"},
            )
            assert isinstance(file_uri_res, dict) and file_uri_res.get("_multimodal") is True

            data_uri_res = registry.dispatch(
                "video_analyze",
                {"video_url": "data:video/mp4;base64,AAAA", "question": "q"},
            )
            assert isinstance(data_uri_res, str) and json.loads(data_uri_res)["success"] is False

            # config set round-trip for agent.video_input_mode
            from hermes_cli.config import load_config
            set_config_value("agent.video_input_mode", "auxiliary")
            assert load_config()["agent"]["video_input_mode"] == "auxiliary"

            # Canonical YouTube keys + video refusal wording + profile-scoped _repeat_counts
            assert _image_key("https://youtu.be/AbCdEfGhIjK?t=10") == _image_key("https://www.youtube.com/watch?v=AbCdEfGhIjK")
            with patch("tools.vision_tools_history_budget.resolve_repeat_cap", return_value=1):
                ref1, key1 = reserve_embed("https://youtu.be/AbCdEfGhIjK", tool_name="video_analyze", media_label="video")
                assert ref1 is None and key1 is not None
                ref2, key2 = reserve_embed("https://www.youtube.com/watch?v=AbCdEfGhIjK", tool_name="video_analyze", media_label="video")
                assert ref2 is not None and key2 is None
                assert "video_analyze refused: this video" in ref2

    def test_nt_namespace_nul_and_read_blocked_video_guards(self, tmp_path):
        """NT-namespace paths never reach Path.resolve(); NUL bytes return tool_error; blocked .env returns error tuple."""
        import os
        from pathlib import Path
        from tools.vision_tools import _vision_analyze_native
        from tools.vision_tools_native_fast_path import (
            _read_and_encode_video_bounded,
            video_analyze_native as _video_analyze_native,
        )

        resolved_calls: list[str] = []
        orig_resolve = Path.resolve

        def spy_resolve(self, *args, **kwargs):
            resolved_calls.append(str(self))
            return orig_resolve(self, *args, **kwargs)

        nt_unc = r"\\?\UNC\attacker.example\share\clip.mp4"
        with (
            patch("tools.vision_tools_history_budget.resolve_repeat_cap", return_value=3),
            patch.object(Path, "resolve", spy_resolve),
        ):
            r_vid = asyncio.run(_video_analyze_native(nt_unc, "describe"))
            r_img = asyncio.run(_vision_analyze_native(nt_unc, "describe"))
            r_nul = asyncio.run(_video_analyze_native("bad\x00path.mp4", "describe"))

        assert not any("attacker.example" in p for p in resolved_calls)
        assert json.loads(r_vid)["success"] is False
        assert json.loads(r_img)["success"] is False
        assert json.loads(r_nul)["success"] is False

        env_file = tmp_path / ".env"
        env_file.write_bytes(b"SECRET=123\n")
        _sz, data_url, err = _read_and_encode_video_bounded(
            env_file, "video/mp4", max_raw_bytes=1024, max_base64_bytes=2048
        )
        assert data_url is None and err and "Access denied" in err


@pytest.mark.platforms("posix")
def test_read_and_encode_video_bounded_refuses_fifo(tmp_path):
    """POSIX FIFO is rejected immediately via O_NONBLOCK without hanging."""
    import os
    from tools.vision_tools_native_fast_path import _read_and_encode_video_bounded

    fifo = tmp_path / "hang.mp4"
    os.mkfifo(fifo)
    _, data_url, err = _read_and_encode_video_bounded(
        fifo, "video/mp4", max_raw_bytes=1024 * 1024, max_base64_bytes=2 * 1024 * 1024,
        strict_container=True, check_file_safety=False,
    )
    assert data_url is None and err is not None and "regular file" in err.lower()


def test_native_video_security_nul_nt_namespace_and_bmff_magic(tmp_path, caplog):
    """Verify NUL-byte, NT-namespace, ISO BMFF image rejection, UnscopedSecretError fail-closed, allow_network=False, and HX017 logs."""
    import logging
    from agent.secret_scope import UnscopedSecretError
    from tools.vision_tools import _configured_aux_model
    from tools.vision_tools_native_fast_path import (
        _has_video_container_magic,
        _native_tool_result_video,
        video_analyze_native as _video_analyze_native,
    )
    from tools.vision_tools_history_budget import _image_key

    bad_nul = str(tmp_path / "bad\x00.mp4")
    res_nul = json.loads(asyncio.run(_video_analyze_native(bad_nul, "describe")))
    assert res_nul["success"] is False and "null byte" in res_nul["error"].lower()

    res_nt = json.loads(asyncio.run(_video_analyze_native(r"\\?\UNC\evil\share\clip.mp4", "describe")))
    assert res_nt["success"] is False
    assert _image_key(r"\\?\UNC\evil\share\clip.mp4").startswith("nt:")
    assert _image_key(bad_nul).startswith("raw:")

    # ISO BMFF still images (avif/heic) are rejected as video
    assert _has_video_container_magic(b"\x00\x00\x00\x18ftypavif" + b"\x00" * 16) is False
    assert _has_video_container_magic(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 16) is False
    assert _has_video_container_magic(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16) is True

    # _configured_aux_model fails closed on UnscopedSecretError (no os.getenv fallback)
    with patch("tools.vision_tools._cfg_auxiliary", return_value=""), \
         patch("agent.secret_scope.get_secret", side_effect=UnscopedSecretError("unbound")):
        assert _configured_aux_model(("video", "vision"), ("AUXILIARY_VIDEO_MODEL",)) is None

    # _native_tool_result_video never triggers outbound network lookups
    with patch("agent.native_media_routing.decide_video_input_mode", return_value="native") as dec:
        assert _native_tool_result_video("gemini", "gemini-3-pro", {}) is True
        assert dec.call_args.kwargs.get("allow_network") is False

    # HX017: WARNING logs omit raw user path while DEBUG keeps detail
    secret_named = tmp_path / "private_user_secret_name.mp4"
    secret_named.write_bytes(b"<html>not video</html>")
    with caplog.at_level(logging.WARNING, logger="tools.vision_tools"):
        bad_res = json.loads(asyncio.run(_video_analyze_native(str(secret_named), "describe")))
    assert bad_res["success"] is False
    assert all("private_user_secret_name" not in rec.getMessage() for rec in caplog.records if rec.levelno >= logging.WARNING)


@pytest.mark.require_symlinks
def test_open_regular_video_nofollow_refuses_symlinks(tmp_path):
    target = tmp_path / "real.mp4"
    target.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32)
    link = tmp_path / "sym.mp4"
    link.symlink_to(target)
    from tools.vision_tools_native_fast_path import _open_regular_video_nofollow
    fd, st, open_err = _open_regular_video_nofollow(link)
    assert fd is None and st is None and open_err is not None



# ---------------------------------------------------------------------------
# Audio support in video_analyze
# ---------------------------------------------------------------------------


class TestAudioAnalyzeSupport:
    """Audio file support via video_analyze (native fast-path & aux fallback)."""

    @pytest.mark.parametrize(
        "filename, expected_mime",
        [
            ("clip.mp3", "audio/mpeg"),
            ("clip.WAV", "audio/wav"),
            ("clip.m4a", "audio/mp4"),
            ("clip.ogg", "audio/ogg"),
            ("clip.oga", "audio/ogg"),
            ("clip.opus", "audio/ogg"),
            ("clip.flac", "audio/flac"),
            ("clip.aac", "audio/aac"),
            ("clip.aiff", "audio/aiff"),
        ],
    )
    def test_detect_audio_mime_types(self, tmp_path, filename, expected_mime):
        from tools.vision_tools_native_fast_path import _detect_audio_mime_type, _detect_video_or_audio_mime_type

        p = tmp_path / filename
        p.write_bytes(b"\x00" * 8)
        assert _detect_audio_mime_type(p) == expected_mime
        assert _detect_video_or_audio_mime_type(p) == (expected_mime, True)

    def test_native_audio_wav_and_mp3_fast_path(self, tmp_path):
        from tools.vision_tools_native_fast_path import video_analyze_native as _video_analyze_native

        wav = tmp_path / "voice.wav"
        wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32)
        res_wav = asyncio.run(_video_analyze_native(str(wav), "What did they say?"))
        assert res_wav["_multimodal"] is True
        assert res_wav["content"][1]["type"] == "audio"
        assert res_wav["content"][1]["mime_type"] == "audio/wav"
        assert base64.b64decode(res_wav["content"][1]["data"]).startswith(b"RIFF")
        assert res_wav["meta"]["native_audio"] is True

        mp3 = tmp_path / "song.mp3"
        mp3.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 32)
        res_mp3 = asyncio.run(_video_analyze_native(str(mp3), "Transcribe this"))
        assert res_mp3["_multimodal"] is True
        assert res_mp3["content"][1]["type"] == "audio"
        assert res_mp3["content"][1]["mime_type"] == "audio/mpeg"
        assert base64.b64decode(res_mp3["content"][1]["data"]).startswith(b"ID3")
        assert res_mp3["meta"]["native_audio"] is True

    def test_native_audio_rejects_spoofed_bytes(self, tmp_path):
        from tools.vision_tools_native_fast_path import video_analyze_native as _video_analyze_native

        html_as_mp3 = tmp_path / "evil.mp3"
        html_as_mp3.write_bytes(b"<html><body>not audio</body></html>")
        res_html = json.loads(asyncio.run(_video_analyze_native(str(html_as_mp3), "listen")))
        assert res_html["success"] is False

        pdf_as_mp3 = tmp_path / "doc.mp3"
        pdf_as_mp3.write_bytes(b"%PDF-1.7\n1 0 obj\n")
        res_pdf = json.loads(asyncio.run(_video_analyze_native(str(pdf_as_mp3), "listen")))
        assert res_pdf["success"] is False
        assert "recognized audio container" in res_pdf["error"].lower()

    def test_aux_video_analyze_tool_sends_input_audio_part(self, tmp_path):
        mp3 = tmp_path / "note.mp3"
        mp3.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 16)
        captured_kwargs = {}

        async def capture_llm(**kwargs):
            captured_kwargs.update(kwargs)
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = "Heard speech."
            return mock_response

        from tools.vision_tools_native_fast_path import aux_audio_analyze_tool

        with patch("tools.vision_tools.async_call_llm", side_effect=capture_llm):
            with patch("tools.vision_tools.extract_content_or_reasoning", return_value="Heard speech."):
                raw = asyncio.run(aux_audio_analyze_tool(str(mp3), "Transcribe this"))

        assert json.loads(raw)["success"] is True
        part = captured_kwargs["messages"][0]["content"][1]
        assert part["type"] == "input_audio"
        assert part["input_audio"]["format"] == "mp3"
        assert base64.b64decode(part["input_audio"]["data"]).startswith(b"ID3")

    def test_handle_video_analyze_routes_audio_native_vs_aux(self, tmp_path):
        mp3 = tmp_path / "memo.mp3"
        mp3.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 16)

        with patch("tools.vision_tools_native_fast_path.should_use_native_audio_fast_path", return_value=True):
            res_native = asyncio.run(_handle_video_analyze({"video_url": str(mp3), "question": "summarize"}))
        assert res_native["_multimodal"] is True
        assert res_native["meta"]["native_audio"] is True

        with patch("tools.vision_tools_native_fast_path.should_use_native_audio_fast_path", return_value=False):
            with patch("tools.vision_tools_native_fast_path.aux_audio_analyze_tool", new_callable=AsyncMock) as mock_aux:
                mock_aux.return_value = json.dumps({"success": True, "analysis": "ok"})
                asyncio.run(_handle_video_analyze({"video_url": str(mp3), "question": "summarize"}))
                assert "listen to and analyze this audio" in mock_aux.call_args[0][1].lower()

    def test_non_local_backend_reads_audio_via_image_source(self, tmp_path, monkeypatch):
        remote_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00REMOTE-MP3"
        remote_b64 = base64.b64encode(remote_bytes).decode("ascii")
        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))

        import tools.image_source as isrc
        import tools.terminal_tool as tt

        monkeypatch.setattr(tt, "ensure_task_env", lambda *a, **k: None)
        monkeypatch.setattr(
            isrc,
            "_get_active_env",
            lambda task_id: SimpleNamespace(
                execute=lambda cmd, **kw: {"returncode": 0, "output": remote_b64}
            ),
        )
        from tools.vision_tools_native_fast_path import video_analyze_native as _video_analyze_native

        res = asyncio.run(_video_analyze_native("/workspace/voice.mp3", "What is said?", task_id="t1"))
        assert res["_multimodal"] is True
        assert res["content"][1]["type"] == "audio"
        assert res["content"][1]["mime_type"] == "audio/mpeg"
        assert base64.b64decode(res["content"][1]["data"]) == remote_bytes

    def test_schema_documents_audio_formats(self):
        from tools.vision_tools import VIDEO_ANALYZE_SCHEMA

        desc = VIDEO_ANALYZE_SCHEMA["description"].lower()
        for ext in ("mp3", "wav", "m4a", "ogg", "flac"):
            assert ext in desc

    def test_gemini4_routes_video_and_audio_natively(self):
        from agent.native_media_routing import decide_audio_input_mode, decide_video_input_mode
        from tools.vision_tools import _supports_media_in_tool_results

        assert decide_video_input_mode("gemini", "gemini-4-hydrogen", {}, allow_network=False) == "native"
        assert decide_audio_input_mode("gemini", "gemini-4-hydrogen", {}, allow_network=False) == "native"
        # Important #4: Gemini 4.x / gemini-helium / gemini-flash-latest stay enabled in _supports_media_in_tool_results
        assert _supports_media_in_tool_results("gemini", "gemini-helium") is True
        assert _supports_media_in_tool_results("gemini", "gemini-4-neon") is True
        assert _supports_media_in_tool_results("gemini", "gemini-flash-latest") is True
        assert _supports_media_in_tool_results("gemini", "gemini-2.5-flash") is False

    def test_check_vision_and_video_requirements_do_not_cross_contaminate(self):
        import tools.vision_tools as vt

        with (
            patch.object(vt, "_should_use_native_vision_fast_path", return_value=False),
            patch.object(vt, "_has_aux_vision_client", return_value=False),
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=True),
            patch("tools.vision_tools_native_fast_path.should_use_native_audio_fast_path", return_value=True),
        ):
            assert vt.check_vision_requirements() is False
            assert vt.check_video_requirements() is True

        with (
            patch.object(vt, "_has_aux_vision_client", return_value=False),
            patch("tools.vision_tools_native_fast_path.should_use_native_video_fast_path", return_value=False),
            patch("tools.vision_tools_native_fast_path.should_use_native_audio_fast_path", return_value=True),
        ):
            assert vt.check_video_requirements() is True

    def test_nt_namespace_file_uri_blocked_before_path_resolve(self):
        from pathlib import Path
        from tools import image_source as ims
        from tools.vision_tools import _vision_analyze_native
        from tools.vision_tools_native_fast_path import video_analyze_native as _video_analyze_native

        resolved_calls: list[str] = []
        orig_resolve = Path.resolve

        def spy_resolve(self, *args, **kwargs):
            resolved_calls.append(str(self))
            return orig_resolve(self, *args, **kwargs)

        uris = (
            r"\??\UNC\attacker.example\share\pic.png",
            r"file://\??\UNC\attacker.example\share\pic.png",
            r"file:///\??\UNC\attacker.example\share\pic.png",
            r"file:////?/UNC/attacker.example/share/pic.png",
            r"file://\\.\pipe\attacker.example.mp4",
        )
        with patch.object(Path, "resolve", spy_resolve):
            for uri in uris:
                with pytest.raises(ims.SourceUnsafe):
                    asyncio.run(ims.resolve_image_source(uri, ims.ResolveContext()))
                assert json.loads(asyncio.run(_vision_analyze_native(uri, "describe")))["success"] is False
                assert json.loads(asyncio.run(_video_analyze_native(uri, "describe")))["success"] is False
        assert not any("attacker.example" in p or "pipe" in p.lower() for p in resolved_calls)

    def test_mime_parity_wmv_ogv_avif_audio_and_lowercase_m4a(self, tmp_path):
        from tools.image_source import _detect_audio_mime
        from tools.vision_tools_native_fast_path import (
            _detect_video_or_audio_mime_type,
            materialize_media,
            video_analyze_native as _video_analyze_native,
        )

        wmv = tmp_path / "clip.wmv"
        wmv.write_bytes(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c" + b"\x00" * 16)
        assert _detect_video_or_audio_mime_type(wmv) == ("video/wmv", False)
        res_wmv = asyncio.run(_video_analyze_native(str(wmv), "describe"))
        assert res_wmv["_multimodal"] is True
        assert res_wmv["content"][1]["video_url"]["url"].startswith("data:video/wmv;base64,")

        ogv = tmp_path / "clip.ogv"
        ogv.write_bytes(b"OggS" + b"\x00" * 24)
        assert _detect_video_or_audio_mime_type(ogv) == (None, False)

        # AVIF/HEIC still image disguised as .m4a must be rejected on native audio fast-path
        fake_m4a = tmp_path / "photo.m4a"
        fake_m4a.write_bytes(b"\x00\x00\x00\x1cftypavif" + b"\x00" * 16)
        res_fake = json.loads(asyncio.run(_video_analyze_native(str(fake_m4a), "listen")))
        assert res_fake["success"] is False

        # Lowercase ftyp m4a brand is sniffed by image_source._detect_audio_mime
        assert _detect_audio_mime(b"\x00\x00\x00\x18ftypm4a \x00\x00\x00\x00") == "audio/mp4"

        # Aux video_analyze_tool (native_video_exts=False) rejects .flv URL before downloading
        with (
            patch("tools.vision_tools._validate_image_url_async", new_callable=AsyncMock, return_value=True),
            patch("tools.vision_tools_native_fast_path.check_website_access", return_value=None),
            patch("tools.vision_tools._download_media", new_callable=AsyncMock) as mock_dl,
        ):
            with pytest.raises(ValueError, match="Unsupported video format"):
                asyncio.run(materialize_media("https://example.com/clip.flv", None, []))
            mock_dl.assert_not_called()

    def test_uppercase_https_and_data_scheme_handling(self, tmp_path):
        from tools import image_source as ims
        from tools.vision_tools_native_fast_path import materialize_media

        # materialize_media normalizes HTTPS:// before _validate_image_url_async and _download_media
        downloaded_urls: list[str] = []

        async def fake_download(url, dest, *args, **kwargs):
            downloaded_urls.append(url)
            dest.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16)
            return dest

        temp_paths: list = []
        with (
            patch("utils.url_safety.async_is_safe_url", new_callable=AsyncMock, return_value=True),
            patch("tools.vision_tools_native_fast_path.check_website_access", return_value=None),
            patch("tools.vision_tools._download_media", side_effect=fake_download),
        ):
            path = asyncio.run(materialize_media("HTTPS://example.com/clip.mp4", None, temp_paths))
            try:
                assert path.is_file()
                assert downloaded_urls == ["https://example.com/clip.mp4"]
            finally:
                for tp in temp_paths:
                    tp.unlink(missing_ok=True)

        # image_source.resolve_image_source accepts uppercase HTTPS:// and DATA:
        png_bytes = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
        with (
            patch.object(ims, "_http_block_reason", return_value=None),
            patch.object(ims, "_download_to_bytes", new_callable=AsyncMock, return_value=png_bytes) as mock_dl,
        ):
            resolved = asyncio.run(ims.resolve_image_source("HTTPS://example.com/pic.png", ims.ResolveContext()))
            assert resolved.mime == "image/png"
            mock_dl.assert_awaited_once_with("https://example.com/pic.png")

        b64_png = base64.b64encode(png_bytes).decode("ascii")
        resolved_data = asyncio.run(ims.resolve_image_source(f"DATA:image/png;BASE64,{b64_png}", ims.ResolveContext()))
        assert resolved_data.mime == "image/png" and resolved_data.origin == "data"

    def test_supports_media_in_tool_results_gates_gemini_profile_slugs(self):
        from providers.base import ProviderProfile
        from tools.vision_tools import _supports_media_in_tool_results

        for profile in (
            ProviderProfile(
                name="google-ai-ultra",
                base_url="https://generativelanguage.googleapis.com/v1beta",
                supports_vision=True,
                models_dev_id="google",
            ),
            ProviderProfile(
                name="google-ai-ultra-openai",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                supports_vision=True,
            ),
        ):
            with patch("providers.get_provider_profile", return_value=profile):
                assert _supports_media_in_tool_results(profile.name, "gemini-2.5-flash") is False
                assert _supports_media_in_tool_results(profile.name, "gemini-3-flash") is True

    def test_native_video_and_audio_fast_path_forward_api_mode_and_base_url(self):
        from tools.vision_tools_native_fast_path import (
            _native_tool_result_audio,
            _native_tool_result_video,
            should_use_native_audio_fast_path,
            should_use_native_video_fast_path,
        )

        assert _native_tool_result_video("gemini", "gemini-3-pro", {}, api_mode="anthropic_messages") is False
        assert _native_tool_result_audio("gemini", "gemini-3-pro", {}, api_mode="codex_responses") is False

        with (
            patch("agent.auxiliary_client._read_main_provider", return_value="gemini"),
            patch("agent.auxiliary_client._read_main_model", return_value="gemini-3-pro"),
            patch("hermes_cli.config.load_config", return_value={}),
            patch(
                "agent.image_routing._runtime_main",
                side_effect=lambda k: {"api_mode": "anthropic_messages", "base_url": "", "requested_provider": "gemini"}.get(k, ""),
            ),
        ):
            assert should_use_native_video_fast_path() is False
            assert should_use_native_audio_fast_path() is False

    def test_materialize_media_non_local_forwards_parsed_source_and_max_host_bytes(self, tmp_path, monkeypatch):
        from tools.image_source import ResolvedImage
        from tools.vision_tools_native_fast_path import materialize_media

        monkeypatch.setenv("TERMINAL_ENV", "docker")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        captured: dict = {}

        async def fake_resolve(src, ctx, *, permitted=("image",), max_host_bytes=None):
            captured["src"] = src
            captured["permitted"] = permitted
            captured["max_host_bytes"] = max_host_bytes
            return ResolvedImage(data=b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16, mime="video/mp4", origin="container")

        temp_paths: list = []
        with patch("tools.image_source.resolve_image_source", side_effect=fake_resolve):
            out = asyncio.run(
                materialize_media("file:///workspace/my%20clip.mp4", "t1", temp_paths, max_bytes=12345),
            )
            try:
                assert out.is_file()
                assert captured["src"] == "/workspace/my clip.mp4"
                assert captured["max_host_bytes"] == 12345
                assert captured["permitted"] == ("video", "audio")
            finally:
                for tp in temp_paths:
                    tp.unlink(missing_ok=True)

    def test_video_analyze_tool_runs_hosted_read_before_base64_encoding(self, tmp_path):
        clip = tmp_path / "hosted.mp4"
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

        with (
            patch(
                "tools.vision_tools.analyze_video_via_hosted_read",
                new_callable=AsyncMock,
                return_value="Hosted Astra analysis",
            ) as mock_hosted,
            patch(
                "tools.vision_tools_native_fast_path._read_and_encode_video_bounded",
                side_effect=AssertionError("Should not base64-encode before hosted read"),
            ),
        ):
            raw = asyncio.run(video_analyze_tool(str(clip), "Summarize"))

        payload = json.loads(raw)
        assert payload["success"] is True
        assert payload["analysis"] == "Hosted Astra analysis"
        mock_hosted.assert_awaited_once()

    def test_native_video_and_audio_results_include_source_and_honest_persistence_note(self):
        from tools.vision_tools_native_fast_path import (
            _build_native_audio_tool_result,
            _build_native_video_tool_result,
        )

        yt = _build_native_video_tool_result(
            "https://youtu.be/dQw4w9WgXcQ",
            "What happens?",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            native_youtube=True,
        )
        assert "https://www.youtube.com/watch?v=dQw4w9WgXcQ" in yt["content"][0]["text"]
        assert "not retained in saved history" in yt["content"][0]["text"]

        vid = _build_native_video_tool_result(
            "/tmp/clip.mp4", "Describe", "data:video/mp4;base64,AA==", video_size_bytes=1024,
        )
        assert "/tmp/clip.mp4" in vid["content"][0]["text"]
        assert "not retained in saved history" in vid["content"][0]["text"]

        aud = _build_native_audio_tool_result(
            "/tmp/voice.wav", "Transcribe", "audio/wav", "AA==", audio_size_bytes=512,
        )
        assert "/tmp/voice.wav" in aud["content"][0]["text"]
        assert "not retained in saved history" in aud["content"][0]["text"]


def test_roast_v5_video_analyze_validation_mismatch_gate_retry_and_zero_copy(tmp_path):
    """H1.3, E5.1+H3.3, E4.5, H4.6, schema parity."""
    from tools.builtin.files.tool import READ_FILE_SCHEMA
    from tools.vision_tools import VIDEO_ANALYZE_SCHEMA
    from tools.vision_tools_native_fast_path import (
        _is_audio_source_hint,
        _read_and_encode_video_bounded,
        _unsupported_media_format,
        materialize_media,
        video_analyze_native,
    )

    # H1.3: Non-string video_url returns structured tool_error instead of raising AttributeError
    assert _is_audio_source_hint(12345) is False  # type: ignore[arg-type]
    bad = json.loads(asyncio.run(_handle_video_analyze({"video_url": 12345, "question": "q"})))
    assert bad["success"] is False
    assert "non-empty string" in bad["error"].lower()

    # E5.1+H3.3: Resolved modality flip re-checks fast-path gate + audio wording in unsupported error
    assert "Unsupported audio format" in _unsupported_media_format(".xyz", media_label="audio")
    wav = tmp_path / "flipped.wav"
    wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16)
    with (
        patch("tools.vision_tools_native_fast_path.materialize_media", new_callable=AsyncMock, return_value=wav),
        patch("tools.vision_tools_native_fast_path.should_use_native_audio_fast_path", return_value=False) as gate,
    ):
        flip_res = json.loads(asyncio.run(video_analyze_native("https://example.com/stream", "listen")))
    gate.assert_called_once()
    assert flip_res["success"] is False
    assert "audio" in flip_res["error"].lower()

    # E4.5: materialize_media passes retry_all=False to _download_media
    dl_kwargs: dict = {}

    async def fake_dl(url, dest, *args, **kwargs):
        dl_kwargs.update(kwargs)
        dest.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 16)
        return dest

    temps: list = []
    with (
        patch("utils.url_safety.async_is_safe_url", new_callable=AsyncMock, return_value=True),
        patch("tools.vision_tools_native_fast_path.check_website_access", return_value=None),
        patch("tools.vision_tools._download_media", side_effect=fake_dl),
    ):
        asyncio.run(materialize_media("https://example.com/clip.mp4", None, temps))
    for tp in temps:
        tp.unlink(missing_ok=True)
    assert dl_kwargs.get("retry_all") is False

    # H4.6: as_data_url=False returns raw base64 without data: prefix
    sz, b64_raw, err = _read_and_encode_video_bounded(
        wav, "audio/wav", max_raw_bytes=1024, max_base64_bytes=4096,
        strict_container=True, check_file_safety=False, is_audio=True, as_data_url=False,
    )
    assert err is None and sz == len(wav.read_bytes())
    assert b64_raw is not None and not b64_raw.startswith("data:")
    assert base64.b64decode(b64_raw).startswith(b"RIFF")

    # Schemas document YouTube, native vs aux caps, full extensions, and native unpaginated PDF
    vdesc = VIDEO_ANALYZE_SCHEMA["description"].lower()
    assert "youtube" in vdesc and "15 mib" in vdesc and "50 mb" in vdesc
    for ext in ("m4v", "mpg", "3gp", "flv", "wmv", "oga", "opus", "aif"):
        assert ext in vdesc
    assert "attach natively" in READ_FILE_SCHEMA["description"].lower()
