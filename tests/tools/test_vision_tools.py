"""Tests for tools/vision_tools.py — URL validation, type hints, error logging."""

import asyncio
import base64
import json
import logging
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tools.vision_tools import (
    _validate_image_url_async,
    _handle_vision_analyze,
    _determine_mime_type,
    _image_to_base64_data_url,
    _resize_image_for_vision,
    _image_exceeds_dimension,
    _EMBED_MAX_DIMENSION,
    _is_image_size_error,
    _MAX_BASE64_BYTES,
    vision_analyze_tool,
    check_vision_requirements,
)

# A minimal but STRUCTURALLY VALID 1x1 RGB PNG (passes PIL verify/decode).
# The proactive corrupt-image gates (salvaged #53307/#76896) now reject
# magic-bytes-only fakes, so fixtures must be real images. Trailing padding
# after IEND is ignored by decoders, letting size-sensitive tests keep
# inflating fixtures with zero bytes.
VALID_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc```\x00\x00"
    b"\x00\x04\x00\x01\xf6\x178U\x00\x00\x00\x00IEND\xaeB`\x82"
)


_RESOLVES = [(2, 1, 6, "", ("93.184.216.34", 0))]


# ---------------------------------------------------------------------------
# _validate_image_url_async — shape check + SSRF gate on the live download path
# ---------------------------------------------------------------------------


def _validate(url) -> bool:
    return asyncio.run(_validate_image_url_async(url))


class TestValidateImageUrl:
    """URL validation on the live (async) download path: urlparse-based netloc check + SSRF."""

    def test_accepts_valid_http_and_https_urls(self):
        with patch("utils.url_safety.socket.getaddrinfo", return_value=_RESOLVES):
            assert _validate("https://example.com/image.jpg") is True
            assert _validate("http://cdn.example.org/photo.png") is True
            # CDN endpoints that redirect to images should still pass.
            assert _validate("https://cdn.example.com/abcdef123") is True
            assert _validate("https://img.example.com/pic?w=200&h=200") is True
            assert _validate("http://example.com:8080/image.png") is True
            assert _validate("https://example.com/") is True

    def test_localhost_url_blocked_by_ssrf(self):
        """localhost / loopback URLs are blocked by SSRF protection."""
        assert _validate("http://localhost:8080/image.png") is False
        assert _validate("http://127.0.0.1/image.png") is False

    def test_rejects_malformed_and_non_string_inputs(self):
        # http:// alone has no network location — urlparse catches this.
        assert _validate("http://") is False
        assert _validate("https://") is False
        assert _validate("http:") is False
        assert _validate("") is False
        assert _validate("   ") is False
        assert _validate(None) is False
        assert _validate(12345) is False
        assert _validate(True) is False
        assert _validate(["https://example.com"]) is False


# ---------------------------------------------------------------------------
# _determine_mime_type
# ---------------------------------------------------------------------------


class TestDetermineMimeType:
    def test_extension_maps_to_mime_type(self):
        assert _determine_mime_type(Path("photo.jpg")) == "image/jpeg"
        assert _determine_mime_type(Path("photo.jpeg")) == "image/jpeg"
        assert _determine_mime_type(Path("screenshot.png")) == "image/png"
        assert _determine_mime_type(Path("anim.gif")) == "image/gif"
        assert _determine_mime_type(Path("modern.webp")) == "image/webp"
        # Unknown extensions fall back to JPEG.
        assert _determine_mime_type(Path("file.xyz")) == "image/jpeg"


# ---------------------------------------------------------------------------
# _image_to_base64_data_url
# ---------------------------------------------------------------------------


class TestImageToBase64DataUrl:
    def test_returns_data_url_with_detected_or_given_mime(self, tmp_path):
        img = tmp_path / "test.png"
        img.write_bytes(VALID_PNG + b"\x00" * 8)
        assert _image_to_base64_data_url(img).startswith("data:image/png;base64,")

        other = tmp_path / "test.bin"
        other.write_bytes(b"\x00" * 16)
        result = _image_to_base64_data_url(other, mime_type="image/webp")
        assert result.startswith("data:image/webp;base64,")

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            _image_to_base64_data_url(tmp_path / "nonexistent.png")

    def test_label_follows_bytes_not_the_hint(self, tmp_path):
        """A JPEG handed in as image/png (browser screenshot paths) must be labelled image/jpeg."""
        Image = pytest.importorskip("PIL.Image")
        jpg = tmp_path / "shot.png"
        Image.new("RGB", (8, 8), "red").save(jpg, format="JPEG")
        assert _image_to_base64_data_url(jpg, mime_type="image/png").startswith("data:image/jpeg;base64,")
        assert _resize_image_for_vision(jpg, mime_type="image/png").startswith("data:image/jpeg;base64,")


# ---------------------------------------------------------------------------
# _handle_vision_analyze — type signature & behavior
# ---------------------------------------------------------------------------


class TestHandleVisionAnalyze:
    """Verify _handle_vision_analyze returns an Awaitable and builds correct prompt."""



    @pytest.mark.asyncio
    async def test_model_resolution_config_then_env_then_default(self):
        """config.yaml auxiliary.vision.model wins; then AUXILIARY_VISION_MODEL;
        then None, letting the centralized call_llm router pick the default."""

        async def resolve(config=None, env_model=None):
            with ExitStack() as st:
                mock_tool = st.enter_context(
                    patch("tools.vision_tools.vision_analyze_tool", new_callable=AsyncMock)
                )
                st.enter_context(patch(
                    "tools.vision_tools._should_use_native_vision_fast_path",
                    return_value=False,
                ))
                st.enter_context(patch.dict(os.environ, {}, clear=False))
                if config is not None:
                    st.enter_context(patch(
                        "hermes_cli.config.load_config", return_value=config,
                    ))
                if env_model is None:
                    os.environ.pop("AUXILIARY_VISION_MODEL", None)
                else:
                    os.environ["AUXILIARY_VISION_MODEL"] = env_model
                mock_tool.return_value = json.dumps({"result": "ok"})
                await _handle_vision_analyze(
                    {"image_url": "https://example.com/img.png", "question": "test"}
                )
                return mock_tool.call_args[0][2]  # third positional arg

        assert await resolve(env_model="custom/model-v1") == "custom/model-v1"
        assert await resolve() is None
        assert await resolve(
            config={"auxiliary": {"vision": {"model": "qwen3.7-plus"}}},
            env_model="env-model",
        ) == "qwen3.7-plus"
        assert await resolve(
            config={"auxiliary": {"vision": {}}}, env_model="fallback-model",
        ) == "fallback-model"


# ---------------------------------------------------------------------------
# Error logging with exc_info — verify tracebacks are logged
# ---------------------------------------------------------------------------


class TestErrorLoggingExcInfo:
    """Verify that exc_info=True is used in error/warning log calls."""

    @pytest.mark.asyncio
    async def test_cleanup_error_logs_exc_info(self, tmp_path, caplog):
        """Temp file cleanup failure should log warning with exc_info."""
        # A data: URL resolves to bytes without any network, materializes to a
        # vision temp file, then the analysis runs — exercising the temp-cleanup
        # path in the finally block. A tiny valid JPEG (magic bytes) passes the
        # resolver's magic-byte sniff.
        jpeg_b64 = base64.b64encode(b"\xff\xd8\xff" + b"\x00" * 32).decode("ascii")
        data_url = f"data:image/jpeg;base64,{jpeg_b64}"

        with (
            patch(
                "tools.vision_tools._image_to_base64_data_url",
                return_value="data:image/jpeg;base64,abc",
            ),
            caplog.at_level(logging.WARNING, logger="tools.vision_tools"),
        ):
            mock_response = MagicMock()
            mock_choice = MagicMock()
            mock_choice.message.content = "A test image description"
            mock_response.choices = [mock_choice]

            with (
                patch("tools.vision_tools.async_call_llm", new_callable=AsyncMock, return_value=mock_response),
            ):
                # Make unlink fail to trigger the cleanup warning.
                def failing_unlink(self, *args, **kwargs):
                    raise PermissionError("no permission")

                with patch.object(Path, "unlink", failing_unlink):
                    await vision_analyze_tool(data_url, "describe", "test/model")

            warning_records = [
                r
                for r in caplog.records
                if r.levelno == logging.WARNING
                and "temporary file" in r.getMessage().lower()
            ]
            assert len(warning_records) >= 1
            assert warning_records[0].exc_info is not None


class TestVisionConfig:
    @pytest.mark.asyncio
    async def test_temperature_and_timeout_come_from_config_with_defaults(self, tmp_path):
        img = tmp_path / "test.png"
        img.write_bytes(VALID_PNG + b"\x00" * 8)

        async def call_with(config):
            mock_response = MagicMock()
            mock_choice = MagicMock()
            mock_choice.message.content = "Configured image analysis"
            mock_response.choices = [mock_choice]

            with (
                patch("hermes_cli.config.load_config", return_value=config),
                patch(
                    "tools.vision_tools._image_to_base64_data_url",
                    return_value="data:image/png;base64,abc",
                ),
                patch(
                    "tools.vision_tools.async_call_llm",
                    new_callable=AsyncMock,
                    return_value=mock_response,
                ) as mock_llm,
            ):
                result = json.loads(
                    await vision_analyze_tool(str(img), "describe this", "test/model")
                )
            assert result["success"] is True
            return mock_llm.await_args.kwargs

        kwargs = await call_with(
            {"auxiliary": {"vision": {"temperature": 1, "timeout": 77}}}
        )
        assert kwargs["temperature"] == 1.0
        assert kwargs["timeout"] == 77.0
        # No hardcoded output cap — the aux client omits max_tokens so the
        # provider uses its full output budget (max-tokens-knob policy).
        assert "max_tokens" not in kwargs

        # Omitted values fall back to the built-in defaults.
        kwargs = await call_with({"auxiliary": {"vision": {}}})
        assert kwargs["temperature"] == 0.1
        assert kwargs["timeout"] == 120.0
        assert "max_tokens" not in kwargs

        # Even an explicit auxiliary.vision.max_tokens config entry must NOT
        # be forwarded: user-facing max_tokens knobs are policy-prohibited.
        kwargs = await call_with({"auxiliary": {"vision": {"max_tokens": 8000}}})
        assert "max_tokens" not in kwargs
        assert kwargs["temperature"] == 0.1
        assert kwargs["timeout"] == 120.0


class TestVisionSafetyGuards:
    @pytest.mark.asyncio
    async def test_local_non_image_file_rejected_before_llm_call(self, tmp_path):
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP-SECRET=1\n", encoding="utf-8")

        with patch("tools.vision_tools.async_call_llm", new_callable=AsyncMock) as mock_llm:
            result = json.loads(await vision_analyze_tool(str(secret), "extract text"))

        assert result["success"] is False
        # The unified resolver's magic-byte sniff rejects non-images.
        assert "not a recognized image" in result["error"]
        mock_llm.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_local_env_file_blocked_via_read_guard(self, tmp_path):
        """A .env file must be blocked even if given an image-like path.

        Mirrors the video_analyze_tool regression: the local-file branch
        must route through agent.file_safety.raise_if_read_blocked before
        vision_analyze_tool ever opens the file, not rely solely on the
        magic-byte mime check as an accidental side effect.
        """
        secret = tmp_path / ".env"
        secret.write_text("OPENAI_API_KEY=sk-super-secret\n", encoding="utf-8")

        with patch("tools.vision_tools.async_call_llm", new_callable=AsyncMock) as mock_llm:
            result = json.loads(await vision_analyze_tool(str(secret), "extract text"))

        assert result["success"] is False
        assert "secret-bearing environment file" in result["error"]
        mock_llm.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_native_fast_path_local_env_file_blocked_via_read_guard(self, tmp_path):
        """Same read guard must apply to the native vision fast path."""
        from tools.vision_tools import _vision_analyze_native

        secret = tmp_path / ".env"
        secret.write_text("OPENAI_API_KEY=sk-super-secret\n", encoding="utf-8")

        result = json.loads(await _vision_analyze_native(str(secret), "extract text"))

        assert result["success"] is False
        assert "secret-bearing environment file" in result["error"]

    @pytest.mark.asyncio
    async def test_blocked_remote_url_short_circuits_before_download(self):
        blocked = {
            "host": "blocked.test",
            "rule": "blocked.test",
            "source": "config",
            "message": "Blocked by website policy",
        }

        with (
            patch("tools.website_policy.check_website_access", return_value=blocked),
            patch("utils.url_safety.is_safe_url", return_value=True),
            patch("tools.vision_tools._download_image", new_callable=AsyncMock) as mock_download,
        ):
            result = json.loads(await vision_analyze_tool("https://blocked.test/cat.png", "describe"))

        assert result["success"] is False
        assert "Blocked by website policy" in result["error"]
        mock_download.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_download_blocks_redirected_final_url(self, tmp_path):
        from tools.vision_tools import _download_image

        def fake_check(url):
            if url == "https://allowed.test/cat.png":
                return None
            if url == "https://blocked.test/final.png":
                return {
                    "host": "blocked.test",
                    "rule": "blocked.test",
                    "source": "config",
                    "message": "Blocked by website policy",
                }
            raise AssertionError(f"unexpected URL checked: {url}")

        class _FakeStreamResponse:
            url = "https://blocked.test/final.png"
            headers = {"content-length": "24"}

            def raise_for_status(self):
                return None

            async def aiter_bytes(self):
                yield VALID_PNG + b"\x00" * 16

        class _FakeAsyncStream:
            def __init__(self, response):
                self.response = response

            async def __aenter__(self):
                return self.response

            async def __aexit__(self, exc_type, exc, tb):
                return False

        with (
            patch("tools.vision_tools.check_website_access", side_effect=fake_check),
            patch("tools.vision_tools.httpx.AsyncClient") as mock_client_cls,
            pytest.raises(PermissionError, match="Blocked by website policy"),
        ):
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.stream.return_value = _FakeAsyncStream(_FakeStreamResponse())
            mock_client_cls.return_value = mock_client

            await _download_image(
                "https://allowed.test/cat.png", tmp_path / "cat.png", max_retries=1
            )

        assert not (tmp_path / "cat.png").exists()

    @pytest.mark.asyncio
    async def test_download_enforces_size_cap_while_streaming(self, tmp_path):
        """Streaming download rejects oversize payloads chunk-by-chunk and cleans up."""
        from tools.vision_tools import _download_image

        class _FakeStreamResponse:
            url = "https://example.com/big.png"
            headers = {}

            def raise_for_status(self):
                return None

            async def aiter_bytes(self):
                yield b"12345"
                yield b"678901"

        class _FakeAsyncStream:
            def __init__(self, response):
                self.response = response

            async def __aenter__(self):
                return self.response

            async def __aexit__(self, exc_type, exc, tb):
                return False

        with (
            patch("tools.vision_tools._VISION_MAX_DOWNLOAD_BYTES", 10),
            patch("tools.vision_tools.check_website_access", return_value=None),
            patch("tools.vision_tools.httpx.AsyncClient") as mock_client_cls,
            pytest.raises(ValueError, match="Image too large"),
        ):
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.stream.return_value = _FakeAsyncStream(_FakeStreamResponse())
            mock_client_cls.return_value = mock_client

            await _download_image(
                "https://example.com/big.png", tmp_path / "big.png", max_retries=1
            )

        assert not (tmp_path / "big.png").exists()
        assert not list(tmp_path.glob(".big.png.*.tmp"))

    @pytest.mark.asyncio
    async def test_download_ignores_malformed_content_length(self, tmp_path):
        """Malformed Content-Length is ignored; streaming size cap still works."""
        from tools.vision_tools import _download_image

        body = VALID_PNG + b"\x00" * 16
        dest = tmp_path / "cat.png"

        class _FakeStreamResponse:
            url = "https://example.com/cat.png"
            headers = {"content-length": "not-a-number"}

            def raise_for_status(self):
                return None

            async def aiter_bytes(self):
                yield body[:4]
                yield body[4:]

        class _FakeAsyncStream:
            def __init__(self, response):
                self.response = response

            async def __aenter__(self):
                return self.response

            async def __aexit__(self, exc_type, exc, tb):
                return False

        with (
            patch("tools.vision_tools.check_website_access", return_value=None),
            patch("tools.vision_tools.httpx.AsyncClient") as mock_client_cls,
        ):
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client.stream.return_value = _FakeAsyncStream(_FakeStreamResponse())
            mock_client_cls.return_value = mock_client

            await _download_image("https://example.com/cat.png", dest, max_retries=1)

        assert dest.read_bytes() == body


# ---------------------------------------------------------------------------
# check_vision_requirements
# ---------------------------------------------------------------------------


class TestVisionRequirements:
    def test_check_requirements_accepts_codex_auth(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        (tmp_path / "auth.json").write_text(
            '{"active_provider":"openai-codex","providers":{"openai-codex":{"tokens":{"access_token":"codex-access-token","refresh_token":"codex-refresh-token"}}}}'
        )
        # config.yaml must reference the codex provider so vision auto-detect
        # falls back to the active provider via _read_main_provider().
        (tmp_path / "config.yaml").write_text(
            'model:\n  default: gpt-4o\n  provider: openai-codex\n'
        )
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        assert check_vision_requirements() is True

    def test_resolver_crash_propagates_instead_of_reading_as_unconfigured(self, monkeypatch):
        """The gate must not swallow resolver exceptions into False: the registry owns the
        verdict and logs the traceback, so users can tell "misconfigured" from "crashed" (#87950)."""
        import agent.auxiliary_client as aux

        def _boom(**kw):
            raise RuntimeError("named custom provider lookup failed")

        monkeypatch.setattr(aux, "resolve_vision_provider_client", _boom)
        with pytest.raises(RuntimeError, match="lookup failed"):
            check_vision_requirements()


# ---------------------------------------------------------------------------
# Local path forms: tilde expansion and file:// URIs
# ---------------------------------------------------------------------------


class TestLocalPathForms:
    """Verify ~/path and file:// URIs resolve as local files."""

    @pytest.mark.asyncio
    async def test_tilde_path_expanded_to_local_file(self, tmp_path, monkeypatch):
        # Create a fake image file under a fake home directory
        fake_home = tmp_path / "fakehome"
        fake_home.mkdir()
        img = fake_home / "test_image.png"
        img.write_bytes(VALID_PNG + b"\x00" * 8)

        # Windows expanduser() prefers USERPROFILE over HOME; POSIX uses HOME.
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "A test image"
        mock_response.choices = [mock_choice]

        with (
            patch(
                "tools.vision_tools._image_to_base64_data_url",
                return_value="data:image/png;base64,abc",
            ),
            patch(
                "tools.vision_tools.async_call_llm",
                new_callable=AsyncMock,
                return_value=mock_response,
            ),
        ):
            data = json.loads(await vision_analyze_tool(
                "~/test_image.png", "describe this", "test/model"
            ))
            assert data["success"] is True
            assert data["analysis"] == "A test image"

        # A tilde path that doesn't resolve to a real file fails gracefully.
        data = json.loads(await vision_analyze_tool(
            "~/nonexistent.png", "describe this", "test/model"
        ))
        assert data["success"] is False

    @pytest.mark.asyncio
    async def test_file_uri_resolved_as_local_path(self, tmp_path):
        img = tmp_path / "photo.png"
        img.write_bytes(VALID_PNG + b"\x00" * 8)

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "A test image"
        mock_response.choices = [mock_choice]

        with (
            patch(
                "tools.vision_tools._image_to_base64_data_url",
                return_value="data:image/png;base64,abc",
            ),
            patch(
                "tools.vision_tools.async_call_llm",
                new_callable=AsyncMock,
                return_value=mock_response,
            ),
        ):
            data = json.loads(await vision_analyze_tool(
                f"file://{img}", "describe this", "test/model"
            ))
            assert data["success"] is True

        # file:// pointing to a missing file fails gracefully.
        data = json.loads(await vision_analyze_tool(
            f"file://{tmp_path}/nonexistent.png", "describe this", "test/model"
        ))
        assert data["success"] is False


# ---------------------------------------------------------------------------
# Base64 size pre-flight check
# ---------------------------------------------------------------------------


class TestBase64SizeLimit:
    """Verify that oversized images are rejected before hitting the API."""

    @pytest.mark.asyncio
    async def test_oversized_rejected_before_api_call_small_passes(self, tmp_path):
        img = tmp_path / "huge.png"
        img.write_bytes(VALID_PNG + b"\x00" * (4 * 1024 * 1024))

        # Patch the hard limit to a small value so the test runs fast, and pin
        # the resize target above it so the auto-resize can't legitimately
        # shrink the (now decodable) fixture under the limit — this test
        # isolates the pre-flight size REJECTION, not the resize recovery.
        with patch("tools.vision_tools._MAX_BASE64_BYTES", 1000), \
             patch("tools.vision_tools._resize_image_for_vision",
                   side_effect=lambda p, *a, **k: "data:image/png;base64," +
                   base64.b64encode(Path(p).read_bytes()).decode("ascii")), \
             patch("tools.vision_tools.async_call_llm", new_callable=AsyncMock) as mock_llm:
            result = json.loads(await vision_analyze_tool(str(img), "describe this"))

        assert result["success"] is False
        assert "too large" in result["error"].lower()
        mock_llm.assert_not_awaited()

        # An image well under the limit passes the size check.
        small = tmp_path / "small.png"
        small.write_bytes(VALID_PNG + b"\x00" * 64)

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Small image"
        mock_response.choices = [mock_choice]

        with patch(
            "tools.vision_tools.async_call_llm",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            result = json.loads(
                await vision_analyze_tool(str(small), "describe this", "test/model")
            )

        assert result["success"] is True


# ---------------------------------------------------------------------------
# Error classification for 400 responses
# ---------------------------------------------------------------------------


class TestErrorClassification:
    """Verify that API 400 errors produce actionable guidance."""

    @pytest.mark.asyncio
    async def test_invalid_request_error_gives_image_guidance(self, tmp_path):
        """An invalid_request_error from the API should mention image size/format."""
        img = tmp_path / "test.png"
        img.write_bytes(VALID_PNG + b"\x00" * 8)

        api_error = Exception(
            "Error code: 400 - {'type': 'error', 'error': "
            "{'type': 'invalid_request_error', 'message': 'Invalid request data'}}"
        )

        with (
            patch(
                "tools.vision_tools._image_to_base64_data_url",
                return_value="data:image/png;base64,abc",
            ),
            patch(
                "tools.vision_tools.async_call_llm",
                new_callable=AsyncMock,
                side_effect=api_error,
            ),
        ):
            result = json.loads(await vision_analyze_tool(str(img), "describe", "test/model"))

        assert result["success"] is False
        assert "rejected the image" in result["analysis"].lower()
        assert "smaller" in result["analysis"].lower()




# ---------------------------------------------------------------------------
# _resize_image_for_vision — auto-resize oversized images
# ---------------------------------------------------------------------------


class TestResizeImageForVision:
    """Tests for the auto-resize function."""

    def test_small_image_returned_as_is(self, tmp_path):
        """Images under the limit should be returned unchanged."""
        # Create a small 10x10 red PNG
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not installed")
        img = Image.new("RGB", (10, 10), (255, 0, 0))
        path = tmp_path / "small.png"
        img.save(path, "PNG")

        result = _resize_image_for_vision(path, mime_type="image/png")
        assert result.startswith("data:image/png;base64,")
        assert len(result) < _MAX_BASE64_BYTES


    def test_no_pillow_returns_original(self, tmp_path):
        """Without Pillow, oversized images should be returned as-is."""
        # Create a dummy file
        path = tmp_path / "test.png"
        # Write enough bytes to exceed a tiny limit
        path.write_bytes(VALID_PNG + b"\x00" * 1000)

        with patch("tools.vision_tools._image_to_base64_data_url") as mock_b64:
            # Simulate a large base64 result
            mock_b64.return_value = "data:image/png;base64," + "A" * 200
            with patch.dict("sys.modules", {"PIL": None, "PIL.Image": None}):
                result = _resize_image_for_vision(path, max_base64_bytes=100)
                # Should return the original (oversized) data url
                assert len(result) > 100

    def test_force_jpeg_keeps_resolution_of_dense_png(self, tmp_path):
        """A dense PNG over the byte cap shrinks via JPEG quality, not halving.

        PNG has no quality ladder — before force_jpeg, the only shrink lever
        for a text-dense screenshot was halving dimensions (1568px → ~784px),
        destroying text legibility (#92699 follow-up). With force_jpeg the
        quality ladder absorbs the byte pressure and resolution survives.
        """
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not installed")
        import base64 as _b64
        import random
        from io import BytesIO

        # Photo-like PNG at exactly the long-edge cap: a gradient with
        # low-amplitude noise defeats PNG's lossless filters (no exact
        # repeats → >256KB) but JPEG's DCT quantization absorbs it easily —
        # the realistic screenshot shape, unlike pure noise which no codec
        # can fit in-budget at full resolution.
        rng = random.Random(42)
        img = Image.new("RGB", (1568, 900))
        img.putdata([
            (
                min(255, (x * 255) // 1568 + rng.randrange(12)),
                min(255, (y * 255) // 900 + rng.randrange(12)),
                min(255, ((x + y) * 255) // 2468 + rng.randrange(12)),
            )
            for y in range(900)
            for x in range(1568)
        ])
        path = tmp_path / "dense.png"
        img.save(path, "PNG")

        budget = 256 * 1024
        result = _resize_image_for_vision(
            path, mime_type="image/png",
            max_base64_bytes=budget, max_dimension=1568,
            force_jpeg=True,
        )
        assert result.startswith("data:image/jpeg;base64,")
        assert len(result) <= budget
        with Image.open(BytesIO(_b64.b64decode(result.partition(",")[2]))) as out:
            # Resolution preserved (the PNG path would have halved to 784px).
            assert max(out.size) == 1568

    def test_force_jpeg_leaves_small_png_untouched(self, tmp_path):
        """Under-cap images skip the resize entirely — still PNG."""
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not installed")
        img = Image.new("RGB", (10, 10), (0, 255, 0))
        path = tmp_path / "tiny.png"
        img.save(path, "PNG")

        result = _resize_image_for_vision(
            path, mime_type="image/png",
            max_base64_bytes=256 * 1024, max_dimension=1568,
            force_jpeg=True,
        )
        assert result.startswith("data:image/png;base64,")

    def test_force_jpeg_handles_alpha_and_exotic_modes(self, tmp_path):
        """RGBA/LA/P PNGs must convert cleanly — JPEG can't encode alpha.

        force_jpeg newly routes PNG inputs to the JPEG encoder, so modes
        JPEG can't save (LA grayscale+alpha especially) must be normalized
        to RGB instead of crashing img.save().
        """
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not installed")
        import random

        rng = random.Random(7)
        for mode, size in (("RGBA", (600, 400)), ("LA", (600, 400)), ("P", (600, 400))):
            img = Image.new(mode, size)
            # Noise so the PNG exceeds a tiny budget and the resize fires.
            if mode == "P":
                img.putpalette([i % 256 for i in range(768)])
                img.putdata([rng.randrange(256) for _ in range(size[0] * size[1])])
            else:
                bands = len(img.getbands())
                img.putdata([
                    tuple(rng.randrange(256) for _ in range(bands))
                    for _ in range(size[0] * size[1])
                ])
            path = tmp_path / f"img_{mode}.png"
            img.save(path, "PNG")

            result = _resize_image_for_vision(
                path, mime_type="image/png",
                max_base64_bytes=16 * 1024, max_dimension=1568,
                force_jpeg=True,
            )
            assert result.startswith("data:image/jpeg;base64,"), mode


class TestAlphaCompositingForJpeg:
    """Alpha-bearing images resized to JPEG must composite transparency, not strip it.

    Regression guard for the RGBA->JPEG alpha-strip bug: bare ``img.convert("RGB")``
    discarded the alpha channel, turning unpremultiplied low-alpha WebGL halos
    (e.g. ``alpha=8``) into 100%-opacity hard-edged disks and making dark/light
    transparent graphics lose contrast.
    """

    @staticmethod
    def _decode_data_url(data_url: str):
        from io import BytesIO
        from PIL import Image
        assert data_url.startswith("data:image/jpeg;base64,")
        raw = base64.b64decode(data_url.partition(",")[2])
        return Image.open(BytesIO(raw))

    def test_webgl_low_alpha_halo_composited_not_blown_out(self, tmp_path):
        """Low-alpha unpremultiplied glow pixels stay faint on black instead of blowing out."""
        Image = pytest.importorskip("PIL.Image")
        from PIL import ImageDraw
        from tools.vision_tools import _flatten_alpha_for_jpeg

        # Simulate WebGL canvas.toDataURL(): (0,0,0,0) empty space, bright core,
        # and wide low-alpha halo (a=8 -> ~3% opacity, unpremultiplied neon green).
        img = Image.new("RGBA", (1800, 900), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([100, 100, 700, 800], fill=(40, 255, 80, 8))
        draw.ellipse([900, 250, 1500, 650], fill=(255, 220, 140, 240))

        flat = _flatten_alpha_for_jpeg(img)
        assert flat.mode == "RGB"
        # Empty space stays black; bright core stays bright; low-alpha halo stays faint (~1..10, NOT 255!).
        assert flat.getpixel((10, 10)) == (0, 0, 0)
        halo_px = flat.getpixel((400, 450))
        assert max(halo_px) <= 12, f"low-alpha halo blew out to {halo_px}"
        core_px = flat.getpixel((1200, 450))
        assert core_px[0] >= 220 and core_px[1] >= 190

        # End-to-end through _resize_image_for_vision(force_jpeg=True) (>1568px triggers resize).
        path = tmp_path / "webgl_glow.png"
        img.save(path, "PNG")
        data_url = _resize_image_for_vision(
            path, mime_type="image/png",
            max_base64_bytes=256 * 1024, max_dimension=1568, force_jpeg=True,
        )
        out = self._decode_data_url(data_url)
        assert max(out.size) <= 1568
        # In the downscaled JPEG, the halo region (centered at x=200, y=225) must remain dark,
        # not blown out to neon green (40, 255, 80) as bare convert("RGB") produced.
        halo_jpeg = out.getpixel((out.width * 400 // 1800, out.height * 450 // 900))
        assert max(halo_jpeg) <= 20, f"JPEG halo blew out: {halo_jpeg}"
        core_jpeg = out.getpixel((out.width * 1200 // 1800, out.height * 450 // 900))
        assert core_jpeg[0] >= 200

    def test_dark_text_on_transparent_composites_onto_white(self, tmp_path):
        """Dark ink/diagrams on transparent background composite onto white for full contrast."""
        Image = pytest.importorskip("PIL.Image")
        from PIL import ImageDraw

        img = Image.new("RGBA", (1800, 600), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([200, 150, 1600, 450], fill=(10, 10, 15, 255))
        path = tmp_path / "dark_text.png"
        img.save(path, "PNG")

        data_url = _resize_image_for_vision(
            path, mime_type="image/png",
            max_base64_bytes=256 * 1024, max_dimension=1568, force_jpeg=True,
        )
        out = self._decode_data_url(data_url)
        bg_px = out.getpixel((10, 10))
        ink_px = out.getpixel((out.width // 2, out.height // 2))
        assert min(bg_px) >= 240, f"expected white backdrop for dark text, got {bg_px}"
        assert max(ink_px) <= 30, f"expected crisp dark ink, got {ink_px}"

    def test_bright_text_on_transparent_composites_onto_black(self, tmp_path):
        """White/light icons or text on transparent background composite onto black."""
        Image = pytest.importorskip("PIL.Image")
        from PIL import ImageDraw

        img = Image.new("RGBA", (1800, 600), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([200, 150, 1600, 450], fill=(250, 250, 255, 255))
        path = tmp_path / "white_icon.png"
        img.save(path, "PNG")

        data_url = _resize_image_for_vision(
            path, mime_type="image/png",
            max_base64_bytes=256 * 1024, max_dimension=1568, force_jpeg=True,
        )
        out = self._decode_data_url(data_url)
        bg_px = out.getpixel((10, 10))
        fg_px = out.getpixel((out.width // 2, out.height // 2))
        assert max(bg_px) <= 15, f"expected black backdrop for white text, got {bg_px}"
        assert min(fg_px) >= 230, f"expected crisp white icon, got {fg_px}"

    def test_all_transparency_modes_and_opaque_fast_paths(self):
        """LA, PA, RGBa, P+tRNS (int & bytes), RGB+tRNS, L+tRNS, empty, and opaque modes."""
        from io import BytesIO
        Image = pytest.importorskip("PIL.Image")
        from PIL import ImageDraw
        from tools.vision_tools import _flatten_alpha_for_jpeg

        # LA dark foreground -> white backdrop; LA bright foreground -> black backdrop
        la_dark = Image.new("LA", (100, 100), (0, 0))
        ImageDraw.Draw(la_dark).rectangle([20, 20, 80, 80], fill=(15, 255))
        out = _flatten_alpha_for_jpeg(la_dark)
        assert out.getpixel((5, 5)) == (255, 255, 255) and out.getpixel((50, 50)) == (15, 15, 15)

        la_light = Image.new("LA", (100, 100), (0, 0))
        ImageDraw.Draw(la_light).rectangle([20, 20, 80, 80], fill=(240, 255))
        out = _flatten_alpha_for_jpeg(la_light)
        assert out.getpixel((5, 5)) == (0, 0, 0) and out.getpixel((50, 50)) == (240, 240, 240)

        # PA and premultiplied RGBa
        base = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
        ImageDraw.Draw(base).rectangle([20, 20, 60, 60], fill=(240, 200, 160, 128))
        for mode in ("PA", "RGBa"):
            out = _flatten_alpha_for_jpeg(base.convert(mode))
            assert out.mode == "RGB"
            assert out.getpixel((5, 5)) == (0, 0, 0)
            mid = out.getpixel((40, 40))
            assert 100 <= mid[0] <= 135, f"{mode} mid pixel not composited: {mid}"

        # P with int transparency (dark foreground -> white backdrop)
        p_int = Image.new("P", (60, 60))
        p_int.putpalette([0, 255, 0, 12, 12, 12] + [0] * 762)
        p_int.putdata([0] * 1800 + [1] * 1800)
        buf = BytesIO()
        p_int.save(buf, format="PNG", transparency=0)
        buf.seek(0)
        out = _flatten_alpha_for_jpeg(Image.open(buf))
        assert out.getpixel((5, 5)) == (255, 255, 255)
        assert out.getpixel((30, 45)) == (12, 12, 12)

        # P with bytes tRNS table (semi-transparent bright -> black backdrop)
        p_bytes = Image.new("P", (60, 60))
        p_bytes.putpalette([0, 0, 0, 240, 200, 160] + [0] * 762)
        p_bytes.putdata([0] * 1800 + [1] * 1800)
        buf = BytesIO()
        p_bytes.save(buf, format="PNG", transparency=bytes([0, 64]))
        buf.seek(0)
        out = _flatten_alpha_for_jpeg(Image.open(buf))
        assert out.getpixel((5, 5)) == (0, 0, 0)
        assert 50 <= out.getpixel((30, 45))[0] <= 70

        # RGB with tRNS key color & L with tRNS key color
        rgb_trns = Image.new("RGB", (60, 60), (0, 255, 0))
        ImageDraw.Draw(rgb_trns).rectangle([15, 15, 45, 45], fill=(10, 10, 10))
        buf = BytesIO()
        rgb_trns.save(buf, format="PNG", transparency=(0, 255, 0))
        buf.seek(0)
        out = _flatten_alpha_for_jpeg(Image.open(buf))
        assert out.getpixel((2, 2)) == (255, 255, 255)
        assert out.getpixel((30, 30)) == (10, 10, 10)

        l_trns = Image.new("L", (60, 60), 0)
        ImageDraw.Draw(l_trns).rectangle([15, 15, 45, 45], fill=240)
        buf = BytesIO()
        l_trns.save(buf, format="PNG", transparency=0)
        buf.seek(0)
        out = _flatten_alpha_for_jpeg(Image.open(buf))
        assert out.getpixel((2, 2)) == (0, 0, 0)
        assert out.getpixel((30, 30)) == (240, 240, 240)

        # Fully transparent (max_a == 0) does not crash
        empty = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        out = _flatten_alpha_for_jpeg(empty)
        assert out.mode == "RGB" and out.getpixel((0, 0)) == (255, 255, 255)

        # Opaque fast paths preserve exact pixels and modes
        opaque_rgba = Image.new("RGBA", (32, 32), (17, 29, 43, 255))
        out = _flatten_alpha_for_jpeg(opaque_rgba)
        assert out.mode == "RGB" and out.getpixel((0, 0)) == (17, 29, 43)

        opaque_rgb = Image.new("RGB", (32, 32), (17, 29, 43))
        assert _flatten_alpha_for_jpeg(opaque_rgb) is opaque_rgb

        opaque_l = Image.new("L", (32, 32), 77)
        assert _flatten_alpha_for_jpeg(opaque_l) is opaque_l

    @pytest.mark.asyncio
    async def test_native_vision_proactive_resize_composites_alpha(self, tmp_path):
        """_vision_analyze_native proactive resize uses alpha compositing end-to-end."""
        Image = pytest.importorskip("PIL.Image")
        from PIL import ImageDraw
        from tools.vision_tools import _vision_analyze_native

        img = Image.new("RGBA", (1800, 900), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([100, 100, 700, 800], fill=(30, 250, 60, 6))
        draw.ellipse([900, 250, 1500, 650], fill=(255, 230, 170, 255))
        path = tmp_path / "native_alpha.png"
        img.save(path, "PNG")

        result = await _vision_analyze_native(str(path), "inspect")
        assert isinstance(result, dict) and result.get("_multimodal") is True
        url = next(p["image_url"]["url"] for p in result["content"] if p.get("type") == "image_url")
        out = self._decode_data_url(url)
        halo_px = out.getpixel((out.width * 400 // 1800, out.height * 450 // 900))
        assert max(halo_px) <= 18, f"native vision proactive resize blew out halo: {halo_px}"

    def test_crop_region_preserves_alpha_on_pa_and_rgba_premul(self, tmp_path):
        """_crop_image_region must not strip alpha when cropping PA/RGBa images."""
        Image = pytest.importorskip("PIL.Image")
        from tools.vision_tools_image_prep import _crop_image_region

        base = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        base.paste((220, 180, 120, 100), (16, 16, 48, 48))
        path = tmp_path / "rgba_src.png"
        base.save(path, "PNG")

        # Exercise the non-(RGB/RGBA/L/LA/P) branch via a PA image returned from Image.open.
        pa_img = base.convert("PA")
        with patch("PIL.Image.open", return_value=pa_img):
            cropped_path, mime, err = _crop_image_region(path, [0, 0, 64, 64])
        try:
            assert err is None and mime == "image/png" and cropped_path is not None
            with Image.open(cropped_path) as cropped:
                assert "A" in cropped.getbands()
                assert cropped.getpixel((4, 4))[3] == 0
                assert 90 <= cropped.getpixel((32, 32))[3] <= 110
        finally:
            if cropped_path is not None and cropped_path.exists():
                cropped_path.unlink()


# ---------------------------------------------------------------------------
# _image_exceeds_dimension — proactive embed-time pixel-cap detector
# ---------------------------------------------------------------------------


class TestImageExceedsDimension:
    """The proactive embed path checks pixel dimensions, not just bytes.

    A tall full-page screenshot can be well under the byte budget yet far
    over Anthropic's 8000px per-side cap (e.g. 1200x12000 at 0.06 MB). The
    byte-only embed guard let it slip into immutable history un-resized,
    bricking the session on a non-retryable 400. This helper flags it so the
    embed-time resize fires on dimensions too.
    """

    def test_tall_small_byte_image_flagged(self, tmp_path):
        try:
            from PIL import Image
        except ImportError:
            pytest.skip("Pillow not installed")
        # 1200x12000 solid color: trips the pixel cap, tiny in bytes.
        img = Image.new("RGB", (1200, 12000), (40, 40, 40))
        path = tmp_path / "tall.png"
        img.save(path, "PNG")
        assert _image_exceeds_dimension(path, _EMBED_MAX_DIMENSION) is True


    def test_undetectable_dimensions_return_false(self, tmp_path):
        # Without Pillow — or with bytes Pillow can't parse — we can't inspect
        # dimensions, so return False: the byte-based checks still apply and a
        # missing soft dep never breaks the embed path.
        path = tmp_path / "x.png"
        path.write_bytes(VALID_PNG + b"\x00" * 100)
        with patch.dict("sys.modules", {"PIL": None, "PIL.Image": None}):
            assert _image_exceeds_dimension(path, _EMBED_MAX_DIMENSION) is False

        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"not an image at all")
        assert _image_exceeds_dimension(corrupt, _EMBED_MAX_DIMENSION) is False


# ---------------------------------------------------------------------------
# _is_image_size_error — detect size-related API errors
# ---------------------------------------------------------------------------


class TestIsImageSizeError:
    """Tests for the size-error detection helper."""

    def test_only_size_related_errors_match(self):
        assert _is_image_size_error(Exception("Request payload too large"))
        assert _is_image_size_error(Exception("HTTP 413 Payload Too Large"))
        assert _is_image_size_error(Exception("invalid_request_error: image too big"))
        assert _is_image_size_error(Exception("Image exceeds maximum size"))

        assert not _is_image_size_error(Exception("Connection refused"))
        assert not _is_image_size_error(Exception("401 Unauthorized"))
        assert not _is_image_size_error(Exception(""))


class TestDownloadRetryClassification:
    """Error-class-aware retry: 4xx fail-fast, 429/5xx/transient retried (issue #32296)."""

    @staticmethod
    def _status_error(status_code):
        import httpx

        request = httpx.Request("GET", "https://example.com/img.jpg")
        response = httpx.Response(status_code, request=request)
        return httpx.HTTPStatusError(
            f"{status_code}", request=request, response=response
        )

    def _make_client_raising_status(self, status_code):
        """AsyncClient whose stream response.raise_for_status() raises HTTPStatusError."""
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock(
            side_effect=self._status_error(status_code)
        )
        mock_stream = MagicMock()
        mock_stream.__aenter__ = AsyncMock(return_value=mock_response)
        mock_stream.__aexit__ = AsyncMock(return_value=False)
        mock_client = MagicMock()
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=False)
        mock_client.stream = MagicMock(return_value=mock_stream)
        return mock_client

    def test_is_retryable_classification(self):
        from tools.vision_tools import _is_retryable_download_error

        # Non-retryable client errors
        for code in (400, 403, 404, 410):
            assert _is_retryable_download_error(self._status_error(code)) is False
        # Retryable: rate limit + server errors
        for code in (429, 500, 502, 503):
            assert _is_retryable_download_error(self._status_error(code)) is True
        # Policy/SSRF/size errors are terminal
        assert _is_retryable_download_error(PermissionError("blocked")) is False
        assert _is_retryable_download_error(ValueError("too large")) is False
        # Unclassified (network blip) is retryable
        assert _is_retryable_download_error(ConnectionError("reset")) is True


    @pytest.mark.asyncio
    async def test_503_retries_then_raises(self, tmp_path):
        """A 5xx is retried up to max_retries, sleeping between attempts."""
        import httpx
        from tools.vision_tools import _download_image

        mock_client = self._make_client_raising_status(503)
        with (
            patch("tools.vision_tools.httpx.AsyncClient", return_value=mock_client),
            patch("tools.vision_tools.check_website_access", return_value=None),
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
            pytest.raises(httpx.HTTPStatusError),
        ):
            await _download_image(
                "https://example.com/flaky.jpg", tmp_path / "y.jpg", max_retries=3
            )
        # All three attempts used, two backoff sleeps between them.
        assert mock_client.stream.call_count == 3
        assert mock_sleep.await_count == 2


# ---------------------------------------------------------------------------
# CPU-burst concurrency cap — a single turn (or several concurrent sessions in
# one process) can launch dozens of vision_analyze calls at once. Only the
# CPU-bound encode/resize is bounded (to host cores), so a video-frame storm
# can't saturate every core and starve the dashboard event loop — while the
# network-bound LLM calls stay fully concurrent for legitimate multi-image work.
# ---------------------------------------------------------------------------


class TestVisionCpuBurstCap:
    """The bounded CPU executor caps concurrent encode/resize, not LLM calls."""

    def test_worker_count_tracks_host_cpus_with_env_override(self):
        from tools import vision_tools as vt

        def resolve(host_cpus, env_value=None):
            with (
                patch.dict(os.environ, {}, clear=False),
                patch("tools.vision_tools._detect_host_cpus", return_value=host_cpus),
                patch("hermes_cli.config.load_config", side_effect=Exception),
            ):
                if env_value is None:
                    os.environ.pop("HERMES_VISION_MAX_CONCURRENCY", None)
                else:
                    os.environ["HERMES_VISION_MAX_CONCURRENCY"] = env_value
                return vt._resolve_vision_cpu_workers()

        # No fixed ceiling: a 64-core host gets 64 encode workers. The cap
        # tracks the actual resource (cores), not a magic number.
        assert resolve(64) == 64
        assert resolve(2) == 2
        # Explicit override is honored verbatim — including ABOVE core count,
        # so operators can raise it for heavy multi-image workloads.
        assert resolve(2, "16") == 16
        # 0 is ignored (cap can never be disabled) → falls back to host cores.
        assert resolve(2, "0") == 2

    @pytest.mark.asyncio
    async def test_encode_runs_on_dedicated_cpu_executor(self):
        """Encode/resize must execute on a ``vision-encode`` thread, off the loop.

        Regression guard: the CPU burst is what saturated cores and starved the
        loop. It must run on the bounded vision executor, not the caller's loop
        thread nor the shared default pool.
        """
        import importlib
        import threading
        from concurrent.futures import ThreadPoolExecutor

        vt = importlib.import_module("tools.vision_tools")

        # The executor is dedicated, not the shared default pool.
        assert isinstance(vt._vision_cpu_executor, ThreadPoolExecutor)
        assert vt._vision_cpu_executor._max_workers == vt._VISION_CPU_WORKERS

        seen_threads = []

        def fake_encode(path, mime_type=None):
            seen_threads.append(threading.current_thread().name)
            return "data:image/jpeg;base64,AAAA"

        result = await vt._run_encode_on_cpu_executor(fake_encode, "p", mime_type="image/jpeg")
        assert result == "data:image/jpeg;base64,AAAA"
        assert len(seen_threads) == 1
        assert seen_threads[0].startswith("vision-encode"), seen_threads

    @pytest.mark.asyncio
    async def test_encode_runs_as_the_caller_profile(self, tmp_path):
        """The pool worker runs under the caller's contextvars: a turn routed to another profile
        encodes with that profile's home, not the launch profile's."""
        import importlib
        from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
        vt = importlib.import_module("tools.vision_tools")
        token = set_hermes_home_override(str(tmp_path / "profiles" / "b"))
        try:
            seen = await vt._run_encode_on_cpu_executor(get_hermes_home)
        finally:
            reset_hermes_home_override(token)
        assert seen == tmp_path / "profiles" / "b"

    @pytest.mark.asyncio
    async def test_encode_bursts_bounded_but_llm_stays_concurrent(self):
        """Encode concurrency is clamped to the cap; the LLM call is not.

        Drives many native-path calls whose encode step is the only thing on
        the CPU executor. With the executor sized to CAP, no more than CAP
        encodes ever run at once — even though all N calls are in flight
        simultaneously (proving the analyses themselves are NOT serialized).
        """
        import asyncio
        import importlib
        from concurrent.futures import ThreadPoolExecutor

        vt = importlib.import_module("tools.vision_tools")

        CAP = 3
        N = 12
        enc_inflight = 0
        enc_peak = 0
        calls_inflight = 0
        calls_peak = 0
        import threading as _t
        enc_lock = _t.Lock()

        def slow_encode(path, mime_type=None):
            nonlocal enc_inflight, enc_peak
            with enc_lock:
                enc_inflight += 1
                enc_peak = max(enc_peak, enc_inflight)
            try:
                _t.Event().wait(0.04)  # simulate CPU burst
            finally:
                with enc_lock:
                    enc_inflight -= 1
            return "data:image/jpeg;base64,AAAA"

        async def fake_native(image_url, question, task_id=None, **_kw):
            nonlocal calls_inflight, calls_peak
            calls_inflight += 1
            calls_peak = max(calls_peak, calls_inflight)
            try:
                # The encode is the capped CPU step.
                await vt._run_encode_on_cpu_executor(slow_encode, "p", mime_type="image/jpeg")
                # The "LLM call" is NOT capped — overlaps freely.
                await asyncio.sleep(0.02)
            finally:
                calls_inflight -= 1
            return json.dumps({"ok": True})

        with (
            patch.object(vt, "_vision_cpu_executor",
                         ThreadPoolExecutor(max_workers=CAP, thread_name_prefix="vision-encode")),
            patch.object(vt, "_should_use_native_vision_fast_path", return_value=True),
            patch.object(vt, "_vision_analyze_native", side_effect=fake_native),
        ):
            await asyncio.gather(*[
                vt._handle_vision_analyze(
                    {"image_url": f"https://example.com/frame_{i}.png",
                     "question": "what is this"}
                )
                for i in range(N)
            ])

        assert enc_peak <= CAP, f"encode peak {enc_peak} exceeded cap {CAP}"
        assert enc_peak == CAP, f"expected to saturate encode cap {CAP}, got {enc_peak}"
        # The analyses themselves were NOT serialized to the cap — all N ran
        # concurrently, which is the whole point (multi-image workflows keep
        # their concurrency; only the CPU burst is bounded).
        assert calls_peak > CAP, (
            f"analyses were serialized to the cap (peak={calls_peak}); only the "
            "encode burst should be bounded, not the whole call"
        )


def test_length_cut_analysis_keeps_partial_text_and_says_it_is_incomplete():
    """A reply stopped at the output limit must not read as a finished analysis."""
    from types import SimpleNamespace

    from tools.vision_tools import _call_vision_llm

    def reply(text, reason):
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=text, tool_calls=None), finish_reason=reason)])

    cut = asyncio.run(_call_vision_llm({}, "", reply("Line 1: the quick", "length")))
    assert cut.startswith("Line 1: the quick") and "finish_reason=length" in cut
    assert asyncio.run(_call_vision_llm({}, "", reply("Line 1: done.", "stop"))) == "Line 1: done."


@pytest.mark.parametrize("reason,names_limit", [("length", True), ("stop", False)])
def test_empty_analysis_names_the_output_limit_only_when_it_was_the_cause(tmp_path, reason, names_limit):
    from types import SimpleNamespace

    from PIL import Image

    image = tmp_path / "a.png"
    Image.new("RGB", (32, 32), "white").save(image)
    empty = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content="", tool_calls=None), finish_reason=reason)])
    call = AsyncMock(return_value=empty)
    with patch("tools.vision_tools.async_call_llm", call):
        result = json.loads(asyncio.run(vision_analyze_tool(str(image), "transcribe", "m")))
    assert result["success"] is False and call.await_count == 2
    assert ("output limit" in result["analysis"]) is names_limit
    assert "does not support vision" not in result["analysis"]
