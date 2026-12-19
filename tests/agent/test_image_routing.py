"""Tests for agent/image_routing.py — the per-turn image input mode decision."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import patch

import pytest


from agent.model_metadata_auth import ProbeAuth
from agent.image_routing import (
    _coerce_capability_bool,
    _coerce_mode,
    _lookup_supports_vision,
    _should_probe_ollama_vision,
    _supports_vision_override,
    build_native_content_parts,
    decide_image_input_mode,
    extract_image_refs,
)


# ─── _coerce_mode ────────────────────────────────────────────────────────────


class TestCoerceMode:

    def test_case_insensitive(self):
        assert _coerce_mode("NATIVE") == "native"
        assert _coerce_mode("Auto") == "auto"

    def test_invalid_falls_back_to_auto(self):
        assert _coerce_mode("nonsense") == "auto"
        assert _coerce_mode("") == "auto"
        assert _coerce_mode(None) == "auto"
        assert _coerce_mode(42) == "auto"



# ─── _explicit_aux_vision_override ───────────────────────────────────────────








# ─── decide_image_input_mode ─────────────────────────────────────────────────


class TestDecideImageInputMode:




    def test_auto_with_unknown_model(self):
        with patch("agent.image_routing._lookup_supports_vision", return_value=None):
            assert decide_image_input_mode("openrouter", "brand-new-slug", {}) == "text"

    def test_auto_explicit_aux_backend_is_the_defacto_route(self):
        """Maintainer decision (2026-08-28, reverses #29135): a user who
        NAMED a dedicated vision backend wants it used — even when the
        main model has native vision. Config that only takes effect when
        the main model gets worse is a trap, not a setting."""
        cfg = {"auxiliary": {"vision": {"provider": "openrouter", "model": "google/gemini-2.5-flash"}}}
        with patch("agent.image_routing._lookup_supports_vision", return_value=True):
            assert decide_image_input_mode("anthropic", "claude-sonnet-4", cfg) == "text"

    def test_auto_unset_aux_backend_native_remains_default(self):
        """No configured aux backend -> native for vision-capable mains
        (the unconfigured-install default is unchanged)."""
        for cfg in ({}, {"auxiliary": {}}, {"auxiliary": {"vision": {"provider": "auto"}}}):
            with patch("agent.image_routing._lookup_supports_vision", return_value=True):
                assert decide_image_input_mode("anthropic", "claude-sonnet-4", cfg) == "native"

    _PIN = {"vision": {"provider": "cliproxy", "model": "llama-swap/vision-auto"}}

    def test_declared_supports_vision_beats_aux_pin(self):
        """#149506: the pin picks the describer; a per-model ``supports_vision: true``
        for the ACTIVE main model is just as explicit and more specific, so that
        model gets the pixels. Catalog verdicts are not consulted for this."""
        cfg = {"auxiliary": self._PIN,
               "providers": {"cliproxy": {"models": {"llama-swap/qwen4": {"supports_vision": True}}}}}
        with patch("agent.image_routing._lookup_supports_vision", side_effect=AssertionError("catalog")):
            assert decide_image_input_mode("cliproxy", "llama-swap/qwen4", cfg) == "native"

    def test_aux_pin_still_describes_for_other_models(self):
        """The same config keeps the describer for any model without a declaration."""
        cfg = {"auxiliary": self._PIN,
               "providers": {"cliproxy": {"models": {"llama-swap/qwen4": {"supports_vision": True}}}}}
        assert decide_image_input_mode("cliproxy", "opencode-go/deepseek", cfg) == "text"

    def test_aux_pin_beats_catalog_vision_without_declaration(self):
        """Only the user's own declaration lifts the pin; a catalog True does not."""
        cfg = {"auxiliary": self._PIN, "providers": {"cliproxy": {"models": {"m": {"context_length": 8192}}}}}
        with patch("agent.image_routing._lookup_supports_vision", return_value=True):
            assert decide_image_input_mode("cliproxy", "m", cfg) == "text"

    def test_declared_false_or_quoted_false_keeps_aux_pin(self):
        for raw in (False, "false", "no"):
            cfg = {"auxiliary": self._PIN, "providers": {"cliproxy": {"models": {"m": {"supports_vision": raw}}}}}
            assert decide_image_input_mode("cliproxy", "m", cfg) == "text"

    def test_top_level_model_declaration_beats_aux_pin(self):
        cfg = {"auxiliary": self._PIN, "model": {"provider": "cliproxy", "supports_vision": True}}
        assert decide_image_input_mode("cliproxy", "anything", cfg) == "native"

    def test_declaration_under_named_custom_provider_after_canonicalization(self):
        """Runtime rewrites a named custom provider to ``custom``; the declaration under
        the user's name still counts via ``requested_provider``."""
        cfg = {"auxiliary": self._PIN,
               "providers": {"cliproxy": {"models": {"llama-swap/qwen4": {"supports_vision": True}}}}}
        assert decide_image_input_mode("custom", "llama-swap/qwen4", cfg, requested_provider="cliproxy") == "native"

    def test_text_mode_still_beats_declaration(self):
        """``image_input_mode: text`` stays the escape hatch for routes that reject image parts."""
        cfg = {"agent": {"image_input_mode": "text"}, "auxiliary": self._PIN,
               "providers": {"cliproxy": {"models": {"m": {"supports_vision": True}}}}}
        assert decide_image_input_mode("cliproxy", "m", cfg) == "text"

    def test_image_input_mode_native_overrides_aux_backend(self):
        """agent.image_input_mode: native stays the absolute escape hatch —
        forces native attach even with an explicit aux backend."""
        cfg = {"agent": {"image_input_mode": "native"},
               "auxiliary": {"vision": {"provider": "openrouter", "model": "google/gemini-2.5-flash"}}}
        with patch("agent.image_routing._lookup_supports_vision", return_value=True):
            assert decide_image_input_mode("anthropic", "claude-sonnet-4", cfg) == "native"


    def test_none_config_is_auto(self):
        with patch("agent.image_routing._lookup_supports_vision", return_value=True):
            assert decide_image_input_mode("anthropic", "claude-sonnet-4", None) == "native"




# ─── _coerce_capability_bool ─────────────────────────────────────────────────


class TestCoerceCapabilityBool:
    def test_real_bool_passes_through(self):
        assert _coerce_capability_bool(True) is True
        assert _coerce_capability_bool(False) is False

    def test_int_0_and_1(self):
        assert _coerce_capability_bool(1) is True
        assert _coerce_capability_bool(0) is False






    def test_other_types_return_none(self):
        assert _coerce_capability_bool(None) is None
        assert _coerce_capability_bool([]) is None
        assert _coerce_capability_bool({}) is None
        assert _coerce_capability_bool(1.5) is None


# ─── _supports_vision_override ───────────────────────────────────────────────


class TestSupportsVisionOverride:
    def test_no_cfg_returns_none(self):
        assert _supports_vision_override(None, "custom", "my-llava") is None
        assert _supports_vision_override({}, "custom", "my-llava") is None

    def test_top_level_shortcut_wins(self):
        cfg = {"model": {"supports_vision": True}}
        assert _supports_vision_override(cfg, "custom", "my-llava") is True

    def test_top_level_false_propagates(self):
        cfg = {"model": {"supports_vision": False}}
        assert _supports_vision_override(cfg, "custom", "my-llava") is False












# ─── _lookup_supports_vision (override-aware) ────────────────────────────────


class TestLookupSupportsVisionOverride:


    def test_no_override_falls_back_to_models_dev(self):
        fake_caps = type("Caps", (), {"supports_vision": True})()
        with patch("agent.models_dev.get_model_capabilities", return_value=fake_caps):
            assert _lookup_supports_vision("anthropic", "claude-sonnet-4", {}) is True

    def test_models_dev_unknown_capability_stays_fail_open(self):
        fake_caps = type("Caps", (), {"supports_vision": None})()
        with patch("agent.models_dev.get_model_capabilities", return_value=fake_caps):
            assert _lookup_supports_vision("custom-gateway", "upstream-model", {}) is None


    def test_ollama_probe_when_models_dev_missing(self):
        cfg = {"model": {"base_url": "http://localhost:11434/v1"}}
        with patch("agent.models_dev.get_model_capabilities", return_value=None), \
             patch("agent.image_routing._should_probe_ollama_vision", return_value=True), \
             patch("agent.model_metadata.query_ollama_supports_vision", return_value=True):
            assert _lookup_supports_vision("ollama", "gemma4:e2b", cfg) is True


    def test_cfg_none_falls_back_to_models_dev(self):
        # Caller didn't pass cfg at all — old call sites must still work.
        with patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert _lookup_supports_vision("openrouter", "x", None) is None


# ─── _should_probe_ollama_vision ──────────────────────────────────────────────


class TestShouldProbeOllamaVision:
    """Regression tests for issue #89863: remote OpenAI-compatible endpoints
    must not be fingerprint-probed (with or without an api_key).
    """

    def test_ollama_provider_always_probes(self):
        # provider="ollama" → probe regardless of base_url
        assert _should_probe_ollama_vision("ollama", "") is True

    def test_empty_base_url_returns_false(self):
        assert _should_probe_ollama_vision("custom", "") is False

    def test_remote_endpoint_not_probed(self):
        # A remote sglang/vLLM endpoint must NEVER be fingerprinted — that's
        # the 401-spray bug from #89863.
        assert _should_probe_ollama_vision(
            "custom", "https://my-remote-host/v1"
        ) is False

    def test_remote_endpoint_not_probed_without_key(self):
        # Same as above but explicit: no api_key is not a reason to probe.
        assert _should_probe_ollama_vision(
            "custom", "https://inference.example.com/v1", api_key=""
        ) is False

    def test_remote_endpoint_not_probed_with_key(self):
        # Even WITH an api_key, remote endpoints are not local and must not be
        # fingerprinted — the key just prevents 401s, it doesn't make the
        # endpoint local.
        assert _should_probe_ollama_vision(
            "custom", "https://inference.example.com/v1", api_key="sk-xxxx"
        ) is False

    def test_local_endpoint_with_key_passes_key(self):
        # A local endpoint is still probed; the api_key must be forwarded so
        # keyed local servers don't 401.
        with patch(
            "agent.model_metadata.detect_local_server_type",
            return_value="ollama",
        ) as mock_detect:
            result = _should_probe_ollama_vision(
                "custom", "http://localhost:11434/v1", api_key="sk-local"
            )
        assert result is True
        mock_detect.assert_called_once_with(
            "http://localhost:11434/v1", api_key="sk-local"
        )

    def test_local_endpoint_without_key(self):
        # Legacy call: no api_key → forwarded as "" (existing behaviour).
        with patch(
            "agent.model_metadata.detect_local_server_type",
            return_value="ollama",
        ) as mock_detect:
            result = _should_probe_ollama_vision(
                "custom", "http://127.0.0.1:11434/v1"
            )
        assert result is True
        mock_detect.assert_called_once_with("http://127.0.0.1:11434/v1", api_key="")


# ─── decide_image_input_mode with auto + override ────────────────────────────


class TestAutoModeRespectsOverride:


    def test_auto_text_for_custom_with_supports_vision_false(self):
        cfg = {"model": {"supports_vision": False}}
        with patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert decide_image_input_mode("custom", "some-text-only", cfg) == "text"

    def test_auto_text_for_custom_with_no_override(self):
        # Unchanged baseline: unknown custom model → text.
        with patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert decide_image_input_mode("custom", "unknown", {}) == "text"




# ─── build_native_content_parts ──────────────────────────────────────────────


def _png_bytes() -> bytes:
    """Return a tiny valid 1x1 transparent PNG."""
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="
    )


class TestBuildNativeContentParts:
    def test_text_then_image(self, tmp_path: Path):
        img = tmp_path / "cat.png"
        img.write_bytes(_png_bytes())
        parts, skipped = build_native_content_parts("hello", [str(img)])
        assert skipped == []
        assert len(parts) == 2
        assert parts[0]["type"] == "text"
        # User caption is preserved and a per-image path hint is appended so
        # the model can use the local path as a string argument for tools
        # that take ``image_url: str`` (issue #18960).
        assert parts[0]["text"] == f"hello\n\n[Image attached at: {img}]"
        assert parts[1]["type"] == "image_url"
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")



    def test_path_hint_appended(self, tmp_path: Path):
        """The local path of each attached image is appended to the user
        text part so MCP/skill tools that take ``image_url: str`` can be
        invoked on the same image (issue #18960). Mirrors text-mode
        behaviour (`Runner._enrich_message_with_vision`).
        """
        img = tmp_path / "scan.png"
        img.write_bytes(_png_bytes())
        parts, _ = build_native_content_parts("attach this", [str(img)])
        text_part = next(p for p in parts if p.get("type") == "text")
        assert "[Image attached at:" in text_part["text"]
        assert str(img) in text_part["text"]
        # User caption is preserved verbatim ahead of the hint.
        assert text_part["text"].startswith("attach this")


    def test_multiple_images(self, tmp_path: Path):
        img1 = tmp_path / "a.png"
        img2 = tmp_path / "b.png"
        img1.write_bytes(_png_bytes())
        img2.write_bytes(_png_bytes())
        parts, skipped = build_native_content_parts("compare these", [str(img1), str(img2)])
        assert skipped == []
        image_parts = [p for p in parts if p.get("type") == "image_url"]
        assert len(image_parts) == 2
        # Both paths surface in the text part, one per line.
        text_part = next(p for p in parts if p.get("type") == "text")
        assert text_part["text"].count("[Image attached at:") == 2
        assert str(img1) in text_part["text"]
        assert str(img2) in text_part["text"]





# ─── Oversize handling ───────────────────────────────────────────────────────


class TestLargeImageHandling:
    """Large images attach at native size; shrink is handled reactively at
    retry time in ``run_agent._try_shrink_image_parts_in_messages`` rather
    than proactively here.
    """

    def test_large_image_passes_through_unchanged(self, tmp_path: Path):
        """A multi-MB image is attached as-is — no resize, no skip."""
        from agent import image_routing as _ir

        img = tmp_path / "medium.png"
        # 200 KB of real bytes; not huge but enough to verify no size gate fires.
        img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"X" * 200_000)
        url = _ir._file_to_data_url(img)
        assert url is not None
        assert url.startswith("data:image/png;base64,")
        # Base64 expansion means output is ~4/3 of input, plus header.
        assert len(url) > 200_000

    def test_missing_file_returns_none(self, tmp_path: Path):
        from agent import image_routing as _ir
        missing = tmp_path / "does_not_exist.png"
        assert _ir._file_to_data_url(missing) is None



# ─── extract_image_refs ──────────────────────────────────────────────────────


class TestExtractImageRefs:
    """Scan task body / inbound text for image paths and URLs (kanban worker
    enrichment, issue raised May 2026)."""

    def test_empty_or_none_returns_empty(self):
        assert extract_image_refs("") == ([], [])
        assert extract_image_refs(None) == ([], [])  # type: ignore[arg-type]

    def test_finds_absolute_path(self, tmp_path: Path):
        img = tmp_path / "screenshot.png"
        img.write_bytes(_png_bytes())
        body = f"Look at {img} and tell me what's wrong."
        paths, urls = extract_image_refs(body)
        assert paths == [str(img)]
        assert urls == []

    def test_finds_home_relative_path(self, tmp_path: Path, monkeypatch):
        # Simulate ~/foo.png by pointing the home env vars at tmp_path and
        # creating the file. Windows resolves ~ via USERPROFILE (before HOME),
        # so set both and clear the HOMEDRIVE/HOMEPATH fallback.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.delenv("HOMEDRIVE", raising=False)
        monkeypatch.delenv("HOMEPATH", raising=False)
        img = tmp_path / "foo.png"
        img.write_bytes(_png_bytes())
        paths, urls = extract_image_refs("see ~/foo.png please")
        assert paths == [str(img)]
        assert urls == []


    def test_finds_http_image_url(self):
        body = "Check out https://example.com/photos/cat.png — cute right?"
        paths, urls = extract_image_refs(body)
        assert paths == []
        assert urls == ["https://example.com/photos/cat.png"]











# ─── build_native_content_parts with URLs ────────────────────────────────────


class TestBuildNativeContentPartsURLs:
    """URL pass-through support added so kanban task bodies (and other
    inbound surfaces) can route remote image URLs straight to the model."""

    def test_url_only_no_local_paths(self):
        parts, skipped = build_native_content_parts(
            "what is this?",
            [],
            image_urls=["https://example.com/diagram.png"],
        )
        assert skipped == []
        assert len(parts) == 2
        assert parts[0]["type"] == "text"
        assert "[Image attached: https://example.com/diagram.png]" in parts[0]["text"]
        assert parts[0]["text"].startswith("what is this?")
        assert parts[1] == {
            "type": "image_url",
            "image_url": {"url": "https://example.com/diagram.png"},
        }

    def test_mixed_path_and_url(self, tmp_path: Path):
        img = tmp_path / "local.png"
        img.write_bytes(_png_bytes())
        parts, skipped = build_native_content_parts(
            "compare these",
            [str(img)],
            image_urls=["https://example.com/remote.jpg"],
        )
        assert skipped == []
        # 1 text + 2 image parts (local data URL first, then remote URL).
        image_parts = [p for p in parts if p.get("type") == "image_url"]
        assert len(image_parts) == 2
        assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
        assert image_parts[1]["image_url"]["url"] == "https://example.com/remote.jpg"
        text = parts[0]["text"]
        assert "[Image attached at:" in text
        assert "[Image attached: https://example.com/remote.jpg]" in text





# ─── Format compatibility: transcode non-universal formats to PNG ────────────


class TestFormatCompatibility:
    """Some image formats Discord (and other chat platforms) accept aren't
    accepted by every major vision provider. Anthropic for example returns
    HTTP 400 'Could not process image' for AVIF/HEIC/BMP/TIFF/ICO/SVG.

    We transcode anything outside the universal-safe set (PNG/JPEG/GIF/WEBP)
    to PNG with Pillow before declaring media_type so the provider call
    actually succeeds. Regression coverage for the user-reported Discord
    'Could not process image' HTTP 400 (issue #25935).
    """





    def test_svg_sniffed_correctly(self):
        from agent.image_routing import _sniff_mime_from_bytes
        assert _sniff_mime_from_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"/>') == "image/svg+xml"
        assert _sniff_mime_from_bytes(b'<?xml version="1.0"?><svg/>') == "image/svg+xml"

    def test_bmp_transcoded_to_png(self, tmp_path: Path):
        """BMP file should land as image/png in the data URL, not image/bmp,
        because not every provider (Anthropic) accepts BMP."""
        import pytest
        Image = pytest.importorskip("PIL.Image", reason="Pillow not installed; transcode is best-effort")
        from agent.image_routing import _file_to_data_url

        img_path = tmp_path / "scan.bmp"
        Image.new("RGB", (4, 4), (255, 0, 0)).save(img_path, format="BMP")
        url = _file_to_data_url(img_path)
        assert url is not None
        assert url.startswith("data:image/png;base64,"), (
            f"BMP must be transcoded to PNG for cross-provider compatibility, got: {url[:60]}"
        )


    def test_png_passes_through_no_transcode(self, tmp_path: Path):
        """Universal-safe formats must NOT be re-encoded — preserves bytes."""
        from agent.image_routing import _file_to_data_url

        img_path = tmp_path / "ok.png"
        img_path.write_bytes(_png_bytes())
        url = _file_to_data_url(img_path)
        assert url is not None
        assert url.startswith("data:image/png;base64,")
        b64 = url.split(",", 1)[1]
        assert base64.b64decode(b64) == _png_bytes()

    def test_file_to_data_url_blocks_read_denied_image_path(self, tmp_path: Path):
        """Native image routing must honor the shared credential read guard."""
        from agent.image_routing import _file_to_data_url

        img_path = tmp_path / ".env"
        img_path.write_bytes(_png_bytes())

        assert _file_to_data_url(img_path) is None


    def test_native_content_parts_blocks_image_symlink_to_read_denied_file(self, tmp_path: Path):
        from agent.image_routing import build_native_content_parts
        import os
        import pytest

        secret = tmp_path / ".env"
        secret.write_bytes(_png_bytes())
        img_link = tmp_path / "secret.png"
        try:
            os.symlink(secret, img_link)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        parts, skipped = build_native_content_parts("inspect this", [str(img_link)])

        assert skipped == [str(img_link)]
        assert all(part.get("type") != "image_url" for part in parts)





# ─── vision alias for custom providers ──────────────────────────────────────


class TestCustomProviderVisionAlias:
    """`vision: true` should work as an alias for `supports_vision: true`.

    Covers both config shapes that host named custom providers:
      * the ``providers.<name>.models`` dict, and
      * the legacy list-style ``custom_providers`` entries.

    Regression for the review of PR #31912: named custom providers resolve
    to the runtime value ``provider="custom"`` while the config keeps the
    user-declared name under ``model.provider``. The existing candidate-name
    resolver must be *extended* to accept the ``vision`` alias, not replaced.
    """


    def test_providers_dict_vision_alias_false(self):
        cfg = {
            "providers": {
                "my-vllm": {"models": {"llama-3": {"vision": False}}}
            }
        }
        assert _supports_vision_override(cfg, "my-vllm", "llama-3") is False


    def test_named_custom_provider_bare_custom_runtime_vision_alias(self):
        """Teknium's requested regression case.

        A named custom provider (``model.provider: my-vllm``) is rewritten to
        the runtime value ``provider="custom"`` by
        ``hermes_cli/runtime_provider.py``. The resolver must still match the
        ``my-vllm`` entry via the ``model.provider`` candidate and honour the
        ``vision`` alias.
        """
        cfg = {
            "model": {"provider": "my-vllm"},
            "providers": {
                "my-vllm": {"models": {"llava-v1.6": {"vision": True}}}
            },
        }
        # Runtime provider is the bare normalized value "custom".
        assert _supports_vision_override(cfg, "custom", "llava-v1.6") is True
        assert decide_image_input_mode("custom", "llava-v1.6", cfg) == "native"



    def test_vision_alias_none_when_model_absent(self):
        cfg = {
            "custom_providers": [
                {"name": "my-vllm", "models": {"llava": {"vision": True}}}
            ]
        }
        assert _supports_vision_override(cfg, "custom:my-vllm", "other") is None


def _fake_key(tag: str) -> str:
    """Build an obviously-fake placeholder key from parts — never a literal
    that could be mistaken for (or collide with) a real credential."""
    return "fake-" + tag + "-not-a-secret"


class TestProbeApiKeyForwarding:
    """The local server-type probe must carry the provider's API key (#89863).

    A remote API-keyed endpoint answers the probe waterfall with 401s
    without the Authorization header, and an unauthorized probe can never
    produce a positive verdict — so every image-bearing turn re-ran the
    5-request waterfall against the user's own server.
    """

    def test_resolve_inference_api_key_model_block(self):
        from agent.image_routing import _resolve_inference_api_key

        key = _fake_key("model")
        cfg = {"model": {"api_key": key}}
        assert _resolve_inference_api_key(cfg, "custom") == key

    def test_resolve_inference_api_key_providers_block(self):
        from agent.image_routing import _resolve_inference_api_key

        key = _fake_key("prov")
        cfg = {
            "model": {"provider": "custom:remote"},
            "providers": {
                "custom:remote": {"base_url": "https://x/v1", "api_key": key}
            },
        }
        assert _resolve_inference_api_key(cfg, "custom:remote") == ProbeAuth(key, {})

    def test_resolve_inference_api_key_custom_providers_list(self):
        from agent.image_routing import _resolve_inference_api_key

        key = _fake_key("list")
        cfg = {
            "model": {"provider": "remote"},
            "custom_providers": [
                {"name": "remote", "base_url": "https://x/v1", "api_key": key}
            ],
        }
        assert _resolve_inference_api_key(cfg, "remote") == ProbeAuth(key, {})

    def test_resolve_inference_api_key_absent(self):
        from agent.image_routing import _resolve_inference_api_key

        assert _resolve_inference_api_key({"model": {}}, "custom") == ""
        assert _resolve_inference_api_key(None, "custom") == ""


    def test_lookup_passes_resolved_key_to_probe(self):
        """The full lookup path resolves the key from cfg and hands it to the
        probe — the exact chain that sprayed 401s in #89863."""
        key = _fake_key("lookup")
        import agent.models_dev
        with patch(
            "agent.models_dev.get_model_capabilities", return_value=None
        ), patch(
            "agent.image_routing._resolve_inference_base_url",
            return_value="https://remote/v1",
        ), patch(
            "agent.model_metadata.detect_local_server_type", return_value=None
        ) as detect:
            _lookup_supports_vision("custom", "llava", {"model": {"api_key": key}})
        assert detect.call_args.kwargs.get("api_key") == key


class TestProbeEndpointCredentialPairing:
    """Before a runtime route is bound, the server-type probe reads the endpoint and key from
    config: the key must belong to the entry whose URL is probed, and an ``enabled: false``
    entry contributes neither."""

    @staticmethod
    def _probed(cfg):
        with patch("agent.models_dev.get_model_capabilities", return_value=None), \
             patch("agent.process_transport.is_local_server", return_value=True), \
             patch("agent.model_metadata.detect_local_server_type", return_value=None) as detect:
            _lookup_supports_vision("openai", "some-model", cfg)
        return [(c.args[0], c.kwargs.get("api_key")) for c in detect.call_args_list]

    def test_disabled_entry_is_skipped_for_its_enabled_case_twin(self):
        cfg = {
            "model": {"provider": "openai"},
            "providers": {
                "openai": {"base_url": "http://b.test/v1", "api_key": _fake_key("off"), "enabled": False},
                "OpenAI": {"base_url": "http://a.test/v1", "api_key": _fake_key("on")},
            },
        }
        assert self._probed(cfg) == [("http://a.test/v1", ProbeAuth(_fake_key("on"), {}))]

    def test_model_key_is_not_sent_to_a_disabled_entry_url(self):
        cfg = {
            "model": {"provider": "openai", "api_key": _fake_key("model")},
            "providers": {"openai": {"base_url": "http://b.test/v1", "enabled": False}},
        }
        assert self._probed(cfg) == []

    def test_key_comes_from_the_entry_whose_url_is_probed(self):
        cfg = {
            "model": {"provider": "openai", "api_key": _fake_key("model")},
            "providers": {"openai": {"base_url": "http://b.test/v1"}},
            "custom_providers": [{"name": "openai", "base_url": "http://c.test/v1", "api_key": _fake_key("c")}],
        }
        assert self._probed(cfg) == [("http://b.test/v1", ProbeAuth("", {}))]

    @pytest.mark.parametrize("port,key,headers", [
        (19842, "", {}), (19843, "", {"X-Account": "chosen"}), (19844, _fake_key("chosen"), {}),
    ])
    def test_shared_url_probes_use_only_owner_auth(self, port, key, headers):
        import httpx
        from hermes_cli.config import save_config

        url = f"http://127.0.0.1:{port}/v1"
        cfg = {
            "model": {"provider": "openai", "api_key": _fake_key("model")},
            "providers": {"openai": {"base_url": url, "extra_headers": headers, **({"api_key": key} if key else {})}},
            "custom_providers": [{"name": "openai", "base_url": url, "api_key": _fake_key("old"),
                                  "extra_headers": {"X-Account": "old"}}],
        }
        save_config(cfg)
        seen = {}

        def respond(request):
            path = request.url.path
            seen[path] = (request.headers.get("authorization"), request.headers.get("X-Account"))
            if path == "/api/tags":
                return httpx.Response(200, json={"models": []})
            if path == "/api/show":
                return httpx.Response(200, json={"capabilities": ["vision"]})
            return httpx.Response(404)

        client = httpx.Client
        with patch("agent.models_dev.get_model_capabilities", return_value=None), \
             patch("httpx.Client", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)):
            assert _lookup_supports_vision("openai", "some-model", cfg) is True
        assert {"/api/tags", "/api/show"} <= seen.keys()
        assert set(seen.values()) == {(f"Bearer {key}" if key else None, headers.get("X-Account"))}

    def test_another_providers_runtime_key_is_not_sent_to_a_config_entry_url(self):
        from agent import auxiliary_client

        cfg = {"providers": {"openai": {"base_url": "http://b.test/v1", "api_key": _fake_key("b")}}}
        token = auxiliary_client.set_runtime_main(
            "anthropic", "some-model", base_url="https://runtime.test", api_key=_fake_key("runtime"),
        )
        try:
            probed = self._probed(cfg)
        finally:
            auxiliary_client.reset_runtime_main(token)
        assert probed == [("http://b.test/v1", ProbeAuth(_fake_key("b"), {}))]


class TestCodexContextVariantVisionLookup:
    """Issue #102189: a Codex ``-900k`` id is an alias of its base slug, so the vision-capability
    lookup keys on the base (only the context budget needs evidence that the base extends)."""

    def test_valid_variant_resolves_against_base_slug(self, monkeypatch):
        from types import SimpleNamespace
        from agent import models_dev
        from agent import image_routing

        seen = []

        def fake_caps(provider, model, allow_network=False):
            seen.append(model)
            return SimpleNamespace(supports_vision=True) if model == "gpt-5.6-sol" else None

        monkeypatch.setattr(models_dev, "get_model_capabilities", fake_caps)
        assert image_routing._probe_models_dev("openai-codex", "gpt-5.6-sol-900k", {}) is True
        assert seen == ["gpt-5.6-sol"]
        # Any -900k id means its base for everything but the budget: an invalid alias resolves vision
        # against its base too (fake_caps knows only gpt-5.6-sol, so gpt-5.5 reports nothing).
        assert image_routing._probe_models_dev("openai-codex", "gpt-5.5-900k", {}) is None
        assert seen[-1] == "gpt-5.5"


class TestClaudeOpusImageRoutingVariants:
    """HADESK-6 / #128928: Opus & Claude 3+ models must route natively across provider aliases,
    Bedrock, Vertex, CommandCode-Anthropic, OpenRouter/Nous variants, and cold models.dev caches,
    while still honoring auxiliary.vision and explicit supports_vision: false overrides."""

    @pytest.mark.parametrize(
        "provider,model",
        [
            ("anthropic", "claude-opus-4-8"),
            ("anthropic", "claude-opus-4-8-fast"),
            ("anthropic", "claude-opus-4.8"),
            ("anthropic", "claude-opus-4-20250514"),
            ("claude", "claude-opus-4-8"),
            ("claude-oauth", "claude-opus-4-8"),
            ("claude-code", "claude-opus-4-8"),
            ("Anthropic", "claude-opus-4-8"),
            ("bedrock", "us.anthropic.claude-opus-4-8"),
            ("aws-bedrock", "us.anthropic.claude-opus-4-6-v1"),
            ("vertex", "claude-opus-4-8@default"),
            ("google-vertex", "claude-opus-4-8@default"),
            ("commandcode-anthropic", "claude-opus-4-7"),
            ("commandcode-claude", "claude-opus-4-7"),
            ("openrouter", "anthropic/claude-opus-4.8-fast"),
            ("openrouter", "anthropic/claude-opus-4.8:thinking"),
        ],
    )
    def test_opus_routes_natively_even_with_cold_models_dev(self, provider, model):
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode(provider, model, {}) == "native"

    @pytest.mark.parametrize("alias", ["nous", "nous-portal", "nousresearch"])
    def test_nous_aliases_consult_portal_catalog(self, alias):
        with patch("agent.models_dev.fetch_models_dev", return_value={}), patch(
            "hermes_cli.models_reasoning_caps.nous_model_supports_vision", return_value=True
        ):
            assert decide_image_input_mode(alias, "anthropic/claude-opus-4.8", {}) == "native"
        # Off-Portal custom base_url still stays unknown per aff0a779261.
        with patch("agent.models_dev.fetch_models_dev", return_value={}), patch(
            "hermes_cli.models_reasoning_caps.nous_model_supports_vision", return_value=True
        ):
            assert decide_image_input_mode(
                alias, "anthropic/claude-opus-4.8", {"model": {"base_url": "https://elsewhere.example.test/v1"}}
            ) == "text"

    def test_explicit_auxiliary_vision_still_forces_text_for_opus(self):
        cfg = {"auxiliary": {"vision": {"provider": "openrouter", "model": "google/gemini-2.5-flash"}}}
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode("anthropic", "claude-opus-4-8", cfg) == "text"

    def test_explicit_supports_vision_false_still_forces_text_for_opus(self):
        cfg = {"model": {"supports_vision": False}}
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode("claude-oauth", "claude-opus-4-8", cfg) == "text"

    def test_openai_is_not_redirected_to_openrouter_during_vision_lookup(self):
        """Regression: direct models.dev providers like ``openai`` must look up ``openai``, not
        the ``openrouter`` aggregator alias."""
        registry = {
            "openai": {
                "id": "openai",
                "models": {
                    "gpt-4o": {"id": "gpt-4o", "modalities": {"input": ["text", "image"]}},
                },
            },
        }
        with patch("agent.models_dev.fetch_models_dev", return_value=registry):
            assert decide_image_input_mode("openai", "gpt-4o", {}) == "native"

    def test_nous_alias_preserves_runtime_and_providers_block_custom_base_url(self):
        """Greptile P1: an alias with a runtime-only or alias-keyed custom base_url must not
        skip the Portal endpoint check and borrow production modalities for a proxy."""
        from agent.auxiliary_client import scoped_runtime_main

        with patch("agent.models_dev.fetch_models_dev", return_value={}), patch(
            "hermes_cli.models_reasoning_caps.nous_model_supports_vision", return_value=True
        ):
            with scoped_runtime_main({
                "provider": "nous-portal",
                "model": "anthropic/claude-opus-4.8",
                "base_url": "https://proxy.example.test/v1",
            }):
                assert decide_image_input_mode("nous-portal", "anthropic/claude-opus-4.8", {}) == "text"
                assert decide_image_input_mode("nous", "anthropic/claude-opus-4.8", {}) == "text"

            alias_cfg = {"providers": {"nous-portal": {"base_url": "https://proxy.example.test/v1"}}}
            assert decide_image_input_mode("nous-portal", "anthropic/claude-opus-4.8", alias_cfg) == "text"

    def test_mixed_case_provider_honors_lowercase_providers_override(self):
        """A2: mixed-case provider names like ``Anthropic`` must still hit lowercase
        ``providers.anthropic.models.<model>.supports_vision: false`` overrides."""
        cfg = {"providers": {"anthropic": {"models": {"claude-opus-4-8": {"supports_vision": False}}}}}
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode("Anthropic", "claude-opus-4-8", cfg) == "text"

    def test_raw_alias_model_overrides_stay_authoritative(self, tmp_path, monkeypatch):
        """A3: ``model_overrides`` keyed by a raw provider alias (e.g. ``claude-oauth``) must
        remain authoritative instead of being bypassed after canonicalization to ``anthropic``."""
        import hermes_yaml as yaml

        (tmp_path / "config.yaml").write_text(yaml.safe_dump({
            "model_overrides": {"claude-oauth": {"claude-opus-4-8": {"supports_vision": False}}},
        }), encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode("claude-oauth", "claude-opus-4-8", {}) == "text"

        # Per-alias _default override also wins over the Claude fill-gap on a catalog miss,
        # even when a global _default sets another field (A3).
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({
            "model_overrides": {
                "_default": {"context_window": 500000},
                "claude-oauth": {"_default": {"supports_vision": False}},
            },
        }), encoding="utf-8")
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode("claude-oauth", "claude-opus-4-8-fast", {}) == "text"

        # A6: suffix-keyed (:cloud) text-only catalog hit counts as a catalog hit, so a per-alias
        # _default.supports_vision: true must NOT override it.
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({
            "model_overrides": {"claude-oauth": {"_default": {"supports_vision": True}}},
        }), encoding="utf-8")
        cloud_registry = {
            "anthropic": {
                "id": "anthropic",
                "models": {
                    "claude-text-only:cloud": {
                        "id": "claude-text-only:cloud",
                        "modalities": {"input": ["text"]},
                    },
                },
            },
        }
        with patch("agent.models_dev.fetch_models_dev", return_value=cloud_registry):
            assert decide_image_input_mode("claude-oauth", "claude-text-only", {}) == "text"

        # A3 (inline cfg): model_overrides passed via cfg must apply even with empty on-disk config.
        (tmp_path / "config.yaml").write_text("{}\n", encoding="utf-8")
        inline_cfg = {
            "model_overrides": {"claude-oauth": {"claude-opus-4-8": {"supports_vision": False}}},
        }
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode("claude-oauth", "claude-opus-4-8", inline_cfg) == "text"

        # A8: partial raw-alias model entry preserves canonical explicit fields (supports_vision: false).
        merged_cfg = {
            "model_overrides": {
                "claude-oauth": {"claude-opus-4-8": {"context_window": 300000}},
                "anthropic": {"claude-opus-4-8": {"supports_vision": False}},
            },
        }
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert decide_image_input_mode("claude-oauth", "claude-opus-4-8", merged_cfg) == "text"
