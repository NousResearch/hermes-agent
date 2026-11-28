"""Tests for agent/image_routing.py — the per-turn image input mode decision."""

from __future__ import annotations

import base64
from pathlib import Path
from unittest.mock import patch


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
        assert _resolve_inference_api_key(cfg, "custom:remote") == key

    def test_resolve_inference_api_key_custom_providers_list(self):
        from agent.image_routing import _resolve_inference_api_key

        key = _fake_key("list")
        cfg = {
            "model": {"provider": "remote"},
            "custom_providers": [
                {"name": "remote", "base_url": "https://x/v1", "api_key": key}
            ],
        }
        assert _resolve_inference_api_key(cfg, "remote") == key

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


class TestCodexContextVariantVisionLookup:
    """Issue #102189: a VALID Codex ``-900k`` picker variant is an alias of its base slug, so the
    vision-capability lookup must key on the base while ineligible ``-900k`` strings gain nothing."""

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
        # Ineligible alias: looked up verbatim, no capability gained.
        assert image_routing._probe_models_dev("openai-codex", "gpt-5.5-900k", {}) is None
        assert seen[-1] == "gpt-5.5-900k"


# ─── Top-level model.supports_vision scoping (#161016) ────────────────────────


def _write_temp_hermes_config(tmp_path: Path, monkeypatch, data: dict) -> dict:
    """Write config.yaml into an isolated HERMES_HOME and load it via load_config()."""
    import hermes_yaml as yaml
    from hermes_cli.config import load_config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return load_config()


def _seed_offline_models_dev(monkeypatch, providers: dict | None = None) -> None:
    """Pin models_dev in-process cache so real _lookup_supports_vision performs zero network I/O."""
    from agent import models_dev

    monkeypatch.setattr(models_dev, "_models_dev_cache", providers or {})
    monkeypatch.setattr(models_dev, "_models_dev_cache_time", float("inf"))


class TestTopLevelSupportsVisionScopedToDefault:
    """Top-level ``model.supports_vision`` applies ONLY to the configured default
    ``(model.provider, model.default)`` and never leaks across ``/model`` switches."""

    def test_configured_default_keeps_top_level_supports_vision(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "custom:my-proxy",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(monkeypatch)

        assert _supports_vision_override(cfg, "custom", "my-vl-model", requested_provider="custom:my-proxy") is True
        assert _lookup_supports_vision("custom", "my-vl-model", cfg, requested_provider="custom:my-proxy") is True
        assert decide_image_input_mode("custom", "my-vl-model", cfg, requested_provider="custom:my-proxy") == "native"

        assert _supports_vision_override(cfg, "custom:my-proxy", "my-vl-model") is True
        assert decide_image_input_mode("custom:my-proxy", "my-vl-model", cfg) == "native"

    def test_same_provider_switch_does_not_inherit_top_level_supports_vision(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "custom:my-proxy",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(monkeypatch)

        assert _supports_vision_override(
            cfg, "custom", "my-text-only-model", requested_provider="custom:my-proxy"
        ) is None
        assert _lookup_supports_vision(
            "custom", "my-text-only-model", cfg, requested_provider="custom:my-proxy"
        ) is None
        assert decide_image_input_mode(
            "custom", "my-text-only-model", cfg, requested_provider="custom:my-proxy"
        ) == "text"
        assert decide_image_input_mode("custom:my-proxy", "my-text-only-model", cfg) == "text"

    def test_cross_provider_switch_does_not_inherit_top_level_supports_vision(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "custom:my-proxy",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(
            monkeypatch,
            {
                "openrouter": {
                    "id": "openrouter",
                    "models": {
                        "qwen/qwen3-coder": {
                            "id": "qwen/qwen3-coder",
                            "attachment": False,
                            "modalities": {"input": ["text"], "output": ["text"]},
                        },
                    },
                }
            },
        )

        # Cross-provider switch to a text-only built-in provider/model.
        assert _supports_vision_override(cfg, "openrouter", "qwen/qwen3-coder") is None
        assert _lookup_supports_vision("openrouter", "qwen/qwen3-coder", cfg) is False
        assert decide_image_input_mode("openrouter", "qwen/qwen3-coder", cfg) == "text"

        # Switching to another custom proxy keeping even the same model name must not match default provider.
        assert _supports_vision_override(
            cfg, "custom", "my-vl-model", requested_provider="custom:other-proxy"
        ) is None
        assert decide_image_input_mode(
            "custom", "my-vl-model", cfg, requested_provider="custom:other-proxy"
        ) == "text"

    def test_per_model_override_beats_top_level_supports_vision(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "custom:my-proxy",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "providers": {
                    "custom:my-proxy": {
                        "base_url": "http://127.0.0.1:8000/v1",
                        "models": {
                            "my-vl-model": {"supports_vision": False},
                        },
                    }
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(monkeypatch)

        assert _supports_vision_override(cfg, "custom", "my-vl-model", requested_provider="custom:my-proxy") is False
        assert decide_image_input_mode("custom", "my-vl-model", cfg, requested_provider="custom:my-proxy") == "text"

    def test_legacy_custom_providers_per_model_override_beats_top_level(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "custom:local-proxy",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "custom_providers": [
                    {
                        "name": "Local Proxy",
                        "provider_key": "local-proxy",
                        "base_url": "http://127.0.0.1:8001/v1",
                        "models": {"my-vl-model": {"supports_vision": False}},
                    }
                ],
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(monkeypatch)

        assert _supports_vision_override(
            cfg, "custom", "my-vl-model", requested_provider="custom:local-proxy"
        ) is False
        assert decide_image_input_mode(
            "custom", "my-vl-model", cfg, requested_provider="custom:local-proxy"
        ) == "text"

    def test_vision_to_vision_switch_still_resolves_via_catalog(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "custom:my-proxy",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(
            monkeypatch,
            {
                "openrouter": {
                    "id": "openrouter",
                    "models": {
                        "anthropic/claude-sonnet-4": {
                            "id": "anthropic/claude-sonnet-4",
                            "attachment": True,
                            "modalities": {"input": ["text", "image"], "output": ["text"]},
                        },
                    },
                }
            },
        )

        # Override abstains (different provider+model), while real catalog lookup confirms vision.
        assert _supports_vision_override(cfg, "openrouter", "anthropic/claude-sonnet-4") is None
        assert _lookup_supports_vision("openrouter", "anthropic/claude-sonnet-4", cfg) is True
        assert decide_image_input_mode("openrouter", "anthropic/claude-sonnet-4", cfg) == "native"

    def test_vision_tools_native_fast_path_stops_after_model_switch(self, tmp_path, monkeypatch):
        import asyncio
        from unittest.mock import AsyncMock
        from agent.auxiliary_client import reset_runtime_main, set_runtime_main
        from tools import vision_tools

        _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "custom:my-proxy",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(monkeypatch)
        monkeypatch.setattr(vision_tools, "_vision_analyze_native", AsyncMock(return_value="native-path"))
        monkeypatch.setattr(vision_tools, "vision_analyze_tool", AsyncMock(return_value="aux-path"))

        tok = set_runtime_main("custom", "my-vl-model", requested_provider="custom:my-proxy")
        try:
            assert vision_tools._should_use_native_vision_fast_path() is True
            res = asyncio.run(vision_tools._handle_vision_analyze({"image_url": "x.png", "question": "q"}))
            assert res == "native-path"
        finally:
            reset_runtime_main(tok)

        # Same provider, switched to text-only model: fast path must stop.
        tok = set_runtime_main("custom", "my-text-only-model", requested_provider="custom:my-proxy")
        try:
            assert vision_tools._should_use_native_vision_fast_path() is False
            res = asyncio.run(vision_tools._handle_vision_analyze({"image_url": "x.png", "question": "q"}))
            assert res == "aux-path"
        finally:
            reset_runtime_main(tok)

        # Same model name on a DIFFERENT custom proxy: fast path must also stop.
        tok = set_runtime_main("custom", "my-vl-model", requested_provider="custom:other-proxy")
        try:
            assert vision_tools._should_use_native_vision_fast_path() is False
        finally:
            reset_runtime_main(tok)

    def test_builtin_provider_alias_matches_canonical_when_catalog_empty(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "google-gemini",
                    "default": "gemini-custom-vision",
                    "supports_vision": True,
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        # Empty models.dev cache must NOT misclassify a built-in alias as custom-routed.
        _seed_offline_models_dev(monkeypatch, {})

        assert _supports_vision_override(cfg, "gemini", "gemini-custom-vision") is True
        assert _lookup_supports_vision("gemini", "gemini-custom-vision", cfg) is True
        assert decide_image_input_mode("gemini", "gemini-custom-vision", cfg) == "native"

        # Switching away from the configured default model still drops the override.
        assert _supports_vision_override(cfg, "gemini", "gemini-text-only") is None
        assert decide_image_input_mode("gemini", "gemini-text-only", cfg) == "text"

    def test_unknown_provider_string_does_not_match_bare_custom(self, tmp_path, monkeypatch):
        cfg = _write_temp_hermes_config(
            tmp_path,
            monkeypatch,
            {
                "model": {
                    "provider": "nonexistent-typo-provider",
                    "default": "my-vl-model",
                    "supports_vision": True,
                },
                "agent": {"image_input_mode": "auto"},
            },
        )
        _seed_offline_models_dev(monkeypatch, {})

        assert _supports_vision_override(cfg, "custom", "my-vl-model") is None
        assert _lookup_supports_vision("custom", "my-vl-model", cfg) is None
        assert decide_image_input_mode("custom", "my-vl-model", cfg) == "text"
