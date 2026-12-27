"""Invariants for the native-embed history budgets (#112095).

A native ``vision_analyze`` result is re-sent on every later API call, so (1) a delegated subagent
may not embed the same image without limit and (2) the per-embed byte budget must follow
``vision.embed_target_bytes`` instead of a hardcoded 256 KB.
"""
from __future__ import annotations

import asyncio
import json
import random

import pytest

from agent.delegation_context import delegated_child_context
from hermes_cli.config import get_config_path
from tools import vision_tools_history_budget as budget
from tools.vision_tools import _vision_analyze_native

PIL = pytest.importorskip("PIL.Image")


@pytest.fixture(autouse=True)
def _fresh_counters():
    with budget._repeat_lock:
        budget._repeat_counts.clear()
    yield
    with budget._repeat_lock:
        budget._repeat_counts.clear()


def _write_config(text: str) -> None:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _png(path, size=(16, 16), noisy=False):
    img = PIL.new("RGB", size, (200, 40, 40))
    if noisy:
        rnd = random.Random(7)
        img.putdata([(rnd.randrange(256), rnd.randrange(256), rnd.randrange(256))
                     for _ in range(size[0] * size[1])])
    img.save(path)
    return str(path)


def _load(image, region=None):
    return asyncio.get_event_loop().run_until_complete(_vision_analyze_native(image, "q", region=region))


def _embedded(result) -> bool:
    return isinstance(result, dict) and result.get("_multimodal") is True


def _embed_len(result) -> int:
    return len(next(p["image_url"]["url"] for p in result["content"] if p.get("type") == "image_url"))


class TestRepeatCap:
    def test_delegated_subagent_is_refused_after_three_loads_of_one_image(self, tmp_path):
        """Full loads and region crops of the same file share one counter; the refusal names the
        knob and tells the model to answer from what it already has (no fourth embed)."""
        shot = _png(tmp_path / "shot.png")
        with delegated_child_context("child-session"):
            assert _embedded(_load(shot))
            assert _embedded(_load(shot, region=[0, 0, 8, 8]))
            assert _embedded(_load(shot))
            refused = _load(shot, region=[4, 4, 12, 12])
            other = _load(_png(tmp_path / "other.png"))
        assert isinstance(refused, str)
        payload = json.loads(refused)
        assert payload["success"] is False
        assert "already been loaded" in payload["error"] and "max_calls_per_image" in payload["error"]
        assert _embedded(other), "a different image in the same session is not affected"

    def test_parallel_batch_on_one_image_cannot_overshoot_the_cap(self, tmp_path):
        """The executor runs a tool batch concurrently: 6 simultaneous loads of one image with cap 3
        must yield exactly 3 embeds — the slot is reserved atomically, not check-then-record."""
        import contextvars
        import threading

        shot = _png(tmp_path / "shot.png")
        results = [None] * 6

        def one(i):
            results[i] = _embedded(asyncio.new_event_loop().run_until_complete(_vision_analyze_native(shot, "q")))

        with delegated_child_context("child-parallel"):
            threads = [threading.Thread(target=contextvars.copy_context().run, args=(one, i)) for i in range(6)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        assert sum(results) == 3
        assert budget._repeat_counts[("child-parallel", budget._image_key(shot))] == 3

    def test_failed_embed_releases_its_reserved_slot(self, tmp_path):
        """A refused/failed load (missing file) must not burn one of the three slots."""
        shot = _png(tmp_path / "shot.png")
        with delegated_child_context("child-release"):
            for _ in range(3):
                assert json.loads(_load(str(tmp_path / "missing.png")))["success"] is False
            assert all(_embedded(_load(shot)) for _ in range(3))
        assert ("child-release", budget._image_key(str(tmp_path / "missing.png"))) not in budget._repeat_counts

    def test_main_agent_is_unlimited_unless_configured(self, tmp_path):
        shot = _png(tmp_path / "shot.png")
        assert all(_embedded(_load(shot)) for _ in range(5))

        _write_config("vision:\n  max_calls_per_image: 1\n")
        with budget._repeat_lock:
            budget._repeat_counts.clear()
        assert _embedded(_load(shot))
        assert json.loads(_load(shot))["success"] is False


class TestEmbedTargetBytes:
    def test_native_embed_follows_configured_budget(self, tmp_path):
        """A 400x400 noisy PNG (~160 KB base64) rides under the 256 KB default untouched, and is
        shrunk once ``vision.embed_target_bytes`` drops to 64 KiB."""
        dense = _png(tmp_path / "dense.png", size=(400, 400), noisy=True)
        default_len = _embed_len(_load(dense))
        assert 65536 < default_len <= budget._DEFAULT_EMBED_TARGET_BYTES

        _write_config("vision:\n  embed_target_bytes: 65536\n")
        assert _embed_len(_load(dense)) <= 65536

    @pytest.mark.parametrize("raw, expected", [
        ("not-a-number", budget._DEFAULT_EMBED_TARGET_BYTES),
        ("true", budget._DEFAULT_EMBED_TARGET_BYTES),
        ("1", budget._MIN_EMBED_TARGET_BYTES),
        (str(64 * 1024 * 1024), budget._MAX_EMBED_TARGET_BYTES),
    ])
    def test_bad_or_extreme_values_are_clamped_to_the_safe_range(self, raw, expected):
        _write_config(f"vision:\n  embed_target_bytes: {raw}\n")
        assert budget.resolve_embed_target_bytes() == expected


class TestNativeTurnDedupe:
    """An image the surface already attached natively to the active user turn must not be embedded
    a second time by ``vision_analyze`` in the same request (#76411)."""

    def test_same_image_in_active_turn_returns_text_not_a_second_embed(self, tmp_path):
        from agent.image_routing import build_native_content_parts
        same, other = _png(tmp_path / "same.png"), _png(tmp_path / "other.png", noisy=True)
        parts, skipped = build_native_content_parts("look", [same])
        assert not skipped
        from gateway.session_ingress_media import capture_native_media, short_media_path
        from pathlib import Path
        retained = Path(capture_native_media([Path(same)])[0]["path"])
        from agent.image_replay import shorten_attachment_notes
        quoted = Path(capture_native_media([Path(other)])[0]["path"])
        caption = f"Repeat:\n[Image attached at: {quoted}]\n```\n[Image attached at: example.png]\n```"
        native, _ = build_native_content_parts(caption, [str(retained)])
        row = {"role": "user", "content": native}
        shorten_attachment_notes([row])
        assert row["content"][0]["text"] == f"{caption}\n\n[Image attached at: {short_media_path(retained) or retained}]"
        with budget.native_turn_images(native):
            assert not _embedded(_load(str(short_media_path(retained) or retained)))
            assert _embedded(_load(str(short_media_path(quoted) or quoted)))
        with budget.native_turn_images(parts):
            result = _load(same)
            assert not _embedded(result)
            assert json.loads(result)["already_in_context"] is True
            # New detail (a crop) and a different file still embed.
            assert _embedded(_load(same, region=[0, 0, 8, 8]))
            assert _embedded(_load(other))

    def test_run_conversation_scopes_the_turn_for_the_tool_loop(self, tmp_path, monkeypatch):
        """Production wiring: ``run_conversation`` with a native-parts user message; the model
        calls ``vision_analyze`` on the attached path from the tool loop and gets the text
        result, not a second embed. After the turn the scope is gone and the image embeds again."""
        from types import SimpleNamespace

        from agent.image_routing import build_native_content_parts
        from run_agent import AIAgent
        from tools import vision_tools

        same = _png(tmp_path / "same.png")
        parts, skipped = build_native_content_parts("look", [same])
        assert not skipped
        tool_results = []

        def _tool_call_turn():
            call = SimpleNamespace(id="call_1", type="function", function=SimpleNamespace(
                name="vision_analyze", arguments=json.dumps({"image_url": same, "question": "q"})))
            msg = SimpleNamespace(content=None, reasoning=None, tool_calls=[call])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], usage=None)

        def _final_turn():
            msg = SimpleNamespace(content="done", reasoning=None, tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=None)

        class _Completions:
            calls = 0

            def create(self, **kwargs):
                self.calls += 1
                return _tool_call_turn() if self.calls == 1 else _final_turn()

        def _dispatch(name, args, task_id=None, **kwargs):
            assert name == "vision_analyze"
            result = asyncio.new_event_loop().run_until_complete(
                vision_tools._handle_vision_analyze(args, task_id=task_id))
            tool_results.append(result)
            return result

        monkeypatch.setattr("agent.process_bootstrap.OpenAI",
                            lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=_Completions())))
        monkeypatch.setattr("tools.schemas.get_tool_definitions",
                            lambda *a, **kw: [{"function": {"name": "vision_analyze"}}])
        monkeypatch.setattr("tools.calls.handle_function_call", _dispatch)
        monkeypatch.setattr(vision_tools, "_should_use_native_vision_fast_path", lambda: True)

        agent = AIAgent(model="test-model", api_key="test-key", base_url="http://localhost:8080/v1",
                        platform="cli", max_iterations=3, quiet_mode=True, skip_memory=True)
        agent._disable_streaming = True
        result = agent.run_conversation(parts)

        assert result["final_response"].startswith("done")
        assert len(tool_results) == 1
        assert not _embedded(tool_results[0])
        assert json.loads(tool_results[0])["already_in_context"] is True
        # The scope ended with the turn: a later load (after compression) embeds again.
        assert _embedded(asyncio.new_event_loop().run_until_complete(_vision_analyze_native(same, "q")))


def _embed_url(result) -> str:
    return next(p["image_url"]["url"] for p in result["content"] if p.get("type") == "image_url")


def _noise_patch_png(path, size, patch_size=(500, 500)):
    """RGB PNG of ``size`` with an incompressible noise patch at (0, 0) so the file exceeds 256 KiB."""
    import os

    img = PIL.new("RGB", size, (30, 40, 50))
    pw, ph = min(patch_size[0], size[0]), min(patch_size[1], size[1])
    patch = PIL.frombytes("RGB", (pw, ph), os.urandom(pw * ph * 3))
    img.paste(patch, (0, 0))
    img.save(path, format="PNG")
    return path


class TestLosslessPngPassthrough:
    """Opt-in ``vision.lossless_passthrough`` & ``vision.lossless_max_bytes`` invariants (#176482)."""

    def test_defaults_disable_passthrough_and_use_16_mib_raw_cap(self):
        from hermes_cli.config_defaults import DEFAULT_CONFIG

        assert DEFAULT_CONFIG["vision"]["lossless_passthrough"] is False
        assert DEFAULT_CONFIG["vision"]["lossless_max_bytes"] == 16 * 1024 * 1024
        assert DEFAULT_CONFIG["vision"]["embed_target_bytes"] == 256 * 1024
        assert budget._MAX_EMBED_TARGET_BYTES == 4 * 1024 * 1024
        assert budget.resolve_lossless_passthrough() is False
        assert budget.resolve_lossless_max_bytes() == 16 * 1024 * 1024
        # embed_target_bytes clamp stays decoupled at 4 MiB.
        _write_config(f"vision:\n  embed_target_bytes: {16 * 1024 * 1024}\n")
        assert budget.resolve_embed_target_bytes() == 4 * 1024 * 1024

    @pytest.mark.parametrize("raw", ['"true"', '"false"', '"yes"', "1", "0", "null", "[]", "{}"])
    def test_invalid_lossless_passthrough_fails_closed(self, raw):
        _write_config(f"vision:\n  lossless_passthrough: {raw}\n")
        assert budget.resolve_lossless_passthrough() is False

    @pytest.mark.parametrize("raw, expected", [("true", True), ("false", False)])
    def test_valid_yaml_bool_lossless_passthrough_accepted(self, raw, expected):
        _write_config(f"vision:\n  lossless_passthrough: {raw}\n")
        assert budget.resolve_lossless_passthrough() is expected

    @pytest.mark.parametrize("raw, expected", [
        ("not-a-number", 16 * 1024 * 1024),
        ("true", 16 * 1024 * 1024),
        ("false", 16 * 1024 * 1024),
        ("1.5", 16 * 1024 * 1024),
        ("null", 16 * 1024 * 1024),
        ("0", budget._MIN_LOSSLESS_MAX_BYTES),
        ("-5", budget._MIN_LOSSLESS_MAX_BYTES),
        (str(16 * 1024 * 1024), 16 * 1024 * 1024),
        (str(32 * 1024 * 1024), budget._MAX_LOSSLESS_MAX_BYTES),
    ])
    def test_lossless_max_bytes_rejects_bad_values_and_clamps(self, raw, expected):
        _write_config(f"vision:\n  lossless_max_bytes: {raw}\n")
        assert budget.resolve_lossless_max_bytes() == expected

    def test_default_off_keeps_1568px_jpeg_fallback(self, tmp_path, caplog):
        shot = _noise_patch_png(tmp_path / "shot.png", (1800, 1000))
        with caplog.at_level("INFO", logger="tools.vision_tools"):
            res = _load(str(shot))
        assert _embedded(res)
        url = _embed_url(res)
        assert url.startswith("data:image/jpeg;base64,")
        assert "downscaled" in res["content"][0]["text"]
        assert "lossless PNG passthrough falling back" not in caplog.text

    @pytest.mark.parametrize("size", [(1800, 1000), (2560, 1440), (3840, 2160)])
    def test_enabled_passes_eligible_png_through_byte_identically(self, tmp_path, monkeypatch, size):
        import base64
        from io import BytesIO

        from tools import vision_tools

        _write_config("vision:\n  lossless_passthrough: true\n")
        monkeypatch.setattr(vision_tools, "_active_vision_provider", lambda: "anthropic")
        shot = _noise_patch_png(tmp_path / f"shot_{size[0]}x{size[1]}.png", size)
        raw_bytes = shot.read_bytes()
        assert budget._DEFAULT_EMBED_TARGET_BYTES < len(raw_bytes) <= 16 * 1024 * 1024

        async def _fail_if_resized(*args, **kwargs):
            raise AssertionError("_resize_prepared must not be called for an eligible lossless PNG")

        monkeypatch.setattr(vision_tools, "_resize_prepared", _fail_if_resized)

        res = _load(str(shot))
        assert _embedded(res)
        url = _embed_url(res)
        assert url.startswith("data:image/png;base64,")
        payload = base64.b64decode(url.partition(",")[2])
        assert payload == raw_bytes
        with PIL.open(BytesIO(payload)) as out:
            assert out.size == size
        assert "downscaled" not in res["content"][0]["text"]

    def test_lossless_max_bytes_measures_raw_png_bytes_not_data_url_length(self, tmp_path, monkeypatch, caplog):
        import base64

        from tools import vision_tools

        monkeypatch.setattr(vision_tools, "_active_vision_provider", lambda: "anthropic")
        shot = _noise_patch_png(tmp_path / "raw_vs_b64.png", (1800, 1000))
        raw_size = shot.stat().st_size
        data_url_len = len(f"data:image/png;base64,{base64.b64encode(shot.read_bytes()).decode('ascii')}")
        # Choose a cap strictly between raw byte size and base64 data-URL length.
        cap_between = raw_size + (data_url_len - raw_size) // 4
        assert raw_size < cap_between < data_url_len

        _write_config(f"vision:\n  lossless_passthrough: true\n  lossless_max_bytes: {cap_between}\n")
        ok_res = _load(str(shot))
        assert _embedded(ok_res)
        assert _embed_url(ok_res).startswith("data:image/png;base64,")

        # Below raw size triggers resize/JPEG fallback with a reason log.
        _write_config(f"vision:\n  lossless_passthrough: true\n  lossless_max_bytes: {max(65536, raw_size - 1)}\n")
        with caplog.at_level("INFO", logger="tools.vision_tools"):
            fb_res = _load(str(shot))
        assert _embedded(fb_res)
        assert _embed_url(fb_res).startswith("data:image/jpeg;base64,")
        assert "vision.lossless_max_bytes" in caplog.text

    @pytest.mark.parametrize("provider, label, max_bytes, max_dim, max_patches", [
        ("anthropic", "anthropic", 5_000_000, 8000, None),
        ("claude", "anthropic", 5_000_000, 8000, None),
        ("anthropic-direct", "anthropic", 5_000_000, 8000, None),
        ("bedrock", "conservative", 4 * 1024 * 1024, 4096, None),
        ("vertex", "conservative", 4 * 1024 * 1024, 4096, None),
        ("google-vertex", "conservative", 4 * 1024 * 1024, 4096, None),
        ("anthropic-vertex", "conservative", 4 * 1024 * 1024, 4096, None),
        ("unknown-proxy", "conservative", 4 * 1024 * 1024, 4096, None),
        ("", "conservative", 4 * 1024 * 1024, 4096, None),
        ("nebius", "nebius", 10 * 1024 * 1024, 4096, None),
        ("openai-codex", "openai-codex", 4 * 1024 * 1024, 8000, 30_000),
        ("nous", "nous", 4 * 1024 * 1024, 4096, None),
    ])
    def test_provider_image_limit_mapping(self, provider, label, max_bytes, max_dim, max_patches):
        limits = budget.resolve_provider_image_limits(provider)
        assert (limits.label, limits.max_data_url_bytes, limits.max_dimension, limits.max_patches) == (
            label, max_bytes, max_dim, max_patches,
        )

    def test_enabled_enforces_provider_payload_limits_before_send(self, tmp_path, monkeypatch, caplog):
        import os

        from tools import vision_tools

        _write_config("vision:\n  lossless_passthrough: true\n  lossless_max_bytes: 16777216\n")
        # ~4.3 MiB raw / ~5.7 MiB data URL: passes raw 16 MiB cap and _MAX_BASE64_BYTES (20 MiB),
        # exceeds Anthropic (5 MB) and conservative fallback (4 MiB), fits Nebius (10 MiB).
        mid = tmp_path / "mid_provider.png"
        PIL.frombytes("RGB", (1200, 1200), os.urandom(1200 * 1200 * 3)).save(mid, format="PNG")
        assert mid.stat().st_size < 16 * 1024 * 1024
        assert mid.stat().st_size * 4 // 3 > 5_000_000

        for provider in ("anthropic", "nous", "unknown-proxy"):
            caplog.clear()
            monkeypatch.setattr(vision_tools, "_active_vision_provider", lambda p=provider: p)
            with caplog.at_level("INFO", logger="tools.vision_tools"):
                res = _load(str(mid))
            assert _embedded(res)
            assert _embed_url(res).startswith("data:image/jpeg;base64,"), provider
            assert "lossless PNG passthrough falling back" in caplog.text, provider

        monkeypatch.setattr(vision_tools, "_active_vision_provider", lambda: "nebius")
        nebius_ok = _load(str(mid))
        assert _embedded(nebius_ok)
        assert _embed_url(nebius_ok).startswith("data:image/png;base64,")

        # ~8.2 MiB raw / ~10.9 MiB data URL exceeds Nebius's 10 MiB single-image cap.
        huge = tmp_path / "over_nebius.png"
        PIL.frombytes("RGB", (1650, 1650), os.urandom(1650 * 1650 * 3)).save(huge, format="PNG")
        assert huge.stat().st_size * 4 // 3 > 10 * 1024 * 1024
        caplog.clear()
        with caplog.at_level("INFO", logger="tools.vision_tools"):
            nebius_fb = _load(str(huge))
        assert _embedded(nebius_fb)
        assert _embed_url(nebius_fb).startswith("data:image/jpeg;base64,")
        assert "nebius" in caplog.text

    def test_codex_patch_limit_enforced_before_send(self, tmp_path, monkeypatch, caplog):
        from tools import vision_tools

        assert budget.resolve_provider_image_limits("openai-codex").max_patches == 30_000
        _write_config("vision:\n  lossless_passthrough: true\n")
        monkeypatch.setattr(vision_tools, "_active_vision_provider", lambda: "openai-codex")
        # Raise global 4096 px ceiling in this test only so Codex's 30,000-patch gate fires directly.
        monkeypatch.setattr(vision_tools, "_LOSSLESS_MAX_DIMENSION", 8000)
        wide = tmp_path / "codex_patches.png"
        PIL.new("RGB", (5600, 5600), (20, 40, 60)).save(wide, format="PNG")  # 30,625 patches > 30,000

        with caplog.at_level("INFO", logger="tools.vision_tools"):
            res = _load(str(wide))
        assert _embedded(res)
        assert _embed_url(res).startswith("data:image/jpeg;base64,")
        assert "patch count" in caplog.text and "openai-codex" in caplog.text

    def test_png_dimensions_rejects_forged_ihdr_chunk(self, tmp_path):
        from tools.vision_tools_image_prep import _png_dimensions

        forged = tmp_path / "forged.png"
        forged.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dFAKE" + (10).to_bytes(4, "big") + (10).to_bytes(4, "big"))
        assert _png_dimensions(forged) is None

    @pytest.mark.parametrize("size", [(4097, 100), (100, 4097)])
    def test_enabled_over_4096px_falls_back_to_jpeg(self, tmp_path, size):
        _write_config("vision:\n  lossless_passthrough: true\n")
        wide = tmp_path / f"over_{size[0]}x{size[1]}.png"
        PIL.new("RGB", size, (40, 80, 120)).save(wide, format="PNG")

        res = _load(str(wide))
        assert _embedded(res)
        url = _embed_url(res)
        assert url.startswith("data:image/jpeg;base64,")
        assert "downscaled" in res["content"][0]["text"]

    @pytest.mark.parametrize("fmt, ext", [("JPEG", ".jpg"), ("WEBP", ".webp")])
    def test_enabled_leaves_non_png_behavior_unchanged(self, tmp_path, fmt, ext):
        import os

        _write_config("vision:\n  lossless_passthrough: true\n")
        path = tmp_path / f"photo{ext}"
        img = PIL.frombytes("RGB", (1800, 1000), os.urandom(1800 * 1000 * 3))
        img.save(path, format=fmt)

        res = _load(str(path))
        assert _embedded(res)
        url = _embed_url(res)
        assert url.startswith("data:image/jpeg;base64,")
        assert "downscaled" in res["content"][0]["text"]

    def test_region_crops_follow_same_eligibility_and_fallback_rules(self, tmp_path):
        import base64
        from io import BytesIO

        _write_config("vision:\n  lossless_passthrough: true\n")
        canvas = _noise_patch_png(tmp_path / "canvas.png", (4500, 1200))

        # Eligible crop: 1800x1000 (<= 4096 px, > 256 KiB, <= 4 MiB) stays lossless PNG.
        ok_res = _load(str(canvas), region=[0, 0, 1800, 1000])
        assert _embedded(ok_res)
        ok_url = _embed_url(ok_res)
        assert ok_url.startswith("data:image/png;base64,")
        with PIL.open(BytesIO(base64.b64decode(ok_url.partition(",")[2]))) as out:
            assert out.size == (1800, 1000)
        ok_text = ok_res["content"][0]["text"]
        assert "cropped region" in ok_text
        assert "downscaled" not in ok_text

        # Ineligible crop: 4100x1000 (> 4096 px) falls back to JPEG with both notes.
        big_res = _load(str(canvas), region=[0, 0, 4100, 1000])
        assert _embedded(big_res)
        big_url = _embed_url(big_res)
        assert big_url.startswith("data:image/jpeg;base64,")
        big_text = big_res["content"][0]["text"]
        assert "cropped region" in big_text
        assert "downscaled" in big_text

    @pytest.mark.parametrize("fmt, ext", [("JPEG", ".jpg"), ("WEBP", ".webp")])
    def test_normalized_non_png_sources_do_not_qualify(self, tmp_path, monkeypatch, fmt, ext):
        import os

        from tools import vision_tools_image_prep

        _write_config("vision:\n  lossless_passthrough: true\n")
        # Force normalization to PNG (mirrors managed llama-server rejecting WebP).
        monkeypatch.setattr(vision_tools_image_prep, "_supported_media_types", lambda: frozenset({"image/png"}))
        path = tmp_path / f"normalized{ext}"
        img = PIL.new("RGB", (1800, 1000), (30, 40, 50))
        img.paste(PIL.frombytes("RGB", (500, 500), os.urandom(500 * 500 * 3)), (0, 0))
        img.save(path, format=fmt)

        res = _load(str(path))
        assert _embedded(res)
        url = _embed_url(res)
        assert url.startswith("data:image/jpeg;base64,")
        assert "downscaled" in res["content"][0]["text"]

    @pytest.mark.parametrize("fmt, ext", [("JPEG", ".jpg"), ("WEBP", ".webp")])
    def test_non_png_region_crops_do_not_qualify(self, tmp_path, fmt, ext):
        import os

        _write_config("vision:\n  lossless_passthrough: true\n")
        path = tmp_path / f"canvas{ext}"
        img = PIL.new("RGB", (2400, 1200), (30, 40, 50))
        img.paste(PIL.frombytes("RGB", (500, 500), os.urandom(500 * 500 * 3)), (0, 0))
        img.save(path, format=fmt)

        # Crop is 1800x1000 saved as PNG by _crop_image_region, but original source is not PNG.
        res = _load(str(path), region=[0, 0, 1800, 1000])
        assert _embedded(res)
        url = _embed_url(res)
        assert url.startswith("data:image/jpeg;base64,")
        text = res["content"][0]["text"]
        assert "cropped region" in text
        assert "downscaled" in text

    def test_corrupt_png_and_hard_limit_still_rejected_when_enabled(self, tmp_path, monkeypatch):
        import base64
        import os

        from tools import vision_tools

        _write_config("vision:\n  lossless_passthrough: true\n")
        tiny_png = base64.b64decode(
            b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
        )
        truncated = tmp_path / "truncated.png"
        truncated.write_bytes(tiny_png[:-22])
        bad_res = _load(str(truncated))
        assert isinstance(bad_res, str)
        assert json.loads(bad_res)["success"] is False

        # Hard base64 ceiling still rejects unshrinkable payloads even with passthrough enabled.
        big = tmp_path / "huge.png"
        PIL.frombytes("RGB", (600, 600), os.urandom(600 * 600 * 3)).save(big, format="PNG")
        monkeypatch.setattr(vision_tools, "_MAX_BASE64_BYTES", 50_000)
        monkeypatch.setattr(vision_tools, "_import_pillow_for_resize", lambda: None)
        over_res = _load(str(big))
        assert isinstance(over_res, str)
        payload = json.loads(over_res)
        assert payload["success"] is False
        assert "too large" in payload["error"].lower()
