"""Tests for the FAL video gen plugin — family routing, payload shape."""

from __future__ import annotations

import json
from unittest.mock import Mock

import pytest

from agent import video_gen_registry


@pytest.fixture(autouse=True)
def _reset_registry(monkeypatch):
    video_gen_registry._reset_for_tests()
    # Individual tests install a fal_client fake before exercising requests.
    # Avoid making the optional SDK a prerequisite for those mocked paths.
    monkeypatch.setattr("tools.lazy_deps.ensure", lambda *args, **kwargs: None)
    yield
    video_gen_registry._reset_for_tests()


def test_kling_v3_standard_and_pro_payload_shape():
    """Kling 3.0 (v3 standard/pro): start_image_url on i2v, aspect_ratio
    dropped on i2v (schema derives it from the image), no seed/resolution
    keys, string duration 3-15, generate_audio + negative_prompt real."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    for fid in ("kling-v3", "kling-v3-pro"):
        meta = FAL_FAMILIES[fid]
        assert meta.get("image_param_key") == "start_image_url"

        # text-to-video route
        p = _build_payload(
            meta,
            prompt="a mecha lands",
            image_url=None,
            duration=7,
            aspect_ratio="16:9",
            resolution="1080p",
            negative_prompt="blurry",
            audio=True,
            seed=3,
        )
        assert p == {
            "prompt": "a mecha lands",
            "aspect_ratio": "16:9",
            "duration": "7",
            "generate_audio": True,
            "negative_prompt": "blurry",
        }, fid

        # image-to-video route: start_image_url in, aspect_ratio dropped
        p = _build_payload(
            meta,
            prompt="animate it",
            image_url="https://example.com/i.png",
            duration=20,  # clamps to 15
            aspect_ratio="16:9",
            resolution="720p",
            negative_prompt=None,
            audio=False,
            seed=None,
        )
        assert p.get("start_image_url") == "https://example.com/i.png", fid
        assert "image_url" not in p, fid
        assert "aspect_ratio" not in p, fid
        assert p["duration"] == "15", fid
        assert p["generate_audio"] is False, fid


def test_kling_45_preview_payload_matches_live_schema():
    """Kling 4.5 Preview (kling/v4.5-preview/*): `start_image_url` on i2v, integer duration clamped to 3..45,
    480p/1080p only, and no `seed`/`negative_prompt`/audio keys (neither endpoint declares them)."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload, _normalize_family_key

    kw = dict(prompt="x", duration=60, aspect_ratio="21:9", resolution="480p", negative_prompt="blurry", audio=True, seed=7)
    fam = FAL_FAMILIES["kling-v4.5-preview"]
    t2v = _build_payload(fam, image_url=None, **kw)
    assert t2v == {"prompt": "x", "aspect_ratio": "21:9", "resolution": "480p", "duration": 45}
    i2v = _build_payload(fam, image_url="https://i.png", **kw)
    assert i2v == {"prompt": "x", "start_image_url": "https://i.png", "resolution": "480p", "duration": 45}
    assert _normalize_family_key("kling/v4.5-preview/image-to-video") == "kling-v4.5-preview"
    # An omitted duration is sent as fal's own 10s default, never left for the route to fill in.
    assert _build_payload(fam, image_url=None, **{**kw, "duration": None})["duration"] == 10


def test_minimax_h3_int_duration_and_resolution_alias():
    """MiniMax H3 requires duration as a JSON integer and uses the
    768P/2K/4K resolution enum — the tool's 720p/1080p values must map."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    meta = FAL_FAMILIES["minimax-h3"]
    payload = _build_payload(
        meta,
        prompt="x",
        image_url=None,
        duration=7,
        aspect_ratio="16:9",
        resolution="720p",
        negative_prompt=None,
        audio=True,
        seed=None,
    )
    assert payload["duration"] == 7 and isinstance(payload["duration"], int)
    assert payload["resolution"] == "768P"
    assert payload["aspect_ratio"] == "16:9"
    # H3 has no generate_audio key (audio is native/always-on)
    assert "generate_audio" not in payload

    hi = _build_payload(
        meta, prompt="x", image_url=None, duration=5, aspect_ratio="16:9",
        resolution="1080p", negative_prompt=None, audio=None, seed=None,
    )
    assert hi["resolution"] == "2K"


def test_h3_max_turbo_static_key_and_1080p_alias():
    """H3 Max Turbo requires prompt_expansion_mode on both endpoints, adds a real
    1080P tier (unlike Max, which caps at 768P), and its i2v drops aspect_ratio."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    meta = FAL_FAMILIES["minimax-h3-max-turbo"]
    t2v = _build_payload(
        meta, prompt="x", image_url=None, duration=7, aspect_ratio="16:9",
        resolution="1080p", negative_prompt=None, audio=None, seed=11,
    )
    assert t2v["prompt_expansion_mode"] == "balanced"
    assert t2v["resolution"] == "1080P"
    assert t2v["duration"] == 7 and isinstance(t2v["duration"], int)
    assert t2v["seed"] == 11

    i2v = _build_payload(
        meta, prompt="x", image_url="https://example.com/i.png", duration=5,
        aspect_ratio="16:9", resolution="480p", negative_prompt=None, audio=None, seed=None,
    )
    assert i2v["prompt_expansion_mode"] == "balanced"
    assert "aspect_ratio" not in i2v
    assert i2v["image_url"] == "https://example.com/i.png"


def test_image_drop_keys_strips_aspect_ratio_on_i2v():
    """Seedance 2.5 / MiniMax H3 / Grok 1.5 i2v endpoints derive the
    aspect ratio from the input image; sending the key is rejected."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    for fid in ("seedance-2.5", "minimax-h3", "grok-imagine-1.5"):
        meta = FAL_FAMILIES[fid]
        i2v = _build_payload(
            meta, prompt="x", image_url="https://example.com/i.png",
            duration=5, aspect_ratio="16:9", resolution="480p",
            negative_prompt=None, audio=None, seed=None,
        )
        assert "aspect_ratio" not in i2v, fid
        # ...but text-to-video keeps it
        t2v = _build_payload(
            meta, prompt="x", image_url=None, duration=5,
            aspect_ratio="16:9", resolution="480p",
            negative_prompt=None, audio=None, seed=None,
        )
        assert t2v.get("aspect_ratio") == "16:9", fid


def test_wan_30_audio_toggle_uses_family_key_and_start_image_url():
    """Wan 3.0's schema names the audio toggle `audio` (not `generate_audio`), takes
    `start_image_url` on i2v and an integer duration; veo3.1 keeps `generate_audio`."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    kw = dict(prompt="x", duration=7, aspect_ratio="16:9", resolution="720p", negative_prompt=None, audio=True, seed=None)
    p = _build_payload(FAL_FAMILIES["wan-3.0"], image_url="https://i.png", **kw)
    assert p["audio"] is True and "generate_audio" not in p
    assert p["start_image_url"] == "https://i.png" and p["duration"] == 7
    assert _build_payload(FAL_FAMILIES["veo3.1"], image_url=None, **kw)["generate_audio"] is True


def test_happy_wan_payload_matches_live_schema():
    """HappyWan (alibaba/happy-wan/*, + prime): `start_image_url` on i2v, `audio` toggle, integer duration
    clamped to 2..45, and no `seed`/`negative_prompt` (neither endpoint declares them)."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload, _normalize_family_key

    kw = dict(prompt="x", duration=60, aspect_ratio="21:9", resolution="480p", negative_prompt="blurry", audio=False, seed=7)
    for fid in ("happy-wan", "happy-wan-prime"):
        t2v = _build_payload(FAL_FAMILIES[fid], image_url=None, **kw)
        assert t2v == {"prompt": "x", "aspect_ratio": "21:9", "resolution": "480p", "duration": 45, "audio": False}, fid
        i2v = _build_payload(FAL_FAMILIES[fid], image_url="https://i.png", **kw)
        assert i2v["start_image_url"] == "https://i.png" and "image_url" not in i2v, fid
    assert _normalize_family_key("alibaba/happy-wan/prime/image-to-video") == "happy-wan-prime"
    assert _normalize_family_key("alibaba/happy-wan") == "happy-wan"


def test_wan_27_payload_matches_live_schema():
    """Wan 2.7 (fal-ai/wan/v2.7/*): integer duration clamped to 2..15, aspect_ratio on t2v only,
    seed + negative_prompt on both, and no audio toggle key (audio is auto-generated)."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    kw = dict(prompt="x", duration=20, aspect_ratio="16:9", resolution="720p", negative_prompt="blurry", audio=True, seed=7)
    t2v = _build_payload(FAL_FAMILIES["wan-2.7"], image_url=None, **kw)
    assert t2v == {"prompt": "x", "seed": 7, "aspect_ratio": "16:9", "resolution": "720p", "duration": 15, "negative_prompt": "blurry"}
    i2v = _build_payload(FAL_FAMILIES["wan-2.7"], image_url="https://i.png", **kw)
    assert i2v["image_url"] == "https://i.png" and "aspect_ratio" not in i2v and i2v["duration"] == 15
    assert _build_payload(FAL_FAMILIES["wan-2.7"], image_url=None, **{**kw, "duration": 1})["duration"] == 2


def test_text_only_job_errors_cleanly_for_i2v_only_family(monkeypatch):
    """Catalog-shape guard: a family without a text endpoint must error cleanly
    instead of submitting to a None endpoint. Every cataloged family is now
    dual-modality, so the guard is exercised with a synthetic family."""
    from plugins.video_gen import fal as fal_plugin
    from plugins.video_gen.fal import FALVideoGenProvider, _family

    synthetic = _family("Synthetic i2v", "~1s", "cheap", "test", None, "example/i2v-only/image-to-video", durations=(3, 10), duration_int=True)
    monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
    monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
    monkeypatch.setattr(fal_plugin, "_resolve_family", lambda explicit: ("synthetic", synthetic))
    monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda *a, **k: pytest.fail("submitted to a None endpoint"))

    result = FALVideoGenProvider().generate("a dog running")
    assert result["success"] is False
    assert result["error_type"] == "modality_unsupported"


def test_every_family_has_required_metadata():
    """Invariant: every family entry carries the picker-facing metadata and
    at least one endpoint."""
    from plugins.video_gen.fal import FAL_FAMILIES

    for fid, meta in FAL_FAMILIES.items():
        assert meta.get("display"), fid
        assert meta.get("tier") in {"cheap", "premium"}, fid
        assert meta.get("text_endpoint") or meta.get("image_endpoint") or (meta.get("audio_input") or {}).get("endpoint"), fid


class TestFamilyRouting:
    """The headline behavior: image_url presence picks the endpoint."""

    @pytest.fixture
    def with_fake_fal(self, monkeypatch):
        """Stub fal_client.SyncClient(key=...).submit to capture which endpoint we hit."""
        import sys
        import types

        captured = {"endpoint": None, "arguments": None}

        class FakeHandle:
            def iter_events(self, **_):
                return iter(())

            def get(self):
                return {"video": {"url": "https://fake/out.mp4"}}

        fake = types.ModuleType("fal_client")
        def _submit(endpoint, arguments=None, headers=None):
            captured["endpoint"] = endpoint
            captured["arguments"] = arguments
            return FakeHandle()
        fake.SyncClient = lambda key=None: types.SimpleNamespace(submit=_submit)  # type: ignore
        monkeypatch.setitem(sys.modules, "fal_client", fake)

        # Reset the lazy global so it picks up our stub
        from plugins.video_gen import fal as fal_plugin
        fal_plugin._fal_client = None
        # Also reset the managed client cache
        fal_plugin._managed_fal_video_client = None
        fal_plugin._managed_fal_video_client_config = None

        monkeypatch.setenv("FAL_KEY", "test")
        # Force direct mode — no managed gateway
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: None)
        return captured

    def test_text_to_video_routes_to_text_endpoint(self, with_fake_fal):
        from plugins.video_gen.fal import FALVideoGenProvider

        result = FALVideoGenProvider().generate(
            "a dog running",
            model="pixverse-v6",
        )
        assert result["success"] is True
        assert with_fake_fal["endpoint"] == "fal-ai/pixverse/v6/text-to-video"
        assert result["modality"] == "text"
        assert with_fake_fal["arguments"]["prompt"] == "a dog running"
        assert "image_url" not in with_fake_fal["arguments"]

    def test_image_to_video_routes_to_image_endpoint(self, with_fake_fal):
        from plugins.video_gen.fal import FALVideoGenProvider

        result = FALVideoGenProvider().generate(
            "animate this dog",
            model="pixverse-v6",
            image_url="https://example.com/dog.png",
        )
        assert result["success"] is True
        assert with_fake_fal["endpoint"] == "fal-ai/pixverse/v6/image-to-video"
        assert result["modality"] == "image"
        assert with_fake_fal["arguments"]["image_url"] == "https://example.com/dog.png"

    # Precedence shared with video_generate dispatch: explicit model, video_gen.model, FAL_VIDEO_MODEL, video_gen.fal.model.
    @pytest.mark.parametrize("source", ["explicit", "video_gen", "env", "fal"])
    @pytest.mark.parametrize("selected,expected", [
        ("not-a-real-family", None),
        ("alibaba/not-a-real-model/text-to-video", None),
        ("happywan", None),
        ("bytedance/seedance-2.0/mni/text-to-video", None),  # a family name inside a typo'd path is not a match
        ("bytedance/seedance-2.0/mini/text-to-video", "seedance-2.0-mini"),
        ("bytedance/seedance-2.0/mini/text-to-video/", "seedance-2.0-mini"),
        ("bytedance/seedance-2.0/mini/", "seedance-2.0-mini"),
        ("bytedance/seedance-2.6/reference-to-video", "seedance-2.6"),
        ("bytedance/seedance-2.5/reference-to-video/", "seedance-2.5"),
        ("bytedance/seedance-2.7/reference-to-video", None),
        ("meta/muse-video-2", "muse-video-2"),
        ("meta/muse-video-2/reference-to-video", "muse-video-2"),
        ("meta/muse-video-2/video-to-video/", "muse-video-2"),
        ("meta/muse-video-3/video-to-video", None),
        ("  ", "fallback"),
    ])
    def test_selected_family_never_silently_substitutes(
        self, with_fake_fal, monkeypatch, tmp_path, source, selected, expected,
    ):
        import hermes_yaml as yaml
        from plugins.video_gen.fal import FALVideoGenProvider, FAL_FAMILIES, DEFAULT_MODEL

        order = ["explicit", "video_gen", "env", "fal"]
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.delenv("FAL_VIDEO_MODEL", raising=False)
        # Every lower-priority source holds a valid, different family: an unknown pick must not fall through to it.
        lower = {src: "wan-3.0" for src in order[order.index(source) + 1:]}
        picks = {**lower, source: selected}
        cfg = {k: v for k, v in (("model", picks.get("video_gen")), ("fal", {"model": picks["fal"]} if "fal" in picks else None)) if v}
        if "env" in picks:
            monkeypatch.setenv("FAL_VIDEO_MODEL", picks["env"])
        (tmp_path / "config.yaml").write_text(yaml.safe_dump({"video_gen": cfg}), encoding="utf-8")

        result = FALVideoGenProvider().generate("a dog", model=picks.get("explicit"))
        if expected is None:
            assert result["success"] is False
            assert result["error_type"] == "invalid_model"
            assert selected in result["error"]
            assert "Known families:" in result["error"]
            assert with_fake_fal["endpoint"] is None
        else:
            if expected == "fallback":
                expected = "wan-3.0" if lower else DEFAULT_MODEL
            assert result["success"] is True
            assert result["model"] == expected
            assert with_fake_fal["endpoint"] == FAL_FAMILIES[expected]["text_endpoint"]

    @pytest.mark.parametrize("today, runs", [("2027-01-04T07:59:59", True), ("2027-01-04T08:00:00", False)])
    def test_retired_family_is_refused_by_name_from_its_date(self, with_fake_fal, monkeypatch, today, runs):
        """fal answers some retired ids with the replacement's clip, so from the retirement day the pick is refused and unlisted."""
        from datetime import datetime

        from plugins.video_gen import fal

        class _Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls.fromisoformat(today).replace(tzinfo=tz)

        monkeypatch.setattr(fal, "datetime", _Clock)
        provider = fal.FALVideoGenProvider()
        listed = {row["id"] for row in provider.list_models()}
        for pick in ("wan-2.2-turbo", "fal-ai/wan/v2.2-a14b/text-to-video/turbo"):
            result = provider.generate("a paper boat", model=pick)
            assert result["success"] is runs, result
            assert ("wan-2.2-turbo" in listed) is runs
            if not runs:
                assert with_fake_fal["endpoint"] is None  # refused before any job is submitted
                assert "2027-01-04" in result["error"] and "minimax-h3-max-turbo" in result["error"]
        for pick in ("luma-ray-3.2", "fal-ai/bytedance/seedance/v1.5/pro/image-to-video"):
            result = provider.generate("a paper boat", model=pick)
            assert result["success"] is False and "was retired" in result["error"]
        for _stem, _gone, replacement in fal._RETIRED_FAMILIES.values():
            assert replacement is None or replacement in listed
        monkeypatch.setenv("FAL_VIDEO_MODEL", "wan-2.2-turbo")  # a saved pick stays listed, so Esc in a picker keeps it
        saved = next(row for row in provider.list_models() if row["id"] == "wan-2.2-turbo")
        assert ("wan-2.2-turbo" in provider.generate("a boat", model="nope")["error"]) is runs  # never suggested once retired
        assert ("Retired by fal" in saved["strengths"]) is not runs


class TestFamilyKeyNormalization:
    def test_every_accepted_form_resolves_to_its_own_family(self):
        """Property over the whole catalog: a family's id, endpoints and ``<vendor>/<id>`` alias resolve to that family even
        when a sibling tier shares the stem (``lightricks/ltx-2.5`` is both LTX 2.5 Fast's and Pro's stem); a stem resolves
        only when one family owns it; a trailing slash changes nothing; a mangled leaf never resolves."""
        from collections import defaultdict

        from plugins.video_gen.fal import FAL_FAMILIES, _normalize_family_key

        stems = defaultdict(set)
        for fid, meta in FAL_FAMILIES.items():
            for ep in (meta["text_endpoint"], meta["image_endpoint"]):
                if not ep:
                    continue
                assert _normalize_family_key(ep) == fid and _normalize_family_key(ep + "/") == fid, ep
                assert _normalize_family_key(f"{ep.split('/', 1)[0]}/{fid}") == fid, (ep, fid)
                for leaf in ("text-to-video", "image-to-video"):
                    if f"/{leaf}" in ep:
                        stems[ep[:ep.index(f"/{leaf}")]].add(fid)
                        assert _normalize_family_key(ep.replace(leaf, leaf[:-1])) is None, ep
        aliases = {f"{ep.split('/', 1)[0]}/{fid}" for fid, meta in FAL_FAMILIES.items()
                   for ep in (meta["text_endpoint"], meta["image_endpoint"]) if ep}
        for stem, owners in stems.items():
            if stem not in aliases and stem not in FAL_FAMILIES:
                assert _normalize_family_key(stem) == (next(iter(owners)) if len(owners) == 1 else None), (stem, owners)

    def test_bare_and_prefixed_ids_still_resolve(self):
        from plugins.video_gen.fal import _normalize_family_key

        assert _normalize_family_key("seedance-2.5") == "seedance-2.5"
        assert _normalize_family_key("bytedance/seedance-2.5") == "seedance-2.5"
        assert _normalize_family_key("  pixverse-v6  ") == "pixverse-v6"
        assert _normalize_family_key("nonsense/thing") is None

    def test_capabilities_span_longest_family_duration(self):
        """capabilities() is active-MODEL-aware (#95681 diet): it reports
        the resolved family's real window, so the schema doesn't overstate
        short families or understate Seedance 2.5. The union fallback
        (resolution failure) must still span the 30s ceiling."""
        from unittest.mock import patch as _patch

        import plugins.video_gen.fal as _fp
        from plugins.video_gen.fal import FAL_FAMILIES, FALVideoGenProvider

        # Active model resolved → that family's actual window.
        meta = FAL_FAMILIES["seedance-2.5"]
        with _patch.object(_fp, "_resolve_family",
                           return_value=("seedance-2.5", meta)):
            caps = FALVideoGenProvider().capabilities()
        assert caps["max_duration"] >= 30
        # A short family must NOT be inflated to the union ceiling.
        short = FAL_FAMILIES["pixverse-v6"]
        durs = short.get("durations")
        hi = durs[1] if isinstance(durs, tuple) else max(durs)
        with _patch.object(_fp, "_resolve_family",
                           return_value=("pixverse-v6", short)):
            caps = FALVideoGenProvider().capabilities()
        assert caps["max_duration"] == hi

        # Resolution failure → union fallback still spans the ceiling.
        with _patch.object(_fp, "_resolve_family",
                           side_effect=RuntimeError("no config")):
            caps = FALVideoGenProvider().capabilities()
        assert caps["max_duration"] >= 30
        assert caps["min_duration"] <= 1


class TestPayloadBuilder:
    def test_drops_unsupported_keys(self):
        """Veo enum-clamps duration, supports aspect+resolution+audio+neg."""
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

        meta = FAL_FAMILIES["veo3.1"]
        p = _build_payload(
            meta,
            prompt="x",
            image_url=None,
            duration=12,           # not in enum (4,6,8) — snap to 8
            aspect_ratio="16:9",
            resolution="720p",
            negative_prompt="ugly",
            audio=True,
            seed=42,
        )
        assert p["prompt"] == "x"
        assert p["duration"] == "8s"  # veo3.1 uses "Ns" format per FAL API
        assert p["aspect_ratio"] == "16:9"
        assert p["resolution"] == "720p"
        assert p["generate_audio"] is True
        assert p["negative_prompt"] == "ugly"
        assert p["seed"] == 42


    @pytest.mark.parametrize(
        "family_id",
        [
            "seedance-2.0",
            "seedance-2.0-mini",
            "seedance-2.5",
            "flux-3",
            "grok-imagine-1.5",
            "gemini-omni-flash",
            "kling-v3-4k",
        ],
    )
    def test_seed_dropped_for_families_without_seed_support(self, family_id):
        """These FAL endpoints declare no `seed`; the gateway forwards whatever
        we send, so an unknown key would reach the vendor."""
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

        p = _build_payload(
            FAL_FAMILIES[family_id],
            prompt="x",
            image_url="https://i.png",
            duration=None,
            aspect_ratio="16:9",
            resolution="720p",
            negative_prompt=None,
            audio=None,
            seed=42,
        )
        assert "seed" not in p


    def test_audio_only_sent_for_families_that_declare_it(self):
        """minimax-h3 and gemini-omni-flash declare no audio toggle or negative_prompt."""
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

        for family_id in ("minimax-h3", "gemini-omni-flash"):
            p = _build_payload(
                FAL_FAMILIES[family_id],
                prompt="x", image_url="https://i.png", duration=None,
                aspect_ratio="16:9", resolution="720p", negative_prompt="ugly",
                audio=True, seed=None,
            )
            assert "generate_audio" not in p, family_id
            assert "negative_prompt" not in p, family_id

    @pytest.mark.parametrize(
        "family_id,expected",
        [
            ("minimax-h3", 7),          # FAL types duration as an integer
            ("flux-3", 7),              # mixed ["auto", 5, 6, ...] literal enum
            ("grok-imagine-1.5", 7),
            ("gemini-omni-flash", 7),
            ("seedance-2.5", "7"),      # FAL enum is strings: "auto","4",...
            ("seedance-2.0-mini", "7"),
            ("pixverse-v6", 7),         # v6 schema: integer 1-15
            ("veo3.1", "6s"),           # unchanged suffix form (7 snaps to 6)
        ],
    )
    def test_duration_is_emitted_in_the_form_fal_declares(self, family_id, expected):
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

        p = _build_payload(
            FAL_FAMILIES[family_id],
            prompt="x", image_url=None, duration=7, aspect_ratio="16:9",
            resolution="720p", negative_prompt=None, audio=None, seed=None,
        )
        assert p["duration"] == expected
        assert type(p["duration"]) is type(expected)

    def test_gateway_tier_rows_send_only_their_schema_keys(self):
        """#149304 rows: each payload carries exactly the keys its live fal schema and Portal rule accept, in their wire types."""
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload, _normalize_family_key

        def build(fid: str, image_url: str | None = None, duration: int = 7, resolution: str = "720p") -> dict:
            return _build_payload(FAL_FAMILIES[fid], prompt="x", image_url=image_url, duration=duration, aspect_ratio="16:9",
                                  resolution=resolution, negative_prompt="blurry", audio=True, seed=3)

        img = "https://i.png"
        assert build("wan-2.6", img) == {
            "prompt": "x", "image_url": img, "seed": 3, "resolution": "720p", "duration": "5", "negative_prompt": "blurry"}
        assert build("kling-v2.6-pro", img) == {
            "prompt": "x", "start_image_url": img, "duration": "5", "generate_audio": True, "negative_prompt": "blurry"}
        assert build("hailuo-02", img) == {"prompt": "x", "image_url": img, "resolution": "768P", "duration": "6"}
        assert build("hailuo-02", img, resolution="480p")["resolution"] == "512P"
        assert build("hailuo-02") == {"prompt": "x", "duration": "6"}  # t2v declares no resolution
        assert build("hailuo-2.3-pro") == {"prompt": "x"}
        assert build("ltx-2.3-fast", duration=20, resolution="4k")["duration"] == 10
        assert _normalize_family_key("fal-ai/kling-video/v3/turbo/pro/image-to-video") == "kling-v3-turbo-pro"
        assert _normalize_family_key("xai/grok-imagine-video/text-to-video") == "grok-imagine"
        # Fixed-length / frame-count families advertise no duration window instead of a fictitious 1-1s one.
        from unittest.mock import patch as _patch

        import plugins.video_gen.fal as _fp
        for fid in ("hailuo-2.3-pro", "wan-2.2"):
            with _patch.object(_fp, "_resolve_family", return_value=(fid, FAL_FAMILIES[fid])):
                caps = _fp.FALVideoGenProvider().capabilities()
            assert "max_duration" not in caps and "min_duration" not in caps, fid

    def test_advertised_modalities_match_family_endpoints(self):
        from plugins.video_gen.fal import FAL_FAMILIES, FALVideoGenProvider, video_ops

        for row in FALVideoGenProvider().list_models():
            meta = FAL_FAMILIES[row["id"]]
            endpoints = {m for m in ("text", "image") if meta[f"{m}_endpoint"]}
            media = {k for k in ("video", "audio") if meta.get(f"{k}_input")} | ({"video"} if row["id"] in video_ops.VIDEO_OPS else set())
            if (meta.get("audio_input") or {}).get("requires_image"):
                endpoints.add("image")  # the avatar's face rides as image_url
            assert set(row["modalities"]) == endpoints | media, row["id"]

    def test_ltx_omits_duration_aspect_resolution(self):
        """LTX 2.3 doesn't declare duration/aspect/resolution enums —
        the payload should NOT include those keys (let FAL default)."""
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

        meta = FAL_FAMILIES["ltx-2.3"]
        p = _build_payload(
            meta,
            prompt="x",
            image_url=None,
            duration=8,
            aspect_ratio="16:9",
            resolution="720p",
            negative_prompt="ugly",
            audio=True,
            seed=None,
        )
        assert "duration" not in p
        assert "aspect_ratio" not in p
        assert "resolution" not in p
        # But audio + negative are advertised
        assert p["generate_audio"] is True
        assert p["negative_prompt"] == "ugly"

    def test_range_families_omit_duration_when_unspecified(self):
        """Range-based families must omit `duration` when the caller doesn't
        specify one so FAL applies its endpoint default, not the minimum."""
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

        for family_id in ("pixverse-v6", "seedance-2.0", "kling-v3-4k"):
            meta = FAL_FAMILIES[family_id]
            p = _build_payload(
                meta,
                prompt="x",
                image_url=None,
                duration=None,
                aspect_ratio="16:9",
                resolution="720p",
                negative_prompt=None,
                audio=None,
                seed=None,
            )
            assert "duration" not in p, (
                f"{family_id}: duration=None should omit the field, "
                f"got {p.get('duration')!r}"
            )


    def test_ltx_25_payload(self):
        """LTX 2.5: integer duration enum, 4K alias, no seed key."""
        from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

        meta = FAL_FAMILIES["ltx-2.5"]
        p = _build_payload(
            meta,
            prompt="a drone shot",
            image_url=None,
            duration=7,
            aspect_ratio="16:9",
            resolution="4k",
            negative_prompt="blurry",
            audio=True,
            seed=42,
        )
        # duration snaps to the nearest enum value as a JSON integer; the
        # tool's "4k" maps to the endpoint's "2160p"; seed/negative dropped.
        assert p == {
            "prompt": "a drone shot",
            "aspect_ratio": "16:9",
            "resolution": "2160p",
            "duration": 6,
            "generate_audio": True,
        }
        assert isinstance(p["duration"], int)

        # i2v: the fast i2v endpoint takes the same even enum (19 snaps to 18 — a tie picks the lower entry, like veo 7→6),
        # no seed key.
        p = _build_payload(meta, prompt="animate", image_url="https://example.com/f.png", duration=19, aspect_ratio="9:16",
                           resolution="720p", negative_prompt=None, audio=None, seed=7)
        assert p == {"prompt": "animate", "image_url": "https://example.com/f.png", "aspect_ratio": "9:16", "resolution": "720p", "duration": 18}

        # fal caps 1440p/2160p at 10s regardless of frame rate: 18 at 720p stays 18, at 4k it is capped to 10; and an
        # unspecified duration is omitted so the endpoint's own default ("auto") applies instead of the enum minimum.
        kw = dict(prompt="x", image_url=None, aspect_ratio="16:9", negative_prompt=None, audio=None, seed=None)
        assert _build_payload(meta, duration=18, resolution="4k", **kw)["duration"] == 10
        assert _build_payload(meta, duration=18, resolution="2k", **kw)["duration"] == 10
        assert _build_payload(meta, duration=18, resolution="1080p", **kw)["duration"] == 18
        assert "duration" not in _build_payload(meta, duration=None, resolution="4k", **kw)


class TestUpscalePass:
    """Opt-in SeedVR2 upscale chain after generation."""

    @pytest.fixture
    def with_fake_fal(self, monkeypatch):
        """Stub fal_client.SyncClient(key=...).submit, capturing every endpoint hit in order."""
        import sys
        import types

        captured = {"calls": []}

        class FakeHandle:
            def iter_events(self, **_):
                return iter(())

            def __init__(self, endpoint):
                self._endpoint = endpoint

            def get(self):
                if self._endpoint.endswith("upscale/video"):
                    return {"video": {"url": "https://fake/upscaled.mp4"}}
                return {"video": {"url": "https://fake/native.mp4"}}

        fake = types.ModuleType("fal_client")
        def _submit(endpoint, arguments=None, headers=None):
            captured["calls"].append((endpoint, arguments))
            return FakeHandle(endpoint)
        fake.SyncClient = lambda key=None: types.SimpleNamespace(submit=_submit)  # type: ignore
        monkeypatch.setitem(sys.modules, "fal_client", fake)

        from plugins.video_gen import fal as fal_plugin
        fal_plugin._fal_client = None
        fal_plugin._managed_fal_video_client = None
        fal_plugin._managed_fal_video_client_config = None

        monkeypatch.setenv("FAL_KEY", "test")
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: None)
        return captured

    def test_upscale_chains_seedvr(self, with_fake_fal):
        from plugins.video_gen.fal import FALVideoGenProvider, UPSCALER_ENDPOINT

        result = FALVideoGenProvider().generate(
            "a dog", model="pixverse-v6", upscale=True,
        )
        assert result["success"] is True
        assert result["video"] == "https://fake/upscaled.mp4"
        assert result["upscaled"] is True
        assert result["upscale_factor"] == 2
        endpoints = [c[0] for c in with_fake_fal["calls"]]
        assert endpoints == ["fal-ai/pixverse/v6/text-to-video", UPSCALER_ENDPOINT]
        # Upscale request carries the native URL + factor mode.
        upscale_args = with_fake_fal["calls"][1][1]
        assert upscale_args["video_url"] == "https://fake/native.mp4"
        assert upscale_args["upscale_mode"] == "factor"

    def test_no_upscale_by_default(self, with_fake_fal):
        from plugins.video_gen.fal import FALVideoGenProvider

        result = FALVideoGenProvider().generate("a dog", model="pixverse-v6")
        assert result["success"] is True
        assert result["video"] == "https://fake/native.mp4"
        assert result["upscaled"] is False
        assert len(with_fake_fal["calls"]) == 1

    def test_upscale_failure_falls_back_to_native(self, with_fake_fal, monkeypatch):
        from plugins.video_gen import fal as fal_plugin
        from plugins.video_gen.fal import FALVideoGenProvider

        monkeypatch.setattr(
            fal_plugin,
            "_upscale_video",
            lambda url, source_request_id=None: None,
        )
        result = FALVideoGenProvider().generate(
            "a dog", model="pixverse-v6", upscale=True,
        )
        assert result["success"] is True
        assert result["video"] == "https://fake/native.mp4"
        assert result["upscaled"] is False

    def test_managed_upscale_binds_the_source_request(self, monkeypatch):
        from plugins.video_gen import fal as fal_plugin

        captured = {}

        class FakeHandle:
            def iter_events(self, **_):
                return iter(())

            def get(self):
                return {"video": {"url": "https://fake/upscaled.mp4"}}

        monkeypatch.setattr(
            fal_plugin,
            "_resolve_managed_fal_video_gateway",
            lambda: object(),
        )
        monkeypatch.setattr(
            fal_plugin,
            "_submit_fal_video_request",
            lambda endpoint, arguments: (
                captured.update(endpoint=endpoint, arguments=arguments)
                or FakeHandle()
            ),
        )

        assert (
            fal_plugin._upscale_video(
                "https://fake/native.mp4",
                "source-request-1",
            )
            == "https://fake/upscaled.mp4"
        )
        assert captured["arguments"]["source_request_id"] == "source-request-1"

    def test_managed_upscale_without_source_request_falls_back(self, monkeypatch):
        from plugins.video_gen import fal as fal_plugin

        submit = Mock()
        monkeypatch.setattr(
            fal_plugin,
            "_resolve_managed_fal_video_gateway",
            lambda: object(),
        )
        monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", submit)

        assert fal_plugin._upscale_video("https://fake/native.mp4") is None
        submit.assert_not_called()



# ─── Managed-gateway inputs: end frames, camera moves, the audio field, local-file uploads ──────────────────────────────

_KW = dict(prompt="x", duration=5, aspect_ratio="16:9", resolution="720p", negative_prompt=None, audio=None, seed=None)


def test_end_frame_rides_image_to_video_only_on_families_that_take_it():
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    takers = [fid for fid, meta in FAL_FAMILIES.items() if meta["end_image"]]
    assert takers
    for fid in takers:
        meta = FAL_FAMILIES[fid]
        i2v = _build_payload(meta, image_url="https://s.png", end_image_url="https://e.png", **_KW)
        key = meta.get("end_image_key") or "end_image_url"
        assert i2v[key] == "https://e.png", fid
        managed = _build_payload(meta, image_url="https://s.png", end_image_url="https://e.png", managed=True, **_KW)
        assert managed["end_image_url"] == "https://e.png", fid  # the gateway's public spelling; it renames per endpoint
        if meta["text_endpoint"]:
            assert key not in _build_payload(meta, image_url=None, end_image_url="https://e.png", **_KW), fid


def test_end_frame_on_a_family_without_one_is_refused_before_submitting(monkeypatch):
    from plugins.video_gen.fal import FALVideoGenProvider

    _stub_route(monkeypatch, managed=False, submit=lambda *a, **k: pytest.fail("submitted a job that ignores the end frame"))
    provider = FALVideoGenProvider()
    rows = provider.list_models()
    takers = [row["id"] for row in rows if row["supports_end_image"]]
    unsupported = [row["id"] for row in rows if "image" in row["modalities"] and not row["supports_end_image"]]
    assert unsupported
    for family_id in unsupported:
        result = provider.generate("go", model=family_id, image_url="https://s.png", end_image_url="https://e.png")
        assert result["success"] is False and result["error_type"] == "end_image_unsupported", family_id
        assert all(fid in result["error"] for fid in takers)


def test_end_frame_without_a_start_frame_is_refused(monkeypatch):
    from plugins.video_gen.fal import FALVideoGenProvider

    _stub_route(monkeypatch, managed=False, submit=lambda *a, **k: pytest.fail("submitted"))
    provider = FALVideoGenProvider()
    family_id = next(row["id"] for row in provider.list_models() if row["supports_end_image"] and "text" in row["modalities"])
    result = provider.generate("go", model=family_id, end_image_url="https://e.png")
    assert result["success"] is False and result["error_type"] == "end_image_without_start"


@pytest.mark.parametrize(("family_id", "image_url", "endpoint", "field"), [
    ("ltx-2.5", None, "lightricks/ltx-2.5/text-to-video/fast", "camera_motion"),
    ("ltx-2.5", "https://s.png", "lightricks/ltx-2.5/image-to-video/fast", "camera_motion"),
    ("minimax-h3-max-camera", "https://s.png", "minimax/h3-max/camera-controls", "free_camera_preset"),
])
def test_every_advertised_camera_motion_reaches_the_endpoint(monkeypatch, family_id, image_url, endpoint, field):
    from plugins.video_gen.fal import FALVideoGenProvider

    jobs = []
    _stub_route(monkeypatch, managed=True, submit=lambda endpoint, arguments: jobs.append((endpoint, arguments)) or object())
    provider = FALVideoGenProvider()
    row = next(row for row in provider.list_models() if row["id"] == family_id)
    assert row["camera_motions"]
    for motion in row["camera_motions"]:
        result = provider.generate("go", model=family_id, image_url=image_url, camera_motion=motion)
        assert result["success"] is True, result
        target, payload = jobs.pop()
        assert target == endpoint
        assert {k: payload[k] for k in ("camera_motion", "free_camera_preset") if k in payload} == {field: motion}


@pytest.mark.parametrize(("family_id", "motion", "error_type"), [
    ("ltx-2.5", "orbit_left", "invalid_camera_motion"),
    ("ltx-2.5", "s_curve_forward", "invalid_camera_motion"),  # the H3 preset is not an LTX move
    ("minimax-h3-max-camera", "jib_up", "invalid_camera_motion"),
    ("veo3.1", "dolly_in", "camera_motion_unsupported"),
])
def test_camera_move_outside_the_endpoints_enum_is_refused(monkeypatch, family_id, motion, error_type):
    from plugins.video_gen import fal as fal_plugin

    _stub_route(monkeypatch, managed=False, submit=lambda *a, **k: pytest.fail("submitted"))
    result = fal_plugin.FALVideoGenProvider().generate("go", model=family_id, image_url="https://s.png", camera_motion=motion)
    assert result["success"] is False and result["error_type"] == error_type


@pytest.mark.parametrize("family_id", ["wan-3.0", "wan-3.0-prime"])
def test_wan_audio_toggle_is_generate_audio_on_managed_and_audio_on_direct(family_id):
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    kw = {**_KW, "audio": False}
    managed = _build_payload(FAL_FAMILIES[family_id], image_url=None, managed=True, **kw)
    direct = _build_payload(FAL_FAMILIES[family_id], image_url=None, managed=False, **kw)
    assert managed["generate_audio"] is False and "audio" not in managed
    assert direct["audio"] is False and "generate_audio" not in direct


def test_camera_controls_leaves_the_gateway_filled_field_to_the_gateway():
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    meta = FAL_FAMILIES["minimax-h3-max-camera"]
    assert "prompt_expansion_mode" not in _build_payload(meta, image_url="https://s.png", managed=True, **_KW)
    assert _build_payload(meta, image_url="https://s.png", managed=False, **_KW)["prompt_expansion_mode"] == "balanced"


def test_capabilities_report_end_frame_and_camera_per_model(monkeypatch):
    from plugins.video_gen import fal as fal_plugin

    provider = fal_plugin.FALVideoGenProvider()
    rows = {row["id"]: row for row in provider.list_models()}
    for fid, meta in fal_plugin.FAL_FAMILIES.items():
        monkeypatch.setenv("FAL_VIDEO_MODEL", fid)
        caps = provider.capabilities()
        assert rows[fid]["supports_end_image"] is caps["supports_end_image"] is meta["end_image"], fid
        motions = set(meta["camera_motions"] or ())
        assert set(caps["camera_motions"]) == motions, fid
        if motions:
            assert set(rows[fid]["camera_motions"]) == motions, fid
        else:
            assert "camera_motions" not in rows[fid], fid
        assert caps["accepts_local_image_paths"] is True


def _stub_route(monkeypatch, *, managed, submit):
    from plugins.video_gen import fal as fal_plugin
    from tools.managed_tool_gateway import ManagedToolGatewayConfig

    gateway = ManagedToolGatewayConfig(vendor="fal-queue", gateway_origin="https://fal-queue-gateway.example", nous_user_token="nous-token",
                                       managed_mode=True) if managed else None
    monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
    monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
    monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: gateway)
    monkeypatch.setattr("tools.fal_media_inputs.resolve_managed_tool_gateway", lambda vendor: gateway)
    monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", submit)
    monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda handle: {"video": {"url": "https://fake/out.mp4"}})


def test_managed_job_uploads_local_start_and_end_frames_and_sends_their_file_urls(monkeypatch, tmp_path):
    """The media studio hands generate() local file paths. On the managed route each is uploaded through the gateway's
    fal CDN route and only the returned file_url reaches the job; the path itself never leaves the machine."""
    import httpx
    from PIL import Image
    from plugins.video_gen import fal as fal_plugin

    start, end = tmp_path / "start.png", tmp_path / "end.png"
    Image.new("RGB", (8, 8), "red").save(start)
    Image.new("RGB", (8, 8), "blue").save(end)
    for var in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "http_proxy", "all_proxy", "TOOL_GATEWAY_URL", "TOOL_GATEWAY_DOMAIN"):
        monkeypatch.delenv(var, raising=False)
    sent: list = []

    def fake_net(_transport, request):
        request.read()
        sent.append(request)
        if request.method == "POST":
            name = f"{sum(r.method == 'POST' for r in sent)}-{json.loads(request.content)['file_name']}"
            return httpx.Response(200, json={"upload_url": f"https://v3b.fal.media/up/{name}?sig=1",
                                             "file_url": f"https://v3b.fal.media/files/{name}", "expires_at": "x"})
        return httpx.Response(200)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_net)
    jobs = []
    _stub_route(monkeypatch, managed=True, submit=lambda endpoint, arguments: jobs.append((endpoint, arguments)) or object())

    result = fal_plugin.FALVideoGenProvider().generate("go", model="wan-3.0", image_url=str(start), end_image_url=str(end), audio=True)

    assert result["success"] is True, result
    (endpoint, payload), = jobs
    assert endpoint == "alibaba/wan-3.0/image-to-video"
    assert payload["start_image_url"] == "https://v3b.fal.media/files/1-image.png"  # neutral public names, in order
    assert payload["end_image_url"] == "https://v3b.fal.media/files/2-image.png"
    assert payload["generate_audio"] is True and "audio" not in payload
    assert str(tmp_path) not in json.dumps(payload)
    routes = [r for r in sent if r.method == "POST"]
    assert [str(r.url) for r in routes] == ["https://tool-gateway.nousresearch.com/api/uploads/fal"] * 2
    assert {r.headers["authorization"] for r in routes} == {"Bearer nous-token"}


def test_managed_upload_refusal_fails_the_job_with_the_gateways_reason(monkeypatch, tmp_path):
    import httpx
    from PIL import Image
    from plugins.video_gen import fal as fal_plugin

    start = tmp_path / "start.png"
    Image.new("RGB", (8, 8), "red").save(start)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda _t, request: httpx.Response(
        429, json={"error": {"code": "FAL_UPLOAD_DAILY_COUNT_EXCEEDED", "message": "At most 200 uploads per 24 hours"}}))
    _stub_route(monkeypatch, managed=True, submit=lambda *a, **k: pytest.fail("submitted without its start frame"))

    result = fal_plugin.FALVideoGenProvider().generate("go", model="kling-v3", image_url=str(start))

    assert result["success"] is False and result["error_type"] == "invalid_input_image"
    assert "At most 200 uploads" in result["error"] and "FAL_UPLOAD_DAILY_COUNT_EXCEEDED" in result["error"]


def test_managed_upload_timeout_returns_an_error_response_instead_of_raising(monkeypatch, tmp_path):
    import httpx
    from PIL import Image
    from plugins.video_gen import fal as fal_plugin

    start = tmp_path / "start.png"
    Image.new("RGB", (8, 8), "red").save(start)

    def timeout(_transport, request):
        raise httpx.ConnectTimeout("timed out", request=request)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", timeout)
    _stub_route(monkeypatch, managed=True, submit=lambda *a, **k: pytest.fail("submitted without its start frame"))

    result = fal_plugin.FALVideoGenProvider().generate("go", model="kling-v3", image_url=str(start))

    assert result["success"] is False and result["error_type"] == "invalid_input_image"
    assert "ConnectTimeout" in result["error"]


def test_direct_job_inlines_a_local_start_frame(monkeypatch, tmp_path):
    from PIL import Image
    from plugins.video_gen import fal as fal_plugin

    start = tmp_path / "start.png"
    Image.new("RGB", (8, 8), "red").save(start)
    jobs = []
    _stub_route(monkeypatch, managed=False, submit=lambda endpoint, arguments: jobs.append(arguments) or object())

    result = fal_plugin.FALVideoGenProvider().generate("go", model="pixverse-v6", image_url=str(start))

    assert result["success"] is True
    assert jobs[0]["image_url"].startswith("data:image/png;base64,")


class TestMediaInputs:
    """Source-video edit (grok edit-video) and speech-driven avatar (infinitalk): validated first, strict payloads per route."""

    @pytest.fixture
    def submitted(self, monkeypatch):
        import types

        from plugins.video_gen import fal as fal_plugin

        calls: list = []
        uploads: list = []

        refused: set = set()  # local values the (fake) gateway answers 413 for

        def batch(items, *, managed, task_id=None):
            out = []
            for v, k in items:  # delivered in order, like the real uploader
                if v in refused:
                    raise ValueError(f"Could not upload source {k} through the Nous tool gateway: too large (HTTP 413)")
                if not v.startswith("https://"):
                    uploads.append((v, k, managed))
                out.append(v if v.startswith("https://") else f"https://v3.fal.media/up/{k}")
            return out
        monkeypatch.setattr(fal_plugin.media_ops, "prepare_media_batch", batch)
        monkeypatch.setattr(fal_plugin.video_ops, "prepare_media_batch", batch)  # clip operations share the upload seam
        monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
        monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
        monkeypatch.setattr(fal_plugin, "_submit_fal_video_request",
                            lambda ep, args: calls.append((ep, args)) or types.SimpleNamespace(request_id="req-1"))
        monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda h: {"video": {"url": "https://v3.fal.media/o.mp4"}})
        return fal_plugin, calls, uploads, refused

    @pytest.mark.parametrize("managed", [False, True])
    def test_grok_edit_sends_only_declared_keys_and_provenance_on_managed(self, submitted, monkeypatch, managed):
        fal_plugin, calls, uploads, _sizes = submitted
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: object() if managed else None)
        result = fal_plugin.FALVideoGenProvider().generate(
            "make it snow", model="grok-imagine-1.5", video_url="https://v3.fal.media/prev.mp4", source_request_id="prev-req",
            resolution="auto")
        assert result["success"] is True and result["request_id"] == "req-1" and result["operation"] == "edit"
        assert result["duration"] == 0 and "duration_seconds" not in result  # follows the source; FAL reports no length
        expected = {"prompt": "make it snow", "video_url": "https://v3.fal.media/prev.mp4", "resolution": "auto"}
        if managed:  # the gateway's ownership check; FAL itself has no such field
            expected["source_request_id"] = "prev-req"
        assert calls == [("xai/grok-imagine-video/edit-video", expected)]
        fal_plugin.FALVideoGenProvider().generate("x", model="grok-imagine-1.5", video_url="/home/u/clip.mp4")
        assert uploads == [("/home/u/clip.mp4", "video", managed)]
        assert calls[-1][1]["video_url"] == "https://v3.fal.media/up/video"

    def test_infinitalk_payload_uploads_face_and_speech_together(self, submitted, monkeypatch):
        fal_plugin, calls, uploads, _sizes = submitted
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: object())
        result = fal_plugin.FALVideoGenProvider().generate(
            "talks", model="infinitalk", image_url="data:image/png;base64,AA", audio_url="/home/u/voice.mp3", duration=3, seed=7)
        assert result["success"] is True and result["duration"] == 3 and result["duration_seconds"] == 2.92
        # Managed: every media input is an owned upload; 3 s snaps to the 4k+1 frame grid; no resolution = FAL's 480p.
        assert calls == [("fal-ai/infinitalk", {"prompt": "talks", "image_url": "https://v3.fal.media/up/image",
                                                "audio_url": "https://v3.fal.media/up/audio", "num_frames": 73, "seed": 7})]
        assert [k for _v, k, _m in uploads] == ["audio", "image"]  # speech first: a refused speech never strands the face

    def test_a_refused_speech_upload_never_strands_the_face(self, submitted, monkeypatch):
        fal_plugin, calls, uploads, refused = submitted
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: object())
        refused.add("/home/u/long.wav")
        result = fal_plugin.FALVideoGenProvider().generate("talks", model="infinitalk", image_url="/home/u/face.png",
                                                           audio_url="/home/u/long.wav")
        assert result["success"] is False and "413" in result["error"]
        assert uploads == [] and calls == []

    @pytest.mark.parametrize(("model", "kwargs"), [
        ("grok-imagine-1.5", {"video_url": ""}), ("grok-imagine-1.5", {"video_url": "   "}), ("grok-imagine-1.5", {"video_url": 5}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "duration": 5}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "seed": 1}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "upscale": True}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "aspect_ratio": "9:16"}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "resolution": "1080p"}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "end_image_url": "https://e/e.png"}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "camera_motion": "dolly_in"}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "reference_image_urls": ["https://e/r.png"]}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "reference_video_urls": ["https://e/r.mp4"]}),
        ("grok-imagine-1.5", {"video_url": "https://e/c.mp4", "reference_audio_urls": ["https://e/r.mp3"]}),
        ("grok-imagine-1.5", {"source_request_id": "r1"}),
        ("infinitalk", {"audio_url": "/v.mp3", "image_url": "/f.png", "duration": 99}),
        ("infinitalk", {"audio_url": "/v.mp3", "image_url": "/f.png", "seed": -1}),
        ("infinitalk", {"audio_url": "/v.mp3", "image_url": "/f.png", "resolution": "  "}),
        ("infinitalk", {"audio_url": "/v.mp3", "image_url": "/f.png", "duration": "abc"}),
        ("infinitalk", {"audio_url": "/v.mp3"}),
        ("infinitalk", {"image_url": "https://e/f.png"}),
        ("kling-v4.5-preview", {"video_url": "https://e/c.mp4"}),  # a family with no clip operation: never downgraded to text-to-video
        ("happy-wan", {"video_url": "https://e/c.mp4"}),  # two operations and none chosen: refused, never guessed
        ("pixverse-v6", {"audio_url": "https://e/a.mp3", "image_url": "https://e/i.png"}),
    ])
    def test_invalid_media_calls_are_refused_before_any_upload_or_submit(self, submitted, monkeypatch, model, kwargs):
        fal_plugin, calls, uploads, _sizes = submitted
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: object())
        result = fal_plugin.FALVideoGenProvider().generate("x", model=model, **kwargs)
        assert result["success"] is False, result
        assert calls == [] and uploads == []

    def test_upscaled_result_names_the_upscale_job(self, monkeypatch):
        """request_id must name the job that produced `video`: after SeedVR, the SeedVR job."""
        import types

        from plugins.video_gen import fal as fal_plugin
        handles = iter([types.SimpleNamespace(request_id="gen-1"), types.SimpleNamespace(request_id="seedvr-2")])
        results = iter([{"video": {"url": "https://fake/native.mp4"}}, {"video": {"url": "https://fake/up.mp4"}}])
        monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
        monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: object())
        monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda ep, args: next(handles))
        monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda h: next(results))
        result = fal_plugin.FALVideoGenProvider().generate("a dog", model="pixverse-v6", upscale=True)
        assert result["upscaled"] is True and result["video"] == "https://fake/up.mp4" and result["request_id"] == "seedvr-2"

    @pytest.mark.parametrize("selection", ["FAL_VIDEO_MODEL", "video_gen.fal.model"])
    def test_avatar_selected_below_video_gen_model_is_what_dispatch_runs(self, submitted, monkeypatch, selection):
        """capabilities() advertises audio_url for an env / nested-config selection; video_generate passes
        default_model() as the explicit model when video_gen.model is unset, so it must name that same family."""
        import json

        from tools import video_generation_tool as vgt
        fal_plugin, calls, _uploads, _refused = submitted
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: None)
        monkeypatch.delenv("FAL_VIDEO_MODEL", raising=False)
        cfg = {"video_gen": {"provider": "fal", **({"fal": {"model": "infinitalk"}} if selection != "FAL_VIDEO_MODEL" else {})}}
        if selection == "FAL_VIDEO_MODEL":
            monkeypatch.setenv("FAL_VIDEO_MODEL", "infinitalk")
        monkeypatch.setattr("hermes_cli.config.load_config", lambda *a, **k: cfg)
        monkeypatch.setattr(vgt, "_read_configured_video_model", lambda: None)
        provider = fal_plugin.FALVideoGenProvider()
        monkeypatch.setattr(vgt, "_resolve_active_provider", lambda: provider)
        assert "audio_input" in provider.capabilities()
        out = json.loads(vgt._handle_video_generate({"prompt": "talk", "image_url": "https://e/f.png", "audio_url": "https://e/a.mp3"}))
        assert out.get("endpoint") == "fal-ai/infinitalk", out
        assert [ep for ep, _ in calls] == ["fal-ai/infinitalk"]

    @pytest.mark.parametrize(("kwargs", "error_type"), [
        ({"end_image_url": "https://e/e.png"}, "end_image_unsupported"),
        ({"image_url": "https://e/f.png", "end_image_url": "https://e/e.png"}, "end_image_unsupported"),
        ({"camera_motion": "dolly_in"}, "camera_motion_unsupported"),
        ({"image_url": "https://e/f.png", "camera_motion": "dolly_in"}, "camera_motion_unsupported"),
    ])
    def test_avatar_only_family_names_an_unsupported_frame_or_camera_before_asking_for_speech(self, submitted, monkeypatch,
                                                                                               kwargs, error_type):
        fal_plugin, calls, uploads, _refused = submitted
        monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: None)
        result = fal_plugin.FALVideoGenProvider().generate("x", model="infinitalk", **kwargs)
        assert result["success"] is False and result["error_type"] == error_type
        assert calls == [] and uploads == []


_VENDOR_SCHEMA_ROWS = {
    # (family, modality): keys the live fal OpenAPI declares (2026-12-20 audit) for the core controls.
    ("pixverse-v6", "text"): {"prompt", "aspect_ratio", "resolution", "duration", "generate_audio_switch", "negative_prompt", "seed"},
    ("pixverse-v6", "image"): {"prompt", "image_url", "resolution", "duration", "generate_audio_switch", "negative_prompt", "seed"},
    ("kling-v3-4k", "text"): {"prompt", "aspect_ratio", "duration", "generate_audio", "negative_prompt"},
    ("kling-v3-4k", "image"): {"prompt", "start_image_url", "duration", "generate_audio", "negative_prompt", "end_image_url"},
    ("kling-v2.5-turbo-pro", "image"): {"prompt", "image_url", "duration", "negative_prompt", "tail_image_url"},
    ("grok-imagine-1.5", "text"): {"prompt", "aspect_ratio", "resolution", "duration", "generate_audio"},
    ("grok-imagine-1.5", "image"): {"prompt", "image_url", "resolution", "duration", "generate_audio", "end_image_url"},
    ("minimax-h3", "text"): {"prompt", "aspect_ratio", "resolution", "duration", "seed"},
    ("minimax-h3", "image"): {"prompt", "image_url", "resolution", "duration", "seed", "end_image_url"},
    ("hailuo-02", "text"): {"prompt", "duration"},
    ("hailuo-02", "image"): {"prompt", "image_url", "resolution", "duration", "end_image_url"},
}


@pytest.mark.parametrize("family_id,modality", sorted(_VENDOR_SCHEMA_ROWS))
def test_catalog_corrections_send_exactly_the_vendor_keys(family_id, modality):
    """Direct-FAL payload with every control set carries every declared core key and nothing else."""
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    meta = FAL_FAMILIES[family_id]
    image = modality == "image"
    payload = _build_payload(meta, prompt="x", image_url="https://s.png" if image else None, duration=6, aspect_ratio="16:9",
                             resolution="720p", negative_prompt="blurry", audio=True, seed=3,
                             end_image_url="https://e.png" if image and meta["end_image"] else None)
    assert set(payload) == _VENDOR_SCHEMA_ROWS[(family_id, modality)]


def test_catalog_correction_wire_values_match_vendor_enums():
    from plugins.video_gen.fal import FAL_FAMILIES, _build_payload

    def build(fid, **kw):
        base = dict(prompt="x", image_url=None, duration=7, aspect_ratio="16:9", resolution="720p", negative_prompt=None, audio=False, seed=None)
        return _build_payload(FAL_FAMILIES[fid], **{**base, **kw})

    assert build("pixverse-v6", aspect_ratio="21:9")["aspect_ratio"] == "21:9"
    assert build("pixverse-v6")["generate_audio_switch"] is False
    assert build("pixverse-v6", managed=True)["generate_audio"] is False  # Portal renames to generate_audio_switch
    assert build("grok-imagine-1.5", aspect_ratio="5:2")["aspect_ratio"] == "5:2"
    assert build("grok-imagine-1.5")["generate_audio"] is False
    assert build("minimax-h3", resolution="480p")["resolution"] == "480P"
    assert build("minimax-h3-max", resolution="1080p")["resolution"] == "1080P"
    assert build("happy-wan-prime", resolution="4k")["resolution"] == "4k"
