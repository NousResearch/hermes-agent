"""Kling elements / multi-shot (``plugins/video_gen/fal/kling.py``): live-schema conformance, validation before any read,
and the one-batch staging that checks element media before the first upload. No network: uploads are stubbed."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest

from plugins.video_gen.fal import FAL_FAMILIES, kling, references

SNAPSHOT = json.loads((Path(__file__).parent / "fixtures" / "kling_option_schemas.json").read_text())["families"]


def _plan(family_id="kling-v3-pro", options=None, *, prompt="", image_url=None, end_image_url=None, camera_motion=None,
          refs=None, duration=None, managed=False, base_modality=None):
    refs = refs or {}
    base = base_modality or ("reference" if refs else "image" if image_url else "text")
    return kling.plan(family_id, options, prompt=prompt, image_url=image_url, end_image_url=end_image_url, camera_motion=camera_motion,
                      refs=refs, duration=duration, managed=managed, base_modality=base)


def _png(width=400, height=400) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (120, 40, 200)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


_MP4 = "data:video/mp4;base64," + base64.b64encode(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64).decode()


# ─── Live schema conformance (fixture: trimmed fal OpenAPI for every Kling endpoint in the catalog) ──────────────────

@pytest.mark.parametrize("family_id", sorted(SNAPSHOT))
def test_support_table_matches_the_live_schemas(family_id):
    for modality, row in SNAPSHOT[family_id].items():
        meta = FAL_FAMILIES[family_id]
        endpoint = references.REFERENCE_SPECS[family_id].endpoint if modality == "reference" else meta[f"{modality}_endpoint"]
        assert endpoint == row["endpoint"]
        assert kling.supported(family_id, modality) == frozenset(row["options"]), (family_id, modality)
        if "shot_type" in row["options"]:
            assert tuple(row["shot_type_enum"]) == kling.SHOT_TYPES
        if "multi_prompt" in row["options"]:
            shot = row["shot"]
            assert shot["prompt_max"] == kling.SHOT_PROMPT_MAX and shot["required"] == ["prompt"]
            assert [int(d) for d in shot["duration_enum"]] == list(range(kling.SHOT_SECONDS[0], kling.SHOT_SECONDS[1] + 1))
            assert [int(d) for d in row["duration_enum"]] == list(range(kling.TOTAL_SECONDS[0], kling.TOTAL_SECONDS[1] + 1))
        if "elements" in row["options"]:
            assert row["element_fields"] == ["frontal_image_url", "reference_image_urls", "video_url", "voice_id"]


def test_families_without_options_advertise_none():
    for family_id in FAL_FAMILIES:
        if family_id not in kling.SUPPORT:
            assert kling.option_schemas(family_id, managed=False) == {} and kling.media_allowance(family_id) == {}


def test_option_schemas_are_per_family_and_route():
    assert set(kling.option_schemas("kling-v3-pro", managed=False)) == {"elements", "multi_prompt", "shot_type"}
    assert set(kling.option_schemas("kling-v3-turbo", managed=False)) == {"multi_prompt"}
    o3 = kling.option_schemas("kling-o3", managed=True)
    assert set(o3) == {"elements", "multi_prompt", "shot_type"}
    assert "voice_id" not in o3["elements"]["items"]["properties"]  # a fal voice id cannot resolve on the gateway's account
    assert "voice_id" in kling.option_schemas("kling-o3", managed=False)["elements"]["items"]["properties"]
    shot = o3["multi_prompt"]["items"]["properties"]
    assert shot["prompt"]["maxLength"] == 512 and (shot["duration"]["minimum"], shot["duration"]["maximum"]) == (1, 15)
    assert kling.media_allowance("kling-v3")["reference_video_urls"] == 1 and kling.media_allowance("kling-v3-turbo") == {}


# ─── Storyboards ───────────────────────────────────────────────────────────────────────────────────────────────────────

def test_multi_prompt_sends_string_shot_durations_customize_and_the_total():
    plan, error = _plan("kling-v3-pro", {"multi_prompt": [{"prompt": " A ", "duration": 4}, {"prompt": "B"}]})
    assert error is None and plan.modality == "text" and not plan.needs_prompt
    assert plan.options == {"multi_prompt": [{"prompt": "A", "duration": "4"}, {"prompt": "B", "duration": "5"}], "shot_type": "customize"}
    assert plan.duration == 9
    turbo, error = _plan("kling-v3-turbo", {"multi_prompt": [{"prompt": "A", "duration": 3}]}, image_url="https://x/a.png")
    assert error is None and turbo.modality == "image" and "shot_type" not in turbo.options  # Turbo declares no shot_type


@pytest.mark.parametrize("options,kw,error_type", [
    ({"multi_prompt": [{"prompt": "A"}]}, {"prompt": "also"}, "conflicting_inputs"),
    ({"multi_prompt": [{"prompt": "A", "duration": 5}]}, {"duration": 6}, "conflicting_inputs"),
    ({"multi_prompt": [{"prompt": "A", "duration": 10}, {"prompt": "B", "duration": 6}]}, {}, "invalid_model_option"),
    ({"multi_prompt": [{"prompt": "A", "duration": 2}]}, {}, "invalid_model_option"),  # under the 3 s clip minimum
    ({"multi_prompt": [{"prompt": "A", "duration": 1}] * 7}, {}, "invalid_model_option"),
    ({"multi_prompt": [{"prompt": "x" * 513}]}, {}, "invalid_model_option"),
    ({"multi_prompt": [{"prompt": "A", "duration": True}]}, {}, "invalid_model_option"),
    ({"multi_prompt": [{"prompt": "A", "camera": "pan"}]}, {}, "invalid_model_option"),
    ({"multi_prompt": []}, {}, "invalid_model_option"),
    ({"multi_prompt": [{"prompt": "A"}], "shot_type": "intelligent"}, {}, "conflicting_inputs"),
    ({"multi_prompt": [{"prompt": "A"}]}, {"image_url": "https://x/a.png", "end_image_url": "https://x/b.png"}, "conflicting_inputs"),
    ({"shot_type": "auto"}, {}, "invalid_model_option"),
    ({"cfg_scale": 0.5}, {}, "invalid_model_option"),
])
def test_storyboard_refusals(options, kw, error_type):
    plan, error = _plan("kling-v3-pro", options, **kw)
    assert plan is None and error[1] == error_type, error


def test_unsupported_family_or_option_is_refused_with_alternatives():
    _p, error = _plan("kling-v2.6-pro", {"multi_prompt": [{"prompt": "A"}]})
    assert error[1] == "model_option_unsupported" and "kling-v3" in error[0]
    _p, error = _plan("kling-v3-turbo", {"shot_type": "intelligent"}, prompt="p")
    assert error[1] == "model_option_unsupported"
    _p, error = _plan("kling-o3", {"shot_type": "intelligent"}, prompt="p")
    assert error is None and _p.options == {"shot_type": "intelligent"}
    assert _plan("kling-v3", None, prompt="p") == (None, None) and _plan("kling-v3", {"elements": None}, prompt="p") == (None, None)


# ─── Elements ──────────────────────────────────────────────────────────────────────────────────────────────────────────

IMG = {"image": ["https://x/front.png", "https://x/side.png", "https://x/back.png"]}


def test_v3_elements_run_on_image_to_video_and_need_the_start_frame():
    options = {"elements": [{"frontal_image": 0, "reference_images": [1, 2]}]}
    plan, error = _plan("kling-v3-pro", options, prompt="@Element1 waves", refs=IMG, image_url="https://x/start.png")
    assert error is None and plan.modality == "image" and plan.loose_images == [] and plan.shared_refs(IMG) == {}
    _p, error = _plan("kling-v3-pro", options, prompt="p", refs=IMG)
    assert error[1] == "elements_without_start"
    _p, error = _plan("kling-v3-pro", {"elements": [{"frontal_image": 0, "reference_images": [1]}]}, prompt="p", refs=IMG,
                      image_url="https://x/s.png")
    assert error[1] == "conflicting_inputs"  # back.png belongs to no element and v3 i2v has no loose reference list


def test_o3_elements_route_to_reference_to_video_with_loose_style_images():
    refs = {"image": IMG["image"] + ["https://x/style.png"], "video": ["https://x/dog.mp4"]}
    options = {"elements": [{"frontal_image": 0, "reference_images": [1, 2]}, {"video": 0}]}
    plan, error = _plan("kling-o3", options, prompt="@Element1 walks @Element2", refs=refs, managed=True)
    assert error is None and plan.modality == "reference"
    assert plan.loose_images == ["https://x/style.png"] and plan.shared_refs(refs) == {"image": ["https://x/style.png"]}
    _p, error = _plan("kling-o3", options, prompt="p", refs=refs, image_url="https://x/s.png")
    assert error[1] == "conflicting_inputs"


@pytest.mark.parametrize("elements,refs,managed,error_type", [
    ([{"frontal_image": 0, "reference_images": [1], "video": 0}], {**IMG, "video": ["v"]}, False, "invalid_model_option"),
    ([{"frontal_image": 0}], IMG, False, "invalid_model_option"),
    ([{"frontal_image": 0, "reference_images": [1, 2, 0]}], IMG, False, "invalid_model_option"),  # index reused
    ([{"frontal_image": 0, "reference_images": [1, 2, 3, 4]}], {"image": ["a", "b", "c", "d", "e"]}, False, "invalid_model_option"),
    ([{"frontal_image": 0, "reference_images": [7]}], IMG, False, "invalid_model_option"),
    ([{"frontal_image": True, "reference_images": [1]}], IMG, False, "invalid_model_option"),
    ([{"video": 0}, {"video": 1}], {"video": ["v0", "v1"]}, False, "invalid_model_option"),
    ([{"video": 0}], {}, False, "invalid_model_option"),
    ([{"video": 0, "voice_id": "v1"}], {"video": ["v"]}, True, "model_option_unsupported"),
    ([{"video": 0, "url": "https://x"}], {"video": ["v"]}, False, "invalid_model_option"),  # no raw URLs inside elements
    ([{"video": 0}, *({"frontal_image": 2 * i, "reference_images": [2 * i + 1]} for i in range(4))],
     {"image": [f"i{n}" for n in range(8)], "video": ["v"]}, False, "too_many_references"),  # 5 > 4 with a video
])
def test_element_refusals(elements, refs, managed, error_type):
    _p, error = _plan("kling-o3", {"elements": elements}, prompt="p", refs=refs, managed=managed)
    assert error is not None and error[1] == error_type, error


def test_reference_lists_without_elements_on_v3_are_refused():
    _p, error = _plan("kling-v3-pro", {"multi_prompt": [{"prompt": "A"}]}, refs=IMG)
    assert error[1] == "reference_unsupported" and "elements" in error[0]
    _p, error = _plan("kling-v3-pro", {"multi_prompt": [{"prompt": "A"}]}, refs={"audio": ["a.wav"]})
    assert error[1] == "conflicting_inputs"


# ─── Staging: one batch, element limits checked before any upload ──────────────────────────────────────────────────────

@pytest.fixture
def uploads(monkeypatch):
    log: list = []

    def upload(data, mime, kind, token=None):
        log.append((kind, mime, len(data)))
        return f"https://v3.fal.media/files/{kind}{len(log) - 1}"
    monkeypatch.setattr("tools.fal_media_inputs._managed_token", lambda: "nous-token")
    monkeypatch.setattr("tools.fal_media_inputs._upload_managed", upload)
    monkeypatch.setattr("tools.fal_media_inputs._upload_direct", upload)
    return log


def test_prepare_builds_nested_elements_from_one_batch(uploads):
    refs = {"image": [_png(), _png(), "https://x/style.png"], "video": [_MP4]}
    plan, error = _plan("kling-o3", {"elements": [{"frontal_image": 0, "reference_images": [1]}, {"video": 0}],
                                     "multi_prompt": [{"prompt": "@Element1 enters", "duration": 3}, {"prompt": "@Element2 barks", "duration": 4}]},
                        refs=refs, managed=True)
    assert error is None
    start, end, fields, loose = kling.prepare(plan, refs=refs, image_url=None, managed=True)
    assert (start, end) == (None, None) and loose == ["https://x/style.png"]
    assert fields["elements"] == [{"frontal_image_url": "https://v3.fal.media/files/image0", "reference_image_urls": ["https://v3.fal.media/files/image1"]},
                                  {"video_url": "https://v3.fal.media/files/video2"}]
    assert fields["shot_type"] == "customize" and [s["duration"] for s in fields["multi_prompt"]] == ["3", "4"]
    assert [k for k, _m, _n in uploads] == ["image", "image", "video"]


def test_v3_start_and_end_frames_ride_in_the_same_batch(uploads):
    refs = {"image": [_png(), _png(600, 300)]}
    plan, error = _plan("kling-v3-4k", {"elements": [{"frontal_image": 0, "reference_images": [1], "voice_id": "voice-1"}]},
                        prompt="@Element1 speaks", refs=refs, image_url=_png(), end_image_url="https://x/end.png")
    assert error is None
    start, end, fields, loose = kling.prepare(plan, refs=refs, image_url=_png(), end_image_url="https://x/end.png", managed=True)
    assert start == "https://v3.fal.media/files/image0" and end == "https://x/end.png" and loose == []
    assert fields["elements"][0]["voice_id"] == "voice-1" and len(uploads) == 3


@pytest.mark.parametrize("bad", [_png(200, 400), _png(1200, 400)], ids=["too-small", "too-wide"])
@pytest.mark.parametrize("managed", [True, False], ids=["managed", "direct"])
def test_bad_element_image_refuses_the_batch_before_any_upload(uploads, bad, managed):
    refs = {"image": [_png(), bad], "video": [_MP4]}
    plan, error = _plan("kling-o3", {"elements": [{"frontal_image": 0, "reference_images": [1]}, {"video": 0}]}, prompt="p", refs=refs)
    assert error is None
    with pytest.raises(ValueError, match=r"reference_image_urls\[1\]"):
        kling.prepare(plan, refs=refs, image_url=None, managed=managed)
    assert uploads == []  # the video (and every other file) stayed local


def test_oversized_element_video_is_refused_before_upload(uploads, monkeypatch):
    monkeypatch.setattr(kling, "VIDEO_MAX_BYTES", 16)
    refs = {"video": [_MP4]}
    plan, _e = _plan("kling-o3", {"elements": [{"video": 0}]}, prompt="p", refs=refs)
    with pytest.raises(ValueError, match="200 MB"):
        kling.prepare(plan, refs=refs, image_url=_png(), managed=True)
    assert uploads == []


def test_credential_files_are_refused_by_the_guarded_reader(uploads, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".hermes").mkdir(parents=True)
    secret = home / ".hermes" / ".env"
    secret.write_text("FAL_KEY=sk-test\n")
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    refs = {"image": [_png(), str(secret)]}
    plan, _e = _plan("kling-o3", {"elements": [{"frontal_image": 0, "reference_images": [1]}]}, prompt="p", refs=refs)
    with pytest.raises(ValueError):
        kling.prepare(plan, refs=refs, image_url=None, managed=True)
    assert uploads == []


def test_large_character_views_bypass_inline_resize():
    from tools.fal_media_inputs import _inline_with_exact, stage_media_batch
    import random
    from PIL import Image

    buf = io.BytesIO()
    Image.frombytes("RGBA", (600, 300), random.Random(7).randbytes(600 * 300 * 4)).save(buf, format="PNG")
    source = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    with stage_media_batch([(source, "image")] * 8) as batch:
        urls, slots = _inline_with_exact(batch, set(range(8)), direct=True)
        assert slots == set(range(8))
        assert urls == [source] * 8
        with pytest.raises(ValueError, match="inline limit"):
            _inline_with_exact(batch, set(range(8)), direct=False)
        assert batch.staged[0].read() == buf.getvalue()
    view = _png(500, 500)
    with stage_media_batch([(source, "image")] * 4 + [(view, "image")] * 2) as batch:
        for direct in (True, False):
            urls, slots = _inline_with_exact(batch, {4, 5}, direct=direct)
            assert not slots and urls[-2:] == [view, view] and urls[0] != source