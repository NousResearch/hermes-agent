"""Simple creative model_options: native scalar fields, per-modality, bounded by the live vendor schema."""

import pytest

from plugins.video_gen.fal import FAL_FAMILIES, controls, creative, kling


def test_requested_controls_pass_through_natively():
    assert creative.validate("seedance-1.5-pro", {"camera_fixed": True}, "image") == {"camera_fixed": True}
    assert creative.validate("pixverse-v6", {"style": "clay", "generate_multi_clip_switch": True}, "text") == {
        "style": "clay", "generate_multi_clip_switch": True}
    assert creative.validate("luma-ray-3.2", {"loop": True}, "text") == {"loop": True}
    assert creative.validate("wan-2.6", {"multi_shots": True, "enable_prompt_expansion": False}, "reference") == {
        "multi_shots": True, "enable_prompt_expansion": False}
    assert creative.validate("kling-v3", {"cfg_scale": 0.7}, "image") == {"cfg_scale": 0.7}
    assert creative.validate("wan-2.2", {"guidance_scale": 4, "frames_per_second": 16.0}, "text") == {
        "guidance_scale": 4, "frames_per_second": 16}
    assert creative.validate("ltx-2.3", {"fps": 30, "camera_lora": "dolly_in"}, "text")["camera_lora"] == "dolly_in"
    assert creative.validate("minimax-h3", {"prompt_expansion_mode": "quality"}, "reference")
    assert creative.validate("kling-v3", None, "text") == {}


@pytest.mark.parametrize("family, options, modality", [
    ("ltx-2.3", {"image_strength": 0.5}, "text"),          # image-only field on text
    ("seedance-1.5-pro", {"camera_fixed": "yes"}, "text"),  # type
    ("seedance-1.5-pro", {"camera_fixed": 1}, "text"),
    ("kling-v3", {"cfg_scale": 1.5}, "text"),              # range 0-1
    ("kling-v3", {"cfg_scale": True}, "text"),
    ("wan-2.2", {"num_interpolated_frames": 2.5}, "text"),
    ("pixverse-v6", {"style": "watercolor"}, "text"),      # enum
    ("kling-v3", {"enable_safety_checker": False}, "text"),  # moderation never exposed
    ("veo3.1", {"end_user_id": "x"}, "text"),
    ("kling-v3", "cfg_scale=1", "text"),
])
def test_rejects_wrong_modality_type_range_and_unlisted(family, options, modality):
    with pytest.raises(ValueError):
        creative.validate(family, options, modality)


def test_schema_is_scalar_bounded_disjoint_and_on_real_families():
    banned = {"enable_safety_checker", "enable_output_safety_checker", "safety_tolerance", "end_user_id", "sync_mode",
              "prompt", "duration", "aspect_ratio", "resolution", "seed", "negative_prompt", "generate_audio"}
    for family, mods in creative._CONTROLS.items():
        assert family in FAL_FAMILIES
        assert set(mods) <= set(creative.MODALITIES)
        taken = set(controls.properties(family)) | {k for v in (kling.SUPPORT.get(family) or {}).values() for k in v}
        for fields in mods.values():
            for key, schema in fields.items():
                assert key not in banned and not key.endswith(("_url", "_urls")) and key not in taken, (family, key)
                assert schema["type"] in ("boolean", "integer", "number", "string")
                assert schema["type"] != "string" or schema.get("enum"), (family, key)
        merged = creative.properties(family)
        assert set(merged) == creative.owns(family)
    assert creative.properties("ltx-2.3")["image_strength"]["x-modalities"] == ["image"]
    assert creative.properties("not-a-family") == {}


@pytest.mark.parametrize("family, options, mode, seconds, resolution, end_frame, valid", [
    ("luma-ray-3.2", {"loop": True}, "text", 5, "720p", None, True),
    ("luma-ray-3.2", {"loop": True}, "image", 5, "720p", "end.png", False),
    ("luma-ray-3.2", {"loop": True, "hdr": True}, "text", 5, "720p", None, False),
    ("luma-ray-3.2", {"hdr": True}, "text", 10, "1080p", None, False),
    ("luma-ray-3.2", {"hdr": True}, "image", 10, "1080p", None, True),
    ("happy-wan-prime", {"hdr": True}, "text", 5, "1080p", None, False),
    ("happy-wan-prime", {"hdr": True}, "text", 5, "4k", None, True),
    ("happy-wan-prime", {"hdr": True}, "text", 5, "2160p", None, True),
    ("ltx-2.3", {"end_image_strength": 0.5}, "image", 5, "720p", None, False),
    ("ltx-2.3", {"end_image_strength": 0.5}, "image", 5, "720p", "end.png", True),
])
def test_visual_option_combinations(family, options, mode, seconds, resolution, end_frame, valid):
    args = family, options, mode, seconds, resolution, end_frame
    if valid:
        assert creative.visual_options(*args) == options
    else:
        with pytest.raises(ValueError):
            creative.visual_options(*args)
