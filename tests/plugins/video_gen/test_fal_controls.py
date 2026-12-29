"""Model-specific controls must reach the intended operation or fail before delivery."""

import pytest

from plugins.video_gen.fal import controls


def test_seedance_edit_is_explicit_and_cannot_degrade_to_generation():
    refs = {"image": ["object.png"], "video": ["source.mp4"]}
    requested = {"task": "editing", "return_last_frame": True, "codec": "H265"}
    with pytest.raises(ValueError, match="duration"):
        controls.validate("seedance-2.5", requested, refs, 10)
    with pytest.raises(ValueError, match="480p"):
        controls.validate("seedance-2.5", {"draft": True}, {}, None, "4k")
    opts = controls.validate("seedance-2.5", requested, refs, None)
    payload = {"aspect_ratio": "16:9", "resolution": "4k"}
    controls.apply(payload, opts)
    assert payload == {**requested, "duration": "auto", "aspect_ratio": "auto", "resolution": "4k"}
    for family, options, inputs in [("seedance-2.5", requested, {"image": refs["image"]}),
                                    ("seedance-2.0", requested, refs), ("seedance-2.5", {"draft": 1}, refs),
                                    ("seedance-2.5", {"video_urls": []}, refs)]:
        with pytest.raises(ValueError):
            controls.validate(family, options, inputs, None)


def test_flux_preserves_keyframe_pairs_and_refuses_ambiguous_timing():
    refs = {"image": ["last", "first"]}
    opts = controls.validate("flux-3", {"frame_indices": [120, 0]}, refs, 5)
    assert controls.keyframes(refs, opts) == {"keyframes": [{"frame_index": 120, "image_url": "last"},
                                                         {"frame_index": 0, "image_url": "first"}]}
    for indices in ([0], [0, 0], [0, 121], [-1, 0], [False, 1], None):
        with pytest.raises(ValueError):
            controls.validate("flux-3", {"frame_indices": indices}, refs, 5)