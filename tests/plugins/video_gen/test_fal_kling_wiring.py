"""Check actual managed element and style media wiring without posting a generation."""
from plugins.video_gen.fal import kling, references


def test_o3_element_images_do_not_leak_into_style_references():
    refs = {"image": ["https://example.org/face.png", "https://example.org/profile.png", "https://example.org/style.png"]}
    opts = {"elements": [{"frontal_image": 0, "reference_images": [1]}],
            "multi_prompt": [{"prompt": "@Element1 enters, style of @Image1", "duration": 3}, {"prompt": "close-up", "duration": 3}]}
    plan, error = kling.plan("kling-o3", opts, prompt="", image_url=None, end_image_url=None, camera_motion=None,
                             refs=refs, duration=None, managed=True, base_modality="reference")
    assert not error and plan.modality == "reference" and plan.duration == 6
    _, _, fields, loose = kling.prepare(plan, refs=refs, image_url=None, end_image_url=None, managed=True, task_id=None)
    assert fields["elements"] == [{"frontal_image_url": refs["image"][0], "reference_image_urls": refs["image"][1:2]}]
    assert references.payload_fields("kling-o3", {"image": loose}, managed=True) == {"image_urls": refs["image"][2:]}
    assert fields["shot_type"] == "customize"
    _, error = kling.plan("kling-o3", opts, prompt="", image_url=None, end_image_url=None, camera_motion=None,
                          refs={**refs, "video": ["unused.mp4"]}, duration=None, managed=True, base_modality="reference")
    assert error and "reference_video_urls" in error[0]


def test_source_operations_must_opt_in_to_model_options():
    from agent.video_gen_provider import check_media_request
    caps = {"video_input": {"params": ["resolution"], "resolutions": ["auto"]}}
    _out, error = check_media_request(caps, {"video_url": "https://x/c.mp4", "model_options": {"shot_type": "intelligent"}})
    assert error and "model_options" in error
    assert check_media_request(caps, {"video_url": "https://x/c.mp4", "model_options": {}})[1] is None