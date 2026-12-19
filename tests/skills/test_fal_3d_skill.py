"""Invariants for optional-skills/creative/fal-3d/scripts/fal_3d.py."""

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "optional-skills" / "creative" / "fal-3d" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import fal_3d

# Input keys each endpoint's fal OpenAPI schema declares (captured 2026-09-26). A payload key
# outside this set would be forwarded to an endpoint that never declared it.
DECLARED = {
    "tripo3d/p2/text-to-3d": {"prompt", "negative_prompt", "texture", "pbr", "texture_quality", "texture_version",
                              "delight", "quad", "face_limit", "model_seed", "texture_seed", "image_seed",
                              "export_uv", "export_orientation", "auto_size"},
    "tripo3d/p2/image-to-3d": {"image_url", "texture", "pbr", "texture_quality", "texture_version", "delight",
                               "quad", "face_limit", "model_seed", "texture_seed", "export_uv",
                               "export_orientation", "auto_size"},
    # tripo3d/h3.5/* captured 2026-12-05.
    "tripo3d/h3.5/text-to-3d": {"prompt", "negative_prompt", "texture", "pbr", "texture_quality", "geometry_quality",
                                "face_limit", "model_seed", "texture_seed", "image_seed", "upscale", "auto_size",
                                "enable_safety_checker"},
    "tripo3d/h3.5/image-to-3d": {"image_url", "texture", "pbr", "texture_quality", "texture_alignment",
                                 "geometry_quality", "face_limit", "model_seed", "texture_seed", "orientation",
                                 "upscale", "auto_size", "enable_safety_checker"},
    # meshy/v7.5/* captured 2026-12-10.
    "meshy/v7.5/text-to-3d": {"add_low_poly", "alpha_thumbnail", "animation_action_id", "auto_size",
                              "decimation_mode", "enable_animation", "enable_pbr", "enable_prompt_expansion",
                              "enable_rigging", "enable_safety_checker", "geometry_resolution", "include_fingers",
                              "low_poly_detail", "low_poly_target_formats", "mode", "origin_at", "pose_mode",
                              "prompt", "rigging_height_meters", "should_remesh", "skeleton_template",
                              "target_formats", "target_polycount", "texture_image_url", "texture_model",
                              "texture_prompt", "texture_resolution", "thumbnail_resolution", "topology"},
    "meshy/v7.5/image-to-3d": {"add_low_poly", "alpha_thumbnail", "animation_action_id", "auto_size",
                               "decimation_mode", "enable_animation", "enable_pbr", "enable_rigging",
                               "enable_safety_checker", "geometry_resolution", "image_enhancement", "image_url",
                               "include_fingers", "is_a_t_pose", "low_poly_detail", "low_poly_target_formats",
                               "model_type", "multi_view_thumbnails", "origin_at", "pose_mode",
                               "rigging_height_meters", "save_pre_remeshed_model", "should_remesh", "should_texture",
                               "skeleton_template", "symmetry_mode", "target_formats", "target_polycount",
                               "texture_image_url", "texture_model", "texture_prompt", "texture_resolution",
                               "thumbnail_resolution", "topology"},
    "meshy/t2.5/text-to-3d": {"prompt", "mode", "texture_prompt", "texture_image_url", "texture_model", "seed",
                              "enable_safety_checker", "pose_mode", "enable_pbr", "target_polycount",
                              "enable_prompt_expansion", "enable_rigging", "rigging_height_meters",
                              "enable_animation", "animation_action_id"},
    "meshy/t2.5/image-to-3d": {"image_url", "should_texture", "texture_prompt", "texture_image_url", "texture_model",
                               "enable_safety_checker", "pose_mode", "enable_pbr", "target_polycount",
                               "enable_rigging", "rigging_height_meters", "enable_animation", "animation_action_id"},
    # meshy/t3-preview/* and bytedance/seed3d/v3 captured 2026-12-17.
    "meshy/t3-preview/text-to-3d": {"animation_action_id", "enable_animation", "enable_pbr", "enable_prompt_expansion",
                                    "enable_rigging", "enable_safety_checker", "include_fingers", "pose_mode", "prompt",
                                    "rigging_height_meters", "should_texture", "skeleton_template", "target_formats",
                                    "target_polycount", "texture_image_url", "texture_model", "texture_prompt",
                                    "texture_resolution", "topology"},
    "meshy/t3-preview/image-to-3d": {"animation_action_id", "auto_polycount", "enable_animation", "enable_pbr",
                                     "enable_rigging", "enable_safety_checker", "image_url", "include_fingers",
                                     "pose_mode", "rigging_height_meters", "should_texture", "skeleton_template",
                                     "target_formats", "target_polycount", "texture_image_url", "texture_model",
                                     "texture_prompt", "texture_resolution", "topology"},
    "bytedance/seed3d/v3": {"back_image_url", "bottom_image_url", "face_count", "geometry_detail", "geometry_quality",
                            "image_url", "left_image_url", "output_format", "right_image_url", "texture",
                            "texture_resolution", "top_image_url"},
    "fal-ai/hunyuan-3d/v3.1/pro/text-to-3d": {"prompt", "generate_type", "enable_pbr", "face_count"},
    "fal-ai/hunyuan-3d/v3.1/pro/image-to-3d": {"input_image_url", "generate_type", "enable_pbr", "face_count",
                                                "back_image_url", "left_image_url", "right_image_url", "top_image_url",
                                                "bottom_image_url", "left_front_image_url", "right_front_image_url"},
    "fal-ai/hunyuan-3d/v3.1/rapid/text-to-3d": {"prompt", "enable_pbr", "enable_geometry"},
    "fal-ai/hunyuan-3d/v3.1/rapid/image-to-3d": {"input_image_url", "enable_pbr", "enable_geometry"},
    "fal-ai/trellis-2": {"image_url", "seed", "decimation_target", "texture_size", "resolution", "remesh",
                         "remesh_band", "remesh_project", "ss_sampling_steps", "ss_guidance_strength",
                         "ss_guidance_rescale", "ss_rescale_t", "ss_guidance_interval_start", "ss_guidance_interval_end",
                         "shape_slat_sampling_steps", "shape_slat_guidance_strength", "shape_slat_guidance_rescale",
                         "shape_slat_rescale_t", "shape_slat_guidance_interval_start", "shape_slat_guidance_interval_end",
                         "tex_slat_sampling_steps", "tex_slat_guidance_strength", "tex_slat_guidance_rescale",
                         "tex_slat_rescale_t", "tex_slat_guidance_interval_start", "tex_slat_guidance_interval_end",
                         "uv_unwrap_angle_threshold_deg", "uv_unwrap_smooth_strength", "uv_unwrap_refine_iterations",
                         "uv_unwrap_global_iterations"},
}

EVERY_KNOB = ["--pbr", "--quad", "--faces", "999999999", "--seed", "7",
              "--negative-prompt", "blurry", "--texture-quality", "detailed", "--dry-run"]


@pytest.mark.parametrize("model", sorted(fal_3d.MODELS))
@pytest.mark.parametrize("modality", ["text", "image"])
@pytest.mark.parametrize("textured", [False, True])
def test_dry_run_payload_only_uses_declared_keys(model, modality, textured, capsys):
    source = ["--prompt", "ceramic owl"] if modality == "text" else ["--image", "https://example.com/owl.png"]
    knobs = EVERY_KNOB if textured else ["--no-texture", *EVERY_KNOB]
    endpoint = fal_3d.MODELS[model][modality]
    if endpoint is None:
        with pytest.raises(SystemExit):
            fal_3d.main(["--model", model, *source, *knobs])
        return
    fal_3d.main(["--model", model, *source, *knobs])
    out = json.loads(capsys.readouterr().out)
    assert out["endpoint"] == endpoint
    assert set(out["payload"]) <= DECLARED[endpoint], f"{model}/{modality} leaks undeclared keys"
    # --no-texture must land as the endpoint's own texture-off marker, and a clamped face count
    # must stay inside the declared range.
    texture_off = any(out["payload"].get(k) == v for k, v in fal_3d.TEXTURE_OFF_MARKERS)
    if textured:  # a textured request never carries a texture-off marker
        assert not texture_off, f"{model} drops textures on a textured request"
    elif model != "trellis-2":  # TRELLIS.2 always textures; the script says so on stderr instead
        assert texture_off, f"{model} ignores --no-texture"
    rng = fal_3d.MODELS[model]["faces"]
    for key in fal_3d.FACE_KEYS:
        if key in out["payload"]:
            assert rng and rng[0] <= out["payload"][key] <= rng[1], f"{model} faces outside {rng}"


def test_pick_mesh_prefers_glb_across_declared_output_shapes():
    glb = {"url": "https://v3b.fal.media/files/x/model.glb", "content_type": "model/gltf-binary"}
    obj = {"url": "https://v3b.fal.media/files/x/model.obj", "content_type": "model/obj"}
    # meshy / hunyuan pro / trellis: model_glb; tripo: model_mesh; hunyuan rapid: model_urls + model_obj only
    assert fal_3d.pick_mesh({"model_glb": glb, "model_urls": {"fbx": obj}}) == (glb["url"], "glb")
    assert fal_3d.pick_mesh({"model_mesh": glb, "rendered_image": None}) == (glb["url"], "glb")
    assert fal_3d.pick_mesh({"model_urls": {"obj": obj}, "model_obj": obj, "texture": None}) == (obj["url"], "obj")
    # The extension comes from the URL path, never a signed query string.
    signed = {"url": "https://v3b.fal.media/files/x/model.obj?sig=a.b.c"}
    assert fal_3d.pick_mesh({"model_mesh": signed}) == (signed["url"], "obj")
    with pytest.raises(SystemExit):
        fal_3d.pick_mesh({"thumbnail": glb})


def test_default_output_takes_the_returned_format(tmp_path, monkeypatch):
    """No -o: the file is named after the format the endpoint returned, even for dotted model ids."""
    import io
    import types

    mtl = {"url": "https://x/EHz_material.mtl", "file_name": "material.mtl"}
    png = {"url": "https://x/T0q_material.png", "file_name": "material.png"}
    result = {"model_urls": {"obj": {"url": "https://x/m.obj"}, "mtl": mtl, "texture": png},
              "model_obj": {"url": "https://x/m.obj"}, "material_mtl": mtl, "texture": png}
    monkeypatch.setitem(sys.modules, "fal_client", types.SimpleNamespace(subscribe=lambda *a, **k: result))
    monkeypatch.setattr(fal_3d.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"mesh"))
    monkeypatch.chdir(tmp_path)
    out = fal_3d.generate("hunyuan-3.1-rapid", "e", {}, None)
    assert (out["format"], Path(out["output"]).name) == ("obj", "fal-3d-hunyuan-3.1-rapid.obj")
    # The OBJ's material and texture land beside it under the names the OBJ/MTL reference.
    assert sorted(Path(p).name for p in out["companions"]) == ["material.mtl", "material.png"]
    assert (tmp_path / "material.png").read_bytes() == b"mesh"
