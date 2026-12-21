"""FAL clip edit/extend operations: every row matches fal's published schema, and the body each one sends is real.

``fal_video_ops_vendor_schemas.json`` is a trimmed copy of fal's queue OpenAPI for every endpoint in
``video_ops.VIDEO_OPS`` (property names, types, enums, bounds, ``maxItems``, ``required``). Regenerate it from
``https://fal.ai/api/openapi/queue/openapi.json?endpoint_id=<id>`` when a row changes; the tests never reach the network.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from plugins.video_gen import fal as fal_plugin
from plugins.video_gen.fal import media_ops, video_ops

VENDOR = json.loads((Path(__file__).with_name("fal_video_ops_vendor_schemas.json")).read_text(encoding="utf-8"))["endpoints"]
ALL_OPS = [(fid, name, op) for fid, ops in video_ops.VIDEO_OPS.items() for name, op in ops.items()]
_PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
_MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64


def _vendor_values(prop: dict) -> list:
    return [v for branch in prop.get("anyOf", [prop]) for v in branch.get("enum", [])]


def _maximal_raw(op: video_ops.VideoOp) -> dict:
    """Every tool-surface input the operation takes, at a legal value, with the most references it allows."""
    raw = {"video_url": "https://example.com/src.mp4", "source_request_id": "req-1"}
    if op.resolutions:
        raw["resolution"] = op.resolutions[-1]
    if op.aspect_ratios:
        raw["aspect_ratio"] = op.aspect_ratios[-1]
    if op.durations:
        raw["duration"] = (op.duration_enum or op.durations)[-1]
    raw.update({k: v for ok, k, v in ((op.seed, "seed", 7), (op.negative, "negative_prompt", "blur"), (op.audio_key, "audio", True)) if ok})
    for kind, (_key, n) in op.references.items():
        raw[video_ops.REFERENCE_ARGS[kind]] = [f"https://example.com/{kind}{i}" for i in range(n)]
    return raw


def _legal(schema: dict):
    if "anyOf" in schema:
        return _legal(schema["anyOf"][0])
    if "enum" in schema:
        return schema["enum"][-1]
    return {"boolean": True, "integer": schema.get("maximum"), "number": schema.get("maximum"), "object": {}}[schema["type"]]


@pytest.mark.parametrize(("family_id", "name", "op"), ALL_OPS, ids=[f"{f}:{n}" for f, n, _ in ALL_OPS])
def test_every_operation_sends_only_fields_fal_publishes(family_id, name, op):
    """Maximal body on both routes: keys, enums, bounds and reference caps all match the endpoint's own schema."""
    assert family_id in fal_plugin.FAL_FAMILIES and op.operation == name
    vendor = VENDOR[op.endpoint]
    props = vendor["properties"]
    options = {key: _legal(schema) for key, schema in op.options.items()}
    for a, _b in op.excludes:  # keep the maximal set legal
        options.pop(a, None)
    checked = video_ops.check_request(op, _maximal_raw(op))
    if any(r[1] == "resolution" for r in op.requires):
        checked["resolution"] = next(r[2] for r in op.requires if r[1] == "resolution")
    for managed in (False, True):
        payload = video_ops.build_payload(op, checked, prompt="go", model_options=options, managed=managed, upload=False)
        fal_keys = set(payload) - {"source_request_id"}
        assert fal_keys <= set(props), sorted(fal_keys - set(props))
        assert set(vendor["required"]) <= fal_keys
        assert ("source_request_id" in payload) is managed  # gateway-only provenance
    for key, schema in op.options.items():
        assert _vendor_values(schema) == _vendor_values(props[key]) or not _vendor_values(props[key])
        for bound in ("minimum", "maximum"):
            if bound in schema:
                assert schema[bound] == props[key].get(bound), (key, bound)
    assert set(op.resolutions) <= set(_vendor_values(props.get("resolution", {}))) or (op.endpoint == "fal-ai/veo3.1/extend-video")
    assert set(op.aspect_ratios) <= set(_vendor_values(props.get("aspect_ratio", {})))
    if op.durations:
        dur = props["duration"]
        values = [int(str(v).rstrip("s")) for v in _vendor_values(dur) if str(v).rstrip("s").isdigit()]
        lo = min(values) if values else next(b.get("minimum") for b in dur.get("anyOf", [dur]) if "minimum" in b)
        hi = max(values) if values else next(b.get("maximum") for b in dur.get("anyOf", [dur]) if "maximum" in b)
        assert lo <= op.durations[0] and op.durations[1] <= hi
    for _kind, (key, n) in op.references.items():
        assert key in props and props[key].get("maxItems", n) == n


def test_grok_edit_operation_sends_the_shipped_edit_body():
    """The operation path and the shipped media_ops edit build the same body on both routes (one endpoint row)."""
    op = video_ops.resolve_operation("grok-imagine-1.5", None, has_video=True)  # no operation: keeps editing
    raw = {"video_url": "https://example.com/c.mp4", "source_request_id": "req-9", "resolution": "720p"}
    for managed in (False, True):
        new = video_ops.build_payload(op, video_ops.check_request(op, raw), prompt="snow", model_options=None, managed=managed)
        old = media_ops.build_media_payload(media_ops.GROK_EDIT, raw, prompt="snow", image_url=None, managed=managed)
        assert (op.endpoint, new) == (media_ops.GROK_EDIT["endpoint"], old)


@pytest.mark.parametrize("managed", [False, True])
def test_clip_and_references_upload_as_one_batch(monkeypatch, tmp_path, managed):
    """Happy Wan edit with a local clip and a local reference image: both staged, clip first, native keys, remote URL kept."""
    clip, still = tmp_path / "src.mp4", tmp_path / "ref.png"
    clip.write_bytes(_MP4)
    still.write_bytes(_PNG)
    uploads: list = []

    def upload(data, mime, kind, *token):
        uploads.append((kind, mime))
        return f"https://v3.fal.media/files/{kind}{len(uploads) - 1}"
    monkeypatch.setattr("tools.fal_media_inputs._managed_token", lambda: "nous-token")
    monkeypatch.setattr("tools.fal_media_inputs._upload_managed", upload)
    monkeypatch.setattr("tools.fal_media_inputs._upload_direct", upload)
    op = video_ops.resolve_operation("happy-wan", {"operation": "edit"}, has_video=True)
    checked = video_ops.check_request(op, {"video_url": str(clip), "reference_image_urls": [str(still), "https://example.com/b.png"],
                                           "resolution": "720p", "audio": False})
    payload = video_ops.build_payload(op, checked, prompt="claymation", model_options={"operation": "edit"}, managed=managed)
    # Managed uploads both (clip first); direct uploads the clip and inlines the still as a data: URL.
    assert [k for k, _ in uploads] == (["video", "image"] if managed else ["video"])
    still_url = payload["reference_image_urls"][0]
    assert still_url == "https://v3.fal.media/files/image1" if managed else still_url.startswith("data:image/png;base64,")
    assert payload == {"prompt": "claymation", "video_url": "https://v3.fal.media/files/video0", "resolution": "720p", "audio": False,
                       "reference_image_urls": [still_url, "https://example.com/b.png"]}


def test_operation_choice_and_refusals():
    with pytest.raises(video_ops.VideoOpError, match="pass model_options.operation") as exc:
        video_ops.resolve_operation("happy-wan", None, has_video=True)
    assert exc.value.error_type == "missing_operation"
    assert video_ops.resolve_operation("veo3.1", None, has_video=True).operation == "extend"  # single op needs no choice
    assert video_ops.resolve_operation("pixverse-v6", None, has_video=False) is None
    with pytest.raises(video_ops.VideoOpError, match="Families that can edit:.*gemini-omni-flash"):
        video_ops.resolve_operation("veo3.1", {"operation": "edit"}, has_video=True)
    with pytest.raises(video_ops.VideoOpError, match="needs video_url"):
        video_ops.resolve_operation("flux-3", {"operation": "extend"}, has_video=False)
    with pytest.raises(video_ops.VideoOpError, match="apply only with video_url"):
        video_ops.resolve_operation("pixverse-v6", {"style": "clay"}, has_video=False)


@pytest.mark.parametrize(("family_id", "operation", "raw", "options", "error"), [
    ("veo3.1", "extend", {"duration": 8}, None, "duration not supported"),  # fixed 7 s: never silently dropped
    ("wan-2.7", "edit", {"reference_image_urls": ["a", "b"]}, None, "at most 1 item"),
    ("pixverse-v6", "extend", {"reference_image_urls": ["a"]}, None, "cannot be combined with video_url"),
    ("minimax-h3-max", "extend", {"aspect_ratio": "2:1"}, None, "aspect_ratio must be one of"),
    ("luma-ray-3.2", "edit", {"duration": 7}, None, "one of 5, 10"),
    ("kling-o3", "edit", {"image_url": "https://example.com/i.png"}, None, "image_url cannot be combined"),
    ("pixverse-v6", "extend", {}, {"style": "noir"}, "style must be"),
    ("kling-o3", "edit", {}, {"keep_audio": 1}, "keep_audio must be true/false"),
    ("ltx-2.3", "extend", {}, {"num_frames": 482}, "num_frames must be"),
    ("ltx-2.3", "edit", {}, {"extend_direction": "forward"}, "not an option of"),
    ("luma-ray-3.2", "edit", {}, {"auto_controls": True, "edit_strength": "flex_1"}, "cannot be combined"),
    ("happy-wan-prime", "extend", {"resolution": "1080p"}, {"hdr": True}, "needs resolution '4k'"),
])
def test_requests_outside_the_schema_are_refused(family_id, operation, raw, options, error):
    op = video_ops.VIDEO_OPS[family_id][operation]
    with pytest.raises(video_ops.VideoOpError, match=error):
        checked = video_ops.check_request(op, {"video_url": "https://example.com/c.mp4", **raw})
        video_ops.build_payload(op, checked, prompt="p", model_options=options, managed=False, upload=False)


def test_duration_and_audio_use_each_endpoints_spelling():
    def body(family_id, operation, raw):
        op = video_ops.VIDEO_OPS[family_id][operation]
        checked = video_ops.check_request(op, {"video_url": "https://example.com/c.mp4", **raw})
        return video_ops.build_payload(op, checked, prompt="p", model_options=None, managed=False, upload=False)
    assert body("luma-ray-3.2", "edit", {"duration": 10})["duration"] == "10s"
    assert body("flux-3", "extend", {"duration": 12, "audio": False}) == {
        "prompt": "p", "video_url": "https://example.com/c.mp4", "duration": 12, "generate_audio": False}
    assert body("pixverse-v6", "extend", {"audio": True})["generate_audio_switch"] is True
    assert body("wan-2.7", "edit", {"reference_image_urls": ["https://example.com/r.png"]})["reference_image_url"] == "https://example.com/r.png"


def test_capabilities_view_matches_the_media_validator_shape():
    """A single-op family advertises that op as ``video_input``; a multi-op one a union plus per-op specs."""
    from agent.video_gen_provider import check_media_request
    caps = video_ops.capability_fields("pixverse-v6")
    assert caps["video_operations"] == ["extend"] and caps["model_options"]["operation"]["enum"] == ["extend"]
    checked, error = check_media_request(caps, {"video_url": "https://example.com/c.mp4", "duration": 15, "resolution": "1080p"})
    assert error is None and checked["duration"] == 15
    union = video_ops.capability_fields("happy-wan")["video_input"]
    assert set(union["operations"]) == {"edit", "extend"} and "model_options.operation" in union["note"]
    assert video_ops.capability_fields("kling-v3") == {}
