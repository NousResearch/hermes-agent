"""Managed/direct parity for FAL reference-to-video: the body each route actually delivers to fal must satisfy the
endpoint's live input schema, with no network and no stubs.

``fal_reference_schemas.json`` holds fal's published input schema for every reference endpoint (trimmed to type, enum
and bounds) and the production tool gateway's rewrite rows for them; ``_upstream`` ports the gateway's
``buildFalUpstreamPayload`` so the managed body is the one fal would receive.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

import pytest

from plugins.video_gen import fal as fal_plugin
from plugins.video_gen.fal import references

FIXTURE = json.loads((Path(__file__).with_name("fal_reference_schemas.json")).read_text(encoding="utf-8"))


def _upstream(endpoint: str, payload: dict) -> dict:
    """hermes-portal tool-gateway rewrites.ts: drop, rename (the endpoint's own spelling wins), duration form, set."""
    row = FIXTURE["gateway_rows"].get(endpoint, {})
    rename = row.get("rename", {})
    body = {}
    for key, value in payload.items():
        if key == "source_request_id" or key in row.get("drop", ()):
            continue
        target = rename.get(key, key)
        if target != key and target in payload:
            continue
        body[target] = value
    form, raw = row.get("duration"), body.get("duration")
    match = re.fullmatch(r"\s*(\d+)s?\s*", raw) if isinstance(raw, str) else None
    seconds = raw if isinstance(raw, int) and not isinstance(raw, bool) else int(match.group(1)) if match else None
    if form and seconds is not None:
        body["duration"] = seconds if form == "int" else f"{seconds}s" if form == "secondsSuffix" else str(seconds)
    body.update(row.get("set", {}))
    return body


def _fits(value, prop: dict) -> bool:
    for alt in prop.get("anyOf", [prop]):
        kind, enum = alt.get("type"), alt.get("enum")
        if enum is not None and value not in enum:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if {"string": isinstance(value, str), "boolean": isinstance(value, bool), "null": value is None,
            "integer": number and float(value).is_integer(), "number": number,
            "array": isinstance(value, list) and len(value) <= alt.get("maxItems", len(value))}.get(kind, enum is not None):
            if not number or alt.get("minimum", value) <= value <= alt.get("maximum", value):
                return True
    return False


def _schema_errors(endpoint: str, body: dict) -> list[str]:
    schema = FIXTURE["schemas"][endpoint]
    props = schema["properties"]
    errors = [f"unknown field {k}" for k in body if k not in props]
    errors += [f"{k}={v!r}" for k, v in body.items() if k in props and not _fits(v, props[k])]
    return errors + [f"missing {k}" for k in schema["required"] if k not in body]


def _refs_at_limit(family_id: str, managed: bool) -> dict[str, list[str]]:
    caps = references.limits(family_id, managed=managed)
    counts = dict(caps)
    if (cap := references.REFERENCE_SPECS[family_id].max_total) and sum(counts.values()) > cap:
        counts["image"] -= sum(counts.values()) - cap
    return {kind: [f"https://v3.fal.media/files/{kind}{i}" for i in range(n)] for kind, n in counts.items() if n > 0}


@pytest.mark.parametrize("managed", [False, True], ids=["direct", "managed"])
@pytest.mark.parametrize("family_id", [f for f in references.REFERENCE_SPECS if f in fal_plugin.FAL_FAMILIES])
def test_every_reference_body_the_route_builds_is_one_fal_accepts(family_id, managed):
    """Every aspect / resolution / duration bound with seed, negative prompt and audio set, and every kind filled to the
    route's limit: the delivered body uses the endpoint's own field names and fits its live schema on both routes."""
    spec = references.REFERENCE_SPECS[family_id]
    refs = _refs_at_limit(family_id, managed)
    if spec.managed_unavailable:  # direct-only: managed advertises nothing, never a silently smaller list
        assert references.limits(family_id, managed=True) == {} and references.limits(family_id, managed=False), family_id
        if managed:
            return
    else:
        assert references.limits(family_id, managed=True) == references.limits(family_id, managed=False), family_id
    family = references.reference_family(family_id, fal_plugin.FAL_FAMILIES[family_id])
    durations = (min(family["durations"]), max(family["durations"])) if family["durations"] else (None,)
    for aspect, resolution, duration in itertools.product(family["aspect_ratios"] or ("16:9",), family["resolutions"] or ("720p",),
                                                         durations):
        payload = fal_plugin._build_payload(family, prompt="@Image1 on a pier", image_url=None, duration=duration, aspect_ratio=aspect,
                                            resolution=resolution, negative_prompt="blur", audio=True, seed=7, managed=managed)
        if family_id == "flux-3":
            payload.update(fal_plugin.controls.keyframes(refs, {"frame_indices": list(range(len(refs["image"]))) }))
        else:
            payload.update(references.payload_fields(family_id, refs, managed=managed))
        body = _upstream(spec.endpoint, payload) if managed else payload
        assert _schema_errors(spec.endpoint, body) == [], (family_id, aspect, resolution, duration, body)
        assert {spec.keys[k]: len(v) for k, v in refs.items()} == {spec.keys[k]: len(body[spec.keys[k]]) for k in refs}, family_id


def test_seedance_25_object_swap_runs_managed_with_seed_every_resolution_and_mixed_audio():
    """Image + source video + audio on the managed route: native Seedance fields, seed and 1080p/4k survive the gateway,
    and the endpoint's own per-kind caps (30 / 10 / 10) are enforced before anything is uploaded."""
    family_id, endpoint = "seedance-2.5", "bytedance/seedance-2.5/reference-to-video"
    family = references.reference_family(family_id, fal_plugin.FAL_FAMILIES[family_id])
    caps = references.capability_fields(family_id, managed=True)
    assert (caps["max_reference_images"], caps["max_reference_videos"], caps["max_reference_audios"]) == (30, 10, 10)
    assert caps["reference_overrides"] == {"supports_seed": True, "resolutions": ["480p", "720p", "1080p", "4k"]}
    refs = {"image": ["https://e/sofa.png"], "video": ["https://e/room.mp4"], "audio": ["https://e/voice.mp3"]}
    assert references.refusal(family_id, refs, managed=True, image_url=None, end_image_url=None, camera_motion=None,
                              duration=8) is None
    for resolution in caps["reference_overrides"]["resolutions"]:
        payload = fal_plugin._build_payload(family, prompt="replace the sofa in @Video1 with @Image1", image_url=None, duration=8,
                                            aspect_ratio="16:9", resolution=resolution, negative_prompt=None, audio=True, seed=42,
                                            managed=True)
        body = _upstream(endpoint, {**payload, **references.payload_fields(family_id, refs, managed=True)})
        assert _schema_errors(endpoint, body) == [] and (body["seed"], body["resolution"]) == (42, resolution)
        assert (body["image_urls"], body["video_urls"], body["audio_urls"]) == (refs["image"], refs["video"], refs["audio"])
    too_many = {"image": ["https://e/i"] * 30, "video": ["https://e/v"] * 10, "audio": ["https://e/a"] * 10 + ["https://e/b"]}
    assert references.refusal(family_id, too_many, managed=True, image_url=None, end_image_url=None, camera_motion=None,
                              duration=8)[1] == "too_many_references"
    held = references.refusal("seedance-2.0", {"image": ["https://e/i"]}, managed=True, image_url=None, end_image_url=None,
                              camera_motion=None)
    assert held[1] == "reference_unsupported" and "no price" in held[0] and "FAL_KEY" in held[0]


def test_reference_duration_must_not_round_up_to_a_more_expensive_clip():
    for seconds in (None, 5, 10):
        assert references.control_error("wan-2.6", None, None, "720p", seconds) is None
    assert "[5, 10]" in references.control_error("wan-2.6", None, None, "720p", 8)
