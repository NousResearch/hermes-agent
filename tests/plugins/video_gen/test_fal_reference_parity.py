"""Managed/direct parity for FAL reference-to-video: the body each route actually delivers to fal must satisfy the
endpoint's live input schema, with no network.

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
FIXTURE["schemas"].update(json.loads(Path(__file__).with_name("fal_muse_video_schemas.json").read_text(encoding="utf-8"))["schemas"])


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
    endpoint = references.endpoint_for(family_id, refs)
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
        body = _upstream(endpoint, payload) if managed else payload
        assert _schema_errors(endpoint, body) == [], (family_id, aspect, resolution, duration, body)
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


def _seedance_26_jobs() -> dict[str, tuple[str, dict, dict]]:
    """label -> (operation, video_generate arguments, fields the endpoint must receive), one per thing the model does."""
    img, img2, clip, clip2, song = (f"https://example.org/{n}" for n in ("a.png", "b.png", "a.mp4", "b.mp4", "a.mp3"))
    media = ("reference_image_urls", "reference_video_urls", "reference_audio_urls")
    swap = {"image_urls": [img], "video_urls": [clip], "task": "editing", "duration": "auto", "aspect_ratio": "auto"}
    jobs = {
        "text": ("text", {"duration": 30, "resolution": "4k", "aspect_ratio": "21:9", "audio": False, "model_options": {
            "codec": "H265", "output_format": "mov", "bitrate_mode": "high", "return_last_frame": True}},
            {"duration": "30", "resolution": "4k", "aspect_ratio": "21:9", "generate_audio": False, "codec": "H265",
             "output_format": "mov", "bitrate_mode": "high", "return_last_frame": True}),
        "text-auto": ("text", {"aspect_ratio": "auto"}, {"aspect_ratio": "auto", "resolution": "720p"}),
        "image": ("image", {"image_url": img, "duration": 4, "audio": True}, {"image_url": img, "duration": "4", "generate_audio": True}),
        "image-auto": ("image", {"image_url": img, "aspect_ratio": "auto"}, {"image_url": img, "aspect_ratio": None}),
        "start-end": ("image", {"image_url": img, "end_image_url": img2, "resolution": "1080p"},
                      {"image_url": img, "end_image_url": img2, "resolution": "1080p", "aspect_ratio": None}),
        "person-swap": ("reference", {"prompt": "Replace the person in @Video1 with the person in @Image1.", media[0]: [img],
                                      media[1]: [clip], "resolution": "4k", "model_options": {"task": "editing", "seed": 7}},
                        {**swap, "seed": 7, "resolution": "4k"}),
        "object-swap": ("reference", {"prompt": "Replace the mug in @Video1 with the cup in @Image1.", media[0]: [img],
                                      media[1]: [clip], "resolution": "2160p", "model_options": {"task": "editing"}},
                        {**swap, "resolution": "4k"}),
        "extension": ("reference", {media[1]: [clip], "duration": 12, "model_options": {"task": "extension"}},
                      {"video_urls": [clip], "task": "extension", "duration": "12", "aspect_ratio": "auto"}),
        "clip-framing": ("reference", {media[1]: [clip], "duration": "8", "seed": 5},
                         {"video_urls": [clip], "duration": "8", "seed": 5, "aspect_ratio": None}),
        "audio-only": ("reference", {media[2]: [song], "aspect_ratio": "9:16"}, {"audio_urls": [song], "aspect_ratio": "9:16"}),
        "mixed": ("reference", {media[0]: [img, img2], media[1]: [clip, clip2], media[2]: [song], "duration": 8, "aspect_ratio": "1:1",
                                "model_options": {"task": "reference", "seed": 42}},
                  {"image_urls": [img, img2], "video_urls": [clip, clip2], "audio_urls": [song], "duration": "8",
                   "aspect_ratio": "1:1", "task": "reference", "seed": 42}),
        "task-auto": ("reference", {media[0]: [img], "model_options": {"task": "auto"}}, {"image_urls": [img], "task": "auto"}),
    }
    return {label: (op, {"prompt": "A paper boat drifts.", **args}, want) for label, (op, args, want) in jobs.items()}


@pytest.fixture
def seedance_26(monkeypatch, request):
    """``video_generate`` with Seedance 2.6 selected on one route; only the queue submit and wait are replaced."""
    from tools import video_generation_tool as tool
    from tools.managed_tool_gateway import ManagedToolGatewayConfig

    gateway = ManagedToolGatewayConfig(vendor="fal-queue", gateway_origin="https://gateway.example", nous_user_token="t",
                                       managed_mode=True) if request.param else None
    sent: list = []
    monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
    monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
    monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: gateway)
    monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda endpoint, arguments: sent.append((endpoint, arguments)) or object())
    monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda handle: {
        "video": {"url": "https://example.org/out.mp4"}, "seed": 7, "last_frame": {"url": "https://example.org/last.png"}})
    monkeypatch.setattr(tool, "_read_configured_video_model", lambda: "seedance-2.6")
    monkeypatch.setattr(tool, "_resolve_active_provider", fal_plugin.FALVideoGenProvider)
    monkeypatch.setenv("FAL_VIDEO_MODEL", "seedance-2.6")
    return tool, sent, bool(request.param)


@pytest.mark.parametrize("seedance_26", [False, True], ids=["direct", "managed"], indirect=True)
def test_seedance_26_every_operation_reaches_its_endpoint_with_the_callers_choices(seedance_26):
    tool, sent, managed = seedance_26
    schema = tool._build_dynamic_video_schema()["parameters"]["properties"]
    for label, (operation, args, want) in _seedance_26_jobs().items():
        assert args.keys() - {"seed"} <= schema.keys(), label  # the agent sees every argument it needs (seed: in model_options)
        assert args.get("model_options", {}).keys() <= schema["model_options"]["properties"].keys(), label
        result = json.loads(tool._handle_video_generate(args))
        assert result.get("success") is True, (label, result)
        endpoint, payload = sent.pop()
        assert endpoint == f"bytedance/seedance-2.6/{operation}-to-video", label
        body = _upstream(endpoint, payload) if managed else payload
        assert _schema_errors(endpoint, body) == [] and {k: body.get(k) for k in want} == want, (label, body)
    assert (result["seed"], result["last_frame_url"]) == (7, "https://example.org/last.png")
    assert "default" not in schema["aspect_ratio"]  # omitted: the start image sets it, or the model decides
    assert schema["resolution"]["enum"] == ["720p", "1080p", "4k"] and "draft" not in schema["model_options"]["properties"]


@pytest.mark.parametrize("seedance_26", [False, True], ids=["direct", "managed"], indirect=True)
def test_seedance_26_refuses_what_it_cannot_honour_before_submitting(seedance_26):
    tool, sent, _managed = seedance_26
    img, clip, song = ["https://example.org/a.png"], ["https://example.org/a.mp4"], ["https://example.org/a.mp3"]
    for args in ({"model_options": {"draft": True}},  # a 2.5-only control
                 {"model_options": {"task": "editing"}},
                 {"model_options": {"seed": 7}},
                 {"reference_image_urls": img, "model_options": {"task": "editing"}},  # no clip to edit
                 {"reference_audio_urls": song, "model_options": {"task": "extension"}},
                 {"reference_video_urls": clip, "duration": 8, "model_options": {"task": "editing"}},
                 {"reference_video_urls": clip, "aspect_ratio": "16:9", "model_options": {"task": "extension"}},
                 {"reference_image_urls": img, "resolution": "480p"},
                 {"reference_image_urls": img, "image_url": img[0]},
                 {"end_image_url": img[0]},
                 {"reference_image_urls": img * 31}, {"reference_video_urls": clip * 11}, {"reference_audio_urls": song * 11},
                 {"model_options": {"codec": "AV1"}},
                 {"video_url": clip[0], "model_options": {"operation": "edit"}}):
        assert json.loads(tool._handle_video_generate({"prompt": "go", **args})).get("error"), args
        assert sent == [], args


@pytest.mark.parametrize("seedance_26", [False, True], ids=["direct", "managed"], indirect=True)
def test_seedance_26_never_turns_a_setting_into_a_different_paid_job(seedance_26, monkeypatch):
    """Through the tool and the provider alike: refused before any upload or submit, never clamped, coerced or dropped."""
    tool, sent, _managed = seedance_26
    uploads: list = []
    for name in ("prepare_media_inputs", "prepare_media_batch"):
        monkeypatch.setattr(f"tools.fal_media_inputs.{name}", lambda items, **_: uploads.append(items) or [str(i) for i in items])
    monkeypatch.setattr(references, "prepare_media_batch", lambda items, **_: uploads.append(items) or [i for i, _kind in items])
    provider = fal_plugin.FALVideoGenProvider()
    img, clip = "https://example.org/a.png", "https://example.org/a.mp4"
    jobs = ({}, {"image_url": img}, {"image_url": img, "end_image_url": img}, {"reference_video_urls": [clip]})
    settings = [{"duration": d} for d in (0, 3, 31, 45, -8, 4.5, "4.5", True, False, "abc", "8s", [8], float("inf"))]
    settings += [{"resolution": r} for r in ("480p", "2k", "abc", 720, False)] + [{"aspect_ratio": a} for a in ("2:1", "abc", 1, False)]
    settings += [{"audio": "loud"}, {"upscale": "maybe"}, {"negative_prompt": "blur"}, {"seed": 4.5}, {"seed": "abc"}, {"seed": True}]
    settings += [{name: blank} for name in ("duration", "seed", "audio", "upscale", "resolution", "aspect_ratio") for blank in ("", "  ")]
    cases = [{**job, **setting} for job in jobs for setting in settings]
    cases += [{**job, "seed": 7} for job in jobs[:3]]  # only the reference endpoint takes a seed
    cases += [{**job, "aspect_ratio": a} for job in jobs[1:3] for a in ("16:9", "9:16", "1:1")]  # a picture sets the framing
    cases += [{**jobs[3], "seed": 7, "model_options": {"seed": 8}}]
    for args in cases:
        assert json.loads(tool._handle_video_generate({"prompt": "go", **args})).get("error"), args
        assert provider.generate("go", model="seedance-2.6", **args)["success"] is False, args
        assert sent == [] and uploads == [], args
    for job in jobs:  # the forms that do state a supported setting still run, unchanged
        for seconds in (4, "4", 30, "30", 8.0, None):
            args = {**job, "resolution": "2160p", **({} if seconds is None else {"duration": seconds})}
            for run in (lambda: json.loads(tool._handle_video_generate({"prompt": "go", **args})),
                        lambda: provider.generate("go", model="seedance-2.6", **args)):
                assert run()["success"] is True, args
                payload = sent.pop()[1]
                assert (payload.get("duration"), payload["resolution"]) == (None if seconds is None else str(int(seconds)), "4k"), args
                assert payload.get("aspect_ratio") == (None if job else "16:9"), args


@pytest.mark.parametrize("seedance_26", [False, True], ids=["direct", "managed"], indirect=True)
def test_a_non_text_resolution_is_an_error_result_before_any_upload(seedance_26, monkeypatch):
    """Every family and visual job, whether or not its reference endpoint lists resolutions."""
    _tool, sent, managed = seedance_26
    uploads: list = []
    monkeypatch.setattr("tools.fal_media_inputs.prepare_media_inputs", lambda items, **_: uploads.append(items) or items)
    monkeypatch.setattr(references, "prepare_media_batch", lambda items, **_: uploads.append(items) or [i for i, _kind in items])
    img, provider = "https://example.org/a.png", fal_plugin.FALVideoGenProvider()
    for model, family in fal_plugin.FAL_FAMILIES.items():
        jobs = [{}] * bool(family["text_endpoint"]) + [{"image_url": img}] * bool(family["image_endpoint"])
        jobs += [{f"reference_{kind}_urls": [f"https://example.org/a.{ext}"]} for kind, ext in (("image", "png"), ("video", "mp4"))
                 if references.limits(model, managed=managed).get(kind)]
        for job in jobs:
            for value in (720, 0, 720.0, False, ["720p"]):
                result = provider.generate("go", model=model, resolution=value, **job)
                strict_or_plain = family.get("strict_controls") or not any(key.startswith("reference") for key in job)
                assert result["error_type"] == ("unsupported_setting" if strict_or_plain else "invalid_reference_control"), (model, job, value)
                assert "resolution" in result["error"] and sent == [] and uploads == [], (model, job, value)


@pytest.mark.parametrize("job", [{}, {"image_url": "https://example.org/a.png", "end_image_url": "https://example.org/b.png"}], ids=["text", "image"])
def test_seedance_2_6_flash_bodies_fit_fals_live_schema_and_keep_the_callers_choices(monkeypatch, job):
    sent: list = []
    monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
    monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
    monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: None)
    monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda endpoint, arguments: sent.append((endpoint, arguments)) or object())
    monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda handle: {"video": {"url": "https://example.org/out.mp4"}})
    provider = fal_plugin.FALVideoGenProvider()
    for resolution, seconds, audio in itertools.product(("720p", "1080p"), (4, 30), (True, False)):
        assert provider.generate("go", model="seedance-2.6-flash", resolution=resolution, duration=seconds, audio=audio, **job)["success"] is True
        endpoint, body = sent.pop()
        assert endpoint == f"bytedance/seedance-2.6/flash/{'image' if job else 'text'}-to-video"
        assert _schema_errors(endpoint, body) == [] and (int(body["duration"]), body["generate_audio"]) == (seconds, audio)
        assert body.items() >= job.items()
    assert provider.generate("go", model="seedance-2.6-flash", resolution="4k")["success"] is False  # a 2.6-only tier
