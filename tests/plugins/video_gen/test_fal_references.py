"""FAL reference-to-video: route-aware keys, limits, rollout switches and refusals (nothing is ever silently dropped)."""

from __future__ import annotations

import base64
import io
import wave

import pytest

from agent import video_gen_registry


@pytest.fixture(autouse=True)
def _reset_registry(monkeypatch):
    video_gen_registry._reset_for_tests()
    monkeypatch.setattr("tools.lazy_deps.ensure", lambda *args, **kwargs: None)
    yield
    video_gen_registry._reset_for_tests()


def _stub_route(monkeypatch, *, managed, jobs, uploads=None):
    """Fake only the network edges: the queue submit/wait and the upload PUTs. Reading and validating inputs is real."""
    from plugins.video_gen import fal as fal_plugin
    from tools.managed_tool_gateway import ManagedToolGatewayConfig

    gateway = ManagedToolGatewayConfig(vendor="fal-queue", gateway_origin="https://fal-queue-gateway.example", nous_user_token="nous-token",
                                       managed_mode=True) if managed else None
    monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
    monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
    monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: gateway)
    monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda endpoint, arguments: jobs.append((endpoint, arguments)) or object())
    monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda handle: {"video": {"url": "https://fake/out.mp4"}})
    log = uploads if uploads is not None else []

    def upload(data, mime, kind, token=None):
        log.append((kind, mime))
        return f"https://v3.fal.media/files/{kind}{len(log) - 1}"
    monkeypatch.setattr("tools.fal_media_inputs._managed_token", lambda: "nous-token")
    monkeypatch.setattr("tools.fal_media_inputs._upload_managed", upload)
    monkeypatch.setattr("tools.fal_media_inputs._upload_direct", upload)


def _wav(seconds: float, *, rate: int = 44100, width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(b"\0" * int(rate * seconds) * width)
    return buf.getvalue()


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def _full_refs(limits, max_total):
    """Every kind the route takes, filled to its limit and trimmed to the endpoint's file cap; audio as real 2 s PCM WAVs."""
    counts = {kind: limits.get(kind, 0) for kind in ("image", "video", "audio")}
    if max_total:
        counts["image"] -= max(0, sum(counts.values()) - max_total)
    clip = _data_url(_wav(2.0), "audio/wav")
    return {kind: [clip if kind == "audio" else f"https://example.com/{kind}{i}" for i in range(n)] for kind, n in counts.items() if n > 0}


@pytest.mark.parametrize("rollout", [False, True], ids=["switches-off", "switches-on"])
@pytest.mark.parametrize("managed", [True, False], ids=["managed", "direct"])
def test_reference_jobs_use_the_reference_endpoint_and_the_routes_field_names(monkeypatch, managed, rollout):
    from plugins.video_gen import fal as fal_plugin
    from plugins.video_gen.fal import references

    monkeypatch.setattr(references, "MANAGED_ROLLOUT", dict.fromkeys(references.MANAGED_ROLLOUT, rollout))
    jobs: list = []
    _stub_route(monkeypatch, managed=managed, jobs=jobs)
    provider = fal_plugin.FALVideoGenProvider()
    rows = {row["id"]: row for row in provider.list_models()}
    covered = 0
    # Specs for families another catalog PR adds are exercised once that row exists here.
    for family_id, spec in ((f, s) for f, s in references.REFERENCE_SPECS.items() if f in fal_plugin.FAL_FAMILIES):
        limits = references.limits(family_id, managed=managed)
        monkeypatch.setenv("FAL_VIDEO_MODEL", family_id)
        caps = provider.capabilities()
        for kind, cap in references.CAPABILITY_KEYS.items():
            assert caps[cap] == rows[family_id][cap] == limits.get(kind, 0), (family_id, kind)
        assert "video" not in limits or not managed, family_id  # the gateway cannot bound billed reference-video seconds
        if not limits:
            continue
        covered += 1
        refs = _full_refs(limits, spec.max_total)
        options = {"frame_indices": list(range(len(refs["image"])))} if family_id == "flux-3" else None
        result = provider.generate("@Image1 walks along a pier", model=family_id, duration=5, resolution="720p", model_options=options,
                                   **{references.TOOL_KEYS[k]: v for k, v in refs.items()})
        assert result["success"] is True and result["modality"] == "reference", (family_id, result)
        endpoint, payload = jobs.pop()
        assert endpoint == spec.endpoint, family_id
        if family_id == "flux-3":
            assert payload["keyframes"] == [{"frame_index": i, "image_url": url} for i, url in enumerate(refs["image"])]
            continue
        keys = references.TOOL_KEYS if managed else spec.keys
        assert {keys[k]: len(v) for k, v in refs.items()} == {k: len(payload[k]) for k in keys.values() if k in payload}, family_id
        assert not {"image_url", "start_image_url", "end_image_url"} & set(payload), family_id
    assert covered >= (8 if managed else 14)


@pytest.mark.parametrize(("managed", "family_id", "args", "error_type"), [
    (True, "pixverse-v6", {"reference_image_urls": ["https://e/a.png"]}, "reference_unsupported"),
    (True, "wan-3.0", {"reference_video_urls": ["https://e/v.mp4"]}, "reference_unsupported"),  # gateway rule takes images only
    (True, "seedance-2.0", {"reference_image_urls": ["https://e/a.png"]}, "reference_unsupported"),  # no gateway rule
    (True, "happy-wan", {"reference_video_urls": ["https://e/v.mp4"], "duration": 5}, "reference_unsupported"),
    (True, "happy-wan", {"reference_audio_urls": ["https://e/a.wav"], "duration": 5}, "reference_not_owned"),  # uploads only
    (True, "grok-imagine-1.5", {"reference_image_urls": ["https://e/a.png"]}, "reference_pending_rollout"),  # no price row
    (False, "wan-3.0", {"reference_video_urls": [f"https://e/v{i}.mp4" for i in range(6)]}, "too_many_references"),
    (False, "minimax-h3", {"reference_image_urls": [f"https://e/{i}.png" for i in range(9)],
                           "reference_video_urls": [f"https://e/{i}.mp4" for i in range(3)],
                           "reference_audio_urls": ["https://e/a.mp3"]}, "too_many_references"),  # 13 > 12 files
    (False, "grok-imagine-1.5", {"reference_video_urls": ["https://e/v.mp4"]}, "reference_unsupported"),
    (False, "seedance-2.0", {"reference_audio_urls": ["https://e/a.mp3"]}, "audio_reference_without_visual"),
    (False, "happy-wan", {"reference_image_urls": ["https://e/a.png"], "image_url": "https://e/s.png"}, "conflicting_inputs"),
    # Blank or malformed entries are refused, never dropped into a billed text-to-video job.
    (False, "happy-horse", {"reference_image_urls": ["  "]}, "invalid_media_argument"),
    (False, "happy-horse", {"reference_image_urls": ["https://e/a.png", None]}, "invalid_media_argument"),
    (False, "happy-horse", {"reference_image_urls": 7}, "invalid_media_argument"),
    (False, "ltx-2.5", {"image_url": "https://e/s.png", "end_image_url": ""}, "invalid_media_argument"),
    (False, "ltx-2.5", {"camera_motion": ["dolly_in"]}, "invalid_media_argument"),
    (False, "happy-horse", {"reference_image_urls": []}, None),  # an empty list is an omitted list
])
def test_inputs_the_route_cannot_honour_are_refused_before_submitting(monkeypatch, managed, family_id, args, error_type):
    from plugins.video_gen import fal as fal_plugin

    jobs, uploads = [], []
    _stub_route(monkeypatch, managed=managed, jobs=jobs, uploads=uploads)
    result = fal_plugin.FALVideoGenProvider().generate("go", model=family_id, **args)
    if error_type is None:
        assert result["success"] is True and result["modality"] == "text"
        return
    assert result["success"] is False and result["error_type"] == error_type, result
    assert jobs == [] and uploads == []


def test_every_kind_is_read_and_checked_before_any_upload(monkeypatch, tmp_path):
    """A bad clip in one list must not leave the job's good images public on fal's CDN."""
    from PIL import Image
    from plugins.video_gen import fal as fal_plugin

    still = tmp_path / "a.png"
    Image.new("RGB", (8, 8), "red").save(still)
    fake_video = tmp_path / "v.mp4"
    fake_video.write_bytes(b"not a video at all")
    jobs, uploads = [], []
    _stub_route(monkeypatch, managed=False, jobs=jobs, uploads=uploads)
    result = fal_plugin.FALVideoGenProvider().generate("go", model="wan-3.0", reference_image_urls=[str(still)],
                                                       reference_video_urls=[str(fake_video)])
    assert result["error_type"] == "invalid_reference_input" and "video" in result["error"]
    assert uploads == [] and jobs == []


@pytest.mark.parametrize(("clip", "error"), [
    ("HtTpS://e.com/a.wav", "must be local"),
    (_data_url(_wav(3)[:-2], "audio/wav"), "incomplete"),
    (_data_url(_wav(3)[:36] + _wav(3)[12:], "audio/wav"), "fmt"),
    (_data_url(_wav(3)[:12] + b"data\0\0\0\0" + _wav(3)[12:], "audio/wav"), "incomplete"),
    (_data_url(b"ID3\x04\0\0\0\0\0\0" + b"\xff\xfb" * 4000, "audio/mpeg"), "ffmpeg -i in.mp3"),  # MP3: actionable conversion hint
    (_data_url(_wav(2.0, width=3), "audio/wav"), "16-bit PCM"),
    (_data_url(_wav(2.0, rate=11025), "audio/wav"), "16-bit PCM"),
    (_data_url(_wav(2.0)[:28] + (1).to_bytes(4, "little") + _wav(2.0)[32:], "audio/wav"), "16-bit PCM"),  # byte rate the gateway refuses
    (_data_url(_wav(1.0), "audio/wav"), "each clip must be 2-45 s"),
])
def test_managed_reference_audio_must_be_owned_pcm_wav_with_a_duration(monkeypatch, clip, error):
    from plugins.video_gen import fal as fal_plugin
    from plugins.video_gen.fal import references

    jobs, uploads = [], []
    _stub_route(monkeypatch, managed=True, jobs=jobs, uploads=uploads)
    provider = fal_plugin.FALVideoGenProvider()
    bad = provider.generate("go", model="happy-wan", duration=5, reference_audio_urls=[clip],
                            reference_image_urls=["data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="])
    assert error in bad["error"] and jobs == [] and uploads == []
    assert provider.generate("go", model="happy-wan", reference_audio_urls=[_data_url(_wav(2.0), "audio/wav")])["error_type"] == \
        "reference_needs_duration"
    assert provider.generate("go", model="happy-wan", duration=5, reference_audio_urls=["https://e.com/a.wav"])["error_type"] == \
        "reference_not_owned"
    two_long = [_data_url(_wav(30.0, rate=16000), "audio/wav")] * 2
    assert "at most 45 s" in provider.generate("go", model="happy-wan", duration=5, reference_audio_urls=two_long)["error"]
    good = provider.generate("go", model="happy-wan-prime", duration=5, reference_audio_urls=[_data_url(_wav(2.0), "audio/wav")])
    assert good["success"] is True and jobs[-1][1]["reference_audio_urls"] == ["https://v3.fal.media/files/audio0"]
    assert uploads == [("audio", "audio/wav")]


def test_managed_route_offers_what_the_production_gateway_admits(monkeypatch):
    """Shipped switch states: HappyWan reference audio and the Kling 4.5 end frame are live on the managed gateway;
    Grok 1.5 references stay held (no price row) and reference video is never offered there."""
    from plugins.video_gen import fal as fal_plugin

    _stub_route(monkeypatch, managed=True, jobs=[])
    rows = {row["id"]: row for row in fal_plugin.FALVideoGenProvider().list_models()}
    for family_id in ("happy-wan", "happy-wan-prime"):
        assert (rows[family_id]["max_reference_audios"], rows[family_id]["max_reference_videos"]) == (10, 0)
        assert "unsupported_reasons" not in rows[family_id], family_id
    assert rows["kling-v4.5-preview"]["supports_end_image"] is True and "unsupported_reasons" not in rows["kling-v4.5-preview"]
    grok = rows["grok-imagine-1.5"]
    assert grok["max_reference_images"] == 0 and "reference_image_urls" in grok["unsupported_reasons"]
    assert not any(row["max_reference_videos"] for row in rows.values())


@pytest.mark.parametrize(("family_id", "switch"), [("kling-v4.5-preview", "kling_45_end_frame"), ("happy-wan", None),
                                                   ("happy-wan-prime", None)])
def test_end_frames_reach_the_endpoint_and_managed_follows_its_rollout_switch(monkeypatch, family_id, switch):
    from plugins.video_gen import fal as fal_plugin
    from plugins.video_gen.fal import references

    monkeypatch.setenv("FAL_VIDEO_MODEL", family_id)
    endpoint = fal_plugin.FAL_FAMILIES[family_id]["image_endpoint"]
    for managed, enabled in ((False, False), (True, False), (True, True)):
        if switch:
            monkeypatch.setitem(references.MANAGED_ROLLOUT, switch, enabled)
        jobs: list = []
        _stub_route(monkeypatch, managed=managed, jobs=jobs)
        provider = fal_plugin.FALVideoGenProvider()
        held = bool(switch) and managed and not enabled
        caps = provider.capabilities()
        assert caps["supports_end_image"] is not held and ("end_image_url" in caps.get("unsupported_reasons", {})) is held
        result = provider.generate("go", model=family_id, duration=5, image_url="https://s.png", end_image_url="https://e.png")
        if held:
            assert result["error_type"] == "end_image_pending_rollout" and "FAL_KEY" in result["error"] and jobs == []
            continue
        assert result["success"] is True, result
        (target, payload), = jobs
        assert target == endpoint and (payload["start_image_url"], payload["end_image_url"]) == ("https://s.png", "https://e.png")
        if family_id == "kling-v4.5-preview":
            assert payload["duration"] == 5
