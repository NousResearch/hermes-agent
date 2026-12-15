"""FAL reference-to-video: route-aware keys, limits and refusals (no reference is ever silently dropped)."""

from __future__ import annotations

import pytest

from agent import video_gen_registry


@pytest.fixture(autouse=True)
def _reset_registry(monkeypatch):
    video_gen_registry._reset_for_tests()
    monkeypatch.setattr("tools.lazy_deps.ensure", lambda *args, **kwargs: None)
    yield
    video_gen_registry._reset_for_tests()


def _stub_route(monkeypatch, *, managed, jobs):
    from plugins.video_gen import fal as fal_plugin
    from tools.managed_tool_gateway import ManagedToolGatewayConfig

    gateway = ManagedToolGatewayConfig(vendor="fal-queue", gateway_origin="https://fal-queue-gateway.example", nous_user_token="nous-token",
                                       managed_mode=True) if managed else None
    monkeypatch.setattr(fal_plugin, "_fal_video_available", lambda: True)
    monkeypatch.setattr(fal_plugin, "_load_fal_client", lambda: object())
    monkeypatch.setattr(fal_plugin, "_resolve_managed_fal_video_gateway", lambda: gateway)
    monkeypatch.setattr(fal_plugin, "_submit_fal_video_request", lambda endpoint, arguments: jobs.append((endpoint, arguments)) or object())
    monkeypatch.setattr("tools.fal_common.wait_fal_queue_result", lambda handle: {"video": {"url": "https://fake/out.mp4"}})


def _full_refs(limits, max_total):
    """Every kind the route takes, filled to its limit, then trimmed to the endpoint's total-file cap."""
    counts = {kind: limits.get(kind, 0) for kind in ("image", "video", "audio")}
    if max_total:
        counts["image"] -= max(0, sum(counts.values()) - max_total)
    return {kind: [f"https://v3.fal.media/files/{kind}{i}" for i in range(n)] for kind, n in counts.items() if n > 0}


@pytest.mark.parametrize("managed", [True, False], ids=["managed", "direct"])
def test_reference_jobs_use_the_reference_endpoint_and_the_routes_field_names(monkeypatch, managed):
    from plugins.video_gen import fal as fal_plugin
    from plugins.video_gen.fal import references

    jobs: list = []
    _stub_route(monkeypatch, managed=managed, jobs=jobs)
    provider = fal_plugin.FALVideoGenProvider()
    rows = {row["id"]: row for row in provider.list_models()}
    covered = 0
    for family_id, spec in references.REFERENCE_SPECS.items():
        limits = spec.managed if managed else spec.direct
        monkeypatch.setenv("FAL_VIDEO_MODEL", family_id)
        caps = provider.capabilities()
        for kind, cap in references.CAPABILITY_KEYS.items():
            assert caps[cap] == rows[family_id][cap] == limits.get(kind, 0), (family_id, kind)
        if not limits:
            continue
        covered += 1
        refs = _full_refs(limits, spec.max_total)
        result = provider.generate("@Image1 walks along a pier", model=family_id, duration=5, resolution="720p",
                                   **{references.TOOL_KEYS[k]: v for k, v in refs.items()})
        assert result["success"] is True and result["modality"] == "reference", (family_id, result)
        endpoint, payload = jobs.pop()
        assert endpoint == spec.endpoint, family_id
        keys = references.TOOL_KEYS if managed else spec.keys
        assert {keys[k]: v for k, v in refs.items()} == {k: payload[k] for k in keys.values() if k in payload}, family_id
        assert not {"image_url", "start_image_url", "end_image_url"} & set(payload), family_id
    assert covered >= (8 if managed else 14)


@pytest.mark.parametrize(("managed", "family_id", "refs", "error_type"), [
    (True, "pixverse-v6", {"reference_image_urls": ["https://e/a.png"]}, "reference_unsupported"),
    (True, "wan-3.0", {"reference_video_urls": ["https://e/v.mp4"]}, "reference_unsupported"),  # gateway rule takes images only
    (True, "seedance-2.0", {"reference_image_urls": ["https://e/a.png"]}, "reference_unsupported"),  # no gateway rule
    (False, "wan-3.0", {"reference_video_urls": [f"https://e/v{i}.mp4" for i in range(6)]}, "too_many_references"),
    (False, "minimax-h3", {"reference_image_urls": [f"https://e/{i}.png" for i in range(9)],
                           "reference_video_urls": [f"https://e/{i}.mp4" for i in range(3)],
                           "reference_audio_urls": ["https://e/a.mp3"]}, "too_many_references"),  # 13 > 12 files
    (False, "grok-imagine-1.5", {"reference_video_urls": ["https://e/v.mp4"]}, "reference_unsupported"),
    (False, "seedance-2.0", {"reference_audio_urls": ["https://e/a.mp3"]}, "audio_reference_without_visual"),
    (False, "happy-horse", {"reference_image_urls": []}, None),  # empty list = no references: plain text-to-video
    (False, "happy-wan", {"reference_image_urls": ["https://e/a.png"], "image_url": "https://e/s.png"}, "conflicting_inputs"),
    (True, "happy-wan", {"reference_video_urls": ["https://v3.fal.media/files/v.mp4"], "duration": 5}, "reference_unsupported"),
    (True, "happy-wan", {"reference_audio_urls": ["https://v3.fal.media/files/a.mp3"]}, "reference_needs_duration"),
    (True, "happy-wan-prime", {"reference_audio_urls": ["https://e.com/a.mp3"], "duration": 5}, "reference_not_owned"),
])
def test_references_the_route_cannot_honour_are_refused_before_submitting(monkeypatch, managed, family_id, refs, error_type):
    from plugins.video_gen import fal as fal_plugin

    jobs: list = []
    _stub_route(monkeypatch, managed=managed, jobs=jobs)
    result = fal_plugin.FALVideoGenProvider().generate("go", model=family_id, **refs)
    if error_type is None:
        assert result["success"] is True and result["modality"] == "text"
        return
    assert result["success"] is False and result["error_type"] == error_type, result
    assert jobs == []


@pytest.mark.parametrize("managed", [True, False], ids=["managed", "direct"])
def test_local_references_are_uploaded_per_kind_and_remote_urls_pass_through(monkeypatch, managed):
    from plugins.video_gen import fal as fal_plugin

    calls: list = []
    monkeypatch.setattr("tools.fal_media_inputs.prepare_media_input",
                        lambda value, *, kind, managed, task_id=None: calls.append((value, kind, managed)) or f"https://cdn/{kind}",
                        raising=False)
    jobs: list = []
    _stub_route(monkeypatch, managed=managed, jobs=jobs)
    refs = {"reference_image_urls": ["/home/u/a.png", "https://e/b.png"]}
    if not managed:
        refs.update(reference_video_urls=["/home/u/v.mp4"], reference_audio_urls=["data:audio/mpeg;base64,AAAA"])
    result = fal_plugin.FALVideoGenProvider().generate("go", model="wan-3.0", **refs)
    assert result["success"] is True, result
    _endpoint, payload = jobs.pop()
    assert payload["reference_image_urls"] == ["https://cdn/image", "https://e/b.png"]
    expected = [("/home/u/a.png", "image", managed)]
    if not managed:
        expected += [("/home/u/v.mp4", "video", False), ("data:audio/mpeg;base64,AAAA", "audio", False)]
        assert payload["reference_video_urls"] == ["https://cdn/video"] and payload["reference_audio_urls"] == ["https://cdn/audio"]
    assert calls == expected


def test_kling_45_preview_end_frame_is_direct_only_until_the_gateway_admits_it(monkeypatch):
    """fal's v4.5-preview i2v takes end_image_url; the managed gateway does not yet (hermes-portal#2733), so the managed
    route neither advertises nor sends it."""
    from plugins.video_gen import fal as fal_plugin

    monkeypatch.setenv("FAL_VIDEO_MODEL", "kling-v4.5-preview")
    for managed in (False, True):
        jobs: list = []
        _stub_route(monkeypatch, managed=managed, jobs=jobs)
        provider = fal_plugin.FALVideoGenProvider()
        assert provider.capabilities()["supports_end_image"] is (not managed)
        result = provider.generate("go", model="kling-v4.5-preview", image_url="https://s.png", end_image_url="https://e.png")
        if managed:
            assert result["error_type"] == "end_image_unsupported" and "managed" in result["error"] and jobs == []
        else:
            assert result["success"] is True
            (endpoint, payload), = jobs
            assert endpoint == "kling/v4.5-preview/image-to-video"
            assert (payload["start_image_url"], payload["end_image_url"]) == ("https://s.png", "https://e.png")
