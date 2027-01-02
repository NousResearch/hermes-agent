"""Exercise streamed image-generation requests with real requests.Response readers."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
import requests

from plugins.image_gen import _common, krea, openrouter, xai


def _response(body: bytes, status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response.url = "https://provider.test/response"
    response.raw = BytesIO(body)
    return response


def test_image_post_follows_redirect_without_buffering_its_unused_body():
    # Keep the real Requests session and redirect handling, replacing only the HTTP adapter.
    hop = _response(b"unused response body", 307)
    hop.headers["Location"] = "/result"
    hop.request = requests.Request("POST", "https://provider.test/generate").prepare()
    final = _response(b'{"data": []}')
    with patch.object(requests.adapters.HTTPAdapter, "send", side_effect=[hop, final]) as send:
        result, failure = _common.post_json(
            "https://provider.test/generate", headers={}, payload={"n": 1}, timeout=5, label="image",
        )
    assert failure is None and result == {"data": []}
    redirected = send.call_args.args[0]
    assert redirected.method == "POST" and redirected.url == "https://provider.test/result"
    assert hop.content == b""
    assert hop.raw.closed


@pytest.mark.parametrize("over_limit", [False, True])
def test_xai_inline_only_result(monkeypatch, tmp_path, over_limit):
    """A paid 30 MiB image fills 40 MiB *before* its JSON envelope, and may have no URL."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(xai, "resolve_xai_http_credentials", lambda: {"api_key": "test"})
    monkeypatch.setattr(xai, "_live_models", dict)
    monkeypatch.setattr(xai, "maybe_mark_xai_storage_notice_seen", lambda _: None)
    if over_limit:
        # An oversized declaration must be rejected even if the stream itself is short.
        response = _response(b'{"data":[{"b64_json":"YQ=="}]}')
        response.headers["Content-Length"] = str(1024**3)
    else:
        response = _response(b'{"data":[{"b64_json":"' + b"A" * (40 * 1024**2) + b'"}]}')
    with patch("requests.post", return_value=response) as post:
        result = xai.XAIImageGenProvider().generate(prompt="a lake")
    assert post.call_args.kwargs["stream"] is True
    if over_limit:
        assert result["error_type"] == "invalid_response"
        assert response.raw.closed
    else:
        assert Path(result["image"]).stat().st_size == 30 * 1024**2


@pytest.mark.parametrize("requested,returned", [(1, 1), (6, 6), (12, 10), (12, 11)])
def test_openrouter_budget_tracks_the_submitted_count(monkeypatch, requested, returned):
    # Scale down the envelope and each inline image, preserving the model's n clamp.
    monkeypatch.setattr(_common, "_JSON_BYTES", 128)
    monkeypatch.setattr(_common, "_INLINE_IMAGE_JSON_BYTES", 256)
    provider = next(p for p in openrouter._build_providers() if p.name == "openrouter")
    monkeypatch.setattr(provider, "_credentials", lambda: ("test", "https://provider.test"))
    usage = {"total_tokens": 50}
    response = _response(json.dumps({"data": [{"b64_json": "A" * 236}] * returned, "usage": usage}).encode())
    with patch("requests.post", return_value=response) as post, \
         patch.object(openrouter, "record_token_usage") as record, \
         patch.object(openrouter, "save_b64_image", side_effect=range(1, returned + 1)) as save:
        result = provider.generate(prompt="a lake", model="openai/gpt-image-2", n=requested)

    assert post.call_args.kwargs["stream"] is True
    submitted = post.call_args.kwargs["json"].get("n", 1)
    assert submitted == min(requested, 10)
    if returned > submitted:
        assert result["error_type"] == "invalid_response"
        assert response.raw.closed
        save.assert_not_called()
    else:
        assert result["image"] == "1"
        assert result.get("additional_images", []) == [str(i) for i in range(2, returned + 1)]
        assert result["total_tokens"] == 50
        assert record.call_args.args[0] == usage


@pytest.mark.parametrize(("escaped", "decoded"), [
    (b"\\/", b"\xff\xff\xff"),
    (b"\\u002F", b"\xff\xff\xff"),
    (b"\\u002b", b"\xfb\xef\xbe"),
])
def test_openrouter_escaped_base64_keeps_image_and_usage(monkeypatch, tmp_path, escaped, decoded):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(_common, "_JSON_BYTES", 128)
    monkeypatch.setattr(_common, "_INLINE_IMAGE_JSON_BYTES", 48 * 1024)
    provider = next(p for p in openrouter._build_providers() if p.name == "openrouter")
    monkeypatch.setattr(provider, "_credentials", lambda: ("test", "https://provider.test"))
    usage = {"total_tokens": 50, "note": r"\/", "label": "\u2603"}
    # Odd prefix length splits an escape across the 64 KiB read boundary.
    body = (b' {"data":[{"b64_json":"' + escaped * (48 * 1024)
            + b'"}],"usage":' + json.dumps(usage).encode() + b"}")
    response = _response(body)
    response.headers["Content-Length"] = str(len(body))
    with patch("requests.post", return_value=response), patch.object(openrouter, "record_token_usage") as record:
        result = provider.generate(prompt="a lake", model="openai/gpt-image-2")

    assert result.get("image"), result
    assert Path(result["image"]).read_bytes() == decoded * (12 * 1024)
    assert record.call_args.args[0] == usage


@pytest.mark.parametrize("name", ["openrouter", "nous"])
def test_chat_image_over_budget_is_not_retried(monkeypatch, name):
    provider = next(p for p in openrouter._build_providers() if p.name == name)
    monkeypatch.setattr(provider, "_credentials", lambda: ("test", "https://provider.test"))
    monkeypatch.setenv("OPENROUTER_IMAGE_API_SURFACE", "chat")
    monkeypatch.setattr(_common, "_INLINE_IMAGE_JSON_BYTES", 64)
    monkeypatch.setattr(_common, "_JSON_BYTES", 64)
    response = _response(b'{"choices":[]}' + b" " * 128)
    with patch("requests.post", return_value=response) as post:
        result = provider.generate(prompt="a lake")
    assert post.call_count == 1
    assert post.call_args.kwargs["stream"] is True
    assert result["error_type"] == "invalid_response"
    assert response.raw.closed


@pytest.mark.parametrize("phase", ["submit", "poll", "enhance", "enhance_poll"])
def test_krea_oversize_during_generation_or_optional_enhancement(monkeypatch, phase):
    monkeypatch.setenv("KREA_API_KEY", "test")
    monkeypatch.setattr(krea, "_resolve_managed_krea_gateway", lambda: None)
    monkeypatch.setattr(_common, "_JSON_BYTES", 128)
    oversized = _response(b" " * 129)
    submit = _response(b'{"job_id":"original"}')
    completed = _response(b'{"status":"completed","result":{"url":"https://provider.test/native.png"}}')
    posts = [oversized if phase == "submit" else submit,
             oversized if phase == "enhance" else _response(b'{"job_id":"upscale"}')]
    gets = [oversized if phase == "poll" else completed, oversized]
    with patch("requests.post", side_effect=posts) as post, patch("requests.get", side_effect=gets) as get, \
         patch.object(krea, "save_url_image", return_value="native.png") as save, patch("time.sleep"):
        result = krea.KreaImageGenProvider().generate(prompt="a lake", upscale=True)

    assert post.called and all(call.kwargs["stream"] for call in post.call_args_list + get.call_args_list)
    assert oversized.raw.closed
    if phase in ("submit", "poll"):
        assert result["error_type"] == "invalid_response"
        assert not result.get("fallback_eligible")
        assert get.call_count == (1 if phase == "poll" else 0)
    else:
        assert result["image"] == "native.png"
        assert result["upscaled"] is False
        assert save.call_args.args[0] == "https://provider.test/native.png"


@pytest.mark.parametrize("status,eligible", [(429, True), (503, False)])
def test_krea_oversized_http_error_preserves_fallback_policy(monkeypatch, status, eligible):
    monkeypatch.setenv("KREA_API_KEY", "test")
    monkeypatch.setattr(krea, "_resolve_managed_krea_gateway", lambda: None)
    monkeypatch.setattr(_common, "_JSON_BYTES", 64 * 1024)
    response = _response(b"x" * (64 * 1024 + 1), status)
    with patch("requests.post", return_value=response) as post:
        result = krea.KreaImageGenProvider().generate(prompt="a lake")
    assert post.call_args.kwargs["stream"] is True
    assert response.raw.closed
    assert result["error_type"] == "api_error"
    assert str(status) in result["error"]
    assert result["fallback_eligible"] is eligible
