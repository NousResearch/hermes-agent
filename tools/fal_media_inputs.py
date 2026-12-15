"""Media inputs for FAL jobs: uploaded to fal's CDN on the managed route, inlined or uploaded on direct FAL.

FAL models only fetch URLs, so a local file (or a ``data:`` URL) has to become something FAL can
read. :func:`prepare_media_input` / :func:`prepare_media_inputs` serve every FAL caller
(``image_generate``, the FAL video provider, and any video or audio input):

- **Managed (Nous tool gateway).** The gateway answers HTTP 413 above ~4.5 MB of request body,
  and it accepts a ``video_url``/``audio_url`` only when it is the caller's own upload. Its
  ``POST /api/uploads/fal`` route hands back a presigned fal CDN upload: the client PUTs the bytes
  straight to fal (never through the gateway) and sends the returned ``file_url`` as the model
  input. Above fal's multipart threshold the answer carries part URLs and a completion URL.
  Uploads are paid-access only and expire on fal after 24 hours. When the gateway refuses an
  IMAGE upload as not covered by free credits, the images go inline as ``data:`` URLs instead,
  as they always did; video and audio have no such fallback.
- **Direct (``FAL_KEY``).** Images become ``data:`` URLs fitted to the inline budget, exactly as
  before. Video and audio are uploaded to fal storage with the user's own key.

Every local read goes through the guarded resolver (:mod:`tools.image_source`: credential-file
guard, sandbox confinement, magic-byte sniff that must match ``kind``). Remote ``http(s)`` URLs
pass through untouched on both routes.
"""

from __future__ import annotations

import base64
import io
import logging
import mimetypes
from typing import Any, Optional

import httpx

from tools.context import run_async
from tools.fal_common import direct_fal_client, import_fal_client
from tools.image_source import (
    ImageResolutionError, ResolveContext, ResolvedImage, detect_video_mime_from_bytes, resolve_image_source,
    resolve_local_source_to_data_url,
)
from tools.managed_tool_gateway import build_vendor_gateway_url, resolve_managed_tool_gateway
from utils.url_safety import create_ssrf_safe_client

logger = logging.getLogger(__name__)

MEDIA_KINDS = ("image", "video", "audio")

# The upload route lives on the shared tool-gateway host (``tool-gateway.<domain>``), the same
# origin the retired managed-vendor routes used; ``TOOL_GATEWAY_URL``/``_DOMAIN``/``_SCHEME`` apply.
_UPLOAD_GATEWAY_VENDOR = "tool"
_UPLOAD_PATH = "/api/uploads/fal"
# The gateway's paid-only refusal. Images can still travel inline on the free tier.
_FREE_TIER_CODE = "FREE_CREDITS_TOOL_NOT_COVERED"
# Local video/audio reads use the resolver's host ceiling (the gateway allows 500 MiB video, 100 MiB audio).
_MAX_LOCAL_MEDIA_BYTES = 250 * 1024 * 1024
# The gateway's default per-file caps (hermes-portal FAL_CDN_UPLOAD_MAX_*_BYTES), checked before any upload so
# a list never half-uploads; an image over its cap is downscaled instead (it used to be inlined and shrunk).
_MANAGED_UPLOAD_CAPS = {"image": 50 * 1024 * 1024, "video": _MAX_LOCAL_MEDIA_BYTES, "audio": 100 * 1024 * 1024}

_ROUTE_TIMEOUT_SECONDS = 30.0
# A PUT carries up to hundreds of MB on an ordinary uplink, so only its write phase is long.
_PUT_CONNECT_TIMEOUT_SECONDS = 15.0
_PUT_READ_TIMEOUT_SECONDS = 60.0
_PUT_WRITE_TIMEOUT_SECONDS = 300.0


class UploadRefused(ValueError):
    """The gateway refused the upload; ``code`` is its error code when it sent one."""

    def __init__(self, message: str, code: Optional[str] = None):
        super().__init__(message)
        self.code = code


def _is_remote_url(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def _refusal(response: Any) -> UploadRefused:
    """The gateway's own ``error.message`` (it carries deliberate guidance: paid plan, size and
    daily caps), else the bare status."""
    try:
        error = response.json().get("error") or {}
        message, code = error.get("message"), error.get("code")
    except (ValueError, AttributeError):
        message = code = None
    code = code if isinstance(code, str) else None
    if isinstance(message, str) and message.strip():
        return UploadRefused(f"{message.strip()} ({code}, HTTP {response.status_code})" if code else message.strip(), code)
    return UploadRefused(f"the gateway refused the upload (HTTP {response.status_code})", code)


def _file_name(mime: str, kind: str) -> str:
    """A neutral name for fal's PUBLIC URL (``video.mp4``): the local file name never leaves the machine."""
    return f"{kind}{_EXTENSIONS.get(mime) or mimetypes.guess_extension(mime) or ''}"


# Sniffed types whose extension mimetypes does not know on every Python build.
_EXTENSIONS = {"audio/wav": ".wav", "audio/mpeg": ".mp3", "audio/aac": ".aac", "audio/flac": ".flac", "audio/ogg": ".ogg",
               "audio/mp4": ".m4a", "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
               "video/x-matroska": ".mkv", "video/x-msvideo": ".avi", "image/jpeg": ".jpg"}


def _put_bytes(client: Any, url: str, body: bytes, mime: str) -> Any:
    response = client.put(url, content=body, headers={"Content-Type": mime})
    if response.status_code not in (200, 201, 204):
        raise ValueError(f"fal storage refused the upload (HTTP {response.status_code})")
    return response


def _complete_multipart(client: Any, data: bytes, mime: str, multipart: dict[str, Any]) -> None:
    """PUT each part (``part_size_bytes`` each, the last shorter), then POST the etags to complete."""
    part_size, part_urls, complete_url = (multipart.get(k) for k in ("part_size_bytes", "part_urls", "complete_url"))
    if not (isinstance(part_size, int) and part_size > 0 and isinstance(part_urls, list)
            and all(isinstance(u, str) and u for u in part_urls) and isinstance(complete_url, str) and complete_url):
        raise ValueError("the gateway's multipart upload answer was malformed")
    if len(part_urls) != -(-len(data) // part_size):  # every byte needs exactly one part URL
        raise ValueError(f"the gateway's multipart upload answer has {len(part_urls)} part URLs for "
                         f"{-(-len(data) // part_size)} parts")
    parts = []
    for number, part_url in enumerate(part_urls, start=1):
        response = _put_bytes(client, part_url, data[(number - 1) * part_size: number * part_size], mime)
        etag = response.headers.get("etag")
        if not etag:
            raise ValueError(f"fal storage returned no etag for upload part {number}")
        parts.append({"partNumber": number, "etag": etag})
    done = client.post(complete_url, json={"parts": parts})
    if done.status_code not in (200, 201, 204):
        raise ValueError(f"fal storage refused to complete the multipart upload (HTTP {done.status_code})")


def upload_to_managed_fal_cdn(data: bytes, mime: str, file_name: str, *, token: str) -> str:
    """Upload ``data`` through the managed gateway's fal CDN route; return its ``file_url``.

    Raises ``ValueError`` (``UploadRefused`` for a gateway refusal) with a caller-readable reason
    when the gateway or fal refuses, or when either cannot be reached (the reason names the step,
    never a presigned URL).
    """
    route = build_vendor_gateway_url(_UPLOAD_GATEWAY_VENDOR).rstrip("/") + _UPLOAD_PATH
    try:
        # The route URL is built from the operator's own gateway config (a local gateway may be on
        # loopback), so it uses a plain client; the upload URLs are what the gateway RETURNED, so
        # those go through the SSRF-guarded one.
        with httpx.Client(timeout=_ROUTE_TIMEOUT_SECONDS) as client:
            answer = client.post(route, headers={"Authorization": f"Bearer {token}"},
                                 json={"file_name": file_name, "content_type": mime, "size_bytes": len(data)})
    except httpx.HTTPError as exc:
        raise ValueError(f"the Nous tool gateway could not be reached ({type(exc).__name__})") from exc
    upload_url, file_url, multipart = _parse_upload_answer(answer)
    timeout = httpx.Timeout(_PUT_CONNECT_TIMEOUT_SECONDS, read=_PUT_READ_TIMEOUT_SECONDS, write=_PUT_WRITE_TIMEOUT_SECONDS)
    try:
        with create_ssrf_safe_client(timeout=timeout) as client:
            if multipart is not None:
                _complete_multipart(client, data, mime, multipart)
            else:
                _put_bytes(client, upload_url, data, mime)
    except httpx.HTTPError as exc:
        raise ValueError(f"fal storage could not be reached ({type(exc).__name__})") from exc
    return file_url


def _parse_upload_answer(answer: Any) -> tuple[str, str, Optional[dict[str, Any]]]:
    """``(upload_url, file_url, multipart or None)`` from the route's answer; ``ValueError`` on a refusal or a bad shape."""
    if answer.status_code != 200:
        raise _refusal(answer)
    try:
        payload = answer.json()
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        raise ValueError("the gateway's upload answer was malformed")
    upload_url, file_url, multipart = payload.get("upload_url"), payload.get("file_url"), payload.get("multipart")
    if not (isinstance(upload_url, str) and upload_url and isinstance(file_url, str) and file_url.startswith("https://")
            and (multipart is None or isinstance(multipart, dict))):
        raise ValueError("the gateway's upload answer was malformed")
    return upload_url, file_url, multipart


def _read_source(source: str, kind: str, task_id: Optional[str]) -> ResolvedImage:
    """Guarded read of a local path or ``data:`` URL whose CONTENT must be ``kind``.

    Images and audio are sniffed by magic bytes in the resolver; a video's extension proves
    nothing there, so its bytes are sniffed here too and the sniffed type is what gets declared.
    """
    try:
        # Every kind takes the resolver's 250 MiB host allowance, data: URLs included: under a sandbox,
        # confinement hands large host media-cache images over as data: URLs, which used to be shrunk inline.
        resolved = run_async(resolve_image_source(source, ResolveContext(task_id=task_id), permitted=(kind,),
                                                  max_host_bytes=_MAX_LOCAL_MEDIA_BYTES))
    except ImageResolutionError as exc:
        raise ValueError(f"Could not read source {kind}: {exc}") from exc
    if kind == "video":
        sniffed = detect_video_mime_from_bytes(resolved.data)
        if sniffed is None:
            raise ValueError("Could not read source video: its content is not a recognized video "
                             "(mp4, mov, webm, mkv or avi expected)")
        resolved = ResolvedImage(data=resolved.data, mime=sniffed, origin=resolved.origin)
    cap = _MANAGED_UPLOAD_CAPS[kind]
    if kind != "image" and len(resolved.data) > cap:
        raise ValueError(f"Could not read source {kind}: {len(resolved.data)} bytes is over the {cap}-byte upload limit")
    return resolved


def _managed_token() -> str:
    token = getattr(resolve_managed_tool_gateway("fal-queue"), "nous_user_token", None)
    if not token:
        raise ValueError("the Nous tool gateway is not available (sign in to Nous Portal, or set FAL_KEY)")
    return token


def _fit_managed_image(resolved: ResolvedImage) -> ResolvedImage:
    """An image over the gateway's per-file cap is re-encoded smaller instead of being refused with
    a 413 (before uploads such images were inlined and downscaled; keep them working)."""
    cap = _MANAGED_UPLOAD_CAPS["image"]
    if len(resolved.data) <= cap:
        return resolved
    header, _, payload = _shrink_data_url(_data_url(resolved), cap * 4 // 3 - 64).partition(",")
    data = base64.b64decode(payload)
    if len(data) > cap:
        raise ValueError(f"Could not read source image: it is over the {cap}-byte upload limit even after downscaling")
    return ResolvedImage(data=data, mime=header[len("data:"):].split(";", 1)[0], origin=resolved.origin)


def _upload_managed(resolved: ResolvedImage, kind: str, token: str) -> str:
    try:
        file_url = upload_to_managed_fal_cdn(resolved.data, resolved.mime, _file_name(resolved.mime, kind), token=token)
    except UploadRefused as exc:
        raise UploadRefused(f"Could not upload source {kind} through the Nous tool gateway: {exc}", exc.code) from exc
    except ValueError as exc:
        raise ValueError(f"Could not upload source {kind} through the Nous tool gateway: {exc}") from exc
    logger.debug("Uploaded a %s (%d bytes, %s) to fal CDN through the Nous tool gateway", kind, len(resolved.data), resolved.mime)
    return file_url


def _upload_direct(resolved: ResolvedImage, kind: str) -> str:
    """Direct FAL: a video/audio file goes to fal storage with the user's own FAL_KEY."""
    try:
        url = direct_fal_client(import_fal_client()).upload(resolved.data, resolved.mime, file_name=_file_name(resolved.mime, kind))
    except Exception as exc:  # fal_client raises its own HTTP/transport errors; never echo the request
        raise ValueError(f"Could not upload source {kind} to fal storage ({type(exc).__name__})") from exc
    if not (isinstance(url, str) and url.startswith("https://")):
        raise ValueError(f"fal storage returned no URL for source {kind}")
    return url


# The managed FAL gateway answers HTTP 413 above ~4.5 MB of request body (probed: 4.0 MB of base64
# passes, 4.5 MB fails), so inlined sources share this budget and are downscaled to fit it.
_FAL_INLINE_BUDGET = 3_500_000
# How far the FAL inline path may shrink each image (long edge) to make a whole list fit the budget.
_FAL_MIN_INLINE_SIDE = 32


def _inline_local_sources(sources: list, task_id: Optional[str] = None) -> list:
    """Local paths become ``data:`` URLs through the guarded resolver (credential-read guard,
    image sniff) on every terminal backend; URLs and ``data:`` URLs pass through untouched."""
    try:
        return [run_async(resolve_local_source_to_data_url(s, task_id)) for s in sources]
    except ImageResolutionError as exc:
        raise ValueError(f"Could not read source image: {exc}") from exc


def _fit_inline_budget(urls: list, budget: int, *, min_side: int = 256) -> list:
    """Downscale the ``data:`` URLs in ``urls`` toward ``budget`` characters in total (best effort:
    no image is shrunk below ``min_side`` on its long edge)."""
    inline = [u for u in urls if u.startswith("data:")]
    if sum(map(len, inline)) <= budget:
        return urls
    share = budget // len(inline)
    return [_shrink_data_url(u, share, min_side=min_side) if u.startswith("data:") and len(u) > share else u for u in urls]


def _inline_fal_sources(sources: list, task_id: Optional[str] = None) -> list:
    """FAL only fetches URLs: inline local paths and ``data:`` URLs as validated images, fitted to
    the managed gateway's body budget. Raises ``ValueError`` when the list cannot fit at all."""
    resolved = {i: _read_source(s, "image", task_id) for i, s in enumerate(sources) if not _is_remote_url(s)}
    return _inline_resolved(sources, resolved)


def _inline_resolved(sources: list, resolved: dict) -> list:
    """Enforce the AGGREGATE budget: the 256px floor alone let 16 small alpha images total ~5.6M."""
    fitted = _fit_inline_budget([_data_url(resolved[i]) if i in resolved else s for i, s in enumerate(sources)],
                                _FAL_INLINE_BUDGET)
    if _inline_chars(fitted) > _FAL_INLINE_BUDGET:
        fitted = _fit_inline_budget(fitted, _FAL_INLINE_BUDGET, min_side=_FAL_MIN_INLINE_SIDE)
    if (total := _inline_chars(fitted)) > _FAL_INLINE_BUDGET:
        raise ValueError(f"The source images are too large to send inline together ({total} characters, limit "
                         f"{_FAL_INLINE_BUDGET}); pass fewer images or public https URLs.")
    return fitted


def _inline_chars(urls: list) -> int:
    return sum(len(u) for u in urls if u.startswith("data:"))


def _data_url(resolved: ResolvedImage) -> str:
    return f"data:{resolved.mime or 'application/octet-stream'};base64,{base64.b64encode(resolved.data).decode('ascii')}"


def _shrink_data_url(url: str, budget: int, *, min_side: int = 256) -> str:
    """Re-encode a ``data:`` image (JPEG unless it has alpha), shrinking the long edge until it fits
    or reaches ``min_side``."""
    from PIL import Image, ImageOps  # health: allow PLC0415 -- Pillow only loads when a source must be downscaled, not at tool registration
    try:
        img = Image.open(io.BytesIO(base64.b64decode(url.partition(",")[2])))
        img.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        return url  # not a raster Pillow reads (e.g. SVG): send as-is and let FAL report it
    img = ImageOps.exif_transpose(img)  # re-encoding drops EXIF, so bake the orientation into the pixels
    has_alpha = "A" in img.getbands() or "transparency" in img.info  # palette PNGs carry alpha in info
    fmt, mime = ("PNG", "image/png") if has_alpha else ("JPEG", "image/jpeg")
    img = img.convert("RGBA") if has_alpha else img.convert("RGB")
    side = max(img.size)
    while True:
        frame = img.copy()
        frame.thumbnail((side, side))
        buf = io.BytesIO()
        frame.save(buf, fmt, quality=90)
        out = f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
        if len(out) <= budget or side <= min_side:
            logger.info("Downscaled FAL source image to %s (%d bytes inline)", frame.size, len(out))
            return out
        side = max(min_side, int(side * 0.75))


def _check_kind(kind: str) -> None:
    if kind not in MEDIA_KINDS:
        raise ValueError(f"media kind must be one of {', '.join(MEDIA_KINDS)}, not {kind!r}")


def prepare_media_input(value: str, *, kind: str, managed: bool, task_id: Optional[str] = None) -> str:
    """Turn one media input into a URL FAL can fetch.

    ``kind`` is ``"image"``, ``"video"`` or ``"audio"``; a local file or ``data:`` URL must sniff as
    that kind. ``managed`` selects the Nous gateway route (upload to fal's CDN through
    ``/api/uploads/fal``) versus direct FAL (images inline, video/audio uploaded with ``FAL_KEY``).
    Remote ``http(s)`` URLs are returned unchanged. Raises ``ValueError`` with a model-safe reason.
    """
    return prepare_media_inputs([value], kind=kind, managed=managed, task_id=task_id)[0]


def prepare_media_inputs(values: list[str], *, kind: str, managed: bool, task_id: Optional[str] = None) -> list[str]:
    """:func:`prepare_media_input` over a list, keeping order. Inlined images share one body budget.

    Every local/``data:`` input is read and validated before anything is uploaded, so an invalid
    list never leaves some of its files public on fal's CDN.
    """
    _check_kind(kind)
    sources = [(v or "").strip() if isinstance(v, str) else "" for v in values]
    if not all(sources):
        raise ValueError(f"source {kind} is empty")
    resolved = {i: _read_source(s, kind, task_id) for i, s in enumerate(sources) if not _is_remote_url(s)}
    if not resolved:
        return sources
    if not managed:
        if kind == "image":
            return _inline_resolved(sources, resolved)
        return [_upload_direct(resolved[i], kind) if i in resolved else s for i, s in enumerate(sources)]
    uploads = {i: _fit_managed_image(r) for i, r in resolved.items()} if kind == "image" else resolved
    token = _managed_token()
    try:
        return [_upload_managed(uploads[i], kind, token) if i in uploads else s for i, s in enumerate(sources)]
    except UploadRefused as exc:
        if kind != "image" or exc.code != _FREE_TIER_CODE:
            raise
        logger.info("Managed media uploads are paid-only; inlining %d source image(s) instead", len(resolved))
        return _inline_resolved(sources, resolved)
