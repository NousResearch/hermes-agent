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
import tempfile
from dataclasses import dataclass
from typing import IO, Any, Optional

import httpx

from tools.context import run_async
from tools.fal_common import direct_fal_client, import_fal_client
from tools.image_source import (
    ImageResolutionError, ResolveContext, ResolvedImage, detect_video_mime_from_bytes, resolve_image_source,
    resolve_local_source_to_data_url,
)
from tools.managed_tool_gateway import build_vendor_gateway_url, resolve_managed_tool_gateway
from utils.url_safety import create_ssrf_safe_client, http_url_syntax_error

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
# The gateway's default per-file image cap (hermes-portal FAL_CDN_UPLOAD_MAX_IMAGE_BYTES). An image above it is
# downscaled before upload (it used to be inlined and shrunk); nothing is refused on this number.
_MANAGED_IMAGE_DOWNSCALE_BYTES = 50 * 1024 * 1024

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
    return resolved


@dataclass
class StagedMedia:
    """One validated local/``data:`` input, held in an anonymous temporary file (never in memory)."""

    index: int
    kind: str
    mime: str
    size: int
    file: IO[bytes]

    def read(self) -> bytes:
        self.file.seek(0)
        return self.file.read()


class StagedMediaBatch:
    """Inputs (any mix of kinds) that ALL passed validation. Each local/``data:`` input sits in its
    own anonymous temporary file (``tempfile.TemporaryFile``: mode 0600, unlinked or ``O_TMPFILE``,
    gone on close), so a batch costs one input of memory at a time however long it is. Use as a
    context manager; :meth:`close` releases every file."""

    def __init__(self, sources: list[str], kinds: list[str]):
        self.sources, self.kinds = sources, kinds
        self.staged: dict[int, StagedMedia] = {}

    def __enter__(self) -> StagedMediaBatch:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        for item in self.staged.values():
            item.file.close()


def _stage_one(resolved: ResolvedImage, index: int, kind: str) -> StagedMedia:
    handle = tempfile.TemporaryFile(prefix="hermes-media-")
    try:
        handle.write(resolved.data)
    except BaseException:
        handle.close()
        raise
    return StagedMedia(index, kind, resolved.mime, len(resolved.data), handle)


def stage_media_batch(items: list[tuple[str, str]], *, task_id: Optional[str] = None) -> StagedMediaBatch:
    """Read and validate EVERY ``(value, kind)`` item before anything is sent anywhere, through the
    guarded resolver (credential guard, sandbox confinement, content sniff for that item's kind),
    staging each local/``data:`` one to anonymous temporary disk as soon as it is read. Remote
    ``http(s)`` URLs are kept as-is. Raises ``ValueError`` on the first bad item, nothing left staged.

    One call per job covers all of its media (a face image and a speech track, a reference list of
    mixed kinds), so a bad input of one kind never lets another kind's file go public first."""
    kinds = [kind for _value, kind in items]
    for kind in kinds:
        _check_kind(kind)
    sources = [(v or "").strip() if isinstance(v, str) else "" for v, _kind in items]
    for source, kind in zip(sources, kinds):
        if not source:
            raise ValueError(f"source {kind} is empty")
        # A remote URL is passed through, so its syntax is the only check it gets before a local
        # sibling is published: a malformed one (``https://``) must fail the batch here, not at FAL.
        if _is_remote_url(source) and (problem := http_url_syntax_error(source)):
            raise ValueError(f"source {kind} URL is malformed: {problem}")
    batch = StagedMediaBatch(sources, kinds)
    try:
        for index, (source, kind) in enumerate(zip(sources, kinds)):
            if _is_remote_url(source):
                continue
            resolved = _read_source(source, kind, task_id)
            try:
                batch.staged[index] = _stage_one(resolved, index, kind)
            except OSError as exc:
                raise ValueError(f"Could not stage source {kind} on temporary disk ({type(exc).__name__})") from exc
            del resolved  # only the input being read is ever in memory
    except BaseException:
        batch.close()
        raise
    return batch


def stage_media_inputs(values: list[str], *, kind: str, task_id: Optional[str] = None) -> StagedMediaBatch:
    """:func:`stage_media_batch` for a list of one kind."""
    return stage_media_batch([(v, kind) for v in values], task_id=task_id)


def _managed_token() -> str:
    token = getattr(resolve_managed_tool_gateway("fal-queue"), "nous_user_token", None)
    if not token:
        raise ValueError("the Nous tool gateway is not available (sign in to Nous Portal, or set FAL_KEY)")
    return token


def _fit_managed_image(data: bytes, mime: str) -> tuple[bytes, str]:
    """An image over the gateway's default per-file cap is re-encoded smaller rather than drawing a
    413 (before uploads such images were inlined and downscaled; keep them working). Not a refusal:
    whatever the re-encode yields is sent, and the gateway has the last word."""
    if len(data) <= _MANAGED_IMAGE_DOWNSCALE_BYTES:
        return data, mime
    header, _, payload = _shrink_image(data, mime, _MANAGED_IMAGE_DOWNSCALE_BYTES * 4 // 3 - 64).partition(",")
    return base64.b64decode(payload), header[len("data:"):].split(";", 1)[0]


def _upload_managed(data: bytes, mime: str, kind: str, token: str) -> str:
    try:
        file_url = upload_to_managed_fal_cdn(data, mime, _file_name(mime, kind), token=token)
    except UploadRefused as exc:
        raise UploadRefused(f"Could not upload source {kind} through the Nous tool gateway: {exc}", exc.code) from exc
    except ValueError as exc:
        raise ValueError(f"Could not upload source {kind} through the Nous tool gateway: {exc}") from exc
    logger.debug("Uploaded a %s (%d bytes, %s) to fal CDN through the Nous tool gateway", kind, len(data), mime)
    return file_url


def _upload_direct(data: bytes, mime: str, kind: str) -> str:
    """Direct FAL: a video/audio file goes to fal storage with the user's own FAL_KEY."""
    try:
        url = direct_fal_client(import_fal_client()).upload(data, mime, file_name=_file_name(mime, kind))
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
    with stage_media_inputs(sources, kind="image", task_id=task_id) as batch:
        return _inline_staged(batch)


def _inline_staged(batch: StagedMediaBatch, out: Optional[list] = None, *, skip: frozenset[int] = frozenset(),
                   available: Optional[int] = None) -> list:
    """Inline the batch's staged IMAGES (into ``out``, default the sources) within the AGGREGATE
    budget, one input in memory at a time.

    Sizes are known from staging, so images that already fit go out untouched. Otherwise each image
    over an equal share is shrunk as it is read (256 px floor, as before), then, if they are still
    over, the shrunk results are squeezed further toward 32 px. An image that cannot come under the
    whole budget on its own (an unreadable raster) fails at once instead of being held."""
    budget = _FAL_INLINE_BUDGET if available is None else available
    out = list(batch.sources) if out is None else out
    staged = {i: item for i, item in batch.staged.items() if item.kind == "image" and i not in skip}
    if not staged:
        return out
    sizes = {i: _data_url_chars(item) for i, item in staged.items()}
    share = budget if sum(sizes.values()) <= budget else budget // len(staged)
    for i, item in staged.items():
        data = item.read()
        out[i] = _shrink_image(data, item.mime, share) if sizes[i] > share else _bytes_data_url(data, item.mime)
        del data
        if len(out[i]) > budget:
            raise ValueError(f"A source image is too large to send inline ({len(out[i])} characters, limit "
                             f"{budget}); pass a public https URL instead.")
    # Only the staged images share this budget: a video/audio data: URL in the same batch is still in
    # ``out`` here (the direct route uploads it afterwards), so it must neither count nor be shrunk.
    indices = list(staged)
    if _inline_chars([out[i] for i in indices]) > budget:
        fitted = _fit_inline_budget([out[i] for i in indices], budget, min_side=_FAL_MIN_INLINE_SIDE)
        for i, url in zip(indices, fitted):
            out[i] = url
    if (total := _inline_chars([out[i] for i in indices])) > budget:
        raise ValueError(f"The source images are too large to send inline together ({total} characters, limit "
                         f"{budget}); pass fewer images or public https URLs.")
    return out


def _data_url_chars(item: StagedMedia) -> int:
    return len(f"data:{item.mime or 'application/octet-stream'};base64,") + 4 * -(-item.size // 3)


def _inline_chars(urls: list) -> int:
    return sum(len(u) for u in urls if u.startswith("data:"))


def _bytes_data_url(data: bytes, mime: str) -> str:
    return f"data:{mime or 'application/octet-stream'};base64,{base64.b64encode(data).decode('ascii')}"


def _shrink_data_url(url: str, budget: int, *, min_side: int = 256) -> str:
    """Re-encode a ``data:`` image (JPEG unless it has alpha), shrinking the long edge until it fits
    or reaches ``min_side``."""
    header, _, payload = url.partition(",")
    try:
        data = base64.b64decode(payload)
    except ValueError:
        return url
    return _shrink_image(data, header[len("data:"):].split(";", 1)[0], budget, min_side=min_side, original=url)


def _shrink_image(data: bytes, mime: str, budget: int, *, min_side: int = 256, original: Optional[str] = None) -> str:
    """:func:`_shrink_data_url` from raw bytes: returns a ``data:`` URL of at most ``budget`` characters
    (or the ``min_side`` rendition); an unreadable raster comes back unchanged."""
    from PIL import Image, ImageOps  # health: allow PLC0415 -- Pillow only loads when a source must be downscaled, not at tool registration
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        return original or _bytes_data_url(data, mime)  # not a raster Pillow reads (e.g. SVG): send as-is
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

    Every local/``data:`` input is read and validated (and staged to anonymous temporary disk) before
    anything is uploaded, so an invalid list never leaves some of its files public on fal's CDN, and
    memory holds one input at a time.
    """
    return prepare_media_batch([(v, kind) for v in values], managed=managed, task_id=task_id)


def prepare_media_batch(items: list[tuple[str, str]], *, managed: bool, task_id: Optional[str] = None) -> list[str]:
    """Every media input of one job, any mix of kinds (``[(face, "image"), (speech, "audio")]``), as
    FAL-fetchable URLs in input order. All items are validated and staged before the first upload."""
    with stage_media_batch(items, task_id=task_id) as batch:
        return deliver_staged_media(batch, managed=managed)


def _inline_with_exact(batch: StagedMediaBatch, exact_images: Optional[set[int]], *, direct: bool) -> tuple[list[str], frozenset[int]]:
    """Reserve original character bytes before fitting frames. Only direct FAL has a storage fallback here."""
    slots = frozenset(i for i in exact_images or () if i in batch.staged and batch.staged[i].kind == "image")
    if not slots:
        return _inline_staged(batch), slots
    available = _FAL_INLINE_BUDGET - sum(_data_url_chars(batch.staged[i]) for i in slots)
    if available >= 0:
        try:
            urls = _inline_staged(batch, skip=slots, available=available)
        except ValueError:
            if not direct:
                raise
        else:
            for i in slots:
                item = batch.staged[i]
                urls[i] = _bytes_data_url(item.read(), item.mime)
            return urls, frozenset()
    if not direct:
        raise ValueError("Character views exceed the inline limit; use smaller files or HTTPS URLs to preserve dimensions.")
    return _inline_staged(batch, skip=slots), slots


def deliver_staged_media(batch: StagedMediaBatch, *, managed: bool, exact_images: Optional[set[int]] = None) -> list[str]:
    """Send a validated batch from :func:`stage_media_batch` to FAL (upload or inline per route), one
    input in memory at a time; returns the fetchable URLs in input order. On direct FAL the images are
    inlined first, so an inline-budget failure happens before any video/audio is uploaded."""
    out = list(batch.sources)
    if not batch.staged:
        return out
    if not managed:
        out, uploads = _inline_with_exact(batch, exact_images, direct=True)
        for i, item in batch.staged.items():
            if item.kind != "image" or i in uploads:
                out[i] = _upload_direct(item.read(), item.mime, item.kind)
        return out
    token = _managed_token()
    try:
        for i, item in batch.staged.items():
            data, mime = item.read(), item.mime
            if item.kind == "image" and not (exact_images and i in exact_images):
                data, mime = _fit_managed_image(data, mime)
            out[i] = _upload_managed(data, mime, item.kind, token)
            del data
    except UploadRefused as exc:
        if exc.code != _FREE_TIER_CODE or any(item.kind != "image" for item in batch.staged.values()):
            raise
        logger.info("Managed media uploads are paid-only; inlining %d source image(s) instead", len(batch.staged))
        return _inline_with_exact(batch, exact_images, direct=False)[0]
    return out