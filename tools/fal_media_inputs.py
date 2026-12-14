"""Image inputs for FAL video jobs: uploaded to fal's CDN on the managed route, inlined on direct FAL.

FAL models only fetch URLs, so a local file (or a ``data:`` URL) has to become something FAL can
read. The two routes do that differently:

- **Managed (Nous tool gateway).** The gateway answers HTTP 413 above ~4.5 MB of request body, so
  images cannot travel inline at full size. Its ``POST /api/uploads/fal`` route hands back a
  presigned fal CDN upload instead: the client PUTs the bytes straight to fal (never through the
  gateway) and sends the returned ``file_url`` as the model input. Above fal's multipart threshold
  the answer carries part URLs and a completion URL. Uploads are paid-access only and expire on fal
  after 24 hours; a refusal surfaces the gateway's own message.
- **Direct (``FAL_KEY``).** Local paths become ``data:`` URLs through the guarded resolver and are
  fitted to the inline budget, exactly as the ``video_generate`` tool layer did before providers
  took local paths themselves.

Remote ``http(s)`` URLs pass through untouched on both routes.
"""

from __future__ import annotations

import logging
import mimetypes
import os
from typing import Any, Optional

import httpx

from tools.context import run_async
from tools.image_generation_tool import _inline_fal_sources
from tools.image_source import ImageResolutionError, ResolveContext, resolve_image_source
from tools.managed_tool_gateway import build_vendor_gateway_url
from utils.url_safety import create_ssrf_safe_client

logger = logging.getLogger(__name__)

# The upload route lives on the shared tool-gateway host (``tool-gateway.<domain>``), the same
# origin the retired managed-vendor routes used; ``TOOL_GATEWAY_URL``/``_DOMAIN``/``_SCHEME`` apply.
_UPLOAD_GATEWAY_VENDOR = "tool"
_UPLOAD_PATH = "/api/uploads/fal"

_ROUTE_TIMEOUT_SECONDS = 30.0
# A PUT carries up to tens of MB on an ordinary uplink, so only its write phase is long.
_PUT_CONNECT_TIMEOUT_SECONDS = 15.0
_PUT_READ_TIMEOUT_SECONDS = 60.0
_PUT_WRITE_TIMEOUT_SECONDS = 300.0


def _is_remote_url(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def _refusal_message(response: Any) -> str:
    """The gateway's own ``error.message`` (it carries deliberate guidance: paid plan, size and
    daily caps), else the bare status."""
    try:
        error = response.json().get("error") or {}
        message, code = error.get("message"), error.get("code")
    except (ValueError, AttributeError):
        message = code = None
    if isinstance(message, str) and message.strip():
        return f"{message.strip()} ({code}, HTTP {response.status_code})" if code else message.strip()
    return f"the gateway refused the upload (HTTP {response.status_code})"


def _file_name(source: str, mime: str) -> str:
    """A safe display name for fal's URL: the local basename, or ``image.<ext>`` for ``data:`` URLs."""
    if not source.startswith("data:"):
        name = os.path.basename(source.strip().removeprefix("file://"))
        if name and all(ch.isprintable() for ch in name):
            return name[:255]
    return f"image{mimetypes.guess_extension(mime) or ''}"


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

    Raises ``ValueError`` with a caller-readable reason when the gateway or fal refuses, or when
    either cannot be reached (the reason names the step, never a presigned URL).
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
        raise ValueError(_refusal_message(answer))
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


def _upload_source(source: str, token: str) -> str:
    try:
        resolved = run_async(resolve_image_source(source, ResolveContext(), permitted=("image",)))
    except ImageResolutionError as exc:
        raise ValueError(f"Could not read source image: {exc}") from exc
    name = _file_name(source, resolved.mime)
    try:
        file_url = upload_to_managed_fal_cdn(resolved.data, resolved.mime, name, token=token)
    except ValueError as exc:
        raise ValueError(f"Could not upload source image '{name}' through the Nous tool gateway: {exc}") from exc
    logger.debug("Uploaded %s (%d bytes) to fal CDN for a managed video job", name, len(resolved.data))
    return file_url


def prepare_fal_image_inputs(sources: list[str], *, managed_token: Optional[str]) -> list[str]:
    """Turn every image input into something FAL can fetch, keeping order.

    ``managed_token`` set (managed route): local paths and ``data:`` URLs are uploaded and replaced
    by their fal CDN ``file_url``. ``None`` (direct FAL): local paths are inlined as ``data:`` URLs
    within the inline budget. Remote URLs are never touched. Raises ``ValueError`` on an unreadable
    file or a refused upload.
    """
    if managed_token is None:
        return _inline_fal_sources(sources) if sources else []
    return [source if _is_remote_url(source) else _upload_source(source, managed_token) for source in sources]
