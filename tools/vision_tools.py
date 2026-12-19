#!/usr/bin/env python3
"""Vision tools: ``vision_analyze`` (image) and ``video_analyze``.

Images resolve through :mod:`tools.image_source`, are normalized to a provider-supported format
(:mod:`tools.vision_tools_image_prep`), then either attach natively to a vision-capable main
model (multimodal tool-result envelope) or are described by the auxiliary vision LLM router.
"""

import base64
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import logging
import os
import stat
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, NamedTuple, Optional
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname
import httpx
from hermes_dir_acl import make_user_dir

# ``agent.auxiliary_client`` costs ~50 ms cold; only the handlers need it. Both names stay
# module attributes so tests can patch ``tools.vision_tools.async_call_llm`` (truthy-skip: mocks win).
async_call_llm: Any = None
extract_content_or_reasoning: Any = None


def _load_auxiliary_client() -> None:
    global async_call_llm, extract_content_or_reasoning
    if async_call_llm is None or extract_content_or_reasoning is None:
        from agent import auxiliary_client as _aux
        async_call_llm = async_call_llm or _aux.async_call_llm
        extract_content_or_reasoning = extract_content_or_reasoning or _aux.extract_content_or_reasoning


from agent import image_routing as _image_routing
from agent.file_safety import get_nt_namespace_error, raise_if_read_blocked
from agent.gemini_model_family import gemini_supports_multimodal_tool_responses
from agent.gemini_urls import normalize_youtube_url
from hermes_constants import get_hermes_dir
from tools import context as _tool_context
from terminal_backends.credential_files import to_agent_visible_cache_path
from tools.debug_helpers import DebugSession
from tools.media_io import is_valid_audio_bytes
from tools.website_policy import check_website_access
from tools.vision_tools_history_budget import (
    native_turn_duplicate as _native_turn_duplicate,
    record_embed as _record_embed,
    release_embed_key as _release_embed_key,
    reserve_embed as _reserve_embed,
    resolve_embed_target_bytes as _resolve_embed_target_bytes,
)
from tools.vision_tools_image_prep import (
    _VISION_MAX_VALIDATED_AGGREGATE_PIXELS,
    _VISION_MAX_VALIDATED_FRAME_COUNT,
    _crop_image_region,
    _determine_mime_type,
    _image_exceeds_dimension,
    _normalize_to_supported_image,
    _validate_raster_image_decodable)
from tools.vision_tools_video_prep import (
    analyze_video_via_sampled_media,
    is_codex_video_unsupported_error,
)

logger = logging.getLogger(__name__)

_debug = DebugSession("vision_tools", env_var="VISION_TOOLS_DEBUG")


def _cfg_auxiliary(*keys: str, default=None):
    """``auxiliary.<keys...>`` from config.yaml; ``default`` when config is unavailable."""
    try:
        from hermes_cli.config import cfg_get, load_config
        return cfg_get(load_config(), "auxiliary", *keys, default=default)
    except Exception:
        return default


def _read_vision_setting(env_var: str, key: str, cast, minimum=None):
    """Env var → ``auxiliary.vision.<key>`` → None. Values that fail ``cast`` or fall below
    ``minimum`` are skipped in favor of the next source (a cap can never be disabled by a bad value)."""
    def _accept(raw):
        try:
            val = cast(raw)
        except (TypeError, ValueError):
            return None
        return val if minimum is None or val >= minimum else None
    val = _accept(os.getenv(env_var, "").strip() or None)
    return val if val is not None else _accept(_cfg_auxiliary("vision", key))


# HTTP download timeout (separate from ``auxiliary.vision.timeout``, which governs the LLM call).
_VISION_DOWNLOAD_TIMEOUT = _read_vision_setting("HERMES_VISION_DOWNLOAD_TIMEOUT", "download_timeout", float)
if _VISION_DOWNLOAD_TIMEOUT is None:
    _VISION_DOWNLOAD_TIMEOUT = 30.0

# Hard cap on downloaded media (50 MB): bounds memory/disk against attacker-hosted files.
_VISION_MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024


# CPU-burst cap: a turn can fan out dozens of vision_analyze calls (base64 encode + Pillow
# resize each) that would saturate every core and starve the shared event loop. Only the CPU
# burst is capped (LLM calls stay concurrent), on a dedicated executor sized to usable cores.
# Must be a threading primitive — each call runs via tools.context.run_async on a PER-THREAD
# loop, so an asyncio semaphore cannot coordinate; the default executor is shared with the
# gateway/web server and is deliberately NOT used.
def _detect_host_cpus() -> int:
    """Usable CPU count (``sched_getaffinity`` honors cpuset pinning), at least 1."""
    try:
        return max(1, len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _resolve_vision_cpu_workers() -> int:
    """HERMES_VISION_MAX_CONCURRENCY → ``auxiliary.vision.max_concurrency`` → host cores (< 1 ignored)."""
    val = _read_vision_setting("HERMES_VISION_MAX_CONCURRENCY", "max_concurrency", int, minimum=1)
    return val or _detect_host_cpus()


_VISION_CPU_WORKERS = _resolve_vision_cpu_workers()

_vision_cpu_executor = ThreadPoolExecutor(
    max_workers=_VISION_CPU_WORKERS, thread_name_prefix="vision-encode",
)


async def _run_encode_on_cpu_executor(fn, *args, **kwargs):
    """Run a sync encode/resize callable on the bounded vision CPU executor (never the LLM call)."""
    import functools
    loop = asyncio.get_running_loop()
    from agent.memory_provider import ctx_bound
    return await loop.run_in_executor(_vision_cpu_executor, ctx_bound(functools.partial(fn, *args, **kwargs)))


async def _validate_image_url_async(url: str) -> bool:
    """HTTP(S) shape check (scheme, netloc; extension-less CDN URLs pass) + SSRF guard with DNS
    off the event loop."""
    if not (isinstance(url, str) and url.startswith(("http://", "https://")) and urlparse(url).netloc):
        return False
    from utils.url_safety import async_is_safe_url
    return await async_is_safe_url(url)


def _is_retryable_download_error(error: Exception) -> bool:
    """Transient failures only: 429, 5xx, transport errors and anything unclassified. Fail-fast on
    other 4xx, PermissionError (policy/SSRF block) and ValueError (too large / blocked redirect)."""
    if isinstance(error, (PermissionError, ValueError)):
        return False
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return status == 429 or not 400 <= status < 500
    return True


_DOWNLOAD_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _managed_install() -> bool:
    """True when a package manager (NixOS) owns this install's modes.

    Mirrors the check ``hermes_cli.config._secure_dir`` makes internally, read
    here so the *creation* mode honours the same carve-out as reconciliation.
    Import is local and failure means "not managed": an unimportable config
    module is the single-user source-install case, where 0700 is correct.
    """
    try:
        from hermes_cli.config import is_managed

        return bool(is_managed())
    except Exception:  # pragma: no cover - defensive
        return False


def _secure_cache_dir(new_subpath: str, old_name: str) -> Path:
    """Resolve a Hermes media-cache dir, creating it owner-only (0700).

    A downloaded image or video is as sensitive as whatever the user pointed
    the agent at — a private attachment, an internal screenshot, a document
    scan. Created with a bare ``mkdir(parents=True, exist_ok=True)`` these
    inherited the umask and landed 0755, readable by every other local
    account. ``HERMES_HOME`` is 0700 by default so default-config exposure is
    narrow; the concrete scenario is the documented ``HERMES_HOME_MODE=0701``
    hatch (letting nginx/caddy traverse to a served subdirectory), where a
    0755 child really is world-readable.

    The mode is passed to ``mkdir`` so it is set *at creation*, leaving no
    window where the directory sits world-readable before a follow-up chmod.
    Policy is then reconciled through ``hermes_cli.config._secure_dir`` — the
    house helper — rather than a hand-rolled chmod, which is what keeps this
    correct off a single-user desktop: managed/NixOS installs are skipped,
    ``HERMES_HOME_MODE`` stays honoured, and ``HERMES_UID``/``HERMES_GID``
    ownership is applied so a root-created dir does not lock out uid-mapped
    Docker workers (#34107).

    The managed/NixOS carve-out applies to **creation as well as
    reconciliation**. ``cache/vision`` and ``cache/video`` are not among the
    directories the NixOS module's ``systemd.tmpfiles`` rules pre-create, so
    they are made lazily at runtime; a hardcoded 0700 here would be the only
    thing setting their mode and would silently override a design that pins
    ``stateDir/.hermes`` to ``2770`` and runs the gateway with ``UMask =
    "0007"`` so "interactive users in the hermes group can read/write"
    gateway-created state. On such a host the gateway and a hostUsers CLI
    share one ``$HERMES_HOME``, so a 0700 cache created by whichever ran
    first makes vision fail with EACCES for the other. Skipping the explicit
    mode there lets the inherited setgid + umask land 2770, matching
    ``ensure_hermes_home``'s managed branch and its ``logs/curator``
    lazy-mkdir precedent.

    Running it unconditionally also heals a directory an older Hermes left at
    0755. That retroactive tighten is safe *here* because this is
    Hermes-private scratch that the same user re-reads in the same call —
    there is no user-shared content to strand. Note ``parents=True`` applies
    the mode to the leaf only, so an intermediate ``cache/`` keeps its default
    mode; it is shared with other subsystems and holds only directory names.
    """
    cache_dir = get_hermes_dir(new_subpath, old_name)
    if _managed_install():
        # Managed mode: the NixOS-configured umask/setgid owns the mode, and
        # _secure_dir would no-op here anyway.
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir
    # mode= is honored only for the leaf and is not further masked by umask
    # for the bits we care about; _secure_dir reconciles anything unusual.
    make_user_dir(cache_dir, parents=True, exist_ok=True, mode=0o700)
    try:
        from hermes_cli.config import _secure_dir

        _secure_dir(cache_dir)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("vision: cache dir chmod skipped: %s", exc)
    return cache_dir


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` with owner-only (0600) permissions.

    ``Path.write_bytes`` lands 0644 under a default umask. The enclosing cache
    dir is 0700, so this matters only under ``HERMES_HOME_MODE=0701`` — but
    ``tools.computer_use.tool`` already writes private captures into this
    very directory, and one directory with two file-mode conventions is the
    kind of inconsistency that rots. POSIX mode bits are advisory on Windows
    (``os.chmod`` there only toggles the read-only flag), so on an ``os.open``
    failure this degrades to a plain write rather than failing the download.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    try:
        fd = os.open(str(path), flags, 0o600)
    except OSError:
        path.write_bytes(data)
        return
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


async def _ssrf_redirect_guard(response):
    """Re-validate each redirect target (a public URL 302ing to 169.254.169.254 would otherwise
    bypass the pre-flight check). Async because httpx.AsyncClient awaits hooks."""
    from utils.url_safety import async_is_safe_url, redirect_target_from_response
    redirect_url = redirect_target_from_response(response)
    if redirect_url and not await async_is_safe_url(redirect_url):
        raise ValueError(f"Blocked redirect to private/internal address: {redirect_url}")


async def _download_media(
    url: str, destination: Path, max_retries: int, *,
    media_label: str, accept: str, max_bytes: int, timeout: float, retry_all: bool) -> Path:
    """SSRF-safe streaming download with exponential backoff (2s/4s/8s). ``retry_all=False`` (images)
    retries only :func:`_is_retryable_download_error` errors — a 404/403 never succeeds on retry."""
    from utils import atomic_replace
    from utils.url_safety import create_ssrf_safe_async_client
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(max_retries):
        try:
            blocked = check_website_access(url)
            if blocked:
                raise PermissionError(blocked["message"])

            # follow_redirects for CDNs; the client validates DNS at connect
            # time and the hook re-validates each redirect target.
            async with create_ssrf_safe_async_client(
                timeout=timeout, follow_redirects=True, event_hooks={"response": [_ssrf_redirect_guard]},
            ) as client, client.stream(
                "GET", url, headers={"User-Agent": _DOWNLOAD_USER_AGENT, "Accept": accept},
            ) as response:
                response.raise_for_status()

                # Content-Length gives an early reject but servers can omit or lie,
                # so the streaming cap below is authoritative.
                cl = response.headers.get("content-length")
                try:
                    declared_size = int(cl) if cl else None
                except ValueError:
                    declared_size = None
                if declared_size is not None and declared_size > max_bytes:
                    raise ValueError(f"{media_label} too large ({declared_size} bytes, max {max_bytes})")
                blocked = check_website_access(str(response.url))
                if blocked:
                    raise PermissionError(blocked["message"])

                # Stream to a temp file, atomically moved onto destination on success.
                tmp_destination = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
                bytes_written = 0
                try:
                    with tmp_destination.open("wb") as f:
                        async for chunk in response.aiter_bytes():
                            if not chunk:
                                continue
                            bytes_written += len(chunk)
                            if bytes_written > max_bytes:
                                raise ValueError(
                                    f"{media_label} too large ({bytes_written} bytes, max {max_bytes})"
                                )
                            f.write(chunk)
                    atomic_replace(tmp_destination, destination)
                except Exception:
                    try:
                        tmp_destination.unlink(missing_ok=True)
                    except OSError:
                        logger.debug("Could not delete partial download: %s", tmp_destination, exc_info=True)
                    raise
            return destination
        except Exception as e:
            last_error = e
            if attempt >= max_retries - 1 or (not retry_all and not _is_retryable_download_error(e)):
                logger.error("%s download failed after %s attempt(s): %s",
                             media_label, attempt + 1, str(e)[:100], exc_info=True)
                if not retry_all:
                    raise
                break
            wait_time = 2 ** (attempt + 1)
            logger.warning("%s download failed (attempt %s/%s): %s",
                           media_label, attempt + 1, max_retries, str(e)[:50])
            if not retry_all:
                logger.warning("Retrying in %ss...", wait_time)
            await asyncio.sleep(wait_time)
    # Reaching here means max_retries was non-positive (or video exhausted retries).
    if last_error is not None:
        raise last_error
    raise RuntimeError(
        f"_download_{media_label.lower()} exited retry loop without attempting (max_retries={max_retries})")


async def _download_image(image_url: str, destination: Path, max_retries: int = 3) -> Path:
    """Download an image with SSRF protection and error-class-aware retry."""
    return await _download_media(
        image_url, destination, max_retries,
        media_label="Image", accept="image/*,*/*;q=0.8",
        max_bytes=_VISION_MAX_DOWNLOAD_BYTES, timeout=_VISION_DOWNLOAD_TIMEOUT, retry_all=False)


def _image_to_base64_data_url(image_path: Path, mime_type: Optional[str] = None) -> str:
    """``data:<mime>;base64,...`` for a file (MIME from extension when not given)."""
    mime = mime_type or _determine_mime_type(image_path)
    return f"data:{mime};base64,{base64.b64encode(image_path.read_bytes()).decode('ascii')}"


# Absolute hard ceiling for vision payloads (20 MB): no major provider accepts more.
_MAX_BASE64_BYTES = 20 * 1024 * 1024

# Proactive embed caps for history reuse: the native path bakes the data URL into the tool
# result, re-sent every later turn (a 4 MB embed cost ~100-260K billed tokens). Anthropic
# downsamples to a 1568px long edge anyway, so pixels past that cost wire bytes for no fidelity.
# The 20 MB hard ceiling / Anthropic 5 MB reject-cap still apply as safety nets; those are one-shot viewing
# limits, not history-reuse sizes. A 4 MB / 7900px embed was observed at ~400K chars and ~100–260K billed
# tokens per image (#92699), so we size for model reading instead: the byte budget is
# ``vision.embed_target_bytes`` (default 256 KB, see vision_tools_history_budget) — it keeps a 1568px
# screenshot cheap enough to ride the session (PNGs that exceed it are downscaled further by the
# byte-budget ladder), well under every provider's per-image limit.
_EMBED_MAX_DIMENSION = 1568

# Target when auto-resizing after a provider size rejection (retry once).
_RESIZE_TARGET_BYTES = 5 * 1024 * 1024

_SIZE_ERROR_HINTS = (
    "too large", "payload", "413", "content_too_large",
    "request_too_large", "exceeds", "size limit",
)


def _is_image_size_error(error: Exception) -> bool:
    """Detect if an API error is related to image or payload size."""
    err_str = str(error).lower()
    return any(hint in err_str for hint in _SIZE_ERROR_HINTS + ("image_url", "invalid_request"))


def _build_scale_note(scale_info: Optional[dict], crop_offset: Optional[dict]) -> Optional[str]:
    """Coordinate-mapping disclosure for downscale and/or region crop; ``None`` when neither applied."""
    parts = []
    if scale_info:
        ow, oh = scale_info["orig_width"], scale_info["orig_height"]
        nw, nh = scale_info["new_width"], scale_info["new_height"]
        fx, fy = (ow / nw if nw else 1.0), (oh / nh if nh else 1.0)
        axes = (f"any coordinates you report by {fx:.2f}" if f"{fx:.2f}" == f"{fy:.2f}"
                else f"any x coordinates you report by {fx:.2f} and any y coordinates by {fy:.2f}")
        parts.append(f"Image downscaled from {ow}x{oh} to {nw}x{nh} for vision; "
                     f"multiply {axes} to map back to the original image.")
    if crop_offset:
        parts.append(
            f"Analysis was performed on a cropped region of the original "
            f"image starting at offset ({crop_offset['x']}, "
            f"{crop_offset['y']}); coordinates are relative to that crop "
            f"origin — add the offset to map back to the full image.")
    return " ".join(parts) if parts else None


def _import_pillow_for_resize():
    """Return ``PIL.Image`` or None (Pillow is a lazy-installable soft dependency). ``prompt=False``:
    a blocking input() deadlocks the CLI where prompt_toolkit owns stdin; the install is already
    gated by security.allow_lazy_installs."""
    try:
        from PIL import Image
    except ImportError:
        try:
            # pm-era wiring: never raise a blocking input() prompt mid-session. Under the
            # interactive CLI prompt_toolkit owns stdin, so a bare input() deadlocks the
            # terminal (#40490). The install is already gated by security.allow_lazy_installs,
            # so reaching here is opt-in.
            from pm import ensure_import

            ensure_import("vision")
            from PIL import Image
        except Exception:
            return None
    return Image


def _resize_image_for_vision(image_path: Path, mime_type: Optional[str] = None,
                              max_base64_bytes: int = _RESIZE_TARGET_BYTES,
                              max_dimension: Optional[int] = None,
                              scale_out: Optional[dict] = None,
                              force_jpeg: bool = False) -> str:
    """Base64 data URL, progressively downscaled with Pillow while over budget.

    Halves dimensions (aspect-preserving, 64px floor) up to 4 times; JPEG also walks a
    quality ladder (85/70/50) per step. Without Pillow, or if it still doesn't fit, returns
    the best attempt (or raw bytes) and lets the caller apply the size check.
    ``max_dimension``: force a downscale above this long edge even when bytes fit
    (Anthropic's 8000px cap is independent of bytes). ``force_jpeg``: re-encode PNG as JPEG
    when resizing — halving PNG dimensions destroys text legibility on dense screenshots.

    Args: max_dimension: If set, images whose longest side exceeds this pixel count are forcibly downscaled
    even if they're under the byte budget. Anthropic enforces an 8000 px per-side cap independently of the 5
    MB byte cap. force_jpeg: Re-encode as JPEG even for PNG input when a resize is needed. History-reuse
    embeds (#92699) opt in so a text-heavy screenshot keeps its readable resolution and shrinks via JPEG
    quality instead. Images already under both caps are returned unchanged (still PNG).
    """
    file_size = image_path.stat().st_size
    estimated_b64 = (file_size * 4) // 3 + 100  # base64 ~4/3 + data URL header
    data_url = None
    if estimated_b64 <= max_base64_bytes and not (
        max_dimension is not None and _image_exceeds_dimension(image_path, max_dimension)
    ):
        data_url = _image_to_base64_data_url(image_path, mime_type=mime_type)
        if len(data_url) <= max_base64_bytes:
            return data_url

    def _raw() -> str:
        return data_url or _image_to_base64_data_url(image_path, mime_type=mime_type)
    Image = _import_pillow_for_resize()
    if Image is None:
        logger.info("Pillow not installed — cannot auto-resize oversized image")
        return _raw()  # caller will raise the size error
    logger.info("Image file is %.1f MB (estimated base64 %.1f MB, limit %.1f MB, max_dimension=%s), auto-resizing...",
                file_size / (1024 * 1024), estimated_b64 / (1024 * 1024),
                max_base64_bytes / (1024 * 1024), max_dimension)
    # JPEG for photos (smaller), PNG for transparency — unless force_jpeg.
    is_png = (mime_type or _determine_mime_type(image_path)) == "image/png" and not force_jpeg
    pil_format, out_mime = ("PNG", "image/png") if is_png else ("JPEG", "image/jpeg")
    try:
        img = Image.open(image_path)
    except Exception as exc:
        logger.info("Pillow cannot open image for resizing: %s", exc)
        return _raw()

    # JPEG cannot encode alpha/palette modes (force_jpeg routes PNGs here).
    if not is_png and img.mode not in {"RGB", "L"}:
        img = img.convert("RGB")
    quality_steps = (None,) if is_png else (85, 70, 50)
    orig_dims = prev_dims = (img.width, img.height)
    candidate = None

    def _record_scale(w: int, h: int) -> None:
        if scale_out is not None and (w, h) != orig_dims:
            scale_out.update(orig_width=orig_dims[0], orig_height=orig_dims[1], new_width=w, new_height=h)
    for attempt in range(5):
        if attempt > 0:
            # Halve, then re-derive from whichever axis hit the 64px floor so both shrink equally.
            new_w, new_h = max(int(img.width * 0.5), 64), max(int(img.height * 0.5), 64)
            if new_w == 64 and img.width > 0:
                new_h = max(int(img.height * (64 / img.width)), 64)
            elif new_h == 64 and img.height > 0:
                new_w = max(int(img.width * (64 / img.height)), 64)
            if (new_w, new_h) == prev_dims:
                break
            img = img.resize((new_w, new_h), Image.LANCZOS)
            prev_dims = (new_w, new_h)
            logger.info("Resized to %dx%d (attempt %d)", new_w, new_h, attempt)
        dims_ok = max_dimension is None or max(img.width, img.height) <= max_dimension
        for q in quality_steps:
            buf = BytesIO()
            img.save(buf, format=pil_format, **({} if q is None else {"quality": q}))
            candidate = f"data:{out_mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"
            if len(candidate) <= max_base64_bytes and dims_ok:
                logger.info("Auto-resized image fits: %.1f MB (quality=%s, %dx%d)",
                            len(candidate) / (1024 * 1024), q, img.width, img.height)
                _record_scale(img.width, img.height)
                return candidate
    if candidate is None:
        return _raw()
    logger.warning("Auto-resize could not fit image under %.1f MB (best: %.1f MB)",
                   max_base64_bytes / (1024 * 1024), len(candidate) / (1024 * 1024))
    _record_scale(img.width, img.height)
    return candidate


# Native fast path: a vision-capable main model gets the image bytes as a multimodal
# tool-result envelope (the agent loop unwraps it into an OpenAI-style content list on the
# `tool` role); no aux LLM, no information loss. Providers whose tool results accept image
# content: Anthropic Messages (and aggregators proxying Claude — assume support), OpenAI
# Chat/Responses. Gemini is gated on model: only 3.x supports multimodal functionResponse.
_TOOL_RESULT_MEDIA_PROVIDERS = frozenset({
    "openrouter", "nous", "vertex", "bedrock", "anthropic-vertex", "google-vertex",
    "anthropic", "claude", "anthropic-direct",
    "openai", "openai-chat", "openai-codex", "azure-openai",
})
_GEMINI_PROVIDERS = frozenset({"google", "gemini", "google-gemini", "google-vertex-gemini"})


def _profile_rejects_tool_media(provider: str, model: str = "") -> bool:
    """Hard veto: the provider's ``ProviderProfile`` declares
    ``supports_vision_tool_messages=False`` — images are accepted in user
    messages but list-type tool-result content is rejected with 400
    (xiaomi/MiMo "text is not set"). ``supports_vision`` alone must not
    override this, or the multimodal tool-result envelope 400s every turn
    and the image never enters context (#89981).
    """
    try:
        from providers import routed_model_rejects_vision_tool_messages
        return routed_model_rejects_vision_tool_messages(provider, model)
    except Exception:
        return False


def _supports_media_in_tool_results(provider: str, model: str) -> bool:
    """Whether provider+model accepts image content inside a tool-result message. Unknown
    providers are False (caller falls back to aux-LLM text) unless their ``ProviderProfile``
    declares ``supports_vision``; ``supports_vision_tool_messages=False`` is a hard veto."""
    p = provider.strip().lower() if isinstance(provider, str) else ""
    if not p or _profile_rejects_tool_media(p, model):
        return False
    if p in _TOOL_RESULT_MEDIA_PROVIDERS:
        return True
    if p in _GEMINI_PROVIDERS:
        return gemini_supports_multimodal_tool_responses(model)
    try:
        from providers import get_provider_profile  # health: allow PLC0415 -- lazy routing lookup
        profile = get_provider_profile(p)
        return profile is not None and bool(profile.supports_vision)
    except Exception:
        return False


def _accepts_tool_result_images(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> bool:
    """One gate for both native lanes — the ``vision_analyze`` fast path and the ``computer_use`` capture route
    (#115248): the profile's ``supports_vision_tool_messages=False`` veto first, then either the provider's tool
    results are known to carry media or the per-model capability lookup (config override → catalog incl. the
    profile's ``model_capabilities`` → local probes) attests the model as vision-capable."""
    if _profile_rejects_tool_media(provider, model):
        return False
    if _supports_media_in_tool_results(provider, model):
        return True
    return _image_routing._lookup_supports_vision(provider, model, cfg) is True


def _native_tool_result_images(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> bool:
    """THE gate for every tool that can hand the main model pixels (``vision_analyze``, browser and
    ``computer_use`` screenshots, MCP ``ImageContent``): image routing resolves to ``native``
    (``agent.image_input_mode``, an explicit ``auxiliary.vision`` backend, the catalog) AND the
    route accepts images inside tool results. One predicate, so the lane never depends on which
    tool produced the image."""
    return (
        _image_routing.decide_image_input_mode(provider, model, cfg) == "native"
        and _accepts_tool_result_images(provider, model, cfg)
    )


def _active_main_routing_context() -> tuple[str, str, Optional[dict[str, Any]]]:
    """Read active ``(provider, model, cfg)`` lazily to keep cold imports off the tool-load path."""
    from agent.auxiliary_client import _read_main_model, _read_main_provider  # health: allow PLC0415 -- auxiliary_client costs ~50 ms cold
    from hermes_cli.config import load_config  # health: allow PLC0415 -- avoid circular import with hermes_cli.config during tool-stack load
    return _read_main_provider(), _read_main_model(), load_config()


def _should_use_native_vision_fast_path() -> bool:
    """:func:`_native_tool_result_images` for the active main model; any failure → False."""
    try:
        return _native_tool_result_images(*_active_main_routing_context())
    except Exception as exc:
        logger.debug("Native vision fast-path check failed: %s", exc)
        return False


def _native_tool_result_video(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> bool:
    """Gate for native video tool-result delivery: fail fast on non-video-capable routes before
    consulting catalog/config capability resolution."""
    return (
        _image_routing.supports_video_in_tool_results(provider, model, cfg)
        and _image_routing.decide_video_input_mode(provider, model, cfg) == "native"
    )


def _should_use_native_video_fast_path() -> bool:
    """:func:`_native_tool_result_video` for the active main model; lookup errors → False."""
    try:
        return _native_tool_result_video(*_active_main_routing_context())
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError) as exc:
        logger.debug("Native video fast-path check failed: %s", exc)
        return False


def _native_tool_result_audio(provider: str, model: str, cfg: Optional[dict[str, Any]]) -> bool:
    """Gate for native audio tool-result delivery."""
    return (
        _image_routing.supports_audio_in_tool_results(provider, model, cfg)
        and _image_routing.decide_audio_input_mode(provider, model, cfg, allow_network=False) == "native"
    )


def _should_use_native_audio_fast_path() -> bool:
    """:func:`_native_tool_result_audio` for the active main model; lookup errors → False."""
    try:
        return _native_tool_result_audio(*_active_main_routing_context())
    except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError) as exc:
        logger.debug("Native audio fast-path check failed: %s", exc)
        return False


def _build_native_vision_tool_result(
    image_url: str, question: str, image_data_url: str, image_size_bytes: int,
    scale_note: Optional[str] = None,
) -> dict[str, Any]:
    """Multimodal tool-result envelope. The text part is intentionally minimal (the model already
    has the question); ``text_summary`` is the fallback for providers without multimodal tool results."""
    text_part = (
        "Image loaded into your context — you can see it natively now. "
        "Use your built-in vision to answer the user.")
    if isinstance(question, str) and question.strip():
        text_part += f"\n\nQuestion: {question.strip()}"
    if scale_note:
        text_part += f"\n\nNote: {scale_note}"
    return {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": text_part},
            {"type": "image_url", "image_url": {"url": image_data_url}}],
        "text_summary": (
            f"Image attached natively for the main model ({image_size_bytes / 1024:.1f} KB). "
            "Answer using built-in vision."),
        "meta": {"image_url": image_url[:200], "size_bytes": image_size_bytes, "native_vision": True}}


def _unlink_quietly(path: Optional[Path]) -> None:
    if path is not None:
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass


class _ImagePrepError(ValueError):
    """Raised by :func:`_prepare_image`; the message is user-facing."""


class _ImageSourceError(_ImagePrepError):
    """Resolution failed before decoding or calling the provider."""


class _PreparedImage(NamedTuple):
    """Temp image ready to encode; ``path`` is owned by the caller (delete it)."""
    path: Path
    mime: Optional[str]
    size_bytes: int
    crop_offset: dict


async def _prepare_image(
    image_url: str, task_id: Optional[str], region: Optional[list], *, validate_decode: bool,
) -> _PreparedImage:
    """Resolve → materialize → normalize → (validate) → (crop). Raises ``_ImagePrepError``.
    Unsupported formats (SVG, BMP) become PNG BEFORE encoding — an unsupported media_type baked
    into immutable history would 400 on every resume. The crop runs BEFORE any downscale so the
    region keeps the full resolution budget. On error no temp file is left."""
    from tools.image_source import ImageResolutionError, ResolveContext, resolve_image_source
    if not _tool_context.host_feature_enabled("media_processing"):
        # Hosted: decoding, conversion and the temp file would all happen on this host.
        raise _ImagePrepError("Image processing is not available to a hosted agent.")
    try:
        resolved = await resolve_image_source(image_url, ResolveContext(task_id=task_id))
    except ImageResolutionError as exc:
        raise _ImageSourceError(str(exc)) from exc
    temp_dir = _secure_cache_dir("cache/vision", "temp_vision_images")
    path = temp_dir / f"temp_image_{uuid.uuid4()}.img"
    await asyncio.to_thread(_write_private_bytes, path, resolved.data)
    mime, size_bytes, crop_offset = resolved.mime, len(resolved.data), {}
    try:
        normalized_path, mime, norm_err = await asyncio.to_thread(_normalize_to_supported_image, path, mime)
        if norm_err or normalized_path is None:
            raise _ImagePrepError(norm_err or "Image normalization failed.")
        if normalized_path != path:
            _unlink_quietly(path)
            path = normalized_path
            size_bytes = path.stat().st_size
        if validate_decode:
            decode_error = await _run_encode_on_cpu_executor(
                _validate_raster_image_decodable, path,
                _VISION_MAX_VALIDATED_FRAME_COUNT, _VISION_MAX_VALIDATED_AGGREGATE_PIXELS)
            if decode_error:
                raise _ImagePrepError(decode_error)
        if region is not None:
            cropped_path, cropped_mime, crop_err = await asyncio.to_thread(
                _crop_image_region, path, region, offset_out=crop_offset)
            if crop_err or cropped_path is None:
                raise _ImagePrepError(crop_err or "Region crop failed.")
            _unlink_quietly(path)
            path, mime, size_bytes = cropped_path, cropped_mime, cropped_path.stat().st_size
    except BaseException:
        _unlink_quietly(path)
        raise
    return _PreparedImage(path, mime, size_bytes, crop_offset)


def _too_large_message(image_data_url: str) -> str:
    return (
        f"Image too large for vision API: base64 payload is {len(image_data_url) / (1024 * 1024):.1f} MB "
        f"(limit {_MAX_BASE64_BYTES / (1024 * 1024):.0f} MB) even after resizing. Run `hermes pm repair` "
        f"to restore Pillow for auto-resize, or compress the image manually.")


async def _resize_prepared(prepared: _PreparedImage, scale_info: dict, **kwargs) -> str:
    """Run :func:`_resize_image_for_vision` on the CPU executor for a prepared image."""
    return await _run_encode_on_cpu_executor(
        _resize_image_for_vision, prepared.path, mime_type=prepared.mime, scale_out=scale_info, **kwargs,
    )


async def _vision_analyze_native(
    image_url: str, question: str, task_id: Optional[str] = None, region: Optional[list] = None,
) -> Any:
    """Fast path for vision-capable main models: a ``_multimodal`` envelope dict on success,
    or a JSON error string (the normal tool-result contract) on failure."""
    if not isinstance(image_url, str) or not image_url.strip():
        return tool_error("image_url is required", success=False)
    if "\x00" in image_url:
        return tool_error("Invalid image source: path contains null byte.", success=False)
    stripped_url = image_url.strip()
    if not stripped_url.lower().startswith(("http://", "https://", "data:")):
        if nt_err := get_nt_namespace_error(_parse_file_uri(stripped_url), verb="Read"):
            return tool_error(nt_err, success=False)
    already_native = _native_turn_duplicate(image_url, region)
    if already_native is not None:
        return already_native
    # A cap > 0 RESERVES the slot here (atomic check-and-count); released below if no embed happens.
    refusal, reserved_key = _reserve_embed(image_url)
    if refusal is not None:
        return refusal
    prepared: Optional[_PreparedImage] = None
    embedded = False
    try:
        if _tool_context.is_interrupted():
            return tool_error("Interrupted", success=False)
        try:
            prepared = await _prepare_image(image_url, task_id, region, validate_decode=True)
        except _ImagePrepError as exc:
            return tool_error(str(exc), success=False)
        image_data_url = await _run_encode_on_cpu_executor(
            _image_to_base64_data_url, prepared.path, mime_type=prepared.mime)
        # Proactive embed cap: this image is re-sent on every later turn, so resize DOWN to the
        # history-reuse target whenever the byte or long-edge cap is exceeded, not just at 20 MB.
        _scale_info: dict = {}
        # Anthropic still rejects >5 MB / >8000px with a non-retryable 400, but those are one-shot viewing
        # limits — history embeds are sized smaller so repeated vision_analyze turns don't blow the context
        # (#92699).
        embed_target_bytes = _resolve_embed_target_bytes()
        _over_dims = await _run_encode_on_cpu_executor(
            _image_exceeds_dimension, prepared.path, _EMBED_MAX_DIMENSION)
        if len(image_data_url) > embed_target_bytes or _over_dims:
            image_data_url = await _resize_prepared(
                prepared, _scale_info,
                max_base64_bytes=embed_target_bytes, max_dimension=_EMBED_MAX_DIMENSION, force_jpeg=True)
            # Reject rather than embed a session-wedging payload.
            if len(image_data_url) > _MAX_BASE64_BYTES:
                return tool_error(_too_large_message(image_data_url), success=False)
        embedded = True
        if reserved_key is None:
            _record_embed(image_url)
        return _build_native_vision_tool_result(
            image_url=image_url, question=question, image_data_url=image_data_url,
            image_size_bytes=prepared.size_bytes,
            scale_note=_build_scale_note(_scale_info or None, prepared.crop_offset or None))
    except Exception as exc:
        logger.warning("Native vision fast path failed: %s", exc)
        return tool_error(f"Native vision failed: {exc}", success=False)
    finally:
        if reserved_key is not None and not embedded:
            _release_embed_key(reserved_key)
        # Only delete temp files we created — never user-provided paths.
        if prepared is not None:
            _unlink_quietly(prepared.path)


def _aux_call_kwargs(messages: list, model: Optional[str], default_timeout: float, *,
                     min_timeout: Optional[float] = None) -> dict:
    """``async_call_llm`` kwargs with ``auxiliary.vision.timeout`` / ``.temperature`` from config.
    Local vision models (llama.cpp, ollama) can take well over 30s, hence generous defaults
    (temperature 0.1); ``min_timeout`` lets video enforce a floor."""
    timeout, temperature = default_timeout, 0.1
    try:
        _vision_cfg = _cfg_auxiliary("vision", default={}) or {}
        if _vision_cfg.get("timeout") is not None:
            timeout = max(float(_vision_cfg["timeout"]), float("-inf") if min_timeout is None else min_timeout)
        if _vision_cfg.get("temperature") is not None:
            temperature = float(_vision_cfg["temperature"])
    except Exception:
        pass
    return {"task": "vision", "messages": messages, "temperature": temperature, "timeout": timeout,
            **({"model": model} if model else {})}


def _media_messages(user_prompt: str, part_type: str, data_url: str) -> list:
    """Single user message: text + one ``image_url``/``video_url`` data-URL part."""
    return [{"role": "user", "content": [
        {"type": "text", "text": user_prompt}, {"type": part_type, part_type: {"url": data_url}}]}]


# Aux-LLM error classification: first matching hint set wins (billing → capability → size/format).
_BILLING_HINTS = ("402", "insufficient", "payment required", "credits", "billing")
_IMAGE_ERROR_RULES = (
    (_BILLING_HINTS,
     "Insufficient credits or payment required. Please top up your "
     "API provider account and try again. Error: {e}"),
    (("does not support", "not support image", "content_policy", "multimodal",
      "unrecognized request argument", "image input"),
     "{model} does not support vision or our request was not "
     "accepted by the server. Error: {e}"),
    (("invalid_request", "image_url"),
     "The vision API rejected the image. This can happen when the "
     "image is in an unsupported format, corrupted, or still too "
     "large after auto-resize. Try a smaller JPEG/PNG and retry. "
     "Error: {e}"),
)
_VIDEO_ERROR_RULES = (
    (_BILLING_HINTS, _IMAGE_ERROR_RULES[0][1]),
    (("does not support", "not support video", "content_policy", "multimodal",
      "unrecognized request argument", "video input", "video_url"),
     "The model does not support video analysis or the request was "
     "rejected. Ensure you're using a video-capable model "
     "(e.g. google/gemini-2.5-flash). Error: {e}"),
    (_SIZE_ERROR_HINTS,
     "The video is too large for the API. Try compressing or trimming "
     "the video (max ~50 MB). Error: {e}"),
)
# kind -> (debug tool name, error rules)
_ANALYSIS_KINDS = {
    "image": ("vision_analyze_tool", _IMAGE_ERROR_RULES),
    "video": ("video_analyze_tool", _VIDEO_ERROR_RULES)}


def _debug_call_data(kind: str, source: str, user_prompt: str, model) -> dict:
    prompt = user_prompt[:200] + "..." if len(user_prompt) > 200 else user_prompt
    return {
        "parameters": {f"{kind}_url": source, "user_prompt": prompt, "model": model},
        "error": None, "success": False, "analysis_length": 0, "model_used": model, f"{kind}_size_bytes": 0}


async def _call_vision_llm(call_kwargs: dict, empty_log: str, response=None):
    """Aux vision LLM analysis text, retrying once on empty content (reasoning-only response).
    ``response``: an already-made first call (the image path handles size-error retries itself)."""
    _load_auxiliary_client()
    if response is None:
        response = await async_call_llm(**call_kwargs)
    analysis = extract_content_or_reasoning(response)
    if not analysis:
        logger.warning(empty_log)
        analysis = extract_content_or_reasoning(await async_call_llm(**call_kwargs))
    return analysis


async def _run_analysis(
    kind: str, source: str, user_prompt: str, model: Optional[str],
    stage: Callable[[str, dict, list], Awaitable[tuple]]) -> str:
    """Aux-LLM analysis skeleton for image/video: interrupt check → ``stage`` → JSON result.

    ``stage(user_prompt, debug_call_data, temp_paths)`` returns ``(analysis, scale_note)``; temp
    files it appends to ``temp_paths`` are deleted in ``finally``. Returns JSON
    ``{"success": bool, "analysis": str}`` (``analysis`` carries the error explanation on failure).
    """
    tool_name, rules = _ANALYSIS_KINDS[kind]
    if not isinstance(user_prompt, str):
        user_prompt = str(user_prompt) if user_prompt is not None else ""
    debug_call_data = _debug_call_data(kind, source, user_prompt, model)
    temp_paths: list = []

    def finish(result: dict) -> str:
        _debug.log_call(tool_name, debug_call_data)
        _debug.save()
        return json.dumps(result, indent=2, ensure_ascii=False)

    try:
        if _tool_context.is_interrupted():
            return tool_error("Interrupted", success=False)
        logger.info("Analyzing %s: %s", kind, source[:60])
        logger.info("User prompt: %s", user_prompt[:100])
        analysis, scale_note = await stage(user_prompt, debug_call_data, temp_paths)
        analysis_length = len(analysis) if analysis else 0
        logger.info("%s analysis completed (%s characters)", kind.capitalize(), analysis_length)
        analysis = analysis or f"There was a problem with the request and the {kind} could not be analyzed."
        result = {"success": True, "analysis": f"[{scale_note}] {analysis}" if scale_note else analysis}
        if scale_note:
            result["scale_note"] = scale_note
        debug_call_data.update(success=True, analysis_length=analysis_length)
        return finish(result)
    except Exception as e:
        error_msg = f"Error analyzing {kind}: {e!s}"
        logger.error("%s", error_msg, exc_info=True)
        err_str = str(e).lower()
        template = next(
            (tpl for hints, tpl in rules if any(hint in err_str for hint in hints)),
            f"There was a problem with the request and the {kind} could not be analyzed. Error: {{e}}")
        analysis = template.format(e=e, model=model)
        debug_call_data["error"] = error_msg
        failure = {"success": False, "error": error_msg, "analysis": analysis}
        # A provider failure after a successful read does not invalidate the image path.
        if (isinstance(e, _ImageSourceError) and os.path.isabs(source)
                and not to_agent_visible_cache_path(source, host_spill=True)):
            failure["source_unavailable"] = True
        return finish(failure)
    finally:
        for path in temp_paths:
            if path and path.exists():
                try:
                    path.unlink()
                    logger.debug("Cleaned up temporary %s file", kind)
                except Exception as cleanup_error:
                    logger.warning("Could not delete temporary file: %s", cleanup_error, exc_info=True)


async def vision_analyze_tool(
    image_url: str, user_prompt: str, model: str | None = None,
    task_id: Optional[str] = None, region: Optional[list] = None) -> str:
    """Describe an image (URL, local path, data: URL) with the auxiliary vision LLM. ``user_prompt``
    is pre-formatted by the caller. Temp images live under $HERMES_HOME/cache/vision/."""
    async def stage(prompt: str, debug_call_data: dict, temp_paths: list) -> tuple:
        prepared = await _prepare_image(image_url, task_id, region, validate_decode=False)
        temp_paths.append(prepared.path)
        logger.info("Image ready (%.1f KB)", prepared.size_bytes / 1024)
        # Send at full resolution first; on a size rejection, downscale and retry.
        logger.info("Converting image to base64...")
        image_data_url = await _run_encode_on_cpu_executor(
            _image_to_base64_data_url, prepared.path, mime_type=prepared.mime)
        logger.info("Image converted to base64 (%.1f KB)", len(image_data_url) / 1024)
        _scale_info: dict = {}
        if len(image_data_url) > _MAX_BASE64_BYTES:
            image_data_url = await _resize_prepared(prepared, _scale_info)
            if len(image_data_url) > _MAX_BASE64_BYTES:
                raise ValueError(_too_large_message(image_data_url))
        debug_call_data["image_size_bytes"] = prepared.size_bytes
        messages = _media_messages(prompt, "image_url", image_data_url)
        logger.info("Processing image with vision model...")
        call_kwargs = _aux_call_kwargs(messages, model, 120.0)
        _load_auxiliary_client()
        try:
            response = await async_call_llm(**call_kwargs)
        except Exception as _api_err:
            if not (_is_image_size_error(_api_err) and len(image_data_url) > _RESIZE_TARGET_BYTES):
                raise
            logger.info(
                "API rejected image (%.1f MB, likely too large); auto-resizing to ~%.0f MB and retrying...",
                len(image_data_url) / (1024 * 1024), _RESIZE_TARGET_BYTES / (1024 * 1024))
            image_data_url = await _resize_prepared(prepared, _scale_info)
            messages[0]["content"][1]["image_url"]["url"] = image_data_url
            response = await async_call_llm(**call_kwargs)
        analysis = await _call_vision_llm(
            call_kwargs, "Vision LLM returned empty content, retrying once", response)
        return analysis, _build_scale_note(_scale_info or None, prepared.crop_offset or None)
    return await _run_analysis("image", image_url, user_prompt, model, stage)


def _has_aux_vision_client() -> bool:
    """True when ``call_llm(task="vision")`` could resolve a client.

    Mirrors its fallback chain: explicit ``auxiliary.vision.provider``, then auto (main
    provider → openrouter → nous) — without the auto step the tool would vanish whenever
    the explicit name was unresolvable. Probe mode skips real SDK client construction.

    See #31179.
    """
    from agent.auxiliary_client import aux_probe_mode, resolve_vision_provider_client
    # No blanket except: a resolver crash must reach the registry, which logs it with a
    # traceback; a swallowed exception reads as "no vision backend configured" (#87950).
    with aux_probe_mode():
        return (
            resolve_vision_provider_client()[1] is not None
            or resolve_vision_provider_client(provider="auto")[1] is not None
        )


def check_video_requirements() -> bool:
    """Video gate (``video_analyze``): an aux vision client OR the native video fast path (#47149 parity)."""
    return _should_use_native_video_fast_path() or _has_aux_vision_client()


def check_vision_requirements() -> bool:
    """Image gate (``vision_analyze``): an aux vision client OR the native fast
    path. The handler attaches pixels straight to a vision-capable main model, so a main model on a
    provider the aux resolver does not know (OAuth, local vLLM) must not hide a working tool (#47149).
    """
    return _should_use_native_vision_fast_path() or _has_aux_vision_client()


from tools.registry import registry, tool_error

VISION_ANALYZE_SCHEMA = {
    "name": "vision_analyze",
    # Routing mechanics are deliberately absent (the route is automatic and the
    # native result says so itself); region keeps its pre-effect guidance — a
    # model that doesn't know crops keep full resolution never zooms.
    "description": (
        # Dieted (#95681): routing mechanics (native attach vs aux-model text fallback) removed — the route
        # is automatic and the native path's own tool result says "you can see it natively now"; the schema
        # doesn't need to predict plumbing.
        "Load an image into the conversation so you can see it. Call it "
        "any time the user references an image — then answer from what "
        "you see."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "image_url": {
                "type": "string",
                "description": "Image URL (http/https), local file path, or data: URL to load."
            },
            "question": {
                "type": "string",
                "description": "Your question or request about the image."
            },
            "region": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 4,
                "maxItems": 4,
                "description": (
                    "Optional [x1, y1, x2, y2] crop in ORIGINAL-image pixel "
                    "coordinates, applied before any downscaling — the crop "
                    "keeps full resolution. Load the full image first, then "
                    "re-call with a region to zoom into small text or fine "
                    "detail."
                )
            }
        },
        "required": ["image_url", "question"]
    }
}


def _configured_aux_model(sections: tuple, env_vars: tuple) -> Optional[str]:
    """First non-empty ``auxiliary.<section>.model`` from config.yaml, else the first non-empty
    env var (legacy override), else None."""
    for section in sections:
        _vmodel = _cfg_auxiliary(section, "model")
        if _vmodel:
            if str(_vmodel).strip():
                return str(_vmodel).strip()
            break
    return next((v for v in (os.getenv(e, "").strip() for e in env_vars) if v), None)


async def _handle_vision_analyze(args: dict[str, Any], **kw: Any) -> str:
    image_url, question, region = args.get("image_url", ""), args.get("question", ""), args.get("region")
    task_id = kw.get("task_id")
    # No concurrency gate around the whole analysis — the CPU burst is bounded inside the
    # encode/resize step, so multi-image fan-out keeps full request concurrency.
    if _should_use_native_vision_fast_path():
        logger.info("vision_analyze: native fast path")
        return await _vision_analyze_native(image_url, question, task_id=task_id, region=region)

    # Legacy path: aux LLM describes the image and we return its text.
    full_prompt = (
        "Fully describe and explain everything about this image, then answer the "
        f"following question:\n\n{question}")
    model = _configured_aux_model(("vision",), ("AUXILIARY_VISION_MODEL",))
    return await vision_analyze_tool(image_url, full_prompt, model, task_id=task_id, region=region)


registry.register(
    name="vision_analyze",
    toolset="vision",
    schema=VISION_ANALYZE_SCHEMA,
    handler=_handle_vision_analyze,
    check_fn=check_vision_requirements,
    is_async=True,
    emoji="👁️",
    self_checked_args=("question",))  # the native-image route loads the image without one


# --- video_analyze --------------------------------------------------------
# Extension → MIME.
_VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/mov",
    ".avi": "video/avi",
    ".mkv": "video/x-matroska",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
}
_AUDIO_MIME_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".m4a": "audio/mp4",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}

_MAX_VIDEO_BASE64_BYTES = 50 * 1024 * 1024  # 50 MB hard cap (one-shot aux path)
_MAX_NATIVE_VIDEO_BASE64_BYTES = 20 * 1024 * 1024  # 20 MB cap for multi-turn history embeds
_VIDEO_SIZE_WARN_BYTES = 20 * 1024 * 1024
_HTML_OR_TEXT_PREFIXES = (b"<!doctype", b"<html", b"<head", b"<body", b"<?xml", b"{", b"[")
_ISO_BMFF_ATOMS = (b"ftyp", b"moov", b"mdat", b"wide", b"free")
_VIDEO_MAGIC_PREFIXES = (
    b"\x1a\x45\xdf\xa3",                  # WebM / Matroska (MKV)
    b"\x00\x00\x01\xba",                  # MPEG-PS
    b"\x00\x00\x01\xb3",                  # MPEG-1/2
    b"FLV\x01",                           # FLV
    b"OggS",                              # Ogg
    b"\x30\x26\xb2\x75\x8e\x66\xcf\x11",  # WMV / ASF
)


def _has_video_container_magic(head: bytes) -> bool:
    if len(head) >= 12 and head[4:8] in _ISO_BMFF_ATOMS:
        return True
    if head.startswith(_VIDEO_MAGIC_PREFIXES):
        return True
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return True
    return len(head) >= 189 and head[0] == 0x47 and head[188] == 0x47


def _parse_file_uri(raw: str) -> str:
    """Convert a ``file://`` URI (including percent-encoding, ``localhost``, Windows drive paths) to a local path."""
    if not raw.lower().startswith("file://"):
        return raw
    parsed = urlparse(raw)
    path = url2pathname(unquote(parsed.path))
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return f"//{parsed.netloc}{path}"
    return path


def _validate_video_header_bytes(
    head: bytes, size: int, *, strict_container: bool = False, is_audio: bool = False,
) -> Optional[str]:
    if is_audio:
        if size == 0 or (strict_container and size < 4):
            return f"Audio file is empty or truncated ({size} bytes)."
        if head.lstrip()[:32].lower().startswith(_HTML_OR_TEXT_PREFIXES):
            return (
                "The audio source returned an HTML/text webpage rather than a direct audio file. "
                "Provide a direct audio file URL (.mp3/.wav/.m4a/.ogg) or a local file path."
            )
        if strict_container and not is_valid_audio_bytes(head):
            return (
                "Audio file does not have a recognized audio container header "
                "(expected MP3/WAV/OGG/OPUS/FLAC/AAC/M4A/AIFF). Refusing to embed corrupted or non-audio data."
            )
        return None
    if size == 0 or (strict_container and size < 12):
        return f"Video file is empty or truncated ({size} bytes)."
    if head.lstrip()[:32].lower().startswith(_HTML_OR_TEXT_PREFIXES):
        return (
            "The video source returned an HTML/text webpage rather than a direct video file. "
            "Provide a direct video file URL (.mp4/.webm/.mov) or a local file path "
            "(public YouTube URLs are supported directly on native Gemini 3+ routes)."
        )
    if strict_container and not _has_video_container_magic(head):
        return (
            "Video file does not have a recognized video container header "
            "(expected MP4/MOV/WebM/MKV/AVI/MPEG/FLV/Ogg/WMV). Refusing to embed corrupted or non-video data."
        )
    return None


def _open_regular_video_nofollow(resolved: Path) -> tuple[Optional[int], Optional[os.stat_result], Optional[str]]:
    """Open *resolved* as a regular file without following symlinks or blocking on FIFOs."""
    has_nofollow = hasattr(os, "O_NOFOLLOW")
    lst = None
    if not has_nofollow:
        try:
            lst = os.lstat(str(resolved))
        except OSError as exc:
            return None, None, f"Could not stat video file: {exc}"
        if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
            return None, None, "Video source is not a regular file."
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(str(resolved), flags)
    except OSError as exc:
        return None, None, f"Could not open video file: {exc}"
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None, None, "Video source is not a regular file."
        if lst is not None and (
            (lst.st_ino and st.st_ino != lst.st_ino) or (lst.st_dev and st.st_dev != lst.st_dev)
        ):
            os.close(fd)
            return None, None, "Video source changed concurrently during open."
        return fd, st, None
    except OSError as exc:
        try:
            os.close(fd)
        except OSError:
            pass
        return None, None, f"Could not read video file: {exc}"


def _read_and_encode_video_bounded(
    video_path: Path,
    mime_type: str,
    *,
    max_raw_bytes: int,
    max_base64_bytes: int,
    strict_container: bool = False,
    check_file_safety: bool = True,
    is_audio: bool = False,
) -> tuple[int, Optional[str], Optional[str]]:
    """TOCTOU-safe single-fd bounded read, magic-byte validation, and base64 data-URL encoding.

    Resolves the path, enforces ``raise_if_read_blocked`` on the canonical path, opens once with
    ``O_NOFOLLOW`` + ``O_NONBLOCK`` (rejecting concurrent symlink swaps and FIFOs), checks ``fstat``
    regular-file + byte cap, reads at most ``max_raw_bytes + 1`` bytes, validates magic bytes on the
    in-memory buffer, and encodes from that same validated buffer. Returns ``(size_bytes, data_url_or_none, error_or_none)``.
    """
    media_label = "Audio" if is_audio else "Video"
    raw_path_str = str(video_path)
    if "\x00" in raw_path_str:
        return 0, None, f"Invalid {media_label.lower()} source: path contains null byte."
    if check_file_safety:
        if nt_err := get_nt_namespace_error(raw_path_str, verb="Read"):
            return 0, None, nt_err
    try:
        resolved = video_path.resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        return 0, None, f"Could not resolve {media_label.lower()} file: {exc}"
    if check_file_safety:
        try:
            raise_if_read_blocked(str(resolved))
        except (PermissionError, ValueError) as exc:
            return 0, None, str(exc)
    fd, st, open_err = _open_regular_video_nofollow(resolved)
    if fd is None or st is None:
        return 0, None, open_err or f"Could not open {media_label.lower()} file."
    try:
        if st.st_size > max_raw_bytes:
            return st.st_size, None, (
                f"{media_label} too large for API: file is {st.st_size / (1024 * 1024):.1f} MB "
                f"(base64 limit {max_base64_bytes / (1024 * 1024):.0f} MB). "
                f"Compress or trim the {media_label.lower()} and retry."
            )
        chunks: list[bytes] = []
        total = 0
        limit = max_raw_bytes + 1
        with os.fdopen(fd, "rb") as fh:
            fd = -1  # owned by fh now
            while total < limit:
                chunk = fh.read(min(1024 * 1024, limit - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
    except OSError as exc:
        return 0, None, f"Could not read {media_label.lower()} file: {exc}"
    finally:
        if fd >= 0:
            os.close(fd)
    if total > max_raw_bytes:
        return total, None, (
            f"{media_label} too large for API: file exceeds {max_raw_bytes / (1024 * 1024):.1f} MB "
            f"(base64 limit {max_base64_bytes / (1024 * 1024):.0f} MB). "
            f"Compress or trim the {media_label.lower()} and retry."
        )
    raw = b"".join(chunks)
    if err := _validate_video_header_bytes(
        raw[:512], len(raw), strict_container=strict_container, is_audio=is_audio
    ):
        return len(raw), None, err
    data_url = f"data:{mime_type};base64,{base64.b64encode(raw).decode('ascii')}"
    if len(data_url) > max_base64_bytes:
        return len(raw), None, (
            f"{media_label} too large for API: base64 payload is {len(data_url) / (1024 * 1024):.1f} MB "
            f"(limit {max_base64_bytes / (1024 * 1024):.0f} MB). "
            f"Compress or trim the {media_label.lower()} and retry."
        )
    return len(raw), data_url, None


def _detect_video_mime_type(video_path: Path) -> Optional[str]:
    """Video MIME type from extension, or None if unsupported."""
    return _VIDEO_MIME_TYPES.get(video_path.suffix.lower())


def _detect_audio_mime_type(audio_path: Path) -> Optional[str]:
    """Audio MIME type from extension, or None if unsupported."""
    return _AUDIO_MIME_TYPES.get(audio_path.suffix.lower())


def _detect_video_or_audio_mime_type(media_path: Path) -> tuple[Optional[str], bool]:
    """Return ``(mime, is_audio)`` from extension, or ``(None, False)`` if unsupported."""
    suffix = media_path.suffix.lower()
    if video_mime := _VIDEO_MIME_TYPES.get(suffix):
        return video_mime, False
    if audio_mime := _AUDIO_MIME_TYPES.get(suffix):
        return audio_mime, True
    return None, False


def _is_audio_source_hint(source: str) -> bool:
    """True when *source*'s path/URL suffix is in ``_AUDIO_MIME_TYPES``."""
    raw = (source or "").strip()
    if not raw:
        return False
    path_part = urlparse(raw).path if raw.lower().startswith(("http://", "https://")) else _parse_file_uri(raw)
    return Path(path_part).suffix.lower() in _AUDIO_MIME_TYPES


def _unsupported_video_format(suffix: str) -> str:
    supported = ", ".join(sorted((*_VIDEO_MIME_TYPES.keys(), *_AUDIO_MIME_TYPES.keys())))
    return f"Unsupported video format: '{suffix}'. Supported: {supported}"


def _video_to_base64_data_url(video_path: Path, mime_type: Optional[str] = None) -> str:
    mime = mime_type or _detect_video_mime_type(video_path) or "video/mp4"
    return f"data:{mime};base64,{base64.b64encode(video_path.read_bytes()).decode('ascii')}"


async def _materialize_video(
    video_url: str, task_id: Optional[str], temp_paths: list, *, max_bytes: int = _MAX_VIDEO_BASE64_BYTES,
) -> Path:
    """Local video path for a terminal-backend path, local file, or HTTP(S) URL. Only files created
    here are appended to ``temp_paths`` — never user-provided paths. Terminal-backend reads use the
    shared media resolver with ``permitted=("video",)`` — the exact pipeline vision_analyze uses
    (media-cache host reads, bounded in-sandbox exec-read, credential-read guard, ingest cap)."""
    from tools.image_source import (
        ImageResolutionError, ResolveContext, _is_local_terminal_backend, local_source_spelling,
        resolve_image_source,
    )
    if not _tool_context.host_feature_enabled("media_processing"):
        raise ValueError("Video processing is not available to a hosted agent.")  # it would cache here
    video_url = (video_url or "").strip()
    if "\x00" in video_url:
        raise ValueError("Invalid video source: path contains null byte.")
    lowered = video_url.lower()
    if lowered.startswith("data:"):
        raise ValueError(
            "Inline data: URLs are not supported as video_url inputs; "
            "provide a local file path, a direct HTTP/HTTPS video URL, or a public YouTube URL."
        )
    source = _parse_file_uri(video_url)
    path_like = bool(lowered) and not lowered.startswith(("http://", "https://", "data:"))
    if not _is_local_terminal_backend() and path_like:
        logger.info("Reading video/audio source via terminal backend")
        logger.debug("Reading video/audio source via terminal backend: %s", video_url)
        suffix = Path(source).suffix.lower()
        if suffix not in _VIDEO_MIME_TYPES and suffix not in _AUDIO_MIME_TYPES:
            raise ValueError(_unsupported_video_format(suffix))
        try:
            resolved = await resolve_image_source(
                video_url, ResolveContext(task_id=task_id), permitted=("video", "audio"))
        except ImageResolutionError as exc:
            raise ValueError(f"Could not read media from terminal backend: {exc}") from exc
        temp_dir = _secure_cache_dir("cache/video", "temp_video_files")
        path = temp_dir / f"terminal_video_{uuid.uuid4()}{suffix}"
        temp_paths.append(path)
        await asyncio.to_thread(_write_private_bytes, path, resolved.data)
        return path
    if path_like:
        # Check NT-namespace / read-blocked paths BEFORE touching the filesystem (prevents
        # Windows \\?\UNC\... SMB authentication leaks via exists()/is_file()).
        raise_if_read_blocked(source)
        local_path = Path(await asyncio.to_thread(lambda s: local_source_spelling(os.path.expanduser(s)), source))
        if await asyncio.to_thread(local_path.is_file):
            raise_if_read_blocked(str(local_path))
            logger.info("Using local video file")
            logger.debug("Using local video file: %s", video_url)
            return local_path
    if await _validate_image_url_async(video_url):
        blocked = check_website_access(video_url)
        if blocked:
            raise PermissionError(blocked["message"])
        # Hardened here rather than inside _download_media: that helper takes
        # a caller-supplied destination (tools/image_source.py hands its
        # sibling a /tmp NamedTemporaryFile it owns the mode of), and
        # chmod-ing an arbitrary caller's parent to 0700 would be a
        # destructive side effect on a path Hermes does not own.
        temp_dir = _secure_cache_dir("cache/video", "temp_video_files")
        url_suffix = Path(urlparse(video_url).path).suffix.lower()
        dl_suffix = (
            url_suffix
            if (url_suffix in _VIDEO_MIME_TYPES or url_suffix in _AUDIO_MIME_TYPES)
            else ".mp4"
        )
        path = temp_dir / f"temp_video_{uuid.uuid4()}{dl_suffix}"
        temp_paths.append(path)
        # Video downloads retry every failure class (legacy behavior).
        await _download_media(
            video_url, path, 3, media_label="Video", accept="video/*,audio/*,*/*;q=0.8",
            max_bytes=max_bytes, timeout=60.0, retry_all=True)
        return path
    raise ValueError("Invalid video source. Provide an HTTP/HTTPS URL or a valid local file path.")


async def video_analyze_tool(
    video_url: str, user_prompt: str, model: str | None = None, task_id: Optional[str] = None) -> str:
    """Analyze a video or audio file via multimodal LLM. Returns JSON {success, analysis}."""
    async def stage(prompt: str, debug_call_data: dict, temp_paths: list) -> tuple:
        temp_video_path = await _materialize_video(video_url, task_id, temp_paths)
        detected_mime, is_audio = _detect_video_or_audio_mime_type(temp_video_path)
        if not detected_mime:
            raise ValueError(_unsupported_video_format(temp_video_path.suffix))
        media_label = "Audio" if is_audio else "Video"
        max_raw_bytes = ((_MAX_VIDEO_BASE64_BYTES - 64) * 3) // 4
        video_size_bytes, media_data_url, err = await _run_encode_on_cpu_executor(
            _read_and_encode_video_bounded,
            temp_video_path,
            detected_mime,
            max_raw_bytes=max_raw_bytes,
            max_base64_bytes=_MAX_VIDEO_BASE64_BYTES,
            strict_container=False,
            check_file_safety=temp_video_path not in temp_paths,
            is_audio=is_audio,
        )
        if err or not media_data_url:
            raise ValueError(err or f"Could not encode {media_label.lower()} file.")
        media_size_mb = video_size_bytes / (1024 * 1024)
        logger.info("%s ready (%.1f MB)", media_label, media_size_mb)
        if video_size_bytes > _VIDEO_SIZE_WARN_BYTES:
            logger.warning("%s is %.1f MB — may be slow or rejected", media_label, media_size_mb)
        debug_call_data["video_size_bytes"] = video_size_bytes
        part_type = "audio_url" if is_audio else "video_url"
        messages = _media_messages(prompt, part_type, media_data_url)
        call_kwargs = _aux_call_kwargs(messages, model, 180.0, min_timeout=180.0)
        try:
            analysis = await _call_vision_llm(
                call_kwargs, f"Empty {media_label.lower()} response, retrying once"
            )
        except Exception as exc:
            if is_audio or not is_codex_video_unsupported_error(exc):
                raise
            return await analyze_video_via_sampled_media(
                temp_video_path, prompt, model, _call_vision_llm, _aux_call_kwargs,
            )
        return analysis, None
    return await _run_analysis("video", video_url, user_prompt, model, stage)


VIDEO_ANALYZE_SCHEMA = {
    "name": "video_analyze",
    "description": (
        "Analyze a video or audio file from a URL or local file path using a multimodal AI model. "
        "Sends the video or audio directly to a multimodal model (e.g. Gemini) for understanding — "
        "pass audio files directly without converting or wrapping them into video. "
        "Use this for video and audio files — for images, use vision_analyze instead. "
        "Supports video (mp4, webm, mov, avi, mkv, mpeg) and audio (mp3, wav, ogg, opus, flac, aac, m4a, aiff) formats. "
        "Note: large files (>20 MB) may be slow; max ~50 MB."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "video_url": {
                "type": "string",
                "description": "Video or audio URL (http/https) or local file path to analyze.",
            },
            "question": {
                "type": "string",
                "description": "Your specific question about the video or audio. The AI will describe/transcribe what happens and answer your question.",
            },
        },
        "required": ["video_url", "question"],
    },
}


def _build_native_video_tool_result(
    video_url: str,
    question: str,
    video_payload_url: str,
    *,
    video_size_bytes: int = 0,
    native_youtube: bool = False,
) -> dict[str, Any]:
    """Multimodal tool-result envelope carrying inline video or a YouTube URL for video-capable main models."""
    text_part = (
        "YouTube video attached into your context natively — you can watch and hear it directly. "
        "Use your built-in multimodal video understanding to answer the user."
        if native_youtube
        else (
            "Video loaded into your context — you can see and hear it natively now. "
            "Use your built-in multimodal video understanding to answer the user."
        )
    )
    if isinstance(question, str) and question.strip():
        text_part += f"\n\nQuestion: {question.strip()}"
    summary = (
        f"YouTube video attached natively for the main model ({video_payload_url}). Answer using built-in video understanding."
        if native_youtube
        else (
            f"Video attached natively for the main model ({video_size_bytes / (1024 * 1024):.1f} MB). "
            "Answer using built-in video understanding."
        )
    )
    meta: dict[str, Any] = {"video_url": video_url[:200], "native_video": True}
    if native_youtube:
        meta["native_youtube"] = True
    else:
        meta["size_bytes"] = video_size_bytes
    return {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": text_part},
            {"type": "video_url", "video_url": {"url": video_payload_url}},
        ],
        "text_summary": summary,
        "meta": meta,
    }


def _build_native_audio_tool_result(
    audio_url: str,
    question: str,
    audio_payload_url: str,
    *,
    audio_size_bytes: int = 0,
) -> dict[str, Any]:
    """Multimodal tool-result envelope carrying inline audio for audio-capable main models."""
    text_part = (
        "Audio loaded into your context — you can listen to it natively now. "
        "Use your built-in multimodal audio understanding to answer the user."
    )
    if isinstance(question, str) and question.strip():
        text_part += f"\n\nQuestion: {question.strip()}"
    summary = (
        f"Audio attached natively for the main model ({audio_size_bytes / (1024 * 1024):.1f} MB). "
        "Answer using built-in audio understanding."
    )
    return {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": text_part},
            {"type": "audio_url", "audio_url": {"url": audio_payload_url}},
        ],
        "text_summary": summary,
        "meta": {
            "video_url": audio_url[:200],
            "size_bytes": audio_size_bytes,
            "native_audio": True,
        },
    }


async def _video_analyze_native(
    video_url: str, question: str, task_id: Optional[str] = None,
) -> Any:
    """Fast path for video/audio-capable native Gemini main models: returns a ``_multimodal`` envelope dict."""
    if not isinstance(video_url, str) or not video_url.strip():
        return tool_error("video_url is required", success=False)
    if "\x00" in video_url:
        return tool_error("Invalid video source: path contains null byte.", success=False)
    stripped_url = video_url.strip()
    if not stripped_url.lower().startswith(("http://", "https://", "data:")):
        if nt_err := get_nt_namespace_error(_parse_file_uri(stripped_url), verb="Read"):
            return tool_error(nt_err, success=False)
    media_hint = "audio" if _is_audio_source_hint(video_url) else "video"
    refusal, reserved_key = _reserve_embed(video_url, tool_name="video_analyze", media_label=media_hint)
    if refusal is not None:
        return refusal
    temp_paths: list[Path] = []
    embedded = False
    try:
        if not _tool_context.host_feature_enabled("media_processing"):
            return tool_error("Video processing is not available to a hosted agent.", success=False)
        if yt_url := normalize_youtube_url(video_url):
            blocked = check_website_access(video_url) or check_website_access(yt_url)
            if blocked:
                return tool_error(blocked["message"], success=False)
            logger.info("video_analyze: native YouTube fast path")
            logger.debug("video_analyze: native YouTube target=%s", yt_url)
            embedded = True
            if reserved_key is None:
                _record_embed(video_url)
            return _build_native_video_tool_result(
                video_url=video_url, question=question, video_payload_url=yt_url, native_youtube=True)

        if _tool_context.is_interrupted():
            return tool_error("Interrupted", success=False)
        max_raw_bytes = max(((_MAX_NATIVE_VIDEO_BASE64_BYTES - 64) * 3) // 4, 0)
        temp_video_path = await _materialize_video(video_url, task_id, temp_paths, max_bytes=max_raw_bytes)
        detected_mime, is_audio = _detect_video_or_audio_mime_type(temp_video_path)
        if not detected_mime:
            return tool_error(_unsupported_video_format(temp_video_path.suffix), success=False)
        media_label = "audio" if is_audio else "video"
        video_size_bytes, media_data_url, err = await _run_encode_on_cpu_executor(
            _read_and_encode_video_bounded,
            temp_video_path,
            detected_mime,
            max_raw_bytes=max_raw_bytes,
            max_base64_bytes=_MAX_NATIVE_VIDEO_BASE64_BYTES,
            strict_container=True,
            check_file_safety=temp_video_path not in temp_paths,
            is_audio=is_audio,
        )
        if err or not media_data_url:
            logger.warning("video_analyze: native %s rejected (%s)", media_label, err)
            return tool_error(err or f"Native {media_label} encoding failed.", success=False)
        media_size_mb = video_size_bytes / (1024 * 1024)
        logger.info("video_analyze: native inline %s ready (%.1f MB, %s)", media_label, media_size_mb, detected_mime)
        embedded = True
        if reserved_key is None:
            _record_embed(video_url)
        if is_audio:
            return _build_native_audio_tool_result(
                audio_url=video_url, question=question, audio_payload_url=media_data_url,
                audio_size_bytes=video_size_bytes)
        return _build_native_video_tool_result(
            video_url=video_url, question=question, video_payload_url=media_data_url,
            video_size_bytes=video_size_bytes)
    except (OSError, ValueError, PermissionError, httpx.HTTPError) as exc:
        logger.warning("Native video fast path failed: %s", exc)
        return tool_error(f"Native video failed: {exc}", success=False)
    finally:
        if reserved_key is not None and not embedded:
            _release_embed_key(reserved_key)
        for path in temp_paths:
            _unlink_quietly(path)


async def _handle_video_analyze(args: dict[str, Any], **kw: Any) -> Any:
    video_url, question = args.get("video_url", ""), args.get("question", "")
    task_id = kw.get("task_id")
    is_audio = _is_audio_source_hint(video_url)
    use_native = await asyncio.to_thread(
        _should_use_native_audio_fast_path if is_audio else _should_use_native_video_fast_path
    )
    if use_native:
        logger.info("video_analyze: native %s fast path", "audio" if is_audio else "video")
        return await _video_analyze_native(video_url, question, task_id=task_id)
    if is_audio:
        full_prompt = (
            "Fully listen to and analyze this audio, including speech/transcription, "
            "tone, music, sound effects, and timing. Then answer the following question:"
            f"\n\n{question}"
        )
    else:
        full_prompt = (
            "Fully describe and explain everything happening in this video, "
            "including visual content, motion, audio cues, text overlays, and scene "
            f"transitions. Then answer the following question:\n\n{question}"
        )
    model = _configured_aux_model(("video", "vision"), ("AUXILIARY_VIDEO_MODEL", "AUXILIARY_VISION_MODEL"))
    return await video_analyze_tool(video_url, full_prompt, model, task_id=task_id)


registry.register(
    name="video_analyze",
    toolset="video",
    schema=VIDEO_ANALYZE_SCHEMA,
    handler=_handle_video_analyze,
    check_fn=check_video_requirements,
    is_async=True,
    emoji="🎬",
    self_checked_args=("question",))
