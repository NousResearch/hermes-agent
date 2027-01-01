"""Image generation provider ABC.

Providers register via ``PluginContext.register_image_gen_provider()`` (from
``<repo>/plugins/image_gen/<name>/`` or ``~/.hermes/plugins/image_gen/<name>/``);
the one selected by ``image_gen.provider`` services every ``image_generate`` call.
One tool covers text-to-image and editing: ``image_url`` / ``reference_image_urls``
route to the provider's edit endpoint, otherwise text-to-image. Mirrors
``agent/video_gen_provider.py``. Response dicts come from :func:`success_response`
/ :func:`error_response` (``success, image, model, prompt, aspect_ratio, modality,
provider`` + ``error, error_type`` on failure).
"""

from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent import provider_media
from agent.provider_base import CatalogProviderBase

logger = logging.getLogger(__name__)


VALID_ASPECT_RATIOS: tuple[str, ...] = ("landscape", "square", "portrait")
DEFAULT_ASPECT_RATIO = "landscape"
"""The aspect ratio used when a request names none or an unknown one."""


class ImageGenProvider(CatalogProviderBase):
    """Abstract base class for an image generation backend. Subclasses implement
    :attr:`name` and :meth:`generate`; ``list_models`` entries may add
    ``speed`` / ``strengths`` / ``price`` for the picker."""

    def capabilities(self) -> dict[str, Any]:
        """``modalities`` (``"text"`` and/or ``"image"``) and ``max_reference_images``; optionally
        ``supports_upscale`` (bool), ``creative_controls`` (names from the tool's creative-control
        vocabulary: ``creativity``, ``intensity``, ``complexity``, ``movement``, ``thinking``,
        ``resolution``) and
        ``source_image_role`` (``"style"`` when image inputs set the look and are not edited). Surfaced in the
        dynamic tool schema so the model knows when ``image_url`` / ``upscale`` / each control is
        honored, and only declared controls are passed to :meth:`generate`; the text-only default
        keeps non-overriding providers backward compatible."""
        return {"modalities": ["text"], "max_reference_images": 0}

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        *,
        image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate an image, or edit ``image_url`` (``reference_image_urls`` are extra
        style/composition refs, clamped to ``max_reference_images``); any source image
        routes to the edit endpoint. Return :func:`success_response` / :func:`error_response`.
        Unknown ``kwargs`` MUST be ignored (forward compat); ``upscale`` (bool) is a
        post-generation high-res pass, reported as ``upscaled: True`` in ``extra``."""


def resolve_aspect_ratio(value: Optional[str]) -> str:
    """Clamp to :data:`VALID_ASPECT_RATIOS`; invalid values coerce to landscape so
    the tool surface forgives agent mistakes instead of rejecting them."""
    v = value.strip().lower() if isinstance(value, str) else ""
    return v if v in VALID_ASPECT_RATIOS else DEFAULT_ASPECT_RATIO


def normalize_reference_images(value: Any) -> Optional[list[str]]:
    """Coerce a str or list into a clean list of non-blank strings; ``None`` when
    nothing usable remains so providers treat "no refs" as one sentinel."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return None
    return [item.strip() for item in value if isinstance(item, str) and item.strip()] or None


_GENERATED_IMAGE_KIND = f"{provider_media.GENERATED_SUBDIR}/images"
# Larger than ``save_url_image``'s cap on purpose: a refused URL still reaches the user as the bare link, while
# inline base64 is the only copy of the image, and a 4K PNG can pass 25 MB.
_MAX_INLINE_IMAGE_BYTES = 100 * 1024 * 1024


def save_b64_image(b64_data: str, *, prefix: str = "image", extension: Optional[str] = None) -> Path:
    """Decode base64 image data into ``$HERMES_HOME/cache/generated/images/``; return the path. Without an
    *extension* the file is named by what its bytes are (xAI answers in JPEG), ``png`` when unrecognised.
    Raises ``ValueError`` when the data is empty or decodes to more than 100 MB."""
    if extension is None:
        from agent.image_routing import _sniff_mime_from_base64
        fits = len(b64_data) * 3 // 4 <= _MAX_INLINE_IMAGE_BYTES + 2  # an oversize body is refused below, undecoded
        extension = _URL_IMAGE_CONTENT_TYPES.get((_sniff_mime_from_base64(b64_data) if fits else None) or "", "png")
    return provider_media.save_b64(_GENERATED_IMAGE_KIND, b64_data, prefix=prefix, extension=extension,
                                   max_bytes=_MAX_INLINE_IMAGE_BYTES, label="Image")


_URL_IMAGE_CONTENT_TYPES = {
    "image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/webp": "webp", "image/gif": "gif",
}


def save_url_image(
    url: str, *, prefix: str = "image", timeout: float = 60.0, max_bytes: int = 25 * 1024 * 1024,
) -> Path:
    """Download an (often ephemeral) image URL into ``$HERMES_HOME/cache/generated/images/``. Raises on
    network / HTTP / oversize / empty errors so callers can fall back to the bare URL."""
    return provider_media.save_url(
        _GENERATED_IMAGE_KIND, url, prefix=prefix, timeout=timeout, max_bytes=max_bytes,
        chunk_size=64 * 1024, content_types=_URL_IMAGE_CONTENT_TYPES,
        url_extensions=("png", "jpg", "jpeg", "webp", "gif"), default_extension="png",
        label="Image", empty_error="Image at {url} returned 0 bytes; refusing to cache.",
    )


def success_response(
    *,
    image: str,
    model: str,
    prompt: str,
    aspect_ratio: str,
    provider: str,
    modality: str = "text",
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Uniform success dict; ``extra`` keys are added without overriding standard ones."""
    payload: dict[str, Any] = {
        "success": True, "image": image, "model": model, "prompt": prompt,
        "aspect_ratio": aspect_ratio, "modality": modality, "provider": provider,
    }
    for k, v in (extra or {}).items():
        payload.setdefault(k, v)
    return payload


def error_response(
    *,
    error: str,
    error_type: str = "provider_error",
    provider: str = "",
    model: str = "",
    prompt: str = "",
    aspect_ratio: str = DEFAULT_ASPECT_RATIO,
) -> dict[str, Any]:
    """Build a uniform error response dict."""
    return {
        "success": False, "image": None, "error": error, "error_type": error_type,
        "model": model, "prompt": prompt, "aspect_ratio": aspect_ratio, "provider": provider,
    }
