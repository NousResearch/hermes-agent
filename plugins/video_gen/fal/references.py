"""Reference-to-video inputs for the FAL video families.

A family listed in :data:`REFERENCE_SPECS` has a reference-to-video endpoint: ``generate()`` routes there when the
caller passes reference images, videos or audio clips. Each spec records the endpoint's own field names (sent on
direct ``FAL_KEY`` calls) and two sets of per-kind limits:

* ``direct``: the endpoint's ``maxItems`` in fal's live OpenAPI schema, or the count its field description states.
* ``managed``: what the Nous tool gateway's rule for that endpoint admits. The gateway's public field is always
  ``reference_image_urls`` (it maps it to the endpoint's own field); an endpoint without a gateway rule, or a kind the
  rule does not take, has no entry, so the route refuses it rather than dropping it.

A kind absent from the active route's limits is refused with the reason, never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from urllib.parse import urlparse

KINDS = ("image", "video", "audio")
# Tool-surface argument names, which are also the managed gateway's public field names.
TOOL_KEYS = {"image": "reference_image_urls", "video": "reference_video_urls", "audio": "reference_audio_urls"}
CAPABILITY_KEYS = {"image": "max_reference_images", "video": "max_reference_videos", "audio": "max_reference_audios"}
_WAN_KEYS = TOOL_KEYS  # Wan, HappyWan and MiniMax H3 use the same names as the tool surface
_IMAGE_URLS = {"image": "image_urls"}
_SEEDANCE_KEYS = {"image": "image_urls", "video": "video_urls", "audio": "audio_urls"}


@dataclass(frozen=True)
class RefSpec:
    endpoint: str
    keys: dict[str, str]
    direct: dict[str, int]
    managed: dict[str, int] = field(default_factory=dict)
    min_images: int = 0  # the endpoint requires at least this many reference images
    max_total: Optional[int] = None  # cap on images + videos + audio together
    audio_needs_visual: bool = False  # audio references need at least one image or video reference
    managed_owned: tuple[str, ...] = ()  # managed kinds the gateway takes only as the caller's own uploads, with a duration
    overrides: dict[str, Any] = field(default_factory=dict)  # family catalog keys that differ on this endpoint


def _h3_max(endpoint: str) -> RefSpec:  # fal's H3 Max tiers: no gateway rule yet, so direct FAL only
    return RefSpec(endpoint, _WAN_KEYS, {"image": 9, "video": 3, "audio": 3}, max_total=12)


def _seedance_20(endpoint: str) -> RefSpec:  # no gateway rule yet, so direct FAL only
    return RefSpec(endpoint, _SEEDANCE_KEYS, {"image": 9, "video": 3, "audio": 3}, max_total=12, audio_needs_visual=True)


REFERENCE_SPECS: dict[str, RefSpec] = {
    # Kling O3: fal's schema publishes no maxItems; 7 is the bound the gateway rule enforces for every Kling O3 tier.
    "kling-o3": RefSpec("fal-ai/kling-video/o3/standard/reference-to-video", _IMAGE_URLS, {"image": 7}, {"image": 7}),
    "wan-3.0": RefSpec("alibaba/wan-3.0/reference-to-video", _WAN_KEYS, {"image": 10, "video": 5, "audio": 5}, {"image": 10}),
    "wan-3.0-prime": RefSpec("alibaba/wan-3.0-prime/reference-to-video", _WAN_KEYS, {"image": 10, "video": 5, "audio": 5},
                             {"image": 10}),
    # HappyWan on the managed route: audio must be the caller's own gateway uploads and needs an explicit duration
    # (hermes-portal#2734); reference video stays direct-only (the gateway cannot bound its billed input seconds).
    "happy-wan": RefSpec("alibaba/happy-wan/reference-to-video", _WAN_KEYS, {"image": 50, "video": 10, "audio": 10},
                         {"image": 50, "audio": 10}, managed_owned=("audio",)),
    "happy-wan-prime": RefSpec("alibaba/happy-wan/prime/reference-to-video", _WAN_KEYS, {"image": 50, "video": 10, "audio": 10},
                               {"image": 50, "audio": 10}, managed_owned=("audio",)),
    "minimax-h3": RefSpec("minimax/h3/reference-to-video", _WAN_KEYS, {"image": 9, "video": 3, "audio": 3}, {"image": 9}, max_total=12),
    "minimax-h3-max": _h3_max("minimax/h3-max/reference-to-video"),
    "minimax-h3-max-turbo": _h3_max("minimax/h3-max-turbo/reference-to-video"),
    # Grok's reference endpoint stops at 720p and requires at least one image.
    "grok-imagine-1.5": RefSpec("xai/grok-imagine-video/v1.5/reference-to-video", {"image": "reference_image_urls"}, {"image": 7}, {"image": 7}, min_images=1,
                                overrides={"resolutions": ("480p", "720p")}),
    "gemini-omni-flash": RefSpec("google/gemini-omni-flash/v1.1/reference-to-video", {"image": "image_urls", "video": "reference_video_urls"},
                                 {"image": 10, "video": 3}, {"image": 10}),
    # Happy Horse: the field description says 1-9 images (no maxItems in the schema); at least one is required.
    "happy-horse": RefSpec("alibaba/happy-horse/v1.1/reference-to-video", _IMAGE_URLS, {"image": 9}, {"image": 9}, min_images=1),
    "seedance-2.0": _seedance_20("bytedance/seedance-2.0/reference-to-video"),
    "seedance-2.0-mini": _seedance_20("bytedance/seedance-2.0/mini/reference-to-video"),
    # Seedance 2.5 publishes counts only in its field descriptions: 30 images, 10 videos, 10 clips, 50 files in all.
    "seedance-2.5": RefSpec("bytedance/seedance-2.5/reference-to-video", _SEEDANCE_KEYS, {"image": 30, "video": 10, "audio": 10},
                            max_total=50),
}


def normalize(refs: dict[str, Any]) -> dict[str, list[str]]:
    """``{kind: [non-empty stripped strings]}`` for the kinds that carry any value."""
    out: dict[str, list[str]] = {}
    for kind in KINDS:
        value = refs.get(kind)
        items = [value] if isinstance(value, str) else value if isinstance(value, (list, tuple)) else []
        cleaned = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        if cleaned:
            out[kind] = cleaned
    return out


def limits(family_id: str, *, managed: bool) -> dict[str, int]:
    """Per-kind reference limits for the family on the given route (empty when it takes none)."""
    spec = REFERENCE_SPECS.get(family_id)
    return dict((spec.managed if managed else spec.direct) if spec else {})


def capability_fields(family_id: str, *, managed: bool) -> dict[str, int]:
    """``max_reference_images`` / ``_videos`` / ``_audios`` (0 when unsupported) and ``min_reference_images``."""
    caps = limits(family_id, managed=managed)
    spec = REFERENCE_SPECS.get(family_id)
    return {**{CAPABILITY_KEYS[k]: caps.get(k, 0) for k in KINDS}, "min_reference_images": spec.min_images if spec and caps else 0}


def families_taking(kind: str, *, managed: bool) -> list[str]:
    return [fid for fid, spec in REFERENCE_SPECS.items() if (spec.managed if managed else spec.direct).get(kind)]


def refusal(family_id: str, refs: dict[str, list[str]], *, managed: bool, image_url: Optional[str], end_image_url: Optional[str],
            camera_motion: Optional[str], duration: Optional[int] = None) -> Optional[tuple[str, str]]:
    """``(error, error_type)`` when these references cannot be honoured exactly as given on this route, else None."""
    if not refs:
        return None
    route = "the Nous managed FAL route" if managed else "direct FAL (FAL_KEY)"
    caps = limits(family_id, managed=managed)
    for kind, items in refs.items():
        allowed = caps.get(kind, 0)
        if not allowed:
            takes = ", ".join(families_taking(kind, managed=managed)) or "none"
            return (f"FAL family {family_id} does not take {TOOL_KEYS[kind]} on {route}. Families that do on this route: {takes}.",
                    "reference_unsupported")
        if len(items) > allowed:
            return f"{TOOL_KEYS[kind]} takes at most {allowed} items for {family_id} on {route}; got {len(items)}.", "too_many_references"
    spec = REFERENCE_SPECS[family_id]
    total = sum(len(items) for items in refs.values())
    if spec.max_total is not None and total > spec.max_total:
        return f"{family_id} takes at most {spec.max_total} reference files in all (images + videos + audio); got {total}.", "too_many_references"
    if len(refs.get("image", ())) < spec.min_images:
        return f"{family_id}'s reference-to-video needs at least {spec.min_images} reference image(s).", "missing_reference_images"
    if spec.audio_needs_visual and "audio" in refs and not (refs.get("image") or refs.get("video")):
        return f"{family_id} needs at least one reference image or video alongside reference audio.", "audio_reference_without_visual"
    owned = [kind for kind in spec.managed_owned if managed and kind in refs]
    if owned and duration is None:
        return f"{TOOL_KEYS[owned[0]]} on the Nous managed route needs an explicit duration (seconds).", "reference_needs_duration"
    foreign = [item for kind in owned for item in refs[kind] if item.startswith("http") and not _is_fal_upload(item)]
    if foreign:
        return (f"{TOOL_KEYS[owned[0]]} on the Nous managed route must be local files or data: URLs (uploaded through the gateway); "
                "third-party URLs are refused there.", "reference_not_owned")
    combined = [name for name, value in (("image_url", image_url), ("end_image_url", end_image_url), ("camera_motion", camera_motion)) if value]
    if combined:
        return (f"{', '.join(combined)} cannot be combined with reference inputs: reference-to-video takes only the prompt and the "
                "reference lists. Put the starting image in reference_image_urls instead.", "conflicting_inputs")
    return None


def _is_fal_upload(url: str) -> bool:
    """A fal storage URL (an earlier upload); the gateway itself checks it belongs to this caller."""
    host = (urlparse(url).hostname or "").lower()
    return url.startswith("https://") and (host == "fal.media" or host.endswith(".fal.media"))


def prepare(refs: dict[str, list[str]], *, managed: bool, task_id: Optional[str] = None) -> dict[str, list[str]]:
    """Turn local paths and ``data:`` URLs into fetchable URLs (managed CDN upload or direct fal storage); remote
    ``http(s)`` URLs pass through. Raises ``ValueError`` / ``RuntimeError`` with a message safe to show the model."""
    if all(item.startswith(("http://", "https://")) for items in refs.values() for item in items):
        return refs
    from tools.fal_media_inputs import prepare_media_input
    return {kind: [item if item.startswith(("http://", "https://")) else prepare_media_input(item, kind=kind, managed=managed, task_id=task_id)
                   for item in items] for kind, items in refs.items()}


def payload_fields(family_id: str, refs: dict[str, list[str]], *, managed: bool) -> dict[str, list[str]]:
    """The reference lists under the route's field names: the gateway's public names, or the endpoint's own."""
    keys = TOOL_KEYS if managed else REFERENCE_SPECS[family_id].keys
    return {keys[kind]: list(items) for kind, items in refs.items()}


def reference_family(family_id: str, family: dict[str, Any]) -> dict[str, Any]:
    """The family's catalog entry as seen on its reference endpoint (overrides applied, i2v-only keys dropped)."""
    return {**family, **REFERENCE_SPECS[family_id].overrides, "image_drop_keys": ()}
