"""Reference-to-video inputs for the FAL video families.

A family listed in :data:`REFERENCE_SPECS` has a reference-to-video endpoint: ``generate()`` routes there when the
caller passes reference images, videos or audio clips. Each spec records the endpoint's own field names and its
per-kind limits (``direct``): the endpoint's ``maxItems`` in fal's live OpenAPI schema, or the count its field
description states.

Both routes send the endpoint's own field names and get the same limits. The Nous tool gateway forwards a managed fal
submit body as sent (it renames only the tool's legacy public spellings, and an endpoint's own spelling wins over
them), bills fal's exact billable units at finalize, and admits any endpoint fal publishes a positive price for. A spec
whose endpoint fal does not price sets ``managed_unavailable``: the managed route takes no references there and says why.

Managed capabilities that depend on a gateway deploy sit behind :data:`MANAGED_ROLLOUT` switches (listed under "Managed
rollout switches" in the video provider developer guide): while a switch is off, the managed route neither advertises
nor sends that input, and says why when a caller asks for it.
"""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.video_gen_provider import prepare_media_batch

KINDS = ("image", "video", "audio")
# Tool-surface argument names (also the managed gateway's legacy public names, which it maps to an endpoint's own).
TOOL_KEYS = {"image": "reference_image_urls", "video": "reference_video_urls", "audio": "reference_audio_urls"}
CAPABILITY_KEYS = {"image": "max_reference_images", "video": "max_reference_videos", "audio": "max_reference_audios"}
_WAN_KEYS = TOOL_KEYS  # Wan, HappyWan and MiniMax H3 use the same names as the tool surface
_IMAGE_URLS = {"image": "image_urls"}
_REFERENCE_IMAGE_URLS = {"image": "reference_image_urls"}
_SEEDANCE_KEYS = {"image": "image_urls", "video": "video_urls", "audio": "audio_urls"}

# Managed-route features gated on a Nous tool gateway deploy. A switch is True only once that gateway change is live in
# production; the developer guide lists the same switches.
MANAGED_ROLLOUT: dict[str, bool] = {
    # Live: hermes-portal#2746 (owned PCM WAV reference audio, explicit duration) and #2733 (Kling 4.5 Preview
    # end_image_url beside start_image_url), both in the production tool gateway deploy of hermes-portal 68f46a52b.
    "happy_wan_reference_audio": True,
    "kling_45_end_frame": True,
    # Live: hermes-portal#2765 admits every fal endpoint with a positive price (first-request pricing writes the row);
    # fal prices xai/grok-imagine-video/v1.5/reference-to-video at $0.01/s.
    "grok_15_reference_billing": True,
}
_ROLLOUT_REASONS = {
    "happy_wan_reference_audio": "reference audio is not available on the Nous managed route yet (it waits on a gateway update)",
    "kling_45_end_frame": "an end frame is not available on the Nous managed route yet (it waits on a gateway update)",
    "grok_15_reference_billing": "reference-to-video is not enabled for billing on the Nous managed route yet",
}
# fal publishes no price for these reference endpoints, so the gateway refuses them before billing (FAL_PRICE_UNKNOWN).
_UNPRICED = ("fal publishes no price for this reference-to-video endpoint, so the Nous managed route refuses it. Pick a "
             "priced tier, or set FAL_KEY and select FAL in `hermes tools` to run it on direct FAL")


def rollout_enabled(key: Optional[str]) -> bool:
    return key is None or MANAGED_ROLLOUT.get(key, False)


def rollout_reason(key: str) -> str:
    return f"{_ROLLOUT_REASONS[key]}. Leave it out, or set FAL_KEY and select FAL in `hermes tools` to run it on direct FAL"


@dataclass(frozen=True)
class RefSpec:
    endpoint: str
    keys: dict[str, str]
    direct: dict[str, int]
    min_images: int = 0  # the endpoint requires at least this many reference images
    min_videos: int = 0  # ... or reference videos
    max_total: Optional[int] = None  # cap on images + videos + audio together
    audio_needs_visual: bool = False  # audio references need at least one image or video reference
    managed_unavailable: Optional[str] = None  # why the managed route takes no references here (None = same as direct)
    managed_rollout: dict[str, str] = field(default_factory=dict)  # managed kind ("*" = every kind) -> MANAGED_ROLLOUT key
    overrides: dict[str, Any] = field(default_factory=dict)  # family catalog keys that differ on this endpoint


def _h3_max(endpoint: str) -> RefSpec:  # the gateway always sets prompt_expansion_mode="balanced" here
    return RefSpec(endpoint, _WAN_KEYS, {"image": 9, "video": 3, "audio": 3}, max_total=12)


def _seedance_20(endpoint: str, **kwargs: Any) -> RefSpec:
    return RefSpec(endpoint, _SEEDANCE_KEYS, {"image": 9, "video": 3, "audio": 3}, max_total=12, audio_needs_visual=True, **kwargs)


def _happy_wan(endpoint: str) -> RefSpec:
    # Managed audio: owned PCM WAV uploads with an explicit duration (hermes-portal#2746).
    return RefSpec(endpoint, _WAN_KEYS, {"image": 50, "video": 10, "audio": 10}, managed_rollout={"audio": "happy_wan_reference_audio"})


REFERENCE_SPECS: dict[str, RefSpec] = {
    "flux-3": RefSpec("blackforestlabs/flux-3/keyframes-to-video", {"image": "keyframes"}, {"image": 10}, min_images=1),
    # Kling O3: fal's schema publishes no maxItems; 7 is the bound the gateway rule enforced for every Kling O3 tier.
    "kling-o3": RefSpec("fal-ai/kling-video/o3/standard/reference-to-video", _IMAGE_URLS, {"image": 7}),
    "wan-3.0": RefSpec("alibaba/wan-3.0/reference-to-video", _WAN_KEYS, {"image": 10, "video": 5, "audio": 5}),
    "wan-3.0-prime": RefSpec("alibaba/wan-3.0-prime/reference-to-video", _WAN_KEYS, {"image": 10, "video": 5, "audio": 5}),
    # Wan 2.6: 1-3 reference videos (required, per the field description), no images or audio; 5 or 10 s.
    "wan-2.6": RefSpec("wan/v2.6/reference-to-video", {"video": "video_urls"}, {"video": 3}, min_videos=1,
                       overrides={"durations": (5, 10), "duration_enum": (5, 10)}),
    "happy-wan": _happy_wan("alibaba/happy-wan/reference-to-video"),
    "happy-wan-prime": _happy_wan("alibaba/happy-wan/prime/reference-to-video"),
    "minimax-h3": RefSpec("minimax/h3/reference-to-video", _WAN_KEYS, {"image": 9, "video": 3, "audio": 3}, max_total=12),
    "minimax-h3-max": _h3_max("minimax/h3-max/reference-to-video"),
    "minimax-h3-max-turbo": _h3_max("minimax/h3-max-turbo/reference-to-video"),
    # Grok: 1-7 images (required), 480p or 720p.
    "grok-imagine-1.5": RefSpec("xai/grok-imagine-video/v1.5/reference-to-video", _REFERENCE_IMAGE_URLS, {"image": 7}, min_images=1,
                                managed_rollout={"*": "grok_15_reference_billing"}, overrides={"resolutions": ("480p", "720p")}),
    "grok-imagine": RefSpec("xai/grok-imagine-video/reference-to-video", _REFERENCE_IMAGE_URLS, {"image": 7}, min_images=1,
                            overrides={"resolutions": ("480p", "720p"), "durations": (1, 10)}),
    "gemini-omni-flash": RefSpec("google/gemini-omni-flash/v1.1/reference-to-video", {"image": "image_urls", "video": "reference_video_urls"},
                                 {"image": 10, "video": 3}),
    # Happy Horse: the field description says 1-9 images (no maxItems in the schema); at least one is required.
    "happy-horse": RefSpec("alibaba/happy-horse/v1.1/reference-to-video", _IMAGE_URLS, {"image": 9}, min_images=1),
    "seedance-2.0": _seedance_20("bytedance/seedance-2.0/reference-to-video", managed_unavailable=_UNPRICED),
    "seedance-2.0-mini": _seedance_20("bytedance/seedance-2.0/mini/reference-to-video"),
    "seedance-2.0-fast": _seedance_20("bytedance/seedance-2.0/fast/reference-to-video"),
    # Seedance 2.5 publishes counts only in its field descriptions: 30 images, 10 videos, 10 clips, 50 files in all. Its
    # reference endpoint takes `seed` and 480p-4k, which the family's text/image endpoints do not.
    "seedance-2.5": RefSpec("bytedance/seedance-2.5/reference-to-video", _SEEDANCE_KEYS, {"image": 30, "video": 10, "audio": 10},
                            max_total=50, overrides={"seed": True, "resolutions": ("480p", "720p", "1080p", "4k")}),
}


def _rollout_key(spec: RefSpec, kind: str) -> Optional[str]:
    return spec.managed_rollout.get(kind) or spec.managed_rollout.get("*")


def limits(family_id: str, *, managed: bool) -> dict[str, int]:
    """Per-kind reference limits the family takes on the given route today (empty when it takes none)."""
    spec = REFERENCE_SPECS.get(family_id)
    if spec is None:
        return {}
    if not managed:
        return dict(spec.direct)
    if spec.managed_unavailable:
        return {}
    return {kind: n for kind, n in spec.direct.items() if rollout_enabled(_rollout_key(spec, kind))}


def pending_reason(family_id: str, kind: str, *, managed: bool) -> Optional[str]:
    """Why a kind the endpoint takes is not offered on the managed route (unpriced endpoint, or its rollout switch is
    off), else None."""
    spec = REFERENCE_SPECS.get(family_id)
    if not (spec and managed and kind in spec.direct):
        return None
    if spec.managed_unavailable:
        return spec.managed_unavailable
    key = _rollout_key(spec, kind)
    return rollout_reason(key) if key and not rollout_enabled(key) else None


# Reference-endpoint overrides restated under capabilities() names, so a caller can widen the tool surface for
# reference jobs (Seedance 2.5 references take `seed` and 1080p/4k; its text/image endpoints do not).
_OVERRIDE_CAPS = {"resolutions": ("resolutions", list), "seed": ("supports_seed", bool), "durations": ("durations", list)}


def reference_overrides(family_id: str, *, managed: bool) -> dict[str, Any]:
    """The family's capabilities that differ on its reference endpoint (empty when the route takes no references)."""
    spec = REFERENCE_SPECS.get(family_id)
    if spec is None or not limits(family_id, managed=managed):
        return {}
    out: dict[str, Any] = {}
    for key, value in spec.overrides.items():
        if key in _OVERRIDE_CAPS:
            name, cast = _OVERRIDE_CAPS[key]
            if name == "durations":
                out.update(min_duration=min(value), max_duration=max(value))
            else:
                out[name] = cast(value)
    return out


def capability_fields(family_id: str, *, managed: bool) -> dict[str, Any]:
    """``max_reference_images`` / ``_videos`` / ``_audios`` (0 when unsupported), ``min_reference_images`` /
    ``min_reference_videos``, ``reference_overrides`` (capabilities that differ on the reference endpoint) and
    ``unsupported_reasons`` for kinds the managed route holds back."""
    caps = limits(family_id, managed=managed)
    spec = REFERENCE_SPECS.get(family_id)
    reasons = {TOOL_KEYS[k]: r for k in KINDS if (r := pending_reason(family_id, k, managed=managed))}
    overrides = reference_overrides(family_id, managed=managed)
    return {**{CAPABILITY_KEYS[k]: caps.get(k, 0) for k in KINDS},
            **({"reference_audio_requires_pcm_wav": True} if managed and caps.get("audio") else {}),
            "min_reference_images": spec.min_images if spec and caps.get("image") else 0,
            "min_reference_videos": spec.min_videos if spec and caps.get("video") else 0,
            **({"reference_overrides": overrides} if overrides else {}),
            **({"unsupported_reasons": reasons} if reasons else {})}


def families_taking(kind: str, *, managed: bool, catalog: Any = None) -> list[str]:
    return [fid for fid in REFERENCE_SPECS if limits(fid, managed=managed).get(kind) and (catalog is None or fid in catalog)]


def refusal(family_id: str, refs: dict[str, list[str]], *, managed: bool, image_url: Optional[str], end_image_url: Optional[str],
            camera_motion: Optional[str], duration: Optional[int] = None, catalog: Any = None) -> Optional[tuple[str, str]]:
    """``(error, error_type)`` when these references cannot be honoured exactly as given on this route, else None."""
    if not refs:
        return None
    route = "the Nous managed FAL route" if managed else "direct FAL (FAL_KEY)"
    caps = limits(family_id, managed=managed)
    for kind, items in refs.items():
        allowed = caps.get(kind, 0)
        if not allowed:
            reason = pending_reason(family_id, kind, managed=managed)
            if reason:
                held = "reference_unsupported" if REFERENCE_SPECS[family_id].managed_unavailable else "reference_pending_rollout"
                return f"FAL family {family_id}: {TOOL_KEYS[kind]} — {reason}.", held
            takes = ", ".join(families_taking(kind, managed=managed, catalog=catalog)) or "none"
            return (f"FAL family {family_id} does not take {TOOL_KEYS[kind]} on {route}. Leave it out, or pick a family that "
                    f"does in `hermes tools` → Video Generation: {takes}.", "reference_unsupported")
        if len(items) > allowed:
            return (f"{TOOL_KEYS[kind]} takes at most {allowed} items for {family_id} on {route}; got {len(items)}. "
                    f"Pass {allowed} or fewer.", "too_many_references")
    spec = REFERENCE_SPECS[family_id]
    total = sum(len(items) for items in refs.values())
    if spec.max_total is not None and total > spec.max_total:
        return (f"{family_id} takes at most {spec.max_total} reference files in all (images + videos + audio); got {total}. "
                "Drop some references.", "too_many_references")
    for kind, minimum in (("image", spec.min_images), ("video", spec.min_videos)):
        if len(refs.get(kind, ())) < minimum:
            return (f"{family_id}'s reference-to-video needs at least {minimum} item(s) in {TOOL_KEYS[kind]}; add them.",
                    f"missing_reference_{kind}s")
    if spec.audio_needs_visual and "audio" in refs and not (refs.get("image") or refs.get("video")):
        return (f"{family_id} needs at least one reference image or video alongside reference audio; add one.",
                "audio_reference_without_visual")
    if managed and "audio" in refs:
        if duration is None:
            return ("reference_audio_urls on the Nous managed route needs an explicit duration: pass duration (seconds, 2-45).",
                    "reference_needs_duration")
        if any(item.lstrip()[:8].lower().startswith(("http://", "https://")) for item in refs["audio"]):
            return ("reference_audio_urls on the Nous managed route must be local PCM WAV files (or data: URLs): the gateway takes "
                    "only audio uploaded through it. Download the clip and pass the local path.", "reference_not_owned")
    combined = [name for name, value in (("image_url", image_url), ("end_image_url", end_image_url), ("camera_motion", camera_motion)) if value]
    if combined:
        return (f"{', '.join(combined)} cannot be combined with reference inputs: reference-to-video takes only the prompt and the "
                "reference lists. Put the starting image in reference_image_urls instead.", "conflicting_inputs")
    return None


# The managed gateway's reference-audio contract (hermes-portal#2746): plain PCM s16le WAV, mono or stereo, one of these
# rates, a consistent fmt chunk (block align and byte rate), 2-45 s per clip, at most 45 s in all, at most 15 MB per file.
_WAV_RATES = frozenset((16000, 22050, 24000, 32000, 44100, 48000))
_WAV_MAX_BYTES = 15 * 1024 * 1024
_WAV_CLIP_SECONDS = (2.0, 45.0)
_WAV_TOTAL_SECONDS = 45.0
_WAV_FIX = "convert it with: ffmpeg -i in.mp3 -ac 2 -ar 44100 -c:a pcm_s16le -map_metadata -1 out.wav"


def pcm_wav_seconds(data: bytes) -> float:
    """Length in seconds of a plain PCM s16le WAV the managed gateway accepts; ``ValueError`` (model-safe) otherwise."""
    if len(data) > _WAV_MAX_BYTES:
        raise ValueError(f"is {len(data)} bytes, over the 15 MB per-file limit; trim or downmix it")
    buf = io.BytesIO(data)
    riff, _size, wave = buf.read(4), buf.read(4), buf.read(4)
    if riff != b"RIFF" or wave != b"WAVE":
        raise ValueError(f"is not a WAV file; {_WAV_FIX}")
    fmt = None
    while len(header := buf.read(8)) == 8:
        chunk_id, size = header[:4], struct.unpack("<I", header[4:])[0]
        body = buf.read(size + (size & 1))
        if chunk_id == b"fmt ":
            if fmt is not None or size < 16 or len(body) < size:
                raise ValueError(f"has a duplicate or malformed WAV fmt chunk; {_WAV_FIX}")
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif chunk_id == b"data":
            if fmt is None or len(body) < size:
                raise ValueError(f"has an incomplete WAV header or data chunk; {_WAV_FIX}")
            tag, channels, rate, byte_rate, block_align, bits = fmt
            if (tag != 1 or bits != 16 or channels not in (1, 2) or rate not in _WAV_RATES or block_align != channels * 2
                    or byte_rate != rate * block_align):
                raise ValueError(f"must be 16-bit PCM WAV, mono or stereo, at 16/22.05/24/32/44.1/48 kHz (got format {tag}, "
                                 f"{bits}-bit, {channels} ch, {rate} Hz); {_WAV_FIX}")
            return (size // block_align) / rate
    raise ValueError(f"is not a complete PCM WAV file (no fmt/data chunks); {_WAV_FIX}")


def _check_managed_audio(staged: list[Any]) -> None:
    """Preflight for the managed audio contract, run on every staged clip before anything is uploaded."""
    total = 0.0
    for index, item in enumerate(staged):
        try:
            seconds = pcm_wav_seconds(item.read())
        except ValueError as exc:
            raise ValueError(f"reference_audio_urls[{index}] {exc}") from exc
        if not _WAV_CLIP_SECONDS[0] <= seconds <= _WAV_CLIP_SECONDS[1]:
            raise ValueError(f"reference_audio_urls[{index}] is {seconds:.1f} s; each clip must be 2-45 s. Trim or replace it.")
        total += seconds
    if total > _WAV_TOTAL_SECONDS:
        raise ValueError(f"reference_audio_urls add up to {total:.1f} s; all clips together must be at most 45 s. Trim or drop some.")


def _check_staged(staged: list[Any]) -> None:
    _check_managed_audio([item for item in staged if item.kind == "audio"])


def prepare(refs: dict[str, list[str]], *, managed: bool, task_id: Optional[str] = None) -> dict[str, list[str]]:
    """Turn local paths and ``data:`` URLs into fetchable URLs (managed CDN upload or direct fal storage) as ONE mixed-kind
    batch through the core media helper: every input of every kind is read, staged and checked (managed WAV rules
    included) before the first upload. Remote ``http(s)`` URLs pass through. Raises ``ValueError`` (model-safe)."""
    items = [(value, kind) for kind, values in refs.items() for value in values]
    urls = iter(prepare_media_batch(items, managed=managed, task_id=task_id, check=_check_staged if managed else None))
    return {kind: [next(urls) for _ in values] for kind, values in refs.items()}


def payload_fields(family_id: str, refs: dict[str, list[str]], *, managed: bool) -> dict[str, list[str]]:
    """The reference lists under the endpoint's own field names, on both routes: the managed gateway forwards them as
    sent (its legacy renames apply only to the tool's public spellings). ``managed`` is kept for callers."""
    del managed
    keys = REFERENCE_SPECS[family_id].keys
    return {keys[kind]: list(items) for kind, items in refs.items()}


def reference_family(family_id: str, family: dict[str, Any]) -> dict[str, Any]:
    """The family's catalog entry as seen on its reference endpoint (overrides applied, i2v-only keys dropped)."""
    return {**family, **REFERENCE_SPECS[family_id].overrides, "image_drop_keys": ()}