"""Media-input operations for the FAL video backend: edit a source clip (``video_url``) and
drive a talking avatar from speech (``audio_url`` + ``image_url``).

A family opts in with ``video_input`` / ``audio_input`` specs (see ``GROK_EDIT`` / ``INFINITALK``).
Each spec names its endpoint, the tool params it honours and their bounds; the tool layer reads
the same spec through ``capabilities()`` to advertise and refuse params, and this module builds
the strict payload the endpoint (and the Nous gateway's per-endpoint schema) accepts.

Media URLs on the managed route must be the caller's own: a local file or ``data:`` URL is
uploaded first (``tools.fal_media_inputs.prepare_media_input``), and a clip from an earlier
managed generation is named by its ``source_request_id``. The gateway refuses anything else
before billing (``FAL_VIDEO_SOURCE_NOT_OWNED``). The direct route takes any fetchable URL.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from tools.fal_media_inputs import prepare_media_input

logger = logging.getLogger(__name__)

# xai/grok-imagine-video/edit-video: FAL resizes the source to <= 854x480 and truncates it to
# 8 s; output follows the source's length. Schema: prompt + video_url required, resolution enum.
GROK_EDIT: dict[str, Any] = {
    "kind": "video", "operation": "edit", "endpoint": "xai/grok-imagine-video/edit-video",
    "params": ("resolution",), "resolutions": ("auto", "480p", "720p"), "max_source_seconds": 8,
    "note": ("edit a clip: pass `video_url` (the first 8 s are used, resized to 480p) and describe the edit in `prompt`; "
             "the output keeps the source's length and framing"),
}

# fal-ai/infinitalk: image + speech -> talking avatar. Output length follows num_frames
# (41-721 at 25 fps, snapped to 4k+1), never the audio; billed per output second, 2x at 720p.
INFINITALK_FPS = 25
INFINITALK_FRAMES = (41, 721)
INFINITALK: dict[str, Any] = {
    "kind": "audio", "operation": "avatar", "endpoint": "fal-ai/infinitalk", "requires_image": True,
    "params": ("resolution", "duration", "seed"), "resolutions": ("480p", "720p"), "durations": (2, 28),
    "note": ("talking avatar: pass `image_url` (the face) and `audio_url` (the speech, max 600 s); `duration` "
             "sets the clip length (2-28 s, default ~6 s) and audio past it is cut"),
}

_PUBLIC_PREFIXES = ("http://", "https://")


def spec_summary(spec: dict[str, Any]) -> dict[str, Any]:
    """The capabilities() view of a spec: what the tool layer advertises and validates."""
    out = {k: spec[k] for k in ("operation", "params", "resolutions", "note") if k in spec}
    out["params"] = list(out.get("params") or ())
    out["resolutions"] = list(out.get("resolutions") or ())
    if spec.get("durations"):
        out["min_duration"], out["max_duration"] = spec["durations"]
    if spec.get("requires_image"):
        out["requires_image"] = True
    return out


def frames_for_duration(duration: Optional[int]) -> Optional[int]:
    """Seconds -> infinitalk ``num_frames`` on FAL's 4k+1 grid, clamped to 41..721; None keeps FAL's default."""
    if duration is None:
        return None
    lo, hi = INFINITALK_FRAMES
    frames = 4 * round((int(duration) * INFINITALK_FPS - 1) / 4) + 1
    return max(lo, min(hi, frames))


def _owned_media(value: str, *, kind: str, managed: bool, task_id: Optional[str]) -> str:
    """A URL the endpoint may fetch. Public URLs pass through (the gateway checks ownership); local paths
    (read in the agent's sandbox when there is one) and ``data:`` URLs go through the guarded upload helper:
    the managed route always needs an owned upload, the direct route uploads video/audio to fal storage."""
    return value if value.startswith(_PUBLIC_PREFIXES) else prepare_media_input(value, kind=kind, managed=managed, task_id=task_id)


def build_media_payload(spec: dict[str, Any], *, prompt: str, video_url: Optional[str], audio_url: Optional[str],
                        image_url: Optional[str], source_request_id: Optional[str], resolution: Optional[str],
                        duration: Optional[int], seed: Optional[int], managed: bool,
                        task_id: Optional[str] = None) -> dict[str, Any]:
    """Strict endpoint payload: only keys the spec declares (the gateway rejects any other key).
    Raises ValueError on a bad value; media are uploaded here, so call it right before submit."""
    params = set(spec["params"])
    if resolution is not None and (resolution not in spec["resolutions"] or "resolution" not in params):
        raise ValueError(f"resolution must be one of {', '.join(spec['resolutions'])} for {spec['endpoint']}")
    payload: dict[str, Any] = {"prompt": prompt}
    if spec["kind"] == "video":
        payload["video_url"] = _owned_media(video_url or "", kind="video", managed=managed, task_id=task_id)
        # Provenance for the managed gateway's ownership check; FAL itself has no such field.
        if managed and source_request_id:
            payload["source_request_id"] = source_request_id
    else:
        payload["image_url"] = _owned_media(image_url or "", kind="image", managed=managed, task_id=task_id)
        payload["audio_url"] = _owned_media(audio_url or "", kind="audio", managed=managed, task_id=task_id)
        if "duration" in params and (frames := frames_for_duration(duration)) is not None:
            payload["num_frames"] = frames
        if "seed" in params and seed is not None:
            payload["seed"] = int(seed)
    if resolution is not None:
        payload["resolution"] = resolution
    return payload


def missing_media_error(spec: dict[str, Any], *, video_url: Optional[str], audio_url: Optional[str],
                        image_url: Optional[str]) -> Optional[str]:
    """Why the inputs can't run this spec, or None."""
    if spec["kind"] == "video":
        return None if video_url else "video_url is required to edit a clip"
    if not audio_url:
        return "audio_url (the speech) is required for a talking avatar"
    if spec.get("requires_image") and not image_url:
        return "image_url (the face to animate) is required with audio_url"
    return None


def run_media_op(spec: dict[str, Any], payload: dict[str, Any], *, submit: Callable[[str, dict[str, Any]], Any],
                 wait: Callable[[Any], Any]) -> tuple[Any, str]:
    """Submit and wait; returns ``(result, request_id)``. The request id is the provenance a later
    edit of this output passes back as ``source_request_id``."""
    handle = submit(spec["endpoint"], payload)
    return wait(handle), str(getattr(handle, "request_id", "") or "")
