"""Media-input operations for the FAL video backend: edit a source clip (``video_url``) and
drive a talking avatar from speech (``audio_url`` + ``image_url``).

A family opts in with ``video_input`` / ``audio_input`` specs (see ``GROK_EDIT`` / ``INFINITALK``).
Each spec names its endpoint, the tool params it honours and their bounds; the tool layer reads
the same spec through ``capabilities()`` to advertise and refuse params, and this module builds
the strict payload the endpoint (and the Nous gateway's per-endpoint schema) accepts.

Media URLs on the managed route must be the caller's own: a local file or ``data:`` URL is
uploaded first (``agent.video_gen_provider.prepare_media_batch``: all of a job's media validated before any upload, speech before face), and a clip from an earlier
managed generation is named by its ``source_request_id``. The gateway refuses anything else
before billing (``FAL_VIDEO_SOURCE_NOT_OWNED``). The direct route takes any fetchable URL.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from agent.video_gen_provider import prepare_media_batch

logger = logging.getLogger(__name__)

# xai/grok-imagine-video/edit-video: FAL resizes the source to <= 854x480 and truncates it to
# 8 s; output follows the source's length. Schema: prompt + video_url required, resolution enum.
GROK_EDIT: dict[str, Any] = {
    "kind": "video", "operation": "edit", "endpoint": "xai/grok-imagine-video/edit-video",
    "params": ("resolution",), "resolutions": ("auto", "480p", "720p"), "default_resolution": "auto", "max_source_seconds": 8,
    "note": ("edit a clip: pass `video_url` (the first 8 s are used, resized to 480p) and describe the edit in `prompt`; "
             "the output keeps the source's length and framing"),
}

# fal-ai/infinitalk: image + speech -> talking avatar. Output length follows num_frames
# (41-721 at 25 fps, snapped to 4k+1), never the audio; billed per output second, 2x at 720p.
INFINITALK_FPS = 25
INFINITALK_FRAMES = (41, 721)
INFINITALK_DEFAULT_FRAMES = 145  # FAL's schema default when num_frames is omitted (5.8 s)
INFINITALK: dict[str, Any] = {
    "kind": "audio", "operation": "avatar", "endpoint": "fal-ai/infinitalk", "requires_image": True,
    "params": ("resolution", "duration", "seed"), "resolutions": ("480p", "720p"), "default_resolution": "480p", "durations": (2, 28),
    "note": ("talking avatar: pass `image_url` (the face) and `audio_url` (the speech, max 600 s); `duration` "
             "sets the clip length (2-28 s, default ~6 s) and audio past it is cut"),
}

def spec_summary(spec: dict[str, Any]) -> dict[str, Any]:
    """The capabilities() view of a spec: what the tool layer advertises and validates."""
    out = {k: spec[k] for k in ("operation", "params", "resolutions", "default_resolution", "note") if k in spec}
    out["params"] = list(out.get("params") or ())
    out["resolutions"] = list(out.get("resolutions") or ())
    if spec.get("durations"):
        out["min_duration"], out["max_duration"] = spec["durations"]
    if spec.get("requires_image"):
        out["requires_image"] = True
    return out


def frames_for_duration(duration: Optional[int]) -> Optional[int]:
    """Seconds (already validated against the spec's 2-28) -> infinitalk ``num_frames`` on FAL's 4k+1 grid
    within 41..721; None keeps FAL's default."""
    if duration is None:
        return None
    lo, hi = INFINITALK_FRAMES
    frames = 4 * round((int(duration) * INFINITALK_FPS - 1) / 4) + 1
    return max(lo, min(hi, frames))


def build_media_payload(spec: dict[str, Any], checked: dict[str, Any], *, prompt: str, image_url: Optional[str],
                        managed: bool, task_id: Optional[str] = None) -> dict[str, Any]:
    """Strict endpoint payload from inputs ``agent.video_gen_provider.check_media_request`` already
    validated: only keys the spec declares (the gateway rejects any other key). Every local/``data:``
    medium of the job (an avatar's face AND speech) is read and validated before any is uploaded;
    public URLs pass through and the gateway checks their ownership. Raises ValueError."""
    params = set(spec["params"])
    # Speech goes first: if the gateway refuses it (over its audio cap, 413; daily caps, 429) the face was never uploaded.
    media = [(checked["video_url"], "video")] if spec["kind"] == "video" else [(checked["audio_url"], "audio"), (image_url or "", "image")]
    urls = prepare_media_batch(media, managed=managed, task_id=task_id)  # every input read + validated before any upload
    payload: dict[str, Any] = {"prompt": prompt}
    if spec["kind"] == "video":
        payload["video_url"] = urls[0]
        # Provenance for the managed gateway's ownership check; FAL itself has no such field.
        if managed and checked.get("source_request_id"):
            payload["source_request_id"] = checked["source_request_id"]
    else:
        payload["audio_url"], payload["image_url"] = urls
        if "duration" in params and (frames := frames_for_duration(checked.get("duration"))) is not None:
            payload["num_frames"] = frames
        if "seed" in params and checked.get("seed") is not None:
            payload["seed"] = checked["seed"]
    if checked.get("resolution") is not None:
        payload["resolution"] = checked["resolution"]
    return payload


def output_seconds(spec: dict[str, Any], payload: dict[str, Any], video: Any) -> Optional[float]:
    """Length of the produced clip when it is known without probing the file: FAL's own
    ``video.duration`` if reported, else an avatar's frame count / 25 fps (the default 145 frames
    when omitted). None for an edit, whose length follows the source clip (at most 8 s)."""
    reported = video.get("duration") if isinstance(video, dict) else None
    if isinstance(reported, (int, float)) and not isinstance(reported, bool) and reported > 0:
        return float(reported)
    if spec["kind"] == "audio":
        return round(payload.get("num_frames", INFINITALK_DEFAULT_FRAMES) / INFINITALK_FPS, 2)
    return None


def run_media_op(spec: dict[str, Any], payload: dict[str, Any], *, submit: Callable[[str, dict[str, Any]], Any],
                 wait: Callable[[Any], Any]) -> tuple[Any, str]:
    """Submit and wait; returns ``(result, request_id)``. The request id is the provenance a later
    edit of this output passes back as ``source_request_id``."""
    handle = submit(spec["endpoint"], payload)
    return wait(handle), str(getattr(handle, "request_id", "") or "")
