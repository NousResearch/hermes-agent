"""FAL.ai video generation backend.

The user picks a **model family** (e.g. "Pixverse v6"); the plugin routes to its text-to-video endpoint without
``image_url`` and to its image-to-video endpoint otherwise. Active-family precedence (the first non-blank wins, the same
order ``video_generate`` dispatch and its schema use): ``model=`` → ``video_gen.model`` → ``FAL_VIDEO_MODEL`` env →
``video_gen.fal.model`` → ``DEFAULT_MODEL``. A selection resolves, in this order, as a family id, a declared endpoint,
``<vendor>/<family id>``, or an endpoint stem without its modality leaf that one family alone owns; anything else is refused, never mapped to another family. Auth via ``FAL_KEY`` or
the managed Nous gateway; output is an HTTPS URL.
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import UTC, datetime
from typing import Any, Dict, List, Optional, Tuple

from agent.video_gen_provider import (
    MediaArgumentError, VideoGenProvider, check_media_request, checked_media_list, checked_media_str, error_response,
    success_response, whole_number,
)

from . import controls, creative, kling, media_ops, references, spend, video_ops

logger = logging.getLogger(__name__)

# Family catalog. Capability flags gate which keys reach the payload — keys a family doesn't advertise are never sent (the
# managed gateway forwards everything verbatim). Enums default to None (endpoint decides), flags to False. ``durations`` is always a
# ``(min, max)`` range (clamp); a family whose endpoint only accepts discrete values adds ``duration_enum`` (snap to nearest; None
# stays None so the endpoint default applies); ``duration_cap_by_resolution`` lowers the ceiling per resolution enum (applied after
# the snap/clamp). Extras: audio_native (always on; description line only),
# default_duration (sent when the caller omits duration, where the endpoint's own default is long and costly),
# duration_int (JSON int, default queue-API string), duration_suffix ("4s"), image_param_key (i2v key when not `image_url`),
# image_drop_keys (i2v endpoint rejects), audio_param_key (direct-FAL toggle key when not `generate_audio`; the managed gateway always takes
# `generate_audio` and maps it), resolution_aliases (tool value → endpoint enum), static_payload (always required), direct_static_payload
# (required by FAL but filled by the managed gateway, which refuses it from callers), end_image (i2v takes an optional `end_image_url`),
# end_image_key (direct-FAL end-frame key when not `end_image_url`; managed always sends `end_image_url`), text_drop_keys (t2v endpoint
# rejects), camera_param_key + camera_motions (an optional camera-move enum, sent under that key), aspect_follows_input (an omitted
# aspect_ratio stays omitted beside a start image or reference clip, where the image or the model decides; an explicit one other than
# a listed "auto" is refused with a start image when ``image_drop_keys`` lists it), strict_duration (whole seconds the endpoint offers,
# or refused: never rounded or clamped), strict_controls (any other setting the endpoint cannot honour is refused by
# ``controls.strict_error``, never dropped) + prompt_limits (characters per modality). The three flags are independent.
# Media inputs (``media_ops``): video_input (edit a source clip via ``video_url``), audio_input (speech-driven avatar via ``audio_url``);
# upscale=False hides the SeedVR pass for families whose output the managed upscaler can't bound.
def _family(display: str, speed: str, tier: str, strengths: str, text: Optional[str], image: Optional[str], **caps: Any) -> dict[str, Any]:
    return {"display": display, "speed": speed, "price": tier, "tier": tier, "strengths": strengths, "text_endpoint": text, "image_endpoint": image,
            "aspect_ratios": None, "resolutions": None, "durations": None, "audio": False, "negative": False, "seed": False,
            "end_image": False, "camera_motions": None, **caps}


_SIX_ASPECTS = ("21:9", "16:9", "4:3", "1:1", "3:4", "9:16")
# MiniMax H3 uses capitalized/2K-style resolution enums; aliases map the tool's usual values (480P/768P native, 2K/4K upscaled).
_H3_ALIASES = {"480p": "480P", "540p": "480P", "720p": "768P", "768p": "768P", "1080p": "2K", "2k": "2K", "4k": "4K", "2160p": "4K"}
_HAILUO_02_ALIASES = {"480p": "512P", "512p": "512P", "540p": "512P", "720p": "768P", "768p": "768P"}
_H3_MAX_TURBO_ALIASES = {"480p": "480P", "540p": "480P", "720p": "768P", "768p": "768P", "1080p": "1080P", "2k": "1080P", "4k": "1080P", "2160p": "1080P"}
# Camera enums exactly as FAL's schemas (and the managed gateway, which refuses anything else) define them.
_LTX_25_CAMERA_MOTIONS = ("dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up", "jib_down", "static", "focus_shift")
_H3_MAX_CAMERA_PRESETS = ("truck_right", "truck_left", "pedestal_up", "pedestal_down", "dolly_in", "dolly_out", "pan_right", "pan_left",
                          "tilt_up", "tilt_down", "roll_right", "roll_left", "s_curve_forward")

FAL_FAMILIES: dict[str, dict[str, Any]] = {
    # ─── Cheap / fast tier ─────────────────────────────────────────────
    "ltx-2.3": _family("LTX 2.3 (22B)", "~30-60s", "cheap", "22B model with native audio generation. Affordable.",  # docs expose no enums
                       "fal-ai/ltx-2.3-22b/text-to-video", "fal-ai/ltx-2.3-22b/image-to-video", audio=True, negative=True, seed=True, end_image=True),
    # Fast endpoints: duration is an integer enum (6..20 even) — snapped, sent as JSON int; i2v ladders 720p→2160p; no `seed` key.
    "ltx-2.5": _family("LTX 2.5", "~30-90s", "cheap", "Lightricks open-source audio-video model. Native audio, up to 20s / 4K (i2v), camera-motion presets.",
                       "lightricks/ltx-2.5/text-to-video/fast", "lightricks/ltx-2.5/image-to-video/fast", duration_int=True, aspect_ratios=("16:9", "9:16"),
                       resolutions=("720p", "1080p", "1440p", "2160p"), resolution_aliases={"2k": "1440p", "4k": "2160p"},
                       durations=(6, 20), duration_enum=tuple(range(6, 21, 2)), duration_cap_by_resolution={"1440p": 10, "2160p": 10}, audio=True,
                       end_image=True, camera_param_key="camera_motion", camera_motions=_LTX_25_CAMERA_MOTIONS),
    # Integer duration 1-15; FAL's audio toggle is `generate_audio_switch` (default off; the managed gateway maps `generate_audio`);
    # aspect_ratio is t2v-only (i2v follows the image).
    "pixverse-v6": _family("Pixverse v6", "~30-90s", "cheap", "Affordable. Negative prompts, optional audio, 1-15s, eight aspect ratios.",
                           "fal-ai/pixverse/v6/text-to-video", "fal-ai/pixverse/v6/image-to-video", duration_int=True, audio_param_key="generate_audio_switch",
                           image_drop_keys=("aspect_ratio",), aspect_ratios=("21:9", "16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16"),
                           resolutions=("360p", "540p", "720p", "1080p"), durations=(1, 15), audio=True, negative=True, seed=True),
    "seedance-2.0-mini": _family("Seedance 2.0 Mini", "~30-90s", "cheap", "ByteDance. Faster/cheaper Seedance tier, audio + lip-sync, 4-15s.",
                                 "bytedance/seedance-2.0/mini/text-to-video", "bytedance/seedance-2.0/mini/image-to-video", aspect_ratios=_SIX_ASPECTS,
                                 resolutions=("480p", "720p"), durations=(4, 15), audio=True, end_image=True),
    # ─── Expensive / premium tier ──────────────────────────────────────
    "veo3.1": _family("Veo 3.1", "~60-120s", "premium", "Google DeepMind. Cinematic, native audio, strong prompt adherence.", "fal-ai/veo3.1",
                      "fal-ai/veo3.1/image-to-video", aspect_ratios=("16:9", "9:16"), resolutions=("720p", "1080p", "4k"), durations=(4, 8), duration_enum=(4, 6, 8),
                      duration_suffix="s", audio=True, negative=True, seed=True),  # wants "4s" not "4"
    "seedance-2.0": _family("Seedance 2.0", "~60-120s", "premium", "ByteDance. Cinematic, synchronized audio + lip-sync, 4-15s.",  # no "auto" aspect, no `seed`
                            "bytedance/seedance-2.0/text-to-video", "bytedance/seedance-2.0/image-to-video", aspect_ratios=_SIX_ASPECTS,
                            resolutions=("480p", "720p", "1080p", "4k"), durations=(4, 15), audio=True, end_image=True),
    "seedance-2.5": _family("Seedance 2.5", "~60-180s", "premium", "ByteDance flagship. Native 30s single-pass, audio in the same latent space, lip-sync.",
                            "bytedance/seedance-2.5/text-to-video", "bytedance/seedance-2.5/image-to-video", aspect_ratios=_SIX_ASPECTS,
                            image_drop_keys=("aspect_ratio",), resolutions=("480p", "720p", "1080p", "4k"), durations=(4, 30), audio=True, end_image=True),  # i2v aspect is "auto" only
    "seedance-2.6": _family("Seedance 2.6", "~60-300s", "premium", "ByteDance. 4-30s single-pass up to 4K, native audio, clip editing and extension.",
                            "bytedance/seedance-2.6/text-to-video", "bytedance/seedance-2.6/image-to-video", aspect_ratios=("auto", *_SIX_ASPECTS),
                            image_drop_keys=("aspect_ratio",), resolutions=("720p", "1080p", "4k"), resolution_aliases={"2160p": "4k"},
                            durations=(4, 30), audio=True, end_image=True, aspect_follows_input=True, strict_duration=True,
                            strict_controls=True),  # 2.5's shape without 480p or drafts
    "minimax-h3": _family("MiniMax H3", "~60-180s", "premium", "MiniMax frontier. Native 2K (up to 4K), 5-15s, seven aspect ratios.",
                          "minimax/h3/text-to-video", "minimax/h3/image-to-video", duration_int=True, image_drop_keys=("aspect_ratio",),  # i2v follows image
                          aspect_ratios=_SIX_ASPECTS, resolutions=("480P", "768P", "2K", "4K"), resolution_aliases=_H3_ALIASES, durations=(5, 15),
                          audio_native=True, seed=True, end_image=True),
    # i2v schema doesn't declare aspect_ratio; unlike base H3, Max declares `seed` on both endpoints; static key is in the schema's required array.
    "minimax-h3-max": _family("MiniMax H3 Max (fal post-train)", "~5-30s", "premium", "fal's post-trained MiniMax H3. Top-ranked quality/prompt "
                              "adherence/aesthetics, 768p in seconds (1080P refinement), 1-15s.", "minimax/h3-max/text-to-video", "minimax/h3-max/image-to-video",
                              duration_int=True, image_drop_keys=("aspect_ratio",), aspect_ratios=_SIX_ASPECTS, resolutions=("480P", "768P", "1080P"),
                              resolution_aliases=_H3_MAX_TURBO_ALIASES, durations=(1, 15), static_payload={"prompt_expansion_mode": "balanced"}, audio_native=True, seed=True,
                              end_image=True),
    # Same schema shape as Max (required prompt_expansion_mode, no i2v aspect_ratio) but adds a 1080P tier; throughput-tuned so
    # it's the fastest premium H3 tier ($0.025-0.08/s list).
    "minimax-h3-max-turbo": _family("MiniMax H3 Max Turbo (fal post-train)", "~5-20s", "premium", "fal's throughput-tuned H3 Max variant. Near-Max "
                                    "quality at a fraction of the price/latency, 480P-1080P, 1-15s.", "minimax/h3-max-turbo/text-to-video",
                                    "minimax/h3-max-turbo/image-to-video", duration_int=True, image_drop_keys=("aspect_ratio",), aspect_ratios=_SIX_ASPECTS,
                                    resolutions=("480P", "768P", "1080P"), resolution_aliases=_H3_MAX_TURBO_ALIASES, durations=(1, 15),
                                    static_payload={"prompt_expansion_mode": "balanced"}, audio_native=True, seed=True, end_image=True),
    # Image-to-video only, with a camera-move preset. The managed gateway fills prompt_expansion_mode itself and refuses it from
    # callers, so it rides only on direct FAL. Duration is an integer up to 15; no aspect_ratio (follows the image).
    "minimax-h3-max-camera": _family("MiniMax H3 Max Camera Controls (fal post-train)", "~5-30s", "premium", "H3 Max image-to-video with "
                                     "13 camera-move presets (truck, pedestal, dolly, pan, tilt, roll, s-curve), 480P-1080P, 1-15s.", None,
                                     "minimax/h3-max/camera-controls", duration_int=True, resolutions=("480P", "768P", "1080P"),
                                     resolution_aliases=_H3_MAX_TURBO_ALIASES, durations=(1, 15), direct_static_payload={"prompt_expansion_mode": "balanced"},
                                     seed=True, camera_param_key="free_camera_preset", camera_motions=_H3_MAX_CAMERA_PRESETS),
    "flux-3": _family("FLUX 3 (via FAL)", "~60-120s", "premium", "Black Forest Labs frontier video. Native audio, 5-20s, 8 aspect ratios.",
                      "blackforestlabs/flux-3/text-to-video", "blackforestlabs/flux-3/image-to-video", duration_int=True,  # enum "auto" | 5..20 ints
                      aspect_ratios=("21:9", "2:1", "16:9", "4:3", "1:1", "3:4", "9:16"), resolutions=("720p", "1080p", "1440p", "2160p"), durations=(5, 20), audio=True),
    "grok-imagine-1.5": _family("Grok Imagine 1.5 (via FAL)", "~30-90s", "premium", "xAI. Fast stylized video with audio, 1-15s, cheap per second.",
                                "xai/grok-imagine-video/v1.5/text-to-video", "xai/grok-imagine-video/v1.5/image-to-video", duration_int=True,
                                image_drop_keys=("aspect_ratio",),  # aspect is t2v-only; `generate_audio` is a real toggle (unset = audio on)
                                aspect_ratios=("21:9", "5:2", "16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16"), resolutions=("480p", "720p", "1080p"),
                                durations=(1, 15), audio=True, end_image=True, video_input=media_ops.GROK_EDIT),
    # v1.1 (Aug 2026) added text-to-video and a 360p-4k resolution enum; v1.0 was image-only.
    "gemini-omni-flash": _family("Gemini Omni Flash 1.1 (via FAL)", "~60-120s", "premium", "Google. Text & image to video with native audio, physics-grounded motion, up to 4K, 3-10s.",
                                 "google/gemini-omni-flash/v1.1/text-to-video", "google/gemini-omni-flash/v1.1/image-to-video", duration_int=True,
                                 aspect_ratios=("16:9", "9:16"), resolutions=("360p", "720p", "1080p", "4k"), durations=(3, 10), audio_native=True,
                                 end_image=True),
    # ─── Tiers the managed gateway already runs (#149304) ─────────────
    # Each row mirrors fal's live OpenAPI for both endpoints and the Portal FAL rule for the same ids: keys outside both are never sent.
    # end_image / camera_* are set only where the vendor i2v schema AND the Portal rule both take them. Kling 2.5 Turbo Pro names
    # its end frame `tail_image_url`: direct FAL gets that key (end_image_key); the managed gateway takes `end_image_url` and maps it.
    "seedance-2.0-fast": _family("Seedance 2.0 Fast", "~30-90s", "cheap", "ByteDance. Faster Seedance 2.0 tier, audio + lip-sync, 4-15s, 480p/720p.",
                                 "bytedance/seedance-2.0/fast/text-to-video", "bytedance/seedance-2.0/fast/image-to-video", aspect_ratios=_SIX_ASPECTS,
                                 resolutions=("480p", "720p"), durations=(4, 15), audio=True, end_image=True),
    "seedance-1.0-pro": _family("Seedance 1.0 Pro", "~60-120s", "premium", "ByteDance. Silent clips, 2-12s, up to 1080p.",
                                "fal-ai/bytedance/seedance/v1/pro/text-to-video", "fal-ai/bytedance/seedance/v1/pro/image-to-video",
                                aspect_ratios=_SIX_ASPECTS, resolutions=("480p", "720p", "1080p"), durations=(2, 12), seed=True, end_image=True),
    "seedance-1.0-pro-fast": _family("Seedance 1.0 Pro Fast", "~30-60s", "cheap", "ByteDance. Fast silent clips, 2-12s, up to 1080p.",
                                     "fal-ai/bytedance/seedance/v1/pro/fast/text-to-video", "fal-ai/bytedance/seedance/v1/pro/fast/image-to-video",
                                     aspect_ratios=_SIX_ASPECTS, resolutions=("480p", "720p", "1080p"), durations=(2, 12), seed=True),
    # Kling turbo/O-series/2.x: string duration enums; t2v declares aspect_ratio, i2v follows the image; no resolution or seed keys.
    # 3.0 Turbo has no audio toggle but its clips carry an AAC track (measured), so it is audio_native.
    "kling-v3-turbo": _family("Kling 3.0 Turbo", "~30-90s", "premium", "Kuaishou. Faster Kling 3.0, 3-15s, audio track always on.",
                              "fal-ai/kling-video/v3/turbo/standard/text-to-video", "fal-ai/kling-video/v3/turbo/standard/image-to-video",
                              image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"), durations=(3, 15), audio_native=True),
    "kling-v3-turbo-pro": _family("Kling 3.0 Turbo Pro", "~30-90s", "premium", "Kuaishou. Faster Kling 3.0 Pro, 3-15s, audio track always on.",
                                  "fal-ai/kling-video/v3/turbo/pro/text-to-video", "fal-ai/kling-video/v3/turbo/pro/image-to-video",
                                  image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"), durations=(3, 15), audio_native=True),
    "kling-v2.6-pro": _family("Kling 2.6 Pro", "~60-120s", "premium", "Kuaishou. Native audio, 5 or 10s, negative prompts.",
                              "fal-ai/kling-video/v2.6/pro/text-to-video", "fal-ai/kling-video/v2.6/pro/image-to-video", image_param_key="start_image_url",
                              image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"), durations=(5, 10), duration_enum=(5, 10),
                              audio=True, negative=True, end_image=True),
    "kling-v2.5-turbo-pro": _family("Kling 2.5 Turbo Pro", "~60-120s", "premium", "Kuaishou. Fast silent clips, 5 or 10s, negative prompts.",
                                    "fal-ai/kling-video/v2.5-turbo/pro/text-to-video", "fal-ai/kling-video/v2.5-turbo/pro/image-to-video",
                                    image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"), durations=(5, 10), duration_enum=(5, 10),
                                    negative=True, end_image=True, end_image_key="tail_image_url"),
    # Wan 2.6/2.5: string duration enums, t2v-only aspect_ratio, `seed` + `negative_prompt`.
    "wan-2.6": _family("Wan 2.6", "~60-180s", "premium", "Alibaba. 5/10/15s, 720p-1080p, multi-shot prompts.", "wan/v2.6/text-to-video",
                       "wan/v2.6/image-to-video", image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4"),
                       resolutions=("720p", "1080p"), durations=(5, 15), duration_enum=(5, 10, 15), negative=True, seed=True),
    "wan-2.5": _family("Wan 2.5 Preview", "~60-180s", "cheap", "Alibaba. 5 or 10s, 480p-1080p.", "fal-ai/wan-25-preview/text-to-video",
                       "fal-ai/wan-25-preview/image-to-video", image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"),
                       resolutions=("480p", "720p", "1080p"), durations=(5, 10), duration_enum=(5, 10), negative=True, seed=True),
    # Wan 2.2: length comes from the endpoint's frame count (no duration key); aspect_ratio is valid on both endpoints.
    "wan-2.2": _family("Wan 2.2 A14B", "~60-180s", "cheap", "Alibaba open weights. Short clips at 480p-720p.", "fal-ai/wan/v2.2-a14b/text-to-video",
                       "fal-ai/wan/v2.2-a14b/image-to-video", aspect_ratios=("16:9", "9:16", "1:1"), resolutions=("480p", "580p", "720p"),
                       negative=True, seed=True, end_image=True),
    "wan-2.2-turbo": _family("Wan 2.2 A14B Turbo", "~10-30s", "cheap", "Alibaba open weights, flat price per clip, 480p-720p.",
                             "fal-ai/wan/v2.2-a14b/text-to-video/turbo", "fal-ai/wan/v2.2-a14b/image-to-video/turbo",
                             aspect_ratios=("16:9", "9:16", "1:1"), resolutions=("480p", "580p", "720p"), seed=True, end_image=True),
    "wan-2.2-5b": _family("Wan 2.2 5B", "~30-60s", "cheap", "Alibaba small open model, flat price per clip, 580p-720p.", "fal-ai/wan/v2.2-5b/text-to-video",
                          "fal-ai/wan/v2.2-5b/image-to-video", aspect_ratios=("16:9", "9:16", "1:1"), resolutions=("580p", "720p"), negative=True, seed=True),
    # Hailuo (MiniMax): 6 or 10s on standard tiers, a fixed length on pro; no aspect, seed or audio keys. Hailuo 02 standard i2v
    # takes resolution 512P/768P; its t2v has no resolution key (text_drop_keys), so text jobs keep the endpoint's 768P.
    "hailuo-2.3": _family("Hailuo 2.3", "~60-180s", "premium", "MiniMax. Expressive motion, 6 or 10s.", "fal-ai/minimax/hailuo-2.3/standard/text-to-video",
                          "fal-ai/minimax/hailuo-2.3/standard/image-to-video", durations=(6, 10), duration_enum=(6, 10)),
    "hailuo-2.3-pro": _family("Hailuo 2.3 Pro", "~60-180s", "premium", "MiniMax. 1080p top tier, fixed length.", "fal-ai/minimax/hailuo-2.3/pro/text-to-video",
                              "fal-ai/minimax/hailuo-2.3/pro/image-to-video"),
    "hailuo-02": _family("Hailuo 02", "~60-180s", "cheap", "MiniMax. 768p (512p i2v drafts), 6 or 10s.", "fal-ai/minimax/hailuo-02/standard/text-to-video",
                         "fal-ai/minimax/hailuo-02/standard/image-to-video", text_drop_keys=("resolution",), resolutions=("512P", "768P"),
                         resolution_aliases=_HAILUO_02_ALIASES, durations=(6, 10), duration_enum=(6, 10), end_image=True),
    "hailuo-02-pro": _family("Hailuo 02 Pro", "~60-180s", "premium", "MiniMax. 1080p, fixed length.", "fal-ai/minimax/hailuo-02/pro/text-to-video",
                             "fal-ai/minimax/hailuo-02/pro/image-to-video", end_image=True),
    "grok-imagine": _family("Grok Imagine (via FAL)", "~30-90s", "cheap", "xAI. Silent stylized clips, 1-15s, 480p/720p.",
                            "xai/grok-imagine-video/text-to-video", "xai/grok-imagine-video/image-to-video", duration_int=True,
                            image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "4:3", "3:2", "1:1", "2:3", "3:4", "9:16"),
                            resolutions=("480p", "720p"), durations=(1, 15)),
    # LTX: integer duration enums. 2.3 Fast runs past 10s only at 1080p; 2.5 Pro stops at 10s.
    "ltx-2.3-fast": _family("LTX 2.3 Fast", "~30-90s", "cheap", "Lightricks. Native audio, 6-20s, 1080p-4K.", "fal-ai/ltx-2.3/text-to-video/fast",
                            "fal-ai/ltx-2.3/image-to-video/fast", duration_int=True, aspect_ratios=("16:9", "9:16"), resolutions=("1080p", "1440p", "2160p"),
                            resolution_aliases={"2k": "1440p", "4k": "2160p"}, durations=(6, 20), duration_enum=tuple(range(6, 21, 2)),
                            duration_cap_by_resolution={"1440p": 10, "2160p": 10}, audio=True, end_image=True),
    "ltx-2.5-pro": _family("LTX 2.5 Pro", "~60-120s", "premium", "Lightricks. Higher-fidelity LTX 2.5, native audio, 6-10s, 720p/1080p.",
                           "lightricks/ltx-2.5/text-to-video/pro", "lightricks/ltx-2.5/image-to-video/pro", duration_int=True,
                           aspect_ratios=("16:9", "9:16"), resolutions=("720p", "1080p"), durations=(6, 10), duration_enum=(6, 8, 10), audio=True, end_image=True,
                           camera_param_key="camera_motion", camera_motions=_LTX_25_CAMERA_MOTIONS),
    # Kling 3.0 core tiers: t2v declares aspect_ratio, i2v derives it from `start_image_url`; string duration enum "3".."15";
    # generate_audio is a real toggle (default on, audio-on costs more); no resolution or seed keys in the v3 schemas.
    "kling-v3": _family("Kling 3.0 (Standard)", "~60-180s", "premium", "Kuaishou frontier core model. Cinematic motion, native audio, 3-15s.",
                        "fal-ai/kling-video/v3/standard/text-to-video", "fal-ai/kling-video/v3/standard/image-to-video", image_param_key="start_image_url",
                        image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"), durations=(3, 15), audio=True, negative=True, end_image=True),
    "kling-v3-pro": _family("Kling 3.0 Pro", "~60-180s", "premium", "Kling 3.0 top quality tier. Cinematic motion, native audio, 3-15s.",
                            "fal-ai/kling-video/v3/pro/text-to-video", "fal-ai/kling-video/v3/pro/image-to-video", image_param_key="start_image_url",
                            image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"), durations=(3, 15), audio=True, negative=True, end_image=True),
    "kling-v3-4k": _family("Kling v3 4K", "~120-300s", "premium", "4K output, native audio (Chinese/English), 3-15s.", "fal-ai/kling-video/v3/4k/text-to-video",
                           "fal-ai/kling-video/v3/4k/image-to-video", image_param_key="start_image_url", image_drop_keys=("aspect_ratio",),
                           aspect_ratios=("16:9", "9:16", "1:1"), durations=(3, 15), audio=True, negative=True, end_image=True),  # no `seed` key
    # Kling O3: t2v declares aspect_ratio, i2v derives it from the image; string duration 3-15; generate_audio is a real toggle
    # (default off, audio-on costs more); no resolution or seed keys in the O3 schema.
    "kling-o3": _family("Kling O3 (Standard)", "~60-180s", "premium", "Kuaishou frontier. Multi-shot native storytelling, optional audio, 3-15s.",
                        "fal-ai/kling-video/o3/standard/text-to-video", "fal-ai/kling-video/o3/standard/image-to-video",
                        image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1"), durations=(3, 15), audio=True, end_image=True),
    # Kling 4.5 Preview (Dec 2026): integer duration 3-45, 480p (draft) / 1080p, i2v takes `start_image_url` and follows the image's
    # aspect; neither endpoint declares `seed`, `negative_prompt` or an audio toggle (output always carries an audio track).
    # i2v also takes an optional `end_image_url` beside `start_image_url` on both routes (managed: hermes-portal#2733, rollout
    # switch `kling_45_end_frame`). An omitted duration sends 10s explicitly, matching fal's schema default (a `null` duration
    # would run 30s; the gateway refuses null and fills 10 too), so both routes bill the same clip. An unsupported resolution (the
    # tool's 720p default) is dropped and the endpoint renders 1080p: 10s at 1080p is ~$1.97.
    "kling-v4.5-preview": _family("Kling 4.5 Preview", "~60-240s", "premium", "Kuaishou. Long single-pass clips (3-45s), native audio, 1080p or cheap 480p drafts. "
                                  "Omitted duration sends 10s (~$1.97 at 1080p); omitted resolution renders 1080p.",
                                  "kling/v4.5-preview/text-to-video", "kling/v4.5-preview/image-to-video", image_param_key="start_image_url",
                                  duration_int=True, image_drop_keys=("aspect_ratio",), aspect_ratios=("21:9", "16:9", "4:3", "1:1", "3:4", "9:16"),
                                  resolutions=("480p", "1080p"), durations=(3, 45), default_duration=10, audio_native=True,
                                  end_image=True, end_image_rollout="kling_45_end_frame"),
    # Wan 3.0: i2v takes `start_image_url`; both modalities accept aspect_ratio (schema default "adaptive" is left to the endpoint);
    # integer duration 2-30 (None = smart duration); FAL's audio toggle key is `audio` (the managed gateway takes `generate_audio` and
    # maps it); `seed` on both endpoints.
    "wan-3.0": _family("Wan 3.0", "~60-180s", "premium", "Alibaba latest gen. 2-30s clips, native audio, up to 1080p, lip-sync.",
                       "alibaba/wan-3.0/text-to-video", "alibaba/wan-3.0/image-to-video", image_param_key="start_image_url", duration_int=True,
                       audio_param_key="audio", aspect_ratios=("16:9", "4:3", "1:1", "3:4", "9:16"), resolutions=("480p", "720p", "1080p"),
                       durations=(2, 30), audio=True, seed=True, end_image=True),
    "wan-3.0-prime": _family("Wan 3.0 Prime", "~60-180s", "premium", "Alibaba premium tier. Faster iteration, higher fidelity, 2-30s, native audio.",
                             "alibaba/wan-3.0-prime/text-to-video", "alibaba/wan-3.0-prime/image-to-video", image_param_key="start_image_url",
                             duration_int=True, audio_param_key="audio", aspect_ratios=("16:9", "4:3", "1:1", "3:4", "9:16"),
                             resolutions=("480p", "720p", "1080p"), durations=(2, 30), audio=True, seed=True, end_image=True),
    # Wan 2.7: integer duration enum 2..15, aspect_ratio on t2v only (i2v follows the image), `seed` + `negative_prompt` on both;
    # audio is auto-generated when no audio_url is given (no toggle key).
    "wan-2.7": _family("Wan 2.7", "~60-180s", "premium", "Alibaba. 1080p, auto audio, multi-shot prompts, 2-15s.",
                       "fal-ai/wan/v2.7/text-to-video", "fal-ai/wan/v2.7/image-to-video", duration_int=True, image_drop_keys=("aspect_ratio",),
                       aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4"), resolutions=("720p", "1080p"), durations=(2, 15),
                       audio_native=True, negative=True, seed=True, end_image=True),
    # v1.1 publishes the full schema: integer duration 3-15, nine aspect ratios (t2v only — i2v follows the image), 720p/1080p,
    # `seed` on both endpoints, audio always on (no generate_audio key).
    "happy-horse": _family("Happy Horse 1.1", "~60-120s", "premium", "Alibaba flagship. 1080p, native audio + multilingual lip-sync, 3-15s, nine aspect ratios.",
                           "alibaba/happy-horse/v1.1/text-to-video", "alibaba/happy-horse/v1.1/image-to-video", duration_int=True,
                           image_drop_keys=("aspect_ratio",), aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "9:21", "5:4", "4:5"),
                           resolutions=("720p", "1080p"), durations=(3, 15), audio_native=True, seed=True),
    # HappyWan (Dec 2026): Wan 3.0 schema shape (i2v `start_image_url`, `audio` toggle, integer duration, adaptive aspect default)
    # with a 2-45s range; no `seed` / `negative_prompt` keys on either endpoint. Prime shares the schema at a higher tier.
    # Both i2v endpoints take an optional `end_image_url` (vendor schema and Portal rule), on both routes.
    "happy-wan": _family("HappyWan", "~60-180s", "premium", "Alibaba. Long single-pass clips (2-45s), native audio, 480p-1080p, six aspects.",
                         "alibaba/happy-wan/text-to-video", "alibaba/happy-wan/image-to-video", image_param_key="start_image_url",
                         duration_int=True, audio_param_key="audio", aspect_ratios=_SIX_ASPECTS, resolutions=("480p", "720p", "1080p"),
                         durations=(2, 45), audio=True, end_image=True),
    "happy-wan-prime": _family("HappyWan Prime", "~60-180s", "premium", "Alibaba HappyWan top tier. Higher fidelity, 2-45s, native audio, up to 4K.",
                               "alibaba/happy-wan/prime/text-to-video", "alibaba/happy-wan/prime/image-to-video", image_param_key="start_image_url",
                               duration_int=True, audio_param_key="audio", aspect_ratios=_SIX_ASPECTS, resolutions=("480p", "720p", "1080p", "4k"),
                               resolution_aliases={"2160p": "4k"},
                               durations=(2, 45), audio=True, end_image=True),
    # Muse Video 2 (Meta, Dec 2026): 720p only, integer duration 4-30 (endpoint default 5), audio always on, and no `seed`,
    # `negative_prompt`, end frame or audio toggle on any endpoint. Reference and source-clip jobs: references.REFERENCE_SPECS.
    "muse-video-2": _family("Muse Video 2 (Meta)", "~60-180s", "premium", "Meta. Dialogue and sound, 4-30s at 720p, clip edits and swaps, mixed references.",
                            "meta/muse-video-2/text-to-video", "meta/muse-video-2/image-to-video", duration_int=True, aspect_ratios=_SIX_ASPECTS,
                            resolutions=("720p",), durations=(4, 30), audio_native=True, aspect_follows_input=True, strict_duration=True,
                            strict_controls=True, prompt_limits={"image": 31964, "text": 32000, "reference": 32000}),
    # Talking avatar only: image + speech in, no text/image-to-video endpoint. Length follows `duration` (num_frames), not the audio.
    "infinitalk": _family("Infinitalk (talking avatar)", "~60-180s", "cheap", "Lip-synced talking avatar from a face image and a speech clip, 2-28s.",
                          None, None, resolutions=("480p", "720p"), durations=(2, 28), seed=True, upscale=False, audio_input=media_ops.INFINITALK),
}

DEFAULT_MODEL = "pixverse-v6"  # cheap, both modalities, sane defaults

# family id -> (endpoint stem, when fal stops running it, fal's replacement). fal can keep answering a retired id with the
# replacement's clip (Seedance 1.5 Pro returns MiniMax H3), so a saved pick is refused by name, never rendered as another model.
# Dates and replacements: ``retires_at`` / ``replacement`` in https://api.fal.ai/v1/models?endpoint_id=<id>.
_RETIRED_FAMILIES: dict[str, tuple[str, datetime, Optional[str]]] = {
    "luma-ray-3.2": ("luma/agent/ray/v3.2", datetime(2026, 12, 28, tzinfo=UTC), None),  # no notice: fal's API answers 404 since at least this day
    "seedance-1.5-pro": ("fal-ai/bytedance/seedance/v1.5/pro", datetime(2026, 11, 11, 8, tzinfo=UTC), "minimax-h3-max"),
    "wan-2.2": ("fal-ai/wan/v2.2-a14b", datetime(2027, 1, 4, 8, tzinfo=UTC), "minimax-h3-max"),
    "wan-2.2-turbo": ("fal-ai/wan/v2.2-a14b", datetime(2027, 1, 4, 8, tzinfo=UTC), "minimax-h3-max-turbo"),
    "wan-2.2-5b": ("fal-ai/wan/v2.2-5b", datetime(2027, 1, 4, 8, tzinfo=UTC), "minimax-h3-max-turbo"),
}


def _retirement(selected: str) -> Optional[tuple[datetime, Optional[str]]]:
    """``(date, replacement)`` once fal has stopped running the selected family or endpoint, else None."""
    key = (_normalize_family_key(selected) or selected).strip().rstrip("/")
    for fid, (stem, gone, replacement) in _RETIRED_FAMILIES.items():
        if (key == fid or key.endswith(f"/{fid}") or key == stem or key.startswith(f"{stem}/")) and datetime.now(UTC) >= gone:
            return gone, replacement
    return None


def _clamp_duration(family: dict[str, Any], duration: Optional[int], resolution: Optional[str] = None) -> Optional[int]:
    """Snap to the nearest ``duration_enum`` entry when the family declares one, else clamp into the ``durations``
    ``(min, max)`` range; None stays None (endpoint default). A ``duration_cap_by_resolution`` ceiling for the resolved
    *resolution* is applied last (fal rejects LTX 2.5 >10s at 1440p/2160p)."""
    if duration is None:
        return None
    enum = family.get("duration_enum")
    if enum:
        clamped = min(enum, key=lambda d: abs(d - duration))
    else:
        lo, hi = family["durations"]
        clamped = max(lo, min(hi, duration))
    cap = (family.get("duration_cap_by_resolution") or {}).get(resolution)
    return clamped if cap is None else min(clamped, cap)


def _media_spec(meta: dict[str, Any], kind: str) -> Optional[dict[str, Any]]:
    return meta.get(f"{kind}_input")


def _media_caps(meta: dict[str, Any], family_id: str = "") -> dict[str, Any]:
    """The ``video_input`` / ``audio_input`` capability views of a family (what check_media_request judges); a family with
    clip operations (``video_ops``) advertises those as its ``video_input``."""
    caps = {f"{k}_input": media_ops.spec_summary(spec) for k in ("video", "audio") if (spec := _media_spec(meta, k))}
    if (ops := video_ops.video_input_capability(family_id)) is not None:
        caps["video_input"] = ops
    return caps


def _modalities(meta: dict[str, Any], family_id: str = "") -> list[str]:
    """Inputs the family can take: text/image endpoints, plus "video" (edit/extend) and "audio" (avatar; its image is required)."""
    mods = [m for m in ("text", "image") if meta[f"{m}_endpoint"]]
    audio = _media_spec(meta, "audio")
    if audio and audio.get("requires_image") and "image" not in mods:
        mods.append("image")
    return mods + [k for k in ("video", "audio") if _media_spec(meta, k) or (k == "video" and family_id in video_ops.VIDEO_OPS)]


def _family_endpoints(meta: dict[str, Any]) -> list[str]:
    eps = [meta["text_endpoint"], meta["image_endpoint"]] + [(s or {}).get("endpoint") for s in (meta.get("video_input"), meta.get("audio_input"))]
    return [ep for ep in eps if isinstance(ep, str)]


_MODALITY_LEAVES = ("text-to-video", "image-to-video")


def _normalize_family_key(c: str) -> Optional[str]:
    """Family id for a selection, or None. Accepted forms, tried in this order: a family id, a declared endpoint,
    including a reference one, ``<vendor>/<family id>`` (``lightricks/ltx-2.5``), then an endpoint stem whose next segment is the modality leaf
    (``bytedance/seedance-2.0/mini``) when exactly one family owns it. Surrounding whitespace and trailing slashes are
    ignored. No segment scan: ``.../seedance-2.0/mni/...`` must not bill full-price Seedance 2.0."""
    c = c.strip().rstrip("/")
    if not c or c in FAL_FAMILIES:
        return c or None
    endpoints = [(fid, ep) for fid, meta in FAL_FAMILIES.items() for ep in _family_endpoints(meta)]
    vendor, _, bare = c.partition("/")
    for hits in ({fid for fid, ep in endpoints if c == ep} | references.families_at(c, FAL_FAMILIES),
                 {fid for fid, ep in endpoints if fid == bare and ep.split("/", 1)[0] == vendor},
                 {fid for fid, ep in endpoints if ep.startswith(c + "/") and ep[len(c) + 1:].split("/", 1)[0] in _MODALITY_LEAVES}):
        if hits:
            return hits.pop() if len(hits) == 1 else None  # an ambiguous stem is refused, not guessed
    return None


def _selected_family(explicit: Optional[str]) -> tuple[str, str]:
    """Return the first nonblank choice and its source, without substituting an unknown model."""
    import os
    try:
        from hermes_cli.config import load_config
        cfg = load_config()
    except Exception as exc:
        logger.debug("Could not load video_gen config: %s", exc, exc_info=True)
        cfg = None
    cfg = cfg.get("video_gen") if isinstance(cfg, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    fal_cfg = cfg.get("fal") if isinstance(cfg.get("fal"), dict) else {}
    for source, choice in (
        # video_gen.model before the env var: video_generate passes it as the explicit model, so dispatch, its schema and
        # capabilities() must all rank it the same way.
        ("model argument", explicit), ("video_gen.model", cfg.get("model")), ("FAL_VIDEO_MODEL", os.environ.get("FAL_VIDEO_MODEL")),
        ("video_gen.fal.model", fal_cfg.get("model")),
    ):
        if isinstance(choice, str) and choice.strip():
            return choice.strip(), source
    return DEFAULT_MODEL, "default"


def _resolve_family(explicit: Optional[str]) -> tuple[str, dict[str, Any]]:
    """Resolve the selected family; only an absent selection uses the default."""
    selected, source = _selected_family(explicit)
    if retired := _retirement(selected):
        gone, replacement = retired
        raise ValueError(f"FAL video model {selected!r} (selected by {source}) was retired: fal no longer runs it as of {gone:%Y-%m-%d}. "
                         + (f"fal's replacement is {replacement}. " if replacement else "")
                         + "Choose a model in `hermes tools` → Video Generation.")
    fid = _normalize_family_key(selected)
    if not fid:
        raise ValueError(f"Unknown FAL video family {selected!r} selected by {source}. "
                         f"Known families: {', '.join(f for f in FAL_FAMILIES if not _retirement(f))}. Choose one in `hermes tools` → Video Generation.")
    return fid, FAL_FAMILIES[fid]


def _build_payload(family: dict[str, Any], *, prompt: str, image_url: Optional[str], duration: Optional[int], aspect_ratio: str,
                   resolution: str, negative_prompt: Optional[str], audio: Optional[bool], seed: Optional[int],
                   end_image_url: Optional[str] = None, camera_motion: Optional[str] = None, managed: bool = False) -> dict[str, Any]:
    """Build a family-specific payload, dropping keys the family doesn't declare (unsupported enums → endpoint default).

    ``managed`` shapes for the Nous gateway's public contract: the audio toggle is always ``generate_audio`` (the gateway maps it
    to FAL's native key) and ``direct_static_payload`` is left for the gateway to fill. End frame and camera move must already
    be validated against the family (:func:`_input_refusal`)."""
    resolved = (family.get("resolution_aliases") or {}).get((resolution or "").lower(), resolution)
    if duration is None:
        duration = family.get("default_duration")
    clamped = _clamp_duration(family, duration, resolved) if family["durations"] else None
    payload: dict[str, Any] = {key: value for ok, key, value in (
        (prompt, "prompt", prompt),
        (image_url, family.get("image_param_key") or "image_url", image_url),
        # Newer endpoints declare no `seed` and the managed gateway forwards whatever we send — gate on the family.
        (seed is not None and family.get("seed", True), "seed", seed),
        (family["aspect_ratios"] and aspect_ratio in family["aspect_ratios"], "aspect_ratio", aspect_ratio),
        (family["resolutions"] and resolved in family["resolutions"], "resolution", resolved),
        # FAL's queue API types duration as a string ("8" not 8) unless the family says int; veo3.1 also wants a unit suffix.
        (clamped is not None, "duration", clamped if family.get("duration_int") else f"{clamped}{family.get('duration_suffix', '')}"),
        # Wan 3.0 calls it `audio` on FAL; the managed gateway's public field is always `generate_audio`.
        (family["audio"] and audio is not None, "generate_audio" if managed else family.get("audio_param_key") or "generate_audio", bool(audio)),
        (family["negative"] and negative_prompt, "negative_prompt", negative_prompt),
        (image_url and end_image_url and family["end_image"], "end_image_url" if managed else family.get("end_image_key") or "end_image_url", end_image_url),
        (camera_motion and family["camera_motions"], family.get("camera_param_key", ""), camera_motion),
    ) if ok}
    for key in family.get("image_drop_keys" if image_url else "text_drop_keys", ()):  # keys that modality's endpoint rejects outright
        payload.pop(key, None)
    statics = {**(family.get("static_payload") or {}), **({} if managed else family.get("direct_static_payload") or {})}
    for key, value in statics.items():  # constants the endpoint always requires
        payload.setdefault(key, value)
    return payload


def _takes_end_image(family: dict[str, Any], *, managed: bool) -> bool:
    """End frame on this route: ``end_image_rollout`` names the managed rollout switch a family's gateway support depends on."""
    return bool(family["end_image"]) and (not managed or references.rollout_enabled(family.get("end_image_rollout")))


def _end_image_pending(family: dict[str, Any], *, managed: bool) -> Optional[str]:
    """Why this family's end frame is held back on the managed route (its rollout switch is off), else None."""
    key = family.get("end_image_rollout")
    return references.rollout_reason(key) if managed and family["end_image"] and key and not references.rollout_enabled(key) else None


def _input_refusal(family_id: str, family: dict[str, Any], *, image_url: Optional[str], end_image_url: Optional[str],
                   camera_motion: Optional[str], managed: bool = False) -> Optional[tuple[str, str]]:
    """``(error, error_type)`` when an end frame or camera move cannot be honoured by this family, else None. Refused rather
    than dropped: the caller chose them on purpose, and a silent drop would bill a job that ignores the choice."""
    if end_image_url and (pending := _end_image_pending(family, managed=managed)):
        return f"FAL family {family_id}: end_image_url — {pending}.", "end_image_pending_rollout"
    if end_image_url and not _takes_end_image(family, managed=managed):
        takes = ", ".join(fid for fid, meta in FAL_FAMILIES.items() if _takes_end_image(meta, managed=managed) and not _retirement(fid))
        return (f"FAL family {family_id} does not take an end frame (end_image_url). Leave it out, or pick a family that does in "
                f"`hermes tools` → Video Generation: {takes}.", "end_image_unsupported")
    if end_image_url and not image_url:
        return "end_image_url needs image_url: an end frame pins the last frame of an image-to-video job.", "end_image_without_start"
    motions = family["camera_motions"]
    if camera_motion and not motions:
        takes = ", ".join(fid for fid, meta in FAL_FAMILIES.items() if meta["camera_motions"])
        return f"FAL family {family_id} has no camera controls (camera_motion). Families that do: {takes}.", "camera_motion_unsupported"
    if camera_motion and camera_motion not in motions:
        return f"camera_motion '{camera_motion}' is not one of {family_id}'s: {', '.join(motions)}.", "invalid_camera_motion"
    return None


def _video_url_from_result(result: Any) -> tuple[Any, Optional[str]]:
    """Return ``(video_field, url)`` from a FAL result dict (url None if absent)."""
    video = result.get("video") if isinstance(result, dict) else None
    url = video.get("url") if isinstance(video, dict) else video if isinstance(video, str) else None
    return video, url or None


_fal_client: Any = None
_fal_client_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Managed FAL gateway (Nous Subscription)
# ---------------------------------------------------------------------------

_managed_fal_video_client: Any = None
_managed_fal_video_client_config: Any = None
_managed_fal_video_client_lock = threading.Lock()


def _load_fal_client() -> Any:
    """Lazy-load ``fal_client`` once via ``tools.fal_common``."""
    global _fal_client
    with _fal_client_lock:
        if _fal_client is None:
            from tools.fal_common import import_fal_client
            _fal_client = import_fal_client()
        return _fal_client


def _resolve_managed_fal_video_gateway():
    """Resolve the FAL video route from the stored ``video_gen`` selection: ``"nous"`` → managed only (unentitled ⇒
    selection-naming error); other stored provider → direct only (missing FAL_KEY ⇒ error); never-configured → autodetect."""
    from tools.managed_tool_gateway import resolve_managed_tool_gateway
    from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, fal_key_is_configured, read_selection, selection_error
    selected = read_selection("video_gen")
    if selected == NOUS_MANAGED_PROVIDER:
        gateway = resolve_managed_tool_gateway("fal-queue")
        if gateway is None:
            raise ValueError(selection_error("video_gen", NOUS_MANAGED_PROVIDER, "the Nous Tool Gateway is not available (not entitled or unreachable)"))
        return gateway
    if selected is not None:
        if not fal_key_is_configured():
            raise ValueError(selection_error("video_gen", selected, "FAL_KEY is not set"))
        return None
    return None if fal_key_is_configured() else resolve_managed_tool_gateway("fal-queue")


def _fal_video_available() -> bool:
    """True if the selected (or, never-configured, any) FAL backend is reachable; raises on a stored-but-broken selection."""
    from tools.tool_backend_helpers import fal_key_is_configured
    return _resolve_managed_fal_video_gateway() is not None or fal_key_is_configured()


def _managed_route() -> bool:
    """True when calls go through the Nous managed gateway (capability reporting; never raises)."""
    try:
        return _resolve_managed_fal_video_gateway() is not None
    except ValueError:  # a stored selection that cannot run: generate() reports it; capabilities fall back to direct
        return False


def _reference_capabilities(family_id: str, family: dict[str, Any], *, managed: bool) -> dict[str, Any]:
    """Reference counts plus ``unsupported_reasons`` (inputs the route holds back pending a gateway rollout)."""
    caps = references.capability_fields(family_id, managed=managed)
    reasons = {**caps.pop("unsupported_reasons", {}),
               **({"end_image_url": pending} if (pending := _end_image_pending(family, managed=managed)) else {})}
    return {**caps, **({"unsupported_reasons": reasons} if reasons else {})}


def _get_managed_fal_video_client(managed_gateway):
    """Reuse the managed FAL client so its internal httpx.Client is not leaked per call."""
    global _managed_fal_video_client, _managed_fal_video_client_config
    from tools.fal_common import _ManagedFalSyncClient
    client_config = (managed_gateway.gateway_origin.rstrip("/"), managed_gateway.nous_user_token)
    with _managed_fal_video_client_lock:
        if _managed_fal_video_client is None or _managed_fal_video_client_config != client_config:
            _managed_fal_video_client = _ManagedFalSyncClient(_load_fal_client(), key=managed_gateway.nous_user_token,
                                                              queue_run_origin=managed_gateway.gateway_origin)
            _managed_fal_video_client_config = client_config
        return _managed_fal_video_client


def _gateway_refusal_detail(exc: BaseException) -> Optional[str]:
    """``CODE: message (code: …, field: …)`` from a managed-gateway JSON error body (e.g. a media op's
    ``FAL_VIDEO_SOURCE_NOT_OWNED``), else None, so a refusal is reported as itself, not as a disabled model."""
    response = getattr(exc, "response", None)
    try:
        error = response.json().get("error") if response is not None else None
    except (ValueError, AttributeError):  # non-JSON body, or JSON that is not an object
        return None
    if not isinstance(error, dict) or not (error.get("code") or error.get("message")):
        return None
    details = error.get("details") if isinstance(error.get("details"), dict) else {}
    tags = ", ".join(f"{k}: {details[k]}" for k in ("code", "field") if details.get(k))
    return f"{error.get('code') or 'error'}: {error.get('message') or ''}".rstrip(": ") + (f" ({tags})" if tags else "")


def _wait_for_result(handle: Any) -> Any:
    """Block on a submitted queue job (text/image path and media ops share this one call site)."""
    from tools.fal_common import wait_fal_queue_result
    return wait_fal_queue_result(handle)


def _endpoint_label(endpoint: str) -> str:
    """The family's display name when one family alone runs this endpoint, else the endpoint."""
    owners = references.families_at(endpoint, FAL_FAMILIES) | {
        fid for fid, meta in FAL_FAMILIES.items()
        if endpoint in (meta["text_endpoint"], meta["image_endpoint"], *(op.endpoint for op in (video_ops.VIDEO_OPS.get(fid) or {}).values()),
                        *(spec["endpoint"] for kind in ("video", "audio") if (spec := _media_spec(meta, kind))))}
    return FAL_FAMILIES[owners.pop()]["display"] if len(owners) == 1 else endpoint


def _submit_fal_video_request(endpoint: str, arguments: dict[str, Any]):
    """Submit via direct credentials or the managed queue gateway; ``wait_fal_queue_result`` blocks. An expensive job
    is asked about first (``spend.authorize``, raising ``spend.Declined``), once for the submit and its retries."""
    client = _load_fal_client()
    headers = {"x-idempotency-key": str(uuid.uuid4())}
    managed_gateway = _resolve_managed_fal_video_gateway()
    upscale = endpoint == UPSCALER_ENDPOINT
    spend.authorize(endpoint, arguments, managed_gateway, name="SeedVR2" if upscale else _endpoint_label(endpoint), is_upscale=upscale)
    if managed_gateway is not None:  # the answer can outlive the login token; the priced route stays
        managed_gateway = _resolve_managed_fal_video_gateway() or managed_gateway
    from tools.fal_common import (
        _extract_http_status, _managed_fal_billing_error, direct_fal_client,
        submit_managed_fal_with_rate_limit_retry,
    )
    if managed_gateway is None:
        return direct_fal_client(client).submit(endpoint, arguments=arguments, headers=headers)
    try:
        return submit_managed_fal_with_rate_limit_retry(
            lambda request_headers: _get_managed_fal_video_client(managed_gateway).submit(
                endpoint, arguments=arguments, headers=request_headers),
            what="video endpoint", name=endpoint)
    except Exception as exc:
        status = _extract_http_status(exc)
        if status is not None and 400 <= status < 500:
            billing = _managed_fal_billing_error(exc, "endpoint")
            if billing is not None:
                raise ValueError(
                    f"Nous Subscription gateway rejected endpoint '{endpoint}' (HTTP {status}): {billing}") from exc
            detail = _gateway_refusal_detail(exc)
            if detail and any(k in arguments for k in ("audio_url", "video_url")):  # ownership/validation refusals of a media op
                raise ValueError(f"Nous Subscription gateway rejected the request to '{endpoint}' (HTTP {status}): {detail}") from exc
            raise ValueError(f"Nous Subscription gateway rejected endpoint '{endpoint}' (HTTP {status}). This model may not yet be enabled "
                             f"on the Nous Portal's FAL proxy. Either:\n  • Set FAL_KEY in your environment to use FAL.ai directly, or\n"
                             f"  • Pick a different model via `hermes tools` → Video Generation.") from exc
        raise


# ByteDance SeedVR2 on FAL: $0.001/megapixel of output; a 5s 720p→1440p 2x pass is roughly $0.44.
UPSCALER_ENDPOINT = "fal-ai/seedvr/upscale/video"
UPSCALER_FACTOR = 2


class _UpscaledURL(str):
    """The SeedVR output URL, carrying the upscale job's ``request_id`` (the provenance a later
    managed edit of THAT clip must name)."""
    request_id = ""


def _upscale_video(video_url: str, source_request_id: Optional[str] = None) -> Optional[str]:
    """Best-effort SeedVR2 upscale; returns the new URL (an ``_UpscaledURL`` naming its job) or None (never raises)."""
    try:
        logger.info("Upscaling video with SeedVR2 (%dx)...", UPSCALER_FACTOR)
        arguments: dict[str, Any] = {"video_url": video_url, "upscale_mode": "factor", "upscale_factor": UPSCALER_FACTOR}
        if _resolve_managed_fal_video_gateway() is not None:
            if not source_request_id:
                raise RuntimeError("Managed SeedVR upscale requires the source FAL request id")
            arguments["source_request_id"] = source_request_id
        from tools.fal_common import wait_fal_queue_result
        handle = _submit_fal_video_request(UPSCALER_ENDPOINT, arguments)
        result = wait_fal_queue_result(handle)
    except spend.Declined as exc:
        spend.decline_upscale(exc)
        return None
    except Exception as exc:
        logger.warning("Video upscale failed: %s", exc)
        return None
    _video, url = _video_url_from_result(result)
    if not url:
        logger.warning("Video upscaler returned no URL")
        return None
    upscaled = _UpscaledURL(url)
    upscaled.request_id = str(getattr(handle, "request_id", "") or "")
    return upscaled


_NO_BACKEND_MSG = ("No FAL backend available. Either set FAL_KEY (run `hermes tools` → Video Generation → FAL to configure) "
                   "or sign in to Nous (`hermes setup`) for managed gateway access.")
_MODALITY_MISSING_MSG = {
    "image": "FAL family {fid} has no image-to-video endpoint. Pick a family with image-to-video support via `hermes tools` → Video Generation.",
    "text": "FAL family {fid} has no text-to-video endpoint. Pass an image_url to use its image-to-video endpoint, or pick a different family.",
}


def _fal_error(error: str, error_type: str, prompt: str, model: str = "", aspect_ratio: str = "") -> dict[str, Any]:
    return error_response(error=error, error_type=error_type, provider="fal", model=model, prompt=prompt, aspect_ratio=aspect_ratio)


def _avatar_input_error(family_id, family, prompt, image_url_norm, end_image_norm, camera_norm, managed):
    # Avatar-only family: name an unsupported end frame / camera move first, then the missing speech.
    refusal = _input_refusal(family_id, family, image_url=image_url_norm, end_image_url=end_image_norm, camera_motion=camera_norm,
                             managed=managed)
    if refusal:
        return _fal_error(refusal[0], refusal[1], prompt, model=family_id)
    return _fal_error(f"FAL family {family_id}: audio_url (the speech) and image_url (the face) are required for a talking avatar.",
                      "invalid_request", prompt, model=family_id)


class FALVideoGenProvider(VideoGenProvider):
    """FAL.ai multi-family backend; routes t2v/i2v on ``image_url`` presence."""

    name = "fal"
    display_name = "FAL"

    def is_available(self) -> bool:
        # A stored-but-broken selection raises the selection-naming ValueError; report unavailable, never break the picker.
        try:
            return _fal_video_available()
        except Exception:
            return False

    def list_models(self) -> list[dict[str, Any]]:
        # Per-model end-frame / camera / reference support (for the active route) so a capability-driven UI shows those
        # controls only where they apply.
        managed = _managed_route()
        # A saved pick that has retired stays listed, marked, so leaving a picker unchanged never switches the user to another paid model.
        saved = self.default_model() or ""
        gone, replacement = _retirement(saved) or (None, None)
        kept = [{"id": saved, "display": saved, "speed": "", "price": "", "tier": "", "modalities": [], "strengths": f"Retired by fal {gone:%Y-%m-%d}: "
                 + (f"fal suggests {replacement}" if replacement else "pick another")}] if gone else []
        return kept + [{"id": fid, **{k: meta[k] for k in ("display", "speed", "strengths", "price", "tier")}, "modalities": _modalities(meta, fid),
                 **({"min_duration": min(d), "max_duration": max(d)} if (d := meta["durations"]) else {}),
                 "supports_end_image": _takes_end_image(meta, managed=managed),
                 **({"camera_motions": list(c)} if (c := meta["camera_motions"]) else {}),
                 **({"default_duration": meta["default_duration"]} if meta.get("default_duration") else {}),
                 **_reference_capabilities(fid, meta, managed=managed), **video_ops.capability_fields(fid)}
                for fid, meta in FAL_FAMILIES.items() if not _retirement(fid)]

    def default_model(self) -> Optional[str]:
        # Tool dispatch supplies this as an explicit model: retain even an invalid configured
        # choice so generate() can report it, instead of overwriting it with Pixverse.
        selected, _source = _selected_family(None)
        return _normalize_family_key(selected) or selected

    def get_setup_schema(self) -> dict[str, Any]:
        return {"name": "FAL", "badge": "paid", "env_vars": [{"key": "FAL_KEY", "prompt": "FAL.ai API key", "url": "https://fal.ai/dashboard/keys"}],
                "tag": "LTX 2.3/2.5, Pixverse, Seedance 2.0/2.5/2.6/Mini, Veo 3.1, MiniMax H3, FLUX 3, Kling 3.0/4K/O3, Wan 2.7/3.0, Happy Horse, Grok Imagine, "
                       "Gemini Omni, Muse Video 2, Infinitalk — text-to-video, image-to-video, Grok clip edits & talking avatars"}

    def capabilities(self) -> dict[str, Any]:
        # RESOLVED family's surface so the dynamic tool schema gates params on what the selected model honors; union fallback (never raises).
        try:
            # Falls back to the cross-family union if resolution fails (never raises). See #97057.
            family_id, family = _resolve_family(None)
        except Exception:
            family_id, family = "", None
        if family:
            # A family whose endpoint takes no duration (fixed length / frame count) advertises no bounds, not a fictitious 1-1s window.
            durations = family["durations"]
            media = _media_caps(family, family_id)
            # An avatar-only family states its endpoint's own default tier (the schema must not claim 720p).
            if not (family["text_endpoint"] or family["image_endpoint"]) and family.get("audio_input"):
                media["default_resolution"] = family["audio_input"]["default_resolution"]
            managed = _managed_route()
            ops = video_ops.capability_fields(family_id)
            media.update(controls.capabilities(family_id))
            if ops:
                media["video_operations"] = ops["video_operations"]
            extras = {**ops.get("model_options", {}), **media.get("model_options", {}), **kling.option_schemas(family_id, managed=managed)}
            for name, prop in creative.properties(family_id).items():
                prop.pop("x-modalities", None)
                if note := extras.get(name, {}).get("description"):
                    prop["description"] = f"{prop.get('description', '')} {note}".strip()
                extras[name] = prop
            if "audio_input" in media and extras:
                media["audio_input"]["accepts_model_options"] = True
            if extras:
                media["model_options"] = extras
                media["model_options_media"] = kling.media_allowance(family_id)
            return {"modalities": _modalities(family, family_id) or ["text"], "aspect_ratios": list(family["aspect_ratios"] or []),
                    "resolutions": list(family["resolutions"] or []),
                    **({"max_duration": max(durations), "min_duration": min(durations)} if durations else {}),
                    "supports_audio": bool(family["audio"]), "audio_always_on": bool(family.get("audio_native")),  # no toggle: description only
                    "supports_negative_prompt": bool(family["negative"]), "supports_seed": bool(family["seed"]),
                    "supports_upscale": family.get("upscale", True),  # SeedVR chains for any family unless it opts out
                    "supports_end_image": _takes_end_image(family, managed=managed),
                    "camera_motions": list(family["camera_motions"] or []), **_reference_capabilities(family_id, family, managed=managed),
                    **({"aspect_ratio_follows_input": True} if family.get("aspect_follows_input") else {}),
                    **{flag: True for flag in ("strict_duration", "strict_controls") if family.get(flag)},
                    "accepts_local_image_paths": True, **media}  # generate() uploads (managed) or inlines (direct) local files itself
        spans = [m["durations"] for m in FAL_FAMILIES.values() if m["durations"]]
        motions = sorted({m for meta in FAL_FAMILIES.values() for m in meta["camera_motions"] or ()})
        return {"modalities": ["text", "image"], "aspect_ratios": ["16:9", "9:16", "1:1"], "resolutions": ["360p", "540p", "720p", "1080p"],
                "max_duration": max([1] + [max(d) for d in spans]), "min_duration": min([min(d) for d in spans], default=1),
                "supports_audio": True, "supports_negative_prompt": True, "supports_seed": True, "supports_upscale": True,
                **references.capability_fields("", managed=False),  # unresolved family: advertise no references
                "supports_end_image": True, "camera_motions": motions, "accepts_local_image_paths": True}

    @spend.priced
    def generate(
        self, prompt: str, *, model: Optional[str] = None, image_url: Optional[str] = None, reference_image_urls: Optional[list[str]] = None,
        duration: Optional[int] = None, aspect_ratio: Optional[str] = None, resolution: Optional[str] = None, negative_prompt: Optional[str] = None,
        audio: Optional[bool] = None, seed: Optional[int] = None, upscale: Optional[bool] = None,
        end_image_url: Optional[str] = None, camera_motion: Optional[str] = None, reference_video_urls: Optional[list[str]] = None,
        reference_audio_urls: Optional[list[str]] = None, video_url: Optional[str] = None, audio_url: Optional[str] = None,
        source_request_id: Optional[str] = None, model_options: Optional[dict[str, Any]] = None, **kwargs: Any,
    ) -> dict[str, Any]:
        """``video_url`` edits a clip and ``audio_url`` drives an avatar when the family declares that input (``media_ops``);
        ``resolution`` / ``aspect_ratio`` None mean the endpoint's default on those paths and 720p / 16:9 on text/image-to-video."""
        try:  # a stored selection that cannot run gets the honest selection-naming error from the strict resolver
            if not _fal_video_available():
                return _fal_error(_NO_BACKEND_MSG, "auth_required", prompt)
        except ValueError as exc:
            return _fal_error(str(exc), "auth_required", prompt)
        prompt = (prompt or "").strip()
        try:
            family_id, family = _resolve_family(model)
        except ValueError as exc:
            return _fal_error(str(exc), "invalid_model", prompt, model=model or "")
        try:
            _load_fal_client()
        except ImportError:
            return _fal_error("fal_client Python package not installed (pip install fal-client)", "missing_dependency", prompt)
        if model_options is not None and not isinstance(model_options, dict):
            return _fal_error("model_options must be an object.", "invalid_model_option", prompt, model=family_id)
        if video_url is not None or audio_url is not None or source_request_id is not None or "operation" in (model_options or {}):
            raw = {"video_url": video_url, "audio_url": audio_url, "source_request_id": source_request_id, "image_url": image_url,
                   "reference_image_urls": reference_image_urls, "reference_video_urls": reference_video_urls,
                   "reference_audio_urls": reference_audio_urls, "end_image_url": end_image_url, "camera_motion": camera_motion,
                   "duration": duration, "aspect_ratio": aspect_ratio, "resolution": resolution, "negative_prompt": negative_prompt,
                   "audio": audio, "seed": seed, "upscale": upscale, "model_options": model_options}
            if (family_id in video_ops.VIDEO_OPS or "operation" in (model_options or {})) and audio_url is None:
                return self._generate_video_op(family_id, raw, prompt=prompt, model_options=model_options, task_id=kwargs.get("task_id"))
            return self._generate_media(family_id, family, raw, prompt=prompt, task_id=kwargs.get("task_id"))
        try:  # validated before any normalization: a blank or malformed entry is refused, never dropped into a text job
            image_url_norm = checked_media_str("image_url", image_url)
            end_image_norm = checked_media_str("end_image_url", end_image_url)
            camera_norm = checked_media_str("camera_motion", camera_motion)
            refs = {kind: items for kind, value in (("image", reference_image_urls), ("video", reference_video_urls),
                                                    ("audio", reference_audio_urls))
                    if (items := checked_media_list(references.TOOL_KEYS[kind], value))}
        except MediaArgumentError as exc:
            return _fal_error(str(exc), "invalid_media_argument", prompt, model=family_id)
        managed_gateway = _resolve_managed_fal_video_gateway()
        managed = managed_gateway is not None
        if family.get("audio_input") and not (family["text_endpoint"] or family["image_endpoint"]):
            return _avatar_input_error(family_id, family, prompt, image_url_norm, end_image_norm, camera_norm, managed)
        return self._generate_visual(family_id, family, prompt, image_url_norm, end_image_norm, camera_norm, refs, managed,
                                     duration, aspect_ratio, resolution, negative_prompt, audio, seed, upscale, model_options, kwargs.get("task_id"))

    def _generate_visual(self, family_id, family, prompt, image_url_norm, end_image_norm, camera_norm, refs, managed,
                         duration, aspect_ratio, resolution, negative_prompt, audio, seed, upscale, model_options, task_id):
        if resolution is not None and not isinstance(resolution, str):  # before any default, alias lookup or upload
            return _fal_error(f"resolution must be text such as '720p', not {resolution!r}.",
                              "invalid_reference_control" if refs and not family.get("strict_controls") else "unsupported_setting", prompt, model=family_id)
        requested_resolution, requested_aspect = resolution, aspect_ratio
        resolution = resolution or "720p"
        follows_input = family.get("aspect_follows_input") and (image_url_norm or refs.get("video"))
        aspect_ratio = aspect_ratio or ("" if follows_input else "16:9")
        base_modality = "reference" if refs else "image" if image_url_norm else "text"
        supplied = model_options or {}
        endpoint_family = references.reference_family(family_id, family) if refs and family_id in references.REFERENCE_SPECS else family
        try:
            duration = controls.checked_duration(family_id, endpoint_family, duration)
        except ValueError as exc:
            return _fal_error(str(exc), "invalid_duration", prompt, model=family_id)
        if issue := controls.strict_error(family_id, endpoint_family, base_modality, prompt=prompt, aspect_ratio=requested_aspect,
                                          resolution=requested_resolution, negative_prompt=negative_prompt, audio=audio, seed=seed,
                                          upscale=upscale, model_options=supplied):
            return _fal_error(issue, "unsupported_setting", prompt, model=family_id)
        seed = whole_number("seed", seed) if family.get("strict_controls") else seed  # strict_error refused an unreadable one
        kplan, krefusal = kling.plan(family_id, {k: v for k, v in supplied.items() if k in kling.OPTION_KEYS},
                                     prompt=prompt, image_url=image_url_norm, end_image_url=end_image_norm, camera_motion=camera_norm,
                                     refs=refs, duration=duration, managed=managed, base_modality=base_modality)
        if krefusal:
            return _fal_error(krefusal[0], krefusal[1], prompt, model=family_id)
        try:
            options = controls.visual_options(
                family_id, {key: value for key, value in supplied.items() if key not in kling.OPTION_KEYS}, refs,
                kplan.modality if kplan else base_modality, duration, requested_resolution, requested_aspect,
                end_image_norm, _clamp_duration(family, duration, resolution) if family["durations"] else duration)
        except ValueError as exc:
            return _fal_error(str(exc), "invalid_model_options", prompt, model=family_id)
        # References route to the family's reference-to-video endpoint; anything it cannot honour is refused, never dropped.
        refusal = references.refusal(family_id, kplan.shared_refs(refs) if kplan else refs, managed=managed, image_url=image_url_norm, end_image_url=end_image_norm,
                                     camera_motion=camera_norm, duration=duration, catalog=FAL_FAMILIES)
        if refusal:
            return _fal_error(refusal[0], refusal[1], prompt, model=family_id)
        modality_used = kplan.modality if kplan else base_modality
        if modality_used == "reference":
            tier = (family.get("resolution_aliases") or {}).get(resolution.lower(), resolution)
            issue = references.control_error(family_id, seed, negative_prompt, tier, duration)
            if issue:
                return _fal_error(issue, "invalid_reference_control", prompt, model=family_id)
        endpoint = references.endpoint_for(family_id, refs) if modality_used == "reference" else family[f"{modality_used}_endpoint"]
        if not endpoint:
            return _fal_error(_MODALITY_MISSING_MSG[modality_used].format(fid=family_id), "modality_unsupported", prompt, model=family_id)
        if not prompt and (kplan is None or kplan.needs_prompt):
            return _fal_error("prompt is required.", "missing_prompt", prompt, model=family_id)
        if kplan and kplan.duration is not None:
            duration = kplan.duration
        refusal = _input_refusal(family_id, family, image_url=image_url_norm, end_image_url=end_image_norm, camera_motion=camera_norm,
                                 managed=managed)
        if refusal:
            return _fal_error(refusal[0], refusal[1], prompt, model=family_id)
        kfields = {}
        if kplan:
            try:
                image_url_norm, end_image_norm, kfields, loose = kling.prepare(
                    kplan, refs=refs, image_url=image_url_norm, end_image_url=end_image_norm, managed=managed, task_id=task_id)
            except ValueError as exc:
                return _fal_error(str(exc), "invalid_input_media", prompt, model=family_id)
            refs = {"image": loose} if loose else {}
        elif refs:
            try:
                refs = references.prepare(refs, managed=managed, task_id=task_id)
            except ValueError as exc:
                return _fal_error(str(exc), "invalid_reference_input", prompt, model=family_id)
        if image_url_norm and not kplan:  # local files and data: URLs → fal CDN upload (managed) or inline data: URL (direct)
            from tools.fal_media_inputs import prepare_media_inputs
            try:
                image_url_norm, *rest = prepare_media_inputs(
                    [image_url_norm] + ([end_image_norm] if end_image_norm else []),
                    kind="image", managed=managed)
            except ValueError as exc:
                return _fal_error(str(exc), "invalid_input_image", prompt, model=family_id)
            end_image_norm = rest[0] if rest else None
        payload = _build_payload(references.reference_family(family_id, family) if modality_used == "reference" else family, prompt=prompt, image_url=image_url_norm,
                                 duration=duration, aspect_ratio=aspect_ratio, resolution=resolution, negative_prompt=negative_prompt,
                                 audio=audio, seed=seed, end_image_url=end_image_norm, camera_motion=camera_norm, managed=managed)
        if refs:
            payload.update(controls.keyframes(refs, options) if family_id == "flux-3" else
                           references.payload_fields(family_id, refs, managed=managed))
        payload.update(kfields)
        controls.apply(payload, options)
        return self._render_visual(endpoint, payload, family_id, prompt, aspect_ratio, modality_used, upscale)

    @staticmethod
    def _render_visual(endpoint, payload, family_id, prompt, aspect_ratio, modality_used, upscale):
        try:
            handle = _submit_fal_video_request(endpoint, payload)
            request_id = str(getattr(handle, "request_id", "") or "")
            result = _wait_for_result(handle)
            video, url = _video_url_from_result(result)
        except spend.Declined:
            raise
        except Exception as exc:
            logger.warning("FAL video gen failed (family=%s, endpoint=%s): %s", family_id, endpoint, exc, exc_info=True)
            return _fal_error(f"FAL video generation failed: {exc}", "api_error", prompt, model=family_id, aspect_ratio=aspect_ratio)
        if not url:
            return _fal_error("FAL returned no video URL in response", "empty_response", prompt, model=family_id)
        # Optional SeedVR2 pass — explicit opt-in, best-effort: failure falls back to the native video.
        upscaled_url = _upscale_video(url, request_id) if upscale else None
        upscaled = bool(upscaled_url)
        if upscale and not upscaled:
            logger.warning("Video upscale pass failed — returning native-resolution video")
        url = upscaled_url or url
        # Provenance names the job that produced `video`: the SeedVR job when upscaled, omitted when unknown.
        request_id = getattr(upscaled_url, "request_id", "") if upscaled else request_id
        extra: dict[str, Any] = {"endpoint": endpoint, "upscaled": upscaled, **({"upscale_factor": UPSCALER_FACTOR} if upscaled else {}),
                                 **({"request_id": request_id} if request_id else {})}
        extra.update(controls.result_fields(result))
        if isinstance(video, dict):  # native-resolution file_size no longer applies after an upscale
            extra.update({k: video[k] for k in (("content_type",) if upscaled else ("file_size", "content_type")) if video.get(k)})
        return success_response(
            video=url, model=family_id, prompt=prompt, modality=modality_used, provider="fal", extra=extra,
            aspect_ratio=payload.get("aspect_ratio", ""),
            duration=int("".join(c for c in str(payload["duration"]) if c.isdigit()) or "0") if "duration" in payload else 0,
        )

    def media_request_caps(self, model_options: Optional[dict[str, Any]], *, has_video: bool) -> dict[str, Any]:
        """``capabilities()`` with ``video_input`` narrowed to the operation THIS call runs, for the tool's pre-dispatch
        ``check_media_request``. Raises ``ValueError`` (model-safe) for an operation the family cannot run."""
        caps = self.capabilities()
        family_id, _family = _resolve_family(None)
        spec = video_ops.request_video_input(family_id, model_options, has_video=has_video)
        return {**caps, "video_input": spec} if spec else caps

    def _generate_video_op(self, family_id: str, raw: dict[str, Any], *, prompt: str, model_options: Optional[dict[str, Any]],
                           task_id: Optional[str]) -> dict[str, Any]:
        """Edit or extend a source clip with the family's ``video_ops`` operation: everything validated, then the clip and
        its references uploaded as one batch, then the endpoint's own body submitted."""
        try:
            op = video_ops.resolve_operation(family_id, model_options, has_video=raw.get("video_url") is not None)
            if op is None:
                raise video_ops.VideoOpError("source_request_id only applies together with video_url.")
            checked = video_ops.check_request(op, raw)
            if not prompt:
                return _fal_error("prompt is required.", "missing_prompt", prompt, model=family_id)
            managed = _resolve_managed_fal_video_gateway() is not None
            payload = video_ops.build_payload(op, checked, prompt=prompt, model_options=model_options, managed=managed, task_id=task_id)
        except video_ops.VideoOpError as exc:
            return _fal_error(f"FAL family {family_id}: {exc}", exc.error_type, prompt, model=family_id)
        except (ValueError, RuntimeError) as exc:
            return _fal_error(str(exc), "invalid_input_media", prompt, model=family_id)
        try:
            handle = _submit_fal_video_request(op.endpoint, payload)
            request_id = str(getattr(handle, "request_id", "") or "")
            result = _wait_for_result(handle)
        except spend.Declined:
            raise
        except Exception as exc:
            logger.warning("FAL clip %s failed (family=%s, endpoint=%s): %s", op.operation, family_id, op.endpoint, exc, exc_info=True)
            return _fal_error(f"FAL video generation failed: {exc}", "api_error", prompt, model=family_id)
        video, url = _video_url_from_result(result)
        if not url:
            return _fal_error("FAL returned no video URL in response", "empty_response", prompt, model=family_id)
        seconds = video_ops.output_seconds(result, video)
        extra: dict[str, Any] = {"endpoint": op.endpoint, "operation": op.operation, "upscaled": False,
                                 **({"request_id": request_id} if request_id else {}),
                                 **({"duration_seconds": seconds} if seconds is not None else {})}
        if isinstance(video, dict):
            extra.update({k: video[k] for k in ("file_size", "content_type") if video.get(k)})
        if isinstance(result, dict) and isinstance(result.get("exr_file"), dict) and result["exr_file"].get("url"):
            extra["exr_file"] = result["exr_file"]
        return success_response(video=url, model=family_id, prompt=prompt, modality="video", provider="fal", extra=extra,
                                aspect_ratio=payload.get("aspect_ratio", ""), duration=round(seconds) if seconds else 0)

    def _generate_media(self, family_id: str, family: dict[str, Any], raw: dict[str, Any], *, prompt: str,
                        task_id: Optional[str]) -> dict[str, Any]:
        """Source-video edit or speech-driven avatar. Every input is validated first (shared with the tool),
        then the job's media are uploaded together, then the strict payload is submitted."""
        try:
            extras = creative.validate(family_id, raw.pop("model_options", None), "avatar")
        except ValueError as exc:
            return _fal_error(str(exc), "invalid_model_options", prompt, model=family_id)
        checked, error = check_media_request(_media_caps(family), raw)
        if error:
            kind = "video" if raw.get("video_url") is not None else "audio"
            if error.startswith("the configured video model cannot"):
                able = sorted(fid for fid, meta in FAL_FAMILIES.items() if _media_spec(meta, kind))
                what = "edit a source video (video_url)" if kind == "video" else "take driving audio (audio_url)"
                return _fal_error(f"FAL family {family_id} cannot {what}. Families that can: {', '.join(able)} "
                                  f"(set via `hermes tools` → Video Generation).", "modality_unsupported", prompt, model=family_id)
            return _fal_error(f"FAL family {family_id}: {error}.", "invalid_request", prompt, model=family_id)
        spec = _media_spec(family, "video" if "video_url" in checked else "audio")
        if spec is None:  # check_media_request only passes inputs the family declares
            return _fal_error(f"FAL family {family_id} declares no spec for this input.", "invalid_request", prompt, model=family_id)
        if not prompt:
            return _fal_error("prompt is required.", "missing_prompt", prompt, model=family_id)
        try:
            managed = _resolve_managed_fal_video_gateway() is not None
            payload = media_ops.build_media_payload(spec, checked, prompt=prompt, image_url=(raw.get("image_url") or "").strip() or None,
                                                    managed=managed, task_id=task_id)
        except (ValueError, RuntimeError) as exc:
            return _fal_error(str(exc), "invalid_input_media", prompt, model=family_id)
        try:
            payload.update(extras)
            result, request_id = media_ops.run_media_op(spec, payload, submit=_submit_fal_video_request, wait=_wait_for_result)
        except spend.Declined:
            raise
        except Exception as exc:
            logger.warning("FAL media op failed (family=%s, endpoint=%s): %s", family_id, spec["endpoint"], exc, exc_info=True)
            return _fal_error(f"FAL video generation failed: {exc}", "api_error", prompt, model=family_id)
        video, url = _video_url_from_result(result)
        if not url:
            return _fal_error("FAL returned no video URL in response", "empty_response", prompt, model=family_id)
        seconds = media_ops.output_seconds(spec, payload, video)
        extra: dict[str, Any] = {"endpoint": spec["endpoint"], "operation": spec["operation"], "upscaled": False,
                                 **({"request_id": request_id} if request_id else {}),
                                 **({"duration_seconds": seconds} if seconds is not None else {})}
        if isinstance(video, dict):
            extra.update({k: video[k] for k in ("file_size", "content_type") if video.get(k)})
        # `duration` is whole seconds of the produced clip when known (0 = follows the source clip, not reported).
        return success_response(video=url, model=family_id, prompt=prompt, modality=spec["kind"], provider="fal", extra=extra,
                                duration=round(seconds) if seconds else 0)


def register(ctx) -> None:
    """Plugin entry point — wire ``FALVideoGenProvider`` into the registry."""
    ctx.register_video_gen_provider(FALVideoGenProvider())