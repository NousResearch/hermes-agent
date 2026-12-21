"""Source-clip edit and extend operations for the FAL video families.

A family listed in :data:`VIDEO_OPS` can take a source clip (``video_url``) and run one of its operations on it:
``edit`` re-renders the clip (output follows the source) and ``extend`` continues it. The caller picks the operation
with ``model_options["operation"]``; a family with a single operation, or Grok Imagine 1.5 (whose shipped
``video_input`` edit predates operations), needs no choice. Everything else of the endpoint's own schema that is safe to
expose rides in ``model_options`` under fal's own field name (moderation switches, ``sync_mode`` and inputs that need
their own upload path are left out).

Every row below mirrors fal's live OpenAPI for that endpoint (``fal.ai/api/openapi/queue/openapi.json?endpoint_id=``).
The managed Nous gateway forwards these endpoints' fields verbatim (no rewrite row in the tool gateway's
``providers/fal/rewrites.ts``; it drops only ``source_request_id``), so both routes get the same body, and the managed
route adds ``source_request_id`` for its ownership check of a clip it produced earlier.

Reference lists ride with the clip where the endpoint takes them, under the tool's ``reference_*_urls`` names and sent
under the endpoint's own key; one batch uploads the clip and every reference after all of them validate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.video_gen_provider import SEED_RANGE, media_audio, prepare_media_batch

from . import media_ops

OPERATIONS = ("edit", "extend")
REFERENCE_ARGS = {"image": "reference_image_urls", "video": "reference_video_urls", "audio": "reference_audio_urls"}
# Inputs of the text/image path no clip operation takes (references are judged per operation instead).
_EXCLUSIVE = ("image_url", "end_image_url", "camera_motion")


class VideoOpError(ValueError):
    """A clip-operation request the endpoint cannot honour exactly as given (message is model-safe)."""

    def __init__(self, message: str, error_type: str = "invalid_request"):
        super().__init__(message)
        self.error_type = error_type


def _enum(*values: Any) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


def _num(lo: float, hi: float) -> dict[str, Any]:
    return {"type": "number", "minimum": lo, "maximum": hi}


def _int(lo: int, hi: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": lo, "maximum": hi}


_BOOL = {"type": "boolean"}


@dataclass(frozen=True)
class VideoOp:
    """One clip operation. ``durations`` is the inclusive whole-second range the tool's ``duration`` may take
    (``duration_enum`` narrows it to discrete values); ``duration_form`` is how fal types it (``int`` / ``suffix`` "5s").
    ``references`` maps a kind to ``(fal key, max items)``; a fal key without a trailing ``s`` takes one string."""

    operation: str
    endpoint: str
    note: str
    resolutions: tuple[str, ...] = ()
    default_resolution: Optional[str] = None
    aspect_ratios: tuple[str, ...] = ()
    durations: Optional[tuple[int, int]] = None
    duration_enum: tuple[int, ...] = ()
    duration_form: str = "int"
    seed: bool = False
    negative: bool = False
    audio_key: Optional[str] = None  # fal's audio toggle on this endpoint
    references: dict[str, tuple[str, int]] = field(default_factory=dict)
    max_total_references: Optional[int] = None
    options: dict[str, dict[str, Any]] = field(default_factory=dict)  # fal-native extras, JSON-schema subset
    excludes: tuple[tuple[str, str], ...] = ()  # option pairs fal refuses together
    requires: tuple[tuple[str, str, Any], ...] = ()  # (option, other field, value) — option true needs field == value

    @property
    def params(self) -> tuple[str, ...]:
        return tuple(name for name, on in (("resolution", self.resolutions), ("duration", self.durations),
                                            ("aspect_ratio", self.aspect_ratios), ("seed", self.seed),
                                            ("negative_prompt", self.negative), ("audio", self.audio_key)) if on)


def _from_media_spec(spec: dict[str, Any]) -> VideoOp:
    """The shipped ``media_ops`` edit spec as an operation (one source of truth for the Grok edit endpoint)."""
    return VideoOp(spec["operation"], spec["endpoint"], spec["note"], resolutions=tuple(spec.get("resolutions") or ()),
                   default_resolution=spec.get("default_resolution"))


_GROK_EDIT = _from_media_spec(media_ops.GROK_EDIT)
_GROK_EXTEND = VideoOp("extend", "xai/grok-imagine-video/extend-video",
                       "extend a clip: `video_url` (MP4, 2-15 s) continues for `duration` seconds (2-10, default 6)",
                       durations=(2, 10))
_H3_ASPECTS = ("auto", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16")


def _h3_extend(endpoint: str) -> VideoOp:
    return VideoOp("extend", endpoint, (
        "extend a clip: `video_url` (1.6-60 s, <= 50 MB) gains `duration` seconds (1-15, default 5); output 'extended' "
        "(source + new footage, default) or 'continuation' (repeats the last 1.625 s before new footage); up to 3 reference_audio_urls (2-15 s each)"),
        resolutions=("480P", "768P", "1080P", "2K"), default_resolution="768P", aspect_ratios=_H3_ASPECTS, durations=(1, 15),
        seed=True, references={"audio": ("reference_audio_urls", 3)},
        options={"output": _enum("extended", "continuation"), "enable_prompt_expansion": _BOOL})


def _happy_wan(prefix: str, *, prime: bool) -> dict[str, VideoOp]:
    resolutions = ("480p", "720p", "1080p", "4k") if prime else ("480p", "720p", "1080p")
    extras: dict[str, Any] = {"options": {"hdr": _BOOL}, "requires": (("hdr", "resolution", "4k"),)} if prime else {}
    return {
        "edit": VideoOp("edit", f"{prefix}/edit-video", (
            "edit a clip: output follows the source length (source seconds are billed too); reference images (50), "
            "videos (9; all clips <= 45 s) and audio (10) guide it"), resolutions=resolutions, default_resolution="1080p",
            audio_key="audio", references={"image": ("reference_image_urls", 50), "video": ("reference_video_urls", 9),
                                           "audio": ("reference_audio_urls", 10)}, **extras),
        "extend": VideoOp("extend", f"{prefix}/extend-video", (
            "extend a clip: returns only the new segment of `duration` seconds (2-45, default 5; source seconds are billed "
            "too); up to 9 reference_video_urls"), resolutions=resolutions, default_resolution="1080p", durations=(2, 45),
            audio_key="audio", references={"video": ("reference_video_urls", 9)}, **extras),
    }


_LTX_22B_COMMON: dict[str, dict[str, Any]] = {
    "acceleration": _enum("none", "regular", "high", "full"), "audio_cfg_scale": _num(1, 20), "audio_modality_scale": _num(0, 10),
    "audio_rescaling_scale": _num(0, 1), "audio_stg_scale": _num(0, 20), "audio_strength": _num(0, 1),
    "camera_lora": _enum("dolly_in", "dolly_out", "dolly_left", "dolly_right", "jib_up", "jib_down", "static", "none"),
    "camera_lora_scale": _num(0, 1), "distill_lora_first_pass_scale": _num(0, 1), "distill_lora_second_pass_scale": _num(0, 1),
    "enable_prompt_expansion": _BOOL, "fps": _num(1, 60), "gradient_estimation_gamma": _num(0, 10), "match_input_fps": _BOOL,
    "num_frames": _int(9, 481), "num_inference_steps": _int(8, 50), "scheduler": _enum("ltx2", "linear_quadratic", "beta"),
    "use_multiscale": _BOOL, "use_restart_sampling": _BOOL, "video_cfg_scale": _num(1, 20), "video_modality_scale": _num(0, 10),
    "video_output_type": _enum("X264 (.mp4)", "VP9 (.webm)", "PRORES4444 (.mov)", "GIF (.gif)"),
    "video_quality": _enum("low", "medium", "high", "maximum"), "video_rescaling_scale": _num(0, 1),
    "video_size": {"anyOf": [_enum("auto", "square_hd", "square", "portrait_4_3", "portrait_16_9", "landscape_4_3", "landscape_16_9"),
                             {"type": "object", "properties": {"width": _int(1, 14142), "height": _int(1, 14142)}}]},
    "video_stg_scale": _num(0, 20), "video_strength": _num(0, 1), "video_write_mode": _enum("fast", "balanced", "small"),
}

def _signal(**params):
    return {"type": "object", "additionalProperties": False, "properties": {"enabled": _BOOL, **params}}


_RAY_CONTROLS = {"type": "object", "additionalProperties": False, "properties": {
    "trajectory": _signal(sparsity=_num(0, 1)), "depth": _signal(blur=_num(0, 1)), "face": _signal(),
    "pose": _signal(strength=_enum("precise", "coarse")), "normals": _signal(augmentation=_num(0, 1))}}


def _motion(tier: str) -> dict[str, VideoOp]:
    return {"motion": VideoOp("motion", f"fal-ai/kling-video/{tier}/motion-control", (
        "transfer movement from video_url to one reference_image_urls subject. Set character_orientation to image "
        "(up to 10s) or video (up to 30s)."), references={"image": ("image_url", 1)},
        audio_key="keep_original_sound", options={"character_orientation": _enum("image", "video"), "keep_original_sound": _BOOL})}


# family id -> operation -> spec. Families sharing one fal endpoint each list it (the picker selects a family, not an endpoint).
VIDEO_OPS: dict[str, dict[str, VideoOp]] = {
    "kling-v3": _motion("v3/standard"),
    "kling-v3-pro": _motion("v3/pro"),
    "kling-v2.6-pro": _motion("v2.6/pro"),
    "grok-imagine-1.5": {"edit": _GROK_EDIT, "extend": _GROK_EXTEND},
    "grok-imagine": {"edit": _GROK_EDIT, "extend": _GROK_EXTEND},  # fal's edit/extend endpoints are unversioned
    "minimax-h3-max": {"extend": _h3_extend("minimax/h3-max/extend-video")},
    "minimax-h3-max-turbo": {"extend": _h3_extend("minimax/h3-max-turbo/extend-video")},
    "flux-3": {
        "edit": VideoOp("edit", "blackforestlabs/flux-3/edit-video",
                        "edit a clip: re-renders `video_url` (MP4, < 15 s, < 50 MB) keeping its motion, timing and framing"),
        "extend": VideoOp("extend", "blackforestlabs/flux-3/extend-video", (
            "extend a clip: continues from the final frames of `video_url` (MP4, < 15 s); `duration` 5-20 s (omit: model "
            "chooses)"), resolutions=("720p", "1080p", "1440p", "2160p"), default_resolution="720p",
            aspect_ratios=("auto", "21:9", "2:1", "16:9", "4:3", "1:1", "3:4", "9:16"), durations=(5, 20), audio_key="generate_audio"),
    },
    "kling-o3": {"edit": VideoOp("edit", "fal-ai/kling-video/o3/standard/video-to-video/edit", (
        "edit a clip: `video_url` (.mp4/.mov, 3-15 s, 720-3840 px) is @Video1 in the prompt; up to 4 reference_image_urls "
        "(@Image1..) guide the look; keep_audio keeps the source track (default on)"),
        references={"image": ("image_urls", 4)}, audio_key="keep_audio", options={"keep_audio": _BOOL})},
    "wan-2.7": {"edit": VideoOp("edit", "fal-ai/wan/v2.7/edit-video", (
        "edit a clip: `video_url` (MP4/MOV, 2-10 s); one reference_image_urls entry guides a reference edit; `duration` "
        "2-10 truncates from the start (omit: match the source); audio_setting 'origin' keeps the source track"),
        resolutions=("720p", "1080p"), default_resolution="1080p", aspect_ratios=("16:9", "9:16", "1:1", "4:3", "3:4"),
        durations=(2, 10), seed=True, references={"image": ("reference_image_url", 1)},
        options={"audio_setting": _enum("auto", "origin")})},
    "gemini-omni-flash": {"edit": VideoOp("edit", "google/gemini-omni-flash/v1.1/edit",
                                          "edit a clip: describe the change in `prompt`; output follows the source",
                                          resolutions=("360p", "720p", "1080p", "4k"), default_resolution="720p")},
    "happy-horse": {"edit": VideoOp("edit", "alibaba/happy-horse/video-edit", (
        "edit a clip: `video_url` (MP4/MOV, 3-60 s); up to 5 reference_image_urls (@Image1..@Image5); audio_setting "
        "'origin' keeps the source track"), resolutions=("720p", "1080p"), default_resolution="1080p", seed=True,
        references={"image": ("reference_image_urls", 5)}, options={"audio_setting": _enum("auto", "origin")})},
    "happy-wan": _happy_wan("alibaba/happy-wan", prime=False),
    "happy-wan-prime": _happy_wan("alibaba/happy-wan/prime", prime=True),
    "ltx-2.3": {
        "edit": VideoOp("edit", "fal-ai/ltx-2.3-22b/video-to-video", (
            "edit a clip: re-generates `video_url` from the prompt (length follows the source unless match_video_length "
            "is off; then num_frames)"), seed=True, negative=True, audio_key="generate_audio",
            options={**_LTX_22B_COMMON, "match_video_length": _BOOL}),
        "extend": VideoOp("extend", "fal-ai/ltx-2.3-22b/extend-video", (
            "extend a clip: adds num_frames (default 121) forward or backward (extend_direction) from `video_url`"),
            seed=True, negative=True, audio_key="generate_audio",
            options={**_LTX_22B_COMMON, "extend_direction": _enum("forward", "backward"), "num_context_frames": _int(0, 121)}),
    },
    "pixverse-v6": {"extend": VideoOp("extend", "fal-ai/pixverse/v6/extend", (
        "extend a clip: continues from the end of `video_url` for `duration` seconds (1-15, default 5)"),
        resolutions=("360p", "540p", "720p", "1080p"), default_resolution="720p", durations=(1, 15), seed=True, negative=True,
        audio_key="generate_audio_switch", options={"style": _enum("anime", "3d_animation", "clay", "comic", "cyberpunk")})},
    "veo3.1": {"extend": VideoOp("extend", "fal-ai/veo3.1/extend-video", (
        "extend a Veo-created clip (720p/1080p, 16:9 or 9:16, <= 8 s) by a fixed 7 s"), resolutions=("720p", "1080p"),
        default_resolution="720p", aspect_ratios=("auto", "16:9", "9:16"), seed=True, negative=True, audio_key="generate_audio",
        options={"auto_fix": _BOOL})},
    "luma-ray-3.2": {"edit": VideoOp("edit", "luma/agent/ray/v3.2/video-to-video", (
        "edit a clip: `duration` 5 or 10 s; edit_strength adhere_*/flex_*/reimagine_* sets how far it departs (or "
        "auto_controls / controls for per-signal conditioning); hdr needs HDR access"),
        resolutions=("540p", "720p", "1080p"), default_resolution="540p", durations=(5, 10), duration_enum=(5, 10),
        duration_form="suffix",
        options={"edit_strength": _enum(*(f"{k}_{n}" for k in ("adhere", "flex", "reimagine") for n in (1, 2, 3))),
                 "auto_controls": _BOOL, "controls": _RAY_CONTROLS, "hdr": _BOOL, "exr_export": _BOOL},
        excludes=(("auto_controls", "edit_strength"), ("auto_controls", "controls")), requires=(("exr_export", "hdr", True),))},
}


def operations(family_id: str) -> tuple[str, ...]:
    return tuple(VIDEO_OPS.get(family_id, {}))


def spec_summary(op: VideoOp) -> dict[str, Any]:
    """The ``capabilities()["video_input"]`` view of one operation (the shape ``check_media_request`` judges), plus the
    reference counts it takes beside the clip."""
    out: dict[str, Any] = {"operation": op.operation, "accepts_model_options": True, "params": list(op.params), "resolutions": list(op.resolutions), "note": op.note}
    if op.default_resolution:
        out["default_resolution"] = op.default_resolution
    if op.durations:
        out["min_duration"], out["max_duration"] = op.durations
    if op.aspect_ratios:
        out["aspect_ratios"] = list(op.aspect_ratios)
    if op.references:
        out["reference_keys"] = [REFERENCE_ARGS[kind] for kind in op.references]
        out.update({f"max_reference_{kind}s": n for kind, (_key, n) in op.references.items()})
    return out


def model_options_schema(family_id: str) -> dict[str, dict[str, Any]]:
    """``caps["model_options"]`` entries for the family's clip operations: ``operation`` plus every operation's
    fal-native extras, each tagged with the operations that take it."""
    ops = VIDEO_OPS.get(family_id)
    if not ops:
        return {}
    schema: dict[str, dict[str, Any]] = {"operation": {
        "type": "string", "enum": list(ops), "description": ("With video_url: " + "; ".join(f"'{n}' — {op.note}" for n, op in ops.items())
                                                             + (". Defaults to the only one." if len(ops) == 1 else "."))}}
    for name, op in ops.items():
        for key, value in op.options.items():
            entry = schema.setdefault(key, {**value, "operations": []})
            entry["operations"].append(name)
    for key, entry in schema.items():
        if key != "operation":
            entry["description"] = f"With video_url ({'/'.join(entry.pop('operations'))})."
    return schema


def video_input_capability(family_id: str) -> Optional[dict[str, Any]]:
    """The family's advertised ``video_input``: its default operation's spec when it needs no choice, else the union of
    its operations (for the schema only; :func:`resolve_operation` picks the spec a call is judged against)."""
    ops = VIDEO_OPS.get(family_id)
    if not ops:
        return None
    default = _default_operation(family_id)
    if default:
        return {**spec_summary(ops[default]), "operations": {n: spec_summary(op) for n, op in ops.items()}}
    summaries = [spec_summary(op) for op in ops.values()]
    spans = [op.durations for op in ops.values() if op.durations]
    union: dict[str, Any] = {
        "operation": "|".join(ops), "params": list(dict.fromkeys(p for s in summaries for p in s["params"])),
        "resolutions": list(dict.fromkeys(r for s in summaries for r in s["resolutions"])),
        "note": "pass model_options.operation (" + ", ".join(ops) + ") with video_url: " + "; ".join(
            f"{n}: {op.note}" for n, op in ops.items()), "operations": {n: s for n, s in zip(ops, summaries)}}
    if spans:
        union["min_duration"], union["max_duration"] = min(s[0] for s in spans), max(s[1] for s in spans)
    return union


def _default_operation(family_id: str) -> Optional[str]:
    ops = VIDEO_OPS.get(family_id, {})
    if len(ops) == 1:
        return next(iter(ops))
    # Grok Imagine 1.5 shipped `video_url` as an edit before operations existed: a bare call keeps editing.
    return "edit" if family_id == "grok-imagine-1.5" else None


def resolve_operation(family_id: str, model_options: Optional[dict[str, Any]], *, has_video: bool) -> Optional[VideoOp]:
    """The operation a call runs (None when it runs no clip operation). Raises :class:`VideoOpError` for an operation
    the family lacks, an operation without ``video_url``, or a multi-operation family called without one."""
    options = model_options or {}
    if not isinstance(options, dict):
        raise VideoOpError("model_options must be an object of option name to value.", "invalid_model_options")
    name = options.get("operation")
    ops = VIDEO_OPS.get(family_id, {})
    if name is None:
        if not has_video:
            stray = sorted(k for k in options if any(k in op.options for op in ops.values()))
            if stray:
                raise VideoOpError(f"model_options {', '.join(stray)} apply only with video_url.", "invalid_model_options")
            return None
        default = _default_operation(family_id)
        if default:
            return ops[default]
        if not ops:
            return None  # the caller's existing video_input path (or its refusal) decides
        raise VideoOpError(f"FAL family {family_id} runs {' or '.join(ops)} on a clip: pass model_options.operation "
                           f"({', '.join(repr(n) for n in ops)}) with video_url.", "missing_operation")
    if not isinstance(name, str) or name not in ops:
        able = sorted(fid for fid, fops in VIDEO_OPS.items() if name in fops) if isinstance(name, str) else []
        takes = f" Families that can {name}: {', '.join(able)}." if able else ""
        raise VideoOpError(f"FAL family {family_id} cannot run operation {name!r} (it takes: {', '.join(ops) or 'none'}).{takes}",
                           "operation_unsupported")
    if not has_video:
        raise VideoOpError(f"operation {name!r} needs video_url: the source clip to {name}.", "missing_video_url")
    return ops[name]


def _type_ok(schema: dict[str, Any], value: Any) -> bool:
    if "anyOf" in schema:
        return any(_type_ok(s, value) for s in schema["anyOf"])
    if "enum" in schema:  # same type too: True must not pass as 1
        return any(value == e and type(value) is type(e) for e in schema["enum"])
    kind = schema.get("type")
    if kind == "boolean":
        return isinstance(value, bool)
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not math.isfinite(value)):
            return False
        if kind == "integer" and not float(value).is_integer():
            return False
        return schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf)
    if kind == "object":
        if not isinstance(value, dict):
            return False
        props = schema.get("properties")
        return props is None or all(k in props and _type_ok(props[k], v) for k, v in value.items())
    return kind is None


def check_options(op: VideoOp, model_options: Optional[dict[str, Any]]) -> dict[str, Any]:
    """fal-native extras for ``op`` from ``model_options`` (``operation`` excluded), each checked against its schema;
    an option the operation lacks or a value outside its schema raises :class:`VideoOpError` (never dropped)."""
    out: dict[str, Any] = {}
    for key, value in (model_options or {}).items():
        if key == "operation" or value is None:
            continue
        schema = op.options.get(key)
        if schema is None:
            raise VideoOpError(f"model_options.{key} is not an option of {op.endpoint} ({op.operation}); it takes: "
                               f"{', '.join(op.options) or 'none'}.", "invalid_model_options")
        if not _type_ok(schema, value):
            allowed = schema.get("enum") or ("true/false" if schema.get("type") == "boolean" else
                                            f"{schema.get('type', 'value')} {schema.get('minimum', '')}..{schema.get('maximum', '')}")
            raise VideoOpError(f"model_options.{key} must be {allowed}, not {value!r}.", "invalid_model_options")
        out[key] = value
    if op.operation == "motion" and "character_orientation" not in out:
        raise VideoOpError("Motion transfer needs model_options.character_orientation: image or video.")
    for a, b in op.excludes:
        if out.get(a) and out.get(b) is not None:
            raise VideoOpError(f"model_options.{a} cannot be combined with {b} on {op.endpoint}.", "invalid_model_options")
    return out


def _bounded_int(name: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).strip().lstrip("-").isdigit():
        raise VideoOpError(f"{name} must be a whole number with video_url.")
    number = int(str(value).strip())
    if not lo <= number <= hi:
        raise VideoOpError(f"{name} must be between {lo} and {hi} with video_url for this operation, not {number}.")
    return number


def check_request(op: VideoOp, raw: dict[str, Any]) -> dict[str, Any]:
    """Validate a clip-operation call's raw inputs (None = not passed) against ``op`` before anything is read or
    uploaded; returns the normalized inputs. The provider-side twin of ``check_media_request`` for operations: it also
    judges ``aspect_ratio`` / ``negative_prompt`` / ``audio`` and the reference lists the operation takes."""
    video = raw.get("video_url")
    if not (isinstance(video, str) and video.strip()):
        raise VideoOpError("video_url must be a non-empty string: an HTTPS URL or a local video file path.")
    if raw.get("audio_url") is not None:
        raise VideoOpError("pass either video_url (edit or extend a clip) or audio_url (talking avatar), not both.")
    source = raw.get("source_request_id")
    if source is not None and not (isinstance(source, str) and source.strip()):
        raise VideoOpError("source_request_id must be the non-empty `request_id` of an earlier result.")
    mixed = [k for k in _EXCLUSIVE if raw.get(k) not in (None, "", [])]
    if mixed:
        raise VideoOpError(f"{', '.join(mixed)} cannot be combined with video_url.", "conflicting_inputs")
    params = set(op.params)
    refused = [k for k in ("duration", "aspect_ratio", "resolution", "negative_prompt", "audio", "seed", "upscale")
               if k not in params and raw.get(k) not in (None, "") and not (k in ("audio", "upscale") and raw.get(k) is False)]
    if refused:
        raise VideoOpError(f"{', '.join(refused)} not supported with video_url for {op.operation} on {op.endpoint} "
                           f"(supported: {', '.join(sorted(params)) or 'prompt only'}).")
    out: dict[str, Any] = {"video_url": video.strip(), **({"source_request_id": source.strip()} if source else {})}
    for name, choices in (("resolution", op.resolutions), ("aspect_ratio", op.aspect_ratios)):
        value = raw.get(name)
        if value not in (None, ""):
            if not (isinstance(value, str) and value.strip() in choices):
                raise VideoOpError(f"{name} must be one of {', '.join(choices)} for {op.operation}, not {value!r}.")
            out[name] = value.strip()
    if raw.get("duration") is not None and op.durations:
        out["duration"] = _bounded_int("duration", raw["duration"], *op.durations)
        if op.duration_enum and out["duration"] not in op.duration_enum:
            raise VideoOpError(f"duration must be one of {', '.join(map(str, op.duration_enum))} s for {op.operation}.")
    if raw.get("seed") is not None and op.seed:
        out["seed"] = _bounded_int("seed", raw["seed"], *SEED_RANGE)
    if isinstance(raw.get("negative_prompt"), str) and raw["negative_prompt"].strip() and op.negative:
        out["negative_prompt"] = raw["negative_prompt"].strip()
    if raw.get("audio") is not None and op.audio_key:
        out["audio"] = media_audio(raw["audio"])
        if out["audio"] is None:
            raise VideoOpError("audio must be true or false with video_url.")
    refs = _check_references(op, raw)
    if op.operation == "motion" and not refs.get("image"):
        raise VideoOpError("Motion transfer requires one subject in reference_image_urls.")
    if refs:
        out["references"] = refs
    return out


def _check_references(op: VideoOp, raw: dict[str, Any]) -> dict[str, list[str]]:
    refs: dict[str, list[str]] = {}
    for kind, arg in REFERENCE_ARGS.items():
        value = raw.get(arg)
        if value in (None, []):
            continue
        items = [value] if isinstance(value, str) else value if isinstance(value, (list, tuple)) else None
        if items is None or not all(isinstance(i, str) and i.strip() for i in items):
            raise VideoOpError(f"{arg} must be a list of non-empty URL or file-path strings.", "invalid_media_argument")
        if kind not in op.references:
            takes = ", ".join(REFERENCE_ARGS[k] for k in op.references) or "no reference lists"
            raise VideoOpError(f"{arg} cannot be combined with video_url for {op.operation} on {op.endpoint} (it takes {takes}).",
                               "reference_unsupported")
        limit = op.references[kind][1]
        if len(items) > limit:
            raise VideoOpError(f"{arg} takes at most {limit} item(s) with video_url for {op.operation}; got {len(items)}.",
                               "too_many_references")
        refs[kind] = [i.strip() for i in items]
    if op.max_total_references is not None and sum(map(len, refs.values())) > op.max_total_references:
        raise VideoOpError(f"{op.endpoint} takes at most {op.max_total_references} reference files in all.", "too_many_references")
    return refs


def _check_requires(op: VideoOp, options: dict[str, Any], checked: dict[str, Any]) -> None:
    if op.audio_key in options and "audio" in checked and options[op.audio_key] != checked["audio"]:
        raise VideoOpError(f"audio conflicts with model_options.{op.audio_key}.")
    if "exr_export" in op.options and options.get("hdr") and checked.get("resolution") not in ("720p", "1080p"):
        raise VideoOpError("Luma HDR edits require 720p or 1080p resolution.")
    for option, other, value in op.requires:
        if options.get(option) and {**options, **checked}.get(other) != value:
            raise VideoOpError(f"model_options.{option} needs {other} {value!r} on {op.endpoint}.", "invalid_model_options")


def build_payload(op: VideoOp, checked: dict[str, Any], *, prompt: str, model_options: Optional[dict[str, Any]], managed: bool,
                  task_id: Optional[str] = None, upload: bool = True) -> dict[str, Any]:
    """The fal body for a call :func:`check_request` normalized. Options are validated first; then the clip and every
    reference are staged and checked as ONE batch before any upload (``upload=False`` skips staging, for callers that
    already hold fetchable URLs). Raises :class:`VideoOpError` / ``ValueError`` (model-safe)."""
    options = check_options(op, model_options)
    _check_requires(op, options, checked)
    refs: dict[str, list[str]] = checked.get("references") or {}
    if upload:
        items = [(checked["video_url"], "video")] + [(v, kind) for kind, values in refs.items() for v in values]
        urls = iter(prepare_media_batch(items, managed=managed, task_id=task_id))
        video_url = next(urls)
        refs = {kind: [next(urls) for _ in values] for kind, values in refs.items()}
    else:
        video_url = checked["video_url"]
    payload: dict[str, Any] = {"prompt": prompt, "video_url": video_url}
    if managed and checked.get("source_request_id"):
        payload["source_request_id"] = checked["source_request_id"]  # the gateway's ownership proof; never forwarded to fal
    for key in ("resolution", "aspect_ratio", "seed", "negative_prompt"):
        if key in checked:
            payload[key] = checked[key]
    if "duration" in checked:
        payload["duration"] = f"{checked['duration']}s" if op.duration_form == "suffix" else checked["duration"]
    if "audio" in checked and op.audio_key:
        payload[op.audio_key] = checked["audio"]
    for kind, values in refs.items():
        key = op.references[kind][0]
        payload[key] = values[0] if not key.endswith("s") else list(values)
    for key, value in options.items():
        payload.setdefault(key, value)  # tool-surface fields above win; options are fal-native extras only
    return payload


def output_seconds(result: Any, video: Any) -> Optional[float]:
    """Length of the produced clip when fal reports it (``video.duration`` or a top-level ``duration``), else None."""
    for value in ((video.get("duration") if isinstance(video, dict) else None), (result.get("duration") if isinstance(result, dict) else None)):
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return None


def request_video_input(family_id: str, model_options: Optional[dict[str, Any]], *, has_video: bool) -> Optional[dict[str, Any]]:
    """The ``video_input`` spec ONE call is judged against (its resolved operation), for the tool's pre-dispatch
    ``check_media_request``; None when the call runs no clip operation. Raises :class:`VideoOpError` like
    :func:`resolve_operation`."""
    op = resolve_operation(family_id, model_options, has_video=has_video)
    return spec_summary(op) if op else None


def capability_fields(family_id: str) -> dict[str, Any]:
    """What ``capabilities()`` / ``list_models()`` add for a family with clip operations (empty otherwise)."""
    video_input = video_input_capability(family_id)
    if video_input is None:
        return {}
    return {"video_input": video_input, "video_operations": list(VIDEO_OPS[family_id]), "model_options": model_options_schema(family_id)}