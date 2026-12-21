"""Simple model-specific creative controls for FAL video families (``model_options``).

Scalar, fal-native fields only (booleans, bounded numbers, enums) taken from each endpoint's live OpenAPI schema
(audit 2026-12-20). Keyed by family and generation modality (``text``/``image``/``reference``/``avatar``); a field is
sent under its own fal name, unchanged. Deliberately absent: moderation switches, media URLs, model/billing/routing
knobs, ``end_user_id``, fields the core tool already owns (prompt, duration, aspect, resolution, seed, audio), and
anything already handled by ``controls.py``/``kling.py``/``video_ops.py``.
"""
from __future__ import annotations

import math
from typing import Any

MODALITIES = ("text", "image", "reference", "avatar")

# family_id -> modality -> field -> JSON-schema subset (type, enum | minimum/maximum, default, description)
_CONTROLS: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
for _family, _modes, _key, _spec in (
    ('hailuo-02', 'image text', 'prompt_optimizer', {'type': 'boolean'}),
    ('hailuo-02-pro', 'image text', 'prompt_optimizer', {'type': 'boolean'}),
    ('hailuo-2.3', 'image text', 'prompt_optimizer', {'type': 'boolean'}),
    ('hailuo-2.3-pro', 'image text', 'prompt_optimizer', {'type': 'boolean'}),
    ('happy-wan-prime', 'image reference text', 'hdr', {'type': 'boolean'}),
    ('infinitalk', 'avatar', 'acceleration', {'enum': ['none', 'regular', 'high'], 'type': 'string'}),
    ('kling-v2.5-turbo-pro', 'image text', 'cfg_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('kling-v2.6-pro', 'text', 'cfg_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('kling-v3', 'image text', 'cfg_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('kling-v3-4k', 'image text', 'cfg_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('kling-v3-pro', 'image text', 'cfg_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'acceleration', {'enum': ['none', 'regular', 'high', 'full'], 'type': 'string'}),
    ('ltx-2.3', 'image text', 'audio_cfg_scale', {'maximum': 20, 'minimum': 1, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'audio_modality_scale', {'maximum': 10, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'audio_rescaling_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'audio_stg_scale', {'maximum': 20, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'camera_lora', {'enum': ['dolly_in', 'dolly_out', 'dolly_left', 'dolly_right', 'jib_up', 'jib_down', 'static', 'none'], 'type': 'string'}),
    ('ltx-2.3', 'image text', 'camera_lora_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'distill_lora_first_pass_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'distill_lora_second_pass_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('ltx-2.3', 'image', 'end_image_strength', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'fps', {'maximum': 60, 'minimum': 1, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'gradient_estimation_gamma', {'maximum': 10, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image', 'image_strength', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image', 'interpolation_direction', {'enum': ['forward', 'backward'], 'type': 'string'}),
    ('ltx-2.3', 'image text', 'num_inference_steps', {'maximum': 50, 'minimum': 8, 'type': 'integer'}),
    ('ltx-2.3', 'image text', 'scheduler', {'enum': ['ltx2', 'linear_quadratic', 'beta'], 'type': 'string'}),
    ('ltx-2.3', 'image text', 'use_multiscale', {'type': 'boolean'}),
    ('ltx-2.3', 'image text', 'use_restart_sampling', {'type': 'boolean'}),
    ('ltx-2.3', 'image text', 'video_cfg_scale', {'maximum': 20, 'minimum': 1, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'video_modality_scale', {'maximum': 10, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'video_quality', {'enum': ['low', 'medium', 'high', 'maximum'], 'type': 'string'}),
    ('ltx-2.3', 'image text', 'video_rescaling_scale', {'maximum': 1, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'video_stg_scale', {'maximum': 20, 'minimum': 0, 'type': 'number'}),
    ('ltx-2.3', 'image text', 'video_write_mode', {'enum': ['fast', 'balanced', 'small'], 'type': 'string'}),
    ('ltx-2.3-fast', 'image text', 'fps', {'enum': [24, 25, 48, 50], 'type': 'integer'}),
    ('ltx-2.5', 'image text', 'fps', {'enum': [24, 25, 48, 50], 'type': 'integer'}),
    ('ltx-2.5-pro', 'image text', 'fps', {'enum': [24, 25, 50], 'type': 'integer'}),
    ('luma-ray-3.2', 'image text', 'hdr', {'type': 'boolean'}),
    ('luma-ray-3.2', 'image text', 'loop', {'type': 'boolean'}),
    ('minimax-h3', 'image reference text', 'prompt_expansion_mode', {'enum': ['disabled', 'fast', 'balanced', 'quality'], 'type': 'string'}),
    ('pixverse-v6', 'image text', 'generate_multi_clip_switch', {'type': 'boolean'}),
    ('pixverse-v6', 'image text', 'style', {'enum': ['anime', '3d_animation', 'clay', 'comic', 'cyberpunk'], 'type': 'string'}),
    ('pixverse-v6', 'image text', 'thinking_type', {'enum': ['enabled', 'disabled', 'auto'], 'type': 'string'}),
    ('seedance-1.0-pro', 'image text', 'camera_fixed', {'type': 'boolean'}),
    ('seedance-1.0-pro-fast', 'image text', 'camera_fixed', {'type': 'boolean'}),
    ('seedance-1.5-pro', 'image text', 'camera_fixed', {'type': 'boolean'}),
    ('veo3.1', 'image text', 'auto_fix', {'type': 'boolean'}),
    ('wan-2.2', 'image text', 'acceleration', {'enum': ['none', 'regular'], 'type': 'string'}),
    ('wan-2.2', 'image text', 'adjust_fps_for_interpolation', {'type': 'boolean'}),
    ('wan-2.2', 'image text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-2.2', 'image text', 'frames_per_second', {'maximum': 60, 'minimum': 4, 'type': 'integer'}),
    ('wan-2.2', 'image text', 'guidance_scale', {'maximum': 10, 'minimum': 1, 'type': 'number'}),
    ('wan-2.2', 'image text', 'guidance_scale_2', {'maximum': 10, 'minimum': 1, 'type': 'number'}),
    ('wan-2.2', 'image text', 'interpolator_model', {'enum': ['none', 'film', 'rife'], 'type': 'string'}),
    ('wan-2.2', 'image text', 'num_inference_steps', {'maximum': 40, 'minimum': 2, 'type': 'integer'}),
    ('wan-2.2', 'image text', 'num_interpolated_frames', {'maximum': 4, 'minimum': 0, 'type': 'integer'}),
    ('wan-2.2', 'image text', 'shift', {'maximum': 10, 'minimum': 1, 'type': 'number'}),
    ('wan-2.2', 'image text', 'video_quality', {'enum': ['low', 'medium', 'high', 'maximum'], 'type': 'string'}),
    ('wan-2.2', 'image text', 'video_write_mode', {'enum': ['fast', 'balanced', 'small'], 'type': 'string'}),
    ('wan-2.2-5b', 'image text', 'adjust_fps_for_interpolation', {'type': 'boolean'}),
    ('wan-2.2-5b', 'image text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-2.2-5b', 'image text', 'frames_per_second', {'maximum': 60, 'minimum': 4, 'type': 'integer'}),
    ('wan-2.2-5b', 'image text', 'guidance_scale', {'maximum': 10, 'minimum': 1, 'type': 'number'}),
    ('wan-2.2-5b', 'image text', 'interpolator_model', {'enum': ['none', 'film', 'rife'], 'type': 'string'}),
    ('wan-2.2-5b', 'image text', 'num_inference_steps', {'maximum': 50, 'minimum': 2, 'type': 'integer'}),
    ('wan-2.2-5b', 'image text', 'num_interpolated_frames', {'maximum': 4, 'minimum': 0, 'type': 'integer'}),
    ('wan-2.2-5b', 'image text', 'shift', {'maximum': 10, 'minimum': 1, 'type': 'number'}),
    ('wan-2.2-5b', 'image text', 'video_quality', {'enum': ['low', 'medium', 'high', 'maximum'], 'type': 'string'}),
    ('wan-2.2-5b', 'image text', 'video_write_mode', {'enum': ['fast', 'balanced', 'small'], 'type': 'string'}),
    ('wan-2.2-turbo', 'image text', 'acceleration', {'enum': ['none', 'regular'], 'type': 'string'}),
    ('wan-2.2-turbo', 'image text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-2.2-turbo', 'image text', 'video_quality', {'enum': ['low', 'medium', 'high', 'maximum'], 'type': 'string'}),
    ('wan-2.2-turbo', 'image text', 'video_write_mode', {'enum': ['fast', 'balanced', 'small'], 'type': 'string'}),
    ('wan-2.5', 'image text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-2.6', 'image reference text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-2.6', 'image reference text', 'multi_shots', {'type': 'boolean'}),
    ('wan-2.7', 'image text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-3.0', 'image reference text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-3.0', 'image reference text', 'enable_thinking', {'type': 'boolean'}),
    ('wan-3.0-prime', 'image reference text', 'enable_prompt_expansion', {'type': 'boolean'}),
    ('wan-3.0-prime', 'image reference text', 'enable_thinking', {'type': 'boolean'}),
):
    for _mode in _modes.split():
        _CONTROLS.setdefault(_family, {}).setdefault(_mode, {})[_key] = _spec


def visual_options(family_id, supplied, modality, duration, resolution, end_image):
    fields = validate(family_id, {k: v for k, v in supplied.items() if k in owns(family_id)}, modality)
    if family_id == "luma-ray-3.2":
        if fields.get("loop") and (fields.get("hdr") or end_image or (modality == "text" and duration not in (None, 5))):
            raise ValueError("Luma loop needs standard dynamic range, no end frame and 5 seconds for text generation.")
        if fields.get("hdr") and (resolution not in ("720p", "1080p") or (modality == "text" and duration == 10)):
            raise ValueError("Luma HDR needs 720p or 1080p and does not support 10-second text generation.")
    if family_id == "happy-wan-prime" and fields.get("hdr") and resolution not in ("4k", "2160p"):
        raise ValueError("Happy Wan Prime HDR requires 4k resolution.")
    if "end_image_strength" in fields and not end_image:
        raise ValueError("end_image_strength needs end_image_url.")
    return fields


def _merge(family_id: str) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for modality, fields in (_CONTROLS.get(family_id) or {}).items():
        for key, schema in fields.items():
            entry = merged.setdefault(key, {k: v for k, v in schema.items() if k not in ("minimum", "maximum", "enum")})
            entry.setdefault("x-modalities", []).append(modality)
            for bound in ("minimum", "maximum", "enum"):  # widest envelope across modalities; validate() is exact
                if bound in schema:
                    cur = entry.get(bound)
                    if bound == "enum":
                        entry[bound] = list(dict.fromkeys((cur or []) + schema[bound]))
                    else:
                        entry[bound] = schema[bound] if cur is None else (min if bound == "minimum" else max)(cur, schema[bound])
    return merged


def properties(family_id: str, modality: str | None = None) -> dict[str, dict[str, Any]]:
    """JSON-schema properties for ``model_options``. With ``modality``, that operation's exact schemas; without,
    every modality merged (``x-modalities`` lists where each field applies; description notes it)."""
    if modality is not None:
        return {k: dict(v) for k, v in ((_CONTROLS.get(family_id) or {}).get(modality) or {}).items()}
    out = _merge(family_id)
    for schema in out.values():
        mods = schema["x-modalities"]
        if len(mods) < len(_CONTROLS[family_id]):
            schema["description"] = (schema.get("description", "") + f" ({'/'.join(mods)} only)").strip()
    return out


def _check(key: str, schema: dict[str, Any], value: Any) -> Any:
    kind = schema["type"]
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError(f"model_options.{key} must be a boolean.")
    elif kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"model_options.{key} must be a {kind}.")
        if kind == "integer":
            if value != int(value):
                raise ValueError(f"model_options.{key} must be an integer.")
            value = int(value)
        lo, hi = schema.get("minimum"), schema.get("maximum")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise ValueError(f"model_options.{key} must be between {lo if lo is not None else '-inf'} and "
                             f"{hi if hi is not None else 'inf'}.")
    elif kind == "string":
        if not isinstance(value, str):
            raise ValueError(f"model_options.{key} must be a string.")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"model_options.{key} must be one of: {', '.join(map(str, schema['enum']))}.")
    return value


def validate(family_id: str, options: Any, modality: str) -> dict[str, Any]:
    """Validate ``options`` for one generation; returns fal-native fields to merge into the payload.

    Raises ``ValueError`` for unknown keys, keys valid only on another modality, wrong types or out-of-range values.
    Callers should pass only the keys this module owns (see ``owns``)."""
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("model_options must be an object.")
    allowed = (_CONTROLS.get(family_id) or {}).get(modality) or {}
    everywhere = _merge(family_id)
    out: dict[str, Any] = {}
    for key, value in options.items():
        if key not in allowed:
            if key in everywhere:
                raise ValueError(f"model_options.{key} is not available for {modality} on {family_id} "
                                 f"(only {'/'.join(everywhere[key]['x-modalities'])}).")
            raise ValueError(f"Unsupported model_options.{key} for {family_id} {modality}. "
                             f"Available: {', '.join(sorted(allowed)) or 'none'}.")
        if value is None:
            continue
        out[key] = _check(key, allowed[key], value)
    return out


def owns(family_id: str) -> frozenset[str]:
    """Every ``model_options`` key this module handles for the family (any modality)."""
    return frozenset(k for fields in (_CONTROLS.get(family_id) or {}).values() for k in fields)