#!/usr/bin/env python3
"""``video_generate``: one tool dispatching to a plugin-registered :class:`VideoGenProvider`
(``agent/video_gen_provider.py`` ABC, ``agent/video_gen_registry.py``, ``plugins/video_gen/<name>/``).

Ships **no in-tree provider**: enable a plugin and select it in ``hermes tools`` → Video
Generation. The tool layer only does lightweight validation; each provider clamps/ignores
unsupported params inside ``generate``. Source media (``video_url`` to edit a clip, ``audio_url``
to drive an avatar) are accepted only when the active model's ``capabilities()`` declares a
``video_input`` / ``audio_input`` spec; params outside that spec are refused, never dropped.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from agent.video_gen_provider import (
    COMMON_ASPECT_RATIOS,
    COMMON_RESOLUTIONS,
    DEFAULT_ASPECT_RATIO,
    DEFAULT_RESOLUTION,
    MEDIA_INPUTS,
    MediaArgumentError,
    check_media_request,
    checked_media_list,
    checked_media_str,
    error_response,
    whole_number)
from tools.registry import registry, tool_error
from utils.booleans import parse_bool_token

logger = logging.getLogger(__name__)


VIDEO_GENERATE_SCHEMA: dict[str, Any] = {
    "name": "video_generate",
    # Placeholder: description AND params are rebuilt at get_tool_definitions() time by
    # _build_dynamic_video_schema() from capabilities() + the model's catalog entry. Optional
    # args are advertised ONLY when honored; the handler accepts them regardless (replay compat).
    "description": "(rebuilt at get_definitions() time — see _build_dynamic_video_schema)",
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": (
                    "Text instruction describing the desired video, motion, "
                    "subject, style, camera movement, etc."
                ),
            },
            "duration": {
                "type": "integer",
                "description": (
                    "Desired video duration in seconds. Providers clamp to "
                    "their supported range. Omit for the provider default."
                ),
            },
            "aspect_ratio": {
                "type": "string",
                "enum": list(COMMON_ASPECT_RATIOS),
                "description": "Output aspect ratio.",
                "default": DEFAULT_ASPECT_RATIO,
            },
            "resolution": {
                "type": "string",
                "enum": list(COMMON_RESOLUTIONS),
                "description": "Output resolution.",
                "default": DEFAULT_RESOLUTION,
            },
            # No ``model`` here: the backend/model is user configuration (``video_gen.model``), never an
            # agent choice (#83080 ruling). Capability-gated args are added by _build_dynamic_video_schema; never statically.
        },
        # NOTE (schema diet, #95681): image_url / reference_image_urls / negative_prompt / audio / seed /
        # upscale are added per-capability by _build_dynamic_video_schema.
        "required": ["prompt"],
    },
}


def _read_video_gen_key(key: str) -> Optional[str]:
    """Return the stripped ``video_gen.<key>`` string from config.yaml, or None."""
    try:
        from hermes_cli.config import cfg_get, load_config
        value = cfg_get(load_config(), "video_gen", key)
    except Exception as exc:
        logger.debug("Could not read video_gen config: %s", exc)
        return None
    return value.strip() if isinstance(value, str) and value.strip() else None


def _read_configured_video_provider() -> Optional[str]:
    return _read_video_gen_key("provider")


def _read_configured_video_model() -> Optional[str]:
    return _read_video_gen_key("model")


def _discovered_registry():
    """Import the provider registry after (idempotent) plugin discovery so user-installed plugins are visible."""
    from agent import video_gen_registry
    from hermes_cli.plugins import _ensure_plugins_discovered
    _ensure_plugins_discovered()
    return video_gen_registry, _ensure_plugins_discovered


def check_video_generation_requirements() -> bool:
    """True when at least one registered provider reports available."""
    registry_mod, _ = _discovered_registry()
    return any(_provider_call(p, "is_available", False) for p in registry_mod.list_providers())


def _resolve_active_provider():
    """Active provider or None.

    An *empty* registry forces a discovery refresh (sessions older than the plugin install). A populated but
    ambiguous one (several available providers, none configured) must not: a forced rediscovery reloads every
    plugin and bumps ``tools.registry._generation``, which is part of the gateway agent-cache signature, so the
    cached agent would be evicted and rebuilt on every turn.
    """
    try:
        registry_mod, ensure_discovered = _discovered_registry()
        provider = registry_mod.get_active_provider()
        if provider is None and not registry_mod.list_providers():
            ensure_discovered(force=True)
            provider = registry_mod.get_active_provider()
        return provider
    except Exception as exc:
        logger.debug("video_gen provider resolution failed: %s", exc)
        return None


def _missing_provider_error(configured: Optional[str]) -> str:
    if configured:
        return json.dumps(error_response(
            error=(f"video_gen.provider='{configured}' is set but no plugin registered that name. "
                   f"Run `hermes plugins list` to see installed video gen backends, or "
                   f"`hermes tools` → Video Generation to pick one."),
            error_type="provider_not_registered", provider=configured))
    return json.dumps(error_response(
        error=("No video generation backend is configured. Run `hermes tools` → "
               "Video Generation to enable one (xAI, FAL, OpenRouter, or DeepInfra)."),
        error_type="no_provider_configured"))


def _coerce_int(value: Any) -> Optional[int]:
    try:
        return None if value is None or value == "" else int(value)
    except (TypeError, ValueError):
        return None


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    return parse_bool_token(value) if isinstance(value, str) else None


# Reference lists the tool accepts, keyed by the capabilities() count that advertises each one.
_REFERENCE_ARGS = (("reference_image_urls", "max_reference_images", "image"),
                   ("reference_video_urls", "max_reference_videos", "video"),
                   ("reference_audio_urls", "max_reference_audios", "audio"))


def _model_options(args: dict[str, Any], caps: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """The nested ``model_options`` object, checked against the names the model advertises (``caps["model_options"]``);
    values are validated by the provider. Returns ``(options or None, error)``."""
    value = args.get("model_options")
    if value is None or value == {}:
        return None, None
    if not isinstance(value, dict):
        return None, "model_options must be an object."
    unknown = sorted(set(value) - set(caps.get("model_options") or {}))
    if unknown:
        return None, (f"model_options {', '.join(unknown)} are not taken by the configured video model"
                      + (f" (it takes: {', '.join(caps['model_options'])})." if caps.get("model_options") else "."))
    return value, None


def _unsupported_input(caps: dict[str, Any], media: dict[str, Any], camera_motion: Optional[str],
                       model_options: Optional[dict[str, Any]] = None) -> Optional[str]:
    """Why the configured model cannot take these inputs exactly as given (None when it can). Refused, never dropped:
    a dropped reference, end frame or camera move would bill a job that ignores the caller's choice."""
    reasons = caps.get("unsupported_reasons") or {}  # inputs the provider holds back on its current route, with the reason
    # Element media ride in the flat reference lists (guarded like any other input); the provider checks each index.
    element_media = (caps.get("model_options_media") or {}) if (model_options or {}).get("elements") else {}
    for key, cap, _kind in _REFERENCE_ARGS:
        allowed = max(int(caps.get(cap) or 0), int(element_media.get(key) or 0))
        if media.get(key) and len(media[key]) > allowed:
            if allowed:
                return f"{key} takes at most {allowed} items with the configured video model; got {len(media[key])}. Pass fewer."
            return (f"{key}: {reasons[key]}." if key in reasons else
                    f"The configured video model does not take {key}. Leave it out, or pick a model that does in "
                    "`hermes tools` → Video Generation.")
    if media.get("end_image_url") and not caps.get("supports_end_image"):
        return (f"end_image_url: {reasons['end_image_url']}." if "end_image_url" in reasons else
                "The configured video model does not take an end frame (end_image_url). Leave it out.")
    motions = caps.get("camera_motions") or []
    if camera_motion and camera_motion not in motions:
        return (f"camera_motion '{camera_motion}' is not one of the configured model's: {', '.join(motions)}." if motions
                else "The configured video model has no camera controls (camera_motion).")
    return None


def _lossy_control(args: dict[str, Any], caps: dict[str, Any]) -> Optional[str]:
    """Why a raw control cannot be read exactly, or a duration is out of bounds, for a model that opted in
    (``strict_duration`` / ``strict_controls`` / ``aspect_ratio_follows_input``). Judged before the coercion below, which would round it or read it as omitted and
    bill a different job; only an absent (None) control is omitted, never a blank one."""
    strict = caps.get("strict_controls")
    given = {name: value for name, value in args.items() if value is not None}
    try:
        seconds = whole_number("duration", given.get("duration")) if caps.get("strict_duration") else None
        if strict:
            whole_number("seed", given.get("seed"))
    except ValueError as exc:
        return str(exc)
    if seconds is not None and not caps["min_duration"] <= seconds <= caps["max_duration"]:
        return f"duration must be from {caps['min_duration']} to {caps['max_duration']} seconds, not {seconds}."
    for name in ("audio", "upscale"):
        if strict and name in given and _coerce_bool(given[name]) is None:
            return f"{name} must be true or false, not {given[name]!r}."
    for name, on in (("resolution", strict), ("aspect_ratio", strict or caps.get("aspect_ratio_follows_input"))):
        if on and name in given and not (isinstance(given[name], str) and given[name].strip()):
            return f"{name} must be one of the listed values, not {given[name]!r}. Omit it for the default."
    if strict and not isinstance(given.get("negative_prompt", ""), str):  # a blank one asks for nothing
        return f"negative_prompt must be text, not {given['negative_prompt']!r}."
    return None


def _confine_reference_media(media: dict[str, Any], task_id: Optional[str]) -> Optional[str]:
    """Sandbox confinement for reference videos/audio, in place; returns an error JSON or None. Videos resolve through the
    same guarded reader as images; audio has no sandbox reader, so a local audio path is refused off the local backend."""
    from tools.image_generation_tool import _confine_source_images  # health: allow PLC0415 -- same lazy chokepoint import as _handle_video_generate
    from tools.image_source import _is_local_terminal_backend  # health: allow PLC0415 -- same lazy chokepoint import as _handle_video_generate
    if media.get("reference_video_urls"):
        _, media["reference_video_urls"], error = _confine_source_images(
            None, media["reference_video_urls"], task_id, permitted=("video",))
        if error is not None:
            return error
    local_audio = [a for a in media.get("reference_audio_urls") or [] if not a.startswith(("http://", "https://", "data:"))]
    if local_audio and not _is_local_terminal_backend():
        return tool_error("reference_audio_urls must be public HTTPS URLs or data: URLs under a sandboxed terminal backend.")
    return None


def _prepare_images(images: dict[str, list[str]], caps: dict[str, Any],
                    task_id: Optional[str]) -> tuple[dict[str, list[str]], Optional[str]]:
    """Confine and (unless the provider reads local files itself) inline every image input as ONE batch, so they share
    the provider's inline body budget, and hand them back under the same names. Returns ``(images, error_json)``."""
    from tools.image_generation_tool import _confine_source_images  # health: allow PLC0415 -- same lazy chokepoint import as _handle_video_generate
    names = [name for name, values in images.items() for _ in values]
    flat = [value for values in images.values() for value in values]
    if not flat:
        return images, None
    _, flat, error = _confine_source_images(None, flat, task_id)
    if error is not None:
        return images, error
    # No video API reads our disk, so local paths become data: URLs (guarded read), unless the provider resolves
    # local files itself (FAL uploads them); only a provider declaring an inline body budget gets them downscaled.
    if not caps.get("accepts_local_image_paths"):
        from tools.fal_media_inputs import _fit_inline_budget, _inline_local_sources  # health: allow PLC0415 -- uploader pulls the image stack
        try:
            flat = _inline_local_sources(flat)
        except ValueError as exc:
            return images, tool_error(str(exc))
        if caps.get("max_inline_image_chars"):
            flat = _fit_inline_budget(flat, int(caps["max_inline_image_chars"]))
    out: dict[str, list[str]] = {name: [] for name in images}
    for name, value in zip(names, flat):
        out[name].append(value)
    return out, None


def _media_input_request(args: dict[str, Any], caps: dict[str, Any], provider_name: str,
                         model: Optional[str], provider: Any = None) -> tuple[dict[str, Any], Optional[str]]:
    """``check_media_request`` plus the tool-only checks: ``operation`` is never a parameter, and a
    resolution only a source-media spec accepts (Grok edit's ``auto``) needs that source."""
    if "operation" in args:
        return {}, ("`operation` is not a video_generate parameter: pass video_url to edit a clip or "
                    "audio_url to drive a talking avatar, when the configured model supports it")
    request_caps = getattr(provider, "media_request_caps", None)
    if callable(request_caps) and isinstance(args.get("video_url"), str):  # the spec of the operation THIS call runs
        try:
            caps = request_caps(args.get("model_options"), has_video=True)
        except ValueError as exc:
            return {}, str(exc)
    media, error = check_media_request(caps, args)
    if error and error.startswith("the configured video model cannot"):
        error = error.replace("the configured video model", f"the configured video model ({provider_name}/{model or 'default'})", 1)
    if error or media:
        return media, error
    resolution = args.get("resolution")
    media_only = {r for _a, cap, _k in MEDIA_INPUTS for r in ((caps.get(cap) or {}).get("resolutions") or ())
                  } - set(caps.get("resolutions") or ())
    if isinstance(resolution, str) and resolution.strip() in media_only:
        return {}, f"resolution {resolution.strip()!r} only applies when editing a clip or driving an avatar"
    return {}, None


def _handle_video_generate(args: dict[str, Any], **_kw: Any) -> str:
    prompt = (args.get("prompt") or "").strip()
    try:  # validated before any normalization: a blank or malformed entry is refused, never dropped into a text job
        media: dict[str, Any] = {key: checked_media_list(key, args.get(key)) for key, _cap, _kind in _REFERENCE_ARGS}
        image_url = checked_media_str("image_url", args.get("image_url"))
        media["end_image_url"] = checked_media_str("end_image_url", args.get("end_image_url"))
        camera_motion = checked_media_str("camera_motion", args.get("camera_motion"))
    except MediaArgumentError as exc:
        return tool_error(str(exc))
    task_id = _kw.get("task_id")
    provider = _resolve_active_provider()
    caps = _provider_call(provider, "capabilities", {}) if provider is not None else {}
    # Config, then provider default; a ``model`` in args is ignored (models do not choose models).
    model = (_read_configured_video_model() or provider.default_model()) if provider is not None else None
    # Every input is judged before any file is read, inlined or uploaded. A clip edit / avatar (``source_media``) refuses
    # references, end frames and camera moves itself (check_media_request); the rest are judged against the model.
    source_media, media_error = (_media_input_request(args, caps, getattr(provider, "name", "?"), model, provider)
                                 if provider is not None else ({}, None))
    if media_error is not None:
        return tool_error(media_error)
    model_options, options_error = _model_options(args, caps) if provider is not None else (None, None)
    if options_error is not None:
        return tool_error(options_error)
    unsupported = _unsupported_input(caps, media, camera_motion, model_options) if provider is not None and not source_media else None
    if unsupported := unsupported or _lossy_control(args, caps):
        return tool_error(unsupported)

    # Confinement chokepoint (mirrors image_generate): non-local backends hand providers data: URLs.
    images: dict[str, list[str]] = {"image_url": [image_url] if image_url else [],
                                    "reference_image_urls": media["reference_image_urls"] or [],
                                    "end_image_url": [media["end_image_url"]] if media["end_image_url"] else []}
    images, error = _prepare_images(images, caps, task_id)
    if error is None:
        error = _confine_reference_media(media, task_id)
    if error is not None:
        return error
    image_url = images["image_url"][0] if images["image_url"] else None
    media["reference_image_urls"] = images["reference_image_urls"] or None
    media["end_image_url"] = images["end_image_url"][0] if images["end_image_url"] else None
    # Coerced BEFORE validation (ordering parity: a bad value raises before a missing prompt).
    optional = {
        "duration": _coerce_int(args.get("duration")),
        "aspect_ratio": (args.get("aspect_ratio") or DEFAULT_ASPECT_RATIO).strip() or DEFAULT_ASPECT_RATIO,
        "resolution": (args.get("resolution") or DEFAULT_RESOLUTION).strip() or DEFAULT_RESOLUTION,
        "negative_prompt": (args.get("negative_prompt") or "").strip() or None,
        "audio": _coerce_bool(args.get("audio")),
        "seed": _coerce_int(args.get("seed")),
        "upscale": _coerce_bool(args.get("upscale"))}
    if model_options and not source_media:
        for key in ("resolution", "aspect_ratio"):
            if not args.get(key):
                optional.pop(key, None)  # let the provider distinguish omissions from conflicting explicit options
    if caps.get("aspect_ratio_follows_input") and not args.get("aspect_ratio"):
        optional.pop("aspect_ratio", None)  # the start image or the model decides, which a filled-in 16:9 would override
    if source_media:  # the validated values only: text/image-path defaults would change price or be refused
        optional = {}

    # Soft validation — providers do their own; our surface never accepts image-only.
    if not prompt and not (model_options or {}).get("multi_prompt"):  # a storyboard carries its prompts per shot
        return tool_error("prompt is required for video generation")
    configured = _read_configured_video_provider()
    if provider is None:
        return _missing_provider_error(configured)

    kwargs: dict[str, Any] = {
        "model": model, "image_url": image_url, **media, "camera_motion": camera_motion, **optional, **source_media,
        "model_options": model_options,
        **({"task_id": task_id} if source_media and task_id else {})}
    # Drop None entries so providers see clean defaults.
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    pname = getattr(provider, "name", "?")

    def _err(error: str, error_type: str) -> str:
        return json.dumps(error_response(
            error=error, error_type=error_type,
            provider=getattr(provider, "name", ""), model=model or "", prompt=prompt))
    try:
        result = provider.generate(prompt=prompt, **kwargs)
    except TypeError as exc:
        # An un-widened provider signature is a plugin bug, not a caller error.
        logger.warning("video_gen provider '%s' rejected kwargs (signature too narrow): %s", pname, exc)
        return _err(
            f"Provider '{pname}' signature is out of date with the video_generate schema. "
            f"Report this to the plugin author.",
            "provider_contract")
    except Exception as exc:
        logger.warning("video_gen provider '%s' raised: %s", pname, exc)
        return _err(f"Provider '{pname}' error: {exc}", "provider_exception")
    if not isinstance(result, dict):
        return _err("Provider returned a non-dict result", "provider_contract")
    return json.dumps(result)


# Dynamic schema — reflects the active backend's actual capabilities so the model usually gets
# the call right first try. tools.schemas.get_tool_definitions() keys its cache on config.yaml
# mtime, so the schema rebuilds on provider/model change. Optional params below are advertised
# only when the provider's capabilities() sets the flag (order = schema property order).
_CAPABILITY_PARAMS = (
    ("supports_negative_prompt", "negative_prompt", {
        "type": "string",
        "description": "Content to avoid in the output.",
    }),
    ("supports_audio", "audio", {
        "type": "boolean",
        "description": "Enable native audio generation (affects pricing tier).",
    }),
    ("supports_seed", "seed", {
        "type": "integer",
        "description": "Seed for reproducible outputs.",
    }),
    ("supports_upscale", "upscale", {
        "type": "boolean",
        "description": (
            "High-resolution pass via the backend's video upscaler "
            "(~2x, extra cost/latency). Omit for native resolution."
        ),
    }),
)

_GENERIC_DESCRIPTION = (
    "Generate video from text, a still image or reference images (configured model). "
    "Pass `image_url` to animate an image or `reference_image_urls` for "
    "reference-to-video. Source-video edits and audio-driven avatars are "
    "available only when listed below for the configured model. "
    "The backend and model family are user-configured via "
    "`hermes tools` → Video Generation; the agent does not pick them. "
    "Long-running generations may take 30 seconds to several minutes — "
    "the call blocks until the video is ready. Returns the result in the "
    "`video` field — either an HTTP URL or an absolute file path; reference "
    "it in your response using the current platform's file-delivery convention."
)


_MEDIA_PARAMS = {
    "video_url": ("video_input", {
        "type": "string",
        "description": ("Source clip to edit, extend or transfer motion from: an HTTPS URL, a local file path, or the `video` of an "
                        "earlier video_generate result (then also pass its `request_id` as source_request_id).")}),
    "source_request_id": ("video_input", {
        "type": "string",
        "description": ("`request_id` of the earlier video_generate result whose `video` you pass as video_url "
                        "(where required by the provider). Omit for other clips.")}),
    "audio_url": ("audio_input", {
        "type": "string",
        "description": "Speech that drives the avatar's lips: an HTTPS URL or a local audio file path."}),
}


def _media_input_schema(caps: dict[str, Any], parts: list[str]) -> dict[str, Any]:
    """``video_url`` / ``source_request_id`` / ``audio_url`` for the specs the active model declares,
    plus one description line per operation naming the params it honours."""
    properties = {key: param for key, (cap, param) in _MEDIA_PARAMS.items() if isinstance(caps.get(cap), dict)}
    for cap in ("video_input", "audio_input"):
        spec = caps.get(cap)
        if isinstance(spec, dict):
            params = ", ".join(spec.get("params") or ()) or "prompt only"
            resolutions = f"; resolution {'/'.join(spec['resolutions'])}" if spec.get("resolutions") else ""
            parts.append(f"- {spec.get('note') or cap} (other params with it: {params}{resolutions})")
    return properties


def _widen_resolution_for_media(param: dict[str, Any], caps: dict[str, Any]) -> None:
    """Media specs may take resolutions the text path doesn't (Grok edit's ``auto``): add them to the
    enum (the handler refuses them without that input) and state the model's real default, never 720p
    when the endpoint runs another tier by default (Infinitalk: 480p)."""
    specs = [caps[cap] for _a, cap, _k in MEDIA_INPUTS if isinstance(caps.get(cap), dict)]
    if "enum" in param:
        param["enum"] = list(dict.fromkeys([*param["enum"], *(r for spec in specs for r in spec.get("resolutions") or ())]))
    defaults = {name: op["default_resolution"] for spec in specs for name, op in spec.get("operations", {}).items()
                if op.get("default_resolution")}
    if defaults:
        param.pop("default", None)
        param["description"] = "Output resolution. With video_url, defaults: " + ", ".join(f"{k}: {v}" for k, v in defaults.items())
        return
    default = caps.get("default_resolution")
    if default:
        param["default"] = default
    elif "enum" in param and param.get("default") not in param["enum"]:
        param.pop("default", None)


def _schema(description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": ["prompt"]}}


def _provider_call(provider: Any, method: str, default: Any) -> Any:
    """``provider.<method>()`` or ``default`` when it raises or returns a falsy value."""
    try:
        return getattr(provider, method)() or default
    except Exception:
        return default


_REFERENCE_DESCRIPTIONS = {
    "image": "Reference images (subjects, characters, style)",
    "video": "Reference video clips (motion, camera, appearance)",
    "audio": "Reference audio clips (voice, music, rhythm)"}


def _reference_properties(caps: dict[str, Any]) -> dict[str, Any]:
    """reference_{image,video,audio}_urls for the kinds the model takes, bounded by its counts. Any reference switches
    the job to reference-to-video, which cannot be combined with image_url / end_image_url / camera_motion."""
    props: dict[str, Any] = {}
    element_media = caps.get("model_options_media") or {}
    for key, cap, kind in _REFERENCE_ARGS:
        limit = max(int(caps.get(cap) or 0), int(element_media.get(key) or 0))
        if limit <= 0:
            continue
        if not int(caps.get(cap) or 0):  # taken only as element media
            props[key] = {"type": "array", "items": {"type": "string"}, "maxItems": limit, "description": (
                "Files for model_options.elements, referenced there by 0-based index: HTTPS URLs or local file paths.")}
            continue
        param: dict[str, Any] = {"type": "array", "items": {"type": "string"}, "maxItems": limit, "description": (
            f"{_REFERENCE_DESCRIPTIONS[kind]}: HTTPS URLs or local file paths. Reference-to-video; "
            "not combinable with image_url.")}
        if kind == "image" and int(caps.get("min_reference_images") or 0) > 0:
            param["minItems"] = int(caps["min_reference_images"])
        props[key] = param
    return props


def _operation_properties(properties: dict[str, Any], caps: dict[str, Any]) -> None:
    """Widen the model surface for clip operations, without changing generation defaults."""
    operations = (caps.get("video_input") or {}).get("operations", {})
    for name, op in operations.items():
        for key, cap, kind in _REFERENCE_ARGS:
            if limit := op.get(cap):
                prop = properties.setdefault(key, {"type": "array", "items": {"type": "string"}, "description": f"Reference {kind} files with video_url."})
                prop["maxItems"] = max(limit, prop.get("maxItems", 0))
        for key in ("duration", "seed", "audio", "negative_prompt"):
            if key in op["params"] and key not in properties:
                properties[key] = {"type": {"audio": "boolean", "negative_prompt": "string"}.get(key, "integer"),
                                   "description": f"With video_url ({name})."}
        for key in ("resolution", "aspect_ratio"):
            if key in properties and "enum" in properties[key]:
                properties[key]["enum"] = list(dict.fromkeys([*properties[key]["enum"], *op.get(key + "s", [])]))
        for bound, field, reduce in (("minimum", "min_duration", min), ("maximum", "max_duration", max)):
            if field in op and bound in properties["duration"]:
                properties["duration"][bound] = reduce(properties["duration"][bound], op[field])
    if "multi_prompt" in (caps.get("model_options") or {}):
        properties["prompt"] = {**properties["prompt"], "description": "Use an empty string for model_options.multi_prompt, otherwise describe the scene."}


def _build_dynamic_video_schema() -> dict[str, Any]:
    """Description AND params from capabilities() + the model's catalog entry; enums and duration
    bounds tighten to the active model. Unadvertised args are still accepted (replay compat)."""
    static_props = VIDEO_GENERATE_SCHEMA["parameters"]["properties"]
    parts: list[str] = [_GENERIC_DESCRIPTION]
    configured_model = _read_configured_video_model()
    provider = _resolve_active_provider()
    if provider is None:
        parts.append(
            "\nNo video backend is available. Calls will return an error "
            "until the user picks one via `hermes tools` → Video Generation.")
        return _schema("\n".join(parts), {"prompt": static_props["prompt"]})
    caps = _provider_call(provider, "capabilities", {})
    models = _provider_call(provider, "list_models", [])
    active_model = configured_model or provider.default_model()
    model_meta = next((m for m in models if isinstance(m, dict) and m.get("id") == active_model), {})

    # Model caveats surface only what differs from the backend's overall capabilities.
    # FAL's plugin uses the singular ``modality`` key for single-modality entries.
    model_modalities = set(model_meta.get("modalities") or [])
    modality = model_meta.get("modality")
    if modality:
        model_modalities.add(modality)
    if "image" in model_modalities and "text" not in model_modalities:
        parts.append(
            "- this model is image-to-video only — image_url is REQUIRED; "
            "text-only calls will be rejected")
    elif "text" in model_modalities and "image" not in model_modalities:
        parts.append("- this model is text-to-video only — image_url is not supported")
    effective_modalities = model_modalities or set(caps.get("modalities") or [])
    can_i2v = "image" in effective_modalities
    t2v = "text" in effective_modalities
    if can_i2v and not t2v:
        parts.append("- image-to-video only: image_url is REQUIRED")
    elif not can_i2v:
        parts.append("- text-to-video only (no image input)")
    parts.extend(f"- {note}" for note in caps.get("description_notes") or ())
    properties: dict[str, Any] = {"prompt": static_props["prompt"]}
    if can_i2v:
        properties["image_url"] = {
            "type": "string",
            "description": (
                "Still image to animate (image-to-video): a public HTTPS URL "
                "or a local file path. Omit for text-to-video.")}
        if caps.get("supports_end_image"):
            properties["end_image_url"] = {
                "type": "string",
                "description": "Last frame of an image-to-video job (needs image_url): HTTPS URL or local file path."}
    properties.update(_reference_properties(caps))
    if caps.get("camera_motions"):
        properties["camera_motion"] = {
            "type": "string", "enum": list(caps["camera_motions"]), "description": "Camera move preset."}
    min_duration = model_meta.get("min_duration", caps.get("min_duration"))
    max_duration = model_meta.get("max_duration", caps.get("max_duration"))
    duration_param = dict(static_props["duration"])
    if min_duration and max_duration:
        duration_param["minimum"] = int(min_duration)
        duration_param["maximum"] = int(max_duration)
        duration_param["description"] = "Video duration in seconds. Omit for the provider default."
    properties["duration"] = duration_param

    # Tighten enums to the active backend's actual sets when declared.
    for key, caps_key in (("aspect_ratio", "aspect_ratios"), ("resolution", "resolutions")):
        param = dict(static_props[key])
        if caps.get(caps_key):
            param["enum"] = list(caps[caps_key])
        properties[key] = param
    if caps.get("aspect_ratio_follows_input"):
        properties["aspect_ratio"].pop("default", None)
        properties["aspect_ratio"]["description"] = (
            "Output aspect ratio. When omitted: the start image sets it with image_url, the model decides with reference_video_urls, otherwise 16:9.")
    _widen_resolution_for_media(properties["resolution"], caps)
    for flag, key, param in _CAPABILITY_PARAMS:
        if caps.get(flag):
            properties[key] = param
    properties.update(_media_input_schema(caps, parts))
    _operation_properties(properties, caps)
    if caps.get("model_options"):
        properties["model_options"] = {"type": "object", "additionalProperties": False, "properties": dict(caps["model_options"]),
                                       "description": "Options specific to the configured model."}
    if caps.get("audio_input") and not t2v and not caps.get("aspect_ratios"):
        properties.pop("aspect_ratio", None)  # avatar-only model: framing follows the face image
    if caps.get("audio_always_on") and not caps.get("supports_audio"):
        parts.append(
            "- audio: native stereo audio is generated with every video "
            "(always on; no toggle) — describe the desired sound in the "
            "prompt")
    return _schema("\n".join(parts), properties)


registry.register(
    name="video_generate",
    toolset="video_gen",
    schema=VIDEO_GENERATE_SCHEMA,
    handler=_handle_video_generate,
    check_fn=check_video_generation_requirements,
    requires_env=[],
    is_async=False,
    emoji="🎬",
    dynamic_schema_overrides=_build_dynamic_video_schema,
    # ``operation`` is always refused; the rest are advertised only for backends that support
    # them (``video_url``/``audio_url``/``source_request_id`` via a media-input spec).
    compat_args=("model_options", "operation", "video_url", "audio_url", "source_request_id", "image_url", "reference_image_urls",
                 "reference_video_urls", "reference_audio_urls", "end_image_url", "camera_motion", "negative_prompt",
                 "audio", "seed", "upscale"))