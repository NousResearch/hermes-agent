"""Operation-specific creative controls. No raw passthrough, media URLs or model IDs."""
from __future__ import annotations

from typing import Any

from . import creative


_SEEDANCE = {"seedance-2.0", "seedance-2.0-fast", "seedance-2.0-mini", "seedance-2.5", "seedance-2.6"}


def _choice(*values: str) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


def properties(family_id: str) -> dict[str, Any]:
    props: dict[str, Any] = {}
    if family_id in _SEEDANCE:
        props.update(codec=_choice("auto", "H264", "H265"), return_last_frame={"type": "boolean"})
        if family_id != "seedance-2.0-mini":
            props["bitrate_mode"] = _choice("standard", "high")
    if family_id in ("seedance-2.5", "seedance-2.6"):
        props.update(
            task={**_choice("auto", "reference", "editing", "extension"), "description": (
                "References only. For swaps use editing with @Video1 and @Image1. Editing follows source length; "
                "extension continues a clip. Input and output video are billed.")},
            output_format=_choice("mp4", "mov"),
            seed={"type": "integer", "description": "Reference jobs only."},
        )
    if family_id == "seedance-2.5":  # 2.6 has no 480p tier, so no drafts
        props["draft"] = {"type": "boolean", "description": "480p preview; omit resolution."}
    if family_id == "flux-3":
        props["frame_indices"] = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1,
                                  "maxItems": 10, "description": "One distinct position per reference image, 24 fps. Pass duration."}
    return props


def capabilities(family_id: str) -> dict[str, Any]:
    props = properties(family_id)
    caps: dict[str, Any] = {"model_options": props} if props else {}
    if family_id == "flux-3":
        caps.update(description_notes=["For keyframes pair reference_image_urls with model_options.frame_indices."])
    if family_id == "seedance-2.6":
        caps.update(description_notes=["With image_url the clip takes the image's framing; aspect_ratio applies to text and reference jobs."])
    return caps


def strict_error(family_id: str, family: dict[str, Any], modality: str, *, duration: Any, aspect_ratio: Any, resolution: Any,
                 negative_prompt: Any, audio: Any, seed: Any, upscale: Any, model_options: dict[str, Any]) -> str | None:
    """Why a ``strict`` family cannot run these settings exactly as given (None when it can, or the family is not strict)."""
    if not family.get("strict"):
        return None
    lo, hi = family["durations"]
    if duration is not None and (type(duration) is not int or not lo <= duration <= hi):
        return f"{family_id} takes a whole-second duration from {lo} to {hi}, not {duration!r}."
    tier = (family.get("resolution_aliases") or {}).get((resolution or "").lower(), resolution)
    aspects = ("auto",) if modality == "image" and "aspect_ratio" in family.get("image_drop_keys", ()) else family["aspect_ratios"]
    for name, value, choices in (("resolution", tier, family["resolutions"]), ("aspect_ratio", aspect_ratio, aspects)):
        if value is not None and value not in choices:
            where = " with image_url (the clip takes the image's framing)" if choices == ("auto",) else ""
            return f"{family_id} takes {name} {', '.join(choices)}{where}, not {value!r}."
    for name, value in (("audio", audio), ("upscale", upscale)):
        if value is not None and type(value) is not bool:
            return f"{family_id}: {name} must be true or false, not {value!r}."
    if negative_prompt and not family["negative"]:
        return f"{family_id} does not take negative_prompt. Leave it out."
    if seed is not None and modality != "reference" and not family["seed"]:
        return f"{family_id} takes seed only with reference inputs. Leave it out."
    if seed is not None and (type(seed) is not int or model_options.get("seed", seed) != seed):
        return f"{family_id}: seed must be one whole number, not {seed!r}" + (
            f" with model_options.seed {model_options['seed']!r}." if "seed" in model_options else ".")
    return None


def _validate_frames(indices: Any, refs: dict, duration: int | None) -> None:
    if type(duration) is not int or not 5 <= duration <= 20:
        raise ValueError("FLUX keyframes need an explicit duration of 5–20 seconds.")
    if (not isinstance(indices, list) or not 1 <= len(indices) <= 10 or len(indices) != len(refs.get("image", ()))
            or any(type(i) is not int or not 0 <= i <= duration * 24 for i in indices) or len(indices) != len(set(indices))):
        raise ValueError("Supply one unique frame_indices position per reference image (1–10), from 0 to duration × 24.")


def validate(family_id: str, supplied: Any, refs: dict, duration: int | None,
             resolution: str | None = None, aspect_ratio: str | None = None) -> dict[str, Any]:
    options = {} if supplied is None else supplied
    props = properties(family_id)
    if not isinstance(options, dict) or options.keys() - props.keys():
        raise ValueError(f"Unsupported model_options for {family_id}. Available: {', '.join(props) or 'none'}.")
    options = {name: value if name == "frame_indices" else creative.check_scalar(name, props[name], value)
               for name, value in options.items()}
    if family_id == "flux-3" and (refs or "frame_indices" in options):
        _validate_frames(options.get("frame_indices"), refs, duration)
    if not refs and ("task" in options or "seed" in options):
        raise ValueError("Seedance task and model_options.seed require reference inputs.")
    if options.get("task") in ("editing", "extension") and not refs.get("video"):
        raise ValueError("Editing and extension require reference_video_urls.")
    if options.get("task") == "editing" and duration is not None:
        raise ValueError("Editing follows the source video length; omit duration.")
    if options.get("task") in ("editing", "extension") and aspect_ratio not in (None, "auto"):
        raise ValueError("Editing and extension follow the source framing; omit aspect_ratio.")
    if options.get("draft") and resolution not in (None, "480p"):
        raise ValueError("Draft requires 480p; omit resolution or disable draft.")
    return options


def visual_options(family_id, supplied, refs, modality, duration, resolution, aspect, end_image, resolved_duration):
    special = properties(family_id)
    options = validate(family_id, {k: v for k, v in supplied.items() if k in special}, refs, duration, resolution, aspect)
    options.update(creative.visual_options(family_id, {k: v for k, v in supplied.items() if k not in special},
                                           modality, resolved_duration, resolution or "720p", end_image))
    return options


def keyframes(refs: dict, options: dict) -> dict:
    return {"keyframes": [{"frame_index": index, "image_url": image}
                          for index, image in zip(options["frame_indices"], refs["image"], strict=True)]}


def apply(payload: dict, options: dict) -> None:
    payload.update({key: value for key, value in options.items() if key != "frame_indices"})
    if options.get("task") in ("editing", "extension"):
        payload["aspect_ratio"] = "auto"
    if options.get("task") == "editing":
        payload["duration"] = "auto"
    if options.get("draft"):
        payload["resolution"] = "480p"


def result_fields(result: Any) -> dict:
    if not isinstance(result, dict):
        return {}
    extra = {key: result[key] for key in ("draft_id", "seed") if result.get(key) is not None}
    frame = result.get("last_frame")
    if isinstance(frame, dict) and frame.get("url"):
        extra["last_frame_url"] = frame["url"]
    return extra