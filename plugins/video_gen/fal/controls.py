"""Operation-specific creative controls. No raw passthrough, media URLs or model IDs."""
from __future__ import annotations

from typing import Any

from agent.video_gen_provider import whole_number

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
                "Swap: editing with @Video1 and @Image1. Input + output billed.")},
            edit_sequence={"type": "integer", "minimum": 0, "description": (
                "Editing one local clip: reuse permitted paths, auto-split/retime, keep soundtrack. "
                "0 plans free; then pass approved job count. Omit audio.")},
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
    if family_id == "muse-video-2":
        caps.update(description_notes=[
            "To edit or restyle a clip, or swap an object or person in it, put the clip first in reference_video_urls and describe "
            "the change, e.g. 'Replace the mug in @Video1 with @Image1'. @Image1, @Video1 and @Audio1 number each reference list in order.",
            "Reference clips: at least 4 s each, 30 s in all, billed on top of the output. Set duration to the length you want: omitted means 5 s, not the clip's length.",
            "An omitted aspect_ratio uses the supported ratio closest to the start image or first clip.",
            "reference_audio_urls guide voice or music, alone or with other references (first 30 s of each)."])
    return caps


def checked_duration(family_id: str, family: dict[str, Any], duration: Any) -> Any:
    """The duration to run. A ``strict_duration`` family takes only whole seconds its endpoint offers, else ``ValueError``;
    any other family's value comes back untouched."""
    if not family.get("strict_duration"):
        return duration
    seconds = whole_number("duration", duration)
    choices, (lo, hi) = family.get("duration_enum"), family["durations"]
    if seconds is not None and not (seconds in choices if choices else lo <= seconds <= hi):
        offered = f"one of {', '.join(map(str, choices))}" if choices else f"{lo} to {hi}"
        raise ValueError(f"{family_id} takes a duration of {offered} seconds, not {seconds}.")
    return seconds


def _seed_error(family_id: str, family: dict[str, Any], seed: Any, model_options: dict[str, Any]) -> str | None:
    if not family["seed"]:
        takes = "takes seed only with reference inputs" if "seed" in properties(family_id) else "does not take seed"
        return f"{family_id} {takes}. Leave it out."
    try:
        number = whole_number("seed", seed)
    except ValueError as exc:
        return f"{family_id}: {exc}"
    if model_options.get("seed", number) != number:
        return f"{family_id}: seed {seed!r} and model_options.seed {model_options['seed']!r} differ. Pass one."
    return None


def strict_error(family_id: str, family: dict[str, Any], modality: str, *, prompt: str, aspect_ratio: Any, resolution: Any,
                 negative_prompt: Any, audio: Any, seed: Any, upscale: Any, model_options: dict[str, Any]) -> str | None:
    """Why a family that opted in cannot run these settings exactly as given, else None. ``family`` is the entry as seen
    on the endpoint this job runs on (``references.reference_family`` for reference jobs)."""
    if "edit_sequence" in model_options and any((audio is not None, upscale, seed is not None, negative_prompt)):
        return "Sequence edits keep source audio. Omit audio, upscale, seed and negative_prompt."
    aspects = family["aspect_ratios"] or ()
    if family.get("aspect_follows_input") and aspect_ratio is not None:
        image_sets_it = modality == "image" and "aspect_ratio" in family.get("image_drop_keys", ())
        if image_sets_it and not (aspect_ratio == "auto" and "auto" in aspects):
            return f"{family_id} follows the start image's framing. Leave aspect_ratio out when passing image_url."
        if not str(aspect_ratio).strip():
            return f"{family_id}: aspect_ratio is blank. Leave it out for the default."
    if not family.get("strict_controls"):
        return None
    tier = (family.get("resolution_aliases") or {}).get((resolution or "").lower(), resolution)
    for name, value, choices in (("resolution", tier, family["resolutions"]), ("aspect_ratio", aspect_ratio, aspects)):
        if value is not None and value not in choices:
            return f"{family_id} takes {name} {', '.join(choices)}, not {value!r}."
    if negative_prompt and not family["negative"]:
        return f"{family_id} does not take negative_prompt. Leave it out."
    if seed is not None and (issue := _seed_error(family_id, family, seed, model_options)):
        return issue
    if audio is not None and audio is not True and family.get("audio_native") and not family["audio"]:
        return f"{family_id} always generates audio and cannot turn it off. Leave audio out."
    for name, value in (("audio", audio), ("upscale", upscale)):
        if value is not None and type(value) is not bool:
            return f"{family_id}: {name} must be true or false, not {value!r}."
    limit = family.get("prompt_limits", {}).get(modality)
    if limit and len(prompt) > limit:
        return f"{family_id} takes a prompt of at most {limit} characters here; this one has {len(prompt)}."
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
    if "edit_sequence" in options:
        if options.get("task") != "editing" or len(refs["video"]) != 1 or refs.get("audio"):
            raise ValueError("edit_sequence requires task=editing, one local video and optionally reference images.")
        if options.keys() - {"task", "edit_sequence"}:
            raise ValueError("Use only task and edit_sequence in model_options for a soundtrack-preserving MP4 edit.")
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