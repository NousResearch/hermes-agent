"""Kling character elements and multi-shot storyboards for the FAL Kling families.

Three ``model_options`` (the tool's nested, model-specific argument) are handled here, mirroring fal's live OpenAPI
schemas for each endpoint (checked against ``fal.ai/api/openapi/queue/openapi.json?endpoint_id=...``):

* ``multi_prompt``: a storyboard of 1-6 shots, each ``{prompt <= 512 chars, duration 1-15 s}``, adding up to 3-15 s.
  Mutually exclusive with ``prompt`` and with an end frame. Taken by every Kling 3.0 tier (Standard, Pro, 4K, Turbo,
  Turbo Pro) and Kling O3, on text-, image- and (O3) reference-to-video.
* ``shot_type``: ``customize`` (use ``multi_prompt``; required with it) or ``intelligent`` (the model plans the shots
  from one ``prompt``). Not declared by the Turbo tiers.
* ``elements``: characters/objects kept consistent across the clip, referred to in the prompt as ``@Element1``... Each
  one is an image set (a frontal view plus 1-3 extra angles) or a single 3-10 s video (at most one per job). Taken by the
  Kling 3.0 Standard/Pro/4K image-to-video endpoints and by Kling O3 reference-to-video.

Element media are never given as URLs inside ``elements``. Each element names 0-based **indices** into the tool's flat
``reference_image_urls`` / ``reference_video_urls`` lists, so every file goes through the same guarded confinement and
staging as any other input (credential guard, sandbox reader, content sniff), and the whole job (start frame, end frame,
element media, loose reference images) is read and checked as ONE batch before anything is uploaded.

The managed Nous gateway forwards ``elements`` / ``multi_prompt`` / ``shot_type`` to fal unchanged (only its
``rewrites.ts`` rows touch a body: top-level ``duration`` form, and ``reference_image_urls`` -> ``image_urls`` on O3
reference-to-video), so both routes send the same nested shape.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.video_gen_provider import prepare_media_batch

from . import references

OPTION_KEYS = ("elements", "multi_prompt", "shot_type")
SHOT_TYPES = ("customize", "intelligent")

# Per family: the options each modality's endpoint declares in fal's schema.
_V3 = {"text": frozenset({"multi_prompt", "shot_type"}), "image": frozenset({"multi_prompt", "shot_type", "elements"})}
_V3_TURBO = {"text": frozenset({"multi_prompt"}), "image": frozenset({"multi_prompt"})}
SUPPORT: dict[str, dict[str, frozenset[str]]] = {
    "kling-v3": _V3, "kling-v3-pro": _V3, "kling-v3-4k": _V3,
    "kling-v3-turbo": _V3_TURBO, "kling-v3-turbo-pro": _V3_TURBO,
    "kling-o3": {"text": frozenset({"multi_prompt", "shot_type"}), "image": frozenset({"multi_prompt", "shot_type"}),
                 "reference": frozenset({"multi_prompt", "shot_type", "elements"})},
}

# Storyboard bounds: shot prompt maxLength 512 and per-shot "1".."15" (KlingV3MultiPromptElement); total within the
# top-level duration enum "3".."15"; 1-6 shots (stated on the Turbo schemas, Kling's documented storyboard limit).
MAX_SHOTS = 6
SHOT_PROMPT_MAX = 512
SHOT_SECONDS = (1, 15)
TOTAL_SECONDS = (3, 15)
DEFAULT_SHOT_SECONDS = 5  # the schema's per-shot default when a shot omits duration

# Elements (KlingV3ComboElementInput): frontal + 1-3 reference angles, or one video; one video element per job.
MAX_ELEMENT_ANGLES = 3
# O3 reference-to-video: "Maximum 4 total (elements + reference images) when using video"; otherwise the 7-file bound
# the O3 reference spec already uses. The v3 image-to-video schema states no count; the same 7 is applied there.
MAX_ELEMENTS_TOTAL = 7
MAX_ELEMENTS_TOTAL_WITH_VIDEO = 4
# x-fal limits on every element image / video field.
IMAGE_MAX_BYTES = 50 * 1024 * 1024
IMAGE_MIN_SIDE = 300
IMAGE_ASPECT = (0.4, 2.5)
VIDEO_MAX_BYTES = 200 * 1024 * 1024
VOICE_ID_MAX = 128

# voice_id names a voice created on the caller's own fal account (fal-ai/kling-video/create-voice); on the managed route
# the job runs on the gateway's account, where such an id cannot resolve, so it is direct-only.
_ELEMENT_KEYS = frozenset({"frontal_image", "reference_images", "video", "voice_id"})


def supported(family_id: str, modality: Optional[str] = None) -> frozenset[str]:
    """Options the family takes on that modality's endpoint (any modality when None)."""
    table = SUPPORT.get(family_id) or {}
    if modality is not None:
        return table.get(modality, frozenset())
    return frozenset().union(*table.values()) if table else frozenset()


def _where(family_id: str, option: str) -> str:
    mods = [m for m, opts in (SUPPORT.get(family_id) or {}).items() if option in opts]
    names = {"text": "text-to-video", "image": "image-to-video (with image_url)", "reference": "reference-to-video"}
    return " and ".join(names[m] for m in mods)


def option_schemas(family_id: str, *, managed: bool) -> dict[str, dict[str, Any]]:
    """JSON-schema properties for the ``model_options`` object (only the options this family takes)."""
    opts = supported(family_id)
    out: dict[str, dict[str, Any]] = {}
    if "multi_prompt" in opts:
        out["multi_prompt"] = {
            "type": "array", "minItems": 1, "maxItems": MAX_SHOTS,
            "description": (f"Multi-shot storyboard, one entry per shot in order ({_where(family_id, 'multi_prompt')}). "
                            f"Shot durations add up to the clip length ({TOTAL_SECONDS[0]}-{TOTAL_SECONDS[1]} s); omit "
                            "top-level duration or set it to that sum. Set prompt to an empty string: prompt and "
                            "multi_prompt are mutually exclusive. Not combinable with end_image_url."),
            "items": {"type": "object", "additionalProperties": False, "required": ["prompt"], "properties": {
                "prompt": {"type": "string", "maxLength": SHOT_PROMPT_MAX, "description": "What happens in this shot."},
                "duration": {"type": "integer", "minimum": SHOT_SECONDS[0], "maximum": SHOT_SECONDS[1],
                             "description": f"Shot length in seconds (default {DEFAULT_SHOT_SECONDS})."}}}}
    if "shot_type" in opts:
        out["shot_type"] = {
            "type": "string", "enum": list(SHOT_TYPES),
            "description": ("'intelligent': the model plans the shot structure from a single prompt. 'customize' "
                            "(default) uses multi_prompt's shots; sent automatically with multi_prompt.")}
    if "elements" in opts:
        props: dict[str, Any] = {
            "frontal_image": {"type": "integer", "minimum": 0, "description": "0-based index into reference_image_urls: the main front view."},
            "reference_images": {"type": "array", "minItems": 1, "maxItems": MAX_ELEMENT_ANGLES,
                                 "items": {"type": "integer", "minimum": 0},
                                 "description": "0-based indices into reference_image_urls: 1-3 extra angles of the same subject."},
            "video": {"type": "integer", "minimum": 0,
                      "description": "0-based index into reference_video_urls (3-10 s, 720-2160 px, 24-60 fps). At most one video element per job."},
        }
        if not managed:
            props["voice_id"] = {"type": "string", "maxLength": VOICE_ID_MAX,
                                 "description": "Optional voice id from fal-ai/kling-video/create-voice, bound to this element."}
        out["elements"] = {
            "type": "array", "minItems": 1, "maxItems": MAX_ELEMENTS_TOTAL,
            "description": (f"Characters/objects kept consistent in the clip ({_where(family_id, 'elements')}); refer to "
                            "them in the prompt as @Element1, @Element2, ... Each element is EITHER an image set "
                            "(frontal_image + reference_images) OR one video, by index into reference_image_urls / "
                            "reference_video_urls; list each file there once."
                            + (" Other reference_image_urls entries are style/appearance images (@Image1, ...)."
                               if "elements" in supported(family_id, "reference") else
                               " Every reference_image_urls entry must belong to an element.")
                            + f" At most {MAX_ELEMENTS_TOTAL} elements + images in all, {MAX_ELEMENTS_TOTAL_WITH_VIDEO} with a video."),
            "items": {"type": "object", "additionalProperties": False, "properties": props}}
    return out


def media_allowance(family_id: str) -> dict[str, int]:
    """Reference-list sizes the tool must admit when ``model_options.elements`` is given (the provider validates each
    index exactly); empty when the family takes no elements."""
    if "elements" not in supported(family_id):
        return {}
    return {"reference_image_urls": MAX_ELEMENTS_TOTAL * (1 + MAX_ELEMENT_ANGLES), "reference_video_urls": 1}


@dataclass
class Plan:
    """A validated Kling request: which endpoint modality runs it and the option fields to send."""
    family_id: str
    modality: str  # "text" | "image" | "reference"
    options: dict[str, Any] = field(default_factory=dict)  # shot_type / multi_prompt, already in fal's form
    elements: list[dict[str, Any]] = field(default_factory=list)  # validated index form
    loose_images: list[str] = field(default_factory=list)  # reference images not used by an element (O3 image_urls)
    duration: Optional[int] = None  # the storyboard total when multi_prompt is given

    @property
    def needs_prompt(self) -> bool:
        return "multi_prompt" not in self.options

    def shared_refs(self, refs: dict[str, list[str]]) -> dict[str, list[str]]:
        """The reference lists the shared ``references`` path still judges: all of them without elements, else only the
        loose images (element media are this module's)."""
        if not self.elements:
            return refs
        return {"image": list(self.loose_images)} if self.loose_images else {}


Refusal = tuple[str, str]


def _int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _check_multi_prompt(value: Any) -> tuple[Optional[list[dict[str, str]]], int, Optional[Refusal]]:
    if not isinstance(value, list) or not value:
        return None, 0, ("model_options.multi_prompt must be a non-empty list of shots ({prompt, duration}).", "invalid_model_option")
    if len(value) > MAX_SHOTS:
        return None, 0, (f"model_options.multi_prompt takes at most {MAX_SHOTS} shots; got {len(value)}.", "invalid_model_option")
    shots, total = [], 0
    for i, shot in enumerate(value):
        where = f"model_options.multi_prompt[{i}]"
        if not isinstance(shot, dict) or set(shot) - {"prompt", "duration"}:
            return None, 0, (f"{where} must be an object with only prompt and duration.", "invalid_model_option")
        text = shot.get("prompt")
        if not isinstance(text, str) or not text.strip():
            return None, 0, (f"{where}.prompt must be a non-empty string.", "invalid_model_option")
        if len(text.strip()) > SHOT_PROMPT_MAX:
            return None, 0, (f"{where}.prompt is {len(text.strip())} characters; each shot takes at most {SHOT_PROMPT_MAX}.", "invalid_model_option")
        seconds = DEFAULT_SHOT_SECONDS if shot.get("duration") is None else _int(shot.get("duration"))
        if seconds is None and isinstance(shot.get("duration"), str) and shot["duration"].strip().isdigit():
            seconds = int(shot["duration"].strip())
        if seconds is None or not SHOT_SECONDS[0] <= seconds <= SHOT_SECONDS[1]:
            return None, 0, (f"{where}.duration must be a whole number of seconds from {SHOT_SECONDS[0]} to {SHOT_SECONDS[1]}.", "invalid_model_option")
        shots.append({"prompt": text.strip(), "duration": str(seconds)})
        total += seconds
    if not TOTAL_SECONDS[0] <= total <= TOTAL_SECONDS[1]:
        return None, 0, (f"model_options.multi_prompt shots add up to {total} s; the clip must be {TOTAL_SECONDS[0]}-{TOTAL_SECONDS[1]} s.", "invalid_model_option")
    return shots, total, None


def _check_elements(value: Any, *, images: int, videos: int, managed: bool) -> tuple[list[dict[str, Any]], Optional[Refusal]]:
    if not isinstance(value, list) or not value:
        return [], ("model_options.elements must be a non-empty list of elements.", "invalid_model_option")
    used_images: set[int] = set()
    used_videos: set[int] = set()
    out = []
    for i, element in enumerate(value):
        where = f"model_options.elements[{i}]"
        if not isinstance(element, dict) or not element or set(element) - _ELEMENT_KEYS:
            return [], (f"{where} must be an object with frontal_image + reference_images, or video (plus optional voice_id).", "invalid_model_option")
        voice = element.get("voice_id")
        if voice is not None:
            if managed:
                return [], (f"{where}.voice_id is not available on the Nous managed route (a Kling voice belongs to the fal "
                            "account that created it). Leave it out, or set FAL_KEY and select FAL in `hermes tools`.", "model_option_unsupported")
            if not isinstance(voice, str) or not voice.strip() or len(voice.strip()) > VOICE_ID_MAX:
                return [], (f"{where}.voice_id must be a non-empty string of at most {VOICE_ID_MAX} characters.", "invalid_model_option")
        has_video = "video" in element
        has_images = "frontal_image" in element or "reference_images" in element
        if has_video == has_images:
            return [], (f"{where} must be EITHER an image set (frontal_image + reference_images) OR one video, not "
                        f"{'both' if has_video else 'neither'}.", "invalid_model_option")
        checked: dict[str, Any] = {"voice_id": voice.strip()} if voice is not None else {}
        if has_video:
            index = _int(element["video"])
            if index is None or not 0 <= index < videos:
                return [], (f"{where}.video must be an index into reference_video_urls (0-{videos - 1})." if videos else
                            f"{where}.video names a reference video, but reference_video_urls is empty; add the clip there.", "invalid_model_option")
            if index in used_videos:
                return [], (f"{where}.video reuses reference_video_urls[{index}]; each file belongs to one element.", "invalid_model_option")
            used_videos.add(index)
            checked["video"] = index
        else:
            frontal, angles = _int(element.get("frontal_image")), element.get("reference_images")
            if "frontal_image" not in element or not isinstance(angles, list) or not 1 <= len(angles) <= MAX_ELEMENT_ANGLES:
                return [], (f"{where} needs frontal_image and 1-{MAX_ELEMENT_ANGLES} reference_images (indices into reference_image_urls).", "invalid_model_option")
            indices = [frontal, *(_int(a) for a in angles)]
            for index in indices:
                if index is None or not 0 <= index < images:
                    return [], (f"{where} names a reference image that does not exist; use indices 0-{images - 1} of reference_image_urls." if images else
                                f"{where} names reference images, but reference_image_urls is empty; add the files there.", "invalid_model_option")
                if index in used_images:
                    return [], (f"{where} reuses reference_image_urls[{index}]; list each file once and use it in one place.", "invalid_model_option")
                used_images.add(index)
            checked["frontal_image"], checked["reference_images"] = frontal, indices[1:]
        out.append(checked)
    if len(used_videos) != videos:
        return [], ("Every reference_video_urls clip must be used by a video element.", "invalid_model_option")
    if len(used_videos) > 1:
        return [], ("model_options.elements takes at most one video element per job.", "invalid_model_option")
    return out, None


def plan(family_id: str, options: Optional[dict[str, Any]], *, prompt: str, image_url: Optional[str], end_image_url: Optional[str],
         camera_motion: Optional[str], refs: dict[str, list[str]], duration: Optional[int], managed: bool,
         base_modality: str) -> tuple[Optional[Plan], Optional[Refusal]]:
    """Validate the Kling options against the family, the endpoint they will run on and every other input, before any
    file is read. ``refs`` are the checked reference lists (``{"image": [...], "video": [...]}``); ``base_modality`` is the
    one the provider would pick without options. Returns ``(None, None)`` when no Kling option is given."""
    given = {k: v for k, v in (options or {}).items() if v is not None}
    unknown = sorted(set(given) - set(OPTION_KEYS))
    if unknown:
        return None, (f"model_options {', '.join(unknown)} are not Kling options handled here.", "invalid_model_option")
    if not given:
        return None, None
    takes = supported(family_id)
    if family_id not in SUPPORT or set(given) - takes:
        missing = sorted(set(given) - takes)
        able = sorted(fid for fid in SUPPORT if set(missing) <= supported(fid))
        return None, (f"FAL family {family_id} does not take model_options {', '.join(missing)}. Families that do: "
                      f"{', '.join(able) or 'none'} (set via `hermes tools` → Video Generation).", "model_option_unsupported")
    images, videos = list(refs.get("image") or []), list(refs.get("video") or [])
    if refs.get("audio"):
        return None, ("reference_audio_urls cannot be combined with Kling model_options.", "conflicting_inputs")
    modality = base_modality
    if "elements" in given:
        if "elements" in supported(family_id, "reference"):
            modality = "reference"
            combined = [n for n, v in (("image_url", image_url), ("end_image_url", end_image_url), ("camera_motion", camera_motion)) if v]
            if combined:
                return None, (f"{', '.join(combined)} cannot be combined with elements on {family_id}: its elements run on "
                              "reference-to-video. Drop them, or put the scene image in reference_image_urls.", "conflicting_inputs")
        elif "elements" in supported(family_id, "image"):
            if not image_url:
                return None, (f"elements on {family_id} need image_url (the start frame): its elements run on image-to-video.", "elements_without_start")
            modality = "image"
    if modality == "reference" and not supported(family_id, "reference"):
        kinds = ", ".join(references.TOOL_KEYS[k] for k in ("image", "video") if refs.get(k))
        if "elements" in supported(family_id):
            return None, (f"FAL family {family_id} takes {kinds} only as element media (model_options.elements, image-to-video "
                          "with image_url). Add elements that use them, or leave them out.", "reference_unsupported")
        return None, (f"FAL family {family_id} does not take {kinds}. Leave them out.", "reference_unsupported")
    if not supported(family_id, modality) >= set(given):
        missing = sorted(set(given) - supported(family_id, modality))
        return None, (f"model_options {', '.join(missing)} are not taken by {family_id}'s {modality}-to-video endpoint; they work on "
                      f"{' / '.join(_where(family_id, m) for m in missing)}.", "model_option_unsupported")
    result = Plan(family_id, modality)
    if problem := _storyboard(result, given, prompt, end_image_url, duration):
        return None, problem
    if "elements" in given:
        elements, error = _check_elements(given["elements"], images=len(images), videos=len(videos), managed=managed)
        if error:
            return None, error
        used = {i for e in elements for i in ([e["frontal_image"], *e["reference_images"]] if "frontal_image" in e else ())}
        loose = [img for i, img in enumerate(images) if i not in used]
        if loose and modality != "reference":
            return None, (f"reference_image_urls has {len(loose)} file(s) no element uses; {family_id}'s image-to-video takes "
                          "reference images only inside elements. Drop them or add them to an element.", "conflicting_inputs")
        has_video = any("video" in e for e in elements)
        cap = MAX_ELEMENTS_TOTAL_WITH_VIDEO if has_video else MAX_ELEMENTS_TOTAL
        if len(elements) + len(loose) > cap:
            return None, (f"{family_id} takes at most {cap} elements + reference images in all{' with a video element' if has_video else ''}; "
                          f"got {len(elements) + len(loose)}.", "too_many_references")
        if modality == "reference" and loose and len(loose) > references.limits(family_id, managed=managed).get("image", 0):
            return None, (f"{family_id} takes at most {references.limits(family_id, managed=managed).get('image', 0)} loose reference images.", "too_many_references")
        result.elements, result.loose_images = elements, loose
    return result, None


def _storyboard(result: Plan, given: dict[str, Any], prompt: str, end_image_url: Optional[str], duration: Optional[int]) -> Optional[Refusal]:
    shot_type = given.get("shot_type")
    if shot_type is not None and shot_type not in SHOT_TYPES:
        return (f"model_options.shot_type must be one of {', '.join(SHOT_TYPES)}.", "invalid_model_option")
    if "multi_prompt" in given:
        shots, total, error = _check_multi_prompt(given["multi_prompt"])
        if error:
            return error
        if prompt:
            return ("prompt and model_options.multi_prompt are mutually exclusive: put the scene in the shots and "
                          "pass prompt as an empty string.", "conflicting_inputs")
        if end_image_url:
            return ("end_image_url cannot be combined with model_options.multi_prompt (a storyboard ends on its last shot).", "conflicting_inputs")
        if shot_type == "intelligent":
            return ("shot_type 'intelligent' plans shots from a single prompt; use 'customize' (or omit it) with multi_prompt.", "conflicting_inputs")
        if duration is not None and duration != total:
            return (f"duration {duration} does not match the storyboard: its shots add up to {total} s. Omit duration "
                          "or set it to the sum.", "conflicting_inputs")
        result.options["multi_prompt"] = shots
        if "shot_type" in supported(result.family_id, result.modality):
            result.options["shot_type"] = "customize"
        result.duration = total
    elif shot_type is not None:
        result.options["shot_type"] = shot_type
    return None


def _image_problem(data: bytes) -> Optional[str]:
    if len(data) > IMAGE_MAX_BYTES:
        return f"is {len(data)} bytes, over the 50 MB element image limit"
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
    except (ImportError, OSError, ValueError, SyntaxError):
        return None  # let fal judge an exotic format after the content check
    if min(width, height) < IMAGE_MIN_SIDE:
        return f"is {width}x{height}; element images need at least {IMAGE_MIN_SIDE} px on each side"
    if not IMAGE_ASPECT[0] <= width / height <= IMAGE_ASPECT[1]:
        return f"is {width}x{height}; element images need an aspect ratio between {IMAGE_ASPECT[0]} and {IMAGE_ASPECT[1]}"
    return None


def prepare(job: Plan, *, refs: dict[str, list[str]], image_url: Optional[str], end_image_url: Optional[str] = None,
            managed: bool, task_id: Optional[str] = None) -> tuple[Optional[str], Optional[str], dict[str, Any], list[str]]:
    """Read, check and publish EVERY medium of the job as one batch (start/end frames, element media, loose reference
    images), then return ``(image_url, end_image_url, option_fields, loose_image_urls)``. The element limits (50 MB / 300 px / 0.4-2.5 aspect per
    image, 200 MB per video) are checked on the staged bytes before the first upload. Raises ``ValueError`` (model-safe)."""
    images, videos = list(refs.get("image") or []), list(refs.get("video") or [])
    frames = [v for v in (image_url, end_image_url) if v]
    items: list[tuple[str, str]] = [(v, "image") for v in frames] + [(v, "image") for v in images] + [(v, "video") for v in videos]
    first_ref = len(frames)
    labels = {first_ref + i: f"reference_image_urls[{i}]" for i in range(len(images))}
    labels.update({first_ref + len(images) + i: f"reference_video_urls[{i}]" for i in range(len(videos))})
    element_slots = {first_ref + i for e in job.elements if "frontal_image" in e for i in [e["frontal_image"], *e["reference_images"]]}
    element_slots |= {first_ref + len(images) + e["video"] for e in job.elements if "video" in e}

    def check(staged: list[Any]) -> None:
        for item in staged:
            if item.index not in element_slots:
                continue
            if item.kind == "video":
                if item.size > VIDEO_MAX_BYTES:
                    raise ValueError(f"{labels[item.index]} is {item.size} bytes, over the 200 MB element video limit; trim it.")
            elif (problem := _image_problem(item.read())):
                raise ValueError(f"{labels[item.index]} {problem}.")

    urls = prepare_media_batch(items, managed=managed, task_id=task_id, check=check, exact_images=element_slots) if items else []
    start = urls[0] if image_url else None
    end = urls[first_ref - 1] if end_image_url else None
    image_urls, video_urls = urls[first_ref:first_ref + len(images)], urls[first_ref + len(images):]
    fields: dict[str, Any] = dict(job.options)
    if job.elements:
        fields["elements"] = [
            {**({"video_url": video_urls[e["video"]]} if "video" in e else
                {"frontal_image_url": image_urls[e["frontal_image"]], "reference_image_urls": [image_urls[i] for i in e["reference_images"]]}),
             **({"voice_id": e["voice_id"]} if e.get("voice_id") else {})}
            for e in job.elements]
    used = {i for e in job.elements for i in ([e["frontal_image"], *e["reference_images"]] if "frontal_image" in e else ())}
    loose = [u for i, u in enumerate(image_urls) if i not in used]
    return start, end, fields, loose