"""Video Generation Provider ABC.

Providers register via ``PluginContext.register_video_gen_provider()`` and live
in ``<repo>/plugins/video_gen/<name>/`` (built-in) or
``~/.hermes/plugins/video_gen/<name>/``; mirrors ``agent/image_gen_provider.py``.
One tool covers text-to-video and image-to-video: ``image_url`` present routes to
the provider's image-to-video endpoint. Source media (``video_url`` edit,
``audio_url`` avatar) are opt-in per model via ``capabilities()["video_input"]`` /
``["audio_input"]`` specs; the tool refuses them (and params outside the spec) otherwise.

Response shape (:func:`success_response` / :func:`error_response`): ``success``,
``video`` (URL or absolute path), ``model``, ``prompt``, ``modality``
("text" | "image"), ``aspect_ratio``, ``duration`` (seconds, 0 if n/a),
``provider``; plus ``error`` / ``error_type`` only when ``success`` is False.
"""

from __future__ import annotations

import abc
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent import provider_media
from agent.provider_base import CatalogProviderBase
from agent.secret_scope import get_secret_str
from hermes_platform.resolver import locate_command
from tools.context import is_interrupted
from utils.booleans import parse_bool_token

logger = logging.getLogger(__name__)


# Advertised as an enum hint in the tool schema; providers may accept a narrower
# or wider set and are responsible for clamping.
COMMON_ASPECT_RATIOS: tuple[str, ...] = (
    "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"
)
DEFAULT_ASPECT_RATIO = "16:9"

COMMON_RESOLUTIONS: tuple[str, ...] = ("480p", "540p", "720p", "768p", "1080p")
DEFAULT_RESOLUTION = "720p"


class VideoGenProvider(CatalogProviderBase):
    """Abstract base class for a video generation backend: implement :attr:`name`
    and :meth:`generate`. ``list_models`` entries are **model families** and may
    add ``speed`` / ``strengths`` / ``price`` / advisory ``modalities``."""

    def capabilities(self) -> dict[str, Any]:
        """Supported features (keys below, all optional) used for soft validation,
        capability-gated params in the dynamic ``video_generate`` schema, and the
        picker. Default fails closed: text-only, no optional features. Optional
        ``description_notes`` (list of str) are appended to the ``video_generate``
        description as ``- <note>`` lines, for backend-specific usage the model needs.
        Optional ``supports_end_image`` (bool) and ``camera_motions`` (list of str, the
        accepted values) advertise the ``end_image_url`` / ``camera_motion`` kwargs; a
        provider may repeat them per model in ``list_models`` entries. Optional
        ``accepts_local_image_paths`` (bool): ``generate`` takes local file paths for its
        image inputs itself, so ``video_generate`` hands them over un-inlined. Reference
        counts ``max_reference_images`` / ``max_reference_videos`` / ``max_reference_audios``
        (0 = not taken) advertise the ``reference_*_urls`` lists for the selected model and
        route, and ``min_reference_images`` a required minimum; ``video_generate`` refuses
        lists the provider does not advertise instead of dropping them. Reference videos and
        audio reach ``generate`` as given (URL, ``data:`` URL or local path): a provider
        advertising them resolves local files itself. Optional ``model_options`` (name -> JSON
        schema) advertises model-specific options the tool nests under its ``model_options``
        object and passes to ``generate`` as a dict; ``model_options_media`` (reference list ->
        count) widens a reference list's bound when ``model_options.elements`` is given (element
        media are named by index into the flat reference lists, so they stay on the guarded path).
        Optional ``aspect_ratio_follows_input`` (bool): an omitted ``aspect_ratio`` reaches ``generate``
        as omitted instead of 16:9, because the start image or the model itself decides the framing.
        Optional ``strict_duration`` (bool): ``video_generate`` refuses a duration :func:`whole_number`
        cannot read exactly, or one outside ``min_duration``-``max_duration`` (both required with it),
        instead of rounding, clamping or dropping it. Optional ``strict_controls`` (bool):
        likewise for any other setting (``audio``, ``upscale``, ``seed``, ``aspect_ratio``, ``resolution``,
        ``negative_prompt``). Under any of the three, a blank value is refused: only an absent one is
        omitted. A blank ``negative_prompt`` asks for nothing and passes."""
        return {
            "modalities": ["text"], "aspect_ratios": list(COMMON_ASPECT_RATIOS),
            "resolutions": list(COMMON_RESOLUTIONS), "max_duration": 10, "min_duration": 1,
            "supports_audio": False, "supports_negative_prompt": False, "supports_seed": False,
            "supports_upscale": False, "max_reference_images": 0,
        }

    @abc.abstractmethod
    def generate(
        self, prompt: str, *, model: Optional[str] = None, image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None, duration: Optional[int] = None,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO, resolution: str = DEFAULT_RESOLUTION,
        negative_prompt: Optional[str] = None, audio: Optional[bool] = None,
        seed: Optional[int] = None, **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate a video from a prompt, or animate ``image_url`` when given; return
        :func:`success_response` / :func:`error_response`. Unknown ``kwargs`` MUST be
        ignored. Known optional kwargs: ``upscale`` (bool), a post-generation high-res
        pass (providers that honor it report ``upscaled: True`` in ``extra``);
        ``end_image_url`` (str), the last frame of an image-to-video job; ``camera_motion``
        (str), one of the model's ``camera_motions``; ``reference_video_urls`` /
        ``reference_audio_urls`` (list of str), reference-to-video inputs beside
        ``reference_image_urls``; ``model_options`` (dict), the advertised model-specific options. A provider that cannot honour an
        end frame or camera move it was given returns an error rather than dropping it."""


# ─── Source media (clip edit / talking avatar): one validator for the tool and every provider ───
MEDIA_INPUTS = (("video_url", "video_input", "video"), ("audio_url", "audio_input", "audio"))
# Optional args checked against a spec's ``params``; nothing outside them may ride with a media input.
MEDIA_TUNABLES = ("duration", "aspect_ratio", "resolution", "negative_prompt", "audio", "seed", "upscale")
# Generation inputs excluded from source operations unless explicitly supported.
MEDIA_EXCLUSIVE = ("reference_image_urls", "reference_video_urls", "reference_audio_urls", "end_image_url", "camera_motion")
SEED_RANGE = (0, 2**32 - 1)


def render_interrupted() -> bool:
    """Check for a stopped turn before submitting another paid job."""
    return is_interrupted()


def video_command(tool: str) -> tuple[str, ...]:
    """Resolve the local video toolchain using the host's executable lookup rules."""
    if tool not in ("ffmpeg", "ffprobe"):
        raise ValueError("Expected ffmpeg or ffprobe")
    command = locate_command(tool).command
    if not command:
        raise RuntimeError(f"{tool} is not installed; editing a clip needs it")
    return tuple(command)


def whole_number(name: str, value: Any) -> Optional[int]:
    """A raw setting read without loss: ``None`` means omitted; an int, an integral float or an integer string is
    its value. Anything else (30.9, "4.5", a blank string, a bool, text) raises ``ValueError`` (model-safe)."""
    if value is None:
        return None
    if (type(value) is int or (isinstance(value, float) and value.is_integer())
            or (isinstance(value, str) and re.fullmatch(r"\s*[+-]?[0-9]{1,18}\s*", value))):
        return int(value)
    raise ValueError(f"{name} must be a whole number, not {value!r}. Omit it for the model's default.")


def _given(value: Any) -> bool:
    """Passed at all: None is absent, so a blank string or empty list still counts and gets judged."""
    return value is not None


def _nonblank(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    return isinstance(value, (list, tuple)) and any(isinstance(v, str) and v.strip() for v in value)


def _bounded_int(name: str, value: Any, lo: Optional[int], hi: Optional[int]) -> tuple[Optional[int], Optional[str]]:
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).strip().lstrip("-").isdigit():
        return None, f"{name} must be a whole number"
    number = int(str(value).strip())
    if (lo is not None and number < lo) or (hi is not None and number > hi):
        return None, f"{name} must be between {lo} and {hi}, not {number}"
    return number, None


def check_media_request(caps: dict[str, Any], args: dict[str, Any]) -> tuple[dict[str, Any], Optional[str]]:
    """Validate a call's ``video_url`` / ``audio_url`` / ``source_request_id`` and every other input against the
    model's ``video_input`` / ``audio_input`` spec (the ``capabilities()`` view), before anything is read or uploaded.

    ``args`` holds the raw values as passed (None = not passed). Returns ``(normalized, error)``: ``normalized``
    is empty for a call with no source media, else the media URL, ``source_request_id`` and the checked
    ``resolution`` / ``duration`` / ``seed``. Shared by ``video_generate`` and providers so both refuse alike.
    """
    present = [(arg, cap, kind) for arg, cap, kind in MEDIA_INPUTS if _given(args.get(arg))]
    for arg, _cap, kind in present:
        if not (isinstance(args[arg], str) and args[arg].strip()):
            return {}, f"{arg} must be a non-empty string: an HTTPS URL or a local {kind} file path"
    source_request_id = args.get("source_request_id")
    if _given(source_request_id) and not (isinstance(source_request_id, str) and source_request_id.strip()):
        return {}, "source_request_id must be the non-empty `request_id` of an earlier result"
    if not present:
        return {}, ("source_request_id only applies together with video_url" if _given(source_request_id) else None)
    if len(present) > 1:
        return {}, "pass either video_url (edit a clip) or audio_url (talking avatar), not both"
    arg, cap, kind = present[0]
    spec = caps.get(cap)
    if not isinstance(spec, dict):
        return {}, f"the configured video model cannot take {arg}; the user can pick one that does via `hermes tools` → Video Generation"
    if _given(source_request_id) and kind != "video":
        return {}, "source_request_id only applies together with video_url"
    if args.get("model_options") and not spec.get("accepts_model_options"):
        return {}, f"model_options cannot be combined with {arg}"
    takes_refs = set(spec.get("reference_keys") or ())  # a clip operation may take reference lists beside the clip
    mixed = [key for key in MEDIA_EXCLUSIVE if key not in takes_refs and _nonblank(args.get(key))] + (
        ["image_url"] if kind == "video" and _nonblank(args.get("image_url")) else [])
    if mixed:
        return {}, f"{', '.join(mixed)} cannot be combined with {arg}"
    if spec.get("requires_image") and not _nonblank(args.get("image_url")):
        return {}, f"image_url (the face to animate) is required with {arg}"
    allowed = set(spec.get("params") or ())
    refused = [k for k in MEDIA_TUNABLES if k not in allowed and _given(args.get(k)) and args.get(k) != ""
               and not (k in ("audio", "upscale") and args.get(k) is False)]  # an explicit "off" asks for nothing
    if refused:
        return {}, f"{', '.join(refused)} not supported with {arg} on this model (supported: {', '.join(sorted(allowed)) or 'prompt only'})"
    out: dict[str, Any] = {arg: args[arg].strip(), **({"source_request_id": source_request_id.strip()} if source_request_id else {})}
    return _media_parameters(arg, args, spec, allowed, out)


def media_audio(value: Any) -> Optional[bool]:
    if isinstance(value, str):
        return parse_bool_token(value)
    return value if isinstance(value, bool) else None


def _media_parameters(arg, args, spec, allowed, out):
    resolution = args.get("resolution")
    if _given(resolution):
        choices = list(spec.get("resolutions") or ())
        if not (isinstance(resolution, str) and resolution.strip() in choices):
            return {}, f"resolution must be one of {', '.join(choices)} with {arg}, not {resolution!r}"
        out["resolution"] = resolution.strip()
    aspect = args.get("aspect_ratio")
    if _given(aspect) and aspect != "":
        choices = list(spec.get("aspect_ratios") or ())
        if not (isinstance(aspect, str) and aspect.strip() in choices):
            return {}, f"aspect_ratio must be one of {', '.join(choices)} with {arg}, not {aspect!r}"
        out["aspect_ratio"] = aspect.strip()
    if "negative_prompt" in allowed and isinstance(args.get("negative_prompt"), str) and args["negative_prompt"].strip():
        out["negative_prompt"] = args["negative_prompt"].strip()
    if "audio" in allowed and args.get("audio") is not None:
        out["audio"] = media_audio(args["audio"])
        if out["audio"] is None:
            return {}, f"audio must be true or false with {arg}"
    for name, lo, hi in (("duration", spec.get("min_duration"), spec.get("max_duration")), ("seed", *SEED_RANGE)):
        if _given(args.get(name)) and name in allowed:
            out[name], error = _bounded_int(name, args[name], lo, hi)
            if error:
                return {}, f"{error} with {arg}"
    return out, None


_GENERATED_VIDEO_KIND = f"{provider_media.GENERATED_SUBDIR}/videos"
_MAX_VIDEO_BYTES = 200 * 1024 * 1024  # same as ``save_url_video``


def save_b64_video(b64_data: str,*, prefix: str="video", extension: str="mp4") -> Path:
    """Decode base64 video data into ``$HERMES_HOME/cache/generated/videos/``; return the path.
    Raises ``ValueError`` when the data is empty or decodes to more than 200 MB."""
    return provider_media.save_b64(_GENERATED_VIDEO_KIND, b64_data, prefix=prefix, extension=extension,
                                   max_bytes=_MAX_VIDEO_BYTES, label="Video")


def save_bytes_video(raw: bytes,*, prefix: str="video", extension: str="mp4") -> Path:
    """Write raw video bytes (e.g. an HTTP download body) to the cache; same limits as :func:`save_b64_video`."""
    return provider_media.save_bytes(_GENERATED_VIDEO_KIND, raw, prefix=prefix, extension=extension,
                                     max_bytes=_MAX_VIDEO_BYTES, label="Video")


_URL_VIDEO_CONTENT_TYPES = {
    "video/mp4": "mp4", "video/webm": "webm", "video/quicktime": "mov", "video/x-matroska": "mkv"
}


def save_url_video(
    url: str,
    *,
    prefix: str = "video",
    timeout: float = 180.0,
    max_bytes: int = 200 * 1024 * 1024,
    headers: Optional[dict[str, str]] = None,
    require_video_content_type: bool = False,
    trusted_origin: bool = False,
) -> Path:
    """Download an (often ephemeral) video URL into ``$HERMES_HOME/cache/generated/videos/``;
    raises on network / HTTP / oversize / empty errors so callers can fall back to the URL.
    ``trusted_origin`` is only for URLs built from the operator's configured provider
    ``base_url`` (see ``provider_media.save_url``)."""
    return provider_media.save_url(
        _GENERATED_VIDEO_KIND, url, prefix=prefix, timeout=timeout, max_bytes=max_bytes,
        chunk_size=256 * 1024, content_types=_URL_VIDEO_CONTENT_TYPES,
        url_extensions=("mp4", "webm", "mov", "mkv"), default_extension="mp4",
        label="Video", empty_error="Video at {url} was empty (0 bytes).",
        headers=headers, require_known_content_type=require_video_content_type,
        trusted_origin=trusted_origin,
    )


def prepare_media_batch(items: list[tuple[str, str]], *, managed: bool, task_id: Optional[str] = None,
                        check: Optional[Callable[[list[Any]], None]] = None, exact_images: Optional[set[int]] = None) -> list[str]:
    """Media inputs of one job, any mix of kinds (``[(value, "image" | "video" | "audio"), ...]``), as URLs FAL can
    fetch, in input order. Local paths and ``data:`` URLs go through Hermes' guarded resolver, are staged, and are
    published (managed CDN or direct fal storage) only after EVERY item validates; ``http(s)`` URLs pass through.

    ``check(staged)``, when given, sees every staged local item (``.index``, ``.kind``, ``.mime``, ``.read()``) after
    validation and before anything is published, and may raise ``ValueError`` to refuse the batch. Errors are
    ``ValueError`` with a model-safe message.
    """
    from tools.fal_media_inputs import deliver_staged_media, stage_media_batch
    with stage_media_batch(items, task_id=task_id) as batch:
        if check is not None:
            check(sorted(batch.staged.values(), key=lambda item: item.index))
        return deliver_staged_media(batch, managed=managed, exact_images=exact_images)


class MediaArgumentError(ValueError):
    """A caller-supplied media argument is malformed; refused rather than coerced away (message is model-safe)."""


def checked_media_list(name: str, value: Any) -> Optional[list[str]]:
    """A ``reference_*_urls`` argument, validated BEFORE any normalization: ``None`` / ``[]`` mean omitted; a string is
    one item; otherwise every item must be a non-blank string. Anything else raises :class:`MediaArgumentError`, so a
    blank or malformed entry never silently turns a reference job into a billed text-to-video job."""
    if value is None:
        return None
    items = [value] if isinstance(value, str) else value if isinstance(value, (list, tuple)) else None
    if items is None:
        raise MediaArgumentError(f"{name} must be a list of URL or file-path strings, not {type(value).__name__}.")
    bad = [i for i, item in enumerate(items) if not (isinstance(item, str) and item.strip())]
    if bad:
        raise MediaArgumentError(f"{name}[{bad[0]}] is empty or not a string; pass a URL or file path for every entry, or omit {name}.")
    return [item.strip() for item in items] or None


def checked_media_str(name: str, value: Any) -> Optional[str]:
    """An ``image_url`` / ``end_image_url`` / ``camera_motion`` argument: ``None`` means omitted; otherwise a non-blank string, else
    :class:`MediaArgumentError` (a blank value is refused, not read as \"not given\")."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise MediaArgumentError(f"{name} must be a non-empty string; omit it instead of passing an empty value.")
    return value.strip()


def success_response(
    *, video: str, model: str, prompt: str, modality: str = "text", aspect_ratio: str = "",
    duration: int = 0, provider: str, extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Uniform success dict; ``extra`` keys are added without overriding standard ones."""
    payload: dict[str, Any] = {
        "success": True, "video": video, "model": model, "prompt": prompt, "modality": modality,
        "aspect_ratio": aspect_ratio, "duration": int(duration) if duration else 0, "provider": provider,
    }
    for k, v in (extra or {}).items():
        payload.setdefault(k, v)
    return payload


def error_response(
    *, error: str, error_type: str = "provider_error", provider: str = "", model: str = "",
    prompt: str = "", aspect_ratio: str = "",
) -> dict[str, Any]:
    """Build a uniform error response dict."""
    return {
        "success": False, "video": None, "error": error, "error_type": error_type, "model": model,
        "prompt": prompt, "aspect_ratio": aspect_ratio, "provider": provider,
    }


class OpenAICompatibleVideoGenProvider(VideoGenProvider):
    """Generic text/image-to-video over the OpenAI ``client.videos`` API.

    DeepInfra, OpenAI/Sora, and OpenRouter share the ``POST /videos`` async-job
    shape (``create`` → poll → ``download_content``); a concrete backend sets
    ``name``, ``_env_key``, ``_default_base_url`` and ``list_models()`` (entries
    with an ``id`` key; ``default_model()`` uses ``[0]``). Provider-specific
    fields (``image_url``/``negative_prompt``/``seed``) ride in ``extra_body``.
    """

    _env_key: str = "OPENAI_API_KEY"
    _default_base_url: str = "https://api.openai.com/v1"

    # The SDK's ``create_and_poll`` polls ~1/s forever on a non-terminal status,
    # pinning the tool-executor thread on a stuck job; we poll coarsely with a
    # hard wall-clock deadline instead.
    _poll_interval_s: float = 5.0
    _poll_deadline_s: float = 900.0

    def _api_key(self) -> str:
        # Through the profile secret scope: under multiplexing os.environ holds another profile's key.
        return get_secret_str(self._env_key).strip()

    def is_available(self) -> bool:
        return bool(self._api_key())

    def _create_and_poll(self, client: Any, call_kwargs: dict[str, Any]) -> Any:
        """Create the job and poll to a terminal status (any); raise
        :class:`TimeoutError` when ``_poll_deadline_s`` passes first."""
        video = client.videos.create(**call_kwargs)
        terminal = {"completed", "succeeded", "failed", "error", "cancelled", "canceled"}
        deadline = time.monotonic() + self._poll_deadline_s
        while getattr(video, "status", None) not in terminal:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"video job {getattr(video, 'id', '?')} did not reach a terminal "
                    f"status within {int(self._poll_deadline_s)}s "
                    f"(last status={getattr(video, 'status', None)!r})"
                )
            time.sleep(self._poll_interval_s)
            video = client.videos.retrieve(video.id)
        return video

    def _base_url(self) -> str:
        return get_secret_str(f"{self.name.upper()}_BASE_URL").strip() or self._default_base_url

    def generate(
        self, prompt: str, *, model: Optional[str] = None, image_url: Optional[str] = None,
        reference_image_urls: Optional[list[str]] = None, duration: Optional[int] = None,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO, resolution: str = DEFAULT_RESOLUTION,
        negative_prompt: Optional[str] = None, audio: Optional[bool] = None,
        seed: Optional[int] = None, **kwargs: Any,
    ) -> dict[str, Any]:
        if not prompt or not prompt.strip():
            return error_response(error="prompt is required", error_type="invalid_request", provider=self.name)
        if not self._api_key():
            return error_response(
                error=f"{self._env_key} is not set", error_type="missing_credentials", provider=self.name
            )
        try:
            import openai
        except ImportError:
            return error_response(
                error="openai Python package not installed. Run: hermes pm repair",
                error_type="missing_dependency", provider=self.name,
            )

        model_id = model or self.default_model()
        if not model_id:
            return error_response(
                error=f"no {self.name} video model available (live catalog empty?)",
                error_type="no_model", provider=self.name,
            )

        def fail(error: str, error_type: str) -> dict[str, Any]:
            return error_response(
                error=error, error_type=error_type, provider=self.name, model=model_id, prompt=prompt,
                aspect_ratio=aspect_ratio,
            )

        # Fields ``videos.create`` doesn't name natively ride in ``extra_body``.
        extra_body = {
            k: v
            for k, v in {
                "negative_prompt": negative_prompt, "aspect_ratio": aspect_ratio,
                "image_url": image_url,  # presence ⇒ image-to-video
                "seed": seed,
            }.items()
            if v is not None
        }
        call_kwargs: dict[str, Any] = {"model": model_id, "prompt": prompt}
        if duration:
            call_kwargs["seconds"] = str(duration)
        if resolution:
            call_kwargs["size"] = resolution
        if extra_body:
            call_kwargs["extra_body"] = extra_body

        # Env-only-proxy httpx client: a macOS system proxy (ExceptionsList invisible to httpx)
        # must not swallow a local/custom ``<NAME>_BASE_URL`` (#64888).
        from agent.process_bootstrap import build_keepalive_http_client

        client_kwargs: dict[str, Any] = {"api_key": self._api_key(), "base_url": self._base_url()}
        http_client = build_keepalive_http_client(client_kwargs["base_url"])
        if http_client is not None:
            client_kwargs["http_client"] = http_client
        client = openai.OpenAI(**client_kwargs)
        try:
            try:
                video = self._create_and_poll(client, call_kwargs)
            except Exception as exc:
                logger.debug("%s video generation failed", self.name, exc_info=True)
                return fail(f"{self.name} video generation failed: {exc}", "api_error")

            # DeepInfra reports "succeeded", OpenAI/Sora "completed" — accept both.
            status = getattr(video, "status", None)
            if status not in ("completed", "succeeded"):
                # ``video.error`` is a pydantic object — str() keeps the dict JSON-serializable.
                job_error = getattr(video, "error", None)
                return fail(str(job_error) if job_error else f"video job ended with status={status!r}", "job_failed")

            # Output is a delivery URL in ``data`` (DeepInfra/FAL) or only reachable
            # via the SDK download endpoint (OpenAI/Sora). Save locally either way —
            # DeepInfra's delivery URLs are short-lived.
            url = None
            for item in getattr(video, "data", None) or []:
                url = (item.get("url") if isinstance(item, dict) else getattr(item, "url", None)) or None
                if url:
                    break

            try:
                if url:
                    video_ref = str(save_url_video(url, prefix=self.name))
                else:
                    raw = client.videos.download_content(video.id).read()
                    video_ref = str(save_bytes_video(raw, prefix=self.name))
            except Exception as exc:
                if not url:
                    return fail(f"{self.name} video job succeeded but no output could be retrieved: {exc}", "empty_response")
                logger.debug("%s: saving video locally failed (%s); returning URL", self.name, exc)
                video_ref = url

            return success_response(
                video=video_ref, model=model_id, prompt=prompt,
                modality="image" if image_url else "text", aspect_ratio=aspect_ratio,
                duration=duration or 0, provider=self.name,
            )
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()