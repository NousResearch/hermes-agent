"""Image-part handling for ``AIAgent`` API messages.

Vision capability probes, non-vision text fallbacks (cached ``vision_analyze`` descriptions), tool-result
image stripping, and provider quirks (Anthropic dot preservation, Qwen portal message shaping).
"""
import logging
import asyncio
import base64
import copy
import contextlib
import contextvars
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, List, Optional

from agent.anthropic_endpoints import keeps_model_dots
from agent.lazy_forward import forward_static as _forward_static
from hermes_cli.config_backend import ConfigBackendUnavailable
from session_rules.turns import (
    _ALL_MEDIA_PART_TYPES,
    _AUDIO_PART_TYPES,
    _DOCUMENT_PART_TYPES,
    _IMAGE_PART_TYPES,
    _VIDEO_PART_TYPES,
    _is_multimodal_tool_result,
    _multimodal_text_summary,
)
from utils import base_url_host_matches, base_url_hostname

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")

_MEDIA_PART_TYPES = _ALL_MEDIA_PART_TYPES
_TEXT_PART_TYPES = {"text", "input_text"}
_VIDEO_OMITTED_NOTE = (
    "[Video attached earlier in this conversation — omitted because the active model does not support video input.]"
)
_AUDIO_OMITTED_NOTE = (
    "[Audio attached earlier in this conversation — omitted because the active model does not support audio input.]"
)
_DOCUMENT_OMITTED_NOTE = (
    "[Document attached earlier in this conversation — omitted because the active model does not support native document input.]"
)
_DATA_URL_SUFFIXES = {
    "image/png": ".png", "image/gif": ".gif", "image/webp": ".webp", "image/jpeg": ".jpg", "image/jpg": ".jpg"
}
_ROUTE_PROBE_ERRORS = (
    ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError, ConfigBackendUnavailable,
)
# Per-call cache bound by _prepare_messages_for_non_vision_model so helper probes reuse one
# load_config_readonly() snapshot and one _route_identity() tuple without breaking zero-arg overrides.
_ACTIVE_PREP_CTX: contextvars.ContextVar[Optional[tuple[dict[str, Any], tuple[str, str, str, str, str]]]] = (
    contextvars.ContextVar("_vision_prep_active_ctx", default=None)
)


def _is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES


def _is_video_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _VIDEO_PART_TYPES


def _scan_message_media_flags(api_messages: list) -> tuple[bool, bool, bool, bool, bool, bool, bool]:
    """Single-pass scan returning user/all and tool-only presence flags for images, video, audio, and docs."""
    has_images = has_videos = has_audio = has_docs = False
    has_tool_videos = has_tool_audio = has_tool_docs = False
    for m in api_messages:
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        is_tool = m.get("role") == "tool"
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype in _IMAGE_PART_TYPES:
                has_images = True
            elif ptype in _VIDEO_PART_TYPES:
                has_videos = True
                if is_tool:
                    has_tool_videos = True
            elif ptype in _AUDIO_PART_TYPES:
                has_audio = True
                if is_tool:
                    has_tool_audio = True
            elif ptype in _DOCUMENT_PART_TYPES:
                has_docs = True
                if is_tool:
                    has_tool_docs = True
    return has_images, has_videos, has_audio, has_docs, has_tool_videos, has_tool_audio, has_tool_docs


def _is_audio_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _AUDIO_PART_TYPES


def _is_document_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _DOCUMENT_PART_TYPES


def _is_media_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _MEDIA_PART_TYPES


def _salvage_text_parts(content: list, *, any_dict_text: bool) -> list[str]:
    """Stripped, non-empty text from string parts and text-typed dict parts (or any dict's
    ``text`` when ``any_dict_text``), in order."""
    texts: list[str] = []
    for part in content:
        if isinstance(part, str):
            text = part.strip()
        elif isinstance(part, dict) and (any_dict_text or part.get("type") in _TEXT_PART_TYPES):
            text = str(part.get("text", "") or "").strip()
        else:
            continue
        if text:
            texts.append(text)
    return texts


def _provider_model_key(agent: Any) -> tuple[str, str]:
    """``(provider.lower(), model)`` as recorded in ``_no_list_tool_content_models``.
    Module-level so ``MagicMock(spec=AIAgent)`` agents in tests don't swallow it."""
    return (
        (getattr(agent, "provider", "") or "").strip().lower(),
        (getattr(agent, "model", "") or "").strip(),
    )


def _reset_computer_use_dedup(agent: Any, tool_name: str = "computer_use") -> None:
    """The model did not get a screenshot: the next identical capture must deliver it again."""
    if tool_name != "computer_use":
        return
    with contextlib.suppress(Exception):
        from tools.computer_use.tool import reset_screenshot_dedup
        if agent.session_id:
            reset_screenshot_dedup(agent.session_id)


class VisionMessagePrepMixin:
    """Vision probes + image-part fallbacks for outgoing messages (see module docstring)."""

    provider: str = ""
    model: str = ""
    base_url: str = ""
    _base_url: str = ""
    requested_provider: Optional[str] = None
    api_mode: str = ""
    _media_digests: Optional[Any] = None
    _native_video_sent: bool = False
    _video_refused_by: Optional[set[tuple[str, str, str]]] = None

    _anthropic_image_fallback_cache: dict[str, str]

    # Per-agent route-scoped cache of shrunk inline image data URLs (populated on 413/400 recovery).
    _shrunk_image_cache: Optional[Any] = None

    def _route_identity(self) -> tuple[str, str, str, str, str]:
        """Normalized ``(provider, model, base_url, requested_provider, api_mode)`` from declared fields."""
        return (
            (self.provider or "").strip(),
            (self.model or "").strip(),
            (self.base_url or "").strip(),
            (self.requested_provider or "").strip(),
            (self.api_mode or "").strip(),
        )

    @staticmethod
    def _content_has_image_parts(content: Any) -> bool:
        return isinstance(content, list) and any(_is_image_part(part) for part in content)

    @staticmethod
    def _content_has_video_parts(content: Any) -> bool:
        return isinstance(content, list) and any(_is_video_part(part) for part in content)

    @staticmethod
    def _content_has_media_parts(content: Any) -> bool:
        return isinstance(content, list) and any(_is_media_part(part) for part in content)

    # 20 MB base64 ≈ 15 MB decoded — prevents OOM from an oversized data: URL in a shared gateway process.
    _MAX_DATA_URL_BASE64_BYTES = 20 * 1024 * 1024

    @staticmethod
    def _materialize_data_url_for_vision(image_url: str) -> tuple[str, Optional[Path]]:
        header, _, data = str(image_url or "").partition(",")
        if len(data) > VisionMessagePrepMixin._MAX_DATA_URL_BASE64_BYTES:
            logger.warning("data-URL payload too large (%d bytes), skipping", len(data))
            return "", None
        mime = header[len("data:"):].split(";", 1)[0].strip() if header.startswith("data:") else ""
        suffix = _DATA_URL_SUFFIXES.get(mime if mime.startswith("image/") else "image/jpeg", ".jpg")
        tmp = tempfile.NamedTemporaryFile(prefix="anthropic_image_", suffix=suffix, delete=False)
        try:
            with tmp:
                tmp.write(base64.b64decode(data))
        except Exception:
            # delete=False means a corrupt/unsupported data URL would otherwise
            # leak a zero-byte temp file on every failed materialization.
            try:
                os.unlink(tmp.name)
            except OSError:
                pass
            raise
        return tmp.name, Path(tmp.name)

    def _describe_image_for_anthropic_fallback(self, image_url: str, role: str) -> str:
        cache_key = hashlib.sha256(str(image_url or "").encode("utf-8")).hexdigest()
        cached = self._anthropic_image_fallback_cache.get(cache_key)
        if cached:
            return cached

        role_label = {"assistant": "assistant", "tool": "tool result"}.get(role, "user")
        analysis_prompt = (
            "Describe everything visible in this image in thorough detail. "
            "Include any text, code, UI, data, objects, people, layout, colors, "
            "and any other notable visual information."
        )

        vision_source = str(image_url or "")
        is_data_url = vision_source.startswith("data:")
        cleanup_path: Optional[Path] = None
        if is_data_url:
            try:
                vision_source, cleanup_path = self._materialize_data_url_for_vision(vision_source)
            except (OSError, ValueError):
                # Keep the note: describing the image later would change a message already sent and break
                # prompt caching. Even strerror can contain private paths.
                note = f"[The {role_label} attached an image. Image analysis failed locally: could not prepare the inline image.]"
                self._anthropic_image_fallback_cache[cache_key] = note
                return note
            if not vision_source:
                # Only the size guard returns an empty source. It counts base64; people see file size (3/4).
                limit_mib = VisionMessagePrepMixin._MAX_DATA_URL_BASE64_BYTES * 3 // 4 // 1024 ** 2
                note = (
                    f"[The {role_label} attached an image, but it is over the {limit_mib} MiB limit for describing "
                    "inline images, so it was not described. It was not rejected as corrupt; if its contents "
                    "matter, ask for a smaller copy.]"
                )
                self._anthropic_image_fallback_cache[cache_key] = note
                return note

        try:
            from tools.vision_tools import vision_analyze_tool

            result_json = asyncio.run(vision_analyze_tool(image_url=vision_source, user_prompt=analysis_prompt))
            result = json.loads(result_json) if isinstance(result_json, str) else {}
            description = (result.get("analysis") or "").strip()
        except Exception as e:
            description = f"Image analysis failed: {e}"
        finally:
            if cleanup_path and cleanup_path.exists():
                try:
                    cleanup_path.unlink()
                except OSError:
                    pass

        note = f"[The {role_label} attached an image. Here's what it contains:\n{description or 'Image analysis failed.'}]"
        if vision_source and not is_data_url:
            note += f"\n[If you need a closer look, use vision_analyze with image_url: {vision_source}]"

        self._anthropic_image_fallback_cache[cache_key] = note
        return note

    def _prep_cfg(self) -> Any:
        active = _ACTIVE_PREP_CTX.get()
        if active is not None:
            return active[0]
        from hermes_cli.config import load_config
        return load_config()

    def _prep_route(self) -> tuple[str, str, str, str, str]:
        active = _ACTIVE_PREP_CTX.get()
        if active is not None:
            return active[1]
        return self._route_identity()

    def _model_supports_vision(self) -> bool:
        """True if the active provider+model reports native vision (config override
        > models.dev; see ``image_routing._supports_vision_override``)."""
        try:
            from agent.image_routing import _lookup_supports_vision
            provider, model, _, requested_provider, _ = self._prep_route()
            return _lookup_supports_vision(provider, model, self._prep_cfg(), requested_provider=requested_provider) is True
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("vision capability probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_video(self) -> bool:
        """True if the active provider+model+transport accepts native video parts in user turns
        (model/route capability, independent of ``agent.video_input_mode: auxiliary`` so user/historical
        videos aren't stripped from video-capable models)."""
        try:
            from agent.native_media_routing import _coerce_video_mode, _lookup_supports_video, supports_video_in_user_turns
            provider, model, base_url, requested_provider, api_mode = self._prep_route()
            cfg = self._prep_cfg()
            if not supports_video_in_user_turns(provider, model, cfg, base_url=base_url, api_mode=api_mode):
                return False
            verdict = _lookup_supports_video(
                provider, model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
            )
            if verdict is not None:
                return verdict is True
            mode_cfg = _coerce_video_mode(((cfg or {}).get("agent") or {}).get("video_input_mode"))
            return mode_cfg == "native"
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("video capability probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_native_video_bytes(self) -> bool:
        """True when upstream ``agent.native_video.route_takes_video`` accepts inline ``data:video/...`` parts
        (e.g. OpenRouter, Nous Portal, Qwen, MiMo, Kimi, GLM on ``chat_completions``)."""
        try:
            from agent.native_video import route_takes_video
            return route_takes_video(self, self._prep_cfg())
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("native video bytes probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_video_in_tool_results(self) -> bool:
        """True if the active provider+model accepts native video inside tool-result messages."""
        if not self._model_supports_video():
            return False
        try:
            from agent.native_media_routing import supports_video_in_tool_results
            provider, model, base_url, _, api_mode = self._prep_route()
            return supports_video_in_tool_results(
                provider, model, self._prep_cfg(), base_url=base_url, api_mode=api_mode,
            )
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("tool-result video probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_audio(self) -> bool:
        """True if the active provider+model+transport accepts Hermes native audio parts in user turns."""
        try:
            from agent.native_media_routing import _coerce_audio_mode, _lookup_supports_audio, supports_audio_in_user_turns
            provider, model, base_url, requested_provider, api_mode = self._prep_route()
            cfg = self._prep_cfg()
            if supports_audio_in_user_turns(provider, model, cfg, base_url=base_url, api_mode=api_mode):
                verdict = _lookup_supports_audio(
                    provider, model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
                )
                if verdict is not None:
                    return verdict is True
                return _coerce_audio_mode(((cfg or {}).get("agent") or {}).get("audio_input_mode")) == "native"
            from agent.media_input import decide_media_input_mode
            return decide_media_input_mode(
                "audio", provider, model, cfg, requested_provider=requested_provider, api_mode=api_mode,
            ) == "native"
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("audio capability probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_raw_gemini_audio(self) -> bool:
        """True when the active route accepts raw Gemini-shaped ``{"type": "audio", "mime_type", "data"}`` parts."""
        try:
            from agent.native_media_routing import supports_audio_in_user_turns
            provider, model, base_url, _, api_mode = self._prep_route()
            return supports_audio_in_user_turns(
                provider, model, self._prep_cfg(), base_url=base_url, api_mode=api_mode,
            )
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("raw Gemini audio probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_document(self) -> bool:
        """True if the active provider+model+transport accepts Hermes native document (PDF) parts in user turns."""
        try:
            from agent.native_media_routing import (
                _coerce_pdf_mode,
                _lookup_supports_pdf,
                supports_pdf_in_user_turns,
            )
            provider, model, base_url, requested_provider, api_mode = self._prep_route()
            cfg = self._prep_cfg()
            if not supports_pdf_in_user_turns(provider, model, cfg, base_url=base_url, api_mode=api_mode):
                return False
            verdict = _lookup_supports_pdf(
                provider, model, cfg, requested_provider=requested_provider, allow_network=False,
                base_url=base_url, api_mode=api_mode,
            )
            if verdict is not None:
                return verdict is True
            return _coerce_pdf_mode(((cfg or {}).get("agent") or {}).get("pdf_input_mode")) == "native"
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("document capability probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_audio_in_tool_results(self) -> bool:
        """True if the active provider+model accepts native audio inside tool-result messages."""
        if not self._model_supports_audio():
            return False
        try:
            from agent.native_media_routing import supports_audio_in_tool_results
            provider, model, base_url, _, api_mode = self._prep_route()
            return supports_audio_in_tool_results(
                provider, model, self._prep_cfg(), base_url=base_url, api_mode=api_mode,
            )
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("tool-result audio probe failed, assuming unsupported: %s", exc)
            return False

    def _model_supports_document_in_tool_results(self) -> bool:
        """True if the active provider+model accepts native documents inside tool-result messages."""
        if not self._model_supports_document():
            return False
        try:
            from agent.native_media_routing import supports_pdf_in_tool_results
            provider, model, base_url, _, api_mode = self._prep_route()
            return supports_pdf_in_tool_results(
                provider, model, self._prep_cfg(), base_url=base_url, api_mode=api_mode,
            )
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("tool-result document probe failed, assuming unsupported: %s", exc)
            return False

    def _provider_supports_vision_tool_messages(self) -> bool:
        """True if the active provider accepts list-type tool content (some, e.g. Xiaomi MiMo, take
        multimodal user messages but 400 on list-type tool content; profile ``supports_vision_tool_messages``)."""
        try:
            from providers import routed_model_rejects_vision_tool_messages
            provider, model, _, _, _ = self._prep_route()
            return not routed_model_rejects_vision_tool_messages(provider, model)
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("vision tool-message support probe failed, assuming compatible: %s", exc)
        return True  # default: assume compatible

    def _preprocess_anthropic_content(self, content: Any, role: str) -> Any:
        if not self._content_has_image_parts(content):
            return content

        image_notes: list[str] = []
        for part in filter(_is_image_part, content):
            image_data = part.get("image_url", {})
            image_url = image_data.get("url", "") if isinstance(image_data, dict) else str(image_data or "")
            image_notes.append(
                self._describe_image_for_anthropic_fallback(image_url, role) if image_url
                else "[An image was attached but no image source was available.]"
            )
        # Text parts and unknown dict types both contribute their ``text``.
        prefix = "\n\n".join(note for note in image_notes if note).strip()
        suffix = "\n".join(_salvage_text_parts(content, any_dict_text=True)).strip()
        if prefix and suffix:
            return f"{prefix}\n\n{suffix}"
        return prefix or suffix or "[A multimodal message was converted to text for Anthropic compatibility.]"

    def _get_transport(self, api_mode: str | None = None):
        """Return the cached transport for the given (or current) api_mode (lazy; None if unregistered)."""
        mode = api_mode or self.api_mode
        cache = getattr(self, "_transport_cache", None)
        if cache is None:
            cache = self._transport_cache = {}
        if cache.get(mode) is None:
            from agent.transports import get_transport
            cache[mode] = get_transport(mode)
        return cache[mode]

    @staticmethod
    def _content_has_audio_parts(content: Any) -> bool:
        return isinstance(content, list) and any(_is_audio_part(part) for part in content)

    @staticmethod
    def _content_has_document_parts(content: Any) -> bool:
        return isinstance(content, list) and any(_is_document_part(part) for part in content)

    def _repair_audio_route_output(
        self,
        api_messages: list,
        pre_part_cache_controls: dict[int, dict],
        pre_tool_audio_idxs: set[int],
    ) -> list:
        """Preserve cache_control breakpoints and flatten stripped tool audio lists."""
        mutated = False
        for idx, cc in pre_part_cache_controls.items():
            if idx < len(api_messages) and isinstance(api_messages[idx], dict):
                c = api_messages[idx].get("content")
                if isinstance(c, list) and c and isinstance(c[-1], dict) and "cache_control" not in c[-1]:
                    if not mutated:
                        api_messages, mutated = list(api_messages), True
                    new_c = list(c)
                    new_c[-1] = {**new_c[-1], "cache_control": dict(cc)}
                    api_messages[idx] = {**api_messages[idx], "content": new_c}
        for idx in pre_tool_audio_idxs:
            if idx < len(api_messages) and isinstance(api_messages[idx], dict):
                msg = api_messages[idx]
                c = msg.get("content")
                if (
                    isinstance(c, list)
                    and not self._content_has_media_parts(c)
                    and not any(isinstance(p, dict) and "cache_control" in p for p in c)
                ):
                    if not mutated:
                        api_messages, mutated = list(api_messages), True
                    api_messages[idx] = {
                        **msg,
                        "content": "\n\n".join(_salvage_text_parts(c, any_dict_text=False)) or _AUDIO_OMITTED_NOTE,
                    }
        return api_messages

    def _prepare_messages_for_non_vision_model(self, api_messages: list) -> list:
        """Replace unsupported native media parts on the outbound copy when the active model lacks support;
        capable models pass through unchanged (canonical history is never mutated).
        Audio and video groups first go through the route's audio policy (``agent.audio_eviction_policy``)."""
        pre_tool_audio_idxs = {
            idx for idx, m in enumerate(api_messages)
            if isinstance(m, dict) and m.get("role") == "tool" and self._content_has_audio_parts(m.get("content"))
        }
        pre_part_cache_controls = {
            idx: dict(cc)
            for idx, m in enumerate(api_messages)
            if isinstance(m, dict)
            and isinstance(m.get("content"), list)
            and m["content"]
            and isinstance(m["content"][-1], dict)
            and isinstance(cc := m["content"][-1].get("cache_control"), dict)
        }
        try:
            from hermes_cli.config import load_config_readonly
            cfg = load_config_readonly()
        except _ROUTE_PROBE_ERRORS as exc:
            logger.debug("vision_message_prep: load_config_readonly failed, using empty config: %s", exc)
            cfg = {}
        route = self._route_identity()
        token = _ACTIVE_PREP_CTX.set((cfg, route))
        try:
            api_messages = self._prepare_audio_for_route(api_messages)
            if pre_part_cache_controls or pre_tool_audio_idxs:
                api_messages = self._repair_audio_route_output(
                    api_messages, pre_part_cache_controls, pre_tool_audio_idxs
                )
            has_images, has_videos, has_audio, has_docs, has_tool_videos, has_tool_audio, has_tool_docs = (
                _scan_message_media_flags(api_messages)
            )

            strip_images = has_images and not self._model_supports_vision()
            supports_full_video = has_videos and self._model_supports_video()
            supports_inline_video_only = has_videos and not supports_full_video and self._model_supports_native_video_bytes()
            strip_videos_user = has_videos and not supports_full_video and not supports_inline_video_only
            strip_remote_videos_user = supports_inline_video_only
            strip_audio_user = has_audio and not self._model_supports_audio()
            strip_raw_gemini_audio_user = has_audio and not strip_audio_user and not self._model_supports_raw_gemini_audio()
            strip_docs_user = has_docs and not self._model_supports_document()
            strip_videos_tool = has_tool_videos and (strip_videos_user or not self._model_supports_video_in_tool_results())
            strip_audio_tool = has_tool_audio and (strip_audio_user or not self._model_supports_audio_in_tool_results())
            strip_docs_tool = has_tool_docs and (strip_docs_user or not self._model_supports_document_in_tool_results())
            if not (
                strip_images
                or strip_videos_user
                or strip_remote_videos_user
                or strip_audio_user
                or strip_raw_gemini_audio_user
                or strip_docs_user
                or strip_videos_tool
                or strip_audio_tool
                or strip_docs_tool
            ):
                return api_messages
        finally:
            _ACTIVE_PREP_CTX.reset(token)

        def _is_non_data_video_part(part: Any) -> bool:
            if not _is_video_part(part):
                return False
            if part.get("type") == "video_url":
                vu = part.get("video_url")
                url = vu.get("url") if isinstance(vu, dict) else vu
                return not (isinstance(url, str) and url.startswith("data:"))
            return True

        user_rules = (
            (strip_videos_user, _is_video_part, _VIDEO_OMITTED_NOTE),
            (strip_remote_videos_user, _is_non_data_video_part, _VIDEO_OMITTED_NOTE),
            (strip_audio_user, _is_audio_part, _AUDIO_OMITTED_NOTE),
            (strip_raw_gemini_audio_user, lambda p: isinstance(p, dict) and p.get("type") in ("audio", "audio_url"), _AUDIO_OMITTED_NOTE),
            (strip_docs_user, _is_document_part, _DOCUMENT_OMITTED_NOTE),
        )
        tool_rules = (
            (strip_videos_tool, _is_video_part, _VIDEO_OMITTED_NOTE),
            (strip_audio_tool, _is_audio_part, _AUDIO_OMITTED_NOTE),
            (strip_docs_tool, _is_document_part, _DOCUMENT_OMITTED_NOTE),
        )

        # Copy-on-write: shallow outer list + clone only affected messages (avoids deep-copying
        # multi-megabyte base64 blobs on every turn just to discard them).
        transformed = list(api_messages)
        for idx, msg in enumerate(transformed):
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            new_content = content
            changed = False
            if isinstance(new_content, list):
                rules = tool_rules if msg.get("role") == "tool" else user_rules
                replaced: list[Any] = []
                msg_media_stripped = False
                fallback_note = _VIDEO_OMITTED_NOTE
                for part in new_content:
                    note = next((n for flag, pred, n in rules if flag and pred(part)), None)
                    if note is not None:
                        repl: dict[str, Any] = {"type": "text", "text": note}
                        if isinstance(part, dict) and isinstance(cc := part.get("cache_control"), dict):
                            repl["cache_control"] = dict(cc)
                        replaced.append(repl)
                        msg_media_stripped = True
                        fallback_note = note
                    else:
                        replaced.append(part)
                if msg_media_stripped:
                    # Strict OpenAI-compat providers (DeepSeek, Groq, MiMo) reject list-typed
                    # ``role: "tool"`` content; flatten tool messages when no media parts remain,
                    # unless a part carries an envelope-level ``cache_control`` breakpoint.
                    has_part_cc = any(isinstance(p, dict) and "cache_control" in p for p in replaced)
                    if msg.get("role") == "tool" and not self._content_has_media_parts(replaced) and not has_part_cc:
                        new_content = "\n\n".join(_salvage_text_parts(replaced, any_dict_text=False)) or fallback_note
                    else:
                        new_content = replaced
                    changed = True
            if strip_images and self._content_has_image_parts(new_content):
                saved_cc = (
                    next(
                        (
                            dict(p["cache_control"])
                            for p in reversed(new_content)
                            if isinstance(p, dict) and isinstance(p.get("cache_control"), dict)
                        ),
                        None,
                    )
                    if isinstance(new_content, list)
                    else None
                )
                new_content = self._preprocess_anthropic_content(
                    new_content, str(msg.get("role", "user") or "user")
                )
                if saved_cc is not None and isinstance(new_content, str):
                    new_content = [{"type": "text", "text": new_content, "cache_control": saved_cc}]
                changed = True
            if changed:
                transformed[idx] = {**msg, "content": new_content}
        return transformed

    def _prepare_audio_for_route(self, api_messages: list) -> list:
        """Audio parts the active route can carry: markers when it takes no audio (fallback, model
        switch, resumed session), else the oldest clips retired past the request's audio budget."""
        from agent.audio_eviction_policy import (
            collapse_video_groups,
            has_audio_or_video,
            outbound_audio_budget_seconds,
            outbound_retired_audio_keys,
            prepare_audio_for_route,
            retire_outbound_audio,
        )
        if not has_audio_or_video(api_messages):
            self._native_video_sent = False
            self._media_digests = None
            return api_messages
        if self._model_supports_audio():
            from agent.media_input import MediaDigests, decide_media_input_mode
            from agent.native_media_routing import decide_video_input_mode
            from agent.native_video import attach_native_videos

            try:
                cfg = self._prep_cfg()
                provider, model, base_url, req_provider, api_mode = self._prep_route()
                audio_mode = decide_media_input_mode(
                    "audio", provider, model, cfg, requested_provider=req_provider, api_mode=api_mode,
                )
                video_mode = decide_media_input_mode(
                    "video", provider, model, cfg, requested_provider=req_provider,
                )
                if audio_mode != "native" or video_mode != "native":
                    self._native_video_sent = False
                    digests = self._media_digests
                    if not isinstance(digests, MediaDigests):
                        digests = self._media_digests = MediaDigests()
                    digests.next_request()
                    if video_mode != "native" and decide_video_input_mode(
                        provider, model, cfg, requested_provider=req_provider,
                        allow_network=False, base_url=base_url, api_mode=api_mode,
                    ) != "native":
                        api_messages, _ = collapse_video_groups(api_messages, "this model does not take video input")
                    else:
                        api_messages = attach_native_videos(self, api_messages, cfg, digests)
                    return retire_outbound_audio(
                        api_messages,
                        outbound_retired_audio_keys(self),
                        budget_seconds=outbound_audio_budget_seconds(self),
                        digests=digests,
                    )[0]
            except _ROUTE_PROBE_ERRORS:
                self._native_video_sent = False
                logger.warning("audio route preparation failed; sending messages unchanged", exc_info=True)
                return api_messages
        return prepare_audio_for_route(self, api_messages)

    # Same transform for the Anthropic route (callers/tests patch this name independently).
    _prepare_anthropic_messages_for_api = _prepare_messages_for_non_vision_model

    def _tool_result_content_for_active_model(self, tool_name: str, result: Any) -> Any:
        """Tool message content that is safe for the active model. Models/providers without support for
        the carried media type fall back to ``text_summary`` so canonical history stays replay-safe."""
        if not _is_multimodal_tool_result(result):
            return result

        content = result.get("content") or []
        has_images = self._content_has_image_parts(content)
        has_videos = self._content_has_video_parts(content)
        has_audio = self._content_has_audio_parts(content)
        has_docs = self._content_has_document_parts(content)
        if not (has_images or has_videos or has_audio or has_docs):
            return content

        capable = (
            (not has_images or self._model_supports_vision())
            and (not has_videos or self._model_supports_video_in_tool_results())
            and (not has_audio or self._model_supports_audio_in_tool_results())
            and (not has_docs or self._model_supports_document_in_tool_results())
        )
        if capable:
            # Media-capable on paper, but the provider rejects list-type tool content (or we already
            # learned that in-session): short-circuit to a text summary.
            if not self._provider_supports_vision_tool_messages():
                logger.debug(
                    "Tool %s: provider %s does not accept list-type tool "
                    "content — sending text summary",
                    tool_name, getattr(self, "provider", ""),
                )
                _reset_computer_use_dedup(self, tool_name)
                return _multimodal_text_summary(result)
            key = _provider_model_key(self)
            if key in (getattr(self, "_no_list_tool_content_models", None) or ()):
                logger.debug(
                    "Tool %s: model %s/%s known to reject list-type tool "
                    "content this session — sending text summary",
                    tool_name, key[0], key[1],
                )
                _reset_computer_use_dedup(self, tool_name)
                return _multimodal_text_summary(result)
            return content

        summary = _multimodal_text_summary(result)
        if tool_name == "computer_use":
            _reset_computer_use_dedup(self, tool_name)
            return json.dumps({
                "error": (
                    "computer_use returned screenshot/image content, but the active "
                    "model/provider does not support image input. Switch to a "
                    "vision-capable model for desktop computer use, or use browser "
                    "tools for browser tasks."
                ),
                "text_summary": summary,
            })

        logger.warning(
            "Tool %s returned multimodal content for incompatible model %s/%s; "
            "falling back to text summary",
            tool_name, self.provider, self.model,
        )
        return summary

    _try_shrink_image_parts_in_messages = _forward_static("agent.compaction.media", "try_shrink_image_parts_in_messages")

    def _try_strip_image_parts_from_tool_messages(
        self, api_messages: list, *, remember_model: bool = True
    ) -> bool:
        """Downgrade list-type tool messages carrying image/video parts to text in place; True if any changed.

        Recovery for providers that 400 on list-type tool content (e.g. MiMo "text is not set"). By default
        records (provider, model) in ``_no_list_tool_content_models`` so later results downgrade without a
        round-trip; 413 recovery passes ``remember_model=False`` (body too large ≠ provider rejects lists).
        """
        if not isinstance(api_messages, list):
            return False

        if remember_model:
            # Record (provider, model) so we don't relearn this lesson.
            key = _provider_model_key(self)
            if not hasattr(self, "_no_list_tool_content_models"):
                self._no_list_tool_content_models = set()
            if key[1]:  # only record when we actually have a model id
                self._no_list_tool_content_models.add(key)

        changed = False
        for msg in api_messages:
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            content = msg.get("content")
            # List content without image/video parts is left alone; stripping wouldn't reduce ambiguity.
            if not isinstance(content, list) or not self._content_has_media_parts(content):
                continue

            # Salvage any text parts so the model still sees some signal.
            msg["content"] = "\n\n".join(_salvage_text_parts(content, any_dict_text=False)) or (
                "[media content removed — provider does not accept "
                "list-type tool message content]"
            )
            changed = True

        if changed:
            _reset_computer_use_dedup(self)
        return changed

    def _anthropic_preserve_dots(self) -> bool:
        """Whether this route's Messages endpoint keeps dots in model names (:func:`keeps_model_dots`)."""
        return keeps_model_dots(getattr(self, "provider", ""), getattr(self, "base_url", ""))

    def _is_qwen_portal(self) -> bool:
        """Return True when the base URL targets Qwen Portal."""
        return base_url_host_matches(self._base_url_lower, "portal.qwen.ai")


def media_placeholder(part: Any, default_placeholder: str) -> str:
    """Return a modality-specific removal placeholder for *part*."""
    part_type = part.get("type") if isinstance(part, dict) else None
    if part_type in _VIDEO_PART_TYPES:
        return default_placeholder.replace("screenshot", "video").replace("image", "video")
    if part_type in _AUDIO_PART_TYPES:
        return default_placeholder.replace("screenshot", "audio").replace("image", "audio")
    if part_type in _DOCUMENT_PART_TYPES:
        return default_placeholder.replace("screenshot", "document").replace("image", "document")
    return default_placeholder


def multimodal_envelope_tag(content: dict[str, Any]) -> str:
    """Classify a ``_multimodal`` tool-result envelope as video, audio, document, or screenshot."""
    meta = content.get("meta") or {}
    inner_parts = content.get("content") or []
    modality_specs = (
        ("video", "native_video", _VIDEO_PART_TYPES),
        ("audio", "native_audio", _AUDIO_PART_TYPES),
        ("document", "native_document", _DOCUMENT_PART_TYPES),
    )
    for label, meta_flag, part_types in modality_specs:
        if meta.get(meta_flag) or any(isinstance(p, dict) and p.get("type") in part_types for p in inner_parts):
            return label
    return "screenshot"


def extract_media_payloads(
    parts: Any, *, images_only: bool = False, exclude_remote_urls: bool = False,
) -> list[str]:
    """Extract raw data URL / base64 strings from *parts* for size-budget accounting."""
    if not isinstance(parts, list):
        return []
    sources: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        part_type = part.get("type")
        if part_type not in _ALL_MEDIA_PART_TYPES:
            continue
        if images_only and part_type not in _IMAGE_PART_TYPES:
            continue
        url_obj = (
            part.get("image_url")
            or part.get("video_url")
            or part.get("input_video")
            or part.get("video")
            or part.get("audio_url")
            or part.get("document_url")
        )
        source_obj = part.get("source")
        input_audio_obj = part.get("input_audio")
        file_obj = part.get("file")
        data = (
            (url_obj.get("url") if isinstance(url_obj, dict) else url_obj)
            or (source_obj.get("data") if isinstance(source_obj, dict) else None)
            or (input_audio_obj.get("data") if isinstance(input_audio_obj, dict) else None)
            or (file_obj.get("file_data") if isinstance(file_obj, dict) else None)
            or part.get("file_data")
            or part.get("data")
        )
        val = data if isinstance(data, str) else ""
        if exclude_remote_urls and val.startswith(("http://", "https://")):
            continue
        sources.append(val)
    return sources


def media_part_budget_chars(part: dict[str, Any], image_chars: int, chars_per_token: int) -> int:
    """Budget char-length for one content part: image price, duration audio, or non-image heuristic."""
    from agent.media_input import AUDIO_PART_TYPES, audio_part_context_tokens
    from agent.model_metadata_token_memo import estimate_non_image_media_tokens

    ptype = part.get("type")
    if ptype in _IMAGE_PART_TYPES:
        return image_chars
    if ptype in AUDIO_PART_TYPES:
        audio_tokens = audio_part_context_tokens(part)
        if audio_tokens > 0:
            return audio_tokens * chars_per_token
    if ptype in _ALL_MEDIA_PART_TYPES:
        return estimate_non_image_media_tokens({"content": [part]}) * chars_per_token
    return len(part.get("text", "") or "")
