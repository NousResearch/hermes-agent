"""Image-part handling for ``AIAgent`` API messages.

Vision capability probes, non-vision text fallbacks (cached ``vision_analyze`` descriptions), tool-result
image stripping, and provider quirks (Anthropic dot preservation, Qwen portal message shaping).
"""
import logging
import asyncio
import base64
import copy
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, List, Optional

from agent.lazy_forward import forward_static as _forward_static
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


def _is_image_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES


def _is_video_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") in _VIDEO_PART_TYPES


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


class VisionMessagePrepMixin:
    """Vision probes + image-part fallbacks for outgoing messages (see module docstring)."""

    # Per-agent route-scoped cache of shrunk inline image data URLs (populated on 413/400 recovery).
    _shrunk_image_cache: Optional[Any] = None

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
            vision_source, cleanup_path = self._materialize_data_url_for_vision(vision_source)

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

    def _model_supports_vision(self) -> bool:
        """True if the active provider+model reports native vision (config override
        > models.dev; see ``image_routing._supports_vision_override``)."""
        try:
            from hermes_cli.config import load_config
            from agent.image_routing import _lookup_supports_vision
            provider = (getattr(self, "provider", "") or "").strip()
            model = (getattr(self, "model", "") or "").strip()
            requested_provider = (getattr(self, "requested_provider", "") or "").strip()
            return _lookup_supports_vision(provider, model, load_config(), requested_provider=requested_provider) is True
        except Exception:
            return False

    def _model_supports_video(self) -> bool:
        """True if the active provider+model+transport accepts native video parts in user turns
        (model/route capability, independent of ``agent.video_input_mode: auxiliary`` so user/historical
        videos aren't stripped from video-capable models)."""
        try:
            from hermes_cli.config import load_config
            from agent.image_routing import _coerce_video_mode, _lookup_supports_video, supports_video_in_user_turns
            provider = (getattr(self, "provider", "") or "").strip()
            model = (getattr(self, "model", "") or "").strip()
            base_url = (getattr(self, "base_url", "") or "").strip()
            requested_provider = (getattr(self, "requested_provider", "") or "").strip()
            api_mode = (getattr(self, "api_mode", "") or "").strip()
            cfg = load_config()
            if not supports_video_in_user_turns(provider, model, cfg, base_url=base_url, api_mode=api_mode):
                return False
            verdict = _lookup_supports_video(
                provider, model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
            )
            if verdict is not None:
                return verdict is True
            mode_cfg = _coerce_video_mode(((cfg or {}).get("agent") or {}).get("video_input_mode"))
            return mode_cfg == "native"
        except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
            return False

    def _model_supports_video_in_tool_results(self) -> bool:
        """True if the active provider+model accepts native video inside tool-result messages."""
        if not self._model_supports_video():
            return False
        try:
            from hermes_cli.config import load_config
            from agent.image_routing import supports_video_in_tool_results
            return supports_video_in_tool_results(
                (getattr(self, "provider", "") or "").strip(),
                (getattr(self, "model", "") or "").strip(),
                load_config(),
                base_url=(getattr(self, "base_url", "") or "").strip(),
                api_mode=(getattr(self, "api_mode", "") or "").strip(),
            )
        except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
            return False

    def _model_supports_audio(self) -> bool:
        """True if the active provider+model+transport accepts Hermes native audio parts in user turns."""
        try:
            from hermes_cli.config import load_config
            from agent.image_routing import _coerce_audio_mode, _lookup_supports_audio, supports_audio_in_user_turns
            provider = (getattr(self, "provider", "") or "").strip()
            model = (getattr(self, "model", "") or "").strip()
            base_url = (getattr(self, "base_url", "") or "").strip()
            requested_provider = (getattr(self, "requested_provider", "") or "").strip()
            api_mode = (getattr(self, "api_mode", "") or "").strip()
            cfg = load_config()
            if not supports_audio_in_user_turns(provider, model, cfg, base_url=base_url, api_mode=api_mode):
                return False
            verdict = _lookup_supports_audio(
                provider, model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
            )
            if verdict is not None:
                return verdict is True
            return _coerce_audio_mode(((cfg or {}).get("agent") or {}).get("audio_input_mode")) == "native"
        except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
            return False

    def _model_supports_document(self) -> bool:
        """True if the active provider+model+transport accepts Hermes native document (PDF) parts in user turns."""
        try:
            from hermes_cli.config import load_config
            from agent.image_routing import (
                _coerce_pdf_mode,
                _is_native_anthropic_pdf_route,
                _lookup_supports_pdf,
                supports_pdf_in_user_turns,
            )
            provider = (getattr(self, "provider", "") or "").strip()
            model = (getattr(self, "model", "") or "").strip()
            base_url = (getattr(self, "base_url", "") or "").strip()
            requested_provider = (getattr(self, "requested_provider", "") or "").strip()
            api_mode = (getattr(self, "api_mode", "") or "").strip()
            cfg = load_config()
            if not supports_pdf_in_user_turns(provider, model, cfg, base_url=base_url, api_mode=api_mode):
                return False
            verdict = _lookup_supports_pdf(
                provider, model, cfg, requested_provider=requested_provider, allow_network=False, base_url=base_url,
            )
            if verdict is not None:
                return verdict is True
            if _is_native_anthropic_pdf_route(provider, model, base_url=base_url, api_mode=api_mode):
                return True
            return _coerce_pdf_mode(((cfg or {}).get("agent") or {}).get("pdf_input_mode")) == "native"
        except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
            return False

    def _model_supports_audio_in_tool_results(self) -> bool:
        """True if the active provider+model accepts native audio inside tool-result messages."""
        if not self._model_supports_audio():
            return False
        try:
            from hermes_cli.config import load_config
            from agent.image_routing import supports_audio_in_tool_results
            return supports_audio_in_tool_results(
                (getattr(self, "provider", "") or "").strip(),
                (getattr(self, "model", "") or "").strip(),
                load_config(),
                base_url=(getattr(self, "base_url", "") or "").strip(),
                api_mode=(getattr(self, "api_mode", "") or "").strip(),
            )
        except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
            return False

    def _model_supports_document_in_tool_results(self) -> bool:
        """True if the active provider+model accepts native documents inside tool-result messages."""
        if not self._model_supports_document():
            return False
        try:
            from hermes_cli.config import load_config
            from agent.image_routing import supports_pdf_in_tool_results
            return supports_pdf_in_tool_results(
                (getattr(self, "provider", "") or "").strip(),
                (getattr(self, "model", "") or "").strip(),
                load_config(),
                base_url=(getattr(self, "base_url", "") or "").strip(),
                api_mode=(getattr(self, "api_mode", "") or "").strip(),
            )
        except (ImportError, KeyError, TypeError, ValueError, OSError, RuntimeError, AttributeError):
            return False

    def _provider_supports_vision_tool_messages(self) -> bool:
        """True if the active provider accepts list-type tool content (some, e.g. Xiaomi MiMo, take
        multimodal user messages but 400 on list-type tool content; profile ``supports_vision_tool_messages``)."""
        try:
            from providers import routed_model_rejects_vision_tool_messages
            return not routed_model_rejects_vision_tool_messages(
                (getattr(self, "provider", "") or "").strip(),
                (getattr(self, "model", "") or "").strip(),
            )
        except Exception:
            pass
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

    def _prepare_messages_for_non_vision_model(self, api_messages: list) -> list:
        """Replace unsupported native media parts on the outbound copy when the active model lacks support;
        capable models pass through unchanged (canonical history is never mutated).
        Audio and video groups first go through the route's audio policy (``agent.audio_eviction_policy``)."""
        api_messages = self._prepare_audio_for_route(api_messages)
        has_images = any(isinstance(m, dict) and self._content_has_image_parts(m.get("content")) for m in api_messages)
        has_videos = any(isinstance(m, dict) and self._content_has_video_parts(m.get("content")) for m in api_messages)
        has_audio = any(isinstance(m, dict) and self._content_has_audio_parts(m.get("content")) for m in api_messages)
        has_docs = any(isinstance(m, dict) and self._content_has_document_parts(m.get("content")) for m in api_messages)
        has_tool_videos = has_videos and any(
            isinstance(m, dict) and m.get("role") == "tool" and self._content_has_video_parts(m.get("content"))
            for m in api_messages
        )
        has_tool_audio = has_audio and any(
            isinstance(m, dict) and m.get("role") == "tool" and self._content_has_audio_parts(m.get("content"))
            for m in api_messages
        )
        has_tool_docs = has_docs and any(
            isinstance(m, dict) and m.get("role") == "tool" and self._content_has_document_parts(m.get("content"))
            for m in api_messages
        )

        strip_images = has_images and not self._model_supports_vision()
        strip_videos_user = has_videos and not self._model_supports_video()
        strip_audio_user = has_audio and not self._model_supports_audio()
        strip_docs_user = has_docs and not self._model_supports_document()
        strip_videos_tool = has_tool_videos and (strip_videos_user or not self._model_supports_video_in_tool_results())
        strip_audio_tool = has_tool_audio and (strip_audio_user or not self._model_supports_audio_in_tool_results())
        strip_docs_tool = has_tool_docs and (strip_docs_user or not self._model_supports_document_in_tool_results())
        if not (
            strip_images
            or strip_videos_user
            or strip_audio_user
            or strip_docs_user
            or strip_videos_tool
            or strip_audio_tool
            or strip_docs_tool
        ):
            return api_messages

        user_rules = (
            (strip_videos_user, _is_video_part, _VIDEO_OMITTED_NOTE),
            (strip_audio_user, _is_audio_part, _AUDIO_OMITTED_NOTE),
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
                        replaced.append({"type": "text", "text": note})
                        msg_media_stripped = True
                        fallback_note = note
                    else:
                        replaced.append(part)
                if msg_media_stripped:
                    # Strict OpenAI-compat providers (DeepSeek, Groq, MiMo) reject list-typed
                    # ``role: "tool"`` content; flatten tool messages when no media parts remain.
                    if msg.get("role") == "tool" and not self._content_has_media_parts(replaced):
                        new_content = "\n\n".join(_salvage_text_parts(replaced, any_dict_text=False)) or fallback_note
                    else:
                        new_content = replaced
                    changed = True
            if strip_images and self._content_has_image_parts(new_content):
                new_content = self._preprocess_anthropic_content(
                    new_content, str(msg.get("role", "user") or "user")
                )
                changed = True
            if changed:
                transformed[idx] = {**msg, "content": new_content}
        return transformed

    def _prepare_audio_for_route(self, api_messages: list) -> list:
        """Audio parts the active route can carry: markers when it takes no audio (fallback, model
        switch, resumed session), else the oldest clips retired past the request's audio budget."""
        from agent.audio_eviction_policy import prepare_audio_for_route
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
                return _multimodal_text_summary(result)
            key = _provider_model_key(self)
            if key in (getattr(self, "_no_list_tool_content_models", None) or ()):
                logger.debug(
                    "Tool %s: model %s/%s known to reject list-type tool "
                    "content this session — sending text summary",
                    tool_name, key[0], key[1],
                )
                return _multimodal_text_summary(result)
            return content

        summary = _multimodal_text_summary(result)
        if tool_name == "computer_use":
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

    _try_shrink_image_parts_in_messages = _forward_static("agent.conversation_compression_image_shrink", "try_shrink_image_parts_in_messages")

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

        return changed

    def _anthropic_preserve_dots(self) -> bool:
        """True for anthropic-compatible endpoints that keep dots in model names (DashScope, MiniMax, Xiaomi
        MiMo, OpenCode Go/Zen, ZAI/Zhipu; Bedrock's dotted inference-profile IDs 400 on the hyphenated form).

        Alibaba/DashScope keeps dots (e.g. qwen3.5-plus). OpenCode Go/Zen keeps dots for non-Claude models
        (e.g. minimax-m2.5-free). ``global.anthropic.claude-opus-4-7``,
        ``us.anthropic.claude-sonnet-4-5-20250929-v1:0``) and rejects the hyphenated form with ``HTTP 400
        The provided model identifier is invalid``. Regression for #11976; mirrors the opencode-go fix for
        #5211
        """
        if (getattr(self, "provider", "") or "").lower() in {
            "alibaba", "minimax", "minimax-cn", "opencode-go", "opencode-zen", "zai", "bedrock", "xiaomi", "vertex",
        }:
            return True
        base = (getattr(self, "base_url", "") or "").lower()
        host = base_url_hostname(base)
        return (
            "dashscope" in host
            or base_url_host_matches(base, "aliyuncs.com")
            or "minimax" in host
            or (base_url_host_matches(base, "opencode.ai") and "/zen/" in base)
            or base_url_host_matches(base, "bigmodel.cn")
            or base_url_host_matches(base, "xiaomimimo.com")
            # Vertex AI OpenAI-compat endpoint — Gemini model ids keep dots
            # (e.g. google/gemini-3.5-flash); the hyphenated form is wrong.
            or base_url_host_matches(base, "aiplatform.googleapis.com")
            # AWS Bedrock runtime endpoints — defense-in-depth when
            # ``provider`` is unset but ``base_url`` still names Bedrock.
            or host.startswith("bedrock-runtime.")
        )

    def _is_qwen_portal(self) -> bool:
        """Return True when the base URL targets Qwen Portal."""
        return base_url_host_matches(self._base_url_lower, "portal.qwen.ai")
