"""Finite background tasks launched by the gateway /bg command."""

import asyncio
from contextlib import ExitStack, suppress
from dataclasses import replace
import logging
import os
from pathlib import Path
from typing import Optional

from agent.i18n import t
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import BasePlatformAdapter, cache_image_from_url
from gateway.platforms.event import MessageEvent
from gateway.relay.egress import declined_send
from gateway.run_inbound_media import rehome_inbound_media
from gateway.session import SessionSource
from gateway.session_ingress_media import _IMAGE_EXT, sniff_image_mime
from hermes_cli.config import cfg_get

logger = logging.getLogger("gateway.run")


def _bg_prompt_preview(prompt: str, limit: int = 60) -> str:
    """Short single-line quote of a /bg prompt for its failure notice (the task id means nothing to the user)."""
    text = " ".join(str(prompt or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


async def _fetch_linked_image(url: str) -> str:
    """Download an image and return its path. The cache names every file ``.jpg``, and adapters declare the type
    by the name: give it the extension of what the bytes are."""
    path = Path(await cache_image_from_url(url))

    def _named_by_content() -> str:
        with path.open("rb") as file:
            ext = _IMAGE_EXT.get(sniff_image_mime(file.read(16)) or "", path.suffix)
        return str(path if ext == path.suffix else path.rename(path.with_suffix(ext)))
    return await asyncio.to_thread(_named_by_content)


async def _send_linked_image(adapter, source: SessionSource, url: str, caption: str, metadata) -> None:
    """Send an image the answer links to. An adapter that cannot show it sends the URL as text, so the adapter
    gets the scrubbed one. That one no longer loads: fetch the image here and hand over the file. If the file
    does not reach the chat, the caption and the scrubbed URL go out as text."""
    from gateway.run import _sanitize_gateway_final_response
    caption = _sanitize_gateway_final_response(source.platform, caption, replace_errors=False)
    shown_url = _sanitize_gateway_final_response(source.platform, url, replace_errors=False)
    if shown_url == url:
        await adapter.send_image(chat_id=source.chat_id, image_url=url, caption=caption, metadata=metadata)
        return
    raw = {}
    try:
        path = await _fetch_linked_image(url)
        result = await adapter.send_image_file(
            chat_id=source.chat_id, image_path=path, caption=caption, metadata=metadata)
        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        # Delivered, maybe delivered, already explained by the adapter, or a chat the connector refuses.
        if (result.success or declined_send(result)
                or any(raw.get(key) for key in ("ambiguous", "delivery_uncertain", "failure_notice_sent"))):
            return
        logger.warning("Background image not delivered as a file on %s; sending its link", source.platform)
    except Exception as e:  # health: allow BLE001 -- any failure ends in the text below; its message can quote the unmasked link
        logger.warning("Background image not sent as a file on %s (%s); sending its link", source.platform, type(e).__name__)
    text = shown_url if raw.get("caption_sent") or not caption else f"{caption}\n{shown_url}"
    await adapter.send(chat_id=source.chat_id, content=text, metadata=metadata)


class GatewayBackgroundMixin:
    async def _run_background_task(
        self, prompt: str, source: SessionSource, task_id: str,
        event_message_id: Optional[str] = None, event: Optional[MessageEvent] = None,
    ) -> None:
        """Profile-scoping wrapper around the background agent task (mirrors ``_run_agent``)."""
        with self._profile_scope_for_source(source):
            return await self._run_background_task_inner(
                prompt, source, task_id, event_message_id, event,
            )

    async def _prepare_background_prompt(
        self, prompt: str, event: MessageEvent, source: SessionSource,
    ) -> tuple[str, list[str]]:
        """*prompt* with what a chat turn says about the message's attachments, by the chat turn's own
        steps in its order (``_prepare_inbound_message_text``) → ``(text, voice transcripts)``. The
        steps left out belong to the chat's conversation. A /bg run takes no native media: a picture
        is described, an audio file or a video is named by its path."""
        event = replace(event, text=prompt)
        rehome_inbound_media(event)
        text, transcripts = "\n\n".join(filter(None, (event.text, event.attachment_note))), []
        images, clips, audio_files, videos = self._classify_inbound_media(event, False)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if images:
            try:
                text = await self._enrich_message_with_vision(text, images)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            except Exception as e:
                logger.warning("Background task vision enrichment failed: %s", e, exc_info=True)
        if clips:
            text, transcripts = await self._enrich_inbound_voice(event, source, text, clips)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        names = self._inbound_original_names(event)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        text = self._prepend_inbound_media_file_notes(text, audio_files, videos, names)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        text = self._prepend_inbound_document_notes(event, text)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        shown = [self._inbound_attachment_display_name(path, names.get(path, ""))  # ty: ignore[missing-attribute]  # GatewayRunner mixin
                 for path in event.media_urls if event.media_origin.get(path) == "quoted"]
        if shown:  # this agent never sees the chat, so nothing else tells it whose words these are
            files = ", ".join(visible or name for name, visible in shown)
            text = f"[From the message the user replied to, not sent by the user: {files}]\n\n{text}"
        return text, transcripts

    async def _run_background_task_inner(
        self, prompt: str, source: SessionSource, task_id: str,
        event_message_id: Optional[str] = None, event: Optional[MessageEvent] = None,
    ) -> None:
        """Execute a background agent task and deliver the result to the chat."""
        from gateway.run import (
            _checkpoint_agent_kwargs, _current_max_iterations, _load_gateway_config,
            _platform_config_key, _sanitize_gateway_final_response,
        )
        from gateway.session_policy import policy_for_source
        from run_agent import AIAgent
        adapter = self._delivery_adapter_for(source)
        if not adapter:
            logger.warning("No adapter for platform %s in background task %s", source.platform, task_id)
            return
        _thread_metadata = self._thread_metadata_for_source(source, event_message_id)
        # For the notices that quote the prompt. Scrubbed before it is cut: half a key matches no pattern.
        quoted_prompt = _sanitize_gateway_final_response(
            source.platform, prompt or t("gateway.background.voice_prompt"), replace_errors=False)

        cleanup = ExitStack()
        try:
            user_config = _load_gateway_config()
            model, runtime_kwargs = self._resolve_session_agent_runtime(source=source, user_config=user_config)
            if not runtime_kwargs.get("api_key"):
                await adapter.send(source.chat_id, t("gateway.background.no_credentials"), metadata=_thread_metadata)
                return

            policy = policy_for_source(self, source)
            # A chat started with --ignore-rules keeps saved memory out of its /bg runs too.
            hide_memory = bool(policy and policy.ignore_rules)
            platform_key = _platform_config_key(source.platform)
            enabled_toolsets, disabled_toolsets = self._resolve_turn_toolsets(user_config, source, platform_key)
            pr = self._provider_routing
            max_iterations = _current_max_iterations()
            # Non-admin tool-tier whitelist + iteration clamp (#20744). Admins and
            # ungated scopes are unchanged. Failures leave the turn unrestricted.
            try:
                from gateway.user_tier import apply_user_tier_to_agent_kwargs, platform_config_for_runner

                enabled_toolsets, max_iterations, _tier_bg = apply_user_tier_to_agent_kwargs(
                    source=source,
                    enabled_toolsets=enabled_toolsets,
                    max_iterations=max_iterations,
                    user_config=user_config,
                    platform_config=platform_config_for_runner(self, source),
                )
            except Exception as _tier_bg_exc:
                logger.debug("user_tier background resolve skipped: %s", _tier_bg_exc)
            reasoning_config = self._resolve_session_reasoning_config(source=source, model=model)
            self._reasoning_config = reasoning_config
            service_tier = self._resolve_session_service_tier(source=source)
            turn_route = self._resolve_turn_agent_config(prompt, model, runtime_kwargs, tier=service_tier)

            enriched_prompt = prompt
            if event is not None:
                enriched_prompt, transcripts = await self._prepare_background_prompt(prompt, event, source)
                if transcripts and not prompt:  # the voice note is the prompt: quote what it said
                    quoted_prompt = _sanitize_gateway_final_response(
                        source.platform, " ".join(transcripts), replace_errors=False)

            def run_sync():
                from gateway.session_context import declare_stateless_channel, engage_session_context
                engage_session_context()  # /bg can construct the first agent before any regular turn.
                # This finite /bg session has no route for a completion after its final reply.
                declare_stateless_channel()
                agent = AIAgent(
                    model=turn_route["model"],
                    **turn_route["runtime"],
                    **_checkpoint_agent_kwargs(user_config),
                    max_iterations=max_iterations,
                    quiet_mode=True,
                    verbose_logging=False,
                    enabled_toolsets=enabled_toolsets,
                    disabled_toolsets=disabled_toolsets,
                    reasoning_config=reasoning_config,
                    service_tier=turn_route.get("service_tier"),
                    request_overrides=turn_route.get("request_overrides"),
                    providers_allowed=pr.get("only"),
                    providers_ignored=pr.get("ignore"),
                    providers_order=pr.get("order"),
                    provider_sort=pr.get("sort"),
                    provider_require_parameters=pr.get("require_parameters", False),
                    provider_data_collection=pr.get("data_collection"),
                    openrouter_min_coding_score=cfg_get(user_config, "openrouter", "min_coding_score"),
                    session_id=task_id,
                    platform=platform_key, side_agent=True,
                    skip_memory=hide_memory, skip_memory_prompt=hide_memory,
                    **{k: getattr(source, k) for k in (
                        "user_id", "user_id_alt", "user_name", "chat_id", "chat_name", "chat_type", "thread_id",
                    )},
                    persistence=getattr(self, "persistence", None),
                    # Reload from disk — do not reuse the startup snapshot.
                    # See #60955.
                    fallback_model=self._refresh_fallback_model(),
                )
                # Built outside the turn wiring, so it takes its chat's Daybreak verdicts here.
                agent.daybreak_surface = self._daybreak_surface(source) is True
                agent.daybreak = self._load_daybreak(source) is True
                try:
                    return agent.run_conversation(user_message=enriched_prompt, task_id=task_id)
                finally:
                    self._cleanup_agent_resources(agent)

            result = await self._run_in_executor_with_context(run_sync)

            response = result.get("final_response", "") if result else ""
            if not response and result and result.get("error"):
                response = t("gateway.shared.error_prefix",
                             error=_sanitize_gateway_final_response(source.platform, str(result["error"])))
            # Fresh conversation, so history_offset=0: every message in the run belongs to this turn.
            if response:
                response = repair_explicit_computer_use_media_paths(response, result.get("messages", []))

            preview = quoted_prompt[:60] + ("..." if len(quoted_prompt) > 60 else "")
            header = t("gateway.background.complete_header", preview=preview)
            images, media_files, text_content = [], [], ""
            if response:
                media_files, response = adapter.extract_media(response)
                media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)
                from gateway.platforms.docker_media_paths import stage_docker_media
                media_files, _ = await stage_docker_media(media_files, [], cleanup)
                images, text_content = adapter.extract_images(response)
                # The scrub a chat turn's reply gets: this one does not pass through the turn's delivery
                # path. After the extraction, so a replaced text cannot take its attachments with it. Only a
                # failed run's text can be a provider error: "HTTP 404 on /about" is an answer.
                text_content = _sanitize_gateway_final_response(
                    source.platform, text_content, replace_errors=bool(result.get("failed") or result.get("error")))
            if text_content:
                await adapter.send(chat_id=source.chat_id, content=header + text_content, metadata=_thread_metadata)
            elif not images and not media_files:
                await adapter.send(
                    chat_id=source.chat_id, content=header + t("gateway.background.no_response"), metadata=_thread_metadata,
                )
            for image_url, alt_text in (images or []):
                with suppress(Exception):
                    await _send_linked_image(adapter, source, image_url, alt_text, _thread_metadata)
            # Route each media file by type (voice bubble / video / image / document), as the
            # streaming + kanban paths do.
            from gateway.platforms.base import should_send_media_as_audio as _should_send_media_as_audio
            from gateway.run_notifications import _IMAGE_EXTS, _VIDEO_EXTS
            for media_path, _is_voice in (media_files or []):
                _ext = os.path.splitext(media_path)[1].lower()
                with suppress(Exception):
                    if _should_send_media_as_audio(source.platform, _ext, _is_voice):
                        await adapter.send_voice(
                            chat_id=source.chat_id, audio_path=media_path, metadata=_thread_metadata,
                            is_voice=_is_voice,
                        )
                    else:
                        sender, key = (
                            (adapter.send_video, "video_path") if _ext in _VIDEO_EXTS
                            else (adapter.send_image_file, "image_path") if _ext in _IMAGE_EXTS
                            else (adapter.send_document, "file_path")
                        )
                        await sender(chat_id=source.chat_id, metadata=_thread_metadata, **{key: media_path})

        except Exception:
            logger.exception("Background task %s failed", task_id)
            # Automatic failure diagnostic (the task produced no requested result to deliver).
            from gateway.bot_peer_notices import automatic_notices_allowed
            with suppress(Exception):
                if automatic_notices_allowed(source):
                    await adapter.emit_warning(
                        source.chat_id,
                        t("gateway.background.failed", preview=_bg_prompt_preview(quoted_prompt)),
                        metadata=_thread_metadata, logical_platform=source.platform,
                    )
        finally:
            cleanup.close()
