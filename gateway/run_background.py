"""Finite background tasks launched by the gateway /bg command."""

from contextlib import suppress
import logging
import os
from typing import Optional

from agent.i18n import t
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import BasePlatformAdapter
from gateway.session import SessionSource

logger = logging.getLogger("gateway.run")


def _bg_prompt_preview(prompt: str, limit: int = 60) -> str:
    """Short single-line quote of a /bg prompt for its failure notice (the task id means nothing to the user)."""
    text = " ".join(str(prompt or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class GatewayBackgroundMixin:
    async def _run_background_task(
        self, prompt: str, source: SessionSource, task_id: str,
        event_message_id: Optional[str] = None, media_urls: Optional[list[str]] = None,
        media_types: Optional[list[str]] = None,
    ) -> None:
        """Profile-scoping wrapper around the background agent task (mirrors ``_run_agent``)."""
        with self._profile_scope_for_source(source):
            return await self._run_background_task_inner(
                prompt, source, task_id, event_message_id, media_urls, media_types,
            )

    async def _run_background_task_inner(
        self, prompt: str, source: SessionSource, task_id: str,
        event_message_id: Optional[str] = None, media_urls: Optional[list[str]] = None,
        media_types: Optional[list[str]] = None,
    ) -> None:
        """Execute a background agent task and deliver the result to the chat."""
        from gateway.run import (
            _checkpoint_agent_kwargs, _current_max_iterations, _load_gateway_config,
            _platform_config_key,
        )
        from run_agent import AIAgent
        media_urls = media_urls or []
        media_types = media_types or []
        adapter = self._delivery_adapter_for(source)
        if not adapter:
            logger.warning("No adapter for platform %s in background task %s", source.platform, task_id)
            return
        _thread_metadata = self._thread_metadata_for_source(source, event_message_id)

        try:
            user_config = _load_gateway_config()
            model, runtime_kwargs = self._resolve_session_agent_runtime(source=source, user_config=user_config)
            # /bg defaults to the operator's designated delegation route (delegation.model),
            # not the interactive session's model — a fire-and-forget prompt should not silently
            # inherit an expensive interactive tier. Falls back to the session route.
            from agent.subagents.config import bg_route_from_delegation
            model, runtime_kwargs = bg_route_from_delegation(model, runtime_kwargs)
            if not runtime_kwargs.get("api_key"):
                await adapter.send(source.chat_id, t("gateway.background.no_credentials"), metadata=_thread_metadata)
                return

            platform_key = _platform_config_key(source.platform)
            enabled_toolsets, disabled_toolsets = self._resolve_turn_toolsets(user_config, source, platform_key)
            pr = self._provider_routing
            max_iterations = _current_max_iterations()
            reasoning_config = self._resolve_session_reasoning_config(source=source, model=model)
            self._reasoning_config = reasoning_config
            service_tier = self._resolve_session_service_tier(source=source)
            turn_route = self._resolve_turn_agent_config(prompt, model, runtime_kwargs, tier=service_tier)

            # Enrich the prompt with image descriptions (same as the main flow).
            enriched_prompt = prompt
            image_paths = [
                path for i, path in enumerate(media_urls)
                if (media_types[i] if i < len(media_types) else "").startswith("image/")
            ]
            if image_paths:
                try:
                    enriched_prompt = await self._enrich_message_with_vision(prompt, image_paths)
                except Exception as e:
                    logger.warning("Background task vision enrichment failed: %s", e, exc_info=True)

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
                    # One-off /bg runs skip the post-turn memory/skill review fork; cron sets the
                    # same flag for the same reason (the transcript is delivered as one report).
                    skip_background_review=True,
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
                    session_id=task_id,
                    platform=platform_key, side_agent=True,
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
                    # The bg path returns run_conversation()'s raw result, which — unlike the
                    # main-session projection in run_turn_runner.py — may omit last_prompt_tokens /
                    # context_length. Copy them from this agent's compressor so the completion
                    # footer can show context utilization (agent-provided values win).
                    _bg_run_result = agent.run_conversation(user_message=enriched_prompt, task_id=task_id)
                    if isinstance(_bg_run_result, dict):
                        _bg_comp = getattr(agent, "context_compressor", None)
                        if _bg_comp is not None:
                            _bg_run_result.setdefault(
                                "last_prompt_tokens", getattr(_bg_comp, "last_prompt_tokens", 0) or 0)
                            _bg_run_result.setdefault(
                                "context_length", getattr(_bg_comp, "context_length", 0) or 0)
                    return _bg_run_result
                finally:
                    self._cleanup_agent_resources(agent)

            # Measure elapsed time so the runtime footer below can include latency for this path.
            import time as _time
            _bg_started_monotonic = _time.monotonic()
            result = await self._run_in_executor_with_context(run_sync)

            response = result.get("final_response", "") if result else ""
            if not response and result and result.get("error"):
                response = t("gateway.shared.error_prefix", error=result["error"])
            # Fresh conversation, so history_offset=0: every message in the run belongs to this turn.
            if response:
                response = repair_explicit_computer_use_media_paths(response, result.get("messages", []))

            preview = prompt[:60] + ("..." if len(prompt) > 60 else "")
            header = t("gateway.background.complete_header", preview=preview)
            images, media_files, text_content = [], [], ""
            if response:
                media_files, response = adapter.extract_media(response)
                media_files = BasePlatformAdapter.filter_media_delivery_paths(media_files)
                from gateway.platforms.docker_media_paths import hand_back_unreadable_media
                await hand_back_unreadable_media([p for p, _ in media_files])
                images, text_content = adapter.extract_images(response)
            # Ledger-bracket /bg final text like a main-session final send so a failed transport
            # leaves a delivery_obligations row the reconnect sweep can redeliver.
            _bg_session_key = self._session_key_for_source(source)
            _bg_message_ref = str(event_message_id or task_id or "")
            # Append the same runtime footer (model · context % · latency) normal replies carry.
            _footer_line = self._hmwa_runtime_footer_line(
                result, source, _time.monotonic() - _bg_started_monotonic)
            if _footer_line and text_content:
                text_content = f"{text_content}\n\n{_footer_line}"
            if text_content:
                await self._send_outbound_text_ledgered(
                    adapter, source, _bg_session_key, header + text_content, _thread_metadata,
                    message_ref=_bg_message_ref, chat_id=source.chat_id)
            elif not images and not media_files:
                await self._send_outbound_text_ledgered(
                    adapter, source, _bg_session_key,
                    header + t("gateway.background.no_response"), _thread_metadata,
                    message_ref=_bg_message_ref, chat_id=source.chat_id)
            for image_url, alt_text in (images or []):
                with suppress(Exception):
                    await adapter.send_image(
                        chat_id=source.chat_id, image_url=image_url, caption=alt_text, metadata=_thread_metadata,
                    )
            # Route each media file by type (voice bubble / video / image / document), as the
            # streaming + kanban paths do.
            from gateway.platforms.base import should_send_media_as_audio as _should_send_media_as_audio
            from gateway.run_notifications import _IMAGE_EXTS, _VIDEO_EXTS
            # Ledger every attachment before send (same bracket as run_notifications media delivery).
            # On ledger failure the bare send still runs so the file is not dropped.
            from gateway.platforms.base import SendResult as _SendResult
            from gateway.run import MessageEvent as _MessageEvent
            _bg_media_event = _MessageEvent(text="", source=source,
                                           ledger_message_id=_bg_message_ref or None)
            _bg_media_ledgered = isinstance(adapter, BasePlatformAdapter)
            for media_path, _is_voice in (media_files or []):
                _ext = os.path.splitext(media_path)[1].lower()
                if _should_send_media_as_audio(source.platform, _ext, _is_voice):
                    _kind, _sender, _key = "voice", adapter.send_voice, "audio_path"
                elif _ext in _VIDEO_EXTS:
                    _kind, _sender, _key = "video", adapter.send_video, "video_path"
                elif _ext in _IMAGE_EXTS:
                    _kind, _sender, _key = "image", adapter.send_image_file, "image_path"
                else:
                    _kind, _sender, _key = "document", adapter.send_document, "file_path"
                _oid = None
                if _bg_media_ledgered:
                    with suppress(Exception):
                        _oid = await adapter._record_media_obligation(
                            _bg_media_event, adapter, media_path, _kind)
                logger.info("[%s] Delivering /bg attachment (kind=%s file=%s)",
                            getattr(adapter, "name", "?"), _kind, media_path)
                try:
                    if _kind == "voice":
                        _res = await _sender(chat_id=source.chat_id, audio_path=media_path,
                                             metadata=_thread_metadata, is_voice=_is_voice)
                    else:
                        _res = await _sender(chat_id=source.chat_id, metadata=_thread_metadata,
                                             **{_key: media_path})
                except Exception as _media_err:
                    _res = _SendResult(success=False, error=str(_media_err))
                if _oid is not None:
                    with suppress(Exception):
                        await adapter._finalize_media_obligation(
                            _oid, _res, _bg_media_event, adapter)
                if not getattr(_res, "success", False):
                    logger.warning("[%s] /bg attachment failed (file=%s): %s",
                                   getattr(adapter, "name", "?"), media_path,
                                   getattr(_res, "error", ""))

        except Exception:
            logger.exception("Background task %s failed", task_id)
            # Automatic failure diagnostic (the task produced no requested result to deliver).
            from gateway.bot_peer_notices import automatic_notices_allowed
            with suppress(Exception):
                if automatic_notices_allowed(source):
                    await adapter.emit_warning(
                        source.chat_id,
                        t("gateway.background.failed", preview=_bg_prompt_preview(prompt)),
                        metadata=_thread_metadata, logical_platform=source.platform,
                    )
