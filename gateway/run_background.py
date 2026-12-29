"""Finite background tasks launched by the gateway /bg command."""

import asyncio
from contextlib import ExitStack, suppress
import logging
import os
from typing import Optional

from agent.i18n import t
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import BasePlatformAdapter
from gateway.session import SessionSource

logger = logging.getLogger("gateway.run")

# How long the "was cancelled" notice may hold up a shutdown.
_CANCEL_NOTICE_TIMEOUT = 5.0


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
            _checkpoint_agent_kwargs, _current_max_iterations, _float_env, _load_gateway_config,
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

        agent_holder: list = [None]
        _executor_task = None

        def _finalize_executor_task() -> None:
            """Best-effort: consume the worker future's eventual result.

            The gateway-owned worker thread can't be force-killed, so on
            inactivity-timeout or cancellation we interrupt the agent
            (signalling it to unwind) and attach this so the late
            result/exception is retrieved rather than surfacing as a
            "Future exception was never retrieved" warning once the
            interrupted worker finally returns.
            """
            task = _executor_task
            if task is None:
                return

            def _swallow(_t) -> None:
                if _t.cancelled():
                    return
                try:
                    _exc = _t.exception()
                except Exception:
                    return
                if _exc is not None:
                    logger.debug(
                        "Background task %s executor unwound after "
                        "timeout/cancellation: %s", task_id, _exc,
                    )

            if task.done():
                _swallow(task)
            else:
                task.add_done_callback(_swallow)

        cleanup = ExitStack()
        try:
            user_config = _load_gateway_config()
            model, runtime_kwargs = self._resolve_session_agent_runtime(source=source, user_config=user_config)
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
                agent_holder[0] = agent
                try:
                    return agent.run_conversation(user_message=enriched_prompt, task_id=task_id)
                finally:
                    self._cleanup_agent_resources(agent)

            # _float_env falls back to the default on a malformed/empty value
            # instead of raising and failing the whole background run.
            _bg_timeout_raw = _float_env("HERMES_AGENT_TIMEOUT", 1800)
            _bg_timeout = _bg_timeout_raw if _bg_timeout_raw > 0 else None
            _bg_warning_raw = _float_env("HERMES_AGENT_TIMEOUT_WARNING", 900)
            _bg_warning = _bg_warning_raw if _bg_warning_raw > 0 else None
            _bg_warning_fired = False
            _POLL_INTERVAL = _float_env("HERMES_BG_POLL_INTERVAL", 5.0)

            # Poll the gateway-owned executor with session contextvars preserved
            # (via _run_in_executor_with_context) instead of the default loop
            # executor — matches the non-background path. Wrap in a Task so we
            # can watch it for inactivity without blocking.
            _executor_task = asyncio.ensure_future(
                self._run_in_executor_with_context(run_sync)
            )

            _inactivity_timeout = False
            result = None
            while True:
                done, _ = await asyncio.wait({_executor_task}, timeout=_POLL_INTERVAL)
                if done:
                    result = _executor_task.result()
                    break
                if _bg_timeout is None:
                    continue
                _idle_secs = self._agent_activity_summary(agent_holder[0]).get(
                    "seconds_since_activity", 0.0)
                if (not _bg_warning_fired and _bg_warning is not None
                        and _idle_secs >= _bg_warning):
                    _bg_warning_fired = True
                    _elapsed_warn = int(_bg_warning // 60) or 1
                    with suppress(Exception):
                        await adapter.send(
                            source.chat_id,
                            f"⚠️ Background task {task_id}: no activity for "
                            f"{_elapsed_warn} min. Will time out soon if it "
                            f"remains idle.",
                            metadata=_thread_metadata,
                        )
                if _idle_secs >= _bg_timeout:
                    _inactivity_timeout = True
                    break

            if _inactivity_timeout:
                _timed_out_agent = agent_holder[0]
                _activity = self._agent_activity_summary(_timed_out_agent)
                _cur_tool = _activity.get("current_tool")
                _secs_ago = _activity.get("seconds_since_activity", 0)
                _timeout_mins = int(_bg_timeout // 60) or 1

                logger.error(
                    "Background task %s idle for %.0fs (timeout %.0fs) | tool=%s",
                    task_id, _secs_ago, _bg_timeout, _cur_tool or "none",
                )

                if _timed_out_agent and hasattr(_timed_out_agent, "interrupt"):
                    _timed_out_agent.interrupt("Execution timed out (inactivity)")

                # Detach and consume the still-running worker future so the
                # interrupted agent's eventual return isn't reported as an
                # unretrieved exception (thread can't be force-killed).
                _finalize_executor_task()

                _diag_parts = [
                    f"⏱️ Background task {task_id} timed out — no activity "
                    f"for {_timeout_mins} min.",
                ]
                if _cur_tool:
                    _diag_parts.append(f"Last active tool: `{_cur_tool}`.")
                _diag_parts.append("Use /background to retry with a different prompt.")

                await adapter.send(
                    source.chat_id, "\n".join(_diag_parts), metadata=_thread_metadata,
                )
                return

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
                from gateway.platforms.docker_media_paths import stage_docker_media
                media_files, _ = await stage_docker_media(media_files, [], cleanup)
                images, text_content = adapter.extract_images(response)
            if text_content:
                await adapter.send(chat_id=source.chat_id, content=header + text_content, metadata=_thread_metadata)
            elif not images and not media_files:
                await adapter.send(
                    chat_id=source.chat_id, content=header + t("gateway.background.no_response"), metadata=_thread_metadata,
                )
            for image_url, alt_text in (images or []):
                with suppress(Exception):
                    await adapter.send_image(
                        chat_id=source.chat_id, image_url=image_url, caption=alt_text, metadata=_thread_metadata,
                    )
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

        except asyncio.CancelledError:
            logger.warning("Background task %s cancelled (gateway shutdown?)", task_id)
            # Best-effort: interrupt the in-flight agent so provider/tool work
            # stops instead of running on past the cancelled awaiter, then
            # consume the worker future so its late return isn't reported as an
            # unretrieved exception during shutdown.
            _bg_agent = agent_holder[0]
            if _bg_agent is not None and hasattr(_bg_agent, "interrupt"):
                with suppress(Exception):
                    _bg_agent.interrupt("Background task cancelled (gateway shutdown)")
            _finalize_executor_task()
            # Best-effort and bounded, so that it cannot hold up a shutdown.
            with suppress(Exception):
                await asyncio.wait_for(adapter.send(
                    chat_id=source.chat_id,
                    content=f"⚠️ Background task {task_id} was cancelled (gateway restart or shutdown).",
                    metadata=_thread_metadata,
                ), timeout=_CANCEL_NOTICE_TIMEOUT)
            # Cleanup only: whoever cancelled this task still has to see it cancelled.
            raise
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
        finally:
            cleanup.close()
