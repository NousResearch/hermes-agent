"""Concurrent busy_input_mode task lifecycle for GatewayRunner.

Spawns independent AIAgent turns when ``display.busy_input_mode`` is ``"concurrent"``,
enforces ``display.max_concurrent_tasks``, tracks running agents for real worker
interruption on ``/stop`` and shutdown drain, and exposes status for ``/agents``.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from typing import Any, Dict, List

logger = logging.getLogger("gateway.run")

_CONCURRENT_ACK_COOLDOWN = 15.0
_CONCURRENT_DRAIN_INTERRUPT_GRACE = 2.0


class GatewayConcurrentMixin:
    """Mixin providing concurrent follow-up task execution, cancellation, and draining."""

    async def _spawn_concurrent_task(
        self, event: Any, session_key: str, adapter: Any
    ) -> bool:
        """Admit and spawn an independent concurrent agent task for *event*."""
        max_tasks = int(getattr(self, "_max_concurrent_tasks", 3) or 3)
        concurrent_tasks: Dict[str, List[asyncio.Task]] = self.__dict__.setdefault("_concurrent_tasks", {})
        concurrent_tasks_ts: Dict[str, Dict[str, float]] = self.__dict__.setdefault("_concurrent_tasks_ts", {})
        busy_ack_ts: Dict[str, float] = self.__dict__.setdefault("_busy_ack_ts", {})

        active_count = sum(len(tasks) for tasks in concurrent_tasks.values())
        thread_meta = (
            {"thread_id": event.source.thread_id}
            if getattr(event.source, "thread_id", None)
            else None
        )
        if active_count >= max_tasks:
            await adapter._send_with_retry(
                chat_id=event.source.chat_id,
                content=(
                    f"⚠️ 并发任务已满（{active_count}/{max_tasks}），"
                    f"请等待当前任务完成后再试"
                ),
                reply_to=event.message_id,
                metadata=thread_meta,
            )
            return True

        self._concurrent_counter = getattr(self, "_concurrent_counter", 0) + 1
        task_id = f"concurrent-{self._concurrent_counter}"
        logger.info(
            "[%s] Concurrent mode: spawning %s for session %s",
            getattr(adapter, "name", "gateway"),
            task_id,
            session_key,
        )
        concurrent_tasks_ts.setdefault(session_key, {})[task_id] = time.time()

        task = asyncio.create_task(
            self._run_concurrent_agent(event, session_key, task_id)
        )
        task.set_name(task_id)
        concurrent_tasks.setdefault(session_key, []).append(task)
        task.add_done_callback(
            lambda t, sk=session_key, tid=task_id: self._on_concurrent_done(t, sk, tid)
        )

        # Debounced acknowledgment
        now = time.time()
        last_ack = busy_ack_ts.get(session_key, 0.0)
        if now - last_ack >= _CONCURRENT_ACK_COOLDOWN:
            busy_ack_ts[session_key] = now
            total_active = sum(len(tasks) for tasks in concurrent_tasks.values())
            ack = (
                f"🔀 任务已启动 [{task_id}]（并发 {total_active}/{max_tasks}），完成后通知你"
            )
            await adapter._send_with_retry(
                chat_id=event.source.chat_id,
                content=ack,
                reply_to=event.message_id,
                metadata=thread_meta,
            )
        return True

    async def _run_concurrent_agent(
        self, event: Any, session_key: str, task_id: str
    ) -> None:
        """Run an independent agent for a concurrent task."""
        from gateway.run import (
            _current_max_iterations,
            _load_gateway_config,
            _platform_config_key,
        )
        from hermes_cli.tools_config import _get_platform_tools
        from run_agent import AIAgent

        adapter = self._delivery_adapter_for(event.source)
        if not adapter:
            return

        chat_id = event.source.chat_id
        thread_meta = (
            {"thread_id": event.source.thread_id}
            if getattr(event.source, "thread_id", None)
            else None
        )
        concurrent_agents: Dict[str, Any] = self.__dict__.setdefault("_concurrent_agents", {})

        agent = None
        try:
            message_text = await self._prepare_inbound_message_text(
                event=event,
                source=event.source,
                history=[],
            )
            if message_text is None:
                message_text = event.text or ""

            source = event.source
            model, runtime_kwargs = self._resolve_session_agent_runtime(
                source=source, session_key=session_key,
            )
            turn_route = self._resolve_turn_agent_config(
                message_text, model, runtime_kwargs,
            )

            concurrent_session_id = f"concurrent-{uuid.uuid4().hex[:8]}"
            max_iterations = _current_max_iterations()

            platform_key = _platform_config_key(source.platform)
            user_config = _load_gateway_config()
            enabled_toolsets = sorted(_get_platform_tools(user_config, platform_key))
            combined_ephemeral = getattr(self, "_ephemeral_system_prompt", "") or ""

            agent = AIAgent(
                model=turn_route["model"],
                **turn_route["runtime"],
                max_iterations=max_iterations,
                platform=source.platform.value if source.platform else "concurrent",
                session_id=concurrent_session_id,
                enabled_toolsets=enabled_toolsets,
                skip_memory=True,
                quiet_mode=True,
                ephemeral_system_prompt=combined_ephemeral or None,
            )

            # Store agent reference so cancel_concurrent_tasks() and shutdown
            # draining can call agent.interrupt() to stop the worker thread.
            concurrent_agents[task_id] = agent

            loop = asyncio.get_running_loop()
            logger.info(
                "[%s] %s: starting agent for %r",
                getattr(adapter, "name", "gateway"),
                task_id,
                (event.text or "")[:60],
            )
            executor = self._get_concurrent_executor()
            result = await loop.run_in_executor(
                executor,
                lambda: agent.run_conversation(user_message=message_text),
            )

            response = result.get("final_response", "") if isinstance(result, dict) else str(result)

            if response:
                media_files, response = adapter.extract_media(response)
                images, text_content = adapter.extract_images(response)
                text_content = text_content.replace("[[audio_as_voice]]", "").strip()
                text_content = re.sub(r"MEDIA:\s*\S+", "", text_content).strip()

                if images:
                    for image_url, alt_text in images:
                        try:
                            if hasattr(adapter, "send_image"):
                                await adapter.send_image(
                                    chat_id=chat_id,
                                    image_url=image_url,
                                    caption=alt_text,
                                    metadata=thread_meta,
                                )
                        except Exception:
                            logger.debug("Concurrent image delivery failed for %s", task_id, exc_info=True)

                for media_path, _is_voice in (media_files or []):
                    try:
                        if hasattr(adapter, "send_document"):
                            await adapter.send_document(
                                chat_id=chat_id,
                                file_path=media_path,
                                metadata=thread_meta,
                            )
                    except Exception:
                        logger.debug("Concurrent media delivery failed for %s", task_id, exc_info=True)

                if text_content:
                    header = f"✅ [{task_id}] 完成\n\n"
                    await adapter._send_with_retry(
                        chat_id=chat_id,
                        content=header + text_content,
                        metadata=thread_meta,
                    )
            else:
                await adapter._send_with_retry(
                    chat_id=chat_id,
                    content=f"⚠️ [{task_id}] 执行完成但无输出",
                    metadata=thread_meta,
                )

        except asyncio.CancelledError:
            logger.info("[%s] %s cancelled", getattr(adapter, "name", "gateway"), task_id)
            try:
                await adapter._send_with_retry(
                    chat_id=chat_id,
                    content=f"🚫 [{task_id}] 已取消",
                    metadata=thread_meta,
                )
            except Exception:
                pass
        except Exception as e:
            logger.error(
                "[%s] %s failed: %s",
                getattr(adapter, "name", "gateway"),
                task_id,
                e,
                exc_info=True,
            )
            try:
                await adapter._send_with_retry(
                    chat_id=chat_id,
                    content=f"❌ [{task_id}] 执行失败: {str(e)[:200]}",
                    metadata=thread_meta,
                )
            except Exception:
                pass
        finally:
            if agent is not None:
                try:
                    self._cleanup_agent_resources(agent)
                except Exception:
                    logger.debug("Concurrent agent cleanup failed for %s", task_id, exc_info=True)
            concurrent_agents.pop(task_id, None)

    def _on_concurrent_done(
        self, task: asyncio.Task, session_key: str, task_id: str = ""
    ) -> None:
        """Cleanup callback when a concurrent task finishes."""
        concurrent_tasks = getattr(self, "_concurrent_tasks", {})
        tasks = concurrent_tasks.get(session_key, [])
        if task in tasks:
            tasks.remove(task)
        if not tasks:
            concurrent_tasks.pop(session_key, None)

        concurrent_tasks_ts = getattr(self, "_concurrent_tasks_ts", {})
        if task_id and session_key in concurrent_tasks_ts:
            concurrent_tasks_ts[session_key].pop(task_id, None)
            if not concurrent_tasks_ts[session_key]:
                concurrent_tasks_ts.pop(session_key, None)

        if task.cancelled():
            return
        exc = task.exception()
        if exc:
            logger.warning("Concurrent task %s for %s raised: %s", task_id, session_key, exc)

    def _interrupt_concurrent_task(self, task: asyncio.Task) -> None:
        """Cancel *task* AND interrupt its underlying AIAgent worker thread."""
        task.cancel()
        task_id = task.get_name()
        agent = getattr(self, "_concurrent_agents", {}).get(task_id)
        if agent is not None:
            try:
                agent.interrupt()
            except Exception:
                logger.debug("Failed to interrupt concurrent agent %s", task_id, exc_info=True)

    def cancel_concurrent_tasks(self, session_key: str) -> int:
        """Cancel all concurrent tasks for *session_key*. Returns count cancelled."""
        tasks = getattr(self, "_concurrent_tasks", {}).get(session_key, [])
        cancelled = 0
        for task in tasks:
            if not task.done():
                self._interrupt_concurrent_task(task)
                cancelled += 1
        if cancelled:
            logger.info(
                "Cancelled %d concurrent task(s) for session %s",
                cancelled,
                session_key,
            )
        return cancelled

    def cancel_all_concurrent_tasks(self) -> int:
        """Cancel all concurrent tasks across all sessions. Returns count."""
        total = 0
        for session_key in list(getattr(self, "_concurrent_tasks", {})):
            total += self.cancel_concurrent_tasks(session_key)
        return total

    async def _drain_concurrent_tasks(self, timeout: float) -> bool:
        """Wait for all concurrent tasks to finish or timeout.

        On timeout, interrupts each remaining task's underlying AIAgent (matching
        ``cancel_concurrent_tasks()``), cancels the asyncio wrappers, and waits
        for the concurrent executor workers to unwind.

        Returns True if all tasks finished within *timeout*, False on timeout.
        """
        concurrent_tasks = getattr(self, "_concurrent_tasks", {})
        all_tasks = [
            task
            for tasks in concurrent_tasks.values()
            for task in tasks
            if not task.done()
        ]
        if not all_tasks:
            return True

        logger.info("Draining %d concurrent task(s) (timeout=%.1fs)...", len(all_tasks), timeout)
        try:
            await asyncio.wait(all_tasks, timeout=timeout)
        except Exception:
            pass

        remaining = [t for t in all_tasks if not t.done()]
        if remaining:
            logger.warning(
                "Timed out waiting for %d concurrent task(s); interrupting and cancelling.",
                len(remaining),
            )
            for task in remaining:
                self._interrupt_concurrent_task(task)
            try:
                await asyncio.wait(remaining, timeout=_CONCURRENT_DRAIN_INTERRUPT_GRACE)
            except Exception:
                pass
            if hasattr(self, "_shutdown_concurrent_executor"):
                await asyncio.to_thread(
                    self._shutdown_concurrent_executor, _CONCURRENT_DRAIN_INTERRUPT_GRACE
                )
            return False
        return True

    def get_concurrent_task_info(self) -> Dict[str, Any]:
        """Return info about active concurrent tasks for status display."""
        now = time.time()
        info: Dict[str, Any] = {}
        concurrent_tasks_ts = getattr(self, "_concurrent_tasks_ts", {})
        for session_key, tasks in getattr(self, "_concurrent_tasks", {}).items():
            active = [t for t in tasks if not t.done()]
            if active:
                ts_map = concurrent_tasks_ts.get(session_key, {})
                task_details = []
                for t in active:
                    tid = t.get_name()
                    started = ts_map.get(tid, 0)
                    elapsed = round(now - started, 1) if started else None
                    task_details.append({
                        "task_id": tid,
                        "elapsed_seconds": elapsed,
                    })
                info[session_key] = {
                    "count": len(active),
                    "tasks": task_details,
                }
        return info
