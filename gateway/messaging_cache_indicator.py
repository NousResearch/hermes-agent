"""Opt-in, observational messaging cache indicator. Never changes the agent or warms a cache.

Session metadata is the outbox: claim a send BEFORE network I/O. An ambiguous send is not
retried, including after restart. Edits are idempotent and retried with a bounded backoff.
The existing session identity selects the delivery bot; a reset starts with the feature off.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import UTC, datetime

from agent.i18n import t
from gateway.session_identity import transport_profile_of
from gateway.session_usage import safe_warm_until

logger = logging.getLogger(__name__)
PREFIX = "prompt_cache_indicator:"
MAX_WATCHERS = 128
POLL_SECONDS = 10
EDIT_INTERVAL = 30
IO_TIMEOUT = 10


def metadata_key(source):
    # A session key can be shared by different receiving bots or topic/user policies.
    import json
    return PREFIX + json.dumps([transport_profile_of(source), source.platform.value,
                               str(source.chat_id), str(source.thread_id or "")], separators=(",", ":"))


def snapshot(agent, now):
    value = safe_warm_until(agent)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return "unknown", None
    return ("live" if value > now else "cold"), value


def clock(value):
    try:
        return datetime.fromtimestamp(value, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    except (ValueError, OverflowError, OSError):
        return t("gateway.cache_indicator.unknown_time")


def render(state, deadline, now):
    status = t(f"gateway.cache_indicator.{state}")
    end = clock(deadline) if deadline else t("gateway.cache_indicator.unknown_time")
    return t("gateway.cache_indicator.status", status=status, deadline=end, updated=clock(now))


async def _once(operation):
    try:
        return await asyncio.wait_for(operation, IO_TIMEOUT)
    except Exception:
        logger.debug("Cache indicator delivery uncertain", exc_info=True)
        from gateway.platforms.base import SendResult
        return SendResult(False, error_kind="unknown")


class Indicator:
    """One serialized watcher per (canonical session key, receiving bot, chat, topic)."""

    def __init__(self, runner, source, session_key, state):
        self.runner, self.source, self.key = runner, source, session_key
        self.sid = runner.session_store.peek_session_id(session_key)
        self.slot = metadata_key(source)
        self.state = dict(state)
        self.task: asyncio.Task | None = None
        self.lock = asyncio.Lock()
        attempt = self.state.get("last_attempt_at", 0)
        cooldown = attempt + EDIT_INTERVAL if isinstance(attempt, (int, float)) else 0.0
        retry_at = self.state.get("next_edit", cooldown)
        self.next_edit = retry_at if isinstance(retry_at, (int, float)) and math.isfinite(retry_at) else cooldown
        failures = self.state.get("failures", 0)
        self.failures = min(2, max(0, failures)) if isinstance(failures, int) else 0

    def current(self):
        return self.runner.session_store.peek_session_id(self.key) == self.sid

    async def save(self):
        if not self.current():
            return False
        self.state.update(next_edit=self.next_edit, failures=self.failures)
        write = asyncio.create_task(asyncio.to_thread(
            self.runner.session_store.set_session_metadata, self.key, self.slot,
            dict(self.state), expected_session_id=self.sid))
        try:
            await asyncio.shield(write)
        except asyncio.CancelledError:
            # /off must wait for a claimed write to settle before persisting its newer setting.
            await write
            raise
        return self.current()

    def observation(self, now):
        agent = self.runner._resident_agent_for(self.key)
        status, deadline = snapshot(agent, now)
        if agent is None and self.state.get("last"):
            previous = self.state["last"]
            deadline = previous[1] if len(previous) == 2 else None
        return status, deadline

    async def claim(self, observation, previous, now):
        cooldown = self.next_edit
        self.state["last_attempt_at"] = now
        self.next_edit = now + EDIT_INTERVAL
        if not await self.save():
            return False
        # Persistence yields to turns. Release an unsent stale claim so the next
        # real transition is not consumed and an initial pin can still be created.
        if self.observation(time.time()) != observation:
            self.state = previous
            self.next_edit = cooldown
            await self.save()
            return False
        return True

    async def tick(self):
        async with self.lock:
            async with self.runner._async_profile_scope_for_source(self.source):
                if self.current():
                    await self._tick()

    async def _tick(self):
        now = time.time()
        agent = self.runner._resident_agent_for(self.key)
        status, deadline = self.observation(now)
        mode = self.state.get("mode", "off")
        if mode == "off":
            return
        # No resident agent means no current cache observation. Notifications remain quiet;
        # an existing pin can say unknown while retaining its dated expected expiry.
        if agent is None and self.state.get("last"):
            if mode != "pinned" or not self.state.get("message_id"):
                return
        adapter = self.runner._delivery_adapter_for(self.source)
        if adapter is None:
            return
        pinned = mode == "pinned" and getattr(adapter, "supports_message_pinning", False) is True
        if agent is None and self.state.get("last") and not pinned:
            return
        if mode == "pinned" and not pinned:
            self.state.update(mode="notify", fallback_reason="unsupported")
            await self.save()
        marker = [status, deadline] if pinned else [status]
        if pinned and self.state.get("claimed") and not self.state.get("message_id"):
            # Crash/timeout after send, before recording the id: cannot safely create another pin.
            self.state.update(mode="notify", last=[status])
            await self.save()
            return
        if marker == self.state.get("last") or now < self.next_edit:
            return
        previous = dict(self.state)
        text = render(status, deadline, now)
        if self.state.get("fallback_reason") and not self.state.get("reason_reported"):
            self.state["reason_reported"] = True
            text += "\n" + t("gateway.cache_indicator.fallback", reason=self.state["fallback_reason"])
        if pinned and self.state.get("message_id"):
            await self._edit(adapter, marker, text, now, (status, deadline), previous)
            return
        self.state["last"] = marker
        if pinned:
            self.state["claimed"] = True
        if not await self.claim((status, deadline), previous, now):
            return
        result = await _once(adapter.send(
            str(self.source.chat_id), text,
            metadata={**(self.runner._thread_metadata_for_source(self.source) or {}), "_interim_send": True}))
        self.next_edit = now + EDIT_INTERVAL
        if not pinned:
            return  # At-most-once per transition; unknown delivery is not a safe retry.
        if not result.success or not result.message_id:
            self.state.update(mode="notify", last=[status])
            await self.save()
            return
        self.state["message_id"] = str(result.message_id)
        # Commit the id before pinning. A pin failure must never result in a second send.
        if not await self.save():
            return
        result = await _once(adapter.pin_message(str(self.source.chat_id), str(result.message_id)))
        if not result.success:
            self.state.update(mode="notify", last=[status], fallback_reason="pin unavailable", reason_reported=True)
            if await self.save() and self.observation(time.time()) == (status, deadline):
                # A known message id permits an explanation without another notification.
                await _once(adapter.edit_message(
                    str(self.source.chat_id), self.state["message_id"],
                    text + "\n" + t("gateway.cache_indicator.fallback", reason="pin unavailable"),
                    finalize=True))

    async def _edit(self, adapter, marker, text, now, observation, previous):
        if not await self.claim(observation, previous, now):
            return
        try:
            result = await asyncio.wait_for(adapter.edit_message(
                str(self.source.chat_id), self.state["message_id"], text, finalize=True), IO_TIMEOUT)
        except Exception:
            logger.debug("Cache indicator edit failed", exc_info=True)
            from gateway.platforms.base import SendResult
            result = SendResult(False, error_kind="transient")
        self.next_edit = now + EDIT_INTERVAL
        if result.success:
            self.failures = 0
            self.state["last"] = marker
            await self.save()
        elif (result.retryable or result.error_kind in {"transient", "rate_limited"}) and self.failures < 2:
            self.failures += 1
            retry = result.retry_after
            retry = retry if isinstance(retry, (int, float)) and math.isfinite(retry) else 0
            self.next_edit = now + max(min(300, EDIT_INTERVAL * 2 ** self.failures), retry)
            await self.save()
        else:
            # Unknown edits may have landed: do not duplicate their transition. A definite
            # rejection, however, must not silently consume a new cold/live warning.
            previous = self.state.get("last", [])[:1]
            self.state.update(mode="notify", fallback_reason="message update unavailable")
            if result.error_kind not in {"forbidden", "not_found"}:
                self.state["last"] = marker[:1]
            else:
                self.state["last"] = previous
            if result.error_kind in {"forbidden", "not_found"} and previous != marker[:1]:
                self.next_edit = now
            await self.save()
            if result.error_kind in {"forbidden", "not_found"} and previous != marker[:1]:
                await self._tick()

    async def run(self):
        try:
            while self.current():
                await asyncio.sleep(POLL_SECONDS)
                try:
                    await self.tick()
                except Exception:
                    self.failures += 1
                    logger.debug("Cache indicator update failed", exc_info=True)
                    if self.failures >= 3:
                        return
        except asyncio.CancelledError:
            raise


def watchers(runner):
    if not hasattr(runner, "_messaging_cache_indicators"):
        runner._messaging_cache_indicators = {}
    return runner._messaging_cache_indicators


def spawn(runner, key, item):
    pool = watchers(runner)
    pool[key] = item
    item.task = asyncio.create_task(item.run(), name="messaging-cache-indicator")

    def finished(task):
        if pool.get(key) is item:
            pool.pop(key, None)
        if not task.cancelled() and task.exception() is not None:
            logger.debug("Cache indicator watcher failed", exc_info=task.exception())

    item.task.add_done_callback(finished)


async def configure(runner, event, args):
    if not hasattr(runner, "_messaging_cache_command_lock"):
        runner._messaging_cache_command_lock = asyncio.Lock()
    async with runner._messaging_cache_command_lock:
        try:
            return await _configure_locked(runner, event, args)
        except Exception:
            logger.debug("Cache indicator configuration failed", exc_info=True)
            return t("gateway.cache_indicator.unavailable")


async def _configure_locked(runner, event, args):
    if getattr(runner, "_messaging_cache_stopping", False) is True:
        return t("gateway.cache_indicator.unavailable")
    if len(args) != 2 or args[1] not in {"off", "notify", "pinned"}:
        return t("gateway.cache_indicator.help")
    source = event.source
    if source.chat_type != "dm" and not runner._resume_caller_is_admin(source):
        return t("gateway.cache_indicator.denied")
    key, slot = runner._session_key_for_source(source), metadata_key(source)
    pool = watchers(runner)
    pool_key = (key, slot)
    old = pool.pop(pool_key, None)
    if old and old.task:
        old.task.cancel()
        await asyncio.gather(old.task, return_exceptions=True)
    async with runner._async_profile_scope_for_source(source):
        state = runner.session_store.get_session_metadata(key, slot, {})
        state = dict(state) if isinstance(state, dict) else {}
        if args[1] != "off" and len(pool) >= MAX_WATCHERS:
            return t("gateway.cache_indicator.capacity")
        item = Indicator(runner, source, key, state)
        item.state["mode"] = args[1]
        if not item.sid:
            return t("gateway.cache_indicator.no_session")
        if not await item.save():
            return t("gateway.cache_indicator.no_session")
        if args[1] == "off":
            return t("gateway.cache_indicator.configured", mode="off")
        pool[pool_key] = item
        try:
            await item.tick()
        except Exception:
            # In particular, ambiguous sends retain the pre-I/O claim. Never break /usage.
            logger.debug("Cache indicator initial update failed", exc_info=True)
        spawn(runner, pool_key, item)
        reply = t("gateway.cache_indicator.configured", mode=item.state["mode"])
        return reply


async def restore(runner):
    try:
        await _restore(runner)
    except Exception:
        logger.debug("Cache indicator restore failed", exc_info=True)


async def _restore(runner):
    """Restore only explicitly enabled CURRENT sessions, through the durable identity resolver."""
    if getattr(runner, "_messaging_cache_stopping", False) is True:
        return
    for entry in runner.session_store.list_sessions():
        if len(watchers(runner)) >= MAX_WATCHERS:
            break
        for slot, state in entry.metadata.items():
            if len(watchers(runner)) >= MAX_WATCHERS:
                return
            if not isinstance(state, dict) or state.get("mode") not in {"notify", "pinned"}:
                continue
            source = _slot_source(runner, entry, slot)
            if source is None:
                continue
            item = Indicator(runner, source, entry.session_key, state)
            pool_key = (entry.session_key, item.slot)
            if pool_key not in watchers(runner):
                spawn(runner, pool_key, item)


def _slot_source(runner, entry, slot):
    """Only durable slot addresses in the same canonical session may revive delivery."""
    import json
    from dataclasses import replace

    if not isinstance(slot, str) or not slot.startswith(PREFIX) or entry.origin is None:
        return None
    try:
        address = json.loads(slot[len(PREFIX):])
    except (ValueError, TypeError):
        return None
    if not isinstance(address, list) or len(address) != 4:
        return None
    transport, platform, chat, thread = address
    if (transport is not None and (not isinstance(transport, str) or not transport
                                  or transport.strip() != transport)):
        return None
    if platform != entry.origin.platform.value or chat != str(entry.origin.chat_id) or not isinstance(thread, str):
        return None
    origin = replace(entry.origin, thread_id=thread or None)
    source = runner._restored_source(replace(entry, origin=origin, transport_profile=transport))
    if source is None:
        return None
    if transport is not None and transport_profile_of(source) != transport:
        return None  # Never borrow a standalone/default credential for a named transport.
    if metadata_key(source) != slot or runner._session_key_for_source(source) != entry.session_key:
        return None
    return source


async def stop(runner):
    runner._messaging_cache_stopping = True
    lock = getattr(runner, "_messaging_cache_command_lock", None)
    if lock is not None:
        async with lock:
            await _stop(runner)
    else:
        await _stop(runner)


async def _stop(runner):
    pool = getattr(runner, "_messaging_cache_indicators", {})
    tasks = [item.task for item in pool.values() if item.task]
    pool.clear()
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)