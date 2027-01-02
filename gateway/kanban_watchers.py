"""Kanban board watcher methods for GatewayRunner.

Background loops that subscribe to kanban boards, deliver notifications and
artifacts, and drive the multi-agent dispatcher. They use only ``self`` state,
so they live on a mixin ``GatewayRunner`` inherits. Per-tick work lives in
``kanban_watchers_notifier`` / ``kanban_watchers_dispatcher``; shared plumbing
in ``kanban_watchers_common``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path
from typing import Any, Optional

from gateway.kanban_watchers_common import (
    _acquire_singleton_lock,
    _kanban_dispatch_allowed,
    _release_singleton_lock,
    _resolve_auto_decompose_settings,
    _gc_retention_days,
    _to_thread_process_service,
    logger,
)
from gateway.kanban_watchers_notifier import _KanbanNotification, _notifier_collect
from gateway.kanban_watchers_dispatcher import (
    _KanbanDispatcher,
    _log_spawn_results,
    _resolve_dispatcher_settings,
)
from gateway.run_common import interruptible_sleep

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".3gp"}
_GC_INTERVAL_SECONDS = 3600.0
_HEALTH_WINDOW = 6
# Consecutive stuck ticks before the one-shot chat alert to the owner's home channel.
_STUCK_ALERT_TICKS = 10


def _stuck_alert_ticks(kanban_cfg: dict) -> int:
    """``kanban.stuck_alert_ticks`` (default 10), never below the health window."""
    raw = kanban_cfg.get("stuck_alert_ticks", _STUCK_ALERT_TICKS)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = _STUCK_ALERT_TICKS
    return max(value, _HEALTH_WINDOW)


def _kanban_stuck_message(*, bad_ticks: int, interval: float, max_spawn: Any,
                          held: str = "", healed: str = "") -> str:
    """One concise notice for the owner: what is stuck, why, what to do about it."""
    minutes = max(1, int(round(bad_ticks * max(interval, 1.0) / 60.0)))
    if healed:
        why = f"kanban.max_spawn was 0 and was restored automatically ({healed})."
    elif held:
        why = f"{held}."
    elif max_spawn == 0:
        why = "kanban.max_spawn is 0 (spawns disabled)."
    else:
        why = "no worker was spawned (check the assignee profiles: venv, PATH, credentials)."
    return (
        "Kanban queue stuck: ready work waited "
        f"{bad_ticks} dispatcher ticks (~{minutes} min) with no worker started.\n"
        f"Why: {why}\n"
        "Check: run `hermes kanban doctor` (add `--fix` to clear a frozen spawn cap or expired pause)."
    )


def _heal_frozen_max_spawn(dispatcher: Any, bad_ticks: int) -> Optional[str]:
    """Restore a frozen ``kanban.max_spawn: 0`` to the last good value (once per incident).

    Returns the log line when a restore was written, None when there was
    nothing to restore or the config write failed. The next tick's
    ``refresh_caps`` picks the restored value up, so spawns resume without a
    restart. Only a real ``0`` is touched: a lease pause is never "healed".
    """
    settings = dispatcher.settings
    if dispatcher.paused_by_lease or settings.max_spawn != 0:
        return None
    try:
        from hermes_cli import kanban_pause as _pause
        restored = _pause.recover_max_spawn(dispatcher.last_good_max_spawn)
    except Exception as exc:
        logger.warning("kanban dispatcher self-heal: could not restore kanban.max_spawn (%s)", exc)
        return None
    logger.warning(
        "kanban dispatcher self-heal: ready queue stuck for %d ticks with kanban.max_spawn=0; "
        "restored %s (revert: hermes config set kanban.max_spawn 0)",
        bad_ticks, restored,
    )
    return restored


class GatewayKanbanWatchersMixin:
    """Kanban watcher / notifier / dispatcher loops for GatewayRunner."""

    def _owns_kanban_dispatcher_lock(self) -> bool:
        return getattr(self, "_kanban_dispatcher_lock_handle", None) is not None

    def _release_kanban_dispatcher_lock(self) -> None:
        """Clear notifier-visible ownership before releasing the OS lock."""
        handle = getattr(self, "_kanban_dispatcher_lock_handle", None)
        self._kanban_dispatcher_lock_handle = None
        _release_singleton_lock(handle)

    async def _sleep_between_ticks(self, interval: float) -> None:
        """Sleep *interval* (floored to 1s); stop() ends it at once."""
        await interruptible_sleep(self, max(interval, 1.0))

    async def _kanban_alert_stuck(self, message: str) -> None:
        """Send one stuck-queue notice to every served profile's home channel.

        The destination follows the gateway's normal home-channel config
        (``<platform>.home_channel``), so no per-install recipient is baked in.
        Delivery is best effort; a failure is logged, never raised.
        """
        try:
            targets = list(self._served_home_channel_transports())
        except Exception:
            targets = []
        if not targets:
            logger.warning(
                "kanban dispatcher stuck: no home channel is configured, so no chat alert was sent: %s",
                message.replace("\n", " | "),
            )
            return
        sent = 0
        for _profile, platform, _cfg, home, transport in targets:
            try:
                if await self._send_home_channel_message(
                        platform, home, transport, message,
                        "Kanban stuck-queue alert failed for %s:%s: %s"):
                    sent += 1
            except Exception:
                logger.exception("kanban dispatcher stuck: alert delivery failed on %s", platform)
        logger.info("kanban dispatcher stuck: alert sent to %d of %d home channel(s)",
                    sent, len(targets))

    async def _kanban_notifier_watcher(self, interval: float = 5.0) -> None:
        """Poll ``kanban_notify_subs`` and deliver terminal events to users.

        Per subscription, claims ``task_events`` newer than the stored cursor
        (kinds in TERMINAL_KINDS), sends one message per event, then advances
        the cursor. The subscription is removed only when the task is
        ``archived``: ``done`` is reversible, so the cursor — not unsubscribing
        — is the dedup mechanism (unsub-on-terminal dropped users when the
        dispatcher respawned a crashed task). All SQLite work runs in a thread;
        one tick's failure never stops the next.
        """
        try:
            from hermes_cli.config import load_config as _load_config

            cfg = _load_config()
            kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
        except Exception as exc:
            logger.warning("kanban notifier: cannot load config (%s); continuing enabled", exc)
            kanban_cfg = {}
        if not kanban_cfg.get("notify_in_gateway", True):
            logger.info("kanban notifier: disabled via config kanban.notify_in_gateway=false")
            return

        from gateway.config import Platform as _Platform
        try:
            from hermes_cli import kanban_db as _kb
        except Exception:
            logger.warning("kanban notifier: kanban_db not importable; notifier disabled")
            return

        sub_fail_counts: dict[tuple, int] = getattr(self, "_kanban_sub_fail_counts", {})
        self._kanban_sub_fail_counts = sub_fail_counts
        notifier_profile = getattr(self, "_kanban_notifier_profile", None) or self._active_profile_name()
        self._kanban_notifier_profile = notifier_profile

        # Initial delay so the gateway can finish wiring adapters.
        await asyncio.sleep(5)

        # Stale done-sub GC: subs survive ``done``, so boards that never
        # archive would accumulate rows scanned every tick. One DELETE per
        # board, at startup (0 → first tick) and at most hourly.
        _gc_next_at = 0.0

        while self._running:
            try:
                _gc_due = time.monotonic() >= _gc_next_at
                _retention = 30
                if _gc_due:
                    _gc_next_at = time.monotonic() + _GC_INTERVAL_SECONDS
                    _retention = _gc_retention_days()

                deliveries = await asyncio.to_thread(
                    _notifier_collect, self, _kb,
                    notifier_profile=notifier_profile, gc_due=_gc_due, gc_retention_days=_retention,
                )
                for d in deliveries:
                    await _KanbanNotification(
                        self, d, platform_cls=_Platform, sub_fail_counts=sub_fail_counts,
                    ).deliver()
            except Exception as exc:
                logger.warning("kanban notifier tick failed: %s", exc)
            await self._sleep_between_ticks(interval)

    def _kanban_sub_op(self, board: Optional[str], op: str, sub: dict, **extra: Any) -> None:
        """Sync helper (runs in to_thread): call ``kanban_db_notify.<op>`` for one subscription on its board."""
        from hermes_cli import kanban_db as _kb
        from hermes_cli import kanban_db_connect as _kbc
        from hermes_cli import kanban_db_notify as _kbn
        # Cursor writes are machine flow: the sub's board slug must resolve
        # through the env pin on a dispatcher-pinned box (same as the notifier
        # tick), or advance/rewind land on a per-slug DB the notifier never
        # reads and cursors silently reset.
        with _kb.pin_first_board_resolution():
            conn = _kbc.connect(board=board)
            try:
                getattr(_kbn, op)(
                    conn, task_id=sub["task_id"], platform=sub["platform"], chat_id=sub["chat_id"],
                    thread_id=sub.get("thread_id") or "", **extra,
                )
            finally:
                conn.close()

    def _kanban_advance(self, sub: dict, cursor: int, board: Optional[str] = None) -> None:
        self._kanban_sub_op(board, "advance_notify_cursor", sub, new_cursor=cursor)

    def _kanban_unsub(self, sub: dict, board: Optional[str] = None) -> None:
        self._kanban_sub_op(board, "remove_notify_sub", sub)

    def _kanban_rewind(self, sub: dict, claimed_cursor: int, old_cursor: int, board: Optional[str] = None) -> None:
        """Undo a claimed notification cursor after send failure."""
        self._kanban_sub_op(board, "rewind_notify_cursor", sub, claimed_cursor=claimed_cursor, old_cursor=old_cursor)

    async def _deliver_kanban_artifacts(self, *, adapter, chat_id: str, metadata: dict, event_payload: Optional[dict], task) -> None:
        """Upload artifact files referenced by a completed kanban task.

        Sources, in priority order: ``event_payload['artifacts']``,
        ``event_payload['summary']``, then ``task.result`` (legacy). Paths are
        deduplicated, missing files are skipped (may be mentioned for
        reference only), and upload errors are logged, never raised.
        """
        raw_paths: list[str] = []
        prose_paths: list[str] = []
        if isinstance(event_payload, dict):
            raw = event_payload.get("artifacts")
            if isinstance(raw, (list, tuple)):
                raw_paths += [item for item in raw if isinstance(item, str)]
            summary = event_payload.get("summary")
            if isinstance(summary, str) and summary:
                prose_paths += adapter.extract_local_files(summary)[0]
        if task is not None and getattr(task, "result", None):
            prose_paths += adapter.extract_local_files(str(task.result))[0]
        # A staged copy and the scratch original it was copied from are the
        # same deliverable; on a review handoff the original still exists, so
        # prose mentions of it must not upload the file a second time.
        staged_names = {os.path.basename(p) for p in raw_paths}
        raw_paths += [p for p in prose_paths if os.path.basename(p) not in staged_names]
        candidates: list[str] = []
        for path in raw_paths:
            expanded = os.path.expanduser(path) if path else ""
            if expanded and expanded not in candidates and os.path.isfile(expanded):
                candidates.append(expanded)
        if not candidates:
            return

        from gateway.platforms.base import BasePlatformAdapter
        candidates = BasePlatformAdapter.filter_local_delivery_paths(candidates)
        if not candidates:
            return

        from urllib.parse import quote as _quote
        from gateway.platforms.docker_media_paths import stage_docker_media

        async with contextlib.AsyncExitStack() as cleanup:
            _, candidates = await stage_docker_media([], candidates, cleanup)
            # Images ride one send_multiple_images call (batch uploads on Signal/Slack).
            image_paths = [p for p in candidates if Path(p).suffix.lower() in _IMAGE_EXTS]
            other_paths = [p for p in candidates if Path(p).suffix.lower() not in _IMAGE_EXTS]
            if image_paths:
                try:
                    batch = [(f"file://{_quote(p)}", "") for p in image_paths]
                    await adapter.send_multiple_images(chat_id=chat_id, images=batch, metadata=metadata)
                except Exception as exc:
                    logger.warning("kanban notifier: image batch upload failed: %s", exc)
            for path in other_paths:
                try:
                    if Path(path).suffix.lower() in _VIDEO_EXTS:
                        await adapter.send_video(chat_id=chat_id, video_path=path, metadata=metadata)
                    else:
                        await adapter.send_document(chat_id=chat_id, file_path=path, metadata=metadata)
                except Exception as exc:
                    logger.warning("kanban notifier: artifact upload (%s) failed: %s", path, exc)

    def _kanban_dispatcher_boot(self) -> Optional[tuple]:
        """Resolve config, kanban_db and the singleton lock; None when the dispatcher must not run.

        Config is read once at boot (restart to apply), except the auto-decompose
        toggle and the concurrency caps, which are re-read every tick. The env var is an escape hatch to
        disable without editing YAML.
        """
        try:
            from hermes_cli.config import load_config as _load_config
        except Exception:
            logger.warning("kanban dispatcher: config loader unavailable; disabled")
            return None
        env_override = os.environ.get("HERMES_KANBAN_DISPATCH_IN_GATEWAY", "").strip().lower()
        if env_override in {"0", "false", "no", "off"}:
            logger.info("kanban dispatcher: disabled via HERMES_KANBAN_DISPATCH_IN_GATEWAY env")
            return None
        try:
            cfg = _load_config()
        except Exception as exc:
            logger.warning("kanban dispatcher: cannot load config (%s); disabled", exc)
            return None
        kanban_cfg = cfg.get("kanban", {}) if isinstance(cfg, dict) else {}
        if not kanban_cfg.get("dispatch_in_gateway", True):
            logger.info("kanban dispatcher: disabled via config kanban.dispatch_in_gateway=false")
            return None
        try:
            from hermes_cli import kanban_db as _kb
        except Exception:
            logger.warning("kanban dispatcher: kanban_db not importable; dispatcher disabled")
            return None

        # Single-dispatcher backstop (see _acquire_singleton_lock). The lock
        # lives at the machine-global kanban root, so it serialises ALL gateways.
        self._kanban_dispatcher_lock_handle = None
        _lock_path = _kb.kanban_home() / "kanban" / ".dispatcher.lock"
        _lock_handle, _lock_state = _acquire_singleton_lock(_lock_path)
        if _lock_state == "contended":
            logger.info("kanban dispatcher: another gateway already holds the dispatcher "
                        "lock (%s); this gateway will NOT dispatch.", _lock_path)
            return None
        if _lock_state == "held":
            self._kanban_dispatcher_lock_handle = _lock_handle  # hold for process lifetime
            logger.info("kanban dispatcher: holding singleton dispatcher lock (%s)", _lock_path)
        else:
            logger.warning("kanban dispatcher: advisory lock unavailable at %s; proceeding "
                           "on config control alone.", _lock_path)
        return _load_config, _kb, kanban_cfg

    async def _kanban_dispatcher_watcher(self) -> None:
        """Embedded kanban dispatcher — one tick every `dispatch_interval_seconds`.

        Gated by `kanban.dispatch_in_gateway` (default True); when false the
        loop exits and an external `hermes kanban daemon` is expected. Each
        tick runs :func:`kanban_db_dispatch.dispatch_once` in a thread; one tick's
        failure never stops the next. Shutdown: ``self._running`` is checked
        between ticks and the in-flight ``to_thread`` returns on its own.
        """
        boot = self._kanban_dispatcher_boot()
        if boot is None:
            return
        _load_config, _kb, kanban_cfg = boot
        settings = _resolve_dispatcher_settings(kanban_cfg, _kb)
        interval = settings.interval

        # Initial delay so adapters are wired before workers spawn (matches the notifier).
        await asyncio.sleep(5)

        # Health telemetry (mirrors `_cmd_daemon`): warn when the ready queue
        # is non-empty but spawns are 0 for N consecutive ticks — usually a
        # broken PATH, missing venv, or credential loss.
        bad_ticks = 0
        last_warn_at = 0
        results: Optional[list] = None
        dispatcher = _KanbanDispatcher(_kb, settings)
        alert_ticks = _stuck_alert_ticks(kanban_cfg)
        # One alert and one self-heal per stuck incident; re-armed once work moves.
        stuck_alerted = False
        stuck_healed = False
        stuck_healed_note = ""

        try:
            from hermes_cli import kanban_pause as _pause
        except Exception:  # pragma: no cover - ships with the CLI
            _pause = None

        def _status(fields: dict) -> None:
            if _pause is not None:
                _pause.write_status(**fields)

        logger.info("kanban dispatcher: embedded in gateway (interval=%.1fs, stuck_alert_ticks=%d)",
                    interval, alert_ticks)
        while self._running:
            try:
                # Reap zombies before per-board work so a board DB failure
                # cannot block cleanup of unrelated workers.
                from hermes_cli import kanban_db_dispatch as _kbd
                pids = await _to_thread_process_service(_kbd.reap_worker_zombies)
                if pids:
                    logger.info("kanban dispatcher: reaped %d zombie worker(s), pids=%s", len(pids), pids)
            except Exception:
                logger.exception("kanban dispatcher: zombie reaper failed")

            try:
                ready_pending = False
                any_spawned = False
                # Emergency stop (`hermes pause`): no auto-decompose or
                # dispatch while paused; running workers finish naturally.
                if not _kanban_dispatch_allowed():
                    bad_ticks = 0
                else:
                    # Re-read the auto-decompose toggle live so disabling it
                    # takes effect on the next tick, not on restart.
                    _ad_enabled, _ad_per_tick = _resolve_auto_decompose_settings(_load_config)
                    # Same agreement for the concurrency caps — an edit to
                    # kanban.max_in_progress must apply without a restart, which
                    # is what strands in-flight workers.
                    await _to_thread_process_service(dispatcher.refresh_caps, _load_config)
                    # The pause lease is read every tick: an active lease holds
                    # spawns without touching config; an expired one is dropped here.
                    await _to_thread_process_service(dispatcher.refresh_pause_lease)
                    # See #49638. No automatic triage breakdown while held.
                    if _ad_enabled and not dispatcher.paused_by_lease:
                        await _to_thread_process_service(dispatcher.auto_decompose_tick, _ad_per_tick)
                    results = await _to_thread_process_service(dispatcher.tick_once)
                    any_spawned = _log_spawn_results(results)
                    ready_pending = await _to_thread_process_service(dispatcher.ready_nonempty)
                    if dispatcher.paused_by_lease:
                        # Held on purpose for a bounded time: not a stuck queue.
                        bad_ticks = 0
                    else:
                        bad_ticks = bad_ticks + 1 if ready_pending and not any_spawned else 0
                if any_spawned or not ready_pending:
                    stuck_alerted = False
                    stuck_healed = False
                    stuck_healed_note = ""
                now = int(time.time())
                if bad_ticks >= _HEALTH_WINDOW:
                    held = _kbd.describe_suppression(res for _slug, res in (results or []))
                    healed = ""
                    if not stuck_healed and not dispatcher.paused_by_lease \
                            and dispatcher.settings.max_spawn == 0:
                        healed = await _to_thread_process_service(
                            _heal_frozen_max_spawn, dispatcher, bad_ticks)
                        if healed:
                            stuck_healed = True
                            stuck_healed_note = healed
                    if not stuck_alerted and bad_ticks >= alert_ticks:
                        stuck_alerted = True
                        await self._kanban_alert_stuck(_kanban_stuck_message(
                            bad_ticks=bad_ticks, interval=interval,
                            max_spawn=dispatcher.settings.max_spawn, held=held,
                            healed=healed or stuck_healed_note))
                    if now - last_warn_at >= 300:
                        logger.warning(
                            "kanban dispatcher stuck: ready queue non-empty for "
                            "%d consecutive ticks but 0 workers spawned.%s%s Check "
                            "profile health (venv, PATH, credentials) and "
                            "`hermes kanban doctor`.",
                            bad_ticks, f" Last tick held back: {held}." if held else "",
                            f" Self-heal: {healed}." if healed else "",
                        )
                        last_warn_at = now
                await _to_thread_process_service(_status, {
                    "dispatcher_pid": os.getpid(),
                    "max_spawn": dispatcher.settings.max_spawn,
                    "last_good_max_spawn": dispatcher.last_good_max_spawn,
                    "paused_by_lease": dispatcher.paused_by_lease,
                    "pause_until": dispatcher._pause_until,
                    "bad_ticks": bad_ticks,
                    "stuck": bool(bad_ticks >= _HEALTH_WINDOW),
                    "ready_pending": ready_pending,
                    "spawned": any_spawned,
                    "interval_seconds": interval,
                })
            except asyncio.CancelledError:
                logger.debug("kanban dispatcher: cancelled")
                self._release_kanban_dispatcher_lock()
                raise
            except Exception:
                logger.exception("kanban dispatcher: unexpected watcher error")

            await self._sleep_between_ticks(interval)

        self._release_kanban_dispatcher_lock()
