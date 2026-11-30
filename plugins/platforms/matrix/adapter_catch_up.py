"""Opt-in Matrix startup replay; importing this module does not require mautrix."""
import json
import logging
import time
from asyncio import sleep
from os import replace

logger = logging.getLogger("plugins.platforms.matrix.adapter")


def persistent_sync_store(store_dir, user_id):
    """Create a MemorySyncStore that checkpoints before the adapter dispatches a batch."""
    from mautrix.client.state_store import MemorySyncStore

    class PersistentSyncStore(MemorySyncStore):
        """Checkpoint token and saved_at before dispatch, without blocking sync on I/O failure."""
        _checkpoint_failed = False
        _checkpoint_unlink_failed = False

        async def put_next_batch(self, token):
            if token == await self.get_next_batch():
                return
            path = store_dir / "sync_token.json"
            temporary = path.with_suffix(".tmp")
            try:
                temporary.write_text(json.dumps({
                    "user_id": user_id, "next_batch": token, "saved_at": time.time()}), encoding="utf-8")
                replace(temporary, path)
            except OSError:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    if not self._checkpoint_unlink_failed:
                        logger.error("Matrix: could not remove stale catch-up checkpoint %s; a restart may repeat up to 100 messages", path)
                    self._checkpoint_unlink_failed = True
                if not self._checkpoint_failed:
                    logger.warning("Matrix: could not save catch-up checkpoint %s; catch-up after a restart is skipped until a checkpoint is saved again", path)
                self._checkpoint_failed = True
            else:
                self._checkpoint_failed = False
                self._checkpoint_unlink_failed = False
            await super().put_next_batch(token)

    return PersistentSyncStore()


def load_since(store_dir, user_id):
    """Return the account's token and numeric saved_at, ignoring absent or invalid checkpoints."""
    try:
        data = json.loads((store_dir / "sync_token.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    token = data.get("next_batch") if isinstance(data, dict) and data.get("user_id") == user_id else None
    saved_at = data.get("saved_at") if isinstance(data, dict) else None
    if isinstance(token, str) and token and type(saved_at) in (int, float):
        return token, saved_at
    return None


def resolve_catch_up_window(extra) -> int:
    try:
        return max(0, min(86400, int(extra.get("catch_up_window_seconds", 0))))
    except (TypeError, ValueError, OverflowError):
        logger.warning("Matrix: invalid catch_up_window_seconds; using 0")
        return 0


def _joined_since_checkpoint(event, user_id, saved_at):
    return (event.get("type") == "m.room.member"
            and str(event.get("state_key", "")).strip().casefold() == user_id.strip().casefold()
            and event.get("content", {}).get("membership") == "join"
            and event.get("unsigned", {}).get("prev_content", {}).get("membership") != "join"
            and event.get("origin_server_ts", 0) / 1000 >= saved_at - 5)


def select_catch_up_ids(sync_data, startup_ts, window, cap=20, *, saved_at, user_id) -> set[str]:
    """Guard replay by window, saved_at, own-join rooms, and per-room/overall caps."""
    candidates = []
    limited = []
    overflow = False
    oldest = max(startup_ts - window, saved_at - 5)
    for room, data in sync_data.get("rooms", {}).get("join", {}).items():
        timeline = data.get("timeline", {})
        if timeline.get("limited"):
            limited.append(room)
        events = timeline.get("events", [])
        # The saved_at guards cover clock skew: a host behind skips more own-join
        # rooms; a host ahead rejects pre-checkpoint history at the per-event bound.
        if any(_joined_since_checkpoint(event, user_id, saved_at)
               for event in events + data.get("state", {}).get("events", [])):
            continue
        room_candidates = []
        for event in events:
            timestamp = event.get("origin_server_ts", 0) / 1000
            if (event.get("type") in ("m.room.message", "m.room.encrypted") and event.get("event_id")
                    and event.get("sender", "").strip().casefold() != user_id.strip().casefold()
                    and oldest <= timestamp < startup_ts - 5):
                room_candidates.append((timestamp, event["event_id"]))
        overflow = overflow or len(room_candidates) > cap
        candidates.extend(sorted(room_candidates, reverse=True)[:cap])
    if limited:
        logger.info("Matrix: limited catch-up timelines (gaps not recovered): %s", ", ".join(limited))
    if overflow or len(candidates) > 100:
        logger.info("Matrix: catch-up overflow; keeping newest %d per room and 100 overall", cap)
    return {event_id for _, event_id in sorted(candidates, reverse=True)[:100]}


_NO_GRACE_SKIPS = (0, 0.0, float("inf"))  # (count, oldest age, newest age) of startup-grace drops
_SINCE_SYNC_ATTEMPTS = 2  # a transient failure gets one retry before the saved cursor is given up
_RATE_LIMIT_DELAYS = (2, 4, 8)  # seconds; fits the 30 s connect budget (a timeout also keeps the cursor)


class CatchUpRateLimited(Exception):
    """The homeserver kept rate-limiting the catch-up sync: fail this connect so the reconnect retries it from
    the saved cursor (a tokenless fallback would advance past the offline messages)."""


def _rate_limited(exc: BaseException) -> bool:
    errcode = getattr(exc, "errcode", None)
    return getattr(exc, "http_status", None) == 429 or (
        isinstance(errcode, str) and errcode.upper() == "M_LIMIT_EXCEEDED")


def _cursor_rejected(exc: BaseException) -> bool:
    """A 4xx answer (unknown/expired ``since``) or a malformed response: the cursor is unusable. A 429 says
    nothing about the cursor and is never a rejection."""
    status = getattr(exc, "http_status", None)
    return isinstance(exc, ValueError) or (isinstance(status, int) and 400 <= status < 500 and not _rate_limited(exc))


class MatrixCatchUp:
    """Startup replay state for one adapter: the opt-in window, the event ids exempt from the startup
    grace filter, and the per-connect count of grace drops reported to the operator."""

    def __init__(self, window: int) -> None:
        self.window = window
        self._exempt: set[str] = set()
        self._skips = _NO_GRACE_SKIPS
        self._backlog_open = False  # E2EE only: decrypted backlog may still be dropped
        self.active = False  # armed per connect by prepare_store: window set AND this adapter receives

    def start_connect(self) -> None:
        """A connect starts with no exemptions and a zero drop count (disconnect() already reported)."""
        self._exempt.clear()
        self._skips = _NO_GRACE_SKIPS

    def take_exemption(self, event_id: str) -> bool:
        """True once for an event the catch-up sync selected for replay."""
        exempt = event_id in self._exempt
        self._exempt.discard(event_id)
        return exempt

    def count_skip(self, age: float) -> None:
        skipped, oldest, newest = self._skips
        self._skips = (skipped + 1, max(oldest, age), min(newest, age))

    def report_initial_sync(self, encrypted: bool) -> None:
        self._log_skips("initial sync")
        self._backlog_open = encrypted

    def flush_backlog(self) -> None:
        """Report E2EE backlog drops still pending since the initial-sync summary (at most once per connect)."""
        if self._backlog_open:
            self._backlog_open = False
            self._log_skips("decrypted backlog")

    def _log_skips(self, phase: str) -> None:
        """One WARNING for the startup-grace drops counted since the last summary, then reset the count."""
        skipped, oldest, newest = self._skips
        if skipped:
            # Name the knob: the operator who reads this is the one who can turn recovery on.
            remedy = (f"those outside catch_up_window_seconds ({self.window}s), before the saved "
                      "sync checkpoint, or over the replay cap were not delivered" if self.window else
                      "any sent while the gateway was offline were not delivered; set "
                      "platforms.matrix.extra.catch_up_window_seconds to answer them after a restart")
            logger.warning("Matrix: %s skipped %d message(s) older than startup (oldest %ds, newest %ds "
                           "before); %s", phase, skipped, oldest, newest, remedy)
        self._skips = _NO_GRACE_SKIPS

    def prepare_store(self, client, store_dir, user_id, *, inbound: bool) -> None:
        """A send-only adapter (cron delivery, ``hermes send``: no message handler) never reads, advances or
        removes the checkpoint, so a stopped gateway's offline backlog stays queued for the gateway."""
        self.active = bool(self.window and inbound)
        if self.active:
            client.sync_store = persistent_sync_store(store_dir, user_id)
            return
        if not inbound:
            return
        path = store_dir / "sync_token.json"
        try:
            if path.exists():
                path.unlink()
        except OSError as exc:
            logger.warning("Matrix: could not remove disabled catch-up checkpoint %s (re-enabling catch-up may repeat "
                           "messages): %s", path, exc)

    async def initial_sync(self, client, *, store_dir, user_id, startup_ts, joined_rooms: set):
        """Resume from the saved cursor when catch-up is armed and one exists, selecting the replayable events;
        else a tokenless sync. Raises CatchUpRateLimited rather than give up a cursor the homeserver throttled."""
        since = load_since(store_dir, user_id) if self.active else None
        data = await self._since_sync(client, since[0]) if since else None
        if data is None:
            data = await client.sync(timeout=10000, full_state=True)
            if isinstance(data, dict):
                joined_rooms.clear()
            return data
        joined_rooms.clear()
        try:  # Incremental sync omits quiet rooms, even with full_state=True.
            joined_rooms.update(await client.get_joined_rooms())
        except Exception as exc:  # the replay below must not depend on this room list
            logger.warning("Matrix: could not list joined rooms after the catch-up sync (quiet rooms are added when "
                           "they next sync): %s", exc, exc_info=True)
        self._exempt = select_catch_up_ids(data, startup_ts, self.window, saved_at=since[1], user_id=user_id)
        return data

    async def _since_sync(self, client, token):
        failures = throttled = 0
        while True:
            try:
                data = await client.sync(since=token, timeout=10000, full_state=True)
                if not isinstance(data, dict):
                    raise ValueError("unexpected sync response type")
                return data
            except Exception as exc:
                if _rate_limited(exc):
                    if throttled == len(_RATE_LIMIT_DELAYS):
                        raise CatchUpRateLimited("Matrix catch-up sync still rate-limited; the saved cursor is "
                                                 "kept and the reconnect retries it") from exc
                    logger.info("Matrix: catch-up sync rate-limited; retrying in %ds", _RATE_LIMIT_DELAYS[throttled])
                    await sleep(_RATE_LIMIT_DELAYS[throttled])
                    throttled += 1
                    continue
                if _cursor_rejected(exc):
                    logger.warning("Matrix: saved catch-up cursor rejected; falling back to initial sync", exc_info=True)
                    return None
                failures += 1
                if failures == _SINCE_SYNC_ATTEMPTS:
                    logger.warning("Matrix: catch-up sync failed %d times; falling back to initial sync, so messages "
                                   "sent while the gateway was offline are not replayed", failures, exc_info=True)
                    return None
                logger.info("Matrix: catch-up sync failed (%s); retrying", exc)
                await sleep(2)
