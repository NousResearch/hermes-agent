"""Matrix E2EE helpers around mautrix: crypto database policy, state-store shim, and re-sending missed room keys."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from collections import defaultdict
from contextlib import closing, suppress
from pathlib import Path
from typing import Any

from hermes_cli.config import cfg_get, load_config_readonly
from sqlite_support import apply_wal_with_fallback

logger = logging.getLogger(__name__)

# Seconds between one-time-key claims for devices still missing a room's key.
_RESHARE_INTERVAL = 60.0


def crypto_db_init_commands(path: Path) -> list[str]:
    """Apply Hermes' journal policy before mautrix opens its connection pool."""
    try:
        configured = cfg_get(load_config_readonly(), "database", "journal_mode")
    except Exception:  # health: allow BLE001 -- unreadable config keeps mautrix's existing defaults
        return []
    if not isinstance(configured, str) or configured.strip().lower() != "delete":
        return []
    with closing(sqlite3.connect(path)) as conn:
        mode = apply_wal_with_fallback(conn, db_label=path.name)
    # A read-only pragma suppresses mautrix's implicit WAL setter without
    # reapplying a mode change after the shared policy's safety checks.
    # Existing WAL stores retain mautrix's synchronous=NORMAL as well.
    return ["PRAGMA journal_mode"] + (["PRAGMA synchronous = NORMAL"] if mode == "wal" else [])


class _CryptoStateStore:
    """StateStore shim for OlmMachine (MemoryStateStore lacks is_encrypted/get_encryption_info/
    find_shared_rooms); falls back to a homeserver state query when the store has no info."""

    def __init__(self, client_state_store: Any, joined_rooms: set, client=None):
        self._ss = client_state_store
        self._joined_rooms = joined_rooms
        self._client = client
        # MemoryStateStore has no set_encryption_info, so cache homeserver answers here.
        self._enc_info_cache: dict = {}

    async def is_encrypted(self, room_id: str) -> bool:
        return (await self.get_encryption_info(room_id)) is not None

    async def get_encryption_info(self, room_id: str):
        info = await self._ss.get_encryption_info(room_id) if hasattr(self._ss, "get_encryption_info") else None
        if info is not None:
            return info
        if room_id in self._enc_info_cache:
            return self._enc_info_cache[room_id]
        if self._client is None:
            return None
        try:
            from mautrix.types import EventType as _ET, RoomEncryptionStateEventContent as _Enc, RoomID as _RID
            raw = await self._client.get_state_event(_RID(room_id), _ET.ROOM_ENCRYPTION)
        except Exception as exc:
            logger.debug("Matrix: homeserver encryption-info query failed for %s: %s", room_id, exc)
            return None
        if not raw:
            return None
        content = raw if isinstance(raw, _Enc) else _Enc.deserialize(
            raw.serialize() if hasattr(raw, "serialize") else raw)
        if hasattr(self._ss, "set_encryption_info"):
            with suppress(Exception):
                await self._ss.set_encryption_info(_RID(room_id), content)
        self._enc_info_cache[room_id] = content
        return content

    async def find_shared_rooms(self, user_id: str) -> list:
        return list(self._joined_rooms)  # all joined rooms: correct for a single-user bot


class MissedKeyShares:
    """Re-send a room key to the devices its first share could not reach.

    mautrix skips a device it cannot open an Olm session with (its one-time keys are used up), yet
    records the Megolm session as shared, so that device can read nothing until the next rotation.
    This remembers the skipped devices and retries them after later messages in the room.

    Only devices picked by the original share are ever retried, with that session's own key.
    mautrix drops the outbound session on any membership or device-list change, which ends the retry.
    """

    def __init__(self, olm: Any):
        self._olm = olm
        # room -> (session as first shared, {(user_id, device_id): identity}). The stored copy advances
        # with each message; this one does not, so a late device can also read what it missed.
        self._missed: dict[str, tuple[Any, dict]] = {}
        self._next_claim: dict[str, float] = {}
        self._lock = asyncio.Lock()
        self._find, olm._find_olm_sessions = olm._find_olm_sessions, self._find_and_track
        self._share, olm.share_group_session = olm.share_group_session, self._share_and_report
        self._encrypt, olm.encrypt_megolm_event = olm.encrypt_megolm_event, self._encrypt_and_retry

    async def _find_and_track(self, session: Any, user_id: str, device_id: str, device: Any) -> Any:
        """mautrix asks this per device, before and again after claiming one-time keys."""
        from mautrix.crypto.encrypt_megolm import key_missing
        result = await self._find(session, user_id, device_id, device)
        if self._missed.get(session.room_id, (None,))[0] is not session:
            self._missed[session.room_id] = (session, {})
        devices = self._missed[session.room_id][1]
        if result is key_missing:
            devices[user_id, device_id] = device
        else:
            devices.pop((user_id, device_id), None)
        return result

    async def _share_and_report(self, room_id: str, users: list) -> None:
        await self._share(room_id, users)
        self._next_claim[room_id] = time.monotonic() + _RESHARE_INTERVAL
        if devices := self._missed.get(room_id, (None, {}))[1]:
            logger.warning(
                "Matrix: the room key for %s did not reach %d device(s) with no one-time keys left: %s. They cannot "
                "read new messages yet; retrying after later messages", room_id, len(devices), _names(devices))

    async def _encrypt_and_retry(self, room_id: str, event_type: Any, content: Any) -> Any:
        encrypted = await self._encrypt(room_id, event_type, content)
        if self._missed.get(room_id, (None, {}))[1]:
            from mautrix.util import background_task  # a slow homeserver must not delay the message
            background_task.create(self._retry(room_id))
        return encrypted

    async def _retry(self, room_id: str) -> None:
        """Only our own lock is held while the server answers: a first message in another room needs mautrix's."""
        from mautrix.types import EventType
        olm = self._olm
        async with self._lock:
            session, devices = self._missed[room_id]
            if devices and time.monotonic() >= self._next_claim.get(room_id, 0):
                self._next_claim[room_id] = time.monotonic() + _RESHARE_INTERVAL
                wanted: dict = defaultdict(dict)
                for (user_id, device_id), device in devices.items():
                    wanted[user_id][device_id] = device
                try:
                    # Without mautrix's claim lock: an overlapping claim only gives a device a second, equally
                    # valid Olm session.
                    await olm._create_outbound_sessions_locked(wanted)
                except Exception:  # raised when the only device asked for still has no key
                    logger.debug("Matrix: no one-time keys yet for %s", room_id, exc_info=True)
            async with olm._olm_lock:
                current = await olm.crypto_store.get_outbound_group_session(room_id)
                if current is None or current.id != session.id:
                    devices.clear()
                    return
                members = await olm.client.state_store.get_members(room_id)
                messages: dict = defaultdict(dict)
                for key in list(devices):
                    user_id, device_id = key
                    device = await olm.crypto_store.get_device(user_id, device_id)  # re-read: trust may have changed
                    if device is None or user_id not in members:
                        del devices[key]
                        continue
                    result = await self._find(session, user_id, device_id, device)
                    if isinstance(result, tuple):
                        session.users_shared_with.discard(key)  # not until the server has taken it
                        messages[user_id][device_id] = await olm._encrypt_olm_event(
                            *result, EventType.ROOM_KEY, session.share_content)
                    elif key in session.users_ignored:  # blocked or below the trust policy
                        del devices[key]
            if not messages:
                return
            try:
                await olm.client.send_to_device(EventType.TO_DEVICE_ENCRYPTED, messages)
            except Exception:
                logger.warning("Matrix: room key retry for %s failed, will try again", room_id, exc_info=True)
                return
            reached = {(user_id, device_id) for user_id in messages for device_id in messages[user_id]}
            session.users_shared_with |= reached
            for key in reached:
                devices.pop(key, None)
            logger.info("Matrix: the room key for %s now reached %s", room_id, _names(reached))


def _names(devices: Any) -> str:
    return ", ".join(sorted(f"{user_id}/{device_id}" for user_id, device_id in devices))
