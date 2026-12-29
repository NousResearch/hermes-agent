"""Matrix E2EE helpers around mautrix's OlmMachine: its state-store shim, and re-sending missed room keys."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from contextlib import suppress
from typing import Any

logger = logging.getLogger(__name__)

# Seconds between one-time-key claims for devices still missing a room's key.
_RESHARE_INTERVAL = 60.0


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


def make_crypto_store(account_id: str, pickle_key: str, db: Any):
    """mautrix's ``PgCryptoStore`` with an Olm session cache that stays coherent across processes.

    The crypto SQLite DB is shared by the long-lived gateway and short-lived out-of-process
    senders (cron workers, ``hermes message send``). ``PgCryptoStore`` keeps decrypted Olm
    sessions in memory and only re-reads SQLite on a cache miss, so a process that already
    loaded a session keeps encrypting from a stale ratchet state after another process has
    advanced it. The recipient then sees a replayed Olm message and drops the room-key share,
    leaving every message of the new Megolm session undecryptable ("Waiting for this
    message"). Compare each lookup with the stored row and drop the cached session when
    another process has moved it on.
    """
    from mautrix.crypto.store.asyncpg import PgCryptoStore

    class _CoherentPgCryptoStore(PgCryptoStore):
        def _cached_is_stale(self, key: Any, row: Any) -> bool:
            cached = self._olm_cache.get(key, {}).get(row["session_id"])
            return cached is not None and (
                cached.last_encrypted != row["last_encrypted"]
                or cached.last_decrypted != row["last_decrypted"]
            )

        async def get_latest_session(self, key: Any):
            row = await self.db.fetchrow(
                "SELECT session_id, last_encrypted, last_decrypted FROM crypto_olm_session "
                "WHERE sender_key=$1 AND account_id=$2 ORDER BY last_decrypted DESC LIMIT 1",
                key, self.account_id)
            if row is not None and self._cached_is_stale(key, row):
                self._olm_cache.pop(key, None)
            return await super().get_latest_session(key)

        async def get_sessions(self, key: Any) -> list:
            rows = await self.db.fetch(
                "SELECT session_id, last_encrypted, last_decrypted FROM crypto_olm_session "
                "WHERE sender_key=$1 AND account_id=$2",
                key, self.account_id)
            if any(self._cached_is_stale(key, row) for row in rows):
                self._olm_cache.pop(key, None)
            return await super().get_sessions(key)

    return _CoherentPgCryptoStore(account_id=account_id, pickle_key=pickle_key, db=db)


def install_key_share_policy(olm: Any, client: Any, joined_rooms: set) -> None:
    """Let devices of room members fetch Megolm sessions they missed.

    mautrix's default ``allow_key_share`` silently rejects
    (``RejectKeyShare(code=None)``) every ``m.room_key_request`` from a *different* user.
    A member device that missed the bot's ``m.room_key`` to-device share (e.g. the bot
    rotated its outbound Megolm session at the 100-message limit) can then never obtain
    the session key and stays on "Waiting for this message" (UTD) forever.

    Forward the requested session to devices whose user is joined to the requested room
    (membership is checked against the state store, then the homeserver). Keep mautrix's
    default policy for our own user, reject blacklisted devices with a withheld notice,
    and silently ignore requests for rooms we have not joined or from non-members.
    ``joined_rooms`` must be the live set the adapter mutates as rooms are joined/left.
    """

    async def allow_key_share(device: Any, request: Any) -> bool:
        # Imported lazily so the module still loads when mautrix is stubbed in tests.
        from mautrix.crypto.key_share import RejectKeyShare
        from mautrix.types import RoomKeyWithheldCode, TrustState

        if str(device.user_id) == str(client.mxid):
            return await olm.default_allow_key_share(device, request)
        if getattr(device, "trust", None) == TrustState.BLACKLISTED:
            raise RejectKeyShare(
                f"Rejecting key request from blacklisted device {device.device_id}",
                code=RoomKeyWithheldCode.BLACKLISTED,
                reason="You have been blacklisted by this device",
            )
        room_id = str(request.room_id)
        if room_id not in joined_rooms:
            logger.debug(
                "Matrix: ignoring key request from %s/%s for unjoined room %s",
                device.user_id, device.device_id, room_id)
            return False
        if not await _is_room_member(client, room_id, str(device.user_id)):
            logger.warning(
                "Matrix: ignoring key request from %s/%s: user is not joined to %s",
                device.user_id, device.device_id, room_id)
            return False
        logger.info(
            "Matrix: forwarding Megolm session %s in %s to %s/%s on request",
            request.session_id, room_id, device.user_id, device.device_id)
        return True

    olm.allow_key_share = allow_key_share


async def _is_room_member(client: Any, room_id: str, user_id: str) -> bool:
    """Whether ``user_id`` is joined to ``room_id`` (state store first, then homeserver)."""
    from mautrix.types import EventType, RoomID, UserID

    state_store = getattr(client, "state_store", None)
    get_member = getattr(state_store, "get_member", None)
    if get_member is not None:
        try:
            member = await get_member(RoomID(room_id), UserID(user_id))
        except Exception:
            member = None
        if member is not None:
            return _membership_is_join(getattr(member, "membership", None))
    try:
        member = await client.get_state_event(
            RoomID(room_id), EventType.ROOM_MEMBER, state_key=user_id)
    except Exception as exc:
        logger.debug("Matrix: membership lookup for %s in %s failed: %s", user_id, room_id, exc)
        return False
    if member is None:
        return False
    membership = getattr(member, "membership", None)
    if membership is None and isinstance(member, dict):
        membership = member.get("membership")
    return _membership_is_join(membership)


def _membership_is_join(membership: Any) -> bool:
    return getattr(membership, "value", membership) == "join"


#: How long one ``m.room_key_request`` stays open before it is cancelled.
_KEY_REQUEST_WAIT_SECONDS = 60.0
#: Minimum interval between repeated requests for the same (room, session).
_KEY_REQUEST_RETRY_SECONDS = 60.0


def install_missing_session_requester(olm: Any, client: Any) -> None:
    """Ask the sending device for a Megolm session when a room event cannot be decrypted.

    A room-key share travels as a to-device event. If it is lost, mautrix logs ``no session
    with given ID`` and drops every event encrypted with that session — the room goes
    permanently silent for the bot. Send an ``m.room_key_request`` to the device that sent
    the event (falling back to the sender's devices matching the event's ``sender_key``) and
    dispatch the waiting events once the key arrives.

    The request runs in the background: the sync loop awaits event handlers, and the answer
    only arrives with a later sync, so waiting for it inside the handler can never succeed.

    Requests are de-duplicated per (room, session) so a timeline full of undecryptable
    events produces one request, not one per event.
    """

    original = getattr(olm, "decrypt_megolm_event", None)
    if not callable(original):
        # Test doubles (and any future mautrix without megolm decryption on the machine) have
        # nothing to wrap; leave them untouched.
        logger.debug("Matrix: olm has no decrypt_megolm_event; missing-session requester not installed")
        return
    waiting: dict[tuple[str, str], list[Any]] = {}
    last_request: dict[tuple[str, str], float] = {}
    tasks: set[asyncio.Task] = set()

    async def recover(key: tuple[str, str], exc: Exception) -> None:
        try:
            await _request_missing_session(olm, client, waiting[key][0], exc, key)
            recovered = await _has_group_session(olm, *key)
        finally:
            events = waiting.pop(key)
        if not recovered:
            return
        for evt in events:
            try:
                client.dispatch_event(await original(evt), evt.source)
            except Exception as retry_exc:
                logger.warning(
                    "Matrix: could not decrypt %s after receiving its key: %s",
                    getattr(evt, "event_id", "?"), retry_exc)

    async def decrypt_megolm_event(evt: Any) -> Any:
        try:
            return await original(evt)
        except Exception as exc:
            session_id = getattr(exc, "session_id", None)
            if session_id is None and "no session with given ID" not in str(exc):
                raise
            room_id = str(getattr(evt, "room_id", "") or "")
            session_id = str(session_id or _session_id_from_message(str(exc)) or "")
            key = (room_id, session_id)
            if not room_id or not session_id:
                raise
            if await _has_group_session(olm, room_id, session_id):
                return await original(evt)  # imported meanwhile
            now = time.monotonic()
            if key in waiting:
                waiting[key].append(evt)
            elif now - last_request.get(key, -_KEY_REQUEST_RETRY_SECONDS) >= _KEY_REQUEST_RETRY_SECONDS:
                last_request[key] = now
                waiting[key] = [evt]
                task = asyncio.create_task(recover(key, exc))
                tasks.add(task)
                task.add_done_callback(tasks.discard)
            raise

    olm.decrypt_megolm_event = decrypt_megolm_event


def _session_id_from_message(message: str) -> str | None:
    marker = "no session with given ID "
    start = message.find(marker)
    if start < 0:
        return None
    rest = message[start + len(marker):]
    return rest.split(" ", 1)[0].strip() or None


async def _has_group_session(olm: Any, room_id: str, session_id: str) -> bool:
    store = getattr(olm, "crypto_store", None)
    has_session = getattr(store, "has_group_session", None)
    if has_session is None:
        return False
    try:
        return bool(await has_session(room_id, session_id))
    except Exception:
        return False


async def _request_missing_session(
    olm: Any, client: Any, evt: Any, exc: Exception, key: tuple[str, str],
) -> bool:
    room_id, session_id = key
    content = getattr(evt, "content", None)
    sender = str(getattr(evt, "sender", "") or "")
    if not sender or sender == str(getattr(client, "mxid", "") or ""):
        return False  # our own session: another of our devices may answer, but requesting is pointless
    device_id = getattr(content, "_device_id", None)
    sender_key = getattr(exc, "_sender_key", None) or getattr(content, "_sender_key", None)
    store = getattr(olm, "crypto_store", None)
    devices = None
    if store is not None:
        try:
            devices = await store.get_devices(sender)
        except Exception:
            devices = None
        if not sender_key and device_id:
            try:
                device = await store.get_device(sender, device_id)
            except Exception:
                device = None
            sender_key = getattr(device, "identity_key", None)
    if not sender_key:
        logger.debug(
            "Matrix: cannot request missing Megolm session %s in %s: sender key unknown",
            session_id, room_id)
        return False
    targets: list[str] = []
    if device_id:
        targets.append(str(device_id))
    if devices:
        for did, dev in devices.items():
            if str(did) not in targets and getattr(dev, "identity_key", None) == sender_key:
                targets.append(str(did))
        if not targets:
            targets = [str(did) for did in devices]
    if not targets:
        logger.debug(
            "Matrix: cannot request missing Megolm session %s in %s: no devices for %s",
            session_id, room_id, sender)
        return False
    # A dict per user, not the annotated list: mautrix runs ``del from_devices[user][device]``
    # when the key arrives, which raises TypeError on a list.
    from_devices = {sender: dict.fromkeys(targets)}
    try:
        received = await olm.request_room_key(
            room_id, sender_key, session_id, from_devices,
            timeout=_KEY_REQUEST_WAIT_SECONDS)
    except Exception as req_exc:
        logger.debug(
            "Matrix: room key request for %s in %s failed: %s", session_id, room_id, req_exc)
        return False
    logger.info(
        "Matrix: requested missing Megolm session %s in %s from %s/%s: %s",
        session_id, room_id, sender, ",".join(targets),
        "key received" if received else "no answer yet")
    return bool(received)
