"""Nostr platform adapter for Hermes Agent — plugin.

Encryption uses the modern NIP-44 (v2) scheme combined with NIP-17
gift-wrapped direct messages (kind 1059), replacing the legacy NIP-04
(kind 4) scheme.

This is the DIRECT nostr-sdk adapter: no daemon. Keys live in Hermes env /
profile config, the SDK talks to the relays, and the DM flow is standard
NIP-17 (plaintext kind-14 rumor inside the encrypted envelope). The
daemon-backed catalog adapter (`plugin-catalog/nostr.yaml`,
hermes-nostr-gateway) instead keeps keys and trust policy in a separately
installed local daemon and speaks over its Unix socket.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections import OrderedDict
from datetime import datetime
from typing import Any, Dict, Optional, cast

from gateway.platforms.base import BasePlatformAdapter, MessageEvent, SendResult
from gateway.platforms.base import Platform
from gateway.platforms._shared import extra_or_secret
from gateway.session import SessionSource

try:
    from nostr_sdk import (
        Kind,
        Keys,
        Filter,
        Tag,
        PublicKey,
        EventBuilder,
        Client,
        NostrSigner,
        HandleNotification,
        RelayUrl,
        gift_wrap,
    )
except ImportError:
    # nostr-sdk is an optional dependency declared in plugin.yaml. Keep the plugin
    # importable without it so check_nostr_requirements() can report the missing
    # dependency instead of failing the whole plugin import.
    _missing = cast(Any, None)
    Kind = Keys = Filter = Tag = PublicKey = EventBuilder = Client = NostrSigner = gift_wrap = RelayUrl = _missing

    class HandleNotification:  # type: ignore[no-redef]
        """Stand-in base class when nostr-sdk is not installed."""

logger = logging.getLogger(__name__)


DEFAULT_RELAYS = [
    "wss://relay.damus.io",
    "wss://relay.primal.net",
    "wss://relay.snort.social",
]

# Bounded cache of already-processed event ids, so a relay resend or a reconnect
# replay of the same event (kind 44 or 1059) is not decrypted/dispatched twice.
MAX_SEEN_EVENTS = 1000


async def _connect_sdk(nsec: str, relays: list[str]):
    """Build (client, keys, signer) and connect — the ONE SDK connection path,
    shared by the live adapter and the out-of-process cron sender.

    Relay URLs are parsed and registration is AWAITED (nostr-sdk 0.44:
    ``await client.add_relay(RelayUrl.parse(url))``) before ``connect()``.
    """
    keys = Keys.parse(nsec)
    signer = NostrSigner.keys(keys)
    client = Client(signer)
    for relay in relays:
        await client.add_relay(RelayUrl.parse(relay))
    await client.connect()
    return client, keys, signer


async def _send_nip17_dm(client, signer, keys, recipient_pk, content: str):
    """Standard NIP-17 send: the kind-14 rumor carries the PLAINTEXT content
    inside the encrypted envelope (no extra NIP-44 encryption of the rumor —
    peers decrypt once while unwrapping)."""
    rumor = EventBuilder.private_msg_rumor(recipient_pk, content).build(keys.public_key())
    wrapped = await gift_wrap(
        signer,
        recipient_pk,
        rumor,
        [Tag.public_key(recipient_pk)],
    )
    return await client.send_event(wrapped)


class _NotificationHandler(HandleNotification):
    """Nostr SDK notification handler bridging sync callbacks to the adapter.

    nostr_sdk 0.44+ invokes ``handle``/``handle_msg`` synchronously from the
    notification loop for every relay message; ``handle`` receives each
    ``Event`` and defers async processing to the adapter's event loop via a
    task, so a slow handler never blocks the SDK loop.
    """

    def __init__(self, adapter: NostrAdapter):
        self._adapter = adapter

    def handle_msg(self, relay_url, msg):
        # Raw relay messages are not events; we only care about events.
        return None

    def handle(self, relay_url, subscription_id, event):
        adapter = self._adapter
        if not adapter._listening:
            return
        # Defer to the async event loop; failures are contained in _process_event.
        adapter._spawn(adapter._process_event(event))


class NostrAdapter(BasePlatformAdapter):
    """Nostr platform adapter."""

    def __init__(self, config):
        super().__init__(config, Platform("nostr"))
        extra = getattr(config, "extra", {}) or {}

        # Scoped per-profile reads: the owning profile's env (via the secret
        # scope), then its YAML extra — never another profile's process env.
        self.nsec = extra_or_secret(extra, "nsec", "NOSTR_NSEC", "")
        relays_cfg = extra_or_secret(extra, "relays", "NOSTR_RELAYS", "") or DEFAULT_RELAYS
        if isinstance(relays_cfg, str):
            self.relays = [r.strip() for r in relays_cfg.split(",") if r.strip()]
        else:
            self.relays = [str(r).strip() for r in relays_cfg if str(r).strip()]

        self.client: Optional[Client] = None
        self.keys: Optional[Keys] = None
        self.signer: Optional[NostrSigner] = None
        self.pubkey: Optional[str] = None
        self._listening = False
        self._seen_event_ids: OrderedDict[str, bool] = OrderedDict()
        self._tasks: set[asyncio.Task] = set()

    def _spawn(self, coro) -> None:
        """Run *coro* as a tracked task so it is not garbage-collected mid-flight."""
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (exc := task.exception()) is not None:
            logger.error("Nostr background task failed: %s", exc)

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        if not self.nsec:
            logger.error("Nostr private key (nsec) not configured")
            self._set_fatal_error("config_missing", "NOSTR_NSEC must be set", retryable=False)
            return False

        # Prevent two profiles from using the same nsec (base lock helper).
        nsec_hash = hashlib.sha256(self.nsec.encode()).hexdigest()[:16]
        if not self._acquire_platform_lock("nostr", f"nostr:{nsec_hash}", "Nostr nsec"):
            return False

        try:
            self.client, self.keys, self.signer = await _connect_sdk(self.nsec, self.relays)
            self.pubkey = self.keys.public_key().to_hex()

            # NIP-17 gift-wrapped DMs (kind 1059) plus NIP-44 direct DMs (kind
            # 44), RESTRICTED to events addressed to our public key (#p).
            # Subscribe BEFORE reporting connection success.
            filter_obj = Filter().kinds([Kind(1059), Kind(44)]).pubkey(self.keys.public_key())
            await self.client.subscribe(filter_obj)

            self._listening = True
            self._spawn(self._listen_for_messages())
            self._mark_connected()

            logger.info("Connected to Nostr relays: %s", self.relays)
            return True

        except Exception:
            # Do NOT interpolate the exception string here. If Keys.parse(self.nsec)
            # raised, str(e) could embed the raw key material. Log a generic message
            # and let logger.exception surface the exception detail in the traceback;
            # surface only a redacted fatal error.
            logger.exception("Failed to connect to Nostr")
            if self.client is not None:
                try:
                    await self.client.disconnect()
                except Exception:
                    logger.debug("Nostr disconnect after failed connect", exc_info=True)
            self.client = self.keys = self.signer = None
            self._release_platform_lock()
            self._set_fatal_error("connect_failed", "Failed to connect to Nostr relays", retryable=True)
            return False

    async def disconnect(self):
        self._listening = False
        for task in list(self._tasks):
            task.cancel()
        self._release_platform_lock()
        if self.client:
            await self.client.disconnect()
            self.client = None
        self.keys = None
        self.signer = None
        self.nsec = None
        self.pubkey = None
        logger.info("Disconnected from Nostr relays")

    async def _listen_for_messages(self):
        if not self.client:
            return

        handler = _NotificationHandler(self)
        try:
            await self.client.handle_notifications(handler)
        except Exception:
            logger.exception("Nostr notification handler terminated")

        # The loop ended while we are still supposed to be connected: tell the
        # gateway (not just the log), so the adapter is queued for reconnect.
        if self._listening:
            self._set_fatal_error(
                "listener_terminated",
                "Nostr notification loop ended unexpectedly",
                retryable=True,
            )
            try:
                await self._notify_fatal_error()
            except Exception:
                logger.exception("Nostr fatal-error notification failed")

    def _mark_seen(self, event_id_hex: str) -> bool:
        """Record an event id as seen.

        Returns True the first time an id is seen (and records it); False if the
        id was already processed. The cache is bounded: the oldest entries are
        evicted once it exceeds MAX_SEEN_EVENTS.
        """
        if event_id_hex in self._seen_event_ids:
            return False
        self._seen_event_ids[event_id_hex] = True
        while len(self._seen_event_ids) > MAX_SEEN_EVENTS:
            self._seen_event_ids.popitem(last=False)
        return True

    async def _process_event(self, event):
        try:
            kind = event.kind().as_u16()

            # Dedup: skip events already processed (relay resend / reconnect replay).
            try:
                event_id_hex = event.id().to_hex()
            except Exception:
                logger.debug("Nostr event id unavailable", exc_info=True)
                event_id_hex = None
            if event_id_hex is not None and not self._mark_seen(event_id_hex):
                logger.debug("Skipping already-processed Nostr event %s", event_id_hex)
                return

            if kind == 1059:
                await self._handle_gift_wrap(event)
            elif kind == 44:
                await self._handle_nip44_dm(event)
            else:
                logger.debug("Ignoring unsupported Nostr event kind %s", kind)
        except Exception as e:
            logger.exception("Error in _process_event: %s", e)

    async def _handle_gift_wrap(self, event):
        """Unwrap a NIP-17 gift wrap (kind 1059).

        After standard unwrapping the kind-14 rumor ALREADY carries the
        plaintext message — no second NIP-44 decryption (interoperability with
        standard NIP-17 peers).
        """
        if not self.client or not self.signer:
            logger.warning("Nostr: cannot unwrap gift wrap without client/signer")
            return
        try:
            unwrapped = await self.client.unwrap_gift_wrap(event)
            sender_pk = unwrapped.sender()          # real author of the wrapped DM
            rumor = unwrapped.rumor()                # kind-14 rumor carrying the payload
            plaintext = rumor.content()
            sender_hex = sender_pk.to_hex()
            event_id = rumor.id().to_hex()
            created_at = rumor.created_at().as_secs()
            await self._handle_incoming_message(sender_hex, plaintext, event_id, created_at)
        except Exception:
            event_id = None
            try:
                event_id = event.id().to_hex()
            except Exception:
                logger.debug("Nostr gift-wrap event id unavailable", exc_info=True)
            logger.exception("Failed to unwrap/decrypt Nostr gift wrap %s", event_id or "unknown")

    async def _handle_nip44_dm(self, event):
        """Decrypt a direct NIP-44 DM (kind 44)."""
        if not self.signer:
            logger.warning("Nostr: cannot decrypt NIP-44 DM without signer")
            return
        try:
            sender_pk = event.author()
            plaintext = await self.signer.nip44_decrypt(sender_pk, event.content())
            sender_hex = sender_pk.to_hex()
            event_id = event.id().to_hex()
            created_at = event.created_at().as_secs()
            await self._handle_incoming_message(sender_hex, plaintext, event_id, created_at)
        except Exception:
            logger.exception("Failed to decrypt Nostr NIP-44 DM")

    async def _handle_incoming_message(self, sender_pubkey: str, content: str, event_id: str, timestamp: int):
        try:
            dt = datetime.fromtimestamp(timestamp)
            source = SessionSource(
                platform=Platform("nostr"),
                chat_id=sender_pubkey,
                user_id=sender_pubkey,
                user_name=sender_pubkey[:8] + "...",
            )
            event = MessageEvent(
                source=source,
                text=content,
                timestamp=dt,
            )
            await self.handle_message(event)
        except Exception as e:
            logger.exception("Error handling incoming Nostr message: %s", e)

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None
    ) -> SendResult:
        if not self.client or not self.keys or not self.signer:
            return SendResult(success=False, error="Not connected to Nostr relays")
        try:
            recipient_pk = PublicKey.parse(chat_id)
            output = await _send_nip17_dm(
                self.client, self.signer, self.keys, recipient_pk, content)
            return SendResult(success=True, message_id=output.id.to_hex())
        except Exception as e:
            logger.exception("Failed to send Nostr message: %s", e)
            return SendResult(success=False, error=f"Failed to send message: {e!s}")

    async def send_typing(self, chat_id: str, metadata=None) -> None:
        pass

    async def send_image(self, chat_id: str, image_url: str, caption: Optional[str] = None, reply_to: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> SendResult:
        text = f"{caption}\n{image_url}" if caption else image_url
        return await self.send(chat_id, text, reply_to=reply_to, metadata=metadata)

    async def get_chat_info(self, chat_id: str) -> dict:
        if not self.client:
            return {"name": chat_id, "type": "user", "chat_id": chat_id}
        try:
            from datetime import timedelta
            filter_obj = Filter().author(PublicKey.parse(chat_id)).kind(Kind(0))
            events = await self.client.fetch_events(filter_obj, timedelta(seconds=5))
            event_list = events.to_vec()
            if event_list:
                event = event_list[0]
                profile = json.loads(event.content())
                name = profile.get("display_name", profile.get("name", chat_id))
                return {"name": name, "type": "user", "chat_id": chat_id, "profile": profile}
            else:
                return {"name": chat_id, "type": "user", "chat_id": chat_id}
        except Exception:
            logger.exception("Failed to fetch profile for %s", chat_id)
            return {"name": chat_id, "type": "user", "chat_id": chat_id}


# ── Plugin contract functions ────────────────────────────────────────────────

def check_nostr_requirements() -> bool:
    try:
        import nostr_sdk
        return True
    except ImportError:
        return False


def validate_config(config) -> bool:
    extra = getattr(config, "extra", {}) or {}
    return bool(extra_or_secret(extra, "nsec", "NOSTR_NSEC", ""))


def is_connected(config) -> bool:
    extra = getattr(config, "extra", {}) or {}
    return bool(extra_or_secret(extra, "nsec", "NOSTR_NSEC", ""))


def interactive_setup() -> None:
    from hermes_cli.setup import (
        prompt,
        prompt_yes_no,
        save_env_value,
        get_env_value,
        print_header,
        print_info,
        print_warning,
        print_success,
    )

    print_header("Nostr")
    existing_nsec = get_env_value("NOSTR_NSEC")
    if existing_nsec:
        print_info("Nostr: already configured")
        if not prompt_yes_no("Reconfigure Nostr?", False):
            return

    print_info("Connect Hermes to the Nostr protocol (NIP-44 / NIP-17 gift-wrapped DMs).")
    print_info("   Requires a Nostr nsec private key and relay URLs.")
    print()

    # Never pass the existing private key as the prompt DEFAULT: setup renders
    # defaults in the question text even when password=True, which would print
    # the key. Empty default; a blank answer keeps the stored key.
    nsec = prompt(
        "Nostr nsec private key" + (" (blank keeps current)" if existing_nsec else ""),
        default="",
        password=True,
    )
    if nsec.strip():
        save_env_value("NOSTR_NSEC", nsec.strip())
    elif not existing_nsec:
        print_warning("nsec is required — skipping Nostr setup")
        return

    print()
    default_relays = ",".join(DEFAULT_RELAYS)
    relays = prompt(
        "Relay URLs (comma-separated)",
        default=get_env_value("NOSTR_RELAYS") or default_relays,
    )
    if relays:
        save_env_value("NOSTR_RELAYS", relays.strip())

    print()
    print_info("📬 Home channel for cron / notification delivery")
    print_info("   This is the pubkey hex that receives cron job output.")
    home = prompt(
        "Home channel pubkey (or empty to skip)",
        default=get_env_value("NOSTR_HOME_CHANNEL") or "",
    )
    if home:
        save_env_value("NOSTR_HOME_CHANNEL", home.strip())

    print()
    print_success("Nostr configuration saved to ~/.hermes/.env")
    print_info("Restart the gateway for changes to take effect: hermes gateway restart")


def _env_enablement() -> dict | None:
    nsec = extra_or_secret({}, "nsec", "NOSTR_NSEC", "")
    if not nsec:
        return None
    seed: dict = {
        "nsec": nsec,
    }
    relays = extra_or_secret({}, "relays", "NOSTR_RELAYS", "")
    if relays:
        seed["relays"] = [r.strip() for r in relays.split(",") if r.strip()]

    home = extra_or_secret({}, "home_channel", "NOSTR_HOME_CHANNEL", "")
    if isinstance(home, dict):
        home = home.get("chat_id", "")
    if home:
        seed["home_channel"] = {
            "chat_id": home,
            "name": extra_or_secret({}, "home_channel_name",
                                    "NOSTR_HOME_CHANNEL_NAME", home),
        }
    return seed


async def _standalone_send(
    pconfig,
    chat_id: str,
    message: str,
    *,
    thread_id: Optional[str] = None,
    media_files: Optional[list[str]] = None,
    force_document: bool = False,
) -> dict[str, Any]:
    """Open an ephemeral Nostr connection, send a NIP-17 gift-wrapped DM, disconnect.

    Used by ``hermes cron`` when the gateway runner is not in the same
    process.  Without this hook, ``deliver=nostr`` cron jobs fail with
    ``No live adapter for platform``. Shares the SDK connection and the
    standard DM flow with the live adapter.
    """
    from nostr_sdk import PublicKey as StandalonePublicKey

    extra = getattr(pconfig, "extra", {}) or {}
    nsec = extra_or_secret(extra, "nsec", "NOSTR_NSEC", "")
    if not nsec:
        return {"error": "Nostr standalone send: NOSTR_NSEC must be configured"}

    relays = extra_or_secret(extra, "relays", "NOSTR_RELAYS", "") or DEFAULT_RELAYS
    if isinstance(relays, str):
        relay_list = [r.strip() for r in relays.split(",") if r.strip()]
    else:
        relay_list = list(relays)

    if not relay_list:
        return {"error": "Nostr standalone send: no relays configured"}

    client = None
    try:
        client, keys, signer = await _connect_sdk(nsec, relay_list)
        recipient_pk = StandalonePublicKey.parse(chat_id)
        output = await _send_nip17_dm(client, signer, keys, recipient_pk, message)
        return {"success": True, "message_id": output.id.to_hex()}
    except Exception as e:  # health: allow BLE001 -- cron delivery needs the error returned, not a raised crash
        return {"error": f"Nostr standalone send failed: {e}"}
    finally:
        if client is not None:
            try:
                await client.disconnect()
            except Exception:
                logger.debug("Nostr standalone disconnect failed", exc_info=True)


def register(ctx):
    ctx.register_platform(
        name="nostr",
        label="Nostr",
        adapter_factory=lambda cfg: NostrAdapter(cfg),
        check_fn=check_nostr_requirements,
        validate_config=validate_config,
        is_connected=is_connected,
        required_env=["NOSTR_NSEC"],
        install_hint="pip install nostr-sdk",
        setup_fn=interactive_setup,
        env_enablement_fn=_env_enablement,
        cron_deliver_env_var="NOSTR_HOME_CHANNEL",
        standalone_sender_fn=_standalone_send,
        emoji="📯",
        pii_safe=False,
        allow_update_command=True,
        platform_hint=(
            "You are chatting via Nostr. Messages are sent as NIP-44 encrypted "
            "gift-wrapped direct messages (NIP-17). Keep responses concise."
        ),
    )
