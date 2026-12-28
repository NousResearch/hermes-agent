"""Delivery routing for cron job outputs and agent responses, by target: explicit ("telegram:123456789"),
platform home channel ("telegram"), origin (back to where the job was created), or local (files)."""

import logging
import re
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

from hermes_cli.config import get_hermes_home

from .config import Platform, GatewayConfig, PlatformConfig
from .session import SessionSource
from .dead_targets import DeadTargetRegistry, classify_dead_error

logger = logging.getLogger(__name__)

# Cap before gateway-level truncation of cron output for non-chunking platform delivery. Telegram's hard
# API limit is 4096; the headroom covers the "full output saved to …" footer. Adapters that split long
# messages natively (splits_long_messages) bypass this entirely.
MAX_PLATFORM_OUTPUT = 4000
# Matches strings that are *only* a "silence" narration with optional markdown wrappers (*(silent)*,
# _silent_, 🔇, a bare ".", "…"). Anchored so messages that merely *contain* "silent" never match.
_SILENCE_NARRATION = re.compile(
    r'^[\s*_~`]*\(?\s*(silent|silence|no\s+response|no\s+reply)\s*\.?\)?[\s*_~`]*$'
    r'|^[\s*_~`]*[\U0001F507\.\u2026]+[\s*_~`]*$',
    re.IGNORECASE,
)
_THREAD_ROUTING_KEYS = ("thread_id", "message_thread_id", "direct_messages_topic_id", "telegram_direct_messages_topic_id")


def _is_silence_narration(content: Optional[str]) -> bool:
    """True when ``content`` is *only* a silence-narration token (length-guarded)."""
    stripped = content.strip() if content else ""
    return bool(stripped) and len(stripped) <= 64 and bool(_SILENCE_NARRATION.match(stripped))


class PartialDeliveryError(RuntimeError):
    """A split send failed after earlier chunks were delivered (``raw_response["partial_overflow"]``).
    Callers must not fall back to re-sending the whole payload: the recipient already has the head."""

    def __init__(self, message: str, result: Any):
        super().__init__(message)
        self.result = result


@dataclass(frozen=True)
class DeliveryTransport:
    """Resolved live transport for one logical delivery platform."""
    adapter: Any
    config: Optional[PlatformConfig]
    transport_platform: Platform

    @property
    def is_relay(self) -> bool:
        return self.transport_platform == Platform.RELAY

    async def send(self, logical_platform: Platform, chat_id: str, content: str,
                   metadata: Optional[dict[str, Any]]) -> Any:
        """Send through this transport while preserving the logical platform."""
        return await (self.adapter.send_for_platform(logical_platform, chat_id, content, metadata=metadata)
                      if self.is_relay else self.adapter.send(chat_id, content, metadata=metadata))


def resolve_delivery_transport(platform: Platform, config: GatewayConfig,
                               adapters: Optional[dict[Platform, Any]]) -> Optional[DeliveryTransport]:
    """Resolve a logical platform to its live delivery transport. A concrete native adapter always wins;
    Relay is eligible only when its authenticated transport explicitly advertises that it fronts the
    logical platform, so restart-time delivery is independent of per-chat caches without letting Relay
    hijack unrelated platform targets."""
    live_adapters = adapters or {}
    native, native_config = live_adapters.get(platform), config.platforms.get(platform)
    # Explicitly supplied live adapters with no config block are honored, but an
    # explicitly disabled native adapter never shadows an enabled Relay transport.
    if native is not None and (native_config is None or native_config.enabled):
        return DeliveryTransport(native, native_config, platform)
    relay, relay_config = live_adapters.get(Platform.RELAY), config.platforms.get(Platform.RELAY)
    fronts_platform = getattr(relay, "fronts_platform", None)
    if (relay is not None and (relay_config is None or relay_config.enabled)
            and callable(fronts_platform) and fronts_platform(platform)):
        return DeliveryTransport(relay, relay_config, Platform.RELAY)
    return None


def prime_revived_egress(adapter: Any, event: Any) -> None:
    """Warm *adapter*'s per-chat egress routing (Relay) before an event revived from durable state
    reaches it. Those caches fill only on live inbound, so after a restart the revived turn's replies
    would leave without the tenant discriminators the connector requires and be declined."""
    # Relay priming is fill-only, so a restored source with verified relay provenance is safe too.
    prime = getattr(adapter, "prime_routing_cache", None)
    if callable(prime):
        prime(event)


def looks_like_telegram_private_chat_id(chat_id: Optional[str]) -> bool:
    """True when ``chat_id`` is a positive int — Telegram's private-chat shape (groups/channels are negative).
    Single source of truth, reused by the handoff seed path in ``gateway/run.py`` so handoff-created DM
    topics key the same way as inbound DM-topic messages."""
    try:
        return int(chat_id) > 0
    except (TypeError, ValueError):
        return False


def _looks_like_int(value: Optional[str]) -> bool:
    try:
        return int(value) is not None
    except (TypeError, ValueError):
        return False


def _result_field(result: Any, name: str, default: Any = None) -> Any:
    """``name`` off a SendResult object or a plain result dict (adapters return either)."""
    return result.get(name, default) if isinstance(result, dict) else getattr(result, name, default)


def _send_result_error(result: Any) -> Optional[str]:
    """Error string of a failed SendResult object / plain result dict ("" if none), or None on success."""
    return None if _result_field(result, "success", True) is not False else str(_result_field(result, "error") or "")


class DeliverySendError(RuntimeError):
    """A send the platform refused, carrying the adapter's own ``SendResult.retryable`` verdict.

    Raising a bare RuntimeError with only the error string loses the retryable bit: two rejections
    with the SAME wording can differ (Telegram's "Not connected" is retryable while the bot client
    rebuilds, permanent when the fatal is not). Downstream redelivery gates (cron's ledger queue)
    must not re-derive that verdict from the string, so it rides the exception.
    """

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.send_retryable = retryable


@dataclass
class DeliveryTarget:
    """One target: "origin", "local", "telegram" (home channel) or "telegram:123456[:thread]"."""
    platform: Platform
    chat_id: Optional[str] = None  # None means use home channel
    thread_id: Optional[str] = None
    is_origin: bool = False
    is_explicit: bool = False  # True if chat_id was explicitly specified
    # Raw target string when the platform name is unknown. The platform falls
    # back to LOCAL for routing, but the original name is preserved so
    # deliver() can report {success: False, error: unknown_platform} instead
    # of silently misrouting to local files.
    unknown_platform: Optional[str] = None

    @classmethod
    def parse(cls, target: str, origin: Optional[SessionSource] = None) -> "DeliveryTarget":
        """Parse "origin" | "local" | "<platform>" | "<platform>:<chat_id>[:<thread_id>]"."""
        target = target.strip()
        if target.lower() == "origin":
            return (cls(platform=origin.platform, chat_id=origin.chat_id, thread_id=origin.thread_id, is_origin=True)
                    if origin else cls(platform=Platform.LOCAL, is_origin=True))
        # Platform names are case-insensitive; chat/thread ids keep case. Unknown platforms ->
        # LOCAL for routing but preserve the raw target so deliver() reports
        # unknown_platform instead of silently saving locally.
        parts = target.split(":", 2)
        try:
            platform = Platform(parts[0].lower())
        except ValueError:
            return cls(platform=Platform.LOCAL, unknown_platform=target)
        return (cls(platform=platform, chat_id=parts[1], thread_id=parts[2] if len(parts) > 2 else None, is_explicit=True)
                if len(parts) > 1 else cls(platform=platform))

    def to_string(self) -> str:
        """Convert back to string format."""
        if self.is_origin:
            return "origin"
        if self.unknown_platform is not None:
            return self.unknown_platform
        if self.platform == Platform.LOCAL:
            return "local"
        parts = [self.platform.value, self.chat_id, self.thread_id if self.chat_id else None]
        return ":".join(p for p in parts if p)


async def _ensure_named_dm_topic(adapter: Any, chat_id: str, name: str, *, refresh: bool) -> str:
    """Create (or force-recreate) a named Telegram private DM topic; return its thread id."""
    verb, ensure_dm_topic = "refresh" if refresh else "create", getattr(adapter, "ensure_dm_topic", None)
    if ensure_dm_topic is None:
        raise RuntimeError(f"Telegram adapter cannot {verb} named private DM topics")
    # The topic is persisted in the bot owner's config.yaml, not that of the profile delivering
    # through it (a credentialless satellite's cron job sends via the primary's bot).
    from hermes_constants import get_routing_process_hermes_home, reset_hermes_home_override, set_hermes_home_override
    owner = getattr(adapter, "_owner_profile", None)  # None = the launch (primary) profile's bot
    if isinstance(owner, str) and owner:
        from hermes_cli.profiles import get_profile_dir
        token = set_hermes_home_override(get_profile_dir(owner))
    else:
        token = set_hermes_home_override(get_routing_process_hermes_home())
    try:
        thread_id = await ensure_dm_topic(chat_id, name, **({"force_create": True} if refresh else {}))
    finally:
        reset_hermes_home_override(token)
    if not thread_id:
        raise RuntimeError(f"Failed to {verb} Telegram private DM topic '{name}'")
    return str(thread_id)


async def resolve_named_dm_topic_for_replay(
    adapter: Any, platform: Any, chat_id: Any, thread_id: Optional[str]
) -> Optional[str]:
    """Resolve a ledgered Telegram DM-topic *name* to its thread id before a replay send.

    A ledger row stores the target's ``thread_id`` as it was when the live send failed. For
    ``telegram:<positive chat id>:<topic name>`` that is the NAME, not a number: the live router
    resolves it through the adapter, but the Bot API cannot look a topic up by name (#80483) and
    the adapter casts the routing id with ``int()``. A replay that passes the name straight
    through therefore fails every attempt with ``invalid literal for int()`` and the owed text is
    lost without a trace. Resolve through the live adapter, exactly as the live lane does.

    A relay-fronted row keeps its thread id untouched: the relay forwards the payload to the
    machine that owns the bot, and this process has no Telegram topic lookup for it.
    """
    if not thread_id or platform != Platform.TELEGRAM:
        return thread_id
    if getattr(adapter, "platform", None) is Platform.RELAY:
        return thread_id
    if _looks_like_int(str(thread_id)) or not looks_like_telegram_private_chat_id(str(chat_id)):
        return thread_id
    return await _ensure_named_dm_topic(adapter, str(chat_id), str(thread_id), refresh=False)


async def replay_send_metadata(adapter: Any, platform: Any, row: dict) -> Optional[dict]:
    """Send metadata for a ledgered replay: a named Telegram DM topic is resolved before the send."""
    thread_id = row.get("thread_id")
    if not thread_id:
        return None
    return {"thread_id": await resolve_named_dm_topic_for_replay(adapter, platform, row["chat_id"], thread_id)}


class DeliveryRouter:
    """Resolves delivery targets and dispatches messages to platform adapters."""

    def __init__(self, config: GatewayConfig, adapters: dict[Platform, Any] | None = None,
                 dead_targets: Optional[DeadTargetRegistry] = None):  # profile-local registry when omitted
        self.config = config
        self.adapters = adapters or {}
        self.output_dir = get_hermes_home() / "cron" / "output"
        self.dead_targets = dead_targets or DeadTargetRegistry()

    async def deliver(self, content: str, targets: list[DeliveryTarget], job_id: Optional[str] = None,
                      job_name: Optional[str] = None, metadata: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Deliver content to all targets; returns per-target results keyed by target string."""
        results = {}
        for target in targets:
            if target.unknown_platform is not None:
                results[target.to_string()] = {
                    "success": False, "error": f"unknown_platform: {target.unknown_platform}"}
                continue
            # Skip targets proven permanently unreachable (deleted group, blocked bot, deactivated user) —
            # re-sending each tick wastes flood-control budget. Self-healing: a later successful send
            # clears the flag. LOCAL/origin-without-chat targets are never dead-tracked.
            tracked = target.platform != Platform.LOCAL and target.chat_id
            if tracked and self.dead_targets.is_dead(target.platform.value, target.chat_id):
                logger.info("Skipping delivery to known-dead target %s:%s (send to it again to clear)",
                            target.platform.value, target.chat_id)
                results[target.to_string()] = {"success": False, "skipped": "dead_target",
                                               "error": "target previously confirmed unreachable"}
                continue
            try:
                if target.platform == Platform.LOCAL:
                    result = self._deliver_local(content, job_id, job_name, metadata)
                else:
                    result = await self._deliver_to_platform(target, content, metadata)
                    if target.chat_id and _send_result_error(result) is None:
                        self.dead_targets.clear(target.platform.value, target.chat_id)
                results[target.to_string()] = {"success": True, "result": result}
            except Exception as e:
                # Hard failures raise. Record a whole-chat death so future deliveries short-circuit.
                dead_kind = classify_dead_error(str(e)) if tracked else None
                if dead_kind:
                    self.dead_targets.mark_dead(target.platform.value, target.chat_id,
                                                reason=f"{dead_kind}: {str(e)[:120]}")
                results[target.to_string()] = {"success": False, "error": str(e)}
        return results

    def _deliver_local(self, content: str, job_id: Optional[str], job_name: Optional[str],
                       metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
        """Save content to local files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = self.output_dir / (job_id or "misc") / f"{timestamp}.md"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"# {job_name}" if job_name else "# Delivery Output", "",
                 f"**Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"]
        lines += [f"**Job ID:** {job_id}"] if job_id else []
        lines += [f"**{key}:** {value}" for key, value in (metadata or {}).items()] + ["", "---", "", content]
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return {"path": str(output_path), "timestamp": timestamp}

    def _save_full_output(self, content: str, job_id: str) -> Path:
        """Save full cron output to disk and return the file path."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = get_hermes_home() / "cron" / "output" / f"{job_id}_{timestamp}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def _filter_silence_narration_enabled(self) -> bool:
        """filter silence narration based on gateway config without checking process env"""
        return bool(getattr(self.config, "filter_silence_narration", True))

    def _cap_oversized_output(self, adapter: Any, content: str, job_id: str) -> str:
        """Audit-save oversized cron output; truncate it for non-chunking adapters. Above MAX_PLATFORM_OUTPUT
        the full output is always written to disk as an audit trail, best-effort — a failed save (full disk,
        permissions) never blocks delivery. Non-chunking adapters then get the content truncated with a
        footer pointing to the saved file; ``splits_long_messages`` adapters receive the full payload."""
        if len(content) <= MAX_PLATFORM_OUTPUT:
            return content
        saved_path: Optional[Path] = None
        try:
            saved_path = self._save_full_output(content, job_id)
        except OSError as exc:
            logger.warning("Audit save failed for cron output (%d chars, job=%s): %s — "
                           "delivery proceeds without audit copy", len(content), job_id, exc)
        if getattr(adapter, "splits_long_messages", False):
            if saved_path:
                logger.info("Cron output preserved for chunking adapter (%d chars) — "
                            "full output saved to %s", len(content), saved_path)
            return content
        # The footer needs a valid path: if the best-effort save failed, retry
        # (a failure now is a real delivery problem and propagates).
        saved_path = saved_path or self._save_full_output(content, job_id)
        footer = f"\n\n... [truncated, full output saved to {saved_path}]"
        logger.info("Cron output truncated (%d chars) — full output: %s", len(content), saved_path)
        return content[:max(0, MAX_PLATFORM_OUTPUT - len(footer))] + footer

    async def _deliver_to_platform(self, target: DeliveryTarget, content: str,
                                   metadata: Optional[dict[str, Any]],
                                   transport: Optional[DeliveryTransport] = None,
                                   ) -> dict[str, Any]:
        """Deliver content to a messaging platform.

        ``transport`` carries an already-authorized transport past resolution:
        the cron live lane resolved and authorized it per target (including the
        SharedRouteAdapters satellite grant), and re-resolving from the plain
        adapters dict cannot re-derive that grant under satellite config
        (#115656). Omitted (None) preserves resolution for every other caller.
        """
        if transport is None:
            transport = resolve_delivery_transport(target.platform, self.config, self.adapters)
        if transport is None:
            raise ValueError(f"No adapter configured for {target.platform.value}")
        if not target.chat_id:
            raise ValueError(f"No chat ID for {target.platform.value} delivery")
        adapter = transport.adapter
        content = self._cap_oversized_output(adapter, content, (metadata or {}).get("job_id", "unknown"))

        # Substrate-level anti-loop guard: drop hallucinated "silence narration" (*(silent)*, 🔇, a bare ".")
        # before it reaches any adapter — in bot-to-bot channels these mirror back and forth until a model
        # crashes with "no content after all retries"; prompt rules drift across providers, so this single
        # chokepoint covers every platform. Local/file delivery is never filtered (saved silence has no loop
        # risk). Cron output is an ARTIFACT, not model chatter: a legitimately terse job ("...", a single 🔇)
        # has no mirror loop, and dropping it while returning success is how a cron gets logged as delivered
        # with nothing on the wire. Cron sends carry job_id in metadata; everything else is filtered.
        # See #77763.
        is_cron_artifact = "job_id" in (metadata or {})
        if self._filter_silence_narration_enabled() and not is_cron_artifact and _is_silence_narration(content):
            logger.warning("Dropped silence-narration outbound to %s (chat=%s, %d chars)",
                           target.platform.value, target.chat_id, len(content))
            return {"success": True, "filtered": "silence_narration", "delivered": False}

        send_metadata = dict(metadata or {})
        home = self.config.get_home_channel(target.platform) if transport.is_relay else None
        if home is not None and home.chat_id == target.chat_id:
            send_metadata.update({k: v for k, v in (("user_id", home.user_id), ("scope_id", home.scope_id)) if v})

        # Caller-supplied thread routing always wins over target.thread_id.
        named_topic: Optional[str] = None  # named Telegram private topic created for this send
        thread_id = target.thread_id
        if thread_id and not any(key in send_metadata for key in _THREAD_ROUTING_KEYS):
            send_metadata["thread_id"] = thread_id
            if target.platform == Platform.TELEGRAM and looks_like_telegram_private_chat_id(target.chat_id):
                if not _looks_like_int(thread_id):
                    # Named topic: create via createForumTopic, use message_thread_id directly.
                    named_topic = thread_id
                    send_metadata["thread_id"] = await _ensure_named_dm_topic(adapter, target.chat_id, thread_id, refresh=False)
                    send_metadata["telegram_dm_topic_created_for_send"] = True
                elif send_metadata.get("telegram_reply_to_message_id") is None:
                    # Legacy numeric private topic ids not created by this send path need a reply
                    # anchor to stay visible in the requested lane.
                    raise RuntimeError(
                        "Telegram private DM topic delivery requires telegram_reply_to_message_id; "
                        "send to the bare chat or provide a reply anchor"
                    )
                else:
                    send_metadata["telegram_dm_topic_reply_fallback"] = True

        for retry in (False, True):
            result = await transport.send(target.platform, target.chat_id, content, metadata=send_metadata or None)
            error = _send_result_error(result)
            if retry or error is None or not named_topic or "thread not found" not in error.lower():
                break
            # The named topic vanished under us: recreate it once and resend.
            send_metadata["thread_id"] = await _ensure_named_dm_topic(adapter, target.chat_id, named_topic, refresh=True)
            send_metadata["telegram_dm_topic_created_for_send"] = True
        if error is not None:
            from gateway.platforms.base import BasePlatformAdapter
            if BasePlatformAdapter._is_partial_delivery(result):
                raise PartialDeliveryError(error, result)
            raise DeliverySendError(
                error or f"{target.platform.value} delivery failed",
                retryable=_result_field(result, "retryable") is True)
        return result
