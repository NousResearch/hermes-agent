"""Production WebSocket RelayTransport — the gateway's live link to the connector.

The gateway dials OUT to the connector's relay endpoint and speaks the
newline-delimited JSON frame protocol of ``apps/docs/content/en/developer-guide/relay-connector-contract.md``:
gateway -> connector: hello, outbound, interrupt, going_idle, inbound_ack;
connector -> gateway: descriptor, inbound, outbound_result, interrupt_inbound,
going_idle_ack, passthrough_forward. Outbound calls block on a per-request future
keyed by ``requestId`` until the matching ``outbound_result``; a background reader
pumps inbound frames to the registered handler. EXPERIMENTAL schema.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional

from agent.proxy_bypass import is_loopback_host
from gateway.platforms.event import MessageEvent, MessageType, clean_attachment_filename
from gateway.platforms.helpers import tag_safe_display_name
from gateway.session import SessionSource, neutralize_untrusted_inline_text
from gateway.relay.descriptor import CapabilityDescriptor
from gateway.relay.redial_backoff import DEFAULT_FIRST_WINDOW_S, DEFAULT_MAX_WINDOW_S, RedialBackoff
from gateway.relay.transport import InboundHandler, RelayCredentialsMissing
from hermes_cli.urllib_security import require_tls_or_loopback

logger = logging.getLogger(__name__)

try:  # lazy/optional dep — mirrors gateway/platforms/feishu.py
    import websockets
    from websockets.asyncio.client import ClientConnection as _ClientConnection

    class _LoopbackConnect(websockets.connect):
        async def create_connection(self):
            # websockets updates uri between redirects, but reuses the same connect object.
            self.proxy = True if self.uri.lower().startswith("wss://") else None
            return await super().create_connection()

except ImportError:  # pragma: no cover - exercised only when the extra is absent
    websockets = None  # type: ignore[assignment]
    _ClientConnection = object  # type: ignore[assignment,misc]

WEBSOCKETS_AVAILABLE = websockets is not None


class _TlsOrLoopbackHops(_ClientConnection):  # type: ignore[misc,valid-type]
    """Connection for a credentialed dial: every handshake carries the bearer, and websockets
    re-sends it on each redirect hop. It only refuses wss:// -> ws://, so a hop to plaintext
    ws:// off loopback is refused here, after the TCP connect and before the request."""

    async def handshake(self, *args: Any, **kwargs: Any) -> None:
        uri = self.protocol.uri
        if not uri.secure and not is_loopback_host(uri.host):
            raise ConnectionError(
                f"relay redirect to ws://{uri.host} refused: credentials go only over wss:// or to localhost")
        await super().handshake(*args, **kwargs)

_HANDSHAKE_TIMEOUT_S = 30.0
_OUTBOUND_TIMEOUT_S = 30.0
_WAKE_RECONNECT_WAIT_S = 5.0
# Bridge a restart only for user-facing deliveries. Control traffic (typing,
# lookups, teardown, etc.) must not queue behind a disconnected socket.
_RECONNECT_DELIVERY_OPS = frozenset({"send", "send_media", "follow_up", "edit", "prompt"})
# Bound on each of the three sequential teardown awaits (supervisor, reader,
# ws.close) so a wedged peer cannot stall adapter.disconnect past the runner's
# default 5s budget.
_TEARDOWN_AWAIT_TIMEOUT_S = 1.0
# Max drain for in-flight outbound frames at disconnect: long enough for a
# platform edit round-trip through the connector, short enough that shutdown
# stays snappy when the connector is gone. Clamped at disconnect time so drain +
# teardown stay inside the runner's adapter-disconnect budget: blowing it cancels
# teardown mid-drain and leaves callers blocked on _OUTBOUND_TIMEOUT_S.
_DISCONNECT_DRAIN_GRACE_S = 5.0
# Ops whose reader-exit settlement is "possibly delivered" rather than failed:
# the connector may have posted the attachment before the socket died, and its
# consumers (send_message, cron) re-send or notify on a definite failure, which
# would post it twice. Every other op keeps the definite connection-lost result.
_AMBIGUOUS_ON_READER_EXIT_OPS = frozenset({"send_media"})


class _PendingRequest(asyncio.Future):
    """An outbound request's ack future that remembers the action op it carries,
    so a reader exit can settle it by kind without a parallel map."""

    def __init__(self, op: str, *, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(loop=loop)
        self.op = op
# Private-use close code the connector sends when it rejects/revokes a gateway's
# WS upgrade auth. Received AFTER a successful handshake it means the per-gateway
# secret was revoked (opt-out / deprovision) — terminal, no reconnect.
_RELAY_UNAUTHORIZED_CLOSE_CODE = 4401


def _disconnect_drain_grace_s(budget_s: Optional[float] = None) -> float:
    """Effective drain grace: clamped to the caller's REMAINING disconnect budget
    (None mirrors the runner's env default so the transport imports without the
    runner), reserving the three sequential teardown awaits plus a small margin."""
    budget = _env_disconnect_budget_s() if budget_s is None else max(0.0, budget_s)
    reserved = 3 * _TEARDOWN_AWAIT_TIMEOUT_S + 0.5
    return max(0.0, min(_DISCONNECT_DRAIN_GRACE_S, budget - reserved))


def _env_disconnect_budget_s() -> float:
    """The runner's adapter-disconnect budget (same env var + default as
    gateway/run.py:_adapter_disconnect_timeout_secs), apportioned by callers
    across go_idle / monitor teardown / drain."""
    budget = 5.0
    raw = os.getenv("HERMES_GATEWAY_ADAPTER_DISCONNECT_TIMEOUT", "").strip()
    if raw:
        with contextlib.suppress(ValueError):
            budget = max(0.0, float(raw))
    return budget

# Close REASON a connector attaches to a 4401 when the upgrade token merely
# EXPIRED (vs. the secret being revoked). A 4401 with this reason is never a
# revocation. Connectors predating the reason send plain "unauthorized".
_RELAY_EXPIRED_CLOSE_REASON = "expired"


def _ws_dial_url(url: str) -> str:
    """Normalize the configured connector BASE URL to the ``ws(s)://…/relay`` dial target.

    ``https -> wss`` / ``http -> ws`` (websockets.connect rejects http schemes) and
    the path must end in ``/relay`` (the connector 400s any other upgrade path).
    Idempotent on an already-normalized URL.
    """
    raw = (url or "").strip()
    if raw.startswith("https://"):
        raw = "wss://" + raw[len("https://"):]
    elif raw.startswith("http://"):
        raw = "ws://" + raw[len("http://"):]
    raw = raw.rstrip("/")
    if not raw.endswith("/relay"):
        raw = f"{raw}/relay"
    return raw


def _render_relay_context(context: Any) -> Optional[str]:
    """Flatten the connector's read-only ``context`` list (oldest→newest) into the
    ``MessageEvent.channel_context`` string history-backfill already uses.

    Reference only — never triggers the agent. None when there is no usable context
    so ``channel_context`` stays unset. Never raises: a malformed payload must not
    break delivery of the already-admitted turn.
    """
    if not context or not isinstance(context, list):
        return None
    lines: list[str] = []
    for item in context:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not text:
            continue
        src = item.get("source") or {}
        src = src if isinstance(src, dict) else {}
        # Other participants set both fields: each message stays on one line that opens with its author, so
        # none can start a line that reads as a heading, another author or the "[New message]" marker.
        author = (tag_safe_display_name(src.get("user_name") or "")
                  or tag_safe_display_name(src.get("user_id") or "") or "unknown")
        lines.append(f"{author}: {neutralize_untrusted_inline_text(text, max_chars=0)}")
    if not lines:
        return None
    return "[Recent channel messages]\n" + "\n".join(lines)


def _normalize_slack_parent_command(text: str, message_type: MessageType) -> tuple[str, MessageType]:
    """Mirror native Slack ``/hermes`` routing for authenticated relay text."""
    parent_parts = text.strip().split(maxsplit=1)
    if not parent_parts or parent_parts[0] != "/hermes":
        return text, message_type

    from hermes_cli.commands_platforms import slack_subcommand_map

    payload = parent_parts[1].strip() if len(parent_parts) > 1 else ""
    subcommand_map = slack_subcommand_map()
    subcommand_map["compact"] = "/compress"
    first_word = payload.split()[0] if payload else ""

    if first_word in subcommand_map:
        rest = payload[len(first_word) :].strip()
        normalized = f"{subcommand_map[first_word]} {rest}".strip()
    else:
        normalized = payload or "/help"

    normalized_type = MessageType.COMMAND if normalized.startswith("/") else MessageType.TEXT
    return normalized, normalized_type


def _per_url_from_wire(raw: dict[str, Any], key: str) -> list[str]:
    """``media[].<key>`` per ``media_urls`` entry, resolved BY URL LOOKUP; ``""`` when unmatched.

    INVARIANT: always the same length as ``media_urls`` (padded with ``""``), or
    empty when there are no urls — consumers index the lists pairwise, so a
    short list would shift later entries onto the wrong url. Never by position:
    the two wire fields are independent and may disagree in order.
    """
    urls = raw.get("media_urls")
    if not isinstance(urls, list) or not urls:
        return []
    media = raw.get("media")
    by_url: dict[str, str] = {
        m["url"]: v if isinstance(v := m.get(key), str) else ""
        for m in (media if isinstance(media, list) else [])
        if isinstance(m, dict) and isinstance(m.get("url"), str) and m["url"]
    }
    return [by_url.get(u, "") if isinstance(u, str) else "" for u in urls]


def _media_types_from_wire(raw: dict[str, Any]) -> list[str]:
    """Per-attachment MIME types, parallel to ``media_urls`` (see ``_per_url_from_wire``).
    A url with no match keeps ``""`` (message-level classification)."""
    types = _per_url_from_wire(raw, "mime")
    missing = sum(1 for t in types if not t)
    if missing and isinstance(raw.get("media"), list) and raw["media"]:
        logger.debug(
            "relay inbound: %d/%d media_urls had no matching media[] mime", missing, len(types)
        )
    return types


def _media_filenames_from_wire(raw: dict[str, Any]) -> list[str]:
    """Per-attachment original filenames, parallel to ``media_urls``; ``""`` = not supplied."""
    return [clean_attachment_filename(n) for n in _per_url_from_wire(raw, "filename")]


def _event_from_wire(raw: dict[str, Any]) -> MessageEvent:
    """Rebuild a MessageEvent from the connector's normalized inbound payload (§3).
    Unknown platforms fall back to RELAY, unknown message types to TEXT."""
    src = raw.get("source", {}) or {}
    from gateway.config import Platform

    try:
        platform_enum = Platform(src.get("platform", "relay"))
    except ValueError:
        platform_enum = Platform.RELAY

    source = SessionSource(
        platform=platform_enum,
        chat_id=src.get("chat_id", ""),
        chat_type=src.get("chat_type", "dm"),
        chat_name=src.get("chat_name"),
        user_id=src.get("user_id"),
        # Native adapters surface the DISPLAY name, so prefer it over the raw
        # username. Session keys derive from user_id, so this is presentation-only.
        user_name=(src.get("user_display_name") or src.get("user_name") or src.get("user_handle")),
        thread_id=src.get("thread_id"),
        chat_topic=src.get("chat_topic"),
        user_id_alt=src.get("user_id_alt"),
        chat_id_alt=src.get("chat_id_alt"),
        scope_id=src.get("scope_id"),
        parent_chat_id=src.get("parent_chat_id"),
        message_id=src.get("message_id"),
        # Multiplex mode: the connector stamps the target Hermes profile; None on
        # a single-profile gateway keeps the legacy ``agent:main`` namespace.
        profile=src.get("profile"),
        # Connector-stamped auto-thread markers light the same semantic-rename
        # lane native Discord uses.
        auto_thread_created=bool(src.get("auto_thread_created", False)),
        auto_thread_initial_name=src.get("auto_thread_initial_name"),
        # Thread id this channel message's reply WILL be auto-threaded into, so the
        # initiating message and its in-thread follow-ups share ONE session.
        prospective_thread_id=src.get("prospective_thread_id"),
        # Stamped here, never read off the wire: this event arrived over the
        # authenticated relay WS. Authz keys upstream trust off THIS flag, not
        # ``platform`` (which is the UNDERLYING platform, not ``relay``).
        delivered_via_upstream_relay=True,
    )
    try:
        msg_type = MessageType(raw.get("message_type", "text"))
    except ValueError:
        msg_type = MessageType.TEXT

    text = raw.get("text", "")
    if platform_enum == Platform.SLACK:
        # Slack slash text arrives over the relay bypassing the native command
        # callback; normalize at the wire boundary so adapter gates see the real
        # gateway command rather than the legacy `hermes` parent name.
        text, msg_type = _normalize_slack_parent_command(text, msg_type)

    reply_to = raw.get("reply_to") or {}
    prompt_response = raw.get("prompt_response")
    return MessageEvent(
        text=text,
        message_type=msg_type,
        source=source,
        message_id=raw.get("message_id"),
        reply_to_message_id=raw.get("reply_to_message_id"),
        reply_to_text=reply_to.get("text"),
        reply_to_author_name=reply_to.get("author"),
        reply_to_is_own_message=bool(reply_to.get("is_own", False)),
        media_urls=raw.get("media_urls") or [],
        # Parallel to media_urls; run.py's per-attachment classifiers consult
        # media_types[i] FIRST (routes a relayed image/document/voice like native).
        media_types=_media_types_from_wire(raw),
        # Original names (wire media[].filename); media_urls become random temp paths once
        # localized, so this is the only place the user's filename survives.
        media_filenames=_media_filenames_from_wire(raw),
        channel_context=_render_relay_context(raw.get("context")),
        # Structured interactive-prompt reply, verbatim off the wire; the adapter
        # consumes it to resolve pending approvals/confirms/clarifies.
        prompt_response=dict(prompt_response) if isinstance(prompt_response, dict) else None,
    )


@dataclass
class PassthroughForward:
    """A connector-forwarded passthrough-plane request (§5.1): the connector answered
    the provider's latency-critical ACK at its edge, then forwarded the sanitized
    request. ``body`` is the exact decoded bytes; ``headers`` preserve arrival order."""

    platform: str
    bot_id: str
    method: str
    path: str
    headers: list[tuple[str, str]]
    body: bytes
    # Multiplex-mode target profile, mirroring the inbound frame's SessionSource;
    # None keeps the legacy ``agent:main`` namespace. Without it a relayed Discord
    # slash-command/button/modal fell back to agent:main even when the equivalent
    # plain message routed to the right profile.
    # Mirrors the ``profile`` field _event_from_wire already carries on the ``inbound`` frame's
    # SessionSource (#60586) — the connector stamps it when NAS resolves the target profile for a
    # Team-Gateway interaction; absent for a single-profile gateway, where it stays None and session keys
    # keep the legacy ``agent:main`` namespace.
    profile: Optional[str] = None


def _passthrough_from_wire(raw: dict[str, Any]) -> PassthroughForward:
    """Rebuild a PassthroughForward from the wire frame (body base64-decoded). No
    verification here: the connector is the trust boundary and verified at the edge."""
    import base64

    try:
        body = base64.b64decode(raw.get("bodyB64", "") or "")
    except Exception:
        body = b""
    headers = [
        (str(pair[0]), str(pair[1]))
        for pair in (raw.get("headers", []) or [])
        if isinstance(pair, (list, tuple)) and len(pair) == 2
    ]
    return PassthroughForward(
        platform=str(raw.get("platform", "")), bot_id=str(raw.get("botId", "")),
        method=str(raw.get("method", "")), path=str(raw.get("path", "")), headers=headers,
        body=body, profile=raw.get("profile"),
    )


async def _await_bounded(aw: Awaitable[Any]) -> None:
    """Best-effort teardown await: bounded, swallows timeout/cancel/errors."""
    try:
        await asyncio.wait_for(aw, timeout=_TEARDOWN_AWAIT_TIMEOUT_S)
    except (TimeoutError, asyncio.CancelledError, Exception):
        pass


# Ceiling on the brokered-suspend redial hold. Must outlast the client's own
# broker deadline (scale_to_zero.BROKERED_SUSPEND_TIMEOUT_S) or the supervisor
# reconnects while the stop is still in flight.
REDIAL_HOLD_MAX_S = 60.0


# Dial URLs whose connector closed 4401 on an upgrade that carried NO credentials. That
# answer is definitive (the connector requires a per-gateway secret and this process has
# none), and the reconnect watcher builds a fresh transport on every pass, so the fact is
# kept process-wide: until credentials exist, dialing that URL again only produces another
# 4401, which is how a fleet of agents whose boot provision was refused dialed the
# connector hundreds of times an hour. A connector that accepts uncredentialed upgrades
# (dev, test harnesses) never lands here. Re-registering the relay adapter
# (``register_relay_adapter``) forgets the URL, so a connector switched to accept
# uncredentialed upgrades is tried again on the next registration or gateway restart.
_CREDENTIALS_REQUIRED_URLS: set[str] = set()


def forget_credentials_refusal(url: str) -> None:
    """Allow uncredentialed dials to ``url`` again (the relay adapter was re-registered)."""
    _CREDENTIALS_REQUIRED_URLS.discard(_ws_dial_url(url))


def _credentials_missing_message() -> str:
    """Why the relay is not connected, with the last provision error when known."""
    from gateway.relay import relay_provision_problem

    problem = relay_provision_problem()
    return (
        "relay not connected: the connector requires per-gateway credentials and none were "
        "issued; self-provision keeps retrying"
        + (f" (last provision error: {problem})" if problem else "")
    )


class WebSocketRelayTransport:
    """RelayTransport over a WebSocket connection the gateway dials to the connector."""

    def __init__(
        self,
        url: str,
        platform: str,
        bot_id: str,
        *,
        identities: Optional[list[tuple[str, str]]] = None,
        connect_timeout_s: float = _HANDSHAKE_TIMEOUT_S,
        outbound_timeout_s: float = _OUTBOUND_TIMEOUT_S,
        gateway_id: Optional[str] = None,
        upgrade_secret: Optional[str] = None,
        reconnect: bool = False,
        reconnect_backoff_s: float = DEFAULT_FIRST_WINDOW_S,
        reconnect_max_backoff_s: float = DEFAULT_MAX_WINDOW_S,
    ) -> None:
        if not WEBSOCKETS_AVAILABLE:
            raise RuntimeError(
                "WebSocketRelayTransport requires the 'websockets' package "
                "(a hermes-agent core dependency)."
            )
        self._url = _ws_dial_url(url)
        self._platform = platform
        self._bot_id = bot_id
        # Every (platform, bot_id) this gateway fronts on this one WS: one `hello`
        # per identity; the first is the default an untagged outbound falls back to.
        self._identities = list(identities) if identities else [(platform, bot_id)]
        self._connect_timeout_s = connect_timeout_s
        self._outbound_timeout_s = outbound_timeout_s
        # Upgrade auth: with a per-gateway secret the gateway presents an HMAC
        # bearer keyed by gateway_id; absent -> unauthenticated upgrade.
        self._gateway_id = gateway_id
        self._upgrade_secret = upgrade_secret

        # Reconnect supervisor: re-dial + re-handshake after an UNEXPECTED close
        # (not disconnect()), which makes the connector drain this instance's
        # buffered backlog on the new handshake. Off by default (stub/tests).
        # Waits are full-jitter exponential (see redial_backoff): a connector restart
        # drops the whole fleet at once, and a fixed delay re-dials it all at once.
        self._reconnect = reconnect
        self._redial = RedialBackoff(reconnect_backoff_s, reconnect_max_backoff_s)
        self._redial_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
        self._supervisor: Optional[asyncio.Task[None]] = None
        # Dormant close (go_dormant) is distinct from disconnect() (terminal) and
        # an unexpected close (fast re-dial): the socket closes WITHOUT _closing,
        # so the reader still arms the supervisor, but it polls on the dormant
        # cadence so it does not fight the platform's suspend window. Dormancy
        # ends when the new connector acknowledges its first identity.
        self._dormant = False
        self._wake_pending = False
        self._dormant_generation = 0
        self._wake_progress = asyncio.Event()
        # Only wait for identities this connector has actually served. Some
        # deployments deliberately leave a subset of hellos unanswered.
        self._served_platforms: set[str] = set()
        self._dormant_redial_s = 1.0
        # Set while a NAS-brokered suspend is in flight. See _await_redial_hold.
        self._redial_held = False
        self._redial_release = asyncio.Event()
        # Ceiling, so a suspend that never lands cannot strand us offline.
        self._redial_hold_max_s = REDIAL_HOLD_MAX_S

        self._ws: Any = None
        self._reader: Optional[asyncio.Task[None]] = None
        self._inbound: Optional[InboundHandler] = None
        self._on_platform_ready: Optional[Callable[[str], None]] = None
        # Frames this transport has tried to write. Unchanged across a send, it proves that
        # send wrote nothing; nothing read off the wire can assert that.
        self.write_attempts = 0
        self._inbound_acks: set[asyncio.Task[None]] = set()  # ACKs of off-reader admissions
        self._interrupt_inbound_handler: Any = None
        self._passthrough_handler: Any = None
        # `_descriptor` is the FIRST (primary-identity) descriptor; the map holds
        # one per hello'd identity, keyed by platform (descriptor_for_platform).
        self._descriptor: Optional[CapabilityDescriptor] = None
        self._descriptors_by_platform: dict[str, CapabilityDescriptor] = {}
        self._descriptor_ready: asyncio.Future[CapabilityDescriptor] | None = None
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._going_idle_ack: asyncio.Future[None] | None = None
        self._closing = False
        # A 4401 close AFTER at least one successful handshake means the connector
        # REVOKED this gateway's secret (opt-out): terminal, stop reconnecting.
        # A 4401 BEFORE any handshake is a cold-start race and stays retryable.
        self._handshake_succeeded = False
        self._auth_revoked = False
        # Expired-vs-revoked ambiguity: the connector closes 4401 for BOTH a
        # revoked secret and a merely EXPIRED upgrade token (make_upgrade_token
        # TTL is 300s). A scale-to-zero suspend that lands between minting the
        # token and the connector verifying it produces exactly that (incident
        # 2026-09-02: dial froze mid-flight, resumed with a stale token, got
        # 4401, and the gateway latched "revoked" -> relay_disabled until a
        # manual restart — the secret was never revoked). So a post-handshake
        # 4401 first earns ONE immediate re-dial with a freshly minted token;
        # only a 4401 against that fresh token latches revocation. This task
        # slot holds that one-shot retry (separate from the backoff supervisor).
        self._auth_retry: Optional[asyncio.Task[None]] = None
        # Connection generation (bumped per dial) and the generation opened BY
        # the fresh-token re-dial. A 4401 on that generation is the second
        # strike (revocation); a 4401 on any later generation is provisional
        # again. Generation-based (not a flag) so a descriptor-then-4401 on the
        # retry connection still counts as the refusal of the fresh token.
        self._dial_generation = 0
        self._auth_retry_generation: Optional[int] = None
        # Set by a provisional 4401; consumed by the next dial whose token
        # reaches an auth outcome (upgrade accepted → that generation is the
        # retry; upgrade 4401'd → judged in _latch_if_fresh_token_refused). A
        # marker, not a dedicated dialer, so the retry can never race a
        # supervisor that is already mid-dial; and it survives non-auth connect
        # failures so a network blip cannot un-mark the real fresh-token dial.
        self._auth_retry_pending = False
        # Whether the dial in flight carried no upgrade credentials (set per dial).
        self._dialed_without_credentials = False

    @property
    def _reconnect_backoff_s(self) -> float:
        """Window of the first re-dial after a drop (the wait is uniform in [0, window])."""
        return self._redial.first_window_s

    @_reconnect_backoff_s.setter
    def _reconnect_backoff_s(self, value: float) -> None:
        self._redial.first_window_s = max(0.0, value)
        self._redial.max_window_s = max(self._redial.max_window_s, self._redial.first_window_s)

    @property
    def _reconnect_max_backoff_s(self) -> float:
        return self._redial.max_window_s

    @_reconnect_max_backoff_s.setter
    def _reconnect_max_backoff_s(self, value: float) -> None:
        self._redial.max_window_s = max(self._redial.first_window_s, value)

    # ── lifecycle ────────────────────────────────────────────────────────
    async def connect(self) -> bool:
        await self._dial_and_start()
        return True

    async def _dial_and_start(self) -> None:
        """Open the socket, start the reader, send hello(s). Used by connect() and
        by the reconnect supervisor / fresh-token retry on a re-dial."""
        headers = self._upgrade_headers()
        if not headers and not self._handshake_succeeded and self._url in _CREDENTIALS_REQUIRED_URLS:
            raise RelayCredentialsMissing(_credentials_missing_message())
        if headers:
            try:
                require_tls_or_loopback(self._url)
            except ValueError as exc:
                raise ConnectionError(f"relay not dialed with credentials: GATEWAY_RELAY_URL {exc}") from exc
        self._dialed_without_credentials = not headers
        # A handshake() still waiting on an earlier dial (its socket dropped before the
        # descriptor; this is the supervisor's re-dial) waits on this one: keep its future,
        # so this dial's descriptor or credentials refusal reaches it.
        if self._descriptor_ready is None or self._descriptor_ready.done():
            self._descriptor_ready = asyncio.get_running_loop().create_future()
        self._dial_generation += 1
        # Fresh handshake generation: a reconnected connector re-sends one
        # descriptor per hello, so stale descriptors must not survive.
        self._descriptor = None
        self._descriptors_by_platform = {}
        # WAN-friendly keepalive: the library default (20s pong deadline) produces
        # spurious `1011 keepalive ping timeout` closes under transient latency /
        # event-loop stalls; 60s tolerates them while detecting a dead link ~90s.
        # happy_eyeballs_delay reaches loop.create_connection (default None = serial
        # walk over AAAA then A): race IPv6/IPv4 so a blackholed IPv6 route costs
        # 250 ms, not the connect timeout (#114265).
        kwargs: dict[str, Any] = {"ping_interval": 30, "ping_timeout": 60, "happy_eyeballs_delay": 0.25}
        connect = websockets.connect  # ty: ignore[missing-union-attribute]  # __init__ refuses without websockets
        if headers:
            kwargs["additional_headers"] = headers
            kwargs["create_connection"] = _TlsOrLoopbackHops
            if self._url.lower().startswith("ws://"):
                # Plaintext is allowed only to loopback (checked above): dial it directly so
                # the bearer never reaches an HTTP proxy in clear text.
                connect = _LoopbackConnect
        self._ws = await connect(self._url, **kwargs)
        if self._auth_retry_pending:
            # The upgrade was ACCEPTED, so this connection's freshly minted token
            # reached an auth outcome: it is the fresh-token retry generation. A
            # 4401 on it (after the descriptor) is the second strike. Stamped
            # here, not before connect(), so a non-auth connect failure (network,
            # timeout) leaves the marker for the dial that actually gets judged.
            self._auth_retry_generation = self._dial_generation
            self._auth_retry_pending = False
        self._reader = asyncio.create_task(self._read_loop(), name="relay-ws-reader")
        # One hello PER fronted identity; the connector accumulates them (first
        # sets the session default). The FIRST descriptor resolves handshake().
        for platform, bot_id in self._identities:
            hello: dict[str, Any] = {"type": "hello", "platform": platform, "botId": bot_id}
            # Declare the slash-command set on the Discord hello so the connector
            # (which holds the bot token) reconciles Discord's registration.
            # Enrichment only — never blocks the handshake; a connector predating the
            # field ignores it. Only Discord has an app-command registry.
            if platform == "discord":
                try:
                    from gateway.relay.command_manifest import build_relay_command_manifest

                    hello["command_manifest"] = build_relay_command_manifest()
                except Exception:
                    logger.debug("relay command manifest build failed", exc_info=True)
            try:
                await self._send(hello)
            except Exception as exc:
                # The connector may close the uncredentialed socket before the hello lands:
                # either this send sees the 4401, or the reader saw it first and already
                # dropped the socket (the send then fails as "not connected").
                if self._mark_if_credentials_required(exc) or self._refused_without_credentials():
                    raise self._credentials_missing() from exc
                raise
        # The reader that this dial installed may have died while the hellos were
        # in flight (the reader does not arm a dialer while one is live — that is
        # THIS dial's job). Report it as a failed dial so the caller re-dials;
        # returning "connected" here would leave no dialer and a dead transport.
        if self._reader.done():
            if self._refused_without_credentials():
                raise self._credentials_missing()
            raise ConnectionError("relay ws closed during hello")

    def _refused_without_credentials(self) -> bool:
        """This uncredentialed pre-handshake dial targets a URL the connector refused so."""
        return (
            not self._handshake_succeeded
            and self._dialed_without_credentials
            and self._url in _CREDENTIALS_REQUIRED_URLS
        )

    def _credentials_missing(self) -> RelayCredentialsMissing:
        """The one error every missing-credential exit raises. A connect() that fails this
        way never reaches handshake(), so the pending descriptor future is settled here
        and its exception marked observed (no 'exception was never retrieved' noise)."""
        exc = RelayCredentialsMissing(_credentials_missing_message())
        fut = self._descriptor_ready
        if fut is not None:
            if not fut.done():
                fut.set_exception(exc)
            if not fut.cancelled():
                fut.exception()
        return exc

    def _mark_if_credentials_required(self, exc: BaseException) -> bool:
        """True (and remember the URL) when ``exc`` is the connector's 4401 for an
        upgrade that carried no credentials: only provisioning changes that answer."""
        # A connector that already accepted an uncredentialed upgrade from this transport
        # does not require credentials; its later 4401 is the revocation path's business.
        if self._handshake_succeeded or not self._dialed_without_credentials:
            return False
        if self._close_code_of(exc) != _RELAY_UNAUTHORIZED_CLOSE_CODE:
            return False
        _CREDENTIALS_REQUIRED_URLS.add(self._url)
        return True

    def _upgrade_headers(self) -> dict[str, str]:
        """``Authorization: Bearer <signed token>`` for the WS upgrade, or {} when
        no secret is configured (the connector closes 4401 on a bad/missing one)."""
        if not (self._upgrade_secret and self._gateway_id):
            return {}
        from gateway.relay.auth import make_upgrade_token

        return {"Authorization": f"Bearer {make_upgrade_token(self._gateway_id, self._upgrade_secret)}"}

    async def disconnect(self, *, budget_s: Optional[float] = None) -> None:
        """Tear down the socket, draining in-flight outbound frames first.
        ``budget_s`` is the REMAINING wall-clock budget the caller can spend here;
        None applies the env-mirrored runner default."""
        self._closing = True
        if hasattr(self, "_wake_progress"):
            self._wake_progress.set()
        try:
            # A trailing outbound frame (typically the turn's finalize edit) may
            # still await its outbound_result; failing it immediately loses a
            # message the connector was about to ack. asyncio.wait (not
            # wait_for+gather): on timeout it must NOT cancel the futures — the
            # finally below owns their terminal state.
            pending = [f for f in self._pending.values() if not f.done()]
            if pending:
                grace = _disconnect_drain_grace_s(budget_s)
                if grace > 0:
                    with contextlib.suppress(Exception):  # grace is best-effort
                        await asyncio.wait(pending, timeout=grace)
            # getattr default: some teardown tests build the transport via
            # object.__new__, so _auth_retry may be absent.
            for attr in ("_supervisor", "_auth_retry", "_reader"):
                task = getattr(self, attr, None)
                if task is not None:
                    task.cancel()
                    await _await_bounded(task)
                    setattr(self, attr, None)
            if self._ws is not None:
                await _await_bounded(self._ws.close())
                self._ws = None
        finally:
            # Fail in-flight waiters so callers don't hang. In a finally so a
            # cancellation landing anywhere above (runner budget, outer cleanup
            # deadline) can NEVER leave a registered future unresolved for the
            # full _OUTBOUND_TIMEOUT_S. Idempotent: done futures are skipped.
            closed = RuntimeError("relay transport closed")
            self._fail_pending(lambda fut: fut.set_exception(closed))
            if self._going_idle_ack is not None and not self._going_idle_ack.done():
                self._going_idle_ack.set_exception(closed)

    def _fail_pending(self, settle: Callable[[asyncio.Future[dict[str, Any]]], None]) -> None:
        """Settle every unresolved pending future via ``settle`` and clear the map.
        list() snapshot: settling wakes waiters whose finally-pop mutates the dict."""
        for fut in list(self._pending.values()):
            if not fut.done():
                settle(fut)
        self._pending.clear()

    @staticmethod
    def _settle_connection_lost(fut: asyncio.Future[dict[str, Any]]) -> None:
        result: dict[str, Any] = {"success": False, "error": "relay transport connection lost"}
        if getattr(fut, "op", None) in _AMBIGUOUS_ON_READER_EXIT_OPS:
            result["ambiguous"] = True
        fut.set_result(result)

    async def handshake(self) -> CapabilityDescriptor:
        if self._descriptor is not None:
            return self._descriptor
        if self._descriptor_ready is None:
            raise RuntimeError("handshake() called before connect()")
        return await asyncio.wait_for(self._descriptor_ready, timeout=self._connect_timeout_s)

    def descriptor_for_platform(self, platform: str) -> Optional[CapabilityDescriptor]:
        """The negotiated descriptor for one fronted platform (per-chat caps), or None."""
        return self._descriptors_by_platform.get(platform)

    @property
    def auth_revoked(self) -> bool:
        """True once the connector closed 4401 AFTER a successful handshake — the
        per-gateway secret was revoked. Terminal: no reconnect."""
        return self._auth_revoked

    def set_inbound_handler(self, handler: InboundHandler) -> None:
        self._inbound = handler

    def set_platform_ready_handler(self, handler: Callable[[str], None]) -> None:
        """Notify once per acknowledged platform on each connection."""
        self._on_platform_ready = handler

    def is_platform_ready(self, platform: str) -> bool:
        return not self._closing and self._ws is not None and platform in self._descriptors_by_platform

    def set_interrupt_inbound_handler(self, handler: Any) -> None:
        """Register the callback for connector->gateway interrupt_inbound frames."""
        self._interrupt_inbound_handler = handler

    def set_passthrough_handler(self, handler: Any) -> None:
        """Register ``handler(forward, buffer_id)`` for passthrough_forward frames (§5.1)."""
        self._passthrough_handler = handler

    # ── outbound ─────────────────────────────────────────────────────────
    async def send_outbound(
        self, action: dict[str, Any], *, platform: Optional[str] = None
    ) -> dict[str, Any]:
        return await self._request_response(action, platform=platform)

    async def send_follow_up(
        self, action: dict[str, Any], *, platform: Optional[str] = None
    ) -> dict[str, Any]:
        # Same outbound frame; the connector dispatches by action.op. Kept as a
        # distinct method to satisfy the transport Protocol.
        return await self._request_response(action, platform=platform)

    def _bot_id_for(self, platform: Optional[str]) -> Optional[str]:
        """The bot_id hello'd for ``platform``, or None when we don't front it.

        A per-frame ``platform`` must ride with its MATCHING botId: the connector
        validates against its accumulated ``platform:botId`` set, and the session
        default botId belongs to the first identity only. For a platform we don't
        front the connector rejects the frame with a structured failure — never a
        wrong-credential send.
        """
        if not platform:
            return None
        return next((b for p, b in self._identities if p == platform), None)

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        result = await self._request_response({"op": "get_chat_info", "chat_id": chat_id})
        # The connector answers chat-info inside the outbound_result envelope.
        info = result.get("chat_info") or result
        return {"name": info.get("name", chat_id), "type": info.get("type", "dm")}

    async def send_interrupt(self, session_key: str, reason: Optional[str] = None) -> None:
        await self._send({"type": "interrupt", "session_key": session_key, "reason": reason})

    # ── going-idle / buffered-flip (§5.3) ────────────────────────────────
    async def go_idle(self, timeout_s: float = 10.0) -> bool:
        """Ask the connector to flip this instance to buffered-only.

        Awaits the connector-AUTHORITATIVE ``going_idle_ack``. False on timeout /
        not-connected (the caller closes anyway). The read loop keeps serving until
        the ack, so an event landing in the flip window is delivered live, not lost.
        """
        if self._ws is None:
            return False
        self._going_idle_ack = asyncio.get_running_loop().create_future()
        try:
            await self._send({"type": "going_idle"})
            await asyncio.wait_for(self._going_idle_ack, timeout=timeout_s)
            return True
        except Exception:
            return False
        finally:
            self._going_idle_ack = None

    async def go_dormant(self, timeout_s: float = 10.0) -> bool:
        """Quiesce for a scale-to-zero suspend: go_idle, then close the socket
        WITHOUT setting ``_closing``.

        disconnect() cancels the supervisor (never re-dials on wake, stranding the
        backlog); an unexpected close re-dials immediately (the platform proxy never
        sees load drop, never suspends). Here the reader's fall-through still arms
        the supervisor on the dormant cadence; on resume the re-dial makes the
        connector drain the buffered backlog. Returns the go_idle ack result; on a
        MISSED ack it returns WITHOUT closing — the caller refuses to suspend without
        one, so closing would only cost a needless reconnect. No-op (False) when
        never connected.
        """
        if self._ws is None:
            return False
        acked = await self.go_idle(timeout_s=timeout_s)
        if not acked:
            # Nothing will suspend us, so stay connected and keep serving.
            return False
        # Mark dormant BEFORE closing so the supervisor takes the dormant cadence.
        self._dormant = True
        self._wake_pending = True
        self._dormant_generation = self._dial_generation
        self._wake_progress.clear()
        try:
            await asyncio.wait_for(self._ws.close(), timeout=_TEARDOWN_AWAIT_TIMEOUT_S)
        except Exception:
            logger.debug("relay go_dormant: ws.close() raised or timed out", exc_info=True)
        return acked

    async def _send_inbound_ack(self, buffer_id: str) -> None:
        """Ack durable receipt of a replayed buffered inbound; the connector only
        advances its buffer cursor after this (drain-without-dup)."""
        try:
            await self._send({"type": "inbound_ack", "bufferId": buffer_id})
        except Exception:
            logger.debug("relay: inbound_ack send failed for %s", buffer_id)

    async def _wait_for_reconnect(self, platform: Optional[str], action: dict[str, Any]) -> bool:
        """Wait for the addressed identity on a fresh socket before writing a frame."""
        if self._bot_id_for(platform) is None:
            platform = self._identities[0][0]
        wait_s = _WAKE_RECONNECT_WAIT_S
        waking = self._wake_pending
        if not waking:
            op = str(action.get("op") or "")
            if op not in _RECONNECT_DELIVERY_OPS and not (op == "draft" and action.get("final")):
                return True
            if platform not in self._served_platforms or self.is_platform_ready(platform):
                return True
            wait_s = min(wait_s, self._outbound_timeout_s)
        try:
            async with asyncio.timeout(wait_s):
                while not self._closing and not self._auth_revoked:
                    if (self._ws is not None and self._dial_generation != self._dormant_generation
                            and platform in self._descriptors_by_platform):
                        return True
                    # A partial wake ended without this identity. Don't carry
                    # its wait budget into a subsequent ordinary reconnect.
                    if waking and not self._wake_pending:
                        return False
                    self._wake_progress.clear()
                    await self._wake_progress.wait()
        except TimeoutError:
            return False
        return False

    async def _request_response(
        self, action: dict[str, Any], *, platform: Optional[str] = None
    ) -> dict[str, Any]:
        wake_ready = True
        # Wait only BEFORE registering or writing a request. Never replay a
        # frame whose acknowledgement may have been lost on the old socket.
        if not self._closing and (self._wake_pending or self._reconnect):
            wake_ready = self._reconnect and await self._wait_for_reconnect(platform, action)
        # Fail fast during teardown: the disconnect() fail-pending loop may already
        # have run, so a future registered now would never be settled.
        if self._closing:
            return {"success": False, "error": "relay transport closed"}
        if not wake_ready or self._ws is None or self._auth_revoked:
            return {"success": False, "error": "relay transport not connected"}
        request_id = uuid.uuid4().hex
        fut: asyncio.Future[dict[str, Any]] = _PendingRequest(
            str(action.get("op") or ""), loop=asyncio.get_running_loop()
        )
        self._pending[request_id] = fut
        frame: dict[str, Any] = {"type": "outbound", "requestId": request_id, "action": action}
        # Tag the egress platform with its MATCHING advertised botId only when a
        # concrete platform was resolved, so a single-platform gateway emits the
        # exact frame shape as before (connector falls back to session default).
        if platform:
            frame["platform"] = platform
            bot_id = self._bot_id_for(platform)
            if bot_id:
                frame["botId"] = bot_id
        frame_sent = False
        try:
            await self._send(frame)
            frame_sent = True
            return await asyncio.wait_for(fut, timeout=self._outbound_timeout_s)
        except TimeoutError:
            # AMBIGUOUS by contract: the frame reached the wire and only the ack is
            # missing — the connector may have applied it. The fail-fast paths
            # above never sent anything (definite non-delivery) and stay unmarked.
            return {"success": False, "error": "relay outbound timed out", "ambiguous": True}
        except Exception as exc:
            # The socket can die between the liveness guard and the write, so _send
            # may raise into callers whose contract is a result dict. A raise from
            # the WRITE = frame never sent (no flag); a failure surfaced by the
            # FUTURE (disconnect failing pending mid-flight) = frame sent, outcome
            # unknown -> ambiguous. CancelledError still propagates (BaseException).
            logger.debug("relay outbound send failed", exc_info=True)
            result: dict[str, Any] = {"success": False, "error": f"relay send failed: {exc}"}
            if frame_sent:
                result["ambiguous"] = True
            return result
        finally:
            self._pending.pop(request_id, None)

    # ── wire I/O ─────────────────────────────────────────────────────────
    async def _send(self, frame: dict[str, Any]) -> None:
        if self._ws is None:
            raise RuntimeError("relay transport not connected")
        self.write_attempts += 1
        await self._ws.send(json.dumps(frame) + "\n")

    async def _read_loop(self) -> None:
        # Bind the socket this reader serves: the finally must only clear _ws if
        # it still points at THIS socket (a re-dial may have installed a fresh one).
        ws = self._ws
        buf = ""
        generation = self._dial_generation
        # Set when this reader's close was a provisional post-handshake 4401 that
        # earns the one-shot fresh-token re-dial instead of the backoff supervisor.
        auth_retry_scheduled = False
        # Set when the connector refused this uncredentialed dial: no dialer is armed,
        # because every re-dial would be refused the same way until provisioning lands.
        credentials_required = False
        try:
            if ws is None:
                # Lifecycle bug, not a normal path. Fall through to the finally so
                # pending waiters are still settled (an assert here stranded them).
                logger.error("relay ws read loop started with no socket")
                return
            try:
                async for chunk in ws:
                    buf += chunk if isinstance(chunk, str) else chunk.decode("utf-8")
                    # Newline-delimited frames; keep any trailing partial line.
                    *lines, buf = buf.split("\n")
                    for line in lines:
                        if line.strip():
                            await self._handle_frame(line)
            except Exception as exc:
                if self._mark_if_credentials_required(exc):
                    # A connector that requires credentials refused an upgrade that
                    # carried none. Only provisioning can change that, so stop dialing
                    # this URL until credentials exist (see _CREDENTIALS_REQUIRED_URLS).
                    credentials_required = True
                    if not self._closing:
                        logger.warning("%s", _credentials_missing_message())
                # A post-handshake 4401 is a revocation ONLY if it also hits a fresh
                # token: an EXPIRED token gets the same 4401 (a scale-to-zero suspend
                # mid-dial makes that routine), so the first one is provisional —
                # re-dial once, now, with a fresh token. Reason "expired" is never a
                # revocation.
                if self._close_code_of(exc) == _RELAY_UNAUTHORIZED_CLOSE_CODE and self._handshake_succeeded:
                    reason = self._close_reason_of(exc)
                    if reason == _RELAY_EXPIRED_CLOSE_REASON:
                        if not self._closing:
                            logger.warning(
                                "relay ws closed 4401 with reason 'expired' — upgrade token "
                                "expired, not revoked; reconnecting normally"
                            )
                    elif generation == self._auth_retry_generation:
                        self._auth_revoked = True
                        self._wake_progress.set()
                        if not self._closing:
                            logger.warning(
                                "relay ws closed 4401 (unauthorized) again on a re-dial with a "
                                "freshly minted token — treating as a revoked relay credential "
                                "(opt-out); not reconnecting"
                            )
                    elif not self._closing:
                        auth_retry_scheduled = True
                        self._auth_retry_pending = True
                        logger.warning(
                            "relay ws closed 4401 (unauthorized) after a successful handshake — "
                            "re-dialing once with a fresh upgrade token before treating it as "
                            "a revoked credential (the token may simply have expired)"
                        )
                elif not self._closing and not credentials_required:
                    logger.warning("relay ws read loop ended: %s", exc)
            self._note_connection_ended(ws, generation)
            # Socket closed. Exactly ONE dialer may be live at a time: the reader
            # that dies while a dialer is already mid-dial (socket installed,
            # hello still in flight) must NOT start a second one — that dialer's
            # own failure handling re-dials, and the pending flag above makes
            # that re-dial the fresh-token retry. A provisional 4401 with no
            # dialer live takes the immediate fresh-token re-dial (no backoff);
            # any other close arms the backoff supervisor unless this was a
            # deliberate disconnect() or a terminal revocation.
            if self._closing or self._dialer_running() or credentials_required:
                pass
            elif auth_retry_scheduled:
                self._auth_retry = asyncio.create_task(
                    self._redial_with_fresh_token(), name="relay-ws-auth-retry"
                )
            elif self._reconnect and not self._auth_revoked:
                self._supervisor = asyncio.create_task(self._reconnect_loop(), name="relay-ws-reconnect")
            if credentials_required:
                # Fail a handshake() still waiting on this dial now, not at its timeout.
                self._credentials_missing()
        finally:
            # Drop the dead handle (identity-guarded) so every `_ws is None`
            # liveness check reports "not connected" for the whole outage — on
            # exits that arm NO supervisor (terminal 4401, reconnect=False) a send
            # would otherwise register a future nothing can resolve. disconnect()
            # owns the handle during deliberate teardown.
            self._detach_reader_socket(ws)
            # The reader is the ONLY thing that resolves pending futures; once it
            # exits every waiter would block the full outbound timeout. Fail them
            # NOW with the dict shape callers expect (never an exception); a
            # send_media one is marked ambiguous (_AMBIGUOUS_ON_READER_EXIT_OPS).
            self._fail_pending(self._settle_connection_lost)

    def _detach_reader_socket(self, ws: Any) -> None:
        if self._ws is not ws or self._closing:
            return
        self._ws = None
        # A wake can span failed dials until the first descriptor.
        # After that, any missing identities belong to this socket only.
        if self._wake_pending and not self._dormant:
            self._wake_pending = False
            self._wake_progress.set()

    def _note_connection_ended(self, ws: Any, generation: int) -> None:
        """Tell the re-dial ladder this connection ended and with which close code.
        Read off the socket, not the reader's exception: a clean close (1000/1001)
        ends the iteration without raising."""
        close_code = getattr(ws, "close_code", None)
        self._redial.connection_down(generation, close_code if isinstance(close_code, int) else None)

    def _dialer_running(self) -> bool:
        """True while the backoff supervisor or the fresh-token retry is live."""
        return any(
            task is not None and not task.done()
            for task in (self._supervisor, getattr(self, "_auth_retry", None))
        )

    @staticmethod
    def _close_code_of(exc: BaseException) -> Optional[int]:
        """WebSocket close code from a raised exception, or None. websockets'
        ConnectionClosed* expose the Close frame via `.rcvd`/`.sent` (`.code` is
        deprecated in websockets 13+)."""
        for attr in ("rcvd", "sent"):
            fcode = getattr(getattr(exc, attr, None), "code", None)
            if isinstance(fcode, int):
                return fcode
        code = getattr(exc, "code", None)
        return code if isinstance(code, int) else None

    @staticmethod
    def _close_reason_of(exc: BaseException) -> Optional[str]:
        """Sibling of _close_code_of: the peer's Close frame reason string
        (``.rcvd``/``.sent`` preferred, deprecated ``.reason`` fallback), or
        None when unknown."""
        for attr in ("rcvd", "sent"):
            frame = getattr(exc, attr, None)
            reason = getattr(frame, "reason", None)
            if isinstance(reason, str):
                return reason
        reason = getattr(exc, "reason", None)
        return reason if isinstance(reason, str) else None

    async def _redial_with_fresh_token(self) -> None:
        """One-shot, immediate re-dial after a provisional post-handshake 4401.

        Bypasses the reconnect backoff on purpose: the suspected cause is an
        upgrade token that aged past its TTL (scale-to-zero suspend mid-dial),
        and _dial_and_start() mints a fresh one on every call. Outcomes:
        - dial + handshake succeed: the new reader takes over, nothing else
          changes;
        - the connector 4401s the fresh token (at the upgrade, or after a
          descriptor on that connection): revocation — _auth_revoked latches;
        - the dial fails for any other reason (network, timeout, or the socket
          dropping during hello): hand off to the normal backoff supervisor,
          exactly as an unexpected close would.
        Never raises out."""
        if self._closing:
            return
        try:
            await self._dial_and_start()
            logger.info("relay ws re-dialed with a fresh upgrade token after 4401")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._closing:
                return
            if self._latch_if_fresh_token_refused(exc):
                return
            logger.warning("relay ws fresh-token re-dial failed: %s", exc)
            if self._reconnect and not (self._supervisor and not self._supervisor.done()):
                self._supervisor = asyncio.create_task(
                    self._reconnect_loop(), name="relay-ws-reconnect"
                )

    def _latch_if_fresh_token_refused(self, exc: BaseException) -> bool:
        """Judge a dial failure while a fresh-token retry is pending. A 4401 at
        the UPGRADE surfaces as the dial exception rather than in a reader: with
        reason "expired" the token merely aged (not a revocation — the marker is
        consumed, nothing latches); with any other reason the fresh token was
        refused, i.e. the second strike — latch revocation and report True. A
        non-auth failure leaves the marker in place for the next dial."""
        if not self._auth_retry_pending or self._close_code_of(exc) != _RELAY_UNAUTHORIZED_CLOSE_CODE:
            return False
        self._auth_retry_pending = False
        if self._close_reason_of(exc) == _RELAY_EXPIRED_CLOSE_REASON:
            return False
        self._auth_revoked = True
        self._wake_progress.set()
        logger.warning(
            "relay ws fresh-token re-dial rejected with 4401 — treating as a "
            "revoked relay credential (opt-out); not reconnecting"
        )
        return True

    async def _reconnect_loop(self) -> None:
        """Re-dial until a dial succeeds (its reader takes over) or disconnect().
        Never raises out. An unexpected drop waits on the jittered ladder, which only
        resets after a connection stays healthy (RedialBackoff). A wake after
        go_dormant() keeps its own cadence (dormant interval, doubling on failure)
        until a descriptor clears _dormant: a wake is per-agent, not a fleet-wide
        drop, and the outbound waiting on it has only a few seconds."""
        dormant_wait = self._dormant_redial_s if self._dormant else None
        while not self._closing:
            if dormant_wait is not None and self._dormant:
                delay = dormant_wait
                dormant_wait = min(dormant_wait * 2, self._reconnect_max_backoff_s)
            else:
                delay = self._redial.next_delay()
                logger.info("relay ws re-dialing in %.1fs (attempt %d)", delay, self._redial.attempt)
            await self._redial_sleep(delay)
            if self._closing:
                return
            await self._await_redial_hold()
            if self._closing:
                return
            try:
                await self._dial_and_start()
                logger.info("relay ws reconnected")
                return
            except RelayCredentialsMissing:
                # Nothing to dial with until provisioning lands; the gateway's reconnect
                # watcher rebuilds the transport from the live credentials then.
                return
            except Exception as exc:
                if self._latch_if_fresh_token_refused(exc):
                    return
                logger.warning("relay ws reconnect failed: %s", exc)

    def hold_redial(self) -> None:
        """Park the reconnect supervisor until release_redial() or the hold cap."""
        self._redial_release.clear()
        self._redial_held = True

    def release_redial(self) -> None:
        """Let the supervisor re-dial again (a brokered suspend that failed)."""
        self._redial_held = False
        self._redial_release.set()

    async def _await_redial_hold(self) -> None:
        """Block a pending re-dial while a brokered suspend is in flight: it would
        clear the dormant flip. Bounded, so a lost suspend still reconnects."""
        if not self._redial_held:
            return
        try:
            await asyncio.wait_for(
                self._redial_release.wait(), timeout=self._redial_hold_max_s
            )
        except TimeoutError:
            logger.info("relay: brokered suspend did not land, reconnecting")
        finally:
            self._redial_held = False
            self._redial_release.clear()

    # ── inbound frame dispatch ───────────────────────────────────────────
    async def _abort_pre_handshake(self, reason: str) -> None:
        """End this dial when a frame is unusable before any descriptor.

        Nothing is negotiated yet, so the connector's next drain would land on a
        connection with no registered platform: admission would refuse those
        frames AND ack them, losing them. A bounded close + raise makes the read
        loop re-dial, and the next named handshake replays the unacked buffer.
        """
        if self._ws is not None:
            try:
                await asyncio.wait_for(self._ws.close(), timeout=_TEARDOWN_AWAIT_TIMEOUT_S)
            except Exception:
                # A hung or failing close must not delay the re-dial; CancelledError
                # is not an Exception, so task cancellation still propagates.
                logger.debug("relay: ws.close() failed during pre-handshake abort", exc_info=True)
        raise ConnectionError(reason)

    def _undescribed_platform(self) -> bool:
        """An expected hello'd platform has no descriptor on THIS dial yet.

        Each hello'd platform negotiates its own descriptor, so until every one is
        registered a dropped frame could be the descriptor that would have covered
        it — and that platform's buffered inbound would then be refused and acked
        away. Once all are described, only stray garbage is left to drop.
        """
        described = self._descriptors_by_platform
        return any(platform not in described for platform, _ in self._identities)

    async def _handle_frame(self, line: str) -> None:
        try:
            frame = json.loads(line)
        except (ValueError, RecursionError):
            # ValueError covers JSONDecodeError and a 4300+ digit int; RecursionError
            # a pathologically nested frame. While an expected platform is still
            # undescribed the remaining frames would be refused and acked away, so
            # the dial must die; once all negotiated, the frame is only dropped.
            if self._undescribed_platform():
                await self._abort_pre_handshake("relay frame unreadable before handshake")
            logger.warning("relay: skipping malformed frame")
            return
        # A frame that is not an object, or whose type is not a string, names no
        # handler: dropping it keeps the read loop alive on a malformed peer.
        if not isinstance(frame, dict) or not isinstance(frame.get("type"), str):
            if self._undescribed_platform():
                await self._abort_pre_handshake("relay frame unreadable before handshake")
            logger.warning("relay: skipping malformed frame")
            return
        # hello/outbound/interrupt are gateway->connector; ignored if echoed.
        handler = self._FRAME_HANDLERS.get(frame.get("type"))
        if handler is not None:
            await handler(self, frame)

    async def _on_descriptor(self, frame: dict[str, Any]) -> None:
        descriptor = CapabilityDescriptor.from_json(json.dumps(frame.get("descriptor", {})))
        platform = descriptor.platform
        if not platform:
            if self._undescribed_platform():
                # Some expected platform is still unnamed here: tear the dial down
                # (see _abort_pre_handshake) so its buffered traffic is not acked away.
                await self._abort_pre_handshake("relay descriptor names no platform")
            # Every expected platform negotiated: a stray malformed descriptor is
            # not a revocation signal, so the live connection keeps serving.
            logger.warning("relay: descriptor names no platform; ignoring it")
            return
        newly_ready = self._bot_id_for(platform) is not None and platform not in self._descriptors_by_platform
        # One descriptor per hello'd identity, keyed by platform for per-chat caps.
        self._descriptors_by_platform[platform] = descriptor
        # The FIRST descriptor of this generation is the session default; later
        # arrivals must NOT overwrite it (else last-writer-wins across platforms).
        if self._descriptor is None:
            self._descriptor = descriptor
        # Upgrade auth passed at least once: a LATER 4401 is a revocation.
        self._handshake_succeeded = True
        # Time this connection: only one that stays up resets the re-dial ladder.
        self._redial.connection_up(self._dial_generation)
        if newly_ready:
            self._served_platforms.add(platform)
        if newly_ready and self._on_platform_ready is not None and not self._closing:
            try:
                self._on_platform_ready(platform)
            except Exception:
                logger.exception("relay platform-ready handler failed for %s", platform)
        if self._descriptor_ready is not None and not self._descriptor_ready.done():
            self._descriptor_ready.set_result(descriptor)
        if self._wake_pending and self._dial_generation != self._dormant_generation:
            # Any acknowledged identity proves this generation is awake. Each
            # outbound still waits for its own identity's descriptor.
            self._dormant = False
            self._wake_pending = not all(
                platform in self._descriptors_by_platform for platform, _ in self._identities
            )
        self._wake_progress.set()

    def _refuses_platform(self, platform: str) -> bool:
        """Whether a connector frame names a platform this connection never announced. Session keys are
        built from the frame's own platform and chat id, so such a frame would act on the session a
        native adapter (or another connection) keeps for that chat. ``relay`` names no platform.
        Letter case is ignored: the announced name is the operator's spelling, a frame's is canonical."""
        return platform != "relay" and platform.lower() not in {name.lower() for name, _ in self._identities}

    async def _on_inbound(self, frame: dict[str, Any]) -> None:
        if self._inbound is None:
            return
        from gateway.session_ingress_context import relay_callback
        event = _event_from_wire(frame.get("event", {}))
        platform = event.source.platform.value
        try:
            if self._refuses_platform(platform):
                # Acknowledged below: a redelivery would be refused again.
                logger.warning("relay inbound refused (permission_denied) for %s: this connection never "
                               "announced that platform; acknowledged, not replayed", platform)
                admitting = None
            else:
                with relay_callback(self, event):
                    admitting = await self._inbound(event)
        except Exception:
            # A handler failure is not a socket failure: keep this reader, withhold the
            # ACK so the connector redelivers the buffered frame later.
            logger.exception("relay: inbound handler failed; frame left unacknowledged")
            return
        # A replayed buffered delivery carries a bufferId; ack AFTER the handler
        # has taken it so the connector advances its cursor (no dup).
        buffer_id = frame.get("bufferId")
        if admitting is not None:
            # Admitted off this reader (plugin hooks may await a send only this reader answers).
            admitting.add_done_callback(lambda done: self._ack_admitted(done, buffer_id))
        elif buffer_id:
            await self._send_inbound_ack(str(buffer_id))

    def _ack_admitted(self, admission: asyncio.Task, buffer_id: Optional[str]) -> None:
        """ACK a frame once its off-reader admission committed (or was permanently refused); a
        cancelled or failed one stays unacknowledged, as above, so the connector redelivers it."""
        if admission.cancelled() or admission.exception() is not None:
            if not admission.cancelled():
                logger.error("relay: inbound handler failed; frame left unacknowledged",
                             exc_info=admission.exception())
            return
        if buffer_id:
            ack = asyncio.create_task(self._send_inbound_ack(str(buffer_id)))
            self._inbound_acks.add(ack)
            ack.add_done_callback(self._inbound_acks.discard)

    async def _on_going_idle_ack(self, frame: dict[str, Any]) -> None:
        if self._going_idle_ack is not None and not self._going_idle_ack.done():
            self._going_idle_ack.set_result(None)

    async def _on_outbound_result(self, frame: dict[str, Any]) -> None:
        fut = self._pending.get(frame.get("requestId", ""))
        if fut is not None and not fut.done():
            fut.set_result(frame.get("result", {}))

    async def _on_interrupt_inbound(self, frame: dict[str, Any]) -> None:
        if self._interrupt_inbound_handler is not None:
            await self._interrupt_inbound_handler(frame.get("session_key", ""), frame.get("chat_id", ""))

    async def _on_passthrough_forward(self, frame: dict[str, Any]) -> None:
        # Edge-ACKed passthrough request riding the same WS (no public inbound
        # port needed); bufferId (§5.3) is passed through for ack.
        if self._passthrough_handler is not None:
            from gateway.session_ingress_context import relay_callback
            fwd = _passthrough_from_wire(frame.get("forward", {}))
            buffer_id = frame.get("bufferId")
            if self._refuses_platform(fwd.platform):
                logger.warning("relay passthrough refused (permission_denied) for %r: this connection never "
                               "announced that platform", fwd.platform)
                if buffer_id:
                    await self._send_inbound_ack(str(buffer_id))
                return
            # Same authenticated-reader proof as _on_inbound, bound to the forward; the
            # adapter moves it onto the event it decodes from this forward.
            try:
                with relay_callback(self, fwd):
                    await self._passthrough_handler(fwd, buffer_id)
            except Exception:
                # Same contract as _on_inbound: keep this reader, withhold the ACK so the
                # connector redelivers the buffered forward later.
                logger.exception("relay: passthrough handler failed; forward left unacknowledged")
                return
            # ACK only after the handler took it, or every reconnect replays it.
            if buffer_id:
                await self._send_inbound_ack(str(buffer_id))

    _FRAME_HANDLERS = {
        "descriptor": _on_descriptor,
        "inbound": _on_inbound,
        "going_idle_ack": _on_going_idle_ack,
        "outbound_result": _on_outbound_result,
        "interrupt_inbound": _on_interrupt_inbound,
        "passthrough_forward": _on_passthrough_forward,
    }
