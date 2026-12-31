"""Microsoft Graph webhook adapter for change-notification ingress."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
from collections import deque
from hashlib import sha1
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional

try:
    from aiohttp import web

    AIOHTTP_AVAILABLE = True
except ImportError:
    AIOHTTP_AVAILABLE = False
    web = None  # type: ignore[assignment]

from agent.compaction.stubs import elide
from gateway.config import Platform, PlatformConfig
from gateway.platforms._shared import secrets_match
from gateway.platforms.base import (
    BasePlatformAdapter, SendResult, is_network_accessible,
)
from gateway.platform_adapter import IngressNotification
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.ingress_consumer import deliver, ingress_owner
from tools.results import DEFAULT_RESULT_SIZE_CHARS
from datetime import UTC

logger = logging.getLogger(__name__)

# ``None`` → aiohttp binds one socket per address family (IPv4 + IPv6); the old "0.0.0.0" default was
# unreachable over IPv6-only private networks. Pin a host via extra.host. The all-interfaces default
# still requires extra.allowed_source_cidrs (see _source_allowlist_required_but_missing).
DEFAULT_HOST = None
DEFAULT_PORT = 8646
DEFAULT_WEBHOOK_PATH = "/msgraph/webhook"
DEFAULT_MAX_SEEN_RECEIPTS = 5000
DEFAULT_MAX_BODY_BYTES = 1_048_576
NotificationScheduler = Callable[[dict[str, Any], MessageEvent], Awaitable[None] | None]
_TEMPLATE_KEY_RE = re.compile(r"\{([a-zA-Z0-9_.]+)\}")


def check_msgraph_webhook_requirements() -> bool:
    """Return whether required webhook dependencies are available."""
    return AIOHTTP_AVAILABLE


def _string_or_none(value: Any) -> Optional[str]:
    return None if value is None else (str(value).strip() or None)


def _normalize_path(path: Any) -> str:
    raw = str(path or "").strip() or "/"
    return raw if raw.startswith("/") else f"/{raw}"


def _parse_allowed_source_cidrs(raw: Any) -> list[ipaddress._BaseNetwork]:
    """Parse the optional CIDR allowlist; empty/missing means "allow everything". When populated, source
    IPs outside every listed CIDR get 403 before the body is parsed (restrict to Microsoft Graph's
    published webhook source ranges in production)."""
    if isinstance(raw, str):
        candidates = raw.split(",")
    elif isinstance(raw, (list, tuple, set)):
        candidates = [str(chunk) for chunk in raw]
    else:
        return []
    networks: list[ipaddress._BaseNetwork] = []
    for chunk in (c.strip() for c in candidates):
        if not chunk:
            continue
        try:
            networks.append(ipaddress.ip_network(chunk, strict=False))
        except ValueError:
            logger.warning("[msgraph_webhook] Ignoring invalid allowed_source_cidrs entry: %r", chunk)
    return networks


def _prefix_match(resource: str, prefix: str) -> bool:
    return resource == prefix or resource.startswith(f"{prefix}/")


def _digest(notification: dict[str, Any]) -> str:
    return sha1(json.dumps(notification, sort_keys=True).encode("utf-8"), usedforsecurity=False).hexdigest()


def _render_template(template: str, payload: dict[str, Any]) -> str:
    """Substitute ``{dotted.key}`` placeholders from *payload*; unknown keys stay literal."""

    def _resolve(match: re.Match[str]) -> str:
        key = match.group(1)
        value: Any = payload
        for part in key.split("."):
            if not isinstance(value, dict):
                return f"{{{key}}}"
            value = value.get(part, f"{{{key}}}")
        if isinstance(value, (dict, list)):
            return elide(json.dumps(value, sort_keys=True), DEFAULT_RESULT_SIZE_CHARS)
        return str(value)

    return _TEMPLATE_KEY_RE.sub(_resolve, template)


class MSGraphWebhookAdapter(BasePlatformAdapter):
    """Receive Microsoft Graph change notifications and surface them internally."""
    # Answers /p/<profile>/... on the default listener for a served secondary (shared_ingress).
    serves_profile_prefix: bool = True

    def __init__(self, config: PlatformConfig):
        super().__init__(config, Platform.MSGRAPH_WEBHOOK)
        extra = config.extra or {}
        # Falsy host (None/"") collapses to the dual-stack default.
        _raw_host = extra.get("host", DEFAULT_HOST) or DEFAULT_HOST
        self._host: Optional[str] = str(_raw_host) if _raw_host else None
        self._port: int = int(extra.get("port", DEFAULT_PORT))
        self._webhook_path: str = _normalize_path(extra.get("webhook_path", DEFAULT_WEBHOOK_PATH))
        self._health_path: str = _normalize_path(extra.get("health_path", "/health"))
        self._accepted_resources: list[str] = [
            str(value).strip() for value in (extra.get("accepted_resources") or []) if str(value).strip()]
        self._client_state: Optional[str] = _string_or_none(extra.get("client_state"))
        self._max_seen_receipts = max(1, int(extra.get("max_seen_receipts", DEFAULT_MAX_SEEN_RECEIPTS)))
        self._max_body_bytes = max(1, int(extra.get("max_body_bytes", DEFAULT_MAX_BODY_BYTES)))
        self._allowed_source_networks = _parse_allowed_source_cidrs(extra.get("allowed_source_cidrs"))
        self._runner = None
        self._notification_scheduler: Optional[NotificationScheduler] = None
        # The owning profile's home, taken at connect (in that profile's scope). While no pipeline is bound,
        # a notification is checked against its CURRENT plugin selection: a profile that enables the Teams
        # meeting pipeline expects its notifications there, never as agent turns, even while the plugin is
        # not bound (install pending, failed load, refused by ``plugins.isolation: host``).
        self._profile_home: Optional[Path] = None
        self._pipeline_selected = False  # the last selection read cleanly; a broken edit keeps it
        self._unbound_pipeline_warned = False
        self._missing_consumer_warned = ""
        self._seen_receipts: set[str] = set()
        self._seen_receipt_order: deque[str] = deque()
        self._accepted_count = self._duplicate_count = 0

    def set_notification_scheduler(self, scheduler: Optional[NotificationScheduler]) -> None:
        self._notification_scheduler = scheduler

    def _source_allowlist_required_but_missing(self) -> bool:
        # host=None binds all interfaces (both families) — network-accessible.
        host_is_public = self._host is None or is_network_accessible(self._host)
        return host_is_public and not self._allowed_source_networks

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        if self._client_state is None:
            logger.error("[msgraph_webhook] Refusing to start without extra.client_state configured")
            return False
        if self._source_allowlist_required_but_missing():
            logger.error("[msgraph_webhook] Refusing to start: binding to %s requires extra.allowed_source_cidrs. "
                         "Configure the Microsoft Graph source CIDRs or bind to loopback (127.0.0.1/::1) behind a "
                         "tunnel or reverse proxy.", self._host)
            return False
        from hermes_constants import get_hermes_home
        self._profile_home = Path(get_hermes_home())
        self._pipeline_expected()
        app = web.Application(client_max_size=self._max_body_bytes)
        app.router.add_get(self._health_path, self._handle_health)
        app.router.add_get(self._webhook_path, self._handle_validation)
        app.router.add_post(self._webhook_path, self._handle_notification)
        # Plugin-registered native routes; wired before AppRunner.setup() freezes the router.
        self._wire_plugin_handlers(app)
        # Shared-listener mode (multiplex secondary): no bind; served at /p/<profile>/<webhook_path>.
        from gateway.platforms.shared_ingress import bind_listener
        self._runner = await bind_listener(self, app, self._host, self._port, self._webhook_path)
        self._mark_connected()
        if self._runner is not None:
            logger.info("[msgraph_webhook] Listening on %s:%d%s", self._host, self._port, self._webhook_path)
        return True

    async def disconnect(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        self._mark_disconnected()

    async def send(self, chat_id: str, content: str, reply_to: Optional[str] = None,
                   metadata: Optional[dict[str, Any]] = None) -> SendResult:
        logger.info("[msgraph_webhook] Response for %s (%d chars)", chat_id, len(content))
        logger.debug("[msgraph_webhook] Response text for %s: %s", chat_id, content)
        return SendResult(success=True)

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"name": chat_id, "type": "webhook"}

    async def _handle_health(self, request: web.Request) -> web.Response:
        if not self._source_ip_allowed(request):
            return web.Response(status=403)
        return web.json_response({
            "status": "ok", "platform": self.platform.value, "webhook_path": self._webhook_path,
            "accepted": self._accepted_count, "duplicates": self._duplicate_count})

    async def _handle_validation(self, request: web.Request) -> web.Response:
        """Graph subscription validation handshake: echo ``validationToken`` verbatim as text/plain. Bare GETs
        are rejected so the endpoint can't be enumerated."""
        if not self._source_ip_allowed(request):
            return web.Response(status=403)
        if not (validation_token := request.query.get("validationToken", "")):
            return web.Response(status=400)
        return web.Response(text=validation_token, content_type="text/plain")

    async def _ingest_notification(self, raw_notification: Any) -> str:
        """Classify + schedule one notification: 'accepted' | 'duplicate' | 'auth' | 'other'."""
        if not isinstance(raw_notification, dict):
            return "other"
        notification = dict(raw_notification)
        if not self._resource_accepted(str(notification.get("resource") or "")):
            return "other"
        if not self._verify_client_state(notification):
            # Bad clientState is an auth failure: a fully forged batch gets 403 so the sender stops
            # retrying; legitimate Graph retries carry a valid clientState → accepted/duplicate paths.
            return "auth"
        receipt_key = f"id:{explicit_id}" if (explicit_id := str(notification.get("id") or "").strip()) else None
        if self._notification_scheduler is not None and receipt_key in self._seen_receipts:
            return "duplicate"
        outcome = None if self._notification_scheduler is not None else await self._offer(notification, receipt_key)
        if outcome == "duplicate":
            return outcome
        if outcome is None:
            await self._schedule_notification(notification, self._build_message_event(notification, receipt_key))
        if receipt_key is not None:
            self._remember_receipt(receipt_key)
        self._accepted_count += 1
        return "accepted"

    async def _handle_notification(self, request: web.Request) -> web.Response:
        if not self._source_ip_allowed(request):
            return web.Response(status=403)
        # Graph never sends validationToken on POST, but tolerate clients replaying it in-band.
        if validation_token := request.query.get("validationToken", ""):
            return web.Response(text=validation_token, content_type="text/plain")
        status, notifications = await self._read_notifications(request)
        if status:
            return web.Response(status=status)
        counts = {"accepted": 0, "duplicate": 0, "auth": 0, "other": 0}
        for raw_notification in notifications:
            try:
                counts[await self._ingest_notification(raw_notification)] += 1
            except Exception:
                logger.exception("[msgraph_webhook] Notification admission failed")
                return web.Response(status=503)
        self._duplicate_count += counts["duplicate"]
        # Anything ingested OR deduped → 202 with empty body (Graph acks; no counter leak). Every item
        # failed auth → 403 so forged POSTs get a clear reject. Otherwise (malformed / not accepted) → 400.
        if counts["accepted"] or counts["duplicate"]:
            return web.Response(status=202)
        if counts["auth"] and not counts["other"]:
            return web.Response(status=403)
        return web.Response(status=400)

    async def _read_notifications(self, request: web.Request) -> tuple[int, list]:
        """Read and validate the POST body; returns (error_status, []) or (0, notifications)."""
        try:
            content_length = request.content_length
        except Exception:
            content_length = None
        if content_length is not None and content_length > self._max_body_bytes:
            return 413, []
        try:
            raw_body = await request.read()
        except Exception:
            return 400, []
        if len(raw_body) > self._max_body_bytes:
            return 413, []
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return 400, []
        notifications = body.get("value") if isinstance(body, dict) else None
        return (0, notifications) if isinstance(notifications, list) else (400, [])

    def _source_ip_allowed(self, request: web.Request) -> bool:
        """Loopback-only binds may omit ``allowed_source_cidrs`` (local proxies, dev tunnels);
        network-accessible binds fail closed without one."""
        if self._source_allowlist_required_but_missing():
            return False
        if not self._allowed_source_networks:
            return True
        try:
            peer_addr = ipaddress.ip_address(request.remote or "")
        except ValueError:
            return False
        return any(peer_addr in network for network in self._allowed_source_networks)

    def _resource_accepted(self, resource: str) -> bool:
        if not self._accepted_resources:
            return True
        resource = resource.strip().strip("/")
        for pattern in (p.strip().strip("/") for p in self._accepted_resources):
            if pattern.endswith("*"):
                pattern = pattern[:-1].rstrip("/")
            if pattern and _prefix_match(resource, pattern):
                return True
        return False

    def _verify_client_state(self, notification: dict[str, Any]) -> bool:
        """Timing-safe compare of the Graph-supplied clientState against the configured shared secret
        (``openssl rand -hex 32`` in the setup guide)."""
        return secrets_match(_string_or_none(notification.get("clientState")), self._client_state)

    def _remember_receipt(self, receipt_key: str) -> None:
        self._seen_receipts.add(receipt_key)
        self._seen_receipt_order.append(receipt_key)
        while len(self._seen_receipt_order) > self._max_seen_receipts:
            self._seen_receipts.discard(self._seen_receipt_order.popleft())

    def _build_message_event(self, notification: dict[str, Any], receipt_key: Optional[str]) -> MessageEvent:
        message_id = receipt_key or f"sha1:{_digest(notification)}"
        source = self.build_source(
            chat_id=f"msgraph:{notification.get('subscriptionId', 'unknown')}", chat_name="msgraph/webhook",
            chat_type="webhook", user_id="msgraph", user_name="Microsoft Graph")
        return MessageEvent(
            text=self._render_prompt(notification), message_type=MessageType.TEXT, source=source,
            raw_message=notification, message_id=message_id, internal=True)

    def _render_prompt(self, notification: dict[str, Any]) -> str:
        template = self.config.extra.get("prompt", "")
        if template:
            return _render_template(template, {
                "notification": notification, "resource": notification.get("resource", ""),
                "change_type": notification.get("changeType", ""),
                "subscription_id": notification.get("subscriptionId", "")})
        rendered = elide(json.dumps(notification, indent=2, sort_keys=True), DEFAULT_RESULT_SIZE_CHARS)
        return f"Microsoft Graph change notification:\n\n```json\n{rendered}\n```"

    async def _schedule_notification(self, notification: dict[str, Any], event: MessageEvent) -> None:
        scheduler = self._notification_scheduler
        if scheduler is not None:
            result = scheduler(notification, event)
            if asyncio.iscoroutine(result):
                await result
            return  # Plugin-owned pipeline; never also start a gateway inference.
        if self._pipeline_expected():
            if not self._unbound_pipeline_warned:
                self._unbound_pipeline_warned = True
                logger.warning("[msgraph_webhook] The Teams meeting pipeline is enabled for this profile but is not "
                               "loaded, so Graph notifications are acknowledged and not processed (never sent to "
                               "the agent). `hermes plugins list` shows why; under plugins.isolation: host it "
                               "needs plugins.isolation: in_process.")
            return
        await self._admit_notification(event)

    async def _offer(self, notification: dict[str, Any], receipt_key: Optional[str]) -> Optional[str]:
        """Give a verified notification to the plugin that consumes this source in the owning profile. ``None``
        when none does. A consumer that raises or times out raises here, which answers 503."""
        home, source = self._profile_home, self.platform.value
        if home is None:
            return None
        owner = await ingress_owner(home, source)
        if owner.consumer is None:
            if not owner.missing:
                return None
            if self._missing_consumer_warned != owner.missing:
                self._missing_consumer_warned = owner.missing
                logger.warning("[msgraph_webhook] Plugin '%s' consumes Graph notifications for this profile but is not "
                               "serving them, so they are acknowledged and not processed (never sent to the agent). "
                               "`hermes plugins list` shows why.", owner.missing)
            return "accepted"
        self._missing_consumer_warned = ""
        if receipt_key in self._seen_receipts:
            return "duplicate"
        payload = {key: value for key, value in notification.items() if key != "clientState"}
        notification_id = str(notification.get("id") or "").strip() or f"sha1:{_digest(payload)}"
        await deliver(home, owner.consumer, IngressNotification(source, notification_id, payload))
        return "accepted"

    def _pipeline_expected(self) -> bool:
        from hermes_cli.left_core_migration import teams_pipeline_selected
        if self._profile_home is not None:
            selected = teams_pipeline_selected(self._profile_home)
            if selected is not None:
                self._pipeline_selected = selected
        return self._pipeline_selected

    @property
    def token(self):
        return self._client_state

    async def _admit_notification(self, event):
        # Only _ingest_notification reaches this after resource + clientState gates;
        # the HTTP handler additionally owns source-IP and body-size authorization.
        # Reuse the existing private automation envelope: public native admission
        # continues to reject internal events and arbitrary metadata.
        from datetime import datetime, timezone
        from gateway.platforms.webhook_ingress import producer_scope
        from gateway.session_authority import admission_row
        from gateway.session_ingress_context import capture_provenance
        from gateway.session_persistence import authority_persistence
        from persistence.core.errors import AuthorityRefusal

        async with producer_scope(self, event) as authority:
            authority._require_admission_open()
            provenance = capture_provenance(authority.runner, event)
            if provenance is None:
                raise AuthorityRefusal('permission_denied')
            # The routing reservation writes too: off the owner loop like the admission below.
            ref = authority._publish_route(event.source, *await asyncio.to_thread(authority._reserve_route, event.source))
            route = authority.sessions[ref.session_id].route
            source = event.source.to_dict()
            source['is_bot'] = event.source.is_bot
            envelope = {'source': source, 'route': route, 'provenance': provenance,
                'timestamp': datetime.fromtimestamp(0, UTC).isoformat(),
                'event': {'message_id': event.message_id},
                'automation': {'identity': event.message_id, 'owner': ref.session_id}}
            store = authority_persistence(authority)

            def admit():
                row, _created = store.admissions.admit(
                    epoch=authority.epoch, principal_id='msgraph:' + route, session_id=ref.session_id,
                    request_id=event.message_id, payload={'text': event.text, 'native_text_v1': envelope},
                    gate=authority.gate_refusal())
                return admission_row(row)
            # Off the owner loop and in admission order (``tracked_write``), committed before the
            # 202: a held SQLite writer must not freeze every session while Graph waits.
            from functools import partial
            from gateway.session_runtime_workers import tracked_write
            return await tracked_write(authority, admit,
                then=partial(authority._admitted, ref, event), ordered=True,
                after=partial(authority._schedule_admitted, ref),
                refused=partial(authority._wake_full_fifo, ref))
