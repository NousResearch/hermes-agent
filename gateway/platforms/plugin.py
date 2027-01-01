"""Bind plugin transports, buttons and routes to the gateway's routing, delivery and access policies."""

import contextlib
import dataclasses
import functools
import hashlib
import itertools
import logging
import re
import types
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from agent.i18n import t
from approval.clarify_gateway import get_pending
from gateway.config import Platform, PlatformConfig
from gateway.dead_targets import refused_for_good
from gateway.platform_adapter import (
    AdapterFactory, ApprovalCard, Authorized, ButtonPress, ClarifyCard, DeleteTransport, Dispatch, EditTransport,
    Inbound, IntakeAllowed, Media, Outbound, PlatformAdapter, PolicyEnv, ProcessingTransport, Receipt, ReportFailure,
    ReportStatus, ResumeTransport, RouteRequest, RouteResponse, ToolsetTransport, TypingTransport, VoiceTransport,
    WebhookTransport,
    hold_transport, release_transport,
)
from gateway.platform_registry import platform_registry
from gateway.platforms._shared import get_scoped_secret
from gateway.platforms.access_policy_mixin import OwnAccessPolicyMixin
from gateway.platforms.base import (
    AudioFormat, BasePlatformAdapter, ExecApprovalPrompt, SendResult, StreamingTTSHandle,
)
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.platforms.helpers import authorization_ready
from gateway.platforms.plugin_send import send_opus, sender_facts
from gateway.platforms.plugin_webhook import PluginWebhook, WebhookEndpoint, http_response
from gateway.session_detached import lane_source
from hermes_cli.plugin_host import let_go_of_object
from hermes_cli.plugin_host_wire import restore
from hermes_scope import current_scope, current_state
from hermes_sdk.tools import declaration

if TYPE_CHECKING:
    from aiohttp import web
    from aiohttp.typedefs import Handler, Middleware

    from gateway.session import SessionSource

logger = logging.getLogger(__name__)


def _is_plain(value: object) -> bool:
    if isinstance(value, Mapping):
        return all(isinstance(key, str) and _is_plain(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return all(map(_is_plain, value))
    return value is None or isinstance(value, (str, int, float, bool))


def _public_metadata(metadata: Mapping[str, object] | None) -> Mapping[str, object] | None:
    """What a transport may read of a send's metadata: no routing key it gets as a field, none of the
    gateway's private markers and no live objects."""
    facts = {key: value for key, value in (metadata or {}).items()
             if key != "thread_id" and not key.startswith("_") and _is_plain(value)}
    return types.MappingProxyType(facts) if facts else None


def _owner_scope() -> Callable[[], contextlib.AbstractContextManager[object]]:
    """The profile scope bound now, for callbacks a client library runs on a thread or task of its own, where
    another profile's scope or none is bound. Entering it reads no file and never waits, so messages keep
    their order."""
    state = current_state()

    def enter() -> contextlib.AbstractContextManager[object]:
        if state.scope is None or state.home is None or state.secrets is None:
            # The launch profile's adapter: with nothing bound, the process's own values are already its own.
            from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed
            return contextlib.nullcontext() if current_scope() is None else launch_profile_scope_if_multiplexed()
        from agent.runtime_scope import owns_bound_scope
        if owns_bound_scope(state.home):
            return contextlib.nullcontext()
        from gateway.run import _profile_runtime_scope
        return _profile_runtime_scope(Path(state.home), dict(state.secrets.mapping),
                                      prepared_terminal_scope=state.terminal)

    return enter


def send_result(receipt: Receipt) -> SendResult:
    """``receipt`` for core's delivery paths. A failure that is or may be visible carries the markers each of
    them checks before it sends again: ``partial_overflow`` (the retry loop, the delivery router and cron's
    standalone lane), ``delivery_uncertain`` (the stream consumer) and ``ambiguous`` (prompts, media and an
    edit that may have replaced the whole message). ``delivered_prefix`` is the text the chat shows for
    certain, so the stream consumer sends only what follows it. ``permanent`` tells every one of them, and the
    delivery ledger, not to send it later. ``resume_token`` is for ``PluginAdapter`` itself."""
    ids = [str(item) for item in receipt.delivered_ids]
    # Core edits ``message_id`` as the newest part of a split message and keeps the others beside it.
    message_id = receipt.message_id or (ids[-1] if ids else None)
    success = receipt.success or not receipt.final
    prefix = receipt.delivered_text or ""
    visible = bool(ids or prefix) or receipt.uncertain
    raw: dict[str, object] = {}
    if ids:
        raw["delivered_message_ids"] = ids
    if not success and visible:
        raw["partial_overflow"] = True
        if prefix:
            raw["delivered_prefix"] = prefix
            raw["delivery_uncertain"] = receipt.uncertain  # the plugin's verdict, whatever its error text says
    if receipt.uncertain or not receipt.final or (not success and visible and not prefix):
        raw["delivery_uncertain"] = True
    if receipt.uncertain:
        raw["ambiguous"] = True
    if not success and receipt.permanent:
        raw["permanent"] = True
        raw.setdefault("delivery_uncertain", False)  # a refusal, even when its error text mentions a timeout
    elif not success and visible and receipt.resume_token:
        raw["resume_token"] = receipt.resume_token
    return SendResult(
        success=success, message_id=message_id, error=None if success else receipt.error or "The message was not sent",
        retryable=not success and not visible and not receipt.permanent and (
            receipt.retry_after is not None or receipt.never_sent),
        retry_after=None if receipt.permanent else receipt.retry_after, raw_response=raw or None,
        continuation_message_ids=tuple(item for item in ids if item != message_id), link_fallback=receipt.link_fallback)


class PluginAdapter(BasePlatformAdapter):
    """The gateway's side of a plugin transport. Hermes builds it; plugins implement `PlatformAdapter`."""

    _token: str | None = None  # the declared account's digest, never the credential itself
    opus_voice = False  # ``PlatformTraits.opus_voice``: voice notes are converted before the transport gets them

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        super().__init__(config, platform)
        self.transport = transport
        self.policy_env = policy_env
        self._connection: object | None = None
        self.webhook_endpoint: Callable[[], WebhookEndpoint | None] | None = None  # ``AdapterFactory.webhook``
        self._webhook: PluginWebhook | None = None
        self._callbacks: tuple[Dispatch, ReportFailure, ReportStatus, Authorized, IntakeAllowed] | None = None

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        """Connect the transport and mark the platform connected."""
        try:
            endpoint = self.webhook_endpoint() if self.webhook_endpoint is not None else None
        except Exception as exc:  # health: allow BLE001 -- ``binds_port`` is plugin code; the user must see why
            self._set_fatal_error("webhook_settings", f"The webhook settings are not usable: {exc}", retryable=False)
            return False
        if self._shared_listener_profile and endpoint is None:
            # Only a ``listen_port`` platform is asked to share the default profile's listener, and this transport
            # binds its own socket: the port belongs to the profile that already serves it.
            self._set_fatal_error("multiplex_no_shared_listener", "This platform opens its own port, so only the "
                                  "default profile can run it when one gateway serves several profiles", retryable=False)
            return False
        if self._token and not self._acquire_platform_lock(
                f"{self.platform.value}-credential", self._token, f"{self.platform.value} account"):
            return False
        connected = False
        try:
            connected = await self._connect_transport(is_reconnect, endpoint)
        finally:
            if not connected:
                release_transport(self.transport)
                self._release_platform_lock()
        return connected

    async def _open_webhook(self, endpoint: WebhookEndpoint, connection: object,
                            scope: Callable[[], contextlib.AbstractContextManager[object]]) -> bool:
        """Before the transport connects, so a taken port or path is found without signing in."""
        if not isinstance(self.transport, WebhookTransport):  # ``build_adapter`` checked it
            raise TypeError("Expected a transport with webhook")
        self._webhook = PluginWebhook(self.name, self.transport, endpoint, scope,
                                      lambda: self._connection is connection and self.is_connected)
        try:
            await self._webhook.open(self)
        except ImportError:
            self._set_fatal_error("missing_dep", "Webhooks need aiohttp, which is not installed", retryable=False)
        except ValueError as exc:
            self._set_fatal_error("webhook_path_in_use", str(exc), retryable=False)
        except OSError as exc:
            self._set_fatal_error("bind_failed", f"Could not listen on {endpoint.host}:{endpoint.port}: {exc}",
                                  retryable=True)
        else:
            return True
        return False

    async def _close_webhook(self) -> None:
        webhook, self._webhook = self._webhook, None
        if webhook is not None:
            await webhook.close()

    async def _connect_transport(self, is_reconnect: bool, endpoint: WebhookEndpoint | None = None) -> bool:
        connection = self._connection = object()
        hold_transport(self.transport)
        owner_scope = _owner_scope()

        async def dispatch(message: Inbound) -> None:
            if self._connection is not connection:
                raise RuntimeError("This platform connection has closed")
            with owner_scope():
                await self.receive(message)

        async def report_failure(reason: str, *, retryable: bool) -> None:
            if self._connection is not connection:
                return
            self._connection = None
            self._set_fatal_error("listener_failed", reason, retryable=retryable)
            await self._notify_fatal_error()

        async def report_status(status: Literal["connected", "retrying"], reason: str | None = None) -> None:
            if status not in ("connected", "retrying"):
                raise ValueError("Expected connected or retrying")
            if self._connection is not connection or not self.is_connected:
                return
            retrying = status == "retrying"
            self._write_runtime_status_safe(
                "transport_status", platform_state=status, error_code="transport_retrying" if retrying else None,
                error_message=(reason or "The connection dropped; reconnecting") if retrying else None)

        async def authorized(user_id: str, chat_type: str = "dm", chat_id: str | None = None) -> bool:
            await authorization_ready(self)
            with owner_scope():
                return (self._connection is connection
                        and self._is_sender_authorized(user_id, chat_type, chat_id) is True)

        async def intake_allowed(user_id: str, chat_type: str = "dm", chat_id: str | None = None) -> bool:
            with owner_scope():
                return self._connection is connection and self._admits(user_id, chat_type, chat_id or "")

        # A hosted transport reaches these through weak references; they live until the next connect.
        self._callbacks = (dispatch, report_failure, report_status, authorized, intake_allowed)
        accepted = declaration(self.transport.connect).parameters
        optional = {fn.__name__: fn for fn in (report_status, authorized, intake_allowed) if fn.__name__ in accepted}
        connected = False
        try:
            if endpoint is not None and not await self._open_webhook(endpoint, connection, owner_scope):
                return False
            connected = await self.transport.connect(
                dispatch, report_failure=report_failure, is_reconnect=is_reconnect, **optional)
            if not connected or self._connection is not connection:
                return False
            self._mark_connected()
            return True
        finally:
            if not connected:
                await self._close_webhook()
            if not connected and self._connection is connection:
                self._connection = None
                self._mark_disconnected()

    async def disconnect(self) -> None:
        """Disconnect the transport and stop accepting its messages."""
        self._connection = None
        try:
            try:
                await self._close_webhook()
            finally:
                await self.transport.disconnect()
        finally:
            release_transport(self.transport)
            self._release_platform_lock()
            self._mark_disconnected()
            let_go_of_object(self.transport)  # a reconnect builds a new adapter

    def _admits(self, user_id: str, chat_type: str, chat_id: str) -> bool:
        """Whether the platform's own policy lets a message in. The gateway's allowlists run after it."""
        return True

    async def receive(self, message: Inbound) -> None:
        """Route one inbound message into the gateway."""
        source = self.build_source(
            chat_id=message.chat_id, chat_name=message.chat_name, chat_type=message.chat_type,
            user_id=message.user_id, user_name=message.user_name, is_bot=message.is_bot,
            thread_id=message.thread_id, message_id=message.message_id, user_id_alt=message.user_id_alt,
        )
        await self.handle_message(MessageEvent(
            text=message.text, source=source, message_type=MessageType(message.kind),
            message_id=message.message_id, reply_to_message_id=message.reply_to,
            user_id=message.user_id, user_name=message.user_name,
            media_urls=[item.path for item in message.media], media_types=[item.mime_type for item in message.media],
            media_text_inlined=[item.text_inlined for item in message.media],
            allow_gateway_control=message.allow_gateway_control is not False, reply_expected=message.reply_expected,
            channel_prompt=message.channel_prompt, reply_to_text=message.reply_to_text,
            reply_to_author_id=message.reply_to_author_id, reply_to_is_own_message=message.is_own_message,
        ))

    async def get_chat_info(self, chat_id: str) -> dict[str, str]:
        """Look up a chat through the transport."""
        info = await self.transport.get_chat_info(chat_id)
        return {"name": info.name, "type": info.kind}

    async def _deliver(self, chat_id: str, text: str | None, reply_to: str | None,
                       metadata: Mapping[str, object] | None,
                       payload: Media | ApprovalCard | ClarifyCard | None = None, *,
                       plain_text: bool = False) -> SendResult:
        thread = metadata.get("thread_id") if metadata else None
        message = Outbound(
            chat_id, text or "", reply_to, str(thread) if thread is not None else None, payload,
            _public_metadata(metadata), interim=bool(metadata and metadata.get("_interim_send")),
            plain_text=plain_text, **sender_facts())
        if isinstance(payload, Media) and self.opus_voice:
            return send_result(await send_opus(
                payload, lambda media: self.transport.send(dataclasses.replace(message, payload=media))))
        return send_result(await self.transport.send(message))

    def _can_resume(self, result: SendResult) -> bool:
        return False

    def _send_retry_is_final(self, result: SendResult) -> bool:
        """A send that may be visible is never repeated, whatever its error text looks like, and neither is one
        the platform refused for good."""
        if refused_for_good(result):
            return True
        return (self._is_partial_delivery(result) and not self._can_resume(result)) or super()._send_retry_is_final(result)

    async def _send_plain_fallback(self, chat_id: str, content: str, *, reply_to: str | None,
                                   metadata: Any) -> SendResult:
        # A transport that splits long text gets all of it; any other gets what fits beside the notice.
        body = content if self.splits_long_messages else content[:3500]
        text = self.warning_text(t("gateway.notify.plain_fallback_prefix", content=body), body,
                                 chat_id=chat_id, metadata=metadata)
        return await self._deliver(chat_id, text, reply_to, metadata, plain_text=True)

    async def send(self, chat_id: str, content: str, reply_to: str | None = None,
                   metadata: Mapping[str, object] | None = None) -> SendResult:
        """Send text through the transport."""
        return await self._deliver(chat_id, content, reply_to, metadata)

    async def send_image(self, chat_id: str, image_url: str, caption: str | None = None,
                         reply_to: str | None = None, metadata: Mapping[str, object] | None = None) -> SendResult:
        """Send an image by URL."""
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("image_url", image_url))

    async def send_animation(self, chat_id: str, animation_url: str, caption: str | None = None,
                             reply_to: str | None = None, metadata: Mapping[str, object] | None = None) -> SendResult:
        """Send an animation by URL."""
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("animation_url", animation_url))

    async def send_document(self, chat_id: str, file_path: str, caption: str | None = None,
                            file_name: str | None = None, reply_to: str | None = None,
                            metadata: Mapping[str, object] | None = None, **kwargs: object) -> SendResult:
        """Send a local file."""
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("document", file_path, file_name))

    async def send_image_file(self, chat_id: str, image_path: str, caption: str | None = None,
                              reply_to: str | None = None, metadata: Mapping[str, object] | None = None,
                              **kwargs: object) -> SendResult:
        """Send a local image."""
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("image", image_path))

    async def send_video(self, chat_id: str, video_path: str, caption: str | None = None,
                         reply_to: str | None = None, metadata: Mapping[str, object] | None = None,
                         **kwargs: object) -> SendResult:
        """Send a local video."""
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("video", video_path))

    async def send_voice(self, chat_id: str, audio_path: str, caption: str | None = None,
                         reply_to: str | None = None, metadata: Mapping[str, object] | None = None,
                         is_voice: bool | None = None, **kwargs: object) -> SendResult:
        """Send a local audio file as a voice message."""
        if is_voice is None:
            is_voice = audio_path.lower().endswith((".ogg", ".opus"))
        return await self._deliver(chat_id, caption, reply_to, metadata, Media("voice", audio_path, is_voice=is_voice))

    async def play_tts(self, chat_id: str, audio_path: str, caption: str | None = None, reply_to: str | None = None,
                       metadata: Mapping[str, object] | None = None, **kwargs: object) -> SendResult:
        """Send a spoken reply, which is always a voice note."""
        return await self.send_voice(chat_id, audio_path, caption, reply_to, metadata, is_voice=True)


class CardAdapter(PluginAdapter):
    """A `PluginAdapter` for transports that render approval and clarify buttons."""

    async def _send_exec_approval_prompt(self, prompt: ExecApprovalPrompt) -> SendResult:
        card = ApprovalCard(prompt.session_key, prompt.request_id, tuple(prompt.actions))
        return await self._deliver(prompt.chat_id, prompt.text, None, prompt.metadata, card)

    async def send_clarify(self, chat_id: str, question: str, choices: list[str] | None, clarify_id: str,
                           session_key: str, metadata: dict[str, object] | None = None) -> SendResult:
        """Send a clarify question as a card, or as text when it has no choices."""
        if not choices:
            return await super().send_clarify(chat_id, question, choices, clarify_id, session_key, metadata)
        pending = get_pending(clarify_id)
        if pending is None or pending.session_key != session_key:
            return SendResult(success=False, error="Clarification is no longer pending")
        card = ClarifyCard(session_key, clarify_id, tuple(choices), pending.multi_select)
        return await self._deliver(chat_id, question, None, metadata, card)


class EditAdapter(PluginAdapter):
    """Edits through a transport that implements ``EditTransport``."""

    REQUIRES_EDIT_FINALIZE = True  # ``final`` reaches the transport even when the last edit changes no text

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        if not isinstance(transport, EditTransport):
            raise TypeError("Expected a transport with edit")
        super().__init__(config, platform, transport, policy_env)
        self.editor = transport

    async def edit_message(self, chat_id: str, message_id: str, content: str, *, finalize: bool = False,
                           metadata: Mapping[str, object] | None = None) -> SendResult:
        receipt = await self.editor.edit(chat_id, message_id, content, final=finalize)
        result = send_result(receipt)
        if result.success and result.message_id is None:
            result.message_id = message_id
        return result


class DeleteAdapter(PluginAdapter):
    """Deletes through a transport that implements ``DeleteTransport``."""

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        if not isinstance(transport, DeleteTransport):
            raise TypeError("Expected a transport with delete")
        super().__init__(config, platform, transport, policy_env)
        self.remover = transport

    async def delete_message(self, chat_id: str, message_id: str) -> bool:
        return await self.remover.delete(chat_id, message_id) is True


_RESUME_WAIT_SECS = 1.0


class ResumeAdapter(PluginAdapter):
    """Finishes a partly sent message through a transport that implements ``ResumeTransport``. Core's retry loop
    decides when: a send it may repeat carries a ``retry_after``, and it resumes one that is partly visible."""

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        if not isinstance(transport, ResumeTransport):
            raise TypeError("Expected a transport with resume")
        super().__init__(config, platform, transport, policy_env)
        self.resumer = transport

    async def _deliver(self, *args: Any, **kwargs: Any) -> SendResult:
        return self._resumable(await super()._deliver(*args, **kwargs))

    def _can_resume(self, result: SendResult) -> bool:
        return isinstance(result.raw_response, dict) and bool(result.raw_response.get("resume_token"))

    def _resumable(self, result: SendResult) -> SendResult:
        if self._can_resume(result) and result.retry_after is None:
            result.retry_after = _RESUME_WAIT_SECS
        return result

    async def _resume_partial_send(self, chat_id: str, result: SendResult, *, reply_to: str | None,
                                   metadata: Any) -> SendResult | None:
        if not self._can_resume(result):
            return None
        raw = result.raw_response
        try:
            receipt = restore(await self.resumer.resume(chat_id, raw["resume_token"], reply_to=reply_to),
                              Receipt | None)
            if receipt is not None and not isinstance(receipt, Receipt):
                raise TypeError("resume must return a Receipt or None")
        except Exception:  # health: allow BLE001 -- plugin code; the caller still has to settle the partial delivery
            logger.warning("[%s] resume failed; keeping the partial delivery", self.name, exc_info=True)
            return None
        if receipt is None:
            return None
        # A receipt covers its own attempt, and what the earlier ones put on screen is still there. The visible
        # start is known only while every part of it is: a part without its text ends that.
        ids = (*raw.get("delivered_message_ids", ()), result.message_id, *receipt.delivered_ids, receipt.message_id)
        prefix = raw.get("delivered_prefix")
        if prefix and (receipt.delivered_text or receipt.delivered_ids or receipt.message_id):
            prefix = prefix + receipt.delivered_text if receipt.delivered_text else None
        return self._resumable(send_result(dataclasses.replace(
            receipt, delivered_ids=tuple(dict.fromkeys(str(item) for item in ids if item)), delivered_text=prefix,
            uncertain=receipt.uncertain or (not receipt.success and bool(raw.get("ambiguous"))))))


class TypingAdapter(PluginAdapter):
    """Shows activity through a transport that implements ``TypingTransport``."""

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        if not isinstance(transport, TypingTransport):
            raise TypeError("Expected a transport with typing")
        super().__init__(config, platform, transport, policy_env)
        self.indicator = transport

    async def _typing(self, chat_id: str, active: bool, metadata: Mapping[str, object] | None) -> None:
        thread = metadata.get("thread_id") if metadata else None
        await self.indicator.typing(chat_id, active, thread_id=None if thread is None else str(thread))

    async def send_typing(self, chat_id: str, metadata: Mapping[str, object] | None = None) -> None:
        await self._typing(chat_id, True, metadata)

    async def stop_typing(self, chat_id: str, metadata: Mapping[str, object] | None = None) -> None:
        await self._typing(chat_id, False, metadata)


class ProcessingAdapter(PluginAdapter):
    """Reports each turn to a transport that implements ``ProcessingTransport``."""

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        if not isinstance(transport, ProcessingTransport):
            raise TypeError("Expected a transport with processing_started and processing_finished")
        super().__init__(config, platform, transport, policy_env)
        self.observer = transport

    async def on_processing_start(self, event: MessageEvent) -> None:
        await self.observer.processing_started(event.source.chat_id, event.message_id)

    async def on_processing_complete(self, event: MessageEvent, outcome: ProcessingOutcome) -> None:
        await self.observer.processing_finished(event.source.chat_id, event.message_id, outcome.value)


class ToolsetAdapter(PluginAdapter):
    """Limits each chat to the toolsets its ``ToolsetTransport`` names."""

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        if not isinstance(transport, ToolsetTransport):
            raise TypeError("Expected a transport with toolsets_for_chat")
        super().__init__(config, platform, transport, policy_env)
        self.limiter = transport

    def allowed_toolsets(self, source: "SessionSource") -> frozenset[str] | None:
        """The transport's answer for ``source``'s chat; one that fails or is not a list, tuple or
        set of names allows none."""
        try:
            names = self.limiter.toolsets_for_chat(source.chat_id, source.chat_type)
        except Exception as exc:  # health: allow BLE001 -- plugin code: any failure closes the chat's tools
            logger.warning("Platform %s failed to name a chat's toolsets (%s); the turn gets no tools",
                           self.platform.value, type(exc).__name__)
            return frozenset()
        if names is None:
            return None
        if not isinstance(names, (list, tuple, set, frozenset)) or not all(isinstance(name, str) for name in names):
            logger.warning("Platform %s must name a chat's toolsets in a list, tuple or set of "
                           "strings; the turn gets no tools", self.platform.value)
            return frozenset()
        return frozenset(names)


def limit_to_chat(enabled: set[str], adapter_for: "Callable[[SessionSource], BasePlatformAdapter | None]",
                  source: "SessionSource") -> set[str]:
    """``enabled``, the toolsets ``source``'s platform resolved to, without those its chat may not
    use. The chat's own transport answers, also for a conversation its chat moved past. A platform
    known to limit chats gives a turn whose adapter cannot answer NO tools, not the platform's."""
    adapter = adapter_for(lane_source(source))
    if isinstance(adapter, ToolsetAdapter):
        allowed = adapter.allowed_toolsets(source)
        return enabled if allowed is None else enabled & allowed
    if _limits_chats(source):
        return set()
    return enabled


def _limits_chats(source: "SessionSource") -> bool:
    """Whether this source's platform declared that its transports limit each chat: the declaration
    lives on the registration, so it answers even when no adapter was ever built."""
    name = str(getattr(source.platform, "value", source.platform) or "").strip().lower()
    entry = platform_registry.loaded_entry_any_scope(name) if name else None
    factory = getattr(entry, "adapter_factory", None) if entry is not None else None
    return bool(getattr(factory, "limits_chats", False))


def allow_all_env(platform: str) -> str:
    """The operator's opt-in that lets an ``open`` policy admit every sender of ``platform``."""
    return f"{platform.upper().replace('-', '_')}_ALLOW_ALL_USERS"


def _policy(value: object) -> str:
    return value.strip().lower() if isinstance(value, str) and value.strip() else "pairing"


def _env(name: str) -> str:
    return str(get_scoped_secret(name, "") or "") if name else ""


def _entries(value: object) -> frozenset[str]:
    items = value.split(",") if isinstance(value, str) else value if isinstance(value, (list, tuple)) else ()
    return frozenset(text for item in items if (text := str(item).strip()))


class AccessPolicyAdapter(OwnAccessPolicyMixin, PluginAdapter):
    """Applies ``dm_policy``/``group_policy``/``allow_from``/``group_allow_from`` from the platform's
    config before an inbound message reaches the gateway, which runs its own allowlists afterwards.
    A setting the config leaves out comes from its declared environment name. A missing policy is
    ``pairing``; ``open`` needs ``GATEWAY_ALLOW_ALL_USERS`` or the platform's opt-in."""

    ALLOW_ALL_ENV_PREFIX = "GATEWAY"

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        super().__init__(config, platform, transport, policy_env)
        extra = config.extra or {}
        # The same reading as the gateway's startup check of ``PlatformEntry.own_policy_env``.
        self._dm_policy = _policy(extra.get("dm_policy") or _env(policy_env.dm_policy))
        self._group_policy = _policy(extra.get("group_policy") or _env(policy_env.group_policy))
        self._allow_from, self._group_allow_from = _entries(extra.get("allow_from")), _entries(
            extra.get("group_allow_from"))
        self._listed = {key for key in ("allow_from", "group_allow_from") if extra.get(key) is not None}

    def _allow_all_env_names(self) -> tuple[str, ...]:
        return ("GATEWAY_ALLOW_ALL_USERS", self.policy_env.allow_all or allow_all_env(self.platform.value))

    def _live_dm_allow_from(self) -> frozenset[str]:
        # Read per message: an edited environment list applies without a new adapter, as in the gateway's check.
        return frozenset(self._allow_from) if "allow_from" in self._listed else _entries(_env(self.policy_env.allow_from))

    def _is_group_allowed(self, chat_id: str, sender_id: str = "") -> bool:
        if self._group_policy == "allowlist" and "group_allow_from" not in self._listed:
            return self._entry_matches(_entries(_env(self.policy_env.group_allow_from)), chat_id)
        return super()._is_group_allowed(chat_id, sender_id)

    def _entry_matches(self, entries: Iterable[str], target: str) -> bool:
        if self.policy_env.wildcard and "*" in entries:
            return True
        if self.policy_env.case_insensitive:
            return target.casefold() in {entry.casefold() for entry in entries}
        return super()._entry_matches(entries, target)

    def _admits(self, user_id: str, chat_type: str, chat_id: str) -> bool:
        return self._is_dm_intake_allowed(user_id) if chat_type == "dm" else self._is_group_allowed(chat_id, user_id)

    async def receive(self, message: Inbound) -> None:
        if self._admits(message.user_id, message.chat_type, message.acl_chat_id or message.chat_id):
            await super().receive(message)


@dataclass
class VoiceStream(StreamingTTSHandle):
    stream_id: str = ""
    ended: bool = False


class VoiceAdapter(PluginAdapter):
    """Streams spoken replies through a transport that implements ``VoiceTransport``."""

    def __init__(self, config: PlatformConfig, platform: Platform, transport: PlatformAdapter,
                 policy_env: PolicyEnv = PolicyEnv()) -> None:
        if not isinstance(transport, VoiceTransport):
            raise TypeError("A streaming_voice platform needs begin_voice, write_voice and end_voice")
        super().__init__(config, platform, transport, policy_env)
        self.voice = transport

    def supports_streaming_tts(self, chat_id: str, audio_format: AudioFormat) -> bool:
        return self.is_connected and audio_format.sample_width == 2

    async def begin_streaming_tts(self, chat_id: str, audio_format: AudioFormat,
                                  metadata: dict[str, Any] | None = None) -> VoiceStream | None:
        stream_id = await self.voice.begin_voice(chat_id, audio_format.sample_rate, audio_format.channels)
        return None if stream_id is None else VoiceStream(chat_id, audio_format, stream_id=stream_id)

    async def write_streaming_tts(self, handle: StreamingTTSHandle, chunk: bytes) -> None:
        if isinstance(handle, VoiceStream) and not (handle.aborted or handle.ended):
            await self.voice.write_voice(handle.stream_id, chunk)

    async def finish_streaming_tts(self, handle: StreamingTTSHandle, *, interrupted: bool = False) -> None:
        await self._end(handle, interrupted=interrupted, error=None)

    async def abort_streaming_tts(self, handle: StreamingTTSHandle, error: str | None = None) -> None:
        await self._end(handle, interrupted=True, error=error or "aborted")

    async def _end(self, handle: StreamingTTSHandle, *, interrupted: bool, error: str | None) -> None:
        if not isinstance(handle, VoiceStream) or handle.ended:
            return
        handle.ended = True
        await self.voice.end_voice(handle.stream_id, interrupted=interrupted, error=error)


@functools.cache
def adapter_class(cards: bool, access_policy: bool, streaming_voice: bool, edits: bool = False, typing: bool = False,
                  processing: bool = False, deletes: bool = False, resumes: bool = False,
                  toolsets: bool = False) -> type[PluginAdapter]:
    chosen = ((AccessPolicyAdapter, access_policy), (VoiceAdapter, streaming_voice), (CardAdapter, cards),
              (ResumeAdapter, resumes), (EditAdapter, edits), (DeleteAdapter, deletes), (TypingAdapter, typing),
              (ProcessingAdapter, processing), (ToolsetAdapter, toolsets))
    bases = tuple(cls for cls, enabled in chosen if enabled) or (PluginAdapter,)
    if len(bases) == 1:
        return bases[0]
    combined = types.new_class("".join(cls.__name__.removesuffix("Adapter") for cls in bases) + "Adapter", bases)
    if not issubclass(combined, PluginAdapter):
        raise TypeError("Expected a plugin adapter")
    return combined


def credential_digest(platform: str, credential: str | None) -> str | None:
    """The only form in which Hermes keeps or compares a platform's account credential."""
    text = (credential or "").strip()
    return hashlib.sha256(f"hermes-platform:{platform}:{text}".encode("utf-8", "surrogatepass")).hexdigest() if text \
        else None


@contextlib.contextmanager
def letting_go(adapter: object) -> Iterator[None]:
    """The gateway tears *adapter* down here and gives up on it after, even when ``disconnect()`` still hangs."""
    try:
        yield
    finally:
        if isinstance(adapter, PluginAdapter):
            release_transport(adapter.transport)


def build_adapter(factory: AdapterFactory, config: PlatformConfig) -> PluginAdapter:
    """One adapter over a new transport. An optional protocol the transport implements selects its class: core
    asks whether an adapter overrides ``delete_message``, so a transport without it must not get the override."""
    transport = factory.create(config)
    limits = isinstance(transport, ToolsetTransport)
    if limits and not factory.limits_chats:
        raise TypeError(f"Platform {factory.name!r}: the transport has toolsets_for_chat; set limits_chats=True")
    if factory.limits_chats and not limits:
        raise TypeError(f"Platform {factory.name!r}: limits_chats=True needs a ToolsetTransport: define "
                        "toolsets_for_chat and every PlatformAdapter method on the transport's class")
    if factory.webhook is not None and not isinstance(transport, WebhookTransport):
        raise TypeError("A platform that declares a webhook needs a transport with webhook")
    cls = adapter_class(factory.cards, factory.access_policy, factory.streaming_voice,
                        isinstance(transport, EditTransport), isinstance(transport, TypingTransport),
                        isinstance(transport, ProcessingTransport), isinstance(transport, DeleteTransport),
                        isinstance(transport, ResumeTransport), limits)
    adapter = cls(config, Platform(factory.name), transport, factory.policy_env)
    for name, value in factory.traits.items():
        setattr(adapter, name, value)
    if factory.webhook is not None:
        adapter.webhook_endpoint = functools.partial(factory.webhook, config)
    if factory.credential_digest is not None:
        # ``_token`` is where a multiplexed gateway looks for the account it must not run twice.
        adapter._token = factory.credential_digest(config)
    return adapter


class _TelegramChat(Protocol):
    type: str


class _TelegramMessage(Protocol):
    chat_id: int
    message_id: int
    message_thread_id: int | None
    chat: _TelegramChat


class _TelegramUser(Protocol):
    id: int
    first_name: str


class _TelegramQuery(Protocol):
    data: str | None
    from_user: _TelegramUser
    message: _TelegramMessage | None

    async def answer(self, text: str | None = None) -> object: ...


class _TelegramUpdate(Protocol):
    callback_query: _TelegramQuery | None


class _TelegramApplication(Protocol):
    handlers: dict[int, list[Any]]

    def add_handler(self, handler: object) -> object: ...

    def remove_handler(self, handler: object) -> object: ...


class _ButtonGate(Protocol):
    def button_handler(self, callback: Callable[..., Coroutine[Any, Any, None]], pattern: str) -> object: ...

    def _is_callback_user_authorized(self, user_id: str, *, chat_id: str | None = None,
                                     chat_type: str | None = None, thread_id: str | None = None,
                                     user_name: str | None = None) -> bool: ...


class TelegramButtons:
    """A ``register_platform_handler("telegram", ...)`` factory: taps on ``<prefix>:<payload>`` reach
    ``press`` only after the same check the gateway's own buttons use. ``retire`` stops delivery."""

    def __init__(self, prefix: str, press: Callable[[ButtonPress], Awaitable[str | None]]) -> None:
        self.prefix, self.press, self.active = prefix, press, True

    def __repr__(self) -> str:
        return f"TelegramButtons({self.prefix!r})"

    def retire(self) -> None:
        self.active = False

    def __call__(self, native: _TelegramApplication, adapter: _ButtonGate) -> None:
        # Telegram runs only the first match in a group, so an earlier handler for this prefix would keep the taps.
        # The new handler exists before the old one goes: the gateway tells handlers apart by ``id``.
        handler = adapter.button_handler(functools.partial(self.tap, adapter), f"^{re.escape(self.prefix)}:")
        for mounted in [item for item in native.handlers.get(0, ()) if self._replaces(item)]:
            native.remove_handler(mounted)
        native.add_handler(handler)

    def _replaces(self, handler: object) -> bool:
        tap = getattr(getattr(handler, "callback", None), "func", None)
        owner = getattr(tap, "__self__", None)
        return isinstance(owner, TelegramButtons) and owner.prefix == self.prefix

    async def tap(self, adapter: _ButtonGate, update: _TelegramUpdate, _context: object) -> None:
        query = update.callback_query
        if query is None or not query.data:
            return
        message = query.message
        if message is None or not self.active:
            await query.answer(text="This button is no longer available.")
            return
        chat_id, user_id = str(message.chat_id), str(query.from_user.id)
        thread = None if message.message_thread_id is None else str(message.message_thread_id)
        if not adapter._is_callback_user_authorized(user_id, chat_id=chat_id, chat_type=message.chat.type,
                                                     thread_id=thread, user_name=query.from_user.first_name):
            await query.answer(text="You are not allowed to use this button.")
            return
        payload = query.data[len(self.prefix) + 1:]
        reply = await self.press(ButtonPress("telegram", chat_id, user_id, payload, str(message.message_id), thread))
        await query.answer(text=reply or None)


class _KeyCheck(Protocol):
    def _check_auth(self, request: "web.Request") -> "web.Response | None": ...


_ROUTE_DISPATCHER = "plugin_route_dispatcher"
_route_generation = itertools.count()


class PluginRouteDispatcher:
    """Serves plugin routes under ``/plugins/`` on one API server. aiohttp freezes an application's router when
    the server starts, so plugins change this private table instead. It runs as a middleware, after the
    application's own router: a native route a plugin factory added there keeps its path, whichever loaded first."""

    middleware: "Middleware"

    def __init__(self, adapter: _KeyCheck) -> None:
        from aiohttp import web

        self.adapter = adapter
        self._router = web.UrlDispatcher()
        self._served: dict[web.AbstractRoute, ApiRoute] = {}

    def mount(self, route: "ApiRoute") -> None:
        """Add ``route``, replacing its method and path's previous owner and dropping retired routes.
        A path aiohttp rejects raises here and leaves the table unchanged."""
        self._rebuild(route)

    def _rebuild(self, extra: "ApiRoute | None" = None) -> None:
        from aiohttp import web

        table = {(item.method, item.path): item for item in self._served.values() if item.active}
        if extra is not None:
            table[extra.method, extra.path] = extra
        router = web.UrlDispatcher()
        served = {router.add_route(item.method, item.path, _table_entry): item for item in table.values()}
        self._router, self._served = router, served

    async def _lookup(self, request: "web.Request") -> "tuple[ApiRoute | None, dict[str, str], set[str]]":
        """The live route for ``request`` with its path parameters, else the methods its path does serve."""
        from aiohttp import web

        if any(not item.active for item in self._served.values()):
            self._rebuild()  # Method negotiation must not advertise a retired route.
        served = self._served
        match = await self._router.resolve(request)
        if isinstance(match.http_exception, web.HTTPMethodNotAllowed):
            return None, {}, set(match.http_exception.allowed_methods)
        route = served.get(match.route)
        return (route if route is not None and route.active else None), dict(match), set()

    async def dispatch(self, request: "web.Request", native: "Handler") -> "web.StreamResponse":
        """Answer from the table unless the application's router gave the path to a native route."""
        from aiohttp import web

        if not request.rel_url.path_safe.startswith("/plugins/"):
            return await native(request)
        found = request.match_info
        error = found.http_exception
        resource = found.route.resource
        # A sub-application answers for its whole prefix. A catch-all outside /plugins is less specific
        # than a plugin route, so it gets only what no plugin route serves.
        if len(found.apps) > 1 or (
            error is None and resource is not None and resource.canonical.startswith("/plugins")
        ):
            return await native(request)
        route, params, methods = await self._lookup(request)
        native_methods = error.allowed_methods if isinstance(error, web.HTTPMethodNotAllowed) else set()
        if route is None and (error is None or (native_methods and not methods)):
            return await native(request)
        refusal = self.adapter._check_auth(request)
        if refusal is not None:
            return await native(request) if route is None and native_methods else refusal
        if route is not None:
            return await route.serve(request, params)
        if methods:
            raise web.HTTPMethodNotAllowed(request.method, methods | native_methods)
        return web.json_response({"error": "This plugin route is no longer available"}, status=404)


async def _table_entry(_request: "web.Request") -> "web.StreamResponse":
    """Fills the handler slot of the private table, which is only ever resolved."""
    raise NotImplementedError


def install_plugin_route_dispatcher(app: "web.Application", adapter: _KeyCheck) -> PluginRouteDispatcher:
    """The application's dispatcher, installed on first use; that first use must precede server startup.
    Each call before startup makes it innermost again, so middleware a plugin added since then wraps its routes."""
    from aiohttp import web

    dispatcher = app.get(_ROUTE_DISPATCHER)
    if dispatcher is None:
        dispatcher = PluginRouteDispatcher(adapter)

        @web.middleware
        async def plugin_routes(request: web.Request, handler: "Handler") -> web.StreamResponse:
            return await dispatcher.dispatch(request, handler)

        dispatcher.middleware = plugin_routes
        app.middlewares.append(plugin_routes)  # innermost, where a routed handler would run
        app[_ROUTE_DISPATCHER] = dispatcher
    elif not app.frozen and app.middlewares[-1] is not dispatcher.middleware:
        app.middlewares.remove(dispatcher.middleware)
        app.middlewares.append(dispatcher.middleware)
    return dispatcher


class ApiRoute:
    """A ``register_platform_handler("api_server", ...)`` factory serving ``/plugins/<plugin_id><path>``
    behind the API server's key check. ``retire`` answers 404 once the plugin unloads."""

    def __init__(self, plugin_id: str, method: str, path: str,
                 handle: Callable[[RouteRequest], Awaitable[RouteResponse]]) -> None:
        self.method, self.path, self.handle, self.active = method, f"/plugins/{plugin_id}{path}", handle, True
        self._generation = next(_route_generation)

    def __repr__(self) -> str:
        # Adapters skip a factory whose repr is already wired, so a reloaded plugin's route must differ.
        return f"ApiRoute({self.method!r}, {self.path!r}, generation={self._generation})"

    def retire(self) -> None:
        self.active = False

    def __call__(self, native: "web.Application", adapter: _KeyCheck) -> None:
        install_plugin_route_dispatcher(native, adapter).mount(self)

    async def serve(self, request: "web.Request", params: dict[str, str]) -> "web.Response":
        return http_response(await self.handle(RouteRequest(
            request.method, request.path, params, dict(request.query), await request.read(), request.content_type,
        )))
