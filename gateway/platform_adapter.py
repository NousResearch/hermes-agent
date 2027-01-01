"""One gateway connection. The transport supplies events, never a session or an authorization verdict."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from gateway.config import PlatformConfig
    from gateway.platforms.base import BasePlatformAdapter
    from gateway.platforms.plugin_webhook import WebhookEndpoint


def _read_only(value: object) -> object:
    """Settings as plain data nobody can change: mappings are read-only, lists become tuples."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _read_only(item) for key, item in value.items()})
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_read_only(item) for item in value)
    return str(value)  # a YAML date


def _empty() -> Mapping[str, object]:
    return MappingProxyType({})


@dataclass(frozen=True, slots=True)
class HomeChat:
    """The chat where Hermes sends proactive messages for a platform."""

    chat_id: str
    name: str = "Home"
    thread_id: str | None = None


@dataclass(frozen=True, slots=True)
class PlatformSettings:
    """One platform's own `platforms.<name>` section with its environment values applied. Read-only.

    `extra` holds every key Hermes does not name itself, with lists as tuples. The printed form
    leaves out the credentials and `extra`.
    """

    enabled: bool = False
    token: str | None = field(default=None, repr=False)
    api_key: str | None = field(default=None, repr=False)
    home_channel: HomeChat | None = None
    reply_to_mode: str = "first"
    typing_indicator: bool = True
    typing_status_text: str | None = None
    extra: Mapping[str, object] = field(default_factory=_empty, repr=False, hash=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra", _read_only(self.extra))


def platform_settings(config: "PlatformConfig") -> PlatformSettings:
    """What a plugin may read of its own platform's gateway config."""
    home = config.home_channel
    return PlatformSettings(
        enabled=config.enabled, token=config.token, api_key=config.api_key,
        home_channel=None if home is None else HomeChat(home.chat_id, home.name, home.thread_id),
        reply_to_mode=config.reply_to_mode, typing_indicator=config.typing_indicator,
        typing_status_text=config.typing_status_text,
        extra={key: value for key, value in (config.extra or {}).items() if key != "_enabled_explicit"},
    )


@dataclass(frozen=True, slots=True)
class Attachment:
    """A received file saved on this machine."""

    path: str
    mime_type: str
    text_inlined: bool | None = None


@dataclass(frozen=True, slots=True)
class Inbound:
    """A message the transport received."""

    chat_id: str
    user_id: str
    text: str
    message_id: str | None = None
    thread_id: str | None = None
    chat_type: Literal["dm", "group", "channel", "forum"] = "dm"
    chat_name: str | None = None
    user_name: str | None = None
    is_bot: bool = False
    reply_to: str | None = None
    media: tuple[Attachment, ...] = ()
    kind: Literal["text", "command", "photo", "video", "voice", "audio", "document", "sticker", "location"] = "text"
    user_id_alt: str | None = None
    """The sender's stable second ID, when the platform has one. Group sessions prefer it to `user_id`."""
    allow_gateway_control: bool | None = None
    """`False` keeps the text conversational: it never runs a command or answers a prompt."""
    reply_expected: bool | None = None
    """`False` when the message was meant for someone else, so Hermes may stay silent."""
    channel_prompt: str | None = None
    """Instructions for this chat. Sent with the turn, never stored in the transcript."""
    reply_to_text: str | None = None
    reply_to_author_id: str | None = None
    is_own_message: bool = False
    """Whether `reply_to` names a message this bot sent."""
    acl_chat_id: str | None = None
    """The ID `access_policy` looks up in `group_allow_from` instead of `chat_id`, such as the server that
    holds a channel. The gateway's own group allowlist still compares `chat_id`."""


@dataclass(frozen=True, slots=True)
class Media:
    """A file or URL to send. `source` is a path unless `kind` ends in `_url`."""

    kind: Literal["image", "image_url", "voice", "video", "document", "animation_url"]
    source: str
    filename: str | None = None
    is_voice: bool = False
    """Whether a `voice` file is a voice note. `False` for other audio, such as an MP3."""


@dataclass(frozen=True, slots=True)
class ApprovalCard:
    """Approval buttons to render. Each action is `(label, choice, style)`."""

    session_key: str
    request_id: str | None
    actions: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True)
class ClarifyCard:
    """A clarify question's choices to render as buttons."""

    session_key: str
    clarify_id: str
    choices: tuple[str, ...]
    multi_select: bool


@dataclass(frozen=True, slots=True)
class Outbound:
    """A message for the transport to send."""

    chat_id: str
    text: str
    reply_to: str | None = None
    thread_id: str | None = None
    payload: Media | ApprovalCard | ClarifyCard | None = None
    metadata: Mapping[str, object] | None = field(default=None, hash=False)
    """Plain delivery facts from the sender, such as a cron `job_id`, and `session_id` when the text is that
    run's own answer. The thread is in `thread_id`."""
    origin: str | None = None
    """The platform whose session is sending, or `None` outside a session."""
    interim: bool = False
    """Whether the turn is still running, so more messages follow."""
    plain_text: bool = False
    """Whether to send the text without markup, because the platform refused the formatted message."""
    origin_session_id: str | None = None
    """The session that is sending, or `None` outside a session."""
    delegated: bool = False
    """Whether a delegated child agent, or a process it started, is sending."""


@dataclass(frozen=True, slots=True)
class Receipt:
    """Success means the entire message was delivered, including attachments or buttons.

    Hermes retries a failed send, or repeats it as plain text. It does neither when the receipt says
    that part of the message is or may be visible (`delivered_ids`, `uncertain`). Delivery recovery
    can still repeat a lost reply later, marked as a possible duplicate.

    A failed send or edit that put only the start of the text on screen should name that part in
    `delivered_text`. A streamed reply then continues right after it. Without `delivered_text`, Hermes
    cannot tell where to continue: it treats a new message as shown in full and leaves the rest to
    delivery recovery, and after an edit it sends everything the last successful update did not show.

    A `ResumeTransport` can name a `resume_token` with such a partial failure. Hermes then asks it to
    send the rest instead of giving up on the message.
    """

    success: bool
    message_id: str | None = None
    error: str | None = None
    retry_after: float | None = None
    delivered_ids: tuple[str, ...] = ()
    """Every message the platform accepted, in order, when one send became several."""
    final: bool = True
    """`False` when the transport took over the message and finishes it itself. Hermes counts it as sent."""
    uncertain: bool = False
    """Whether the platform may have accepted the message without confirming it."""
    never_sent: bool = False
    """Whether nothing left this machine, so sending again is safe."""
    link_fallback: bool = False
    """Whether a file went out as a link instead of an upload."""
    delivered_text: str | None = None
    """The start of the text that is certainly visible after a failure, exactly as Hermes passed it."""
    permanent: bool = False
    """Whether the platform refused for good, for example a blocked chat. Hermes then neither retries the
    send, now or later, nor repeats it as plain text. After a refused preview or edit of a streamed reply it
    still sends the whole reply once."""
    resume_token: str | None = None
    """What `ResumeTransport.resume` needs to send the missing rest without repeating the start."""


@dataclass(frozen=True, slots=True)
class ChatInfo:
    """A chat's display name and kind."""

    name: str
    kind: Literal["dm", "group", "channel", "forum"]


Dispatch = Callable[[Inbound], Awaitable[None]]
"""Passes one inbound message to the gateway. Raises `RuntimeError` after its connection closes."""


class ReportFailure(Protocol):
    """Tells the gateway that the listener stopped."""

    async def __call__(self, reason: str, *, retryable: bool) -> None:
        """Report why the listener stopped. `retryable` lets the gateway reconnect."""
        ...


class ReportStatus(Protocol):
    """Shows the connection's state in `hermes gateway status` without ending the connection."""

    async def __call__(self, status: Literal["connected", "retrying"], reason: str | None = None) -> None:
        """Report `retrying` while the transport reconnects by itself, then `connected`."""
        ...


class Authorized(Protocol):
    """Asks whether the gateway's allowlists and pairings admit a sender of this platform."""

    async def __call__(self, user_id: str, chat_type: str = "dm", chat_id: str | None = None) -> bool:
        """`False` also when Hermes cannot tell or the connection has closed."""
        ...


class IntakeAllowed(Protocol):
    """Asks whether `access_policy` lets a message in, before the transport downloads its files.

    Unlike `Authorized`, this admits a direct message from an unknown sender who may still pair.
    `dispatch` runs the same check, so a transport that never asks loses no protection.
    """

    async def __call__(self, user_id: str, chat_type: str = "dm", chat_id: str | None = None) -> bool:
        """`chat_id` is what the message would carry as `acl_chat_id`, else its `chat_id`. `True` without an
        `access_policy`, and `False` once the connection has closed."""
        ...


@runtime_checkable
class PlatformAdapter(Protocol):
    """The transport a messaging platform plugin implements.

    `connect` can also declare the keyword arguments `report_status` (`ReportStatus`), `authorized`
    (`Authorized`) and `intake_allowed` (`IntakeAllowed`). Hermes passes each one only to a transport
    that names it.
    """

    async def connect(self, dispatch: Dispatch, *, report_failure: ReportFailure, is_reconnect: bool) -> bool:
        """Open the connection and start listening. Return whether it succeeded."""
        ...

    async def disconnect(self) -> None:
        """Stop listening and close the connection."""
        ...

    async def send(self, message: Outbound) -> Receipt:
        """Deliver one message and return its receipt."""
        ...

    async def get_chat_info(self, chat_id: str) -> ChatInfo:
        """Look up a chat's name and kind."""
        ...


@runtime_checkable
class VoiceTransport(PlatformAdapter, Protocol):
    """Plays a reply while it is generated. Chunks are signed 16-bit little-endian PCM.

    `begin_voice` returns a stream id, or None to let Hermes send a whole audio file instead.
    Hermes calls `end_voice` once per stream and never writes to a stream after that.
    """

    async def begin_voice(self, chat_id: str, sample_rate: int, channels: int) -> str | None:
        """Open a voice stream and return its ID, or `None` to receive an audio file instead."""
        ...

    async def write_voice(self, stream_id: str, chunk: bytes) -> None:
        """Play one chunk of PCM audio."""
        ...

    async def end_voice(self, stream_id: str, *, interrupted: bool, error: str | None) -> None:
        """Close the stream. `error` is set when synthesis failed."""
        ...


@runtime_checkable
class EditTransport(PlatformAdapter, Protocol):
    """Changes messages it sent. Hermes finds this method on the transport."""

    async def edit(self, chat_id: str, message_id: str, text: str, *, final: bool) -> Receipt:
        """Replace a message's text. `final` marks the last edit of a streamed reply."""
        ...


@runtime_checkable
class DeleteTransport(PlatformAdapter, Protocol):
    """Removes messages it sent, with or without `EditTransport`. Hermes finds this method on the transport."""

    async def delete(self, chat_id: str, message_id: str) -> bool:
        """Remove a message. Return whether it is gone."""
        ...


@runtime_checkable
class ResumeTransport(PlatformAdapter, Protocol):
    """Finishes a message that was only partly sent. Hermes finds this method on the transport."""

    async def resume(self, chat_id: str, token: str, *, reply_to: str | None) -> Receipt | None:
        """Send what the failed `Receipt` with this `resume_token` left out.

        The receipt covers only this attempt: Hermes adds its IDs and `delivered_text` to the earlier
        ones. To be asked again, fail with a `resume_token`. Return `None` when the rest cannot be sent
        safely; Hermes then keeps the partial failure, as it does when this raises.
        """
        ...


@runtime_checkable
class TypingTransport(PlatformAdapter, Protocol):
    """Shows that Hermes is working. Hermes finds this method on the transport."""

    async def typing(self, chat_id: str, active: bool, *, thread_id: str | None) -> None:
        """Show or clear the indicator. Hermes repeats `active=True` every few seconds."""
        ...


@runtime_checkable
class ProcessingTransport(PlatformAdapter, Protocol):
    """Marks the message Hermes is working on, for example with a reaction."""

    async def processing_started(self, chat_id: str, message_id: str | None) -> None:
        """A turn began for this message."""
        ...

    async def processing_finished(
        self, chat_id: str, message_id: str | None, outcome: Literal["success", "failure", "cancelled"]
    ) -> None:
        """The turn ended."""
        ...


@runtime_checkable
class ToolsetTransport(PlatformAdapter, Protocol):
    """Limits the toolsets of each chat. The platform declares ``limits_chats=True``; Hermes checks
    this method on the transport when it builds the adapter."""

    def toolsets_for_chat(self, chat_id: str, chat_type: str
                          ) -> list[str] | tuple[str, ...] | set[str] | frozenset[str] | None:
        """Name the toolsets this chat may use. `None` keeps the platform's own toolsets, an empty
        answer allows no tools, and `chat_type` is the type its messages arrived with, such as
        `dm` or `group`.

        A limit only narrows the toolsets the platform resolved to; name plugin toolsets and MCP
        servers too, or the chat goes without them. A call that raises or answers anything else
        gives the turn no tools. Hermes asks before each turn, off the event loop, and takes the
        answer synchronously, with no timeout: answer from memory, return promptly, and keep the
        answer stable, because a change rebuilds the conversation's prompt."""
        ...


@dataclass(frozen=True, slots=True)
class ButtonPress:
    """A tap the gateway authorized on a button whose data starts with the declared prefix."""

    platform: str
    chat_id: str
    user_id: str
    payload: str
    message_id: str | None = None
    thread_id: str | None = None


@dataclass(frozen=True, slots=True)
class RouteRequest:
    """An API server request that already passed the server's key check."""

    method: str
    path: str
    params: dict[str, str]
    query: dict[str, str]
    body: bytes
    content_type: str


@dataclass(frozen=True, slots=True)
class RouteResponse:
    """A plugin route's reply."""

    status: int = 200
    body: str | bytes = ""
    content_type: str = "text/plain"


@dataclass(frozen=True, slots=True)
class WebhookRequest:
    """One POST to the platform's webhook. Nobody has checked who sent it.

    `path` is the configured path, without the `/p/<profile>` prefix. Header names are lowercase, and a
    repeated header is joined with `, `. `body` holds the exact bytes sent, for a signature check. It is
    still compressed when `content-encoding` says so. On the shared listener Hermes answers 415 to a compressed
    request instead. `remote` is the peer's address, which behind a reverse proxy is the proxy's. The printed
    form leaves out headers and body.
    """

    path: str
    headers: Mapping[str, str] = field(repr=False, hash=False)
    body: bytes = field(repr=False)
    remote: str | None = None


@runtime_checkable
class WebhookTransport(PlatformAdapter, Protocol):
    """Receives its messages as webhooks on an endpoint that Hermes opens. Needs `PlatformTraits.webhook`."""

    async def webhook(self, request: WebhookRequest) -> RouteResponse:
        """Answer one request. Check its signature or token first: Hermes does not.

        Hermes calls this only while the transport is connected, up to 4 at a time. The sender gets a 503
        after 30 seconds without an answer, and a 500 when this raises.
        """
        ...


@dataclass(frozen=True, slots=True)
class PolicyEnv:
    """Environment names an ``access_policy`` adapter reads for a setting ``platforms.<name>`` leaves out, and
    how it compares an allowlist entry with an ID."""

    dm_policy: str = ""
    group_policy: str = ""
    allow_from: str = ""
    group_allow_from: str = ""
    allow_all: str = ""
    case_insensitive: bool = False
    wildcard: bool = False


# The transports the gateway connects or has connected, by id: a plugin's transport need not be hashable.
_connected: dict[int, PlatformAdapter] = {}


def hold_transport(transport: PlatformAdapter) -> None:
    """From a connection attempt until ``release_transport``, a plugin reload leaves *transport* its services."""
    _connected[id(transport)] = transport


def release_transport(transport: PlatformAdapter) -> None:
    _connected.pop(id(transport), None)


def transport_held(transport: PlatformAdapter) -> bool:
    return id(transport) in _connected


@dataclass(frozen=True, slots=True)
class AdapterFactory:
    """Use as ``register_platform(adapter_factory=...)``. A new transport owns each connection.

    ``traits`` are attributes set on every adapter. ``credential_digest`` names the account an adapter
    signs in with, already hashed: only one profile on this machine connects with it at a time. ``webhook``
    is where Hermes receives POST requests for the transport, or ``None`` when these settings open no port."""

    name: str
    create: Callable[["PlatformConfig"], PlatformAdapter]
    cards: bool = False
    access_policy: bool = False
    streaming_voice: bool = False
    policy_env: PolicyEnv = PolicyEnv()
    traits: Mapping[str, object] = field(default_factory=_empty, hash=False)
    credential_digest: Callable[["PlatformConfig"], str | None] | None = None
    webhook: Callable[["PlatformConfig"], "WebhookEndpoint | None"] | None = None
    # A platform that declares it gives a turn whose adapter is gone or cannot answer NO tools,
    # never the platform's full selection: the declaration outlives any one adapter build.
    limits_chats: bool = False

    def __call__(self, config: "PlatformConfig") -> "BasePlatformAdapter":
        from gateway.platforms.plugin import build_adapter

        return build_adapter(self, config)
