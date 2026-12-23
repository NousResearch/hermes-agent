"""One gateway connection. The transport supplies events, never a session or an authorization verdict."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from gateway.config import PlatformConfig
    from gateway.platforms.base import BasePlatformAdapter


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
    chat_type: Literal["dm", "group", "channel"] = "dm"
    chat_name: str | None = None
    user_name: str | None = None
    is_bot: bool = False
    reply_to: str | None = None
    media: tuple[Attachment, ...] = ()
    kind: Literal["text", "command", "photo", "video", "voice", "audio", "document", "sticker", "location"] = "text"


@dataclass(frozen=True, slots=True)
class Media:
    """A file or URL to send. `source` is a path unless `kind` ends in `_url`."""

    kind: Literal["image", "image_url", "voice", "video", "document", "animation_url"]
    source: str
    filename: str | None = None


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


@dataclass(frozen=True, slots=True)
class Receipt:
    """Success means the entire message was delivered, including attachments or buttons."""

    success: bool
    message_id: str | None = None
    error: str | None = None
    retry_after: float | None = None


@dataclass(frozen=True, slots=True)
class ChatInfo:
    """A chat's display name and kind."""

    name: str
    kind: Literal["dm", "group", "channel"]


Dispatch = Callable[[Inbound], Awaitable[None]]
"""Passes one inbound message to the gateway. Raises `RuntimeError` after its connection closes."""


class ReportFailure(Protocol):
    """Tells the gateway that the listener stopped."""

    async def __call__(self, reason: str, *, retryable: bool) -> None:
        """Report why the listener stopped. `retryable` lets the gateway reconnect."""
        ...


@runtime_checkable
class PlatformAdapter(Protocol):
    """The transport a messaging platform plugin implements."""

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
class AdapterFactory:
    """Use as ``register_platform(adapter_factory=...)``. A new transport owns each connection."""

    name: str
    create: Callable[["PlatformConfig"], PlatformAdapter]
    cards: bool = False
    access_policy: bool = False
    streaming_voice: bool = False

    def __call__(self, config: "PlatformConfig") -> "BasePlatformAdapter":
        from gateway.config import Platform
        from gateway.platforms.plugin import adapter_class

        adapter = adapter_class(self.cards, self.access_policy, self.streaming_voice)
        return adapter(config, Platform(self.name), self.create(config))
