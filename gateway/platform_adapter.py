"""One gateway connection. The transport supplies events, never a session or an authorization verdict."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from gateway.config import PlatformConfig
    from gateway.platforms.base import BasePlatformAdapter


@dataclass(frozen=True, slots=True)
class Attachment:
    path: str
    mime_type: str
    text_inlined: bool | None = None


@dataclass(frozen=True, slots=True)
class Inbound:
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
    kind: Literal["image", "image_url", "voice", "video", "document", "animation_url"]
    source: str
    filename: str | None = None


@dataclass(frozen=True, slots=True)
class ApprovalCard:
    session_key: str
    request_id: str | None
    actions: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True, slots=True)
class ClarifyCard:
    session_key: str
    clarify_id: str
    choices: tuple[str, ...]
    multi_select: bool


@dataclass(frozen=True, slots=True)
class Outbound:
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
    name: str
    kind: Literal["dm", "group", "channel"]


Dispatch = Callable[[Inbound], Awaitable[None]]


@runtime_checkable
class ReportFailure(Protocol):
    async def __call__(self, reason: str, *, retryable: bool) -> None: ...


@runtime_checkable
class PlatformAdapter(Protocol):
    async def connect(self, dispatch: Dispatch, *, report_failure: ReportFailure, is_reconnect: bool) -> bool: ...
    async def disconnect(self) -> None: ...
    async def send(self, message: Outbound) -> Receipt: ...
    async def get_chat_info(self, chat_id: str) -> ChatInfo: ...


@dataclass(frozen=True, slots=True)
class AdapterFactory:
    """Use as ``register_platform(adapter_factory=...)``. A new transport owns each connection."""

    name: str
    create: Callable[["PlatformConfig"], PlatformAdapter]
    cards: bool = False

    def __call__(self, config: "PlatformConfig") -> "BasePlatformAdapter":
        from gateway.config import Platform
        from gateway.platforms.plugin import CardAdapter, PluginAdapter

        adapter = CardAdapter if self.cards else PluginAdapter
        return adapter(config, Platform(self.name), self.create(config))
