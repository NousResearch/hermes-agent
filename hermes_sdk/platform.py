"""Gateway transports, buttons and API routes. Plugin clients stay beside the callbacks."""

import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass as record
from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass, rebuild_dataclass

from .commands import CliContext
from .services import Services

if TYPE_CHECKING:
    from gateway.platform_adapter import (
        ApprovalCard,
        Attachment,
        Authorized,
        ButtonPress,
        ChatInfo,
        ClarifyCard,
        Dispatch,
        EditTransport,
        HomeChat,
        Inbound,
        Media,
        Outbound,
        PlatformAdapter,
        PlatformSettings,
        ProcessingTransport,
        Receipt,
        ReportFailure,
        ReportStatus,
        RouteRequest,
        RouteResponse,
        ToolsetTransport,
        TypingTransport,
        VoiceTransport,
    )
    from gateway.platforms.plugin import CardAdapter, PluginAdapter

_GATEWAY_ADAPTER_EXPORTS = frozenset({
    "ApprovalCard",
    "Attachment",
    "Authorized",
    "ButtonPress",
    "ChatInfo",
    "ClarifyCard",
    "Dispatch",
    "EditTransport",
    "HomeChat",
    "Inbound",
    "Media",
    "Outbound",
    "PlatformAdapter",
    "PlatformSettings",
    "ProcessingTransport",
    "Receipt",
    "ReportFailure",
    "ReportStatus",
    "RouteRequest",
    "RouteResponse",
    "ToolsetTransport",
    "TypingTransport",
    "VoiceTransport",
})
_PLUGIN_ADAPTER_EXPORTS = frozenset({"PluginAdapter", "CardAdapter"})


def __getattr__(name: str) -> object:
    if name in _GATEWAY_ADAPTER_EXPORTS:
        from gateway import platform_adapter

        value = getattr(platform_adapter, name)
        globals()[name] = value
        return value
    if name in _PLUGIN_ADAPTER_EXPORTS:
        from gateway.platforms import plugin

        value = getattr(plugin, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})


__all__ = [
    "ApprovalCard",
    "Attachment",
    "Authorized",
    "ButtonHandler",
    "ButtonPress",
    "CardAdapter",
    "ChatInfo",
    "ClarifyCard",
    "Dispatch",
    "EditTransport",
    "HomeChat",
    "HttpMethod",
    "Inbound",
    "Media",
    "Outbound",
    "Platform",
    "PlatformAdapter",
    "PlatformSettings",
    "PlatformTraits",
    "PluginAdapter",
    "ProcessingTransport",
    "Receipt",
    "ReportFailure",
    "ReportStatus",
    "RouteHandler",
    "RouteRequest",
    "RouteResponse",
    "SendPolicy",
    "ToolsetTransport",
    "TypingTransport",
    "VoiceTransport",
    "button_data",
    "is_silent",
    "strip_silence_marker",
]


def is_silent(text: str, *, autonomous: bool = False) -> bool:
    """Whether a reply says only that the agent has nothing to send, such as `NO_REPLY`.

    `autonomous` also accepts a marker with a short note, as scheduled jobs and webhooks write it.
    """
    from gateway import response_filters

    if autonomous:
        return response_filters.is_autonomous_silence_response(text)
    return response_filters.is_intentional_silence_response(text)


def strip_silence_marker(text: str) -> str:
    """Drop a silence marker on the last line of a real reply. A bare marker stays as it is."""
    from gateway.response_filters import strip_trailing_silence_marker

    return str(strip_trailing_silence_marker(text))


@record(frozen=True, slots=True, kw_only=True)
class SendPolicy:
    """When Hermes sends through `Platform.standalone_send` although the gateway is running.

    Without a policy it does so only when no gateway in the process has the platform connected.
    """

    media: bool = False
    """Messages with files."""
    captionable: bool = False
    """Send one file with short text as a single captioned message. Needs `media` or `all_sends`."""
    all_sends: bool = False
    """Every message."""
    while_disabled: bool = False
    """Also while the user has the platform turned off. Needs `all_sends` and `Platform.configured`."""
    max_length: int = 0
    """Longest text `standalone_send` takes. Hermes splits longer text. `0` uses `PlatformTraits`."""

    def __post_init__(self) -> None:
        if self.max_length < 0:
            raise ValueError("max_length cannot be negative")
        if self.captionable and not (self.media or self.all_sends):
            raise ValueError("captionable needs media or all_sends")
        if self.while_disabled and not self.all_sends:
            raise ValueError("while_disabled needs all_sends")


@record(frozen=True, slots=True, kw_only=True)
class PlatformTraits:
    """Facts about the platform that change how Hermes formats and paces messages."""

    max_message_length: int = 0
    """Longest message in characters. `0` keeps Hermes' defaults."""
    splits_long_messages: bool = False
    """Whether `send` splits long text itself."""
    supports_message_editing: bool = True
    """`False` stops Hermes from streaming a reply by editing one message."""
    display_tier: Literal["", "high", "medium", "low", "minimal"] = ""
    """How much progress detail chats show by default."""
    platform_hint: str = ""
    """Formatting advice for the model, added to the system prompt."""
    emoji: str = ""
    command_prefix: str = "/"
    """What a user types before a command when the client keeps `/` for itself."""
    pii_safe: bool = False
    """Whether session descriptions hide phone numbers and similar IDs."""
    thread_reply_anchor: bool = False
    """Whether a thread reply must name the message it answers."""
    opus_voice: bool = False
    """Whether voice notes must be Ogg/Opus."""
    listen_port: tuple[str, int] | None = None
    """The setting that holds the port the transport opens, and its default. When one gateway serves
    several profiles, only the default profile may run such a platform."""

    def __post_init__(self) -> None:
        if self.max_message_length < 0:
            raise ValueError("max_message_length cannot be negative")
        if not self.command_prefix.strip():
            raise ValueError("Expected a command prefix")


_ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]*")
_ENV_FIELDS = (
    "home_channel_env",
    "allowed_users_env",
    "allow_all_env",
    "allow_bots_env",
    "group_allowed_chats_env",
    "dm_policy_env",
    "group_policy_env",
)
_CALLBACK_FIELDS = (
    "available",
    "create",
    "configured",
    "seed",
    "credential",
    "standalone_send",
    "parse_target",
    "setup",
)


@dataclass(
    frozen=True,
    slots=True,
    kw_only=True,
    config=ConfigDict(strict=True, extra="forbid"),
)
class Platform:
    """Declare a gateway transport for one profile.

    `available` checks dependencies with zero arguments or the plugin's services.
    `create` builds a new `PlatformAdapter` for each gateway adapter. Hermes passes it
    `dispatch` and `report_failure` on every connect; both stop working once that
    connection ends. Set `cards` when `send` renders approval and clarification buttons.

    `available`, `create`, `configured`, `credential` and `standalone_send` also receive the
    platform's `PlatformSettings` when they declare one more required parameter or annotate it
    as `PlatformSettings`.

    `configured` says whether the user has set the platform up. `seed` returns `extra` settings
    read from the environment; they win over `config.yaml`. `home_channel_env` names the
    variable with the chat for proactive messages; `<NAME>_NAME` and `<NAME>_THREAD_ID` add to it.
    `setup` runs in `hermes gateway setup` in place of the standard questions.

    `allowed_users_env`, `allow_all_env`, `allow_bots_env` and `group_allowed_chats_env` name the
    variables of the gateway's own allowlists, which refuse everyone when empty.
    `allowlist_suppresses_pairing` gives unknown senders no pairing code once an allowlist is set.

    `access_policy` drops inbound messages that the platform's `dm_policy`, `group_policy`,
    `allow_from` and `group_allow_from` settings refuse, before the gateway's own
    allowlists run. A setting the user left out comes from `dm_policy_env`, `group_policy_env`,
    `allowed_users_env` or `group_allowed_chats_env`. A missing policy means `pairing`. An `open`
    policy needs `GATEWAY_ALLOW_ALL_USERS` or `allow_all_env`, which defaults to
    `<NAME>_ALLOW_ALL_USERS`, or the gateway refuses to start.
    `streaming_voice` plays spoken replies while they are generated; `create` must then
    return a `VoiceTransport`. `limits_chats` lets the transport name each chat's toolsets;
    `create` must then return a `ToolsetTransport`, and the platform gives a chat whose answer
    cannot be reached no tools rather than the platform's own.

    `standalone_send` delivers one message without a connected transport, for example from a
    scheduled job in another process; `send_policy` widens when it is used. `parse_target` turns
    a target the user typed into a chat ID and thread ID, or returns `None`.

    `credential` returns the account the transport signs in with. Hermes keeps only a hash of it
    and refuses to connect a second profile to the same account.
    """

    name: str
    label: str
    available: (
        Callable[[], bool]
        | Callable[[Services], bool]
        | Callable[[Services, "PlatformSettings"], bool]
    )
    create: (
        Callable[[Services], "PlatformAdapter"]
        | Callable[[Services, "PlatformSettings"], "PlatformAdapter"]
    )
    cards: bool = False
    access_policy: bool = False
    streaming_voice: bool = False
    limits_chats: bool = False
    configured: (
        Callable[[], bool]
        | Callable[[Services], bool]
        | Callable[[Services, "PlatformSettings"], bool]
        | None
    ) = None
    seed: Callable[[Services], Mapping[str, object]] | None = None
    home_channel_env: str = ""
    allowed_users_env: str = ""
    allow_all_env: str = ""
    allow_bots_env: str = ""
    group_allowed_chats_env: str = ""
    dm_policy_env: str = ""
    group_policy_env: str = ""
    allowlist_suppresses_pairing: bool = False
    credential: (
        Callable[[Services], str | None]
        | Callable[[Services, "PlatformSettings"], str | None]
        | None
    ) = None
    standalone_send: (
        Callable[[Services, "Outbound"], "Receipt | Awaitable[Receipt]"]
        | Callable[
            [Services, "Outbound", "PlatformSettings"], "Receipt | Awaitable[Receipt]"
        ]
        | None
    ) = None
    send_policy: SendPolicy | None = None
    parse_target: Callable[[str], tuple[str, str | None] | None] | None = None
    setup: Callable[[CliContext], None] | None = None
    traits: PlatformTraits = PlatformTraits()

    def __post_init__(self) -> None:
        if (
            not self.name
            or self.name != self.name.strip().lower()
            or not self.label.strip()
        ):
            raise ValueError("Expected a lowercase platform name and a display label")
        for field in _ENV_FIELDS:
            if (value := getattr(self, field)) and not _ENV_NAME.fullmatch(value):
                raise ValueError(f"{field} must name an environment variable")
        if (self.dm_policy_env or self.group_policy_env) and not self.access_policy:
            raise ValueError("dm_policy_env and group_policy_env need access_policy")
        if self.send_policy is not None:
            if self.standalone_send is None:
                raise ValueError("send_policy needs standalone_send")
            if self.send_policy.while_disabled and self.configured is None:
                raise ValueError("while_disabled needs configured")

    def _owns(self, callback: Callable[..., object]) -> bool:
        return any(callback is getattr(self, field) for field in _CALLBACK_FIELDS)


rebuild_dataclass(
    Platform,
    _types_namespace={
        name: object for name in ("PlatformAdapter", "PlatformSettings", "Outbound", "Receipt")
    },
)

ButtonHandler = Callable[[Services, "ButtonPress"], str | None | Awaitable[str | None]]
"""Handles an authorized button tap. Returned text answers the tap."""
RouteHandler = Callable[[Services, "RouteRequest"], "RouteResponse | Awaitable[RouteResponse]"]
"""Handles an authorized API route request, synchronously or not."""
HttpMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]
"""HTTP methods a plugin route can serve."""

_PREFIX = re.compile(r"[a-z][a-z0-9-]{3,15}")
_PATH = re.compile(r"(?:/[A-Za-z0-9._~-]+|/\{[a-z_][a-z0-9_]*\})+")
_TELEGRAM_DATA_BYTES = 64


def _checked_prefix(prefix: str) -> str:
    if not _PREFIX.fullmatch(prefix):
        raise ValueError(
            "A button prefix is 4-16 lowercase letters, digits or hyphens, starting with a letter"
        )
    return prefix


def button_data(prefix: str, payload: str) -> str:
    """The callback data of a Telegram inline button that `plugin.button(prefix)` receives.

    Raises `ValueError` when the data exceeds Telegram's 64-byte limit.
    """
    data = f"{_checked_prefix(prefix)}:{payload}"
    if len(data.encode()) > _TELEGRAM_DATA_BYTES:
        raise ValueError(f"Button data exceeds {_TELEGRAM_DATA_BYTES} bytes")
    return data


@record(frozen=True, slots=True)
class Button:
    prefix: str
    callback: ButtonHandler

    def __post_init__(self) -> None:
        _checked_prefix(self.prefix)


@record(frozen=True, slots=True)
class HttpRoute:
    method: HttpMethod
    path: str
    callback: RouteHandler

    def __post_init__(self) -> None:
        if self.method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
            raise ValueError(f"Unsupported HTTP method: {self.method}")
        if not _PATH.fullmatch(self.path) or {".", ".."} & set(self.path.split("/")):
            raise ValueError(
                "A route path starts with / and uses plain segments or {name} parameters"
            )
