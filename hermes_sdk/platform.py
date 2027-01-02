"""Gateway transports, buttons and API routes. Plugin clients stay beside the callbacks."""

import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass as record
from dataclasses import field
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
        DeleteTransport,
        Dispatch,
        EditTransport,
        HomeChat,
        Inbound,
        IntakeAllowed,
        Media,
        Outbound,
        PlatformAdapter,
        PlatformSettings,
        ProcessingTransport,
        Receipt,
        ReportFailure,
        ReportStatus,
        ResumeTransport,
        RouteRequest,
        RouteResponse,
        ToolsetTransport,
        TypingTransport,
        VoiceTransport,
        WebhookRequest,
        WebhookTransport,
    )
    from gateway.platforms.plugin import CardAdapter, PluginAdapter

_GATEWAY_ADAPTER_EXPORTS = frozenset({
    "ApprovalCard",
    "Attachment",
    "Authorized",
    "ButtonPress",
    "ChatInfo",
    "ClarifyCard",
    "DeleteTransport",
    "Dispatch",
    "EditTransport",
    "HomeChat",
    "Inbound",
    "IntakeAllowed",
    "Media",
    "Outbound",
    "PlatformAdapter",
    "PlatformSettings",
    "ProcessingTransport",
    "Receipt",
    "ReportFailure",
    "ReportStatus",
    "ResumeTransport",
    "RouteRequest",
    "RouteResponse",
    "ToolsetTransport",
    "TypingTransport",
    "VoiceTransport",
    "WebhookRequest",
    "WebhookTransport",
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
    "DeleteTransport",
    "Dispatch",
    "EditTransport",
    "HomeChat",
    "HttpMethod",
    "Inbound",
    "IntakeAllowed",
    "Media",
    "Outbound",
    "Platform",
    "PlatformAdapter",
    "PlatformDashboard",
    "PlatformSettings",
    "PlatformTraits",
    "PluginAdapter",
    "ProcessingTransport",
    "Receipt",
    "ReportFailure",
    "ReportStatus",
    "ResumeTransport",
    "RouteHandler",
    "RouteRequest",
    "RouteResponse",
    "SendPolicy",
    "ToolsetTransport",
    "TypingTransport",
    "VoiceTransport",
    "WebhookRequest",
    "WebhookSpec",
    "WebhookTransport",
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
    text_direct: bool = False
    """Messages without files. Needs `media`, which covers the rest. These carry no `Outbound.metadata`."""

    def __post_init__(self) -> None:
        if self.max_length < 0:
            raise ValueError("max_length cannot be negative")
        if self.captionable and not (self.media or self.all_sends):
            raise ValueError("captionable needs media or all_sends")
        if self.while_disabled and not self.all_sends:
            raise ValueError("while_disabled needs all_sends")
        if self.text_direct and not (self.media or self.all_sends):
            raise ValueError("text_direct needs media or all_sends")


_WEBHOOK_PATH = re.compile(r"/|(?:/[A-Za-z0-9._~-]+)+/?")
_MAX_WEBHOOK_BODY = 16 * 1024 * 1024


def webhook_path(text: str) -> str:
    """`text` as the path of a webhook. A pattern such as `/{name}` would also match other paths."""
    path = text if text.startswith("/") else f"/{text}"
    if not _WEBHOOK_PATH.fullmatch(path) or {".", ".."} & set(path.split("/")):
        raise ValueError("A webhook path starts with / and uses plain segments")
    return path


@record(frozen=True, slots=True, kw_only=True)
class WebhookSpec:
    """An HTTP endpoint that Hermes opens for the transport, which must implement `WebhookTransport`.

    Hermes accepts POST requests on one path and passes them on unchecked: the transport verifies each one.
    The host and path come from the platform's `extra` settings under `host_key` and `path_key`, the port
    from `PlatformTraits.listen_port`. `Platform.seed` can fill all three from the environment. An unset or
    empty setting uses its default.

    When one gateway serves several profiles, only the default profile opens the port. The others receive
    their webhooks at `/p/<profile><path>` on the default profile's API server or webhook listener, and
    `connect` fails when another platform of that profile already uses the path. Paths that listener serves
    itself, such as `/v1/...` and `/webhooks/...`, stay with it.

    Only plugins bundled with Hermes and official or verified catalog plugins installed at the reviewed
    version may declare one. Any other plugin that does fails to load.
    """

    host_key: str
    path_key: str
    default_path: str
    default_host: str = "127.0.0.1"
    max_body_bytes: int = 1024 * 1024
    """Hermes answers 413 to a larger body. At most 16 MiB. For a profile served through the default profile's
    API server, that server first refuses a request that declares more than 10,000,000 bytes."""

    def __post_init__(self) -> None:
        if not self.host_key.strip() or not self.path_key.strip() or not self.default_host.strip():
            raise ValueError("Expected the names of the host and path settings and a default host")
        if webhook_path(self.default_path) != self.default_path:
            raise ValueError("default_path must start with /")
        if not 0 < self.max_body_bytes <= _MAX_WEBHOOK_BODY:
            raise ValueError(f"max_body_bytes must be between 1 and {_MAX_WEBHOOK_BODY}")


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
    """Whether voice notes must be Ogg/Opus. Hermes converts others before `send` or `standalone_send` gets
    them. Without ffmpeg the original file arrives."""
    listen_port: tuple[str, int] | None = None
    """The setting that holds the port the platform listens on, and its default. The transport opens that
    port itself, unless `webhook` is set. When one gateway serves several profiles, only the default profile
    may run a transport that opens its own port. `Platform.binds_port` narrows this to the settings that
    open the port."""
    webhook: WebhookSpec | None = None
    """Lets Hermes open the port and pass requests to the transport, for every profile. Needs `listen_port`."""
    supports_code_blocks: bool = False
    """Whether chats show fenced code blocks as code."""
    serial_receive_loop: bool = False
    """Whether the transport reads its next message only after `dispatch` returns."""
    serves_profile_prefix: bool = False
    """Whether the transport answers other profiles under `/p/<profile>/` on the default profile's listener.
    `hermes gateway migrate` then accepts it. Not needed with `webhook`, which always does. A transport
    that opens its own port is still refused for another profile."""

    def __post_init__(self) -> None:
        if self.max_message_length < 0:
            raise ValueError("max_message_length cannot be negative")
        if not self.command_prefix.strip():
            raise ValueError("Expected a command prefix")
        if self.webhook is not None and self.listen_port is None:
            raise ValueError("webhook needs listen_port")


_ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]*")


def _check_env_names(source: str, names: Iterable[str]) -> None:
    if bad := [name for name in names if not _ENV_NAME.fullmatch(name)]:
        raise ValueError(f"{source} must name environment variables, not {', '.join(map(repr, bad))}")


@record(frozen=True, slots=True, kw_only=True)
class PlatformDashboard:
    """The platform's card on the dashboard's Channels page."""

    label: str = ""
    """The card's title when it differs from `Platform.label`."""
    description: str = ""
    docs_url: str = ""
    """A setup guide to link."""
    env_vars: tuple[str, ...] = ()
    """Variables to show first, in this order. Hermes adds the others it finds."""

    def __post_init__(self) -> None:
        _check_env_names("env_vars", self.env_vars)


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
    "target_ref_syntax",
    "config_connected",
    "binds_port",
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
    `<NAME>_ALLOW_ALL_USERS`, or the gateway refuses to start. `access_policy_case_insensitive`
    ignores case when it looks up an ID in those lists, and `access_policy_wildcard` lets the entry
    `*` match every ID.
    `streaming_voice` plays spoken replies while they are generated; `create` must then
    return a `VoiceTransport`. `limits_chats` lets the transport name each chat's toolsets;
    `create` must then return a `ToolsetTransport`, and the platform gives a chat whose answer
    cannot be reached no tools rather than the platform's own.

    `standalone_send` delivers one message without a connected transport, for example from a
    scheduled job in another process; `send_policy` widens when it is used. `parse_target` turns
    a target the user typed into a chat ID and thread ID, or returns `None`. It has the last word on
    a target. `target_ref_syntax` does the same as a hint: after `None`, Hermes still tries common ID
    formats, and scheduled jobs pass the target on as written.

    `credential` returns the account the transport signs in with. Hermes keeps only a hash of it
    and refuses to connect a second profile to the same account.

    `required_env` names the variables the platform needs, all declared in `plugin.yaml`. Setup asks for
    them, and Hermes keeps secret ones from the commands an agent runs. Hermes does not copy the
    manifest's `requires_env`, which may also list keys for the plugin's tools.
    `env_enable_credentials` names those that turn the platform on. `env_value_rules` maps a variable to
    a check and the message the dashboard shows when the check refuses a value. `shared_env_prefixes`
    lists prefixes of variables that the plugin's tools also use, so cloning a profile keeps them unless
    the platform is on. `install_hint` tells the user how to install what `available` misses, and
    `dashboard` fills the platform's dashboard card.

    `config_connected` decides from the settings alone whether the gateway counts the platform as
    connected, even with a saved token. `binds_port` says whether these settings open a port, when only
    some do. Hermes fills only `extra` in the `PlatformSettings` it passes to `binds_port`.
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
    access_policy_case_insensitive: bool = False
    access_policy_wildcard: bool = False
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
    target_ref_syntax: Callable[[str], tuple[str, str | None] | None] | None = None
    config_connected: (
        Callable[[Services], bool] | Callable[[Services, "PlatformSettings"], bool] | None
    ) = None
    binds_port: Callable[["PlatformSettings"], bool] | None = None
    required_env: tuple[str, ...] = ()
    env_enable_credentials: tuple[str, ...] = ()
    env_value_rules: Mapping[str, tuple[Callable[[str], bool], str]] = field(
        default_factory=dict, hash=False
    )
    shared_env_prefixes: tuple[str, ...] = ()
    install_hint: str = ""
    dashboard: PlatformDashboard | None = None
    setup: Callable[[CliContext], None] | None = None
    traits: PlatformTraits = PlatformTraits()

    def __post_init__(self) -> None:
        if (
            not self.name
            or self.name != self.name.strip().lower()
            or not self.label.strip()
        ):
            raise ValueError("Expected a lowercase platform name and a display label")
        for name in _ENV_FIELDS:
            if (value := getattr(self, name)) and not _ENV_NAME.fullmatch(value):
                raise ValueError(f"{name} must name an environment variable")
        for name in ("required_env", "env_enable_credentials", "env_value_rules"):
            _check_env_names(name, getattr(self, name))
        if not all(prefix.strip() for prefix in self.shared_env_prefixes):
            raise ValueError("shared_env_prefixes cannot contain an empty prefix")
        if (self.dm_policy_env or self.group_policy_env) and not self.access_policy:
            raise ValueError("dm_policy_env and group_policy_env need access_policy")
        if (
            self.access_policy_case_insensitive or self.access_policy_wildcard
        ) and not self.access_policy:
            raise ValueError(
                "access_policy_case_insensitive and access_policy_wildcard need access_policy"
            )
        if self.send_policy is not None:
            if self.standalone_send is None:
                raise ValueError("send_policy needs standalone_send")
            if self.send_policy.while_disabled and self.configured is None:
                raise ValueError("while_disabled needs configured")

    def _owns(self, callback: Callable[..., object]) -> bool:
        return any(callback is getattr(self, name) for name in _CALLBACK_FIELDS) or any(
            callback is check for check, _message in self.env_value_rules.values()
        )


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
