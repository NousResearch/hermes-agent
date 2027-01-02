"""Capabilities bound to one plugin activation. A service never selects a profile by name."""

import importlib
import json
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike, fspath
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, get_args

from .models import ModelFacts, OwnedExternalLogins, OwnedLogins, UsageCost
from .projection import Json, thaw

if TYPE_CHECKING:
    import sqlite3

    from cron.blueprint_catalog import BlueprintSlot
    from cron.execution_identity import CronExecution
    from gateway.platform_adapter import Attachment, PlatformSettings
    from .invocation import CommandContext
    from hermes_cli.plugin_events import (
        DashboardBackend,
        DashboardServices,
        PluginInventory,
        RegisteredPlatform,
        RegisteredPlugin,
        RegisteredTool,
    )
    from hermes_cli.plugins_idle_tasks import IdleTaskRun
    from hermes_cli.plugin_media import NativeImage, SpeechAudio, SpeechSettings, Transcript
    from hermes_cli.plugin_sdk.services import ModelHost

__all__ = [
    "CURATED_MEMORY_DELIMITER",
    "BackendInfo",
    "Backends",
    "BlueprintSlot",
    "Choice",
    "ClientInfo",
    "ClientPresence",
    "Completion",
    "CronAmbiguousError",
    "CronExecution",
    "CronJob",
    "CronService",
    "CuratedMemory",
    "DashboardBackend",
    "DashboardServices",
    "EventService",
    "HostSetting",
    "HostSettings",
    "HttpError",
    "HttpFailure",
    "HttpResponse",
    "HttpService",
    "IdleTaskRun",
    "Image",
    "LlmService",
    "McpResult",
    "McpService",
    "MediaKind",
    "MediaService",
    "ModelServices",
    "NativeImage",
    "NavigationDecision",
    "OAuthError",
    "OAuthFailure",
    "OAuthResponse",
    "OAuthService",
    "OAuthState",
    "OAuthStatus",
    "PluginInventory",
    "PolicyService",
    "PostedMessage",
    "ProcessRole",
    "Profiles",
    "RedactionService",
    "RegisteredPlatform",
    "RegisteredPlugin",
    "RegisteredTool",
    "SecretsReader",
    "SecretsService",
    "Services",
    "SessionHit",
    "SessionInfo",
    "SessionMessage",
    "SessionOrigin",
    "SessionReader",
    "SessionService",
    "SessionStoreError",
    "SessionUsage",
    "SettingsService",
    "SetupContext",
    "SkillDiscovery",
    "SkillDiscoveryContext",
    "SkillInfo",
    "SkillResolution",
    "SkillRoot",
    "SpeechAudio",
    "SpeechSettings",
    "StateService",
    "TaskChoice",
    "ToolsService",
    "Transcript",
    "TranscriptView",
    "configure_sqlite",
    "is_default_soul",
]

MediaKind = Literal["audio", "images", "videos"]
"""Kinds of generated media with a profile directory."""


@dataclass(frozen=True, slots=True)
class Profiles:
    """Profile names on this machine and the profile serving this activation."""

    names: tuple[str, ...]
    active: str


ProcessRole = Literal["gateway", "tui", "cli", "worker", "serve"]
"""What the Hermes parent process is running as. `serve`: a `hermes serve` or `hermes dashboard` backend."""

CuratedMemory = Literal["user", "memory"]
"""`user`: the profile's `USER.md`. `memory`: the agent's own notes in `MEMORY.md`."""

CURATED_MEMORY_DELIMITER = "\n§\n"
"""What separates the entries in the text `Services.curated_memory` returns."""


def is_default_soul(text: str) -> bool:
    """Whether *text* is a `SOUL.md` Hermes wrote itself, current or older, that nobody edited."""
    from hermes_cli.default_soul import (
        DEFAULT_SOUL_MD, _normalize_soul, is_legacy_template_soul, is_previous_default_soul)

    return (_normalize_soul(text) == _normalize_soul(DEFAULT_SOUL_MD) or is_previous_default_soul(text)
            or is_legacy_template_soul(text))


def configure_sqlite(conn: "sqlite3.Connection", *, label: str = "plugin.db") -> str:
    """Put a plugin's own database in the journal mode Hermes uses, and return that mode.

    WAL where it is safe, else `delete`: Hermes avoids WAL on SQLite builds and filesystems that can
    corrupt it, and follows the active profile's `database.journal_mode`. A database already in WAL
    stays there. Call it right after connecting, before creating tables. `label` names the database in
    Hermes' log. Raises `sqlite3.OperationalError` when the mode cannot be set. It runs where the plugin
    runs, so the connection never leaves that process.
    """
    from sqlite_support import apply_wal_with_fallback

    return apply_wal_with_fallback(conn, db_label=label)


class ToolsService(Protocol):
    """Call another tool with the current invocation's grants and approvals."""

    def call(self, name: str, args: Mapping[str, object]) -> object:
        """Return a decoded tool result or its original plain text. Requires a running tool."""
        ...


@dataclass(frozen=True, slots=True)
class McpResult:
    """One MCP tool answer. `ok` False carries the error Hermes or the server reported.

    `structured` is the tool's `structuredContent` when it sent one. `truncated` marks a
    text answer cut at 100,000 characters; a JSON answer is never cut.
    """

    ok: bool
    result: Json = None
    error: str | None = None
    structured: Json = None
    truncated: bool = False


class McpService(Protocol):
    """Tools of the MCP servers the user granted this plugin in its `mcp_allowlist` setting."""

    def call(
        self, server: str, tool: str, args: Mapping[str, object] | None = None, *, timeout: float = 30.0
    ) -> McpResult:
        """Call *tool* on *server* through Hermes' own connection, trust checks and circuit breaker.

        Raises `PermissionError` unless `plugins.entries.<plugin>.mcp_allowlist` names *server*.
        `timeout` is clamped to 1-600 seconds.
        """
        ...


@dataclass(frozen=True, slots=True)
class SkillInfo:
    """One skill in the serving profile's skill folders. `name` is what the skill loader accepts.

    `enabled` False: the user turned it off, for every platform or for the calling one.
    """

    name: str
    description: str
    category: str | None
    enabled: bool
    path: Path
    """The skill's `SKILL.md`."""


@dataclass(frozen=True, slots=True)
class SkillRoot:
    """One native search root. Tiers 0–3 are project, profile, create directory, and external."""

    tier: int
    path: Path


@dataclass(frozen=True, slots=True)
class SkillDiscoveryContext:
    """The host's current on-disk discovery scope, independent of which skills it contains."""

    profile_home: Path
    active_dir: Path
    """The profile's own skills directory, even if it does not yet exist. Not created by discovery."""
    roots: tuple[SkillRoot, ...]
    """Native search roots in order, including roots that contain no skills."""
    cwd: Path
    """The effective working directory used for project discovery."""


@dataclass(frozen=True, slots=True)
class SkillDiscovery:
    """The discovery context and the native catalog's currently eligible on-disk selectors."""

    context: SkillDiscoveryContext
    selectors: tuple[str, ...]
    """Exact selectors to pass to `Services.resolve_skill`. No descriptions or skill contents."""


@dataclass(frozen=True, slots=True)
class SkillResolution:
    """A fresh native lookup, or a refusal. Paths are lexical, not proof of filesystem safety."""

    context: SkillDiscoveryContext
    selector: str
    directory: Path | None = None
    path: Path | None = None
    error: str | None = None
    matches: tuple[Path, ...] = ()
    load_names: tuple[str, ...] = ()
    hint: str | None = None
    revoked: bool = False
    available_skills: tuple[str, ...] = ()


def _unavailable_skill_discovery() -> SkillDiscovery:
    raise RuntimeError("Skill discovery is not available from this host.")


def _unavailable_skill_resolution(selector: str) -> SkillResolution:
    raise RuntimeError("Skill discovery is not available from this host.")


HostSetting = str | int | float | bool | None
"""A value read from `HostSettings`."""


class HostSettings(Protocol):
    """Hermes' own choices in the serving profile, read-only, from a list Hermes keeps."""

    def get(self, key: str) -> HostSetting:
        """One setting as config.yaml has it, or Hermes' default. `None` when unset or not a scalar.

        - `display.language`
        - `terminal`: `backend`, `cwd`, `home_mode`
        - `browser`: `cloud_provider`, `engine`, `headed`, `command_timeout`, `inactivity_timeout`,
          `allow_private_urls`, `auto_local_for_private_urls`, `use_real_profile`, `dialog_policy`,
          `dialog_timeout_s`, `restrict_evaluate`, `allow_unsafe_evaluate`, `snapshot_threshold`
        - `web`: `backend`, `search_backend`, `extract_backend`, `extract_char_limit`,
          `keyless_fallback`, `keyless_rescue`, `cache_enabled`, `cache_ttl_minutes`
        - `gateway`: `trust_env`, `max_inbound_media_bytes`
        - `voice`: `silence_threshold`, `voice_chat_mode`
        - `auxiliary.vision`: `provider`, `model`, `base_url` (without credentials), `timeout`,
          `temperature`

        A plugin also reads the keys named after itself: `terminal.<plugin>_*` (dashes become
        underscores) and `browser.<plugin>.*`, except names that hold a credential and keys that
        belong to another installed plugin. Any other key raises `ValueError`.
        """
        ...


class StateService(Protocol):
    """Read, write and delete durable JSON key/value state owned by this plugin."""

    def get(self, key: str, default: object = None) -> object:
        """Return the stored value, or `default` when the key is absent."""
        ...

    def set(self, key: str, value: object) -> None:
        """Store a JSON value under this key."""
        ...

    def delete(self, key: str) -> None:
        """Remove the key."""
        ...


class _UnavailableState:
    def get(self, key: str, default: object = None) -> object:
        raise RuntimeError("state service is unavailable")

    def set(self, key: str, value: object) -> None:
        raise RuntimeError("state service is unavailable")

    def delete(self, key: str) -> None:
        raise RuntimeError("state service is unavailable")


def _unavailable_state() -> StateService:
    return _UnavailableState()


class EventService(Protocol):
    """Send this plugin's own events to connected Hermes clients."""

    def emit(self, event: str, payload: Mapping[str, object] | None = None) -> bool:
        """Broadcast `plugin.<plugin id>.<event>` with a JSON object to every connected client.

        `True` means Hermes accepted the event, not that a client was connected. Raises
        `ValueError` for an event name or plugin ID that cannot form one, and `TypeError` for a
        payload that is not JSON.
        """
        ...


class _UnavailableEvents:
    def emit(self, event: str, payload: Mapping[str, object] | None = None) -> bool:
        raise RuntimeError("event service is unavailable")


def _unavailable_events() -> EventService:
    return _UnavailableEvents()


def _unavailable_directory() -> Path:
    raise RuntimeError("legacy data directory is unavailable")


def _unavailable_shared_directory() -> Path:
    raise RuntimeError("the shared data directory is unavailable")


def _unavailable_prefix() -> str:
    raise RuntimeError("the command prefix is unavailable")


def _unavailable_memory(target: CuratedMemory) -> str:
    raise RuntimeError("curated memory is unavailable")


def _json_object(payload: Mapping[str, object] | None) -> dict[str, Json]:
    """A detached JSON copy of an event payload."""
    copied = thaw({} if payload is None else payload)
    if not isinstance(copied, dict):
        raise TypeError("An event payload must be a mapping")
    return copied


class SettingsService(Protocol):
    """Read and write keys relative to this plugin's settings."""

    def get(self, key: str, default: object = None) -> object:
        """Return the setting, or `default` when it is absent."""
        ...

    def set(self, key: str, value: object) -> None:
        """Save the setting in this plugin's own section."""
        ...

    def provider(self, family: str, name: str, key: str, default: object = None) -> object:
        """Read one public setting of a media provider registered by this plugin."""
        ...

    def platform(self, name: str) -> "PlatformSettings":
        """The `platforms.<name>` settings of a platform this plugin declared, read fresh each time.

        Raises `ValueError` for any other platform, and in `@plugin.setup`, which runs before
        Hermes registers the platform.
        """
        ...


class SecretsReader(Protocol):
    """Only names in requires_env or optional_env are available."""

    def get(self, name: str) -> str | None:
        """Return the declared secret, or `None` when it is not set."""
        ...

    def location(self) -> str:
        """Display label for the active profile's environment file, for setup messages only."""
        ...


class SecretsService(SecretsReader, Protocol):
    """Declared secrets of the active profile, readable and writable."""

    def set(self, name: str, value: str) -> None:
        """Save a `requires_env` or `optional_env` value to the active profile's environment file.

        Raises `ValueError` for any other name, a name Hermes reads, one that another installed
        plugin requires (`requires_env`, or a required `config_schema` secret), and one the
        administrator pins. Plugins that all list a name as optional share it.
        """
        ...

    def delete(self, name: str) -> None:
        """Remove a declared value from that file, under the same rules. A name the file does not
        hold is ignored, so a value the shell exports stays."""
        ...


Image = tuple[str, bytes]
"""A picture for the model: `(mime type, bytes)`, such as `("image/png", data)`."""


@dataclass(frozen=True, slots=True)
class Completion:
    """One structured answer. `data` is the parsed JSON value when the answer is one, else None.

    `provider` and `model` name the route that answered. `cost` is Hermes' price for the call.
    """

    text: str
    model: str
    data: Json = None
    provider: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost: UsageCost | None = None


class LlmService(Protocol):
    """Complete a chat with the active profile's host-managed model.

    `task` selects an auxiliary task registered by this plugin. The host enforces
    routing policy. `purpose` labels the call for usage reporting. `images` are sent
    after the last user message; the model must read pictures.
    """

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence[Image] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        """Send the messages and return the reply text."""
        ...

    async def acomplete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence[Image] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        """`complete` without blocking the event loop."""
        ...

    def structured(
        self,
        instructions: str,
        inputs: Sequence[str | Image],
        *,
        schema: Mapping[str, object] | None = None,
        system: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> Completion:
        """Ask for one JSON value about *inputs* (text and pictures, at least one).

        With a JSON *schema* the answer is validated against it and a mismatch raises
        `ValueError`. An answer that is not JSON leaves `data` None.
        """
        ...

    async def astructured(
        self,
        instructions: str,
        inputs: Sequence[str | Image],
        *,
        schema: Mapping[str, object] | None = None,
        system: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> Completion:
        """`structured` without blocking the event loop."""
        ...


class RedactionService(Protocol):
    """Mask sensitive values before displaying or exporting text."""

    def redact(self, text: str) -> str:
        """Mask recognized secrets in text."""
        ...

    def redact_registered(self, text: str) -> str:
        """Mask only exact values registered for redaction in this profile."""
        ...

    def redact_value(self, value: object) -> Json:
        """Copy a JSON value with secrets masked in its strings, keys and credential-named fields.

        Keys that become equal once masked are numbered, as in `*** (2)`, so no entry is lost.

        Tuples become lists. A structure Hermes cannot verify comes back as a placeholder. Raises
        `TypeError` or `ValueError` for a value that is not JSON or is too large.
        """
        ...

    def proxy_error(self, exc: BaseException | str, *urls: str, proxy: str | None = None) -> str:
        """Text for a failed request that repeats no proxy credential.

        Pass the request's target URLs, and name a proxy your plugin chose with `proxy`. If a proxy
        that could have carried the request holds credentials, a path or a query, the answer names
        only the error type and the proxy host. Otherwise it is the error text after `redact`.

        A proxy URL with a login is also recognized among `urls`, but one without an `@` is not. A
        target with both an explicit port and an `@` in its path may be taken for such a proxy.
        """
        ...


class NavigationDecision(TypedDict):
    """A normalized navigation target or a refusal. Rule details accompany blocklist hits."""

    url: str | None
    error: str | None
    host: str | None
    rule: str | None
    source: str | None


class PolicyService(Protocol):
    """Ask the owning host about policy without reading its configuration."""

    def version(self) -> str:
        """The host release used for plugin compatibility checks."""
        ...

    def is_managed(self, key: str) -> bool:
        """Would replacing this dotted setting affect an operator pin?"""
        ...

    def check_read(self, path: str | Path) -> str | None:
        """Return the host's refusal or None. Pass an absolute path for a non-host workspace."""
        ...

    def check_write(self, path: str | Path) -> str | None:
        """Return a write denial or None. This check does not grant approval."""
        ...

    def check_fetch(self, url: str) -> str | None:
        """Return why Hermes would not fetch this URL server-side, or None.

        Applies the secret-in-URL, site blocklist and private-address checks that `Services.http`
        applies before it sends. Redirect targets need their own check.
        """
        ...

    def check_navigation(self, url: str) -> NavigationDecision:
        """Check token patterns, metadata endpoints and site rules for local browsing.

        This does not authorize server-side fetching or check redirect targets.
        """
        ...

    def cache_path(self, path: str) -> str:
        """Translate an existing host cache path for the active terminal backend."""
        ...

    def protected_paths(self, home: str | Path | None = None) -> tuple[str, ...]:
        """Credential files and directories `check_write` refuses, sorted; a directory ends in a separator.

        `home` selects the user home to list. By default it covers each home Hermes guards.
        """
        ...

    def connected_platforms(self) -> tuple[str, ...]:
        """Messaging platforms this profile's running gateway reports connected, sorted. Empty when none runs."""
        ...


class MediaService(Protocol):
    """Speech and generated media through the profile's selected routes and native policy."""

    def settings(self) -> "SpeechSettings":
        """Effective speech choices, without provider credentials."""
        ...

    def transcribe(self, path: str, *, model: str | None = None) -> "Transcript":
        """Transcribe with the profile's selected provider and the host's file and upload checks.

        `Transcript.language` is a two-letter ISO 639-1 code (`en`), or the three-letter ISO 639-3 code
        of a language without one (`yue`), whichever provider answered. Region and script are dropped:
        Brazilian Portuguese is `pt`. `Transcript.language_probability` is there only when the provider
        detected the language itself, not when the user set one.

        TinyASR, faster-whisper and ElevenLabs Scribe report both. For a short clip TinyASR chooses, and
        rates its choice, among the languages this user is known to speak. xAI, Gemini and OpenAI's
        `gpt-transcribe` report the language only; Gemini and `gpt-transcribe` leave it out when they
        heard several. Other built-in providers and command providers report neither. A transcription
        plugin can report both. A recording split for upload has a language when all its parts agree,
        and no probability.
        """
        ...

    def transcribe_local(self, path: str, *, model: str | None = None) -> "Transcript":
        """Use an installed local recognizer only. Never installs one or uploads the recording."""
        ...

    def synthesize(self, text: str, *, previous_text: str | None = None) -> "SpeechAudio":
        """Speak with the configured backend. A long reply can produce several files.

        `previous_text` is what was said just before, so the tone carries over when a plugin speaks an
        answer sentence by sentence. It is a hint and is never spoken. ElevenLabs uses it, except on its
        Eleven v3 models; every other provider ignores it.
        """
        ...

    def stream_pcm(
        self, text: str, receive: Callable[[bytes, int], bool], *, previous_text: str | None = None,
    ) -> bool:
        """Send mono signed PCM16 chunks and their sample rate to a synchronous receiver.

        Return anything but `True` from the receiver to stop after that chunk. The result is
        `False` when no audio was delivered. `previous_text` works as in `synthesize`.
        """
        ...

    def cache(self, kind: Literal["image", "video"], url: str) -> str:
        """Cache an expiring provider URL with the host's redirect checks and size limits."""
        ...

    def save_inbound(
        self, data: bytes, *, filename: str = "", mime_type: str = "",
        kind: Literal["image", "video", "audio", "document"] | None = None,
    ) -> "Attachment":
        """Store a received file in this profile's media cache for an `Inbound` message.

        Hermes classifies it by name and type as the built-in platforms do; `kind` decides only
        when those are ambiguous. Raises `ValueError` for an image Hermes cannot read.
        """
        ...

    def max_inbound_bytes(self) -> int:
        """The largest received file the user lets Hermes hold in memory. `0` means no limit.

        Check a file's announced size before downloading it.
        """
        ...

    def accepts_images(self) -> bool:
        """Whether the current model route accepts images inline in tool results."""
        ...

    async def native_image(self, source: str, question: str) -> "NativeImage":
        """Prepare an inline image for the current model without a separate vision call."""
        ...


OAuthState = Literal["signed_in", "signed_out", "sign_in_needed", "revoked"]
"""`sign_in_needed`: the plugin changed its `oauth:` entry since the user signed in."""

HttpFailure = Literal["sign_in_required", "refused", "failed"]
"""`refused`: Hermes policy forbids the URL, host or credential. `failed`: retry later."""

OAuthFailure = HttpFailure
"""`refused`: an undeclared client or host, or a sign-in nobody can answer. `failed`: retry later."""


class HttpError(RuntimeError):
    """A request Hermes did not send or could not complete. The message is safe to show the user."""

    def __init__(self, message: str, reason: HttpFailure = "failed") -> None:
        super().__init__(message)
        self.reason: HttpFailure = reason


class OAuthError(HttpError):
    """A sign-in operation Hermes could not complete. The message is safe to show the user."""


@dataclass(frozen=True, slots=True)
class OAuthStatus:
    """The stored sign-in for one declared client, without any token."""

    client: str
    state: OAuthState
    expires_at: float | None = None
    """When the current access token expires (epoch seconds). Hermes refreshes it before then."""
    scopes: tuple[str, ...] = ()
    """The scopes the user signed in for. Empty when signed out or not known."""
    refreshable: bool = False
    """Whether Hermes holds a refresh token, so the sign-in outlives `expires_at`."""
    revoked_reason: str | None = None
    """The OAuth error code that ended the sign-in, such as `invalid_grant`."""

    @property
    def signed_in(self) -> bool:
        """Whether the client has a usable sign-in."""
        return self.state == "signed_in"


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """The server's answer. Hermes replaces a credential it attached with `[REDACTED]`."""

    status: int
    headers: Mapping[str, str]
    body: bytes

    @property
    def text(self) -> str:
        """The body decoded as UTF-8. Invalid bytes are replaced."""
        return self.body.decode("utf-8", "replace")

    def json(self) -> object:
        """The body parsed as JSON."""
        return json.loads(self.body)


OAuthResponse = HttpResponse
"""The answer to an `OAuthService.request` call."""


class HttpService(Protocol):
    """Requests Hermes sends for this plugin under the active profile's network policy."""

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: object = None,
        content: bytes | None = None,
        auth: str | None = None,
        timeout: float = 30.0,
    ) -> HttpResponse:
        """Send one request and return the answer; a redirect is returned, never followed.

        Without `auth`, the URL must pass `PolicyService.check_fetch` and every address the host
        resolves at connect time must be public. `auth` names an `oauth:` client of this plugin or a
        Hermes sign-in listed under `requires_auth`; Hermes attaches that credential only for the
        client's or sign-in's own hosts. Raises `HttpError`, or `OAuthError` for an `oauth:` client.
        """
        ...


class OAuthService(Protocol):
    """Sign-ins for the OAuth clients this plugin declares under `oauth:` in `plugin.yaml`.

    Hermes runs the browser sign-in, stores the grant in the active profile, refreshes it under a
    lock and attaches the token to requests for the declared hosts. The plugin never receives a
    token. Each call raises `OAuthError` when it cannot complete.
    """

    def status(self, client: str) -> OAuthStatus:
        """Return the stored sign-in state for this client."""
        ...

    def request(
        self,
        client: str,
        method: str,
        url: str,
        *,
        json: object = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
    ) -> OAuthResponse:
        """Send to a declared host with the token attached; redirects are returned, not followed.

        A `401` answer makes Hermes refresh the grant once and send the same request again, unless
        another request already replaced the rejected token.
        """
        ...

    def sign_in(
        self, client: str, *, open_browser: bool = True, timeout: float | None = None,
        redirect_uri: str | None = None, scopes: Sequence[str] | None = None,
    ) -> OAuthStatus:
        """Run the browser sign-in in the user's terminal. Refused where nobody can answer it.

        `redirect_uri` replaces the declared one for this sign-in, for a user whose own OAuth app
        lists another. It must be `http` or `https` on `127.0.0.1` or `localhost` with a port; for
        `https` Hermes serves a temporary self-signed certificate that the browser warns about.
        `scopes` asks for fewer of the declared scopes, never for others.
        """
        ...

    def sign_out(self, client: str) -> bool:
        """Remove the stored grant from this profile. `False` when there was none."""
        ...


class SessionStoreError(RuntimeError):
    """The profile's session store could not be read or updated. The message names no path."""


TranscriptView = Literal["display", "active"]
"""`display`: the conversation's stored rows, those a compaction archived included. Rows a chat does not
show, such as internal prompts and compaction summaries, are among them. `active`: the rows the model
still gets, so a compaction's summary stands for what it replaced."""


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """One stored conversation as a listing shows it. Times are epoch seconds."""

    session_id: str
    source: str
    title: str | None
    model: str | None
    started_at: float
    last_active: float | None
    message_count: int
    tool_call_count: int = 0
    transcript_revision: int = 0
    """Counts rewrites of rows already stored. An added row leaves it alone, so a cache compares it
    together with `message_count` and `last_active`."""
    parent_session_id: str | None = None
    """The session this one continues, branched from or was delegated by."""
    ended_at: float | None = None
    preview: str | None = None
    """The start of the first user message, only from `SessionReader.list(include_preview=True)`."""


@dataclass(frozen=True, slots=True)
class SessionMessage:
    """One transcript row: its role and text, with the tool that produced a tool row."""

    role: str
    text: str
    timestamp: float
    tool_name: str | None = None
    message_id: str | None = None
    """The stored row's ID, unique within the profile. `None` only on a message a test built without one."""


@dataclass(frozen=True, slots=True)
class SessionUsage:
    """Token counts and spend recorded for one session."""

    session_id: str
    model: str | None
    api_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    reasoning_tokens: int
    cost_usd: float | None
    """The billed cost when the provider reported one, else Hermes' estimate; `None` without pricing."""


@dataclass(frozen=True, slots=True)
class SessionHit:
    """One message matching a search, with a short excerpt around the match."""

    session_id: str
    role: str
    snippet: str
    timestamp: float | None


class SessionReader(Protocol):
    """The serving profile's stored conversations.

    Listings and search skip background sources (`tool`, `oneshot`, `kanban`) unless asked for them.
    A session that is unknown or belongs to another profile reads as empty; reads never raise for it.
    Every call raises `SessionStoreError` when the store itself fails.
    """

    def get(self, session_id: str) -> SessionInfo | None:
        """One session by its exact ID, whatever its source, or `None` when it is unknown."""
        ...

    def lineage(self, session_id: str) -> tuple[str, ...]:
        """IDs of the compression chain holding this session, oldest first; empty when it is unknown.

        A session that was never compressed is its own chain. `lineage(a)[0] == lineage(b)[0]` tells
        whether two IDs are one conversation.
        """
        ...

    def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        sources: Sequence[str] | None = None,
        exclude_sources: Sequence[str] | None = None,
        include_archived: bool = False,
        include_hidden: bool = False,
        include_internal: bool = False,
        include_preview: bool = False,
    ) -> tuple[SessionInfo, ...]:
        """Sessions by last activity, newest first, skipping `offset` of them. `limit` is 1 to 100.

        `sources` keeps only those sources, such as `("cron", "webhook")`, and `exclude_sources` drops
        some. `include_internal` adds the background sources, which `sources` alone does not. A compressed
        `tool` run is listed under its first session; `lineage` names the others. Delegated
        child sessions are never listed. `include_preview` fills `SessionInfo.preview`.
        """
        ...

    def transcript(
        self, session_id: str, *, limit: int | None = None, offset: int = 0, view: TranscriptView = "display"
    ) -> tuple[SessionMessage, ...]:
        """The session's rows, oldest first. With `limit` (1 to 100), only the newest that many.

        `offset` skips that many of the newest rows first, so raising it by `limit` pages back.
        """
        ...

    def last_messages(
        self, session_ids: Sequence[str], *, roles: Sequence[str] | None = None
    ) -> Mapping[str, SessionMessage]:
        """The newest message a chat shows for each session, for up to 100 sessions in one call.

        Internal prompts, compaction summaries and replies without text are skipped, and a message sent
        during a turn reads as the user wrote it. When a session was just compressed and holds nothing
        else, its earlier segment answers. A picture sent without words has empty `text`.

        `roles` keeps only those roles, such as `("user", "assistant")`, and `None` can answer with a
        tool row. A session with no such message, or one that is unknown, has no entry.
        """
        ...

    def usage(self, session_id: str) -> SessionUsage | None:
        """Token counts and spend for one session, or `None` when it is unknown."""
        ...

    def search(self, query: str, *, limit: int = 20) -> tuple[SessionHit, ...]:
        """Full-text search over message text, best matches first. `limit` is 1 to 100."""
        ...

    def delete(self, session_id: str) -> tuple[str, ...]:
        """Delete a session with its compression lineage and delegated children; return the removed IDs.

        Hermes refuses with `PermissionError` while a turn or compression holds the session, and
        runs the usual cleanup and `hooks.session.deleted` subscribers after the delete.
        """
        ...

    def record_delivery(
        self, text: str, *, title: str | None = None, scheduled: bool = False, platform: str | None = None
    ) -> SessionInfo:
        """Save a delivered notice as a new session holding one assistant message, and return it.

        For a notification channel that keeps a transcript per delivery: send a preview, and link the
        full text by `session_id`. Skip it when the message names a session already
        (`Outbound.metadata["session_id"]`). Hermes picks the ID (`<platform>_delivery_<hex>`) and the
        source: your platform, or `cron` when `scheduled`. A title is cut to 80 characters and numbered
        when taken. `platform` is needed only by a plugin that registered several.

        The gateway serving the profile writes it, so this works from its process, `hermes send` and
        standalone cron alike. It can wait several seconds: in async code, call it from a thread.

        Raises `PermissionError` unless the plugin is bundled or a verified or official catalog install
        and registered the platform, `ValueError` for empty text or text over 1 MiB, and
        `SessionStoreError` when no gateway serves the profile, its store failed, or the save is
        unconfirmed. The message says whether the delivery was not saved, was saved but could not be
        read back, or is unconfirmed. Repeat the call only when it was not saved.
        """
        ...


@dataclass(frozen=True, slots=True)
class CronJob:
    """A scheduled job this plugin created, as the serving profile stores it now.

    `schedule` is the form Hermes displays (`every 30m`, `0 9 * * *`). `state` is `scheduled`,
    `paused`, `completed` or `error`. Times are ISO 8601 in the profile's time zone.
    """

    id: str
    name: str
    prompt: str
    schedule: str
    skills: tuple[str, ...]
    deliver: str
    state: str
    next_run_at: str | None
    last_run_at: str | None
    last_status: str | None
    timezone: str | None = None
    """The IANA zone the schedule is read in, or `None` for the profile's."""
    output_dir: str = ""
    """Where Hermes saves this job's output. It exists only after a run."""
    paused_reason: str | None = None


class CronAmbiguousError(RuntimeError):
    """This plugin has more than one job with the requested name. Nothing was created."""


class CronService(Protocol):
    """Scheduled jobs of the serving profile that this plugin created.

    Jobs run through the profile's scheduler like `hermes cron` jobs, with the same prompt checks
    and scheduler registration. Another plugin's or the user's job reads as unknown: changing one
    raises `LookupError`. A refused value raises `ValueError` before anything is saved.
    """

    def list(self) -> tuple[CronJob, ...]:
        """This plugin's jobs, paused and finished ones included, in creation order."""
        ...

    def get(self, job_id: str) -> CronJob | None:
        """One of this plugin's jobs, or `None` for any other ID."""
        ...

    def create(
        self,
        schedule: str,
        prompt: str,
        *,
        name: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
        paused: bool = False,
        paused_reason: str | None = None,
        timezone: str | None = None,
        enabled_toolsets: Sequence[str] | None = None,
    ) -> CronJob:
        """Save and schedule a job. `schedule` repeats for `30m`, `every 2h` or a cron expression and
        runs once for an ISO time. `deliver` defaults to the calling chat, else `local`; `repeat` limits
        the number of runs.

        `paused` saves the job without scheduling it until `resume`; `paused_reason` needs it.
        `timezone` is the IANA zone the schedule is read in, instead of the profile's.
        `enabled_toolsets` limits the job's agent to those toolsets, none for `()`; it cannot turn on one
        the profile disables. Enabled MCP servers are added to it unless it names one or `no_mcp`.

        Inside a scheduled run, creating requires `cron.allow_agent_scheduling` (`PermissionError`).
        A job saved but not registered with an external scheduler raises `RuntimeError`; it stays
        listed, and `update`, `pause` or `resume` retries the registration.
        """
        ...

    def ensure_named(
        self,
        name: str,
        schedule: str,
        prompt: str,
        *,
        deliver: str | None = None,
        skills: Sequence[str] = (),
        repeat: int | None = None,
        enabled_toolsets: Sequence[str] | None = None,
    ) -> CronJob:
        """This plugin's job named exactly `name`, created under the rules of `create` when it has none.

        A paused or finished job counts while Hermes keeps it, and an existing one is returned as stored:
        the other arguments do not change it. Hermes removes a finished one-time job
        `cron.completed_retention_days` (7 by default) after its run; the next call then creates and
        schedules it again, so a plugin that wants it once must record that itself. An active job is
        registered with the scheduler again. More than one match raises `CronAmbiguousError`. Threads of one Hermes process cannot create a job twice; separate
        processes that may race need their own lock.
        """
        ...

    def preview_next_run(self, schedule: str, *, timezone: str | None = None) -> str | None:
        """When a job created now with this schedule would first run (ISO 8601), without saving one.

        `None` for a time that has passed. An invalid schedule or zone raises `ValueError`.
        """
        ...

    def delivery_platforms(self, job_id: str | None = None) -> tuple[str, ...] | None:
        """Platforms that receive a job's output, lower-case; empty when it is only saved.

        Without `job_id`, answers for the scheduled run executing this call, `None` outside one. With it,
        for that saved job of the profile, whoever created it, and `None` when there is none. Only
        platform names are returned, never a chat.
        """
        ...

    @property
    def agent_scheduling_allowed(self) -> bool:
        """Whether a scheduled run may create jobs here (`cron.allow_agent_scheduling`)."""
        ...

    def update(
        self,
        job_id: str,
        *,
        name: str | None = None,
        schedule: str | None = None,
        prompt: str | None = None,
        deliver: str | None = None,
        skills: Sequence[str] | None = None,
        repeat: int | None = None,
    ) -> CronJob:
        """Change the given fields of a job; `None` leaves a field as it is."""
        ...

    def pause(self, job_id: str, *, reason: str | None = None) -> CronJob:
        """Stop future runs until `resume`. A finished job raises `ValueError`."""
        ...

    def resume(self, job_id: str) -> CronJob:
        """Schedule a paused job again. A run missed while paused follows the profile's catch-up policy."""
        ...

    def remove(self, job_id: str) -> None:
        """Delete a job and its saved output, stopping a run in progress."""
        ...


@dataclass(frozen=True, slots=True)
class Choice:
    """One answer a picker offers: `value` is what the call returns."""

    value: str
    label: str
    description: str = ""


@dataclass(frozen=True, slots=True)
class SessionOrigin:
    """The messaging chat a session runs in, with the platform's own IDs."""

    platform: str
    chat_id: str
    chat_type: str = ""
    """`dm`, `group`, `channel` or `thread`, as the platform reported it."""
    thread_id: str = ""
    user_id: str = ""
    user_name: str = ""


@dataclass(frozen=True, slots=True)
class ClientInfo:
    """A Hermes client as it announced itself. Its own label, so never grant anything on it."""

    name: str | None = None
    version: str | None = None
    kind: str | None = None


@dataclass(frozen=True, slots=True)
class ClientPresence:
    """One live client connection. Reported by the client, not verified."""

    name: str | None = None
    kind: str | None = None
    idle_seconds: float | None = None
    """Seconds since the user's last input there, or `None` when none was seen."""
    basis: str | None = None
    """What `idle_seconds` measures: `system` (the device), `page` (the Hermes window) or `input`
    (what the gateway received)."""
    can_alert: bool | None = None
    """Whether the client can get the user's attention itself, `None` when it has not said."""
    connection_id: str = ""


class _CallFacts(Protocol):
    """The running call's facts, read by whoever bound the `SessionService`."""

    def source(self) -> str: ...
    def platform(self) -> str: ...
    def fork_origin(self) -> str: ...
    def turn_origin(self) -> str | None: ...
    def turn_client(self) -> ClientInfo | None: ...
    def viewers(self) -> tuple[ClientPresence, ...]: ...
    def active_clients(self) -> tuple[ClientPresence, ...]: ...
    def webhook_delivery_platforms(self) -> tuple[str, ...] | None: ...
    def in_delegated_child(self, include_subprocesses: bool) -> bool: ...
    def kanban_task_id(self) -> str | None: ...


class _NoFacts:
    """A `SessionService` built without a host answers as outside any turn."""

    def source(self) -> str:
        return ""

    def platform(self) -> str:
        return ""

    def fork_origin(self) -> str:
        return ""

    def turn_origin(self) -> str | None:
        return None

    def turn_client(self) -> ClientInfo | None:
        return None

    def viewers(self) -> tuple[ClientPresence, ...]:
        return ()

    def active_clients(self) -> tuple[ClientPresence, ...]:
        return ()

    def webhook_delivery_platforms(self) -> tuple[str, ...] | None:
        return None

    def in_delegated_child(self, include_subprocesses: bool) -> bool:
        return False

    def kanban_task_id(self) -> str | None:
        return None


@dataclass(frozen=True, slots=True)
class PostedMessage:
    """A message this plugin posted in the session's chat. A refused post has `ok` False and an `error` code."""

    ok: bool
    message_id: str | None
    error: str | None
    _edit: Callable[[str, str], "PostedMessage"] = field(repr=False, compare=False)

    def edit(self, text: str) -> "PostedMessage":
        """Replace the text in place, or post it again where the chat cannot edit.

        Hermes edits only in the chat of the session the current call serves.
        """
        if not self.ok or self.message_id is None:
            return self
        return self._edit(self.message_id, text)


@dataclass(frozen=True, slots=True)
class BackendInfo:
    """One selectable backend of a family: Hermes' own or an enabled plugin's.

    `available` False carries the `reason` it cannot run (the user-facing fix). `route_keys` are a
    delegation backend's own route-entry keys an editor may write.
    """

    name: str
    label: str
    summary: str = ""
    available: bool = True
    reason: str = ""
    route_keys: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TaskChoice:
    """One `delegate_task` per-task field with a fixed set of values, as the model is offered it.

    `parameter` is the field to set, such as `option`. `values` are what it accepts, in the
    backend's order. `description` is the text the model reads for that field.
    """

    parameter: str
    values: tuple[str, ...]
    description: str = ""


class Backends(Protocol):
    """The backend families' selection, and the settings of the plugin's own backends.

    Each family keeps its selection and each backend's own settings in config.yaml:

    - `delegation`: `delegation.backend` and `delegation.backends.<name>`
    - `tts`: `tts.provider` and `tts.<name>`
    - `transcription`: `stt.provider` and `stt.<name>`
    - `web`: `web.backend` and `web.<name>`
    - `browser`: `browser.cloud_provider` and `browser.<name>`

    `list`, `section` and `task_choices` answer for `delegation` only; an unsupported family raises `ValueError`.
    Every write goes to the active profile's config.yaml in one locked transaction and raises
    `PermissionError` on a package-manager-managed install. Outside `delegation`, changing a value
    the administrator pins raises it too. A key Remote Config locks refuses the whole write.
    """

    def list(self, family: str) -> tuple[BackendInfo, ...]:
        """Hermes' own backends first (`default` for delegation), then every enabled plugin's,
        unavailable ones included with their reason."""
        ...

    def selected(self, family: str) -> str:
        """The family's saved choice. Unset is `default` for `delegation` and empty for the others,
        where Hermes picks one itself."""
        ...

    def select(self, family: str, name: str, *, now: "CommandContext | None" = None) -> None:
        """Save *name* as the family's choice.

        Running sessions keep what they were built with and pick it up from their next session.
        `now` (the command being run) rebuilds that conversation's tools at its next turn instead
        (one prompt-cache break; never a fork's or a subagent's). Raises `ValueError` for a backend
        that cannot run, before anything is written, and when `now` names no conversation.

        Outside `delegation`, *name* must be a provider this plugin registered (a web provider's
        keyless tier counts as able to run), and `now` raises `ValueError`, as does a name Hermes
        would not resolve to that provider (a command provider of the same name, for example).
        A call during a model's turn or tool call raises `PermissionError`, and under
        `plugins.isolation: host` so does one from a background thread or task: only the user's
        own command, CLI, dashboard or setup action may change the choice.
        """
        ...

    def section(self, family: str) -> Mapping[str, Json]:
        """Public routing defaults and only the settings of backends this plugin owns."""
        ...

    def task_choices(self, family: str = "delegation") -> tuple[TaskChoice, ...]:
        """The per-task choices a new session's `delegate_task` offers the model, for a plugin's own form.

        Read from the serving profile's current configuration, whichever plugin provides the backend, and
        never its settings. A running chat keeps the choices its tools were built with. Empty when the
        selected backend offers none (`default` never does), cannot run here or fails to answer.

        This loads no plugin. A dashboard process may not have loaded the profile's plugins yet: then
        the answer is empty, and `list` lacks the name `selected` returns. Hermes releases without
        this call lack the method: check `hasattr(services.backends, "task_choices")`.
        """
        ...

    def config(self, name: str, *, family: str = "delegation") -> Mapping[str, Json]:
        """The settings block of backend *name*, one this plugin registered, as config.yaml has it
        now; empty when unset."""
        ...

    def update_config(
        self,
        name: str,
        change: Callable[[dict[str, Json]], None],
        *,
        family: str = "delegation",
        select: bool = False,
    ) -> None:
        """Read-modify-write that block: *change* edits a copy in place and the result is saved in
        one transaction. When config.yaml changes in between, *change* runs again on the new
        block. A backend this plugin did not register raises `ValueError`.

        `select=True` also makes *name* the family's choice in that transaction, under the rules
        of `select`."""
        ...


@dataclass(frozen=True, slots=True)
class SessionService:
    """The session a call serves: its identity, workspace and chat.

    Every chat operation reaches only this session, as Hermes bound it for the current call.
    """

    session_id: str
    _cwd: Callable[[], str] = field(repr=False)
    _surface: Callable[[], str] = field(repr=False)
    _cron: Callable[[], "CronExecution | None"] = field(repr=False)
    _identity: Callable[[], tuple[str, SessionOrigin | None]] = field(repr=False)
    _post: Callable[[str], PostedMessage] = field(repr=False)
    _ask: Callable[[str, Sequence[Choice]], str | None] = field(repr=False)
    _inject: Callable[[str], bool] = field(repr=False)
    _facts: _CallFacts = field(default_factory=_NoFacts, repr=False, compare=False)

    @property
    def key(self) -> str:
        """The gateway's route key for this conversation, empty outside a gateway session."""
        return self._identity()[0]

    @property
    def origin(self) -> SessionOrigin | None:
        """The messaging chat, or `None` for a local client, cron, or a call outside a session."""
        return self._identity()[1]

    @property
    def chat_type(self) -> str:
        """The origin's chat type, empty without a messaging chat."""
        origin = self.origin
        return origin.chat_type if origin is not None else ""

    def post(self, text: str) -> PostedMessage:
        """Show *text* in this session's chat now, outside the reply. Refusals come back as a result."""
        return self._post(text)

    def ask(self, question: str, choices: Sequence[Choice]) -> str | None:
        """Ask the person to pick one choice and return its value.

        Returns `None` when they cancel or nothing here can ask: only a synchronous slash
        command can ask, on a surface with a picker.
        """
        return self._ask(question, tuple(choices))

    def inject(self, text: str) -> bool:
        """Queue *text* as the next user message of this session. `True` when a host accepted it.

        A messaging chat requires `allow_gateway_injection: true` in this plugin's entry.
        """
        return self._inject(text)

    @property
    def cwd(self) -> str:
        """The turn's workspace, or the profile terminal directory outside a local turn."""
        return self._cwd()

    @property
    def surface(self) -> str:
        """The calling client or messaging platform, empty outside a session."""
        return self._surface()

    @property
    def cron(self) -> "CronExecution | None":
        """The scheduled job run executing this call in this profile, else `None`.

        Delegated child agents read `None`: they are not the scheduled run.
        """
        return self._cron()

    @property
    def source(self) -> str:
        """The label a local session was created with: `cli`, `tui`, `gui`, `acp`, `tool`, `oneshot` or
        one Hermes gives a session it starts. Empty for a messaging chat, cron, or outside a session."""
        return self._facts.source()

    @property
    def platform(self) -> str:
        """The platform the session is bound to: `local` for a gateway session opened in a Hermes client,
        else the messaging platform. Empty outside a session. `surface` names the client instead."""
        return self._facts.platform()

    @property
    def fork_origin(self) -> str:
        """`background_review`, `side_question` or `plugin_fork:<plugin id>` in an agent Hermes forked
        from the conversation, else empty."""
        return self._facts.fork_origin()

    @property
    def turn_origin(self) -> str | None:
        """What inside Hermes started this turn: `process_notification`, `delegation_result` or
        `kanban_wake`. `None` for every other turn; later releases may add values."""
        return self._facts.turn_origin()

    @property
    def turn_client(self) -> ClientInfo | None:
        """The client that sent this turn, or `None` when it announced nothing or none did."""
        return self._facts.turn_client()

    @property
    def viewers(self) -> tuple[ClientPresence, ...]:
        """Clients showing this session now, one per connection. Empty in a delegated child."""
        return self._facts.viewers()

    @property
    def active_clients(self) -> tuple[ClientPresence, ...]:
        """Every client connected to this gateway now, whichever session or profile it shows.

        Tells whether the user is active anywhere. Each entry has only `kind`, `idle_seconds`, `basis`
        and `can_alert`: `name` and `connection_id` stay empty. Empty in a delegated child and outside a
        gateway.

        Raises `PermissionError` unless the plugin is bundled with Hermes or installed from the Hermes
        plugin catalog at tier verified or official.
        """
        return self._facts.active_clients()

    @property
    def webhook_delivery_platforms(self) -> tuple[str, ...] | None:
        """Where a webhook turn already delivers its reply, empty when it is only logged. `None` for a
        turn no webhook started."""
        return self._facts.webhook_delivery_platforms()

    def in_delegated_child(self, *, include_subprocesses: bool = False) -> bool:
        """Whether this call runs for a `delegate_task` child agent, or with `include_subprocesses` in a
        process such a child started."""
        return self._facts.in_delegated_child(include_subprocesses)

    @property
    def kanban_task_id(self) -> str | None:
        """The Kanban task this worker owns, or `None` outside one and in its delegated children."""
        return self._facts.kanban_task_id()


@dataclass(frozen=True, slots=True)
class ModelServices:
    """Read storage, declared secrets and host facts inside provider methods, not discovery."""

    _directory: Callable[[], Path] = field(repr=False)
    secrets: SecretsReader = field(repr=False)
    version: str
    _host: "ModelHost" = field(repr=False)

    @property
    def data_dir(self) -> Path:
        """The package's data directory under the active profile."""
        return self._directory()

    @property
    def login_dir(self) -> Path:
        """The serving profile's folder for this package's CLI sign-ins, `<profile>/cli-logins/<package>`.

        Not created. Hermes' own Sign in adds pooled accounts in folders inside it.
        """
        return self._host.login_dir()

    @property
    def inherited_login_dir(self) -> Path | None:
        """This package's `login_dir` in the default profile, while the serving profile inherits its logins.

        `None` in the default profile and with `auth.inherit_default_logins: false`. Refreshing an inherited
        login may need files kept there. Not created. Raises `PermissionError` unless the package is bundled or
        an official or verified catalog install at the reviewed pin.
        """
        return self._host.inherited_login_dir()

    @property
    def cli_prefix(self) -> str:
        """How a command for the serving profile starts, for instructions a user copies.

        `hermes` for the default profile, `hermes -p <name>` for a named one. Also `hermes -p default` while
        another profile is the user's active one, since a bare `hermes` would open that profile.
        """
        return self._host.cli_prefix()

    def owner_setting(self, key: str) -> tuple[object, ...]:
        """This package's setting *key* as the install owner set it, for guards a served profile must not lift.

        One value from each owner config that sets it: the profile this Hermes process started for, then
        the install's default profile. The serving profile's own config never counts. Raises
        `PermissionError` when an owner config cannot be read, so a guard can refuse.
        """
        return self._host.owner_setting(key)

    def plugin_setting(self, key: str, default: object = None) -> object:
        """This plugin's own setting *key* in the serving profile's config, or *default* when it is not set.

        Read-only and read fresh on every call, from `plugins.entries.<id>.settings`. Dots select nested
        values. A package shipped inside another plugin (`provides_model_providers`) reads that plugin's
        settings. YAML dates and times arrive as ISO 8601 strings. For a guard a served profile must not
        lift, use `owner_setting`.
        """
        found = self._host.plugin_setting(key)
        return found[0] if found else default

    @property
    def serves_other_profile(self) -> bool:
        """Whether this call serves a profile other than the one this Hermes process started for.

        Also `True` where Hermes cannot tell: in a gateway's separate cron worker when that gateway
        serves several profiles, and in a call with no profile bound there.
        """
        return self._host.serves_other_profile()

    def owner_secret(self, name: str) -> str | None:
        """A declared variable as the profile this Hermes process started for holds it, to share its login.

        `None` when that profile has no value, in a gateway's separate cron worker, and while an owner
        config turns on the package's `owner_secret_opt_out` setting or cannot be read. *name* needs
        `requires_env` or `optional_env`. Raises `ValueError` when either declaration is missing and
        `PermissionError` unless the package is bundled or an official or verified catalog install.
        """
        return self._host.owner_secret(name)

    def is_owner_path(self, name: str, path: str | PathLike[str]) -> bool | None:
        """Whether the absolute *path* is the location `owner_secret(name)` holds, without revealing it.

        Answers while the owner's opt-out is on, so a package can refuse a served profile pointed at the
        owner's login folder. Links are followed. `None` means unknown: in a gateway's separate cron worker, or
        when the owner's value is a relative path. Needs the same declaration and install as `owner_secret`.
        """
        return self._host.is_owner_path(name, fspath(path))

    def process_env(self, keep: Sequence[str] = ()) -> dict[str, str]:
        """A new environment for a process this package starts, with Hermes' secrets removed.

        Built by Hermes for the serving profile. Hermes passes basic runtime variables such as PATH, HOME,
        USER and TZ, and the standard proxy and CA bundle variables. A proxy URL may contain a user name
        and password, so do not log this mapping.

        Each name in *keep* carries that profile's own value and needs `requires_env` or `optional_env`.
        Names Hermes never passes to a child raise `ValueError`.
        """
        return self._host.process_env(tuple(keep))

    def env_present(self, names: Sequence[str]) -> frozenset[str]:
        """Which of *names* are set to a non-empty value for the serving profile. Returns no values.

        Counts variables Hermes removes from a child, such as another provider's base URL, so a package
        can refuse a conflicting setup. So a name can be reported as set although `process_env(keep)` does
        not pass it to a served profile's child. Each name needs `requires_env` or `optional_env`; any other
        raises `ValueError`.
        """
        return self._host.env_present(tuple(names))

    def logins(self, provider: str, *, subject_extra_keys: Sequence[str] = ()) -> OwnedLogins:
        """The pooled logins of *provider*, an OAuth or external-process provider this package published.

        Any enabled plugin may use it, however it was installed. Any provider of someone else raises
        `PermissionError`, and so does a name that another loaded plugin, Hermes or an endpoint in
        `config.yaml` also uses. Logins another package saved through this handle are not listed, and Hermes
        never picks one while this package publishes the provider. An inherited login saved any other way is
        listed only for a package that is bundled or an official or verified catalog install at the reviewed pin.

        `subject_extra_keys` names the fields where logins this plugin saved without `add` keep their account
        ID, as in `OAuthPKCEConfig`. `add` then finds and replaces those too. Naming a token field raises
        `ValueError`.
        """
        keys = tuple(subject_extra_keys)
        self._host.logins(provider, "open", {"subject_extra_keys": keys})
        return OwnedLogins(provider, self._host, keys)

    def external_logins(self, provider: str) -> OwnedExternalLogins:
        """`logins` for an `ExternalProcess` provider, which can also read the stored references.

        Raises `ValueError` for an OAuth provider: Hermes never hands out its tokens this way.
        """
        self._host.logins(provider, "open_external", {})
        return OwnedExternalLogins(provider, self._host)


@dataclass(frozen=True, slots=True)
class Services:
    """Plugin-owned storage and host operations, independent of any one conversation."""

    settings: SettingsService
    secrets: SecretsService
    llm: LlmService
    redaction: RedactionService
    policy: PolicyService
    oauth: OAuthService
    sessions: SessionReader
    backends: Backends
    http: HttpService
    models: ModelFacts
    _media_service: Callable[[], MediaService] = field(repr=False)
    _directory: Callable[[], Path] = field(repr=False)
    _home: Callable[[], Path] = field(repr=False)
    _media: Callable[[MediaKind], Path] = field(repr=False)
    _has_provider: Callable[[str, str], bool] = field(repr=False)
    _inventory: Callable[[], "PluginInventory"] = field(repr=False)

    tools: ToolsService
    cron: CronService
    _profiles: Callable[[], Profiles] = field(repr=False)
    _process_role: Callable[[], ProcessRole] = field(repr=False)
    mcp: McpService
    host_settings: HostSettings
    _skills: Callable[[], tuple[SkillInfo, ...]] = field(repr=False)
    events: EventService = field(default_factory=_unavailable_events)
    _legacy_directory: Callable[[], Path] = field(default=_unavailable_directory, repr=False)
    _curated_memory: Callable[[CuratedMemory], str] = field(default=_unavailable_memory, repr=False)
    _cli_prefix: Callable[[], str] = field(default=_unavailable_prefix, repr=False)
    _shared_directory: Callable[[], Path] = field(default=_unavailable_shared_directory, repr=False)
    _skill_discovery: Callable[[], SkillDiscovery] = field(default=_unavailable_skill_discovery, repr=False)
    _resolve_skill: Callable[[str], SkillResolution] = field(default=_unavailable_skill_resolution, repr=False)
    state: StateService = field(default_factory=_unavailable_state, kw_only=True)

    @property
    def media(self) -> MediaService:
        """Speech, cached media and inline images for the serving profile."""
        return self._media_service()

    @property
    def profile(self) -> str:
        """Name of the serving profile, never a profile selector."""
        return self.profiles.active

    @property
    def profiles(self) -> Profiles:
        """Profile names on this machine and the one being served."""
        return self._profiles()

    @property
    def process_role(self) -> ProcessRole:
        """Role of the Hermes parent, including when this plugin runs in a child."""
        return self._process_role()

    @property
    def cli_prefix(self) -> str:
        """How a command for the serving profile starts, for instructions a user copies.

        `hermes` for the default profile, `hermes -p <name>` for a named one. Also `hermes -p default` while
        another profile is the user's active one, since a bare `hermes` would open that profile.
        """
        return self._cli_prefix()

    def skills(self) -> tuple[SkillInfo, ...]:
        """Every loadable skill in the serving profile's skill folders, disabled ones included."""
        return self._skills()

    def skill_discovery(self) -> SkillDiscovery:
        """List native roots and eligible on-disk selectors for this profile and working directory.

        Raises `PermissionError` in scopes that cannot use host skills. Returns no descriptions or
        skill contents. Does not include registered plugin skills or change the behavior of
        `skills()`, which also lists disabled skills.
        """
        return self._skill_discovery()

    def resolve_skill(self, selector: str) -> SkillResolution:
        """Resolve an exact native on-disk selector against the current discovery scope.

        Use one of `skill_discovery().selectors`, not a filename or a caller-selected root.
        A refusal provides no resolved directory or file. Raises `PermissionError` in scopes that
        cannot use host skills. This does not read skill content on the caller's behalf.
        """
        if not isinstance(selector, str):
            raise TypeError("Skill selector must be a string.")
        return self._resolve_skill(selector)

    def inventory(self) -> "PluginInventory":
        """Plugins, tools and platforms registered in this profile now. Listing a tool does not grant a call."""
        return self._inventory()

    def has_provider(self, family: str, name: str) -> bool:
        """Check a plugin provider slot in this profile, not credentials or readiness.

        Use the family from `register_<family>_provider`, such as `tts` or
        `transcription`. Unknown families raise `ValueError`.
        """
        return self._has_provider(family, name)

    @property
    def data_dir(self) -> Path:
        """The plugin's existing profile-local data path. Create it before writing."""
        return self._directory()

    @property
    def legacy_data_dir(self) -> Path:
        """Where `ctx.state.data_dir` kept this plugin's files, for moving them to `data_dir`. Not created."""
        return self._legacy_directory()

    @property
    def shared_data_dir(self) -> Path:
        """One folder for this plugin across every profile of the install. Not created.

        Only for data that is the same in all profiles, such as one install-wide key. Processes of several
        profiles can write here at once, so lock or replace files atomically. Raises `PermissionError`
        unless the plugin is bundled with Hermes or installed from its catalog at tier verified or official.
        """
        return self._shared_directory()

    def curated_memory(self, target: CuratedMemory) -> str:
        """Text of the serving profile's curated memory file, read-only. Empty when missing or unreadable."""
        if target not in get_args(CuratedMemory):
            raise ValueError(f"Unknown curated memory: {target}")
        return self._curated_memory(target)

    @property
    def profile_home(self) -> Path:
        """Resolve the serving profile for existing plugin files outside data_dir."""
        return self._home()

    def media_dir(self, kind: MediaKind) -> Path:
        """The profile's directory for generated files of this kind, created if needed.

        Put `MEDIA:<path>` on its own line in a reply to deliver a file from it.
        """
        if kind not in get_args(MediaKind):
            raise ValueError(f"Unknown media kind: {kind}")
        return self._media(kind)


@dataclass(frozen=True, slots=True)
class SetupContext:
    """Profile services available before this plugin receives calls."""

    plugin_id: str
    services: Services
    _on_unload: Callable[[Callable[[], None]], object] = field(repr=False)

    _spawn: Callable[[Coroutine[object, object, object], str | None], None] = field(repr=False)

    def spawn(self, coro: Coroutine[object, object, object], name: str | None = None) -> None:
        """Run a coroutine until it completes or this activation unloads. Cleanup cancels pending tasks."""
        self._spawn(coro, name)

    def on_cleanup(self, callback: Callable[[], None]) -> None:
        """Release an acquired resource even if a later setup step fails."""
        self._on_unload(callback)


def _exports() -> dict[str, str]:
    return {
        "BlueprintSlot": "cron.blueprint_catalog",
        "CronExecution": "cron.execution_identity",
        "DashboardBackend": "hermes_cli.plugin_events",
        "DashboardServices": "hermes_cli.plugin_events",
        "IdleTaskRun": "hermes_cli.plugins_idle_tasks",
        "NativeImage": "hermes_cli.plugin_media",
        "PluginInventory": "hermes_cli.plugin_events",
        "RegisteredPlatform": "hermes_cli.plugin_events",
        "RegisteredPlugin": "hermes_cli.plugin_events",
        "RegisteredTool": "hermes_cli.plugin_events",
        "SpeechAudio": "hermes_cli.plugin_media",
        "SpeechSettings": "hermes_cli.plugin_media",
        "Transcript": "hermes_cli.plugin_media",
    }


def __getattr__(name: str) -> object:
    module = _exports().get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
