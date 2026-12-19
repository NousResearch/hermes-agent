"""Capabilities bound to one plugin activation. A service never selects a profile by name."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, TypedDict, get_args

MediaKind = Literal["audio", "images", "videos"]

__all__ = [
    "LlmService",
    "MediaKind",
    "ModelServices",
    "NavigationDecision",
    "OAuthError",
    "OAuthFailure",
    "OAuthResponse",
    "OAuthService",
    "OAuthState",
    "OAuthStatus",
    "PolicyService",
    "RedactionService",
    "SecretsService",
    "Services",
    "SessionService",
    "SettingsService",
    "SetupContext",
    "StateService",
]


class StateService(Protocol):
    """Read, write and delete durable JSON key/value state owned by this plugin."""

    def get(self, key: str, default: object = None) -> object: ...
    def set(self, key: str, value: object) -> None: ...
    def delete(self, key: str) -> None: ...


class SettingsService(Protocol):
    """Read and write keys relative to this plugin's settings."""

    def get(self, key: str, default: object = None) -> object: ...
    def set(self, key: str, value: object) -> None: ...

    def provider(self, family: str, name: str, key: str, default: object = None) -> object:
        """Read one public setting of a media provider registered by this plugin."""
        ...


class SecretsService(Protocol):
    """Only names in requires_env or optional_env are available."""

    def get(self, name: str) -> str | None: ...

    def location(self) -> str:
        """Display label for the active profile's environment file, for setup messages only."""
        ...


class LlmService(Protocol):
    """Complete a chat with the active profile's host-managed model.

    `task` selects an auxiliary task registered by this plugin. The host enforces
    routing policy. `purpose` labels the call for usage reporting.
    """

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str: ...


class RedactionService(Protocol):
    """Mask sensitive values before displaying or exporting text."""

    def redact(self, text: str) -> str: ...

    def redact_registered(self, text: str) -> str:
        """Mask only exact values registered for redaction in this profile."""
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

    def check_navigation(self, url: str) -> NavigationDecision:
        """Check token patterns, metadata endpoints and site rules for local browsing.

        This does not authorize server-side fetching or check redirect targets.
        """
        ...

    def download_image(self, url: str) -> str:
        """Cache a generated image using the host's redirect checks and 25 MiB limit."""
        ...

    def cache_path(self, path: str) -> str:
        """Translate an existing host cache path for the active terminal backend."""
        ...


OAuthState = Literal["signed_in", "signed_out", "sign_in_needed", "revoked"]
"""`sign_in_needed`: the plugin changed its `oauth:` entry since the user signed in."""

OAuthFailure = Literal["sign_in_required", "refused", "failed"]
"""`refused`: an undeclared client or host, or a sign-in nobody can answer. `failed`: retry later."""


class OAuthError(RuntimeError):
    """A sign-in operation Hermes could not complete. The message is safe to show the user."""

    def __init__(self, message: str, reason: OAuthFailure = "failed") -> None:
        super().__init__(message)
        self.reason: OAuthFailure = reason


@dataclass(frozen=True, slots=True)
class OAuthStatus:
    """The stored sign-in for one declared client, without any token."""

    client: str
    state: OAuthState
    expires_at: float | None = None
    """When the current access token expires (epoch seconds). Hermes refreshes it before then."""

    @property
    def signed_in(self) -> bool:
        return self.state == "signed_in"


@dataclass(frozen=True, slots=True)
class OAuthResponse:
    """The API's answer. Hermes replaces the token it attached with `[REDACTED]`."""

    status: int
    headers: Mapping[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", "replace")

    def json(self) -> object:
        return json.loads(self.body)


class OAuthService(Protocol):
    """Sign-ins for the OAuth clients this plugin declares under `oauth:` in `plugin.yaml`.

    Hermes runs the browser sign-in, stores the grant in the active profile, refreshes it under a
    lock and attaches the token to requests for the declared hosts. The plugin never receives a
    token. Each call raises `OAuthError` when it cannot complete.
    """

    def status(self, client: str) -> OAuthStatus: ...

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

    def sign_in(self, client: str, *, open_browser: bool = True, timeout: float | None = None) -> OAuthStatus:
        """Run the browser sign-in in the user's terminal. Refused where nobody can answer it."""
        ...

    def sign_out(self, client: str) -> bool:
        """Remove the stored grant from this profile. `False` when there was none."""
        ...


@dataclass(frozen=True, slots=True)
class SessionService:
    """Session identity and access to the current turn's working directory and client."""

    session_id: str
    _cwd: Callable[[], str] = field(repr=False)
    _surface: Callable[[], str] = field(repr=False)

    @property
    def cwd(self) -> str:
        """The turn's workspace, or the profile terminal directory outside a local turn."""
        return self._cwd()

    @property
    def surface(self) -> str:
        """The calling client or messaging platform, empty outside a session."""
        return self._surface()


@dataclass(frozen=True, slots=True)
class ModelServices:
    """Storage for a model package. Resolve the directory inside each provider call."""

    _directory: Callable[[], Path] = field(repr=False)

    @property
    def data_dir(self) -> Path:
        """The package's data directory under the active profile."""
        return self._directory()


@dataclass(frozen=True, slots=True)
class Services:
    """Plugin-owned storage and host operations, independent of any one conversation."""

    settings: SettingsService
    secrets: SecretsService
    llm: LlmService
    redaction: RedactionService
    policy: PolicyService
    oauth: OAuthService
    state: StateService
    _directory: Callable[[], Path] = field(repr=False)
    _home: Callable[[], Path] = field(repr=False)
    _media: Callable[[MediaKind], Path] = field(repr=False)
    _has_provider: Callable[[str, str], bool] = field(repr=False)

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

    def on_cleanup(self, callback: Callable[[], None]) -> None:
        """Release an acquired resource even if a later setup step fails."""
        self._on_unload(callback)
