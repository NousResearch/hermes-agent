"""Offline in-memory test harness for unit-testing a single ``hermes_sdk`` plugin.

Runs ``Plugin`` setup, tool validation, hook projection/lowering, and commands
without importing ``hermes_cli``, touching the user's home directory, or making
network calls. This harness tests a single plugin's contract in isolation: it
does not simulate cross-plugin hook reducer ordering, async delivery queues,
``plugin_host`` subprocess RPC, or manifest admission checks.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Never, Self, get_args
from urllib.parse import urlsplit

from .commands import CliCommand, CliContext, CliUI, CliValue, SlashCommand
from .hooks import Hook, lower
from .invocation import CommandContext, HookContext, ToolCall
from .models import ModelFacts
from .plugin import Plugin
from .projection import Json, thaw
from .services import (
    Backends, ClientInfo, ClientPresence, Completion, CronService, CuratedMemory, HostSettings, HttpService, Image,
    McpService, MediaKind, MediaService, PostedMessage, ProcessRole, Profiles,
    SessionOrigin, SessionReader, SkillInfo, ToolsService,
    NavigationDecision,
    OAuthError,
    OAuthResponse,
    OAuthStatus,
    Services,
    SessionService,
    SetupContext,
    _json_object,
)
from .tools import Tool, ToolError

if TYPE_CHECKING:
    from .platform import PlatformSettings
    from .services import PluginInventory

__all__ = [
    "FakeEvents",
    "FakeLlm",
    "FakeOAuth",
    "FakePolicy",
    "FakeRedaction",
    "FakeSecrets",
    "FakeServices",
    "FakeSession",
    "FakeSettings",
    "FakeState",
    "TestHost",
]


def _noop() -> None:
    return None


class _Guarded:
    """Mixin forwarding lifecycle disposal checks for in-memory fake services."""

    def __init__(self) -> None:
        self._check: Callable[[], None] = _noop

    def _bind_guard(self, check: Callable[[], None]) -> None:
        self._check = check


class _GuardedProxy:
    """Reject attribute reads and calls on a retained fake service handle after disposal."""

    def __init__(self, target: object, check: Callable[[], None]) -> None:
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_check", check)

    def __getattr__(self, name: str) -> object:
        check: Callable[[], None] = object.__getattribute__(self, "_check")
        check()
        attr = getattr(object.__getattribute__(self, "_target"), name)
        if not callable(attr):
            return attr

        def wrapped(*args: object, **kwargs: object) -> object:
            check()
            return attr(*args, **kwargs)

        return wrapped


def _segments(key: str) -> list[str]:
    if not isinstance(key, str):
        raise ValueError("Expected a plugin-relative config key string")
    parts = key.split(".")
    if parts[0].lower() in {"model", "plugins", "security", "settings"} or not all(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", part) for part in parts
    ):
        raise ValueError(f"Expected a plugin-relative config key: {key!r}")
    return parts


class FakeSettings(_Guarded):
    """In-memory ``SettingsService`` supporting dotted keys and provider settings."""

    def __init__(
        self,
        initial: Mapping[str, object] | None = None,
        *,
        provider_settings: Mapping[tuple[str, str, str], object] | None = None,
        platforms: Mapping[str, PlatformSettings] | None = None,
    ) -> None:
        super().__init__()
        self._values: dict[str, object] = {}
        for key, value in (initial or {}).items():
            self.set(key, value)
        self._providers: dict[tuple[str, str, str], object] = deepcopy(
            dict(provider_settings or {})
        )
        self._platforms = dict(platforms or {})

    def platform(self, name: str) -> PlatformSettings:
        """Return the settings you supplied. Raises `ValueError` for a platform you did not supply."""
        self._check()
        if name not in self._platforms:
            raise ValueError(f"This plugin has not registered a platform named {name!r}")
        return self._platforms[name]

    def get(self, key: str, default: object = None) -> object:
        """Return a copy of the stored value, or `default`."""
        self._check()
        node: object = self._values
        for part in _segments(key):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return deepcopy(node)

    def set(self, key: str, value: object) -> None:
        """Store a copy of the value under a dotted key."""
        self._check()
        parts = _segments(key)
        node = self._values
        for part in parts[:-1]:
            existing = node.get(part)
            if not isinstance(existing, dict):
                existing = {}
                node[part] = existing
            node = existing
        node[parts[-1]] = deepcopy(value)

    def provider(
        self, family: str, name: str, key: str, default: object = None
    ) -> object:
        """Return a configured provider setting, or `default`. Raises `ValueError` for a provider you did not supply."""
        self._check()
        if family not in ("image_gen", "video_gen", "tts", "transcription") or key not in ("api", "key_env", "model"):
            raise ValueError("Expected a public media setting: api, key_env or model")
        if not any((f, n) == (family, name) for f, n, _ in self._providers):
            raise ValueError("This plugin does not own the provider")
        value = self._providers.get((family, name, key))
        return value if isinstance(value, str) else default


_BLOCKED_SECRET_ENV_VARS = frozenset({
    "HERMES_HOME", "HERMES_PROFILE", "PATH", "HOME", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP",
    "LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "NODE_EXTRA_CA_CERTS", "NODE_TLS_REJECT_UNAUTHORIZED", "HERMES_ENABLE_PROJECT_PLUGINS",
})


class FakeSecrets(_Guarded):
    """In-memory ``SecretsService`` with optional declared-name enforcement."""

    def __init__(
        self,
        values: Mapping[str, str] | None = None,
        *,
        location: str = "<test-secrets>",
        declared: AbstractSet[str] | None = None,
    ) -> None:
        super().__init__()
        self._values: dict[str, str] = dict(values or {})
        self._location = location
        self._declared = None if declared is None else frozenset(declared)

    def get(self, name: str) -> str | None:
        """Return the value. Raises `ValueError` for a name missing from `declared`, when supplied."""
        self._check()
        if self._declared is not None and name not in self._declared:
            raise ValueError(f"Secret not declared: {name}")
        return self._values.get(name)

    def set(self, name: str, value: str) -> None:
        """Store a value. Raises `ValueError` for reserved or undeclared names."""
        self._check()
        if not isinstance(value, str):
            raise TypeError("A secret value must be a string")
        self._require_writable(name)
        self._values[name] = value

    def delete(self, name: str) -> None:
        """Remove a value if present. Raises `ValueError` for reserved or undeclared names."""
        self._check()
        self._require_writable(name)
        self._values.pop(name, None)

    def _require_writable(self, name: str) -> None:
        if not isinstance(name, str) or name.strip().upper() in _BLOCKED_SECRET_ENV_VARS:
            raise ValueError(f"{name!r} is a reserved Hermes/runtime environment variable")
        self.get(name)

    def location(self) -> str:
        """Return the configured label."""
        self._check()
        return self._location


class FakeState(_Guarded):
    """In-memory ``StateService`` storing JSON values."""

    def __init__(self, initial: Mapping[str, object] | None = None) -> None:
        super().__init__()
        self._values: dict[str, object] = {}
        for key, value in (initial or {}).items():
            self.set(key, value)

    @staticmethod
    def _key(key: str) -> str:
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", key) or ".." in key:
            raise ValueError("Invalid plugin state key")
        return key

    def get(self, key: str, default: object = None) -> object:
        """Return a copy of the stored value, or `default`."""
        self._check()
        self._key(key)
        return thaw(self._values[key]) if key in self._values else default

    def set(self, key: str, value: object) -> None:
        """Store a copy of a JSON value."""
        self._check()
        self._values[self._key(key)] = thaw(value)

    def delete(self, key: str) -> None:
        """Remove the key if present."""
        self._check()
        self._values.pop(self._key(key), None)


class _FakeFacts:
    """Answers `SessionService` with what the test set on its `FakeSession`."""

    def __init__(self, session: FakeSession) -> None:
        self._session = session

    def _read(self) -> FakeSession:
        self._session._check()
        return self._session

    def source(self) -> str:
        return self._read().source

    def platform(self) -> str:
        return self._read().platform

    def fork_origin(self) -> str:
        return self._read().fork_origin

    def turn_origin(self) -> str | None:
        return self._read().turn_origin

    def turn_client(self) -> ClientInfo | None:
        return self._read().turn_client

    def viewers(self) -> tuple[ClientPresence, ...]:
        return tuple(self._read().viewers)

    def active_clients(self) -> tuple[ClientPresence, ...]:
        return tuple(self._read().active_clients)

    def webhook_delivery_platforms(self) -> tuple[str, ...] | None:
        platforms = self._read().webhook_delivery_platforms
        return None if platforms is None else tuple(platforms)

    def in_delegated_child(self, include_subprocesses: bool) -> bool:
        del include_subprocesses
        return self._read().delegated_child

    def kanban_task_id(self) -> str | None:
        return self._read().kanban_task_id


class FakeSession(_Guarded):
    """A local conversation with a transcript of posts, edits and injected turns."""

    def __init__(
        self,
        session_id: str = "",
        *,
        cwd: str | Path = "",
        surface: str = "test",
        key: str = "",
        origin: SessionOrigin | None = None,
        source: str = "",
        platform: str = "",
        fork_origin: str = "",
        turn_origin: str | None = None,
        turn_client: ClientInfo | None = None,
        viewers: Sequence[ClientPresence] = (),
        webhook_delivery_platforms: Sequence[str] | None = None,
        delegated_child: bool = False,
        kanban_task_id: str | None = None,
        active_clients: Sequence[ClientPresence] = (),
    ) -> None:
        super().__init__()
        self.session_id = session_id
        self.cwd = str(cwd)
        self.surface = surface
        self.key = key
        self.origin = origin
        self.source = source
        self.platform = platform or (origin.platform if origin is not None else "")
        self.fork_origin = fork_origin
        self.turn_origin = turn_origin
        self.turn_client = turn_client
        self.viewers = viewers
        self.webhook_delivery_platforms = webhook_delivery_platforms
        self.delegated_child = delegated_child
        self.kanban_task_id = kanban_task_id
        self.active_clients = active_clients
        self.posts: dict[str, str] = {}
        """Posted messages by ID, with edits applied."""
        self.injected: list[str] = []
        """Text of every injected turn, oldest first."""

    def _edit(self, message_id: str, text: str) -> PostedMessage:
        self._check()
        self.posts[message_id] = text
        return PostedMessage(True, message_id, None, self._edit)

    def _post(self, text: str) -> PostedMessage:
        return self._edit(str(len(self.posts) + 1), text)

    def _inject(self, text: str) -> bool:
        self._check()
        self.injected.append(text)
        return True

    def _cwd(self) -> str:
        self._check()
        return self.cwd

    def _surface(self) -> str:
        self._check()
        return self.surface

    def _cron(self) -> None:
        self._check()

    def _identity(self) -> tuple[str, SessionOrigin | None]:
        self._check()
        return (self.key, self.origin)

    def _ask(self, *_: object) -> None:
        self._check()

    def to_session_service(self) -> SessionService:
        """Return a `SessionService` that records into this fake."""
        self._check()
        return SessionService(self.session_id, self._cwd, self._surface, self._cron,
                              self._identity, self._post, self._ask, self._inject, _FakeFacts(self))


class FakeEvents(_Guarded):
    """In-memory ``EventService`` recording every broadcast."""

    def __init__(self) -> None:
        super().__init__()
        self.emitted: list[tuple[str, dict[str, Json]]] = []
        """Event names, without the plugin prefix, and payloads, oldest first."""

    def emit(self, event: str, payload: Mapping[str, object] | None = None) -> bool:
        """Record a copy of the event. Raises `ValueError` for an event name Hermes refuses."""
        self._check()
        if not isinstance(event, str) or len(event) > 128 or not re.fullmatch(r"[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*", event):
            raise ValueError(f"invalid plugin event {event!r}")
        self.emitted.append((event, _json_object(payload)))
        return True


# The host's rules for naming a proxy, repeated here because this module runs without Hermes installed.
_PROXY_HOST = re.compile(r"[\w.-]+|[0-9a-f:.]+(%[\w.-]+)?")
_BARE_PROXY = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*)://(\[[^\]]*\]|[^:/@?#\[\]]*)(?::([0-9]{1,5}))?/*")


def _proxy_origin(proxy: str) -> str | None:
    """`scheme://host[:port]` of *proxy*, or None when no part of it can be told from a credential."""
    try:
        parsed = urlsplit(proxy)
        host, port = parsed.hostname or "", parsed.port
    except ValueError:
        return None
    # An `@` outside the authority means a password with an unencoded `/`, `?` or `#` ended it early.
    if (parsed.scheme in ("", "file") or proxy.count("@") != parsed.netloc.count("@")
            or not _PROXY_HOST.fullmatch(host)):
        return None
    host = f"[{host}]" if ":" in host else host
    return f"{parsed.scheme}://{host}" + ("" if port is None else f":{port}")


def _hidden_proxy(proxy: str) -> str | None:
    """How to name a *proxy* that holds more than its origin; None when it is only an origin, or empty."""
    full = proxy if "://" in proxy else f"http://{proxy}"
    if bare := _BARE_PROXY.fullmatch(full):
        origin = f"{bare[1].lower()}://{bare[2].lower()}" + (f":{int(bare[3])}" if bare[3] else "")
        if _proxy_origin(full) == origin:
            return None
    return (_proxy_origin(proxy) or "<unparseable URL redacted>") if proxy else None


class FakeRedaction(_Guarded):
    """In-memory ``RedactionService`` masking configured literal values."""

    def __init__(
        self,
        *,
        secrets: Sequence[str] = (),
        registered: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self._secrets = tuple(item for item in secrets if item)
        self._registered = tuple(item for item in registered if item)

    def redact(self, text: str) -> str:
        """Replace every configured value with `[REDACTED]`."""
        self._check()
        output = text
        for token in (*self._secrets, *self._registered):
            output = output.replace(token, "[REDACTED]")
        return output

    def redact_registered(self, text: str) -> str:
        """Replace only the `registered` values with `[REDACTED]`."""
        self._check()
        output = text
        for token in self._registered:
            output = output.replace(token, "[REDACTED]")
        return output

    def redact_value(self, value: object) -> Json:
        """`redact` applied to every string and key. Key names are not judged."""
        def sweep(node: Json) -> Json:
            if isinstance(node, str):
                return self.redact(node)
            if isinstance(node, dict):
                masked = {key: self.redact(key) for key in node}
                taken = {key for key, safe in masked.items() if safe == key}  # an unchanged key keeps its name
                output: dict[str, Json] = {}
                for key, item in node.items():
                    name, count = masked[key], 1
                    while name != key and name in taken:
                        count += 1
                        name = f"{masked[key]} ({count})"
                    taken.add(name)
                    output[name] = sweep(item)
                return output
            return [sweep(item) for item in node] if isinstance(node, list) else node

        self._check()
        return sweep(thaw(value))

    def proxy_error(self, exc: BaseException | str, *urls: str, proxy: str | None = None) -> str:
        """`redact` applied to the error text, or the host's own answer for a `proxy` with a secret.

        No proxy environment is read and `urls` are not searched for a proxy.
        """
        del urls
        self._check()
        if proxy is not None:
            shown = _hidden_proxy(str(proxy))
            if shown is not None:
                return f"{'ProxyError' if isinstance(exc, str) else type(exc).__name__} via {shown}"
        return self.redact(str(exc) or type(exc).__name__)


class FakePolicy(_Guarded):
    """In-memory ``PolicyService`` with configurable denials and blocked hosts."""

    def __init__(
        self,
        *,
        version: str = "0.0.0-test",
        managed: set[str] | frozenset[str] = frozenset(),
        denied_reads: set[str] | frozenset[str] = frozenset(),
        denied_writes: set[str] | frozenset[str] = frozenset(),
        blocked_hosts: set[str] | frozenset[str] = frozenset(),
        connected_platforms: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self._version = version
        self._managed = frozenset(managed)
        self._denied_reads = frozenset(denied_reads)
        self._denied_writes = frozenset(denied_writes)
        self._blocked_hosts = frozenset(blocked_hosts)
        self._connected = tuple(sorted(connected_platforms))

    def version(self) -> str:
        """Return the configured version."""
        self._check()
        return self._version

    def is_managed(self, key: str) -> bool:
        """Whether the key overlaps a configured `managed` key."""
        self._check()
        return any(
            key == pin or key.startswith(pin + ".") or pin.startswith(key + ".")
            for pin in self._managed
        )

    def check_read(self, path: str | Path) -> str | None:
        """Return a refusal for a path in `denied_reads`, else `None`."""
        self._check()
        target = str(path)
        return f"Read denied: {target}" if target in self._denied_reads else None

    def check_write(self, path: str | Path) -> str | None:
        """Return a refusal for a path in `denied_writes`, else `None`."""
        self._check()
        target = str(path)
        return f"Write denied: {target}" if target in self._denied_writes else None

    def check_navigation(self, url: str) -> NavigationDecision:
        """Refuse a URL whose host is in `blocked_hosts`."""
        self._check()
        host = urlsplit(url).hostname
        if host and host in self._blocked_hosts:
            return {
                "url": None,
                "error": f"Blocked host: {host}",
                "host": host,
                "rule": host,
                "source": "test",
            }
        return {"url": url, "error": None, "host": host, "rule": None, "source": None}

    def check_fetch(self, url: str) -> str | None:
        """Return a refusal for a blocked host or an invalid URL, else `None`."""
        try:
            return self.check_navigation(url)["error"]
        except ValueError:
            return "Blocked: invalid URL"

    def cache_path(self, path: str) -> str:
        """Return the path unchanged."""
        self._check()
        return path

    def protected_paths(self, home: str | Path | None = None) -> tuple[str, ...]:
        """The configured `denied_writes`, sorted, whatever the home."""
        del home
        self._check()
        return tuple(sorted(self._denied_writes))

    def connected_platforms(self) -> tuple[str, ...]:
        """The configured platforms, sorted."""
        self._check()
        return self._connected


class FakeLlm(_Guarded):
    """In-memory ``LlmService`` recording calls and returning stubbed replies."""

    def __init__(
        self,
        responder: Callable[..., str] | None = None,
        *,
        structured: Callable[..., Completion] | None = None,
        default_reply: str = "",
        answer: Callable[..., Completion] | None = None,
    ) -> None:
        super().__init__()
        self._responder = responder
        self._structured = structured
        self._default_reply = default_reply
        self._answer = answer
        self.calls: list[dict[str, object]] = []
        """Every model call, oldest first."""

    @staticmethod
    def _supplied(**options: object) -> dict[str, object]:
        """Record only the options a call set, so a responder need not accept the rest."""
        return {key: value for key, value in options.items() if value is not None and value != ()}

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
        """Record the call and return the stubbed reply."""
        self._check()
        record = deepcopy({"messages": list(messages), **self._supplied(
            images=images, max_tokens=max_tokens, task=task, purpose=purpose,
            temperature=temperature, timeout=timeout,
        )})
        self.calls.append(record)
        return self._default_reply if self._responder is None else self._responder(**record)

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
        """Async form of `complete`."""
        return self.complete(
            messages, images=images, max_tokens=max_tokens, task=task, purpose=purpose,
            temperature=temperature, timeout=timeout,
        )

    def answer(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence[Image] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> Completion:
        """Record the call and return the stubbed completion, or the stubbed text with empty metadata."""
        self._check()
        text_call = {"messages": list(messages), **self._supplied(
            images=images, max_tokens=max_tokens, task=task, purpose=purpose,
            temperature=temperature, timeout=timeout,
        )}
        record = deepcopy({**text_call, **self._supplied(provider=provider, model=model)})
        self.calls.append(record)
        if self._answer is not None:
            return replace(deepcopy(self._answer(**record)), data=None)
        text = self._default_reply if self._responder is None else self._responder(**deepcopy(text_call))
        return Completion(text, "")

    async def aanswer(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        images: Sequence[Image] = (),
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> Completion:
        """Async form of `answer`."""
        return self.answer(
            messages, images=images, max_tokens=max_tokens, task=task, purpose=purpose,
            temperature=temperature, timeout=timeout, provider=provider, model=model,
        )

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
        """Record the call and return the stubbed completion. Raises `RuntimeError` without one."""
        self._check()
        record = deepcopy({"instructions": instructions, "inputs": list(inputs), **self._supplied(
            schema=schema, system=system, max_tokens=max_tokens, task=task, purpose=purpose,
            temperature=temperature, timeout=timeout,
        )})
        self.calls.append(record)
        if self._structured is None:
            raise RuntimeError("Supply a structured completion responder")
        return deepcopy(self._structured(**record))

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
        """Async form of `structured`."""
        return self.structured(
            instructions, inputs, schema=schema, system=system, max_tokens=max_tokens, task=task, purpose=purpose,
            temperature=temperature, timeout=timeout,
        )


class FakeOAuth(_Guarded):
    """In-memory ``OAuthService`` storing statuses without issuing real tokens."""

    def __init__(
        self,
        statuses: Mapping[str, OAuthStatus] | None = None,
        *,
        responder: Callable[..., OAuthResponse] | None = None,
    ) -> None:
        super().__init__()
        self._statuses: dict[str, OAuthStatus] = dict(statuses or {})
        self._responder = responder
        self.requests: list[dict[str, object]] = []
        """Every OAuth request, oldest first."""

    def status(self, client: str) -> OAuthStatus:
        """Return the configured status for this client."""
        self._check()
        return self._statuses.get(
            client, OAuthStatus(client=client, state="signed_out")
        )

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
        """Record the request and return the stubbed response. Raises `OAuthError` without one."""
        self._check()
        record: dict[str, object] = {
            "client": client,
            "method": method,
            "url": url,
            "json": deepcopy(json),
            "content": content,
            "headers": None if headers is None else dict(headers),
            "timeout": timeout,
        }
        self.requests.append(record)
        if self._responder is None:
            raise OAuthError(
                f"No fake OAuth responder configured for {client}", reason="refused"
            )
        return self._responder(**record)

    def sign_in(
        self,
        client: str,
        *,
        open_browser: bool = True,
        timeout: float | None = None,
        redirect_uri: str | None = None,
        scopes: Sequence[str] | None = None,
    ) -> OAuthStatus:
        """Mark the client signed in, with any requested scopes, without opening a browser."""
        self._check()
        del open_browser, timeout, redirect_uri
        granted = OAuthStatus(client=client, state="signed_in", scopes=tuple(scopes or ()))
        self._statuses[client] = granted
        return granted

    def sign_out(self, client: str) -> bool:
        """Mark the client signed out. `False` when it already was."""
        self._check()
        current = self._statuses.get(client)
        if current is None or current.state == "signed_out":
            return False
        self._statuses[client] = OAuthStatus(client=client, state="signed_out")
        return True


def _offline(*args: object, **kwargs: object) -> Never:
    raise RuntimeError("Supply a test implementation of this service to FakeServices")


class _Offline:
    """No network, scheduler, provider or tool access unless a test supplies that port."""

    request = call = _offline
    list = transcript = usage = search = delete = lineage = last_messages = record_delivery = _offline
    providers = models = efforts = known = route = account_usage = normalize_provider = service_tier = _offline
    selected = select = section = config = update_config = task_choices = _offline
    create = update = pause = resume = remove = _offline
    ensure_named = preview_next_run = delivery_platforms = _offline
    agent_scheduling_allowed = property(_offline)
    get = _offline


class FakeServices:
    """Local profile and session with disposable storage. Supply external services explicitly.

    Missing network, history, scheduler, inventory and routing operations raise instead of calling Hermes.
    Test code can examine the recorded posts, injected turns and model calls after an invocation.
    """

    def __init__(
        self,
        *,
        settings: Mapping[str, object] | FakeSettings | None = None,
        secrets: Mapping[str, str] | FakeSecrets | None = None,
        state: Mapping[str, object] | FakeState | None = None,
        session_id: str = "",
        cwd: str | Path | None = None,
        surface: str = "test",
        llm: FakeLlm | None = None,
        redaction: FakeRedaction | None = None,
        policy: FakePolicy | None = None,
        oauth: FakeOAuth | None = None,
        providers: set[tuple[str, str]] | frozenset[tuple[str, str]] = frozenset(),
        profile_home: str | Path | None = None,
        profile: str = "default",
        process_role: ProcessRole = "cli",
        session: FakeSession | None = None,
        http: HttpService | None = None,
        sessions: SessionReader | None = None,
        models: ModelFacts | None = None,
        backends: Backends | None = None,
        tools: ToolsService | None = None,
        cron: CronService | None = None,
        mcp: McpService | None = None,
        host_settings: HostSettings | None = None,
        media: MediaService | None = None,
        inventory: Callable[[], PluginInventory] = _offline,
        skills: tuple[SkillInfo, ...] = (),
        curated_memory: Mapping[CuratedMemory, str] | None = None,
    ) -> None:
        self._disposed = False
        self._tempdir = TemporaryDirectory(prefix="hermes-sdk-test-")
        self._root = Path(self._tempdir.name)
        self._profile_home = self._root if profile_home is None else Path(profile_home)
        self._data_dir = self._root / "data"
        self._providers = set(providers)
        self.settings = (
            settings if isinstance(settings, FakeSettings) else FakeSettings(settings)
        )
        self.secrets = (
            secrets if isinstance(secrets, FakeSecrets) else FakeSecrets(secrets)
        )
        self.state = state if isinstance(state, FakeState) else FakeState(state)
        self.session = session or FakeSession(
            session_id, cwd="" if cwd is None else cwd, surface=surface
        )
        self.llm = llm if llm is not None else FakeLlm()
        self.redaction = redaction if redaction is not None else FakeRedaction()
        self.policy = policy if policy is not None else FakePolicy()
        self.oauth = oauth if oauth is not None else FakeOAuth()
        self.events = FakeEvents()
        self._memory = dict(curated_memory or {})
        for member in (
            self.settings,
            self.secrets,
            self.state,
            self.session,
            self.llm,
            self.redaction,
            self.policy,
            self.oauth,
            self.events,
        ):
            member._bind_guard(self._check)

        unavailable = _Offline()

        def guard(target: object) -> Any:
            return _GuardedProxy(unavailable if target is None else target, self._check)

        guarded_media = None if media is None else _GuardedProxy(media, self._check)

        def get_media() -> Any:
            self._check()
            if guarded_media is None:
                _offline()
            return guarded_media

        def get_inventory() -> Any:
            self._check()
            return inventory()

        def get_profiles() -> Profiles:
            self._check()
            return Profiles((profile,), profile)

        def get_cli_prefix() -> str:
            self._check()
            return "hermes" if profile == "default" else f"hermes -p {profile}"

        def get_process_role() -> ProcessRole:
            self._check()
            return process_role

        def get_memory(target: CuratedMemory) -> str:
            self._check()
            return self._memory.get(target, "")

        def get_skills() -> tuple[SkillInfo, ...]:
            self._check()
            return skills

        self._bound = Services(
            settings=self.settings, secrets=self.secrets, llm=self.llm, redaction=self.redaction,
            policy=self.policy, oauth=self.oauth, sessions=guard(sessions),
            backends=guard(backends), http=guard(http), models=guard(models),
            _media_service=get_media,
            _directory=lambda: self.data_dir, _home=lambda: self.profile_home,
            _media=self.media_dir, _has_provider=self.has_provider, _inventory=get_inventory,
            tools=guard(tools), cron=guard(cron),
            _profiles=get_profiles, _process_role=get_process_role,
            mcp=guard(mcp), host_settings=guard(host_settings), _skills=get_skills,
            state=self.state, events=self.events,
            _legacy_directory=lambda: self.legacy_data_dir, _curated_memory=get_memory,
            _cli_prefix=get_cli_prefix, _shared_directory=lambda: self.shared_data_dir,
        )

    def _check(self) -> None:
        if self._disposed:
            raise RuntimeError("FakeServices has been disposed")

    @property
    def disposed(self) -> bool:
        """Whether ``dispose()`` has already been called."""
        return self._disposed

    @property
    def data_dir(self) -> Path:
        """Temporary plugin-local data directory removed on ``dispose()``.

        Like Hermes, this does not create it: call ``mkdir(parents=True, exist_ok=True)`` before writing.
        """
        self._check()
        return self._data_dir

    @property
    def legacy_data_dir(self) -> Path:
        """Temporary stand-in for the plugin's `ctx.state` directory, removed on ``dispose()``. Not created."""
        self._check()
        return self._root / "legacy-data"

    @property
    def shared_data_dir(self) -> Path:
        """Temporary stand-in for the folder every profile shares, removed on ``dispose()``. Not created.

        Always available here. Hermes raises `PermissionError` for a plugin that is not a reviewed one.
        """
        self._check()
        return self._root / "shared-data"

    @property
    def profile_home(self) -> Path:
        """Profile home directory (defaults to the temporary root removed on ``dispose()``)."""
        self._check()
        return self._profile_home

    def media_dir(self, kind: MediaKind) -> Path:
        """Temporary generated-media directory created on demand and removed on exit."""
        self._check()
        if kind not in get_args(MediaKind):
            raise ValueError(f"Unknown media kind: {kind}")
        path = self._root / "media" / kind
        path.mkdir(parents=True, exist_ok=True)
        return path

    def has_provider(self, family: str, name: str) -> bool:
        """Return whether ``(family, name)`` was registered in this fake harness."""
        self._check()
        if family not in ("image_gen", "video_gen", "web_search", "browser", "terminal_environment",
                          "tts", "transcription", "delegation"):
            raise ValueError(f"Unknown scoped provider family: {family}")
        return (family, name) in self._providers

    def to_services(self) -> Services:
        """Return the same bound profile services for every call in this activation."""
        self._check()
        return self._bound

    def dispose(self) -> None:
        """Mark all fakes disposed and delete the backing temporary directory."""
        if self._disposed:
            return
        self._disposed = True
        self._tempdir.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.dispose()


async def _await_value(value: Awaitable[object]) -> object:
    return await value


def _parse_cli_args(
    command: CliCommand,
    commands: Mapping[str, CliCommand],
    args: Sequence[str] | Mapping[str, CliValue] | str,
) -> dict[str, CliValue]:
    if isinstance(args, Mapping):
        return {
            key: tuple(value) if isinstance(value, list) else value
            for key, value in args.items()
        }
    argv = [args] if isinstance(args, str) else list(args)
    parser = argparse.ArgumentParser(
        prog=command.name, add_help=False, exit_on_error=False
    )
    parts = command.name.split(" ")
    specs = []
    for end in range(1, len(parts)):
        parent = commands.get(" ".join(parts[:end]))
        if parent is not None:
            specs.extend(parent.arguments)
    specs.extend(command.arguments)
    for spec in specs:
        if spec.flag:
            if spec.negatable:
                parser.add_argument(spec.name, action=argparse.BooleanOptionalAction)
            else:
                parser.add_argument(spec.name, action="store_true")
            continue
        default: object = (
            list(spec.default)
            if spec.repeat and isinstance(spec.default, tuple)
            else spec.default
        )
        parser.add_argument(
            spec.name,
            action="append" if spec.repeat else "store",
            type=spec.kind,
            choices=spec.choices or None,
            default=default,
            nargs="?" if spec.optional else None,
        )
    parsed = vars(parser.parse_args(argv))
    return {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in parsed.items()
    }


class TestHost:
    """Run one plugin offline with a disposable profile.

    ```python
    with TestHost(plugin, services=FakeServices(session_id="demo")) as host:
        result = host.call_tool("tally", {"count": 3})
    ```

    Use as a context manager (``with TestHost(plugin) as host:``) or call
    ``dispose()`` explicitly in a ``finally`` block. Callback exceptions
    propagate directly to the test. Pass `services=FakeServices(...)` to configure a profile.
    The host owns those fakes. Setup tasks need an async test: use ``async with TestHost(plugin) as host:``
    or ``await host.aclose()`` so their cleanup finishes before the fakes are disposed. `wait` never sleeps:
    `interrupt_after` counts timed waits before interruption per command (default: interrupt immediately).
    A wait without a timeout always interrupts. Does not simulate cross-plugin hook reducer
    ordering or ``plugin_host`` subprocess RPC.
    """

    __test__ = False

    def __init__(
        self,
        plugin: Plugin,
        *,
        services: FakeServices | None = None,
        plugin_id: str = "test-plugin",
        ui: CliUI | None = None,
        interrupt_after: int = 0,
    ) -> None:
        if type(interrupt_after) is not int or interrupt_after < 0:
            raise ValueError("interrupt_after must be a nonnegative number of waits")
        self.plugin = plugin
        self.plugin_id = plugin_id
        self.services = services or FakeServices()
        self._bound = self.services.to_services()
        self._session = self.services.session.to_session_service()
        self._ui = ui
        self._interrupt_after = interrupt_after
        self._finalizers = ExitStack()
        self._finalizers.callback(self.services.dispose)
        self._cleanups = ExitStack()
        self._tasks: list[asyncio.Task[object]] = []
        self._started = False
        self._closing = False
        self._disposed = False
        self.echoed: list[str] = []
        """Lines that CLI handlers printed with `echo`."""

    def _spawn(self, coro: Coroutine[object, object, object], name: str | None) -> None:
        if self._closing or self._disposed:
            coro.close()
            raise RuntimeError("TestHost is closing")
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            raise RuntimeError("Use TestHost inside an async test for setup tasks") from None
        self._tasks.append(loop.create_task(coro, name=name))

    def _cancel_tasks(self) -> list[asyncio.Task[object]]:
        pending = [task for task in self._tasks if not task.done()]
        self._tasks.clear()
        for task in pending:
            task.cancel()
        return pending

    @property
    def disposed(self) -> bool:
        """Whether this host and its ``FakeServices`` have been disposed."""
        return self._disposed

    def _ensure_ready(self) -> None:
        if self._disposed:
            raise RuntimeError("TestHost has been disposed")
        if self._started:
            return
        self._started = True
        initializer = self.plugin.initializer
        if initializer is None:
            return
        try:
            cleanup = initializer(
                SetupContext(self.plugin_id, self._bound, lambda fn: self._cleanups.callback(fn), self._spawn)
            )
            if cleanup is not None:
                self._cleanups.callback(cleanup)
        except BaseException:
            self.dispose()
            raise

    def __enter__(self) -> Self:
        self._ensure_ready()
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.dispose()

    async def __aenter__(self) -> Self:
        return self.__enter__()

    async def __aexit__(self, *exc: object) -> None:
        del exc
        await self.aclose()

    def _tool(self, name: str) -> Tool:
        for item in self.plugin.tools:
            if item.name == name:
                return item
        raise KeyError(f"Unknown tool: {name}")

    def is_tool_available(self, name: str) -> bool:
        """Evaluate a declared tool's ``available`` predicate against ``FakeServices``."""
        self._ensure_ready()
        item = self._tool(name)
        return True if item.available is None else item.available(self._bound) is True

    def call_tool(
        self,
        name: str,
        arguments: Mapping[str, object] | None = None,
        *,
        task_id: str | None = None,
        conversation_id: str | None = None,
        user_task: str | None = None,
    ) -> object:
        """Pass already decoded inputs to `Tool.parse` and return the handler's value.

        No model argument repair or middleware runs here. Invalid arguments raise `ArgumentError`.
        """
        self._ensure_ready()
        item = self._tool(name)
        values = item.parse({} if arguments is None else arguments)
        call = ToolCall(
            self._session.session_id,
            task_id=task_id,
            conversation_id=conversation_id,
            user_task=user_task,
            _services=self._bound,
            _session=self._session,
        )
        result = item.run(call, values)
        if isinstance(result, ToolError):
            return ToolError(result.message, dict(result.details))
        return thaw(result)

    def fire_hook(
        self, selector: Hook[object, object] | str, event: object
    ) -> list[object]:
        """Deliver ``event`` to matching subscribers and return each lowered result.

        Results are validated and lowered through ``hermes_sdk.hooks.lower`` in
        registration order, without applying cross-plugin reducers.
        """
        self._ensure_ready()
        results: list[object] = []
        for sub in self.plugin.subscriptions:
            matched = (
                sub.hook == selector
                if isinstance(selector, Hook)
                else sub.hook.name == selector
            )
            if not matched:
                continue
            if isinstance(event, Mapping):
                snapshot = sub.hook.snapshot(dict(event))
            elif isinstance(event, sub.hook.event):
                snapshot = deepcopy(event)
            else:
                raise TypeError(f"Expected a payload or {sub.hook.event.__name__}")
            ctx = HookContext(
                self.plugin_id,
                _services=self._bound,
                _session=self._session,
            )
            results.append(thaw(lower(sub.hook, sub.callback(ctx, snapshot))))
        return results

    def run_command(
        self,
        name: str,
        args: Sequence[str] | Mapping[str, CliValue] | str = (),
    ) -> object:
        """Invoke a declared CLI command or slash command by name."""
        self._ensure_ready()
        cli_commands = {
            ext.name: ext
            for ext in self.plugin.extensions
            if isinstance(ext, CliCommand)
        }
        if name in cli_commands:
            command = cli_commands[name]
            values = _parse_cli_args(command, cli_commands, args)
            remaining = self._interrupt_after

            def wait(seconds: float | None) -> bool:
                nonlocal remaining
                if seconds is None or remaining == 0:
                    remaining = 0
                    return True
                remaining -= 1
                return False

            ctx = CliContext(
                self.plugin_id,
                self._bound,
                _echo=self.echoed.append,
                _wait=wait, ui=self._ui,
            )
            return command.callback(ctx, values)
        normalized = name.removeprefix("/").lower()
        for ext in self.plugin.extensions:
            if isinstance(ext, SlashCommand) and ext.name == normalized:
                raw_args = (
                    args if isinstance(args, str) else " ".join(str(a) for a in args)
                )
                slash_ctx = CommandContext(
                    self._session.session_id,
                    self._session.key,
                    self._session.surface,
                    self._session.surface,
                    _services=self._bound,
                    _session=self._session,
                )
                result = ext.callback(slash_ctx, raw_args)
                if not inspect.isawaitable(result):
                    return result
                try:
                    asyncio.get_running_loop()
                except RuntimeError:
                    return asyncio.run(_await_value(result))
                if inspect.iscoroutine(result):
                    result.close()
                raise RuntimeError("Cannot run async slash command inside a running loop")
        raise KeyError(f"Unknown command: {name}")

    def dispose(self) -> None:
        """Run cleanup callbacks in reverse order, then remove the temporary profile.

        Setup tasks are cancelled but not awaited. Use ``aclose()`` when a test spawns them.
        """
        self._closing = True
        self._disposed = True
        try:
            self._cleanups.close()
        finally:
            try:
                self._cancel_tasks()
            finally:
                self._finalizers.close()

    async def aclose(self) -> None:
        """Stop accepting tasks, run cleanup callbacks, wait for pending tasks, then dispose fakes."""
        self._closing = True
        try:
            try:
                self._cleanups.close()
            finally:
                if pending := self._cancel_tasks():
                    # Unlike gather(), wait() leaves a failed cleanup for asyncio to report.
                    await asyncio.wait(pending)
        finally:
            self._disposed = True
            self._finalizers.close()
