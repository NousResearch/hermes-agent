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
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self, get_args
from urllib.parse import urlsplit

from .commands import CliCommand, CliContext, CliValue, SlashCommand
from .hooks import Hook, lower
from .invocation import CommandContext, HookContext, ToolCall
from .plugin import Plugin
from .services import (
    MediaKind,
    NavigationDecision,
    OAuthError,
    OAuthResponse,
    OAuthStatus,
    Services,
    SessionService,
    SetupContext,
)
from .tools import Tool

__all__ = [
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

    def __init__(self, check: Callable[[], None] = _noop) -> None:
        self._check = check

    def _bind_guard(self, check: Callable[[], None]) -> None:
        self._check = check


def _insert_setting(target: dict[str, object], key: str, value: object) -> None:
    parts = key.split(".")
    node = target
    for part in parts[:-1]:
        existing = node.get(part)
        if not isinstance(existing, dict):
            existing = {}
            node[part] = existing
        node = existing
    leaf = parts[-1]
    if isinstance(value, Mapping) and all(isinstance(k, str) for k in value):
        existing_leaf = node.get(leaf)
        merged = dict(existing_leaf) if isinstance(existing_leaf, dict) else {}
        for sub_key, sub_value in value.items():
            _insert_setting(merged, sub_key, sub_value)
        node[leaf] = merged
        return
    node[leaf] = deepcopy(value)


class FakeSettings(_Guarded):
    """In-memory ``SettingsService`` supporting dotted keys and provider settings."""

    def __init__(
        self,
        initial: Mapping[str, object] | None = None,
        *,
        provider_settings: Mapping[tuple[str, str, str], object] | None = None,
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._values: dict[str, object] = {}
        for key, value in (initial or {}).items():
            _insert_setting(self._values, key, value)
        self._providers: dict[tuple[str, str, str], object] = deepcopy(
            dict(provider_settings or {})
        )

    def get(self, key: str, default: object = None) -> object:
        self._check()
        if key in self._values:
            return self._values[key]
        node: object = self._values
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, key: str, value: object) -> None:
        self._check()
        parts = key.split(".")
        node = self._values
        for part in parts[:-1]:
            existing = node.get(part)
            if not isinstance(existing, dict):
                existing = {}
                node[part] = existing
            node = existing
        node[parts[-1]] = value

    def provider(
        self, family: str, name: str, key: str, default: object = None
    ) -> object:
        self._check()
        return self._providers.get((family, name, key), default)


class FakeSecrets(_Guarded):
    """In-memory ``SecretsService`` with optional declared-name enforcement."""

    def __init__(
        self,
        values: Mapping[str, str] | None = None,
        *,
        location: str = "<test-secrets>",
        declared: set[str] | frozenset[str] | None = None,
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._values: dict[str, str] = dict(values or {})
        self._location = location
        self._declared = None if declared is None else frozenset(declared)

    def get(self, name: str) -> str | None:
        self._check()
        if self._declared is not None and name not in self._declared:
            raise ValueError(f"Secret not declared: {name}")
        return self._values.get(name)

    def location(self) -> str:
        self._check()
        return self._location


class FakeState(_Guarded):
    """In-memory key-value ``StateService`` (``get``, ``set``, ``delete``)."""

    def __init__(
        self,
        initial: Mapping[str, object] | None = None,
        *,
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._values: dict[str, object] = deepcopy(dict(initial or {}))

    def get(self, key: str, default: object = None) -> object:
        self._check()
        return self._values.get(key, default)

    def set(self, key: str, value: object) -> None:
        self._check()
        self._values[key] = value

    def delete(self, key: str) -> None:
        self._check()
        self._values.pop(key, None)


class FakeSession(_Guarded):
    """In-memory session metadata convertible to a guarded ``SessionService``."""

    def __init__(
        self,
        session_id: str = "",
        *,
        cwd: str | Path = "",
        surface: str = "test",
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._session_id = session_id
        self._cwd = str(cwd)
        self._surface = surface

    @property
    def session_id(self) -> str:
        self._check()
        return self._session_id

    @property
    def cwd(self) -> str:
        self._check()
        return self._cwd

    @property
    def surface(self) -> str:
        self._check()
        return self._surface

    def _read_cwd(self) -> str:
        self._check()
        return self._cwd

    def _read_surface(self) -> str:
        self._check()
        return self._surface

    def to_session_service(self) -> SessionService:
        """Build a ``SessionService`` whose properties enforce disposal."""
        self._check()
        return SessionService(self._session_id, self._read_cwd, self._read_surface)


class FakeRedaction(_Guarded):
    """In-memory ``RedactionService`` masking configured literal values."""

    def __init__(
        self,
        *,
        secrets: Sequence[str] = (),
        registered: Sequence[str] = (),
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._secrets = tuple(item for item in secrets if item)
        self._registered = tuple(item for item in registered if item)

    def redact(self, text: str) -> str:
        self._check()
        output = text
        for token in (*self._secrets, *self._registered):
            output = output.replace(token, "[REDACTED]")
        return output

    def redact_registered(self, text: str) -> str:
        self._check()
        output = text
        for token in self._registered:
            output = output.replace(token, "[REDACTED]")
        return output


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
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._version = version
        self._managed = frozenset(managed)
        self._denied_reads = frozenset(denied_reads)
        self._denied_writes = frozenset(denied_writes)
        self._blocked_hosts = frozenset(blocked_hosts)

    def version(self) -> str:
        self._check()
        return self._version

    def is_managed(self, key: str) -> bool:
        self._check()
        return any(
            key == pin or key.startswith(pin + ".") or pin.startswith(key + ".")
            for pin in self._managed
        )

    def check_read(self, path: str | Path) -> str | None:
        self._check()
        target = str(path)
        return f"Read denied: {target}" if target in self._denied_reads else None

    def check_write(self, path: str | Path) -> str | None:
        self._check()
        target = str(path)
        return f"Write denied: {target}" if target in self._denied_writes else None

    def check_navigation(self, url: str) -> NavigationDecision:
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

    def download_image(self, url: str) -> str:
        self._check()
        decision = self.check_navigation(url)
        if decision["error"] is not None:
            raise ValueError(decision["error"])
        return url

    def cache_path(self, path: str) -> str:
        self._check()
        return path


class FakeLlm(_Guarded):
    """In-memory ``LlmService`` recording calls and returning stubbed replies."""

    def __init__(
        self,
        responder: Callable[..., str] | None = None,
        *,
        default_reply: str = "",
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._responder = responder
        self._default_reply = default_reply
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        *,
        max_tokens: int | None = None,
        task: str | None = None,
        purpose: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        self._check()
        record: dict[str, object] = {
            "messages": [dict(message) for message in messages],
            "max_tokens": max_tokens,
            "task": task,
            "purpose": purpose,
            "temperature": temperature,
            "timeout": timeout,
        }
        self.calls.append(record)
        if self._responder is not None:
            return self._responder(**record)
        return self._default_reply


class FakeOAuth(_Guarded):
    """In-memory ``OAuthService`` storing statuses without issuing real tokens."""

    def __init__(
        self,
        statuses: Mapping[str, OAuthStatus] | None = None,
        *,
        responder: Callable[..., OAuthResponse] | None = None,
        _check: Callable[[], None] = _noop,
    ) -> None:
        super().__init__(_check)
        self._statuses: dict[str, OAuthStatus] = dict(statuses or {})
        self._responder = responder
        self.requests: list[dict[str, object]] = []

    def status(self, client: str) -> OAuthStatus:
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
        self._check()
        record: dict[str, object] = {
            "client": client,
            "method": method,
            "url": url,
            "json": json,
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
    ) -> OAuthStatus:
        self._check()
        del open_browser, timeout
        granted = OAuthStatus(client=client, state="signed_in")
        self._statuses[client] = granted
        return granted

    def sign_out(self, client: str) -> bool:
        self._check()
        current = self._statuses.get(client)
        if current is None or current.state == "signed_out":
            return False
        self._statuses[client] = OAuthStatus(client=client, state="signed_out")
        return True


class FakeServices:
    """Bundle of in-memory service fakes backed by a disposable temporary directory."""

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
    ) -> None:
        self._disposed = False
        self._tempdir = TemporaryDirectory(prefix="hermes-sdk-test-")
        self._root = Path(self._tempdir.name)
        self._profile_home = self._root if profile_home is None else Path(profile_home)
        self._data_dir = self._root / "data"
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._providers = set(providers)
        self.settings = (
            settings if isinstance(settings, FakeSettings) else FakeSettings(settings)
        )
        self.secrets = (
            secrets if isinstance(secrets, FakeSecrets) else FakeSecrets(secrets)
        )
        self.state = state if isinstance(state, FakeState) else FakeState(state)
        self.session = FakeSession(
            session_id, cwd="" if cwd is None else cwd, surface=surface
        )
        self.llm = llm if llm is not None else FakeLlm()
        self.redaction = redaction if redaction is not None else FakeRedaction()
        self.policy = policy if policy is not None else FakePolicy()
        self.oauth = oauth if oauth is not None else FakeOAuth()
        for member in (
            self.settings,
            self.secrets,
            self.state,
            self.session,
            self.llm,
            self.redaction,
            self.policy,
            self.oauth,
        ):
            member._bind_guard(self._check)

    def _check(self) -> None:
        if self._disposed:
            raise RuntimeError("FakeServices has been disposed")

    @property
    def disposed(self) -> bool:
        """Whether ``dispose()`` has already been called."""
        return self._disposed

    @property
    def data_dir(self) -> Path:
        """Temporary plugin-local data directory removed on ``dispose()``."""
        self._check()
        return self._data_dir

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
        return (family, name) in self._providers

    def to_services(self) -> Services:
        """Create a ``hermes_sdk.Services`` instance backed by these guarded fakes."""
        self._check()
        return Services(
            settings=self.settings,
            secrets=self.secrets,
            llm=self.llm,
            redaction=self.redaction,
            policy=self.policy,
            oauth=self.oauth,
            state=self.state,
            _directory=self._read_data_dir,
            _home=self._read_profile_home,
            _media=self.media_dir,
            _has_provider=self.has_provider,
        )

    def _read_data_dir(self) -> Path:
        return self.data_dir

    def _read_profile_home(self) -> Path:
        return self.profile_home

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
                parser.add_argument(
                    spec.name, action=argparse.BooleanOptionalAction, help=spec.help
                )
            else:
                parser.add_argument(spec.name, action="store_true", help=spec.help)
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
            help=spec.help,
        )
    parsed = vars(parser.parse_args(argv))
    return {
        key: tuple(value) if isinstance(value, list) else value
        for key, value in parsed.items()
    }


class TestHost:
    """Run one ``Plugin`` offline with in-memory ``FakeServices`` and lifecycle cleanup.

    Use as a context manager (``with TestHost(plugin) as host:``) or call
    ``dispose()`` explicitly in a ``finally`` block. Callback exceptions
    propagate directly to the test. Does not simulate cross-plugin hook reducer
    ordering or ``plugin_host`` subprocess RPC.
    """

    __test__ = False

    def __init__(
        self,
        plugin: Plugin,
        *,
        settings: Mapping[str, object] | FakeSettings | None = None,
        secrets: Mapping[str, str] | FakeSecrets | None = None,
        state: Mapping[str, object] | FakeState | None = None,
        session_id: str = "",
        cwd: str | Path | None = None,
        surface: str = "test",
        llm: FakeLlm | None = None,
        policy: FakePolicy | None = None,
        oauth: FakeOAuth | None = None,
        redaction: FakeRedaction | None = None,
        plugin_id: str = "test-plugin",
        profile_home: str | Path | None = None,
    ) -> None:
        self.plugin = plugin
        self.plugin_id = plugin_id
        self.session_id = session_id
        self.surface = surface
        self.services = FakeServices(
            settings=settings,
            secrets=secrets,
            state=state,
            session_id=session_id,
            cwd=cwd,
            surface=surface,
            llm=llm,
            policy=policy,
            oauth=oauth,
            redaction=redaction,
            profile_home=profile_home,
        )
        self._bound = self.services.to_services()
        self._cleanups: list[Callable[[], None]] = []
        self._started = False
        self._disposed = False
        self.echoed: list[str] = []
        self.last_tool_call_id: str | None = None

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
                SetupContext(self.plugin_id, self._bound, self._cleanups.append)
            )
            if cleanup is not None:
                self._cleanups.append(cleanup)
        except BaseException:
            self.dispose()
            raise

    def __enter__(self) -> Self:
        self._ensure_ready()
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        self.dispose()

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
        tool_call_id: str = "test-call",
        task_id: str | None = None,
    ) -> object:
        """Validate ``arguments`` with ``Tool.parse`` and invoke the tool synchronously."""
        self._ensure_ready()
        item = self._tool(name)
        values = item.parse({} if arguments is None else arguments)
        self.last_tool_call_id = tool_call_id
        call = ToolCall(
            self.session_id,
            task_id=task_id,
            _services=self._bound,
            _session=self.services.session.to_session_service(),
        )
        return item.run(call, values)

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
            snapshot = (
                sub.hook.snapshot({str(k): v for k, v in event.items()})
                if isinstance(event, Mapping)
                else event
            )
            ctx = HookContext(
                self.plugin_id,
                _services=self._bound,
                _session=self.services.session.to_session_service(),
            )
            results.append(lower(sub.hook, sub.callback(ctx, snapshot)))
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
            ctx = CliContext(
                self.plugin_id,
                self._bound,
                _echo=self.echoed.append,
                _wait=lambda _seconds: False,
            )
            return command.callback(ctx, values)
        normalized = name.removeprefix("/").lower()
        for ext in self.plugin.extensions:
            if isinstance(ext, SlashCommand) and ext.name == normalized:
                raw_args = (
                    args if isinstance(args, str) else " ".join(str(a) for a in args)
                )
                slash_ctx = CommandContext(
                    self.session_id,
                    self.session_id,
                    self.surface,
                    self.surface,
                    _services=self._bound,
                    _session=self.services.session.to_session_service(),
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
        """Run setup cleanups in reverse order and dispose ``FakeServices``."""
        if self._disposed:
            return
        pending = list(reversed(self._cleanups))
        self._cleanups.clear()
        first_error: BaseException | None = None
        try:
            for cleanup in pending:
                try:
                    cleanup()
                except BaseException as exc:  # health: allow BLE001 -- run remaining cleanups and re-raise first error
                    if first_error is None:
                        first_error = exc
        finally:
            self._disposed = True
            self.services.dispose()
        if first_error is not None:
            raise first_error
