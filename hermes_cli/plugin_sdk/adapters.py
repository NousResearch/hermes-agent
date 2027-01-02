"""What every `Services` adapter shares, and adapters for host facades implemented outside this package."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, TypeVar
from urllib.parse import urlsplit, urlunsplit

from hermes_cli.plugin_host_wire import PluginHostError

if TYPE_CHECKING:
    from hermes_sdk import OAuthResponse, OAuthStatus
    from hermes_sdk.services import (
        Attachment,
        McpResult,
        NativeImage,
        SpeechAudio,
        SpeechSettings,
        Transcript,
    )
    from .activation import Registrar

_Value = TypeVar("_Value")

DISPOSED_ERROR = "plugin activation has been disposed"


def _ensure_active(is_disposed: Callable[[], bool] | None) -> Callable[[], None]:
    def check() -> None:
        if is_disposed is not None and is_disposed():
            raise RuntimeError(DISPOSED_ERROR)

    return check


def _rebuilt(cls: type[_Value], value: object) -> _Value:
    """*value* as *cls*: a host-mode answer arrives as a field mapping."""
    if isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        return cls(**{str(key): field for key, field in value.items()})
    raise TypeError(f"Expected {cls.__name__}, got {type(value).__name__}")


@contextmanager
def _sdk_error(cls: type[RuntimeError]) -> Iterator[None]:
    """Raise *cls* for one a host facade raised: across the plugin host it arrives as its name and message."""
    try:
        yield
    except PluginHostError as error:
        if error.type_name != cls.__name__:
            raise
        raise cls(error.remote_message) from None


def _names(names: Sequence[str]) -> tuple[str, ...]:
    """``names`` as a tuple; a bare string is one name, not a sequence of letters."""
    return (names,) if isinstance(names, str) else tuple(names)


def _public_url(url: object) -> str | None:
    """A configured endpoint without the parts that can carry a credential: userinfo, query and fragment.

    None when it does not parse cleanly enough to tell them apart."""
    if not isinstance(url, str):
        return None
    try:
        scheme, netloc, path, query, fragment = urlsplit(url.strip())
    except ValueError:
        return None
    if "@" in path + query + fragment:
        return None
    return urlunsplit((scheme, netloc.rpartition("@")[2], path, "", ""))


class _Tools:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def call(self, name: str, args: Mapping[str, object]) -> object:
        self._check()
        return self._ctx.call_tool(name, dict(args))


class _Mcp:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def call(
        self, server: str, tool: str, args: Mapping[str, object] | None = None, *, timeout: float = 30.0
    ) -> "McpResult":
        from hermes_sdk.services import McpResult

        self._check()
        answer = self._ctx.call_mcp(server, tool, dict(args or {}), timeout)
        failure = answer.get("error")
        return McpResult(
            answer.get("ok") is True,
            answer.get("result"),
            None if failure is None else str(failure),
            answer.get("structuredContent"),
            answer.get("truncated") is True,
        )


class _OAuth:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def status(self, client: str) -> "OAuthStatus":
        self._check()
        return self._status(self._ctx.oauth.status(client))

    @staticmethod
    def _status(value: object) -> "OAuthStatus":
        from hermes_sdk import OAuthStatus

        status = _rebuilt(OAuthStatus, value)
        return replace(status, scopes=tuple(status.scopes))  # the plugin host's wire has no tuples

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
    ) -> "OAuthResponse":
        from hermes_sdk import OAuthResponse

        self._check()
        answer = self._ctx.oauth.request(
            client,
            method,
            url,
            json=json,
            content=content,
            headers=None if headers is None else dict(headers),
            timeout=timeout,
        )
        return _rebuilt(OAuthResponse, answer)

    def sign_in(
        self, client: str, *, open_browser: bool = True, timeout: float | None = None,
        redirect_uri: str | None = None, scopes: Sequence[str] | None = None,
    ) -> "OAuthStatus":
        self._check()
        if isinstance(scopes, str):
            raise TypeError("Pass scopes as a sequence, not one string")
        return self._status(self._ctx.oauth.sign_in(
            client, open_browser=open_browser, timeout=timeout, redirect_uri=redirect_uri,
            scopes=None if scopes is None else list(scopes),
        ))

    def sign_out(self, client: str) -> bool:
        self._check()
        return bool(self._ctx.oauth.sign_out(client))


class _Media:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

    def settings(self) -> "SpeechSettings":
        self._check()
        return self._ctx.media.settings()

    def transcribe(self, path: str, *, model: str | None = None) -> "Transcript":
        self._check()
        return self._ctx.media.transcribe(path, model=model)

    def transcribe_local(self, path: str, *, model: str | None = None) -> "Transcript":
        self._check()
        return self._ctx.media.transcribe_local(path, model=model)

    def synthesize(self, text: str, *, previous_text: str | None = None) -> "SpeechAudio":
        self._check()
        return self._ctx.media.synthesize(text, previous_text=previous_text)

    def stream_pcm(
        self, text: str, receive: Callable[[bytes, int], bool], *, previous_text: str | None = None,
    ) -> bool:
        self._check()
        return self._ctx.media.stream_pcm(text, receive, previous_text=previous_text)

    def cache(self, kind: Literal["image", "video"], url: str) -> str:
        self._check()
        return self._ctx.media.cache(kind, url)

    def save_inbound(
        self, data: bytes, *, filename: str = "", mime_type: str = "",
        kind: Literal["image", "video", "audio", "document"] | None = None,
    ) -> "Attachment":
        self._check()
        return self._ctx.media.save_inbound(data, filename=filename, mime_type=mime_type, kind=kind)

    def max_inbound_bytes(self) -> int:
        self._check()
        return self._ctx.media.max_inbound_bytes()

    def accepts_images(self) -> bool:
        self._check()
        return self._ctx.media.accepts_images()

    async def native_image(self, source: str, question: str) -> "NativeImage":
        self._check()
        return await self._ctx.media.native_image(source, question)
