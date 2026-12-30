"""Requests Hermes sends for one plugin: profile network policy, no redirects, credentials kept in Hermes."""

import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .adapters import _rebuilt

if TYPE_CHECKING:
    from hermes_cli.plugin_oauth import PluginOAuth
    from hermes_sdk.services import HttpResponse
    from .activation import Registrar
    from .policy import HostPolicy


_INFLATE_STEP = 64 * 1024
_ENCODING_SLACK = 64 * 1024  # gzip framing around a body that does not compress


def _inflated(chunks: Iterable[bytes], coding: str, limit: int) -> Iterator[bytes]:
    """Decode ``gzip``/``deflate`` *chunks* in pieces of at most ``_INFLATE_STEP`` bytes. httpx inflates a
    whole network chunk at once, which lets a few kilobytes allocate hundreds of megabytes. A gzip body
    may have several members; one that ends early is an error, not a short answer."""
    import httpx
    from hermes_sdk.services import HttpError

    decoder = zlib.decompressobj(zlib.MAX_WBITS if coding == "deflate" else zlib.MAX_WBITS | 16)
    raw_deflate_possible = coding == "deflate"  # some servers send it without the zlib header
    prefix = bytearray()  # what the zlib decoder took before its first output, replayed if it is raw deflate
    received = 0
    for data in chunks:
        received += len(data)
        if received > limit + _ENCODING_SLACK:
            raise HttpError(f"Response body exceeds the {limit}-byte limit", "refused")
        if raw_deflate_possible:
            prefix += data
        while True:
            if decoder.eof:
                data = data.lstrip(b"\0") if coding != "deflate" else b""  # gzip allows zero padding after a member
                if not data:
                    break
                decoder = zlib.decompressobj(zlib.MAX_WBITS | 16)
            try:
                piece = decoder.decompress(data, _INFLATE_STEP)
            except zlib.error as exc:
                if not raw_deflate_possible:
                    raise httpx.DecodingError(str(exc)) from exc
                raw_deflate_possible = False
                decoder = zlib.decompressobj(-zlib.MAX_WBITS)
                data = bytes(prefix)
                prefix.clear()
                continue
            if raw_deflate_possible and (piece or decoder.eof):
                raw_deflate_possible = False
                prefix.clear()
            yield piece
            data = decoder.unused_data if decoder.eof else decoder.unconsumed_tail
            if not data and len(piece) < _INFLATE_STEP:
                break
    if received and not decoder.eof:
        raise httpx.DecodingError("Truncated compressed response")


def _body_chunks(response: Any, limit: int, *, no_body: bool) -> Iterable[bytes]:
    """The decoded body; refuses a content encoding that cannot be decoded within bounds."""
    from hermes_sdk.services import HttpError

    if response.is_stream_consumed:  # already read and decoded
        return response.iter_bytes()
    if no_body:  # its headers describe the body another request would get
        return response.iter_raw()
    listed = (item.strip().lower() for item in response.headers.get("content-encoding", "").split(","))
    codings = [item for item in listed if item and item != "identity"]
    if len(codings) > 1:
        raise HttpError("Stacked content encodings are not supported", "refused")
    if codings and codings[0] not in {"gzip", "x-gzip", "deflate"}:
        raise HttpError("The response uses an unsupported content encoding", "refused")
    return _inflated(response.iter_raw(), codings[0], limit) if codings else response.iter_raw()


def _read_bounded_body(response: Any, limit: int, *, method: str = "") -> bytes:
    """Read *response* up to *limit* bytes, checking Content-Length first when valid."""
    from hermes_sdk.services import HttpError

    status = getattr(response, "status_code", None)
    no_body = method.upper() == "HEAD" or (
        isinstance(status, int) and (status in {204, 304} or 100 <= status < 200)
    )
    raw_length = None if no_body else response.headers.get("content-length")
    if raw_length is not None:
        try:
            declared = int(str(raw_length).strip())
        except ValueError:
            declared = -1
        if declared > limit:
            raise HttpError(
                f"Response body exceeds the {limit}-byte limit ({declared} bytes declared)",
                "refused",
            )
    chunks = bytearray()
    for chunk in _body_chunks(response, limit, no_body=no_body):
        chunks.extend(chunk)
        if len(chunks) > limit:
            raise HttpError(f"Response body exceeds the {limit}-byte limit", "refused")
    return bytes(chunks)


_DEFAULT_MAX_RESPONSE_BYTES = 10 * 1024 * 1024


class PluginHttp:
    """``ctx.http``: runs in the Hermes process for the plugin's profile; a host remote facade.

    A plain request passes ``HostPolicy.check_fetch`` and dials only addresses the connect-time SSRF
    guard accepts; ``max_response_bytes`` applies only to plain (non-OAuth) ``_fetch`` requests,
    not signed or OAuth provider requests. A request with ``auth`` goes to the plugin's ``oauth:``
    client (``PluginOAuth``) or to a ``requires_auth`` sign-in (``plugin_provider_request``), which
    attach and redact the token. Failures are rebuilt outside the handler so no frame holding a
    credential reaches the plugin.
    """

    def __init__(
        self,
        plugin_dir: Path | None,
        home: Callable[[], Path],
        policy: "HostPolicy",
        oauth: "PluginOAuth",
        *,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        self._plugin_dir, self._home, self._policy, self._oauth = plugin_dir, home, policy, oauth
        self._max_response_bytes = max_response_bytes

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
    ) -> "HttpResponse":
        if auth is None:
            return self._fetch(method, url, headers, json, content, timeout)
        from hermes_sdk.services import HttpError

        try:
            declares_oauth = self._oauth.declares(auth)
        except ValueError as exc:
            raise HttpError(str(exc), "refused") from None
        if declares_oauth:
            return self._oauth.request(
                auth, method, url, json=json, content=content, headers=headers, timeout=timeout
            )
        return self._signed(auth, method, url, headers, json, content, timeout)

    def _fetch(
        self,
        method: str,
        url: str,
        headers: Mapping[str, str] | None,
        payload: object,
        content: bytes | None,
        timeout: float,
    ) -> "HttpResponse":
        import httpx

        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_sdk.services import HttpError, HttpResponse
        from utils.url_safety import (
            SSRFConnectionBlocked,
            create_ssrf_safe_client,
            normalize_url_for_request,
        )

        refusal = self._policy.check_fetch(url)
        if refusal is not None:
            raise HttpError(refusal, "refused")
        limit = self._max_response_bytes
        sent = httpx.Headers(dict(headers or {}))
        sent.setdefault("Accept-Encoding", "gzip, deflate")  # what _body_chunks decodes
        failure: HttpError
        with _plugin_home_scope(self._home()):
            try:
                with create_ssrf_safe_client(timeout=timeout, follow_redirects=False) as client:
                    with client.stream(
                        method,
                        normalize_url_for_request(url),
                        headers=sent,
                        json=payload,
                        content=content,
                    ) as response:
                        body = _read_bounded_body(response, limit, method=method)
                        return HttpResponse(response.status_code, dict(response.headers), body)
            except SSRFConnectionBlocked as exc:
                failure = HttpError(str(exc), "refused")
            except httpx.InvalidURL:
                failure = HttpError("Blocked: invalid URL", "refused")
            except httpx.HTTPError as exc:
                failure = HttpError(f"The request failed ({type(exc).__name__})", "failed")
        raise failure

    def _signed(
        self,
        provider: str,
        method: str,
        url: str,
        headers: Mapping[str, str] | None,
        payload: object,
        content: bytes | None,
        timeout: float,
    ) -> "HttpResponse":
        import httpx

        from hermes_cli.auth_constants import AuthError
        from hermes_cli.plugin_provider_requests import ProviderNotSignedIn, plugin_provider_request
        from hermes_cli.plugins_loader import _plugin_home_scope
        from hermes_sdk.services import HttpError, HttpResponse

        if self._plugin_dir is None:
            raise HttpError("Only an installed plugin directory can declare requires_auth", "refused")
        failure: HttpError
        with _plugin_home_scope(self._home()):
            try:
                answer = plugin_provider_request(
                    self._plugin_dir,
                    provider,
                    method,
                    url,
                    json=payload,
                    content=content,
                    headers=headers,
                    timeout=timeout,
                )
                return HttpResponse(answer.status, answer.headers, answer.body)
            except ProviderNotSignedIn as exc:
                failure = HttpError(str(exc), "sign_in_required")
            except (PermissionError, ValueError) as exc:
                failure = HttpError(str(exc), "refused")
            except (AuthError, OSError, RuntimeError, httpx.HTTPError) as exc:
                failure = HttpError(str(exc), "failed")
        raise failure


class _Http:
    def __init__(self, ctx: "Registrar", check: Callable[[], None]) -> None:
        self._ctx = ctx
        self._check = check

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
    ) -> "HttpResponse":
        from hermes_sdk.services import HttpResponse

        self._check()
        answer = self._ctx.http.request(
            method,
            url,
            headers=None if headers is None else dict(headers),
            json=json,
            content=content,
            auth=auth,
            timeout=timeout,
        )
        return _rebuilt(HttpResponse, answer)
