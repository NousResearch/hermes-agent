"""Recognise a web page returned to a model call: a base URL that names a site, not a model API.

The SDKs read an HTML body as an event stream with no events, or hand it back as a plain string, so a
wrong address looked like an outage. A 200 page fails here as it is read; a 404/405 page already raises,
and ``error_classifier`` asks ``web_page_context`` about it. A server still starting or a network sign-in
page answers the same way for a moment, so the turn tries three times before it blames the address. An HTML
page with any other status (a proxy's 502, a firewall's 403) keeps its own handling.
"""

from __future__ import annotations

import functools
import re
import sys
from typing import TYPE_CHECKING, Any, Iterator, Optional

from agent.errors import WebPageResponseError

if TYPE_CHECKING:
    import httpx

_PAGE_START = re.compile(
    r"\ufeff?\s*(?:<\?xml[^>]*>\s*)?(?:<!--.*?-->\s*)*<(?:!doctype\s+html|html|head)\b",
    re.IGNORECASE | re.DOTALL,
)
_WRONG_ADDRESS_STATUSES = frozenset({404, 405})


def _is_html(response: Any) -> bool:
    return "html" in str(response.headers.get("content-type") or "").lower()


def _is_page(text: str) -> bool:
    return _PAGE_START.match(text) is not None


def _copy(base_url: str, request: Any) -> str:
    """What happened and what to check, naming the address without its credentials, query or fragment."""
    import httpx

    from agent.redact import redact_sensitive_text

    url = httpx.URL(base_url) if base_url else request.url
    host = f"[{url.host}]" if ":" in url.host else url.host
    shown = redact_sensitive_text(f"{url.scheme}://{host}{f':{url.port}' if url.port else ''}{url.path.rstrip('/')}")
    hint = "" if re.search(r"/v\d", request.url.path) else " Many servers need it to end in /v1."
    return (f"The address {shown} returned a web page instead of a model reply. "
            f"Check the base URL in your model settings (`hermes model`).{hint} If the server is still starting or "
            "your network wants a sign-in, try again after that.")


def web_page_context(error: BaseException, status: Optional[int], base_url: str) -> Optional[dict[str, Any]]:
    """The ``error_context`` naming the wrong address when *error* is a web page, else None."""
    import httpx

    if isinstance(error, WebPageResponseError):
        return {"web_page": True, "display_message": _copy(base_url, error.request)}
    response = getattr(error, "response", None) if status in _WRONG_ADDRESS_STATUSES else None
    if not isinstance(response, httpx.Response) or not _is_html(response) or not _is_page(response.text):
        return None
    return {"web_page": True, "display_message": _copy(base_url, response.request)}


@functools.cache
def _error_type(sdk: str) -> type:
    """*sdk*'s ``APIError`` that is also :class:`WebPageResponseError`: each SDK re-raises its own error types
    unwrapped, while anything else becomes a connection error that callers retry."""
    return type("WebPageResponse", (WebPageResponseError, sys.modules[sdk].APIError), {"__module__": __name__})


def _head_text(response: httpx.Response, chunk: bytes) -> str:
    import httpx

    encoding = response.headers.get("content-encoding")
    try:
        return httpx.Response(200, headers={"content-encoding": encoding} if encoding else None, content=chunk).text
    except httpx.DecodingError:
        return ""


@functools.cache
def web_page_guard(sdk: str, is_async: bool) -> Any:
    """httpx response hook failing a 200 web page as its body is read. Only the first bytes decide: some
    PHP relays label a good JSON or event-stream answer ``text/html``, and that must keep streaming."""
    import httpx

    def check(response: httpx.Response, chunk: bytes) -> None:
        if _is_page(_head_text(response, chunk)):
            raise _error_type(sdk)(_copy("", response.request), response.request, body=None)

    class _Checked(httpx.SyncByteStream, httpx.AsyncByteStream):
        def __init__(self, response: httpx.Response) -> None:
            self._response, self._stream = response, response.stream

        def __iter__(self) -> Iterator[bytes]:
            seen = False
            for chunk in self._stream:  # type: ignore[union-attr]
                if chunk and not seen:
                    seen = True
                    check(self._response, chunk)
                yield chunk

        async def __aiter__(self) -> Any:
            seen = False
            async for chunk in self._stream:  # type: ignore[union-attr]
                if chunk and not seen:
                    seen = True
                    check(self._response, chunk)
                yield chunk

        def close(self) -> None:
            self._stream.close()  # type: ignore[union-attr]

        async def aclose(self) -> None:
            await self._stream.aclose()  # type: ignore[union-attr]

    def guard(response: httpx.Response) -> None:
        if response.status_code == 200 and response.request.method == "POST" and _is_html(response):
            response.stream = _Checked(response)

    async def aguard(response: httpx.Response) -> None:
        guard(response)

    return aguard if is_async else guard
