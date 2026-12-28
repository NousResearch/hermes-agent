"""Relay media client — gateway↔connector media plane (Phase 2). EXPERIMENTAL.

The relay wire carries media BY REFERENCE: inbound ``media_urls`` name connector
re-hosts (``{connector}/relay/media/{id}``) and an outbound ``send_media`` op names
a ``source_url`` the connector resolves back to bytes. ``download(url)`` GETs a
re-hosted attachment to a local temp file (vision/file tools consume LOCAL paths,
like every native adapter); ``upload(path)`` POSTs local bytes to ``/relay/media``
and returns the reference for a subsequent ``send_media`` op. Both present the
per-gateway signed bearer the WS upgrade uses; stdlib ``urllib`` in a thread executor.
A URL that is not a re-host is fetched without the bearer, from public addresses only.
"""

from __future__ import annotations

import asyncio
import contextlib
import email.message
import email.utils
import functools
import http.client
import ipaddress
import json
import logging
import mimetypes
import os
import socket
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Optional

from gateway.platforms.base_log_safety import safe_url_for_log
from gateway.platforms.event import clean_attachment_filename
from gateway.relay.auth import make_upgrade_token
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.urllib_security import open_credentialed_url, require_tls_or_loopback
from utils import normalize_proxy_url, sanitize_no_proxy_entries
from utils.url_safety import (
    SSRFConnectionBlocked, UrlVerdict, check_url, create_ssrf_safe_client, redirect_target_from_response)

logger = logging.getLogger(__name__)

# Mirrors the connector's MEDIA_MAX_BYTES (mediaStore.ts): fail fast here
# instead of round-tripping to a connector 413.
MEDIA_MAX_BYTES = 25 * 1024 * 1024

_REQUEST_TIMEOUT_S = 30.0

# Upload retry: the delays BEFORE each extra attempt (3 attempts in all). A transient
# hop failure (an egress proxy's own 403, a reset, a connector store outage) usually
# clears within seconds, and a dropped attachment is worse than a short wait. Worst
# case per file is 3 x _REQUEST_TIMEOUT_S + 7s, well inside cron's per-attachment
# media-send timeout (300s default).
_UPLOAD_RETRY_DELAYS_S = (2.0, 5.0)
# Statuses worth another attempt. The connector itself never answers 403 on
# POST /relay/media (401 bad bearer, 413 too large, 400 client fault, 503 store
# down), so a 403 is an intermediary refusing on its own. 401/400/413/415 are final.
_UPLOAD_RETRY_STATUSES = frozenset({403, 408, 429, 500, 502, 503, 504})

# Discord's CDN (and other public hosts) 403 urllib's default UA, which
# silently killed every CDN pass-through download. Always send a descriptive UA.
_MEDIA_USER_AGENT = "HermesAgent-Relay/1.0 (+https://github.com/NousResearch/hermes-agent)"


def media_base_url(relay_dial_url: str) -> str:
    """Map the ``ws(s)://…/relay`` dial URL to the ``http(s)://…`` connector base.

    Every connector HTTP route carries a bearer, so a plaintext base off loopback
    raises ``ValueError`` (``require_tls_or_loopback``)."""
    raw = (relay_dial_url or "").strip().rstrip("/")
    if raw.startswith("ws://"):
        raw = "http://" + raw[len("ws://") :]
    elif raw.startswith("wss://"):
        raw = "https://" + raw[len("wss://") :]
    raw = raw.removesuffix("/relay")
    return require_tls_or_loopback(raw)


class MediaAddressRefused(ValueError):
    """A pass-through URL, a redirect from it or the address it dials is not public. Unlike a failed
    download, the URL must not reach the turn either."""


def _require_public(url: str, *, public_only: bool = False) -> None:
    verdict = check_url(url, public_only=public_only)
    if verdict is UrlVerdict.BLOCKED:
        raise MediaAddressRefused(f"not an http(s) URL on a public address: {safe_url_for_log(url)}")
    if verdict is UrlVerdict.UNRESOLVED:
        raise OSError(f"host did not resolve: {safe_url_for_log(url)}")


def _refuse_unsafe_redirect(response: Any, *, public_only: bool = False) -> None:
    """httpx ``response`` hook: a public URL must not lead to an internal address."""
    if target := redirect_target_from_response(response):
        _require_public(target, public_only=public_only)


def _environment_proxy_mounts() -> dict[str, Any]:
    """The mounts httpx builds from the proxy environment, for the spellings it refuses too
    (``socks://``, ``NO_PROXY=[::1]``). ``normalize_proxy_env_vars`` would rewrite them for the whole
    process, and urllib, which fetches the re-hosts, needs the brackets to exclude an IPv6 connector.

    httpx refuses to build a client over one value it cannot use; here such a value costs only the
    downloads it applies to."""
    import httpx

    def unusable(_request: Any) -> Any:
        raise httpx.ProxyError("the proxy configured for this scheme is not one httpx can use")

    proxies = urllib.request.getproxies()
    excluded = [entry.strip() for entry in sanitize_no_proxy_entries(proxies.get("no")).split(",")]
    if "*" in excluded:
        return {}
    mounts: dict[str, Any] = {}
    for scheme in ("http", "https", "all"):
        if proxy := normalize_proxy_url(proxies.get(scheme)):
            try:
                mounts[f"{scheme}://"] = httpx.HTTPTransport(proxy=proxy)
            except (ValueError, httpx.InvalidURL):
                # Never the value: it can carry a password.
                logger.debug("relay media: the %s proxy setting is not one httpx can use", scheme)
                if scheme != "all":  # ALL_PROXY is ignored, as urllib does; the others must not become a direct dial
                    mounts[f"{scheme}://"] = httpx.MockTransport(unusable)
    for entry in filter(None, excluded):
        try:
            ipaddress.ip_network(entry, strict=False)
            host = f"[{entry}]" if ":" in entry else entry
        except ValueError:  # httpx takes ``bücher.de``, not ``*bücher.de``
            host = entry if entry.lower() == "localhost" or not entry.isascii() else f"*{entry}"
        pattern = entry if "://" in entry else f"all://{host}"
        # ``x.example:*`` excludes nothing, as in urllib. The host is decoded only when read: ``http://xn--a``.
        with contextlib.suppress(httpx.InvalidURL, UnicodeError):
            _ = httpx.URL(pattern).host
            mounts[pattern] = None
    return mounts


class _PublicReply:
    """The part of urllib's reply the download reads (``headers``, ``read(n)``) over an httpx stream."""

    def __init__(self, response: Any) -> None:
        self.headers = response.headers
        self._response = response

    def read(self, limit: int) -> bytes:
        data = bytearray()
        # Raw, as urllib reads it: Content-Length counts the bytes on the wire.
        for chunk in self._response.iter_raw():
            data += chunk
            if len(data) >= limit:
                break
        return bytes(data[:limit])


@contextlib.contextmanager
def _open_public_url(
    url: str, *, headers: dict[str, str], timeout: float, public_only: bool = False
) -> Iterator[_PublicReply]:
    """GET a URL the connector passed through from the platform (a CDN link).

    Unlike the operator's own connector, that host is not trusted: the URL and every redirect
    must be ``http(s)`` on a public address, checked again on the address actually dialed
    (``create_ssrf_safe_client``). ``security.allow_private_urls`` applies, as in native adapters,
    unless ``public_only``.
    """
    import httpx
    from socksio import SOCKSError

    _require_public(url, public_only=public_only)
    check_redirect = functools.partial(_refuse_unsafe_redirect, public_only=public_only)
    try:
        # An explicit transport keeps httpx from reading the proxy environment itself.
        with create_ssrf_safe_client(
            public_only=public_only, timeout=timeout, follow_redirects=True, event_hooks={"response": [check_redirect]},
            transport=httpx.HTTPTransport(), mounts=_environment_proxy_mounts(),
        ) as client, client.stream("GET", url, headers={**headers, "Accept-Encoding": "identity"}) as response:
            response.raise_for_status()
            yield _PublicReply(response)
    except SSRFConnectionBlocked as exc:
        if isinstance(exc.__context__, socket.gaierror):  # not __cause__: httpcore re-raises "from None"
            raise OSError(str(exc)) from exc
        raise MediaAddressRefused(str(exc)) from exc
    except (httpx.HTTPError, httpx.InvalidURL, SOCKSError) as exc:  # httpx lets socksio's own errors through
        raise OSError(f"{type(exc).__name__}: {exc}") from exc


class RelayMediaClient:
    """Authenticated client for the connector's ``/relay/media`` routes."""

    def __init__(self, base_url: str, gateway_id: Optional[str], secret: Optional[str]) -> None:
        self._base_url = base_url.rstrip("/")
        self._gateway_id = gateway_id or ""
        self._secret = secret or ""
        self._warned_foreign_rehosts: set[tuple] = set()

    @property
    def enabled(self) -> bool:
        """True when the client can authenticate (per-gateway creds present)."""
        return bool(self._base_url and self._gateway_id and self._secret)

    def _bearer(self) -> str:
        return make_upgrade_token(self._gateway_id, self._secret)

    def is_relay_media_url(self, url: str) -> bool:
        """Is ``url`` a connector re-host reference (needs our bearer to GET)?

        Only a URL on the connector's own origin (scheme, host, effective port) under
        its ``{base path}/relay/media/`` gets the bearer: inbound ``media_urls`` are
        platform-influenced, so a bare path-substring match would hand the bearer to
        any host that names that path. Userinfo is refused outright so a parser
        differential (``https://evil\\@connector/…``) cannot split host and target.
        """
        from hermes_cli.urllib_security import dials_loopback, url_origin

        try:
            candidate = urllib.parse.urlsplit(url or "")
            base = urllib.parse.urlsplit(self._base_url)
            origin, base_origin = url_origin(url), url_origin(self._base_url)
        except ValueError:
            return False
        if "@" in candidate.netloc or "\\" in candidate.netloc or origin[0] not in ("http", "https"):
            return False
        if not origin[1] or origin != base_origin:
            return False
        # Plaintext only to a host the credentialed opener dials directly (``127.0.0.1.``
        # matches the origin but keeps the installed proxy, which would see the bearer).
        if origin[0] == "http" and not dials_loopback(url):
            return False
        # A normalizing proxy in front of a multi-tenant connector would resolve `..`
        # (also `%2e%2e`, `..%5c`) out of this base path with this tenant's bearer.
        if ".." in urllib.parse.unquote(candidate.path).replace("\\", "/").split("/"):
            return False
        return candidate.path.startswith(f"{base.path.rstrip('/')}/relay/media/")

    def _warn_foreign_rehost(self, url: str) -> None:
        """Say once per origin when a re-host-shaped URL gets no bearer.

        The connector mints re-hosts from its ``PUBLIC_BASE_URL``, which a deployment can
        set apart from the ``GATEWAY_RELAY_URL`` this client is built from; those downloads
        then 401 and the attachment is lost, so name both origins instead of failing quietly.
        """
        from hermes_cli.urllib_security import url_origin

        try:
            parts = urllib.parse.urlsplit(url)
            origin = url_origin(url)
            if origin == url_origin(self._base_url):
                return
        except ValueError:
            return
        if "/relay/media/" not in parts.path or origin in self._warned_foreign_rehosts:
            return
        self._warned_foreign_rehosts.add(origin)
        logger.warning(
            "relay media: %s://%s serves a /relay/media/ path but is not on the relay origin %s, "
            "so it is fetched without the gateway bearer; if it is the connector, its "
            "PUBLIC_BASE_URL must share GATEWAY_RELAY_URL's origin", parts.scheme, parts.netloc, self._base_url,
        )

    async def upload(
        self, file_path: str, *, mime: Optional[str] = None, filename: Optional[str] = None
    ) -> Optional[str]:
        """POST local file bytes to ``/relay/media``; return the reference URL or None on any failure."""
        return (await self.upload_with_error(file_path, mime=mime, filename=filename))[0]

    async def upload_with_error(
        self, file_path: str, *, mime: Optional[str] = None, filename: Optional[str] = None
    ) -> tuple[Optional[str], str]:
        """``upload`` that also says why it failed: ``(reference, "")`` or ``(None, reason)``.

        Transient failures (transport errors, ``_UPLOAD_RETRY_STATUSES``) are retried
        after ``_UPLOAD_RETRY_DELAYS_S``; a final relay answer is not.
        """
        if not self.enabled:
            return None, "relay media client has no credentials"
        path = Path(file_path)
        try:
            data = await asyncio.get_running_loop().run_in_executor(None, path.read_bytes)
        except OSError:
            logger.warning("relay media upload: cannot read %s", file_path)
            return None, "attachment file is unreadable"
        if not data or len(data) > MEDIA_MAX_BYTES:
            logger.warning(
                "relay media upload: %s size %d outside (0, %d]", file_path, len(data), MEDIA_MAX_BYTES
            )
            return None, f"attachment size {len(data)} outside (0, {MEDIA_MAX_BYTES}]"
        content_type = (
            mime or mimetypes.guess_type(filename or path.name)[0] or "application/octet-stream"
        )
        name = (filename or path.name)[:255]
        url = f"{self._base_url}/relay/media"

        def _post() -> tuple[Optional[str], str, bool]:
            """One attempt: ``(reference, failure reason, worth retrying)``."""
            bearer = self._bearer()  # minted per attempt: never retry with a token that aged during backoff
            headers = {
                "User-Agent": _MEDIA_USER_AGENT,
                "Authorization": f"Bearer {bearer}",
                "Content-Type": content_type,
                "X-Media-Filename": name,
            }
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with open_credentialed_url(req, timeout=_REQUEST_TIMEOUT_S) as resp:
                    media_id = json.loads(resp.read().decode("utf-8")).get("id")
                    if media_id:
                        return f"{self._base_url}/relay/media/{media_id}", "", False
                    return None, "connector answered without a media id", False
            except urllib.error.HTTPError as exc:
                from gateway.relay.http_diagnostics import describe_http_error, read_error_body

                # The exact bearer and secret are scrubbed even if a hop echoes them bare.
                described = describe_http_error(exc, read_error_body(exc), secrets=(bearer, self._secret or ""))
                return None, described, exc.code in _UPLOAD_RETRY_STATUSES
            except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
                return None, f"transport error: {getattr(exc, 'reason', None) or exc}", True
            except ValueError as exc:
                return None, f"unreadable connector response: {exc}", False

        loop = asyncio.get_running_loop()
        attempts = len(_UPLOAD_RETRY_DELAYS_S) + 1
        attempt, reason = 0, ""
        while attempt < attempts:
            attempt += 1
            ref, reason, retryable = await loop.run_in_executor(None, _post)
            if ref:
                if attempt > 1:
                    logger.info("relay media upload of %s succeeded on attempt %d", name, attempt)
                return ref, ""
            if not retryable or attempt == attempts:
                break
            delay = _UPLOAD_RETRY_DELAYS_S[attempt - 1]
            logger.warning(
                "relay media upload of %s failed (attempt %d/%d): %s; retrying in %.0fs",
                name, attempt, attempts, reason, delay,
            )
            await asyncio.sleep(delay)
        logger.warning("relay media upload of %s failed (attempt %d/%d): %s", name, attempt, attempts, reason)
        return None, reason

    async def download(self, url: str, *, suggested_name: Optional[str] = None) -> Optional[str]:
        """GET an attachment to a local temp file; return its path or None on any failure."""
        try:
            result = await self.download_with_name(url, suggested_name=suggested_name)
        except MediaAddressRefused:
            return None
        return result[0] if result else None

    async def download_with_name(
        self, url: str, *, suggested_name: Optional[str] = None, public_only: bool = False
    ) -> Optional[tuple[str, str]]:
        """GET an attachment to a local temp file; return ``(path, original_name)`` or None.

        ``original_name`` is ``suggested_name`` when given, else the response's
        ``Content-Disposition`` filename, cleaned for display; ``""`` when neither names it.
        The file is always a random ``relay_media_*`` temp name (the name only picks the
        extension), so identical names never collide.
        The bearer is presented only for connector re-host URLs; public URLs
        (e.g. a Discord CDN pass-through) are fetched without it, and one that is not on a
        public address raises ``MediaAddressRefused``. ``public_only`` ignores
        ``security.allow_private_urls``: the caller could not read whose setting applies.
        """
        if not url:
            return None
        needs_auth = self.is_relay_media_url(url)
        if not needs_auth:
            self._warn_foreign_rehost(url)
        if needs_auth and not self.enabled:
            return None
        headers = {"User-Agent": _MEDIA_USER_AGENT}
        if needs_auth:
            headers["Authorization"] = f"Bearer {self._bearer()}"

        def _get(public_only: bool) -> Optional[tuple[str, str]]:
            try:
                # Inside the try: a malformed URL (`https://[::1/…`) raises ValueError here.
                opened: Any = (
                    open_credentialed_url(urllib.request.Request(url, headers=headers), timeout=_REQUEST_TIMEOUT_S)
                    if needs_auth
                    else _open_public_url(url, headers=headers, timeout=_REQUEST_TIMEOUT_S, public_only=public_only)
                )
                with opened as resp:
                    length = resp.headers.get("Content-Length")
                    declared = int(length) if length else None
                    if declared is not None and declared > MEDIA_MAX_BYTES:
                        logger.warning("relay media download too large: %s", url)
                        return None
                    data = resp.read(MEDIA_MAX_BYTES + 1)
                    # A bounded read returns a short fixed-length body without raising.
                    if declared is not None and len(data) != declared:
                        logger.warning("relay media download incomplete: %s", url)
                        return None
                    if not data or len(data) > MEDIA_MAX_BYTES:
                        return None
                # Saved only once the connection closed: an error there would lose the file's path.
                # Extension matters: vision/file tools sniff by extension.
                # Prefer suggested/content-disposition name, then mime, then .bin.
                name = clean_attachment_filename(suggested_name) or _content_disposition_filename(
                    resp.headers.get("Content-Disposition") or ""
                )
                ext = Path(name).suffix if name else ""
                if not ext.isascii() or not ext[1:].isalnum() or len(ext) > 16:
                    ext = ""
                if not ext:
                    mime = (resp.headers.get("Content-Type") or "").split(";")[0]
                    ext = mimetypes.guess_extension(mime) or ".bin"
                fd, tmp_path = tempfile.mkstemp(prefix="relay_media_", suffix=ext)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                return tmp_path, name
            except MediaAddressRefused as exc:
                logger.warning("relay media download refused: %s", exc)
                raise
            except (urllib.error.URLError, http.client.HTTPException, ValueError, OSError) as exc:
                logger.warning("relay media download failed for %s: %s", url, exc)
                return None

        def _fetch() -> Optional[tuple[str, str]]:
            try:
                return _get(public_only)
            except ConfigBackendUnavailable:  # a SystemExit; an opt-out that cannot be read is off
                return _get(True)

        # to_thread keeps the caller's profile scope: the public-address check reads its config.
        return await asyncio.to_thread(_fetch)


def _content_disposition_filename(header: str) -> str:
    """The filename a ``Content-Disposition`` header names, cleaned for display; ``""`` if none.

    RFC 6266: an RFC 5987 ``filename*`` (``UTF-8''r%C3%A9sum%C3%A9.pdf``) wins over the plain
    ``filename``; quoted values and escapes are handled by the stdlib MIME parser."""
    if not header:
        return ""
    msg = email.message.Message()
    try:
        msg["Content-Disposition"] = header
        params = msg.get_params(header="content-disposition") or []
    except (ValueError, TypeError, IndexError):
        return ""
    plain, extended = "", ""
    for key, value in params[1:]:
        if key.lower() != "filename":
            continue
        if isinstance(value, tuple):
            extended = extended or email.utils.collapse_rfc2231_value(value)
        else:
            plain = plain or email.utils.unquote(value)
    return clean_attachment_filename(extended or plain)


__all__ = ["MEDIA_MAX_BYTES", "RelayMediaClient", "media_base_url"]
