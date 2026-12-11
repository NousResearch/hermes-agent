"""Skills Hub guarded HTTP: every GET a hub source makes, with each redirect hop re-checked against
URL safety and website policy through the SSRF-safe client.

Library module (not an agent tool). Kept apart from :mod:`tools.skills_hub` (hub paths, lock file,
taps, index cache) so reading hub state never loads ``httpx``; adapters reach these helpers through
the module (``skills_hub_http._skills_hub_http_get``) so a test patch on this module reaches them.
"""

import logging
import socket
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from typing import Any, Generator, Optional
from urllib.parse import urljoin

import httpx

from tools.website_policy import check_website_access
from utils.url_safety import create_ssrf_safe_client, is_safe_url

# The hub's log name, shared by every adapter, so filters and captures see one source.
logger = logging.getLogger("tools.skills_hub")

_REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
_MAX_SKILL_FETCH_REDIRECTS = 5
# Default per-request timeout every one-shot hub GET used before pooling existed.
_DEFAULT_HTTP_TIMEOUT = 20

# An inspect resolves metadata and then the preview bundle through the same
# source adapter. Keeping this context local to that operation lets httpx reuse
# its verified connection without extending a client beyond the CLI request.
_skills_hub_http_client: ContextVar[Optional[Any]] = ContextVar(
    "skills_hub_http_client", default=None
)


@contextmanager
def skills_hub_http_session() -> Generator[None, None, None]:
    """Reuse one SSRF-safe HTTP client for a single skills-hub resolution."""
    if _skills_hub_http_client.get() is not None:
        yield
        return
    with create_ssrf_safe_client(timeout=_DEFAULT_HTTP_TIMEOUT, follow_redirects=False) as client:
        token = _skills_hub_http_client.set(client)
        try:
            yield
        finally:
            _skills_hub_http_client.reset(token)


class SkillsHubFetchBlocked(httpx.TransportError):
    """A hop was refused by URL safety, website policy, or the connect-time SSRF check.

    A transport error, so every caller's existing ``httpx.HTTPError`` handling covers it. An
    unresolvable host is not a refusal: it raises a retryable ``httpx.ConnectError``."""


_CREDENTIAL_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie"})


def _same_origin(a: str, b: str) -> bool:
    ua, ub = httpx.URL(a), httpx.URL(b)
    return (ua.scheme, ua.host, ua.port) == (ub.scheme, ub.host, ub.port)


def _hop_headers(headers: Optional[dict[str, str]], origin_url: str,
                 hop_url: str) -> Optional[dict[str, str]]:
    """Credentials stay on the origin: a cross-origin Location gets the plain headers only,
    so a GitHub token never rides a redirect to another host."""
    if not headers or _same_origin(origin_url, hop_url):
        return headers
    return {k: v for k, v in headers.items() if k.lower() not in _CREDENTIAL_HEADERS}


def _unresolvable(url: str) -> bool:
    from utils import url_safety

    try:
        host = url_safety._url_hostname(url)  # the name is_safe_url looked up
    except ValueError:
        return False  # malformed: an ordinary refusal, not a transient DNS failure
    if not host or host in url_safety._BLOCKED_HOSTNAMES:
        return False  # refused by name, so never retried as a DNS failure
    try:
        url_safety._getaddrinfo(host)
    except socket.gaierror:
        return True
    return False


def _check_hop(url: str) -> None:
    if not is_safe_url(url):
        # A name that does not resolve is refused too, but it is transient: surface it as a
        # retryable ConnectError, not as a policy refusal callers stop on.
        if _unresolvable(url):
            raise httpx.ConnectError(f"DNS resolution failed for {url}")
        logger.warning("Blocked unsafe Skills Hub URL: %s", url)
        raise SkillsHubFetchBlocked(f"unsafe URL: {url}")
    blocked = check_website_access(url)
    if blocked:
        logger.info("Blocked Skills Hub fetch for %s by rule %s", blocked["host"], blocked["rule"])
        raise SkillsHubFetchBlocked(f"blocked by website policy: {url}")


def _skills_hub_http_get(url: str, *, timeout: float = _DEFAULT_HTTP_TIMEOUT,
                         headers: Optional[dict[str, str]] = None,
                         params: Optional[dict[str, Any]] = None) -> httpx.Response:
    """GET with every redirect hop re-checked against URL safety and website policy.

    Each hop goes through the SSRF-safe client (the resolution pool when one is active).
    *params* apply to the first hop only; a redirect Location is already a full URL.
    Raises ``SkillsHubFetchBlocked`` for a refused hop and ``httpx.TooManyRedirects``
    past the hop limit; a 3xx without a Location is returned as is."""
    from utils.url_safety import SSRFConnectionBlocked

    current_url = url
    with skills_hub_http_session():  # one client for the whole chain, not one per hop
        for _ in range(_MAX_SKILL_FETCH_REDIRECTS + 1):
            _check_hop(current_url)
            try:
                resp = _ssrf_safe_http_get(current_url, timeout=timeout,
                                           headers=_hop_headers(headers, url, current_url), params=params)
            except SSRFConnectionBlocked as exc:
                if isinstance(exc.__cause__, socket.gaierror):
                    raise httpx.ConnectError(str(exc)) from exc
                raise SkillsHubFetchBlocked(str(exc)) from exc
            except (httpx.InvalidURL, UnicodeError) as exc:  # httpx builds next_request from Location
                raise SkillsHubFetchBlocked(f"malformed redirect target from {current_url}") from exc
            location = resp.headers.get("location") if resp.status_code in _REDIRECT_STATUS_CODES else None
            if not location:
                return resp
            try:
                current_url = urljoin(current_url, location)
            except ValueError as exc:  # e.g. Location: http://[ — refuse, never escape as ValueError
                raise SkillsHubFetchBlocked(f"malformed redirect target from {current_url}") from exc
            params = None
    logger.warning("Skills Hub fetch exceeded redirect limit for %s", url)
    raise httpx.TooManyRedirects(f"more than {_MAX_SKILL_FETCH_REDIRECTS} redirects from {url}")


def _ssrf_safe_http_get(url: str, *, timeout: float = _DEFAULT_HTTP_TIMEOUT,
                        headers: Optional[dict[str, str]] = None,
                        params: Optional[dict[str, Any]] = None) -> httpx.Response:
    """Fetch one URL with connect-time SSRF validation and no automatic redirects."""
    with skills_hub_http_session():
        client = _skills_hub_http_client.get()
        assert client is not None
        return client.get(url, timeout=timeout, headers=headers, params=params)


def _guarded_http_get(url: str, *, timeout: float = _DEFAULT_HTTP_TIMEOUT,
                      headers: Optional[dict[str, str]] = None) -> Optional[httpx.Response]:
    """``_skills_hub_http_get`` that answers None instead of raising on a refused hop or transport error."""
    try:
        return _skills_hub_http_get(url, timeout=timeout, headers=headers)
    except httpx.HTTPError as exc:
        logger.debug("Skills Hub fetch failed for %s: %s", url, exc)
        return None


@contextmanager
def _guarded_http_stream(
    url: str,
    *,
    params: Optional[dict[str, str]] = None,
    timeout: int = _DEFAULT_HTTP_TIMEOUT,
) -> Generator[Optional[httpx.Response], None, None]:
    """Stream one response with bounded, policy-checked redirects."""
    from utils.url_safety import SSRFConnectionBlocked, create_ssrf_safe_client

    current_url = url
    current_params = params
    response: Optional[httpx.Response] = None
    stack = ExitStack()

    try:
        for _ in range(_MAX_SKILL_FETCH_REDIRECTS + 1):
            if not is_safe_url(current_url):
                logger.warning("Blocked unsafe Skills Hub URL: %s", current_url)
                response = None
                break

            blocked = check_website_access(current_url)
            if blocked:
                logger.info(
                    "Blocked Skills Hub fetch for %s by rule %s",
                    blocked["host"],
                    blocked["rule"],
                )
                response = None
                break

            stack.close()
            stack = ExitStack()
            try:
                client = stack.enter_context(
                    create_ssrf_safe_client(timeout=timeout, follow_redirects=False)
                )
                response = stack.enter_context(
                    client.stream("GET", current_url, params=current_params)
                )
            except (SSRFConnectionBlocked, httpx.HTTPError) as exc:
                logger.debug("Skills Hub stream failed for %s: %s", current_url, exc)
                response = None
                break

            if response is None or response.status_code not in _REDIRECT_STATUS_CODES:
                break

            location = response.headers.get("location")
            if not location:
                response = None
                break
            current_url = urljoin(current_url, location)
            current_params = None
        else:
            logger.warning("Skills Hub fetch exceeded redirect limit for %s", url)
            response = None

        yield response
    finally:
        stack.close()
