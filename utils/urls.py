"""Base URLs: hostname, path and origin of a provider base URL, and domain matching; web addresses in prose."""

import re
from typing import Callable
from urllib.parse import urlparse

# An address in running text, without ``*``, and never ending on a marker or closing punctuation: the
# end of ``**https://x.y/z**`` or ``_see https://x.y/z_.`` belongs to the sentence. Group 2 is a ``__`` that
# closes one the address opened itself (``#object.__init__``).
_PROSE_URL_RE = re.compile(r"(https?://[a-z0-9_.~:/?#@!$&'+,;=%-]*[a-z0-9/#@$&+=%-])(__)?", re.IGNORECASE | re.ASCII)
_OPEN_DUNDER_RE = re.compile(r"(?<![a-z0-9_])__[a-z0-9]+(?:_[a-z0-9]+)*$", re.IGNORECASE | re.ASCII)


def _parse_base_url(base_url: str):
    """``urlparse`` that tolerates a bare ``host[:port][/path]`` (no scheme)."""
    raw = (base_url or "").strip()
    return urlparse(raw if "://" in raw else f"//{raw}") if raw else None


def _hostname_of(parsed) -> str:
    return (parsed.hostname or "").lower().rstrip(".") if parsed else ""


def base_url_hostname(base_url: str) -> str:
    """Lowercased hostname for a base URL, or ``""`` if absent.

    Compare exact hostnames against provider hosts instead of substring-matching the raw URL:
    ``https://api.openai.com.example/v1`` or ``https://proxy.test/api.openai.com/v1`` would
    otherwise pass as native endpoints and mis-route api_mode and auth.
    """
    return _hostname_of(_parse_base_url(base_url))


def base_url_path(base_url: str) -> str:
    """Lowercased URL path without the trailing slash (``""`` for a bare host); same scheme
    tolerance as :func:`base_url_hostname` so host and path checks agree on one URL."""
    parsed = _parse_base_url(base_url)
    return (parsed.path if parsed else "").lower().rstrip("/")


def base_url_origin(base_url: str) -> tuple[str, str, int]:
    """``(scheme, hostname, effective_port)`` for a base URL; ``("", "", 0)`` on no host/bad port.

    Origin, not just host: ``https://h`` vs ``http://h`` and two ports on one host are different
    trust boundaries, so handing a bearer secret to a new URL must compare all three — hostname
    alone would authorise an HTTPS→HTTP downgrade. Port defaults to 443/80 so ``https://h``
    equals ``https://h:443``.
    """
    parsed = _parse_base_url(base_url)
    hostname = _hostname_of(parsed)
    if not hostname:
        return ("", "", 0)
    scheme = (parsed.scheme or "").lower()
    try:
        port = parsed.port
    except ValueError:  # out-of-range or non-numeric port — not a usable origin
        return ("", "", 0)
    return (scheme, hostname, {"https": 443, "http": 80}.get(scheme, 0) if port is None else port)


def same_base_url_origin(a: str, b: str) -> bool:
    """True when both URLs parse to one origin, so a credential stored for *a* may go to *b*.

    Hostnames are compared literally: ``localhost`` and ``127.0.0.1`` are different origins.
    """
    origin = base_url_origin(a)
    return bool(origin[1]) and origin == base_url_origin(b)


def base_url_host_matches(base_url: str, domain: str) -> bool:
    """True when the base URL's hostname is ``domain`` or a subdomain.

    Safer than ``domain in base_url`` (``evil.com/moonshot.ai`` / ``moonshot.ai.evil`` must not
    match). Accepts bare hosts, full URLs, and URLs with paths.
    """
    hostname = base_url_hostname(base_url)
    domain = (domain or "").strip().lower().rstrip(".")
    return bool(hostname and domain) and (hostname == domain or hostname.endswith("." + domain))


def _address_and_rest(match: re.Match[str]) -> tuple[str, str]:
    """The address of a ``_PROSE_URL_RE`` match, and a ``__`` after it that belongs to the sentence."""
    url, dunder = match[1], match[2] or ""
    return (url + dunder, "") if dunder and _OPEN_DUNDER_RE.search(url) else (url, dunder)


def mask_urls(text: str) -> tuple[str, Callable[[str], str]]:
    """Swap each http(s) address in *text* for a token no Markdown rule matches; the callable puts them back.

    ``_`` and ``~`` are ordinary characters of an address: a rule that reads ``/__init__.py`` as bold breaks
    the link. The token ends with a letter, as most addresses do, for the rules that look at what a marker follows.
    """
    tag = "\x00URL"
    while tag in text:
        tag += "L"
    urls: list[str] = []

    def mask(match: re.Match[str]) -> str:
        url, dunder = _address_and_rest(match)
        urls.append(url)
        return f"{tag}{len(urls) - 1}\x00L{dunder}"

    masked = _PROSE_URL_RE.sub(mask, text)
    return masked, lambda out: re.sub(f"{tag}(\\d+)\x00L", lambda m: urls[int(m[1])], out)


def blank_urls(text: str) -> str:
    """*text* with every address overwritten by as many letters, for a scan that reports positions."""
    def blank(match: re.Match[str]) -> str:
        url, dunder = _address_and_rest(match)
        return "x" * len(url) + dunder

    return _PROSE_URL_RE.sub(blank, text)
