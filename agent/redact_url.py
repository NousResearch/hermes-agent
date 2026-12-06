"""Secret detection for URLs a tool is about to open (browser_navigate, web_extract).

``agent.redact._PREFIX_RE`` was built to mask key-shaped text, where an over-match costs a masked
word. As a URL blocklist an over-match refuses a public page: a news slug such as
``/sk-hynix-to-build-new-fab`` reads as an ``sk-`` key (#164266). Keys travel in the userinfo,
query and fragment, so those keep the full prefix check. In the host and path a prefix match blocks
only when its body looks like key material rather than words.
"""

import re
from urllib.parse import unquote, urlsplit

from agent import redact

# A separator-delimited chunk of 8+ chars mixing letters and digits is key material (a UUID-bodied
# ``sk-lf-…`` Langfuse key has no 16-char run for _is_opaque_prefixed_token); slug words and dates
# (``hynix``, ``2026``, ``q3``) are not.
_MIXED_CHUNK_RE = re.compile(r"(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[0-9])[A-Za-z0-9]{8,}")


def _is_key_material(token: str) -> bool:
    return redact._is_opaque_prefixed_token(token) or any(
        _MIXED_CHUNK_RE.fullmatch(chunk) for chunk in re.split(r"[^A-Za-z0-9]+", token)
    )


def _form_carries_secret(url: str) -> bool:
    prefix_re = redact._PREFIX_RE  # read at call time: plugins can extend the pattern set
    try:
        parts = urlsplit(url)
    except ValueError:  # unparseable: judge the whole string the strict way
        return bool(prefix_re.search(url))
    userinfo, _, host = parts.netloc.rpartition("@")
    if any(prefix_re.search(p) for p in (userinfo, parts.query, parts.fragment)):
        return True
    return any(_is_key_material(m.group(1)) for m in prefix_re.finditer(host + parts.path))


def url_carries_secret(url: str) -> bool:
    """True when ``url`` (raw or percent-decoded, catching ``%2D`` tricks) embeds an API key or token.

    Shared by every tool that refuses secret-bearing URLs, so they agree on one rule."""
    return any(_form_carries_secret(form) for form in (url, unquote(url)))
