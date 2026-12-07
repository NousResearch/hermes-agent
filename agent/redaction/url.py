"""Secret detection for URLs a tool is about to open (browser_navigate, web_extract).

``agent.redact._PREFIX_RE`` was built to mask key-shaped text, where an over-match costs a masked
word. As a URL blocklist an over-match refuses a public page: a news slug such as
``/sk-hynix-to-build-new-fab`` reads as an ``sk-`` key (#164266). Keys travel in the userinfo,
query and fragment, so those keep the full prefix check. In the host and path a prefix match blocks
unless its body reads as words (lowercase words and numbers only).
"""

import re
from urllib.parse import unquote, urlsplit

from agent import redact

# Google OAuth prefixes are distinctive however their base64url body is split (as in
# ``redact._is_glued_identifier``), so they never take the word exception.
_STRICT_PREFIXES = ("GOCSPX-", "ya29.", "1//0")


def _reads_as_words(token: str) -> bool:
    """True when every separator-delimited chunk is a lowercase word or a number (``sk-hynix-
    earnings-2026-12-04``). Any chunk mixing letters and digits or carrying a capital is key
    material, so a key with separators inserted every few characters (``sk-proj-Zx9Qm2-Lp7Wv4-…``)
    or a UUID-bodied Langfuse key (``sk-lf-1b2c3d4e-…``) is still refused."""
    if token.startswith(_STRICT_PREFIXES):
        return False
    return all(chunk.isdigit() or (chunk.isalpha() and chunk.islower())
               for chunk in re.split(r"[^A-Za-z0-9]+", token) if chunk)


def _form_carries_secret(url: str) -> bool:
    prefix_re = redact._PREFIX_RE  # read at call time: plugins can extend the pattern set
    try:
        parts = urlsplit(url)
    except ValueError:  # unparseable: judge the whole string the strict way
        return bool(prefix_re.search(url))
    userinfo, _, host = parts.netloc.rpartition("@")
    if any(prefix_re.search(p) for p in (userinfo, parts.query, parts.fragment)):
        return True
    return any(not _reads_as_words(m.group(1)) for m in prefix_re.finditer(host + parts.path))


def url_carries_secret(url: str) -> bool:
    """True when ``url`` (raw or percent-decoded, catching ``%2D`` tricks) embeds an API key or token.

    Shared by every tool that refuses secret-bearing URLs, so they agree on one rule."""
    return any(_form_carries_secret(form) for form in (url, unquote(url)))
