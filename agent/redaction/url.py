"""Secret detection for URLs a tool is about to open (browser_navigate, web_extract).

``agent.redact._PREFIX_RE`` was built to mask key-shaped text, where an over-match costs a masked
word. As a URL blocklist an over-match refuses a public page: a news slug such as
``/sk-hynix-to-build-new-fab`` reads as an ``sk-`` key (#164266). Keys travel in the userinfo,
query and fragment, so those keep the full prefix check. In the host and path only a match of
the built-in generic ``sk-`` pattern, whose body admits separated lowercase words, can pass: its
body must read as words and hold no match of any other pattern (built-in or plugin-registered,
glued by ``-``/``_`` included). Every other pattern blocks wherever it matches, as before.
"""

import functools
import re
from urllib.parse import unquote, urlsplit

from agent import redact

_WORD_CHUNK_RE = re.compile(r"[a-z]{1,20}|[0-9]{1,4}")


def _reads_as_words(token: str) -> bool:
    """True when the body after ``sk-`` is two or more separated chunks, each a lowercase word
    (<= 20 letters) or a short number (<= 4 digits), at least one of them a word
    (``sk-hynix-earnings-2026-12-04``). A separator-free run (``sk-xlyzwqpkmj``,
    ``sk-123456789012``), a chunk mixing letters and digits or carrying a capital
    (``sk-proj-Zx9Qm2-Lp7Wv4-…``, the UUID-bodied ``sk-lf-1b2c3d4e-…``) and an all-number body
    (``sk-1234-5678-9012-3456``) are key material."""
    chunks = [c for c in re.split(r"[-_.]", token[3:]) if c]
    return (len(chunks) >= 2 and any(c.isalpha() for c in chunks)
            and all(_WORD_CHUNK_RE.fullmatch(c) for c in chunks))


@functools.lru_cache(maxsize=4)
def _strict_matcher(patterns: tuple) -> re.Pattern[str]:
    return redact._compile_prefix_sub_matcher(list(patterns))


def _strict_patterns() -> tuple:
    """Every pattern but the built-in generic ``sk-`` one (by identity, so a new ``sk-…`` family
    pattern stays strict); plugin patterns always stay strict."""
    builtin = [p for p in redact._PREFIX_PATTERNS if p != redact._GENERIC_SK_PATTERN]
    return tuple(builtin + redact._plugin_patterns())  # read at call time: plugins extend the set


def _is_word_slug(target: str, match: re.Match) -> bool:
    """``match`` is the generic ``sk-`` pattern's, reads as words, and no other pattern matches
    over it. Strict patterns run on the whole component, so their lookarounds see real context."""
    token = match.group(1)
    if not re.fullmatch(redact._GENERIC_SK_PATTERN, token) or not _reads_as_words(token):
        return False
    strict = next(_strict_matcher(_strict_patterns()).finditer(target, match.start()), None)
    return strict is None or strict.start() >= match.end()


def _form_carries_secret(url: str) -> bool:
    prefix_re = redact._PREFIX_RE  # read at call time: plugins can extend the pattern set
    try:
        parts = urlsplit(url)
    except ValueError:  # unparseable: judge the whole string the strict way
        return bool(prefix_re.search(url))
    userinfo, _, host = parts.netloc.rpartition("@")
    if any(prefix_re.search(p) for p in (userinfo, parts.query, parts.fragment)):
        return True
    target = host + parts.path
    return any(not _is_word_slug(target, m) for m in prefix_re.finditer(target))


def url_carries_secret(url: str) -> bool:
    """True when ``url`` (raw or percent-decoded, catching ``%2D`` tricks) embeds an API key or token.

    Shared by every tool that refuses secret-bearing URLs, so they agree on one rule."""
    return any(_form_carries_secret(form) for form in (url, unquote(url)))
