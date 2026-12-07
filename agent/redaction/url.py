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

_AMBIGUOUS_PREFIX = "sk-"


def _reads_as_words(token: str) -> bool:
    """True when every separator-delimited chunk is a lowercase word or a number (``sk-hynix-
    earnings-2026-12-04``). Any chunk mixing letters and digits or carrying a capital is key
    material, so a key with separators inserted every few characters (``sk-proj-Zx9Qm2-Lp7Wv4-…``)
    or a UUID-bodied Langfuse key (``sk-lf-1b2c3d4e-…``) is still refused."""
    return all(chunk.isdigit() or (chunk.isalpha() and chunk.islower())
               for chunk in re.split(r"[^A-Za-z0-9]+", token) if chunk)


@functools.lru_cache(maxsize=4)
def _strict_matcher(patterns: tuple) -> re.Pattern[str]:
    return redact._compile_prefix_sub_matcher(list(patterns))


def _strict_patterns() -> tuple:
    """Every pattern but the built-in generic ``sk-`` one(s); plugin patterns always stay strict."""
    builtin = [p for p in redact._PREFIX_PATTERNS if not p.startswith(_AMBIGUOUS_PREFIX)]
    return tuple(builtin + redact._plugin_patterns())  # read at call time: plugins extend the set


def _is_word_slug(token: str) -> bool:
    if not token.startswith(_AMBIGUOUS_PREFIX) or not _reads_as_words(token):
        return False
    return _strict_matcher(_strict_patterns()).search(token) is None


def _form_carries_secret(url: str) -> bool:
    prefix_re = redact._PREFIX_RE  # read at call time: plugins can extend the pattern set
    try:
        parts = urlsplit(url)
    except ValueError:  # unparseable: judge the whole string the strict way
        return bool(prefix_re.search(url))
    userinfo, _, host = parts.netloc.rpartition("@")
    if any(prefix_re.search(p) for p in (userinfo, parts.query, parts.fragment)):
        return True
    return any(not _is_word_slug(m.group(1)) for m in prefix_re.finditer(host + parts.path))


def url_carries_secret(url: str) -> bool:
    """True when ``url`` (raw or percent-decoded, catching ``%2D`` tricks) embeds an API key or token.

    Shared by every tool that refuses secret-bearing URLs, so they agree on one rule."""
    return any(_form_carries_secret(form) for form in (url, unquote(url)))
