"""Secret detection for URLs a tool is about to open (browser_navigate, web_extract).

``agent.redact._PREFIX_RE`` was built to mask key-shaped text, where an over-match costs a masked
word. As a URL blocklist an over-match refuses a public page: a news slug such as
``/sk-hynix-to-build-new-fab`` reads as an ``sk-`` key (#164266). The guard runs main's check on
the whole URL string (scheme, userinfo, query and fragment included) and excuses exactly one kind
of match: one of the built-in generic ``sk-`` pattern, inside the host or path, whose body reads
as separated lowercase words and overlaps no match of any other pattern (built-in or
plugin-registered, glued by ``-``/``_`` included). Every other match blocks, as before.
"""

import bisect
import functools
import re
from urllib.parse import unquote

from agent import redact

# The host and path of ``scheme://[userinfo@]host/path``: the authority ends at ``/``, ``?`` or
# ``#`` (urlsplit's split, which reads a ``\`` as authority so ``…\@host`` counts as userinfo) and
# the path ends at ``?`` or ``#``. A URL without this shape gets no exception.
_URL_HEAD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://([^/?#]*)[^?#]*")
_WORD_CHUNK_RE = re.compile(r"[a-z]{2,20}|[0-9]{2,4}")


def _reads_as_words(token: str) -> bool:
    """True when the body after ``sk-`` is two or more separated chunks, each a lowercase word
    (2-20 letters) or a short number (2-4 digits), at least one of them a word of 3+ letters
    (``sk-hynix-earnings-2026-12-04``). A separator-free run (``sk-xlyzwqpkmj``,
    ``sk-123456789012``), a chunk mixing letters and digits or carrying a capital
    (``sk-proj-Zx9Qm2-Lp7Wv4-…``, the UUID-bodied ``sk-lf-1b2c3d4e-…``), an all-number body
    (``sk-1234-5678-9012-3456``) and one-character chunks (a lowercase key dashed apart per
    character or at every letter/digit switch, ``sk-9-f-8-e-…``) are key material. A key a user
    chose to spell as words (a custom proxy key) still reads as a slug: the accepted trade-off."""
    chunks = [c for c in re.split(r"[-_.]", token[3:]) if c]
    return (len(chunks) >= 2 and any(len(c) >= 3 and c.isalpha() for c in chunks)
            and all(_WORD_CHUNK_RE.fullmatch(c) for c in chunks))


@functools.lru_cache(maxsize=4)
def _strict_starts_matcher(patterns: tuple) -> re.Pattern[str]:
    """Zero-width matcher at every position a strict pattern match begins (group 1 = that match),
    so one scan finds matches nested inside or overlapping one another."""
    return re.compile(f"(?=({redact._compile_prefix_sub_matcher(list(patterns)).pattern}))")


def _strict_patterns() -> tuple:
    """Every pattern but the built-in generic ``sk-`` one (by identity, so a new ``sk-…`` family
    pattern stays strict); plugin patterns always stay strict."""
    builtin = [p for p in redact._PREFIX_PATTERNS if p != redact._GENERIC_SK_PATTERN]
    return tuple(builtin + redact._plugin_patterns())  # read at call time: plugins extend the set


def _form_carries_secret(url: str) -> bool:
    matches = list(redact._PREFIX_RE.finditer(url))  # read at call time: plugins extend the set
    if not matches:
        return False
    head = _URL_HEAD_RE.match(url)
    if head is None:
        return True
    lo, hi = head.start(1) + head.group(1).rfind("@") + 1, head.end()  # host start, path end
    # One scan over the original string, so plugin lookarounds see the real context.
    # Starts come out ascending; reach[i] is the furthest end among the first i + 1 matches, so
    # one bisect answers "does any strict match overlap this one" however long a glued match is.
    starts, reach = [], []
    for sm in _strict_starts_matcher(_strict_patterns()).finditer(url):
        starts.append(sm.start(1))
        reach.append(max(sm.end(1), reach[-1] if reach else 0))

    def excused(m: re.Match) -> bool:
        token = m.group(1)
        if not (lo <= m.start(1) and m.end(1) <= hi and re.fullmatch(redact._GENERIC_SK_PATTERN, token)
                and _reads_as_words(token)):
            return False
        before_end = bisect.bisect_left(starts, m.end(1))
        return before_end == 0 or reach[before_end - 1] <= m.start(1)

    return not all(excused(m) for m in matches)


def url_carries_secret(url: str) -> bool:
    """True when ``url`` (raw or percent-decoded, catching ``%2D`` tricks) embeds an API key or token.

    Shared by every tool that refuses secret-bearing URLs, so they agree on one rule."""
    return any(_form_carries_secret(form) for form in (url, unquote(url)))
