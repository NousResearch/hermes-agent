"""Secret detection for URLs a tool is about to open (browser_navigate, web_extract) and for web
search queries (``query_carries_secret``).

``agent.redact._PREFIX_RE`` was built to mask key-shaped text, where an over-match costs a masked
word. As a URL blocklist an over-match refuses a public page: a news slug such as
``/sk-hynix-to-build-new-fab`` reads as an ``sk-`` key (#164266). The guard runs main's check on
the whole URL string (scheme, userinfo, host, port, query and fragment included) and excuses
exactly one kind of match: one of the built-in generic ``sk-`` pattern that sits inside a single
path segment (it crosses no ``/``, and a ``.`` only for one trailing file extension), whose body
reads as separated lowercase words, overlaps no match of any other pattern (built-in or
plugin-registered, glued by ``-``/``_`` included) and carries no secret value the active profile
holds (see ``_HeldSecrets``). Every other match blocks, as before.
"""

import bisect
import functools
import os
import re
from pathlib import Path
from urllib.parse import unquote

from agent import redact
from agent import redact_secret_sources as _sources
from agent import redact_vault_values as _vault
from agent import secret_scope
from hermes_cli.profile_env import load_env_file

# ``scheme://authority`` (group 1) then the path: the authority ends at ``/``, ``?`` or
# ``#`` (urlsplit's split, which reads a ``\`` as authority so ``…\@host`` counts as userinfo) and
# the path ends at ``?`` or ``#``. A URL without this shape gets no exception.
_URL_HEAD_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://([^/?#]*)[^?#]*")
_WORD_CHUNK_RE = re.compile(r"[a-z]{2,20}|[0-9]{2,4}")
_SEPARATORS_RE = re.compile(r"[-_.]")
_EXTENSION_RE = re.compile(r"[a-z0-9]{1,5}")
# A held value shorter than this (after separators are dropped) is too common a string to match on.
_MIN_HELD_CHARS = 8
# A longer held value matches on any run of this many of its chars, so a slug carrying only part of
# a key (the rest sent in another segment or request) still refuses.
_HELD_WINDOW = 12
# A run of 8+ chars mixing letters and digits: a UUID-bodied key or a short random body, not a name.
_MIXED_RUN_RE = re.compile(r"(?<![A-Za-z0-9])(?=[A-Za-z]*[0-9])(?=[0-9]*[A-Za-z])[A-Za-z0-9]{8,}")
# A letters-only run spelled as camelCase words (``setSocketDescription``): each word after the first is
# a capital plus lowercase letters with a vowel among them, which random mixed-case letters rarely are.
# The vowel test is one lookahead: as alternatives, a capital vowel matched twice and doubled the work.
_CAMEL_WORDS_RE = re.compile(r"[a-z]*(?:(?=[AEIOUY]|[A-Z][a-z]*[aeiouy])[A-Z][a-z]+)+")
# Distinctive on the prefix alone, as in ``redact._is_glued_identifier``.
_GOOGLE_OAUTH_PREFIXES = ("GOCSPX-", "ya29.", "1//0")


def _reads_as_words(token: str) -> bool:
    """True when the body after ``sk-`` is two or more separated chunks, each a lowercase word
    (2-20 letters) or a short number (2-4 digits), at least one of them a word of 3+ letters
    (``sk-hynix-earnings-2026-12-04``). A separator-free run (``sk-xlyzwqpkmj``,
    ``sk-123456789012``), a chunk mixing letters and digits or carrying a capital
    (``sk-proj-Zx9Qm2-Lp7Wv4-…``, the UUID-bodied ``sk-lf-1b2c3d4e-…``), an all-number body
    (``sk-1234-5678-9012-3456``) and one-character chunks (a lowercase key dashed apart per
    character or at every letter/digit switch, ``sk-9-f-8-e-…``) are key material. A key a user
    chose to spell as words (a custom proxy key) still reads as a slug; ``_HeldSecrets`` refuses it
    when the profile holds that key."""
    chunks = [c for c in re.split(r"[-_.]", token[3:]) if c]
    return (len(chunks) >= 2 and any(len(c) >= 3 and c.isalpha() for c in chunks)
            and all(_WORD_CHUNK_RE.fullmatch(c) for c in chunks))


def _slug_body(token: str, after: str) -> bool:
    """True when ``token`` is a word slug confined to one path segment: no ``.`` at all, or one
    trailing file extension (``….html``, 1-5 lowercase letters/digits) that ends the segment."""
    base, dot, ext = token.rpartition(".")
    if not dot:
        return _reads_as_words(token)
    return ("." not in base and after in ("", "/", "?", "#")
            and _EXTENSION_RE.fullmatch(ext) is not None and _reads_as_words(base))


def _fold(text: str) -> str:
    return _SEPARATORS_RE.sub("", text).casefold()


def _env_items() -> list[tuple[str, str]]:
    """Every ``(name, value)`` the active profile's env sources hold: the bound secret scope, the
    profile's own ``.env`` (cached by ``load_env_file``), and ``os.environ`` only when the task runs
    for the process's own profile (a routed task must never see the launch profile's values).
    Sources are concatenated, never merged by name: a managed ``.env`` the startup loader applied to
    ``os.environ`` holds a different value under the same name than the profile ``.env``, and
    ``get_secret`` can return either, so both are held."""
    from hermes_constants import get_hermes_home

    own = [] if secret_scope.serves_routed_profile() else list(os.environ.items())
    return [*own, *load_env_file(Path(get_hermes_home()) / ".env").items(),
            *(secret_scope.current_secret_scope() or {}).items()]


class _HeldSecrets:
    """The secret values the active profile holds, folded (separators dropped, case-folded): the
    vault and secret-source exact-value registries the redactor scrubs, plus env values that
    registry's own predicate would register (secret-named or credential-shaped). Built on first
    use, once per guarded URL, so a URL with no excusable slug never reads them."""

    def __init__(self) -> None:
        self._built = False
        self._short: tuple[str, ...] = ()
        self._windows: frozenset[str] = frozenset()

    def _build(self) -> None:
        from hermes_constants import hermes_home_key

        raw = [*_vault.vault_values(_vault.vault_scope()), *_sources.secret_source_values(hermes_home_key())]
        raw += [v for k, v in _env_items() if isinstance(v, str) and _sources._worth_registering(k, v)]
        folded = {f for f in map(_fold, raw) if len(f) >= _MIN_HELD_CHARS}
        self._short = tuple(f for f in folded if len(f) < _HELD_WINDOW)
        self._windows = frozenset(f[i:i + _HELD_WINDOW] for f in folded if len(f) >= _HELD_WINDOW
                                  for i in range(len(f) - _HELD_WINDOW + 1))
        self._built = True

    def found_in(self, token: str) -> bool:
        """True when ``token`` carries a held value (or a 12-char run of a longer one)."""
        if not self._built:
            self._build()
        text = _fold(token)
        return (any(v in text for v in self._short)
                or any(text[i:i + _HELD_WINDOW] in self._windows for i in range(len(text) - _HELD_WINDOW + 1)))


@functools.lru_cache(maxsize=4)
def _strict_matchers(patterns: tuple) -> tuple[re.Pattern[str], dict[str, tuple[re.Pattern[str], ...]]]:
    """A zero-width matcher at every position a strict pattern match begins (group 1 = that
    match), so one scan finds matches nested inside or overlapping one another, plus each pattern
    compiled alone and grouped by its literal first char. The alternation reports only the first
    pattern matching at a start, so a shorter one would hide a longer one there; re-matching that
    start's group alone yields the furthest end."""
    alone: dict[str, list[re.Pattern[str]]] = {}
    for pattern in patterns:
        alone.setdefault(pattern[0], []).append(redact._compile_prefix_sub_matcher([pattern]))
    starts = re.compile(f"(?=({redact._compile_prefix_sub_matcher(list(patterns)).pattern}))")
    return starts, {c: tuple(group) for c, group in alone.items()}


def _strict_patterns() -> tuple:
    """Every pattern but the built-in generic ``sk-`` one (by identity, so a new ``sk-…`` family
    pattern stays strict); plugin patterns always stay strict."""
    builtin = [p for p in redact._PREFIX_PATTERNS if p != redact._GENERIC_SK_PATTERN]
    return tuple(builtin + redact._plugin_patterns())  # read at call time: plugins extend the set


def _form_carries_secret(url: str, held: _HeldSecrets) -> bool:
    matches = list(redact._PREFIX_RE.finditer(url))  # read at call time: plugins extend the set
    if not matches:
        return False
    head = _URL_HEAD_RE.match(url)
    if head is None:
        return True
    lo, hi = head.end(1), head.end()  # path start, path end
    # One scan over the original string, so plugin lookarounds see the real context.
    # Starts come out ascending; reach[i] is the furthest end among the first i + 1 matches, so
    # one bisect answers "does any strict match overlap this one" however long a glued match is.
    starts, reach = [], []
    scan, alone = _strict_matchers(_strict_patterns())
    for sm in scan.finditer(url):
        start = sm.start(1)
        ends = (m.end(1) for m in (p.match(url, start) for p in alone.get(url[start], ())) if m)
        starts.append(start)
        reach.append(max(sm.end(1), *ends, reach[-1] if reach else 0))

    def excused(m: re.Match) -> bool:
        token = m.group(1)
        if not (lo <= m.start(1) and m.end(1) <= hi and _slug_body(token, url[m.end(1):m.end(1) + 1])
                and re.fullmatch(redact._GENERIC_SK_PATTERN, token)):
            return False
        before_end = bisect.bisect_left(starts, m.end(1))
        return (before_end == 0 or reach[before_end - 1] <= m.start(1)) and not held.found_in(token)

    return not all(excused(m) for m in matches)


def url_carries_secret(url: str) -> bool:
    """True when ``url`` (raw or percent-decoded, catching ``%2D`` tricks) embeds an API key or token.

    Shared by every tool that refuses secret-bearing URLs, so they agree on one rule."""
    held = _HeldSecrets()
    return any(_form_carries_secret(form, held) for form in (url, unquote(url)))


def _has_random_run(token: str) -> bool:
    """The redactor's opaque-body test, minus runs that read as camelCase words."""
    return any(redact._is_opaque_prefixed_token(run) and not _CAMEL_WORDS_RE.fullmatch(run)
               for run in redact._LONG_ALNUM_RUN_RE.findall(token))


def _query_form_carries_secret(query: str, held: _HeldSecrets) -> bool:
    # Matchers are read at call time: plugins extend the set.
    plugins = redact._plugin_patterns()
    if plugins and redact._compile_prefix_matcher(plugins).search(query):
        return True
    alone = [m.group(1) for m in redact._PREFIX_RE.finditer(query)]
    # Also keys glued to a name by ``-``/``_``. A short mixed run is no evidence there: product and
    # package names (``linux-sk-hynix-m15x-abc12345``) carry one. Scanned on top of ``alone``, since a
    # glued name can swallow a key that starts after a ``.`` inside it.
    glued = [m.group(1) for m in redact._PREFIX_SUB_RE.finditer(query)]
    return (any(_MIXED_RUN_RE.search(t) for t in alone)
            or any(t.startswith(_GOOGLE_OAUTH_PREFIXES) or _has_random_run(t) or held.found_in(t)
                   for t in (*alone, *glued)))


def query_carries_secret(query: str) -> bool:
    """True when a web search query embeds an API key or token.

    A query is free text, where kernel symbols (``sk_stream_alloc_skb``), package names
    (``pypi-attestation-models``) and product names (``sk-hynix-m15x``) also start like a key. So
    a prefix match counts only when its body looks random, it carries a value the active profile
    holds, or its format is distinctive by itself (Google OAuth, plugin-registered). The
    percent-decoded query is checked too, for text copied from a URL (``Bearer%20<key>``)."""
    held = _HeldSecrets()
    return any(_query_form_carries_secret(form, held) for form in (query, unquote(query)))
