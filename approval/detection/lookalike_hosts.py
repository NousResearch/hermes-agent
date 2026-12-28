"""Lookalike URL host names for :mod:`approval.detection.patterns`: Cyrillic or Greek letters posing as Latin ones.

Ordinary internationalized names (``bücher.example``, ``例え.jp``, ``почта.рф``) and their ``xn--``
spelling are not flagged: a rule that prompts for every one of them only teaches people to approve.
"""

import re
import unicodedata

LOOKALIKE_HOST_DESCRIPTION = "URL host name with lookalike letters from another alphabet (possible impersonation)"

# The host of ``scheme://user:password@host:port/...``. The shell ends the word at a quote, space or operator.
_URL_HOST_RE = re.compile(r"""://(?:[^\s/?#"'`\\<>|;&()]*@)?([^\s/?#"'`\\<>|;&():@]+)""")
# Prose touching a link (a commit message: ``https://example.com—описание``, ``**https://example.com**пример``)
# is not part of its last label: anything but letters, digits, ``_``, ``-`` and combining accents.
_PROSE_PUNCTUATION_RE = re.compile(r"[^\w\u0300-\u036f-]")
# A top-level domain has no ``_`` either; the detector writes one for an escaped quote or backtick.
_TOP_LEVEL_END_RE = re.compile(r"[^\w\u0300-\u036f-]|_")
_MAX_DNS_LABEL = 63
_CYRILLIC_RE = re.compile(r"[\u0400-\u052f\u1c80-\u1c8f\u2de0-\u2dff\ua640-\ua69f]")
_GREEK_RE = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
_LATIN_RE = re.compile(r"[a-z\u00df-\u024f\u1e00-\u1eff]")
# Lower-case letters most fonts draw like a Latin letter: Cyrillic а с ԁ е һ і ј ӏ о р ԛ ѕ ѵ ԝ х у, Greek α ι κ ν ο ρ υ.
_CYRILLIC_LOOKALIKES = frozenset("\u0430\u0441\u0501\u0435\u04bb\u0456\u0458\u04cf\u043e\u0440\u051b\u0455\u0475\u051d\u0445\u0443")
_GREEK_LOOKALIKES = frozenset("\u03b1\u03b9\u03ba\u03bd\u03bf\u03c1\u03c5")


def _decoded_label(label: str) -> str:
    """The letters a browser or resolver reads for *label*; an invalid ``xn--`` label stays as typed.
    So does one too long for DNS: decoding takes quadratic time."""
    if not label.startswith("xn--") or len(label) > _MAX_DNS_LABEL:
        return label
    try:
        return unicodedata.normalize("NFKC", label[4:].encode("ascii").decode("punycode")).lower()
    except UnicodeError:
        return label


def _is_lookalike(host: str) -> bool:
    *names, last = [name for name in re.split(r"[.\u3002]", unicodedata.normalize("NFKC", host).lower()) if name] or [""]
    top_level = _decoded_label(_TOP_LEVEL_END_RE.split(last)[0])
    for label in [part for name in names for part in _PROSE_PUNCTUATION_RE.split(_decoded_label(name))] + [top_level]:
        cyrillic, greek = _CYRILLIC_RE.search(label), _GREEK_RE.search(label)
        if not cyrillic and not greek:
            continue
        if (cyrillic and greek) or _LATIN_RE.search(label):
            return True  # one label mixes alphabets that share letter shapes
        # A label written only in lookalikes reads as a Latin word, unless its top-level domain
        # is in the same alphabet (``сосо.рф``).
        alphabet, lookalikes = (_CYRILLIC_RE, _CYRILLIC_LOOKALIKES) if cyrillic else (_GREEK_RE, _GREEK_LOOKALIKES)
        letters = {ch for ch in label if ch.isalpha()}
        if letters <= lookalikes and not alphabet.search(top_level):
            return True
    return False


class LookalikeHostMatcher:
    """``search`` returns the first URL host in the text that imitates a Latin-script name."""

    def search(self, text: str) -> re.Match[str] | None:
        return next((match for match in _URL_HOST_RE.finditer(text) if _is_lookalike(match.group(1))), None)
