"""Lookalike URL host names for :mod:`approval.detection.patterns`: Cyrillic or Greek letters posing as Latin ones.

Ordinary internationalized names (``bücher.example``, ``例え.jp``, ``почта.рф``) and their ``xn--``
spelling are not flagged: a rule that prompts for every one of them only teaches people to approve.
"""

import re
import unicodedata

from approval.detection.parser_budget import _scan_shell

LOOKALIKE_HOST_DESCRIPTION = "URL host name with lookalike letters from another alphabet (possible impersonation)"

# The host of ``scheme://user:password@host:port/...``. The shell ends the word at a quote, space or operator.
_URL_HOST_RE = re.compile(r"""://(?:[^\s/?#"'`\\<>|;&()]*@)?([^\s/?#"'`\\<>|;&():@]+)""")
# The same in one word as the program receives it, where a separator in the password is literal text.
_WORD_HOST_RE = re.compile(r"""://(?:[^\s/?#"'`\\<>]*@)?([^\s/?#"'`\\<>|;&():@]+)""")
_WORD_BREAKS = frozenset(" \t\r\n;&|()<>")
# Prose touching a link (a commit message: ``https://example.com—описание``, ``**https://example.com**пример``)
# is not part of the label it touches: anything but letters, digits, ``_``, ``-`` and combining accents.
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
    # No name can be registered with such punctuation in it: only the part before it counts, and the labels after it.
    for label in [_decoded_label(_PROSE_PUNCTUATION_RE.split(name)[0]) for name in names] + [top_level]:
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


def _joined_words(command: str, start: int, end: int) -> list[str]:
    """The words of the script ``command[start:end]`` as the shell joins them: quotes removed, and a command
    substitution dropped, since its output is unknown (``p$(true)ay`` runs as ``pay``). A substitution's own
    words are listed too."""
    words: list[str] = []
    nested: list[str] = []
    word: list[str] = []
    for kind, i, j, quote in _scan_shell(command, start, end, subst="uq", comments=True):
        if kind == "char" and quote is None and command[i] in _WORD_BREAKS:
            words.append("".join(word))
            word.clear()
        elif kind == "char":
            word.append(command[i])
        elif kind == "esc" and command[i + 1] != "\n":
            word.append(command[i:j] if quote and command[i + 1] not in '$`"\\' else command[i + 1])
        elif kind == "subst":
            nested += _joined_words(command, i + (1 if command[i] == "`" else 2), j - 1)
    return [*words, "".join(word), *nested]


def joined_url_host_variant(command: str) -> str:
    """The lookalike URL hosts that only show once the shell has joined the pieces of a word
    (``https://p'а'y.test``) or that follow a quoted password with a separator in it, one URL per line;
    ``""`` when there is none, so no other command gains a detection variant."""
    if not any(ch in command for ch in "'\"`$"):
        return ""
    hosts = [match.group(1) for word in _joined_words(command, 0, len(command))
             for match in _WORD_HOST_RE.finditer(unicodedata.normalize("NFKC", word))]
    return "\n".join(f"https://{host}" for host in hosts if _is_lookalike(host))


class LookalikeHostMatcher:
    """``search`` returns the first URL host in the text that imitates a Latin-script name."""

    def search(self, text: str) -> re.Match[str] | None:
        return next((match for match in _URL_HOST_RE.finditer(text) if _is_lookalike(match.group(1))), None)
