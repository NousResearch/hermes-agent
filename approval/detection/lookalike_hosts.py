"""Lookalike URL host names for :mod:`approval.detection.patterns`: Cyrillic or Greek letters posing as Latin ones.

Ordinary internationalized names (``bücher.example``, ``例え.jp``, ``почта.рф``) and their ``xn--``
spelling are not flagged: a rule that prompts for every one of them only teaches people to approve.
"""

import re
import unicodedata
from collections.abc import Iterator

from approval.detection.fetch_exec import runs_file_written_by_cat
from approval.detection.parser_budget import _scan_backtick_end, _scan_shell
from approval.detection.quoted_newlines import _heredoc_bodies

LOOKALIKE_HOST_DESCRIPTION = "URL host name with lookalike letters from another alphabet (possible impersonation)"

# The host of ``scheme://user:password@host:port/...``. The shell ends the word at a quote, space or operator.
_URL_HOST_RE = re.compile(r"""://(?:[^\s/?#"'`\\<>|;&()]*@)?([^\s/?#"'`\\<>|;&():@]+)""")
# The same in one word as the program receives it, where a separator in the password is literal text.
_WORD_HOST_RE = re.compile(r"""://(?:[^\s/?#"'`\\<>]*@)?([^\s/?#"'`\\<>|;&():@]+)""")
_WORD_BREAKS = frozenset(" \t\r\n;&|()<>")
# Prose touching a link (a commit message: ``https://example.com—описание``, ``**https://example.com**пример``)
# is not part of the label it touches: anything but letters, digits, ``-`` and combining marks. The detector
# writes ``_`` for an escaped quote or backtick, and no registered name has one.
_LABEL_END_RE = re.compile(r"[^\w-]|_")
# IDNA drops these from a name before it is looked up: a soft hyphen, joiners, variation selectors.
_IDNA_IGNORED_RE = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200d\u2060-\u2064\u206a-\u206f\ufe00-\ufe0f\ufeff"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0100-\U000e01ef]")
# A heredoc fed to a shell or written to a script: its body is shell code, any other body is text.
_SCRIPT_HEREDOC_RE = re.compile(r"\b(?:ba|da|z|k|a|c|tc|fi|s)?sh\b")
_CAT_RE = re.compile(r"\bcat\b")
_LIST_OPERATOR_RE = re.compile(r"&&|\|\||;")
_LIVE_SUBSTITUTION_RE = re.compile(r"\\.|\$\(|`", re.DOTALL)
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


def _registrable_part(label: str) -> str:
    """*label* up to the first character that no registered name has."""
    end = next((match.start() for match in _LABEL_END_RE.finditer(label)
                if not unicodedata.category(match.group()).startswith("M")), None)
    return label[:end]


def _is_lookalike(host: str) -> bool:
    name = _IDNA_IGNORED_RE.sub("", unicodedata.normalize("NFKC", host)).lower()
    labels = [label for label in re.split(r"[.\u3002]", name) if label]
    top_level = ""  # of the labels still to come, read from the right
    for position, typed in enumerate(reversed(labels)):
        # Such punctuation is in no registered name: what follows it in the label is prose, or a subdomain at most.
        cut = _registrable_part(typed)
        label = _decoded_label(cut)
        # No top-level domain mixes alphabets; one that seems to has text glued to it (``test\nописание``).
        if (position or len(labels) == 1) and _imitates_latin(label, top_level if position else label):
            return True
        if position == 0 or cut != typed:
            top_level = label  # the host may end here
    return False


def _imitates_latin(label: str, top_level: str) -> bool:
    cyrillic, greek = _CYRILLIC_RE.search(label), _GREEK_RE.search(label)
    if not cyrillic and not greek:
        return False
    if (cyrillic and greek) or _LATIN_RE.search(label):
        return True  # one label mixes alphabets that share letter shapes
    # A label written only in lookalikes reads as a Latin word, unless its top-level domain
    # is in the same alphabet (``сосо.рф``).
    alphabet, lookalikes = (_CYRILLIC_RE, _CYRILLIC_LOOKALIKES) if cyrillic else (_GREEK_RE, _GREEK_LOOKALIKES)
    if alphabet.search(top_level) and not _LATIN_RE.search(top_level):
        return False
    return {ch for ch in label if ch.isalpha()} <= lookalikes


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
            word.append(command[i + 1])
        elif kind == "subst":
            nested += _joined_words(command, i + (1 if command[i] == "`" else 2), j - 1)
    return [*words, "".join(word), *nested]


def _live_substitutions(body: str) -> Iterator[str]:
    """The commands an unquoted heredoc *body* runs: its ``$(...)`` and backticks. Quotes there are text."""
    blanked = body  # the text of a heredoc inside a substitution does not end it
    for start, end, _opener in _heredoc_bodies(body):
        blanked = blanked[:start] + " " * (end - start) + blanked[end:]
    at = 0
    while (match := _LIVE_SUBSTITUTION_RE.search(body, at)) is not None:
        opened, at = match.start(), match.end()
        if match.group().startswith("\\"):
            continue
        shell = blanked if blanked[opened] == body[opened] else body
        close = _scan_backtick_end(shell, opened) if match.group() == "`" else _closing_paren(shell, opened + 1)
        if close is not None:
            yield body[at:close - 1]
            at = close


def _closing_paren(script: str, start: int) -> int | None:
    """The offset after the ``)`` that closes the ``(`` at *start*."""
    depth = 0
    for kind, i, j, quote in _scan_shell(script, start, comments=True):
        if kind == "char" and quote is None:
            depth += (script[i] == "(") - (script[i] == ")")
            if depth == 0:
                return j
    return None


def _split_opener_line(script: str, opener: re.Match[str]) -> tuple[str, str]:
    """The command a heredoc feeds (``cat <<A`` in ``bash lint.sh && cat <<A; ls``) and what follows it on that line."""
    line_end = script.find("\n", opener.end())
    before = script[script.rfind("\n", 0, opener.start()) + 1:opener.start()]
    follow = _LIST_OPERATOR_RE.search(script, opener.end(), line_end)
    cut = follow.start() if follow else line_end
    return _LIST_OPERATOR_RE.split(before)[-1] + script[opener.start():cut], script[cut:line_end + 1]


def _expands(opener: re.Match[str]) -> bool:
    """Whether the heredoc's delimiter is unquoted, so that the shell runs the substitutions in its body."""
    return bool(opener[2]) and "\\" not in opener[0]


def _commands_only(script: str) -> str:
    """*script* without the heredoc text that nothing runs: a commit message may name the file just written."""
    kept, cursor = [], 0
    for start, end, opener in _heredoc_bodies(script):
        if not _SCRIPT_HEREDOC_RE.search(_split_opener_line(script, opener)[0]):
            kept.append(script[cursor:start])
            if _expands(opener):
                kept += [f"\n{live}\n" for live in _live_substitutions(script[start:end])]
            cursor = end
    return "".join(kept) + script[cursor:]


def _is_script_body(script: str, end: int, opener: re.Match[str], shell_names_re: str) -> bool:
    """Whether the heredoc body that ends at *end* is fed to a shell, or written by ``cat`` to a file that runs later."""
    command, follow = _split_opener_line(script, opener)
    if _SCRIPT_HEREDOC_RE.search(command):
        return True
    return bool(_CAT_RE.search(command)) and runs_file_written_by_cat(
        command + _commands_only(follow + script[end:]), shell_names_re, len(command))


def _script_words(script: str, shell_names_re: str) -> list[str]:
    """``_joined_words`` of *script* without its text heredoc bodies: a quote in one is not shell syntax."""
    words: list[str] = []
    kept, cursor = [], 0
    for start, end, opener in _heredoc_bodies(script):
        if _is_script_body(script, end, opener, shell_names_re):
            continue
        if _expands(opener):
            for live in _live_substitutions(script[start:end]):
                words += _script_words(live, shell_names_re)
        kept.append(script[cursor:start])
        cursor = end
    outside = "".join(kept) + script[cursor:]
    return [*words, *_joined_words(outside, 0, len(outside))]


def joined_url_host_variant(command: str, shell_names_re: str) -> str:
    """The lookalike URL hosts that only show once the shell has joined the pieces of a word
    (``https://p'а'y.test``) or that follow a quoted password with a separator in it, one URL per line;
    ``""`` when there is none, so no other command gains a detection variant."""
    if not any(ch in command for ch in "'\"`$"):
        return ""
    hosts = [match.group(1) for word in _script_words(command, shell_names_re)
             for match in _WORD_HOST_RE.finditer(unicodedata.normalize("NFKC", word))]
    return "\n".join(f"https://{host}" for host in hosts if _is_lookalike(host))


class LookalikeHostMatcher:
    """``search`` returns the first URL host in the text that imitates a Latin-script name."""

    def search(self, text: str) -> re.Match[str] | None:
        return next((match for match in _URL_HOST_RE.finditer(text) if _is_lookalike(match.group(1))), None)
