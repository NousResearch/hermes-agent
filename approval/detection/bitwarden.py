"""Bitwarden CLI calls (``bw``, ``bws``) that show stored secrets, for :mod:`approval.detection.patterns`.

The values they print then sit in the conversation. Hermes's own vault and secret sources start the
CLIs directly, not through the terminal tool, and ``bws run -- CMD`` hands secrets over without
printing them, so neither is matched.
"""

import re

from approval.detection.parser_budget import _scan_shell, charge

BITWARDEN_READ_DESCRIPTION = "read secrets with the Bitwarden CLI (bw/bws)"

# `bw move` (once `share`), `bw edit item-collections` and `bw create attachment` answer with the whole stored item,
# `bws secret edit` with the stored value; `bw serve` answers later HTTP calls that no longer name `bw`.
_READS = frozenset({
    ("bws", "secret", "get"), ("bws", "secret", "list"), ("bws", "secret", "edit"),
    ("bw", "get"), ("bw", "list"), ("bw", "export"), ("bw", "move"), ("bw", "share"), ("bw", "serve"),
    ("bw", "edit", "item-collections"), ("bw", "create", "attachment"),
})
_PREFIXES = frozenset(read[:n] for read in _READS for n in range(1, len(read) + 1))
# npm installs `bw.cmd` and `bw.ps1` on Windows. The quote closes a quoted path: `& 'C:/tools/bw.exe' get`.
_NAME_RE = re.compile(r"""\b(bws?)(?:\.(?:exe|cmd|ps1)["']?)?(?=\s)""", re.IGNORECASE)
_PLAIN_WORD_RE = re.compile(r"[^\S\n]*+([^\s;&|]++)")
# A subcommand up to where it ends: the quote or `)` after it may close what the whole call sits in.
_SUBCOMMAND_RE = re.compile(r"""["']?([a-z-]++)(?![\w./=:])""", re.IGNORECASE)
_REDIRECT_RE = re.compile(r"\d*+[<>]")


def _plain_words(text: str, pos: int):
    while match := _PLAIN_WORD_RE.match(text, pos):
        charge(match.end() - pos)  # it can read on where the shell reading, which pays for its steps, has stopped
        yield match[1]
        pos = match.end()


def _shell_words(text: str, pos: int):
    """The words up to the end of the command; quotes, ``$(...)`` and backticks belong to their word."""
    start = None
    for kind, i, _, quote in _scan_shell(text, pos, subst="uq"):
        ends_command = kind == "char" and quote is None and text[i] in ";&|\n"
        if ends_command or (kind == "char" and quote is None and text[i].isspace()):
            if start is not None:
                yield text[start:i]
                start = None
            if ends_command:
                return
        elif start is None:
            start = i
    if start is not None:
        yield text[start:]


def _reads_secret(name: str, words, *, whole_words: bool) -> bool:
    """Whether *words*, the arguments of *name*, reach a subcommand in ``_READS``. A word after an option may be its
    value or the next subcommand, so both stay possible."""
    paths, after_option = {(name,)}, False
    for word in words:
        if word.startswith("-") or _REDIRECT_RE.match(word):
            after_option = True
            continue
        match = _SUBCOMMAND_RE.match(word)
        longer = {path + (match[1].lower(),) for path in paths} & _PREFIXES if match else set()
        if ("bws", "secret", "edit") in longer:
            # With a new value the answer repeats that value and shows no stored one, so rotating a secret stays quiet.
            # Only whole words tell: split at blanks, `--note "a; b" --value new` ends at the `;`.
            return whole_words and not any(re.match(r"--value(?:=|$)", rest) for rest in words)
        if longer & _READS:
            return True
        paths = paths | longer if after_option else longer
        if not paths:
            return False
        after_option = False
    return False


class BitwardenReadMatcher:
    """Reads the arguments twice, because the text has its escapes removed already: a quote in it may open nothing
    (``it\\'s`` is ``it's`` here), and splitting at blanks alone cuts ``--session "$(cat file)"`` in two."""

    def search(self, text: str) -> bool:
        return any(
            _reads_secret(name[1].lower(), _plain_words(text, name.end()), whole_words=False)
            or _reads_secret(name[1].lower(), _shell_words(text, name.end()), whole_words=True)
            for name in _NAME_RE.finditer(text)
        )
