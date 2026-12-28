"""``perl -i`` / ``ruby -i`` on a protected file, with the ``-i`` read as the interpreter's own switch.

The table rows find the words ``perl``, ``-i`` and a protected path in that order. Later programs take an
``-i`` too (``perl -v && grep -i x ~/.ssh/config``, ``perl -e '...' 90 scp -i ~/.ssh/key host:f .``), so the
matcher walks the switches of each perl/ruby word and clears the hit only when none of them reads an ``-i``.
Normalization has already dropped the backslashes, so a word that cannot be read with certainty keeps the hit.
"""

import re

# Switches whose value is the rest of their word, or the next word when nothing is left (`-e CODE`, `-eCODE`).
_NEXT_WORD_VALUE = {"perl": frozenset("eEI"), "ruby": frozenset("eErICX")}
# Switches that only take the rest of their own word: `perl -0 -pi` and `perl -F -pi` still edit in place.
# `:` starts the value of `perl -d:Mod` / `-V:name` and `ruby -W:category`.
_ATTACHED_VALUE = {"perl": frozenset("CDFMmx:"), "ruby": frozenset("Fx:")}

# Packaged interpreters can have suffixes such as ruby-mri, perl-5.38 or .exe.
# The word may close a quote or a substitution (`"/usr/bin/perl" -pi`, `${P:-perl} -pi`, `$(which perl) -pi`).
_INTERPRETER_RE = re.compile(r"""\b(perl|ruby)\b(?:[-.][\w.-]+)?[)"'`}]*(?=[\s<>&]|$)""", re.IGNORECASE)
# `$(command -v perl 2>/dev/null) -pi`: the substitution's output is the interpreter.
_SUBSTITUTED_RE = re.compile(r"""(?:\$\([^()`]*\b(perl|ruby)\b[^()`]*\)|`[^`]*\b(perl|ruby)\b[^`]*`)["']?""", re.IGNORECASE)
# `P=perl; $P -pi`, `for p in perl ruby; do $p -pi`, `read p <<< perl`: the variable may hold it.
_ASSIGNED_RE = re.compile(r"\b(?:(\w+)=|(?:for|read)\s+(\w+)\s)", re.IGNORECASE)
_NAME_RE = re.compile(r"\b(?:perl|ruby)\b", re.IGNORECASE)
_VARIABLE_RE = re.compile(r"""\$\{?(\w+)[^\s"'}]*\}?["']?""")

# Marking command starts can split `&>` into `& \n>`.
_REDIRECT_RE = re.compile(r"\d*(?:&\s*>>?|<<<|<<-?|>>|<>|[<>]&|>\||[<>])[^\S\n]*")
# One word; a quote with no partner is the end of an outer one (`ssh host "perl -v" && ...`).
_WORD_RE = re.compile(r""""[^"]*+"|'[^']*+'|[^\s;&|<>]""")
# Text glued to a closing quote: an escaped quote lost its backslash (`"s/\"a;b/c/"`), so where the word
# ends is unknown. A quoted variable (`"$DIR"/x.pl`) and a second quoted piece (`'a'"b"`) are plain spellings.
_GLUED_RE = re.compile(r"""(?!"\$\{?\w+\}?")(?:"[^"]*+"|'[^']*+')(?=[^\s;&|<>"'`)])""")
# Past this many interpreter words the row's hit stands: each one may read the rest of the command.
_MAX_INTERPRETER_WORDS = 64


def in_place_pattern(target: str) -> str:
    """The table row for *target*. The flag may be its own token after other flags (``-p -i -e``), combined
    (``-pi``) or carry a backup suffix (``-i.bak``)."""
    return rf'\b(?:perl|ruby)\b.*(?:^|\s)-[^\s]*i\b.*(?:{target})'


def _read_word(text: str, pos: int) -> tuple[int, bool]:
    """``(end, readable)`` of the word at *pos*; an empty one means a separator or the end of *text*."""
    start, readable = pos, True
    while piece := _WORD_RE.match(text, pos):
        readable = readable and not _GLUED_RE.match(text, pos)
        pos = piece.end()
    # Not read here: what an unquoted substitution runs and where it ends, and a backslash that normalization
    # left behind (an escape inside an outer quote: `ssh host "perl -pe s/a/b/\\;s/c/d/ -i ..."`).
    unquoted = re.sub(r""""[^"]*"|'[^']*'""", "", text[start:pos])
    return pos, readable and not any(mark in unquoted for mark in ("`", "$(", "\\"))


def _switch_word(word: str, family: str) -> tuple[bool, bool]:
    """``(edits in place, the next word is a value)`` for one dash-prefixed word."""
    for index, letter in enumerate(word[1:], start=2):
        if letter == "i":
            return True, False
        if letter in _NEXT_WORD_VALUE[family]:
            return False, index == len(word)
        if letter in _ATTACHED_VALUE[family]:
            break
    return False, False


def _may_edit_in_place(text: str, pos: int, family: str) -> bool:
    """Whether the interpreter whose name ends at *pos* reads an ``-i``, or its switches cannot be read."""
    value_next = after_long = False
    while True:
        while pos < len(text) and text[pos].isspace() and text[pos] != "\n":
            pos += 1
        redirect = _REDIRECT_RE.match(text, pos)
        start = redirect.end() if redirect else pos
        pos, readable = _read_word(text, start)
        if not readable:
            return True
        if redirect:
            continue
        word = text[start:pos].translate({ord('"'): None, ord("'"): None})
        if start == pos:
            return False
        # A long option may take a separate value (--encoding utf-8) or none (--disable-gems).
        # In the latter case a following -pi must still be examined as a switch.
        if value_next or (after_long and not word.startswith("-")):
            value_next = after_long = False
            continue
        if word == "--":
            return False
        after_long = word.startswith("--") and "=" not in word
        if word.startswith("--"):
            continue
        if word.startswith("-") and len(word) > 1:
            in_place, value_next = _switch_word(word, family)
            if in_place:
                return True
        elif "$" not in word:  # a variable may hold switches or nothing
            return False


def _variables_naming_an_interpreter(text: str) -> set[str]:
    """Each variable set before the word perl or ruby in the same clause; one pass, so a long run stays linear."""
    names = set()
    for clause in re.split(r"[;&|\n]", text):
        if mentions := [match.start() for match in _NAME_RE.finditer(clause)]:
            names.update((match.group(1) or match.group(2)).lower()
                         for match in _ASSIGNED_RE.finditer(clause, 0, mentions[-1]))
    return names


def _interpreter_words(text: str) -> list[tuple[int, str]]:
    """``(end, family)`` of each word that is, or may expand to, perl or ruby."""
    found = [(match.end(), match.group(1).lower()) for match in _INTERPRETER_RE.finditer(text)]
    found += [(match.end(), (match.group(1) or match.group(2)).lower()) for match in _SUBSTITUTED_RE.finditer(text)]
    if names := _variables_naming_an_interpreter(text):
        ends = [match.end() for match in _VARIABLE_RE.finditer(text) if match.group(1).lower() in names]
        found += [(end, family) for end in ends for family in _NEXT_WORD_VALUE]
    return found


class InterpreterInPlaceMatcher:
    """A hit of :func:`in_place_pattern` where perl or ruby itself may read the ``-i``. A protected path in a
    later command still counts then: a loop or function can hand it to the edit."""

    def __init__(self, target: str, flags: int):
        self._row_re = re.compile(in_place_pattern(target), flags)
        self._target_re = re.compile(target, flags)

    def search(self, text: str) -> re.Match | None:
        hit = self._row_re.search(text)
        if hit is None:
            return None
        words = _interpreter_words(text)
        if len(words) > _MAX_INTERPRETER_WORDS or any(
                self._target_re.search(text, end) and _may_edit_in_place(text, end, family) for end, family in words):
            return hit
        return None
