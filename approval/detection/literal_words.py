"""Resolve shell words whose value is written out in the same text, without running anything.

``U=hermes-gateway; systemctl stop "$U"`` and ``systemctl st$(printf op) hermes-gateway`` name their
target only after expansion. A scanner that looks for the resulting words can scan this view of the
text IN ADDITION to the original. It is an approximation, not a shell: assignments are read top to
bottom whatever branch, function, subshell or single command (``U=x cmd``) they are for, and single
quotes do not protect a reference (the text may be the string of a ``sh -c`` that expands it).
"""

import re
import shlex

# `$(...)` / backticks with no expansion or nesting inside.
_SUBSTITUTION_RE = re.compile(r"\$\(([^()`$\n]*)\)|`([^`()$\n]*)`")
_PRINTED_WORD_RE = re.compile(r"[\w./:@+=-]+")
# Commands that print their one remaining operand (``which hermes``: a path that ends in it).
_PRINTERS = (("printf", "%s"), ("printf", "%s\\n"), ("printf",), ("echo", "-n"), ("echo",), ("which",), ("command", "-v"))

# A comment is matched first, and left as it is: a setting commented out is not set. After other words
# only one without quotes on the rest of the line: `#` in a quoted string starts no comment.
_ASSIGNMENT_OR_REFERENCE_RE = re.compile(
    r"(?m)(?P<comment>^[ \t]*+#[^\n]*|(?<![^\s;])#[^\n\"'`]{0,500}+$)"
    r"|(?<![^\s;&|({`'\"])(?P<name>[A-Za-z_]\w*)(?P<append>\+?)="
    r"(?P<value>(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s;&|()<>\"'`])*+)"
    r"|\$(?:(?P<plain>[A-Za-z_]\w*)|\{(?P<braced>[A-Za-z_]\w*)(?::?-[^{}\n]*)?\})"
)
_QUOTES = str.maketrans("", "", "\"'\\")
# `H="${HERMES_BIN:-/opt/hermes/bin/hermes}"`, `V="${1:-restart}"`: a whole value that is one reference
# with a fallback of plain characters, which need no quoting wherever the value is used. Not an empty
# one: a name that stands for nothing joins what is around its references (`"\$A"`, `$A#1`).
_FALLBACK_VALUE_RE = re.compile(
    r'(?P<quote>"?)\$\{(?P<name>\w+)(?P<empty>:?)-(?P<fallback>(?:\$?[\w./:@+=-])++)\}(?P=quote)', re.ASCII)
_FALLBACK_RE = re.compile(r"\$\{\w+:?-")
# `A=$A$A` chains: the view stays near the size of the text the caller already accepted.
_MAX_GROWTH_CHARS = 64 * 1024


def _printed_word(match: re.Match[str]) -> str:
    script = match.group(1) if match.group(1) is not None else match.group(2)
    try:
        words = shlex.split(script)
    except ValueError:
        return match.group(0)
    for printer in _PRINTERS:
        if len(words) == len(printer) + 1 and tuple(words[:-1]) == printer and _PRINTED_WORD_RE.fullmatch(words[-1]):
            return words[-1]
    return match.group(0)


def expand_literal_words(text: str, *, fallbacks: bool = False) -> str:
    """*text* with literal command substitutions and references to variables it assigns replaced by
    their value. Line breaks stay where they are; anything not written out in *text* stays as it is.

    With *fallbacks*, ``H="${NAME:-fallback}"`` gives H the fallback when *text* has given NAME no value
    so far. The environment may give NAME another one, so this is a second reading, never the only one."""
    if "$" not in text and "`" not in text:
        return text
    values: dict[str, str] = {}
    growth = 0

    def value_of(match: re.Match[str]) -> str:
        nonlocal growth
        name = match.group("plain") or match.group("braced")
        value = values.get(name)
        if value is None or growth + len(value) > _MAX_GROWTH_CHARS:
            return match.group(0)
        growth += len(value)
        return value

    def resolve(match: re.Match[str]) -> str:
        name = match.group("name")
        if match.group("comment"):
            return match.group(0)
        if name is None:
            return value_of(match)

        def filled(value: str) -> str:
            return _ASSIGNMENT_OR_REFERENCE_RE.sub(
                lambda inner: inner.group(0) if inner.group("name") else value_of(inner), value)

        assigned = filled(match.group("value"))
        value = assigned.translate(_QUOTES)
        # Only what the name stands for changes: the text keeps the reference as it is written.
        default = _FALLBACK_VALUE_RE.fullmatch(match.group("value")) if fallbacks else None
        if default and not values.get(default.group("name")) and (
                default.group("empty") or default.group("name") not in values):
            value = filled(default.group("fallback")) or value  # `${X:-$E}` with an empty E: see the pattern
        values[name] = (values.get(name, "") if match.group("append") else "") + value
        return f"{name}{match.group('append')}={assigned}"

    return _ASSIGNMENT_OR_REFERENCE_RE.sub(resolve, _SUBSTITUTION_RE.sub(_printed_word, text))


def expanded_views(text: str) -> tuple[str, ...]:
    """``expand_literal_words(text)`` and, where it reads differently, the same with fallbacks. A scanner
    that looks at every view finds with the second one only more than it finds without."""
    plain = expand_literal_words(text)
    if not _FALLBACK_RE.search(text):
        return (plain,)
    return tuple(dict.fromkeys((plain, expand_literal_words(text, fallbacks=True))))
