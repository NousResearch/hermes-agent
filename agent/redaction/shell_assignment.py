"""The shell reading of an assignment inside a command line (#179755).

``agent.redact`` masks ``NAME=value`` the same way in a log line and in a command, but only a command
ends an empty value at the space: ``API_KEY= rm -rf build`` runs ``rm``. The two questions that tells
apart live here, so both the ENV rules and the spaced-config rule ask them.

A quoted ``=`` is data (``printf '%s\n' 'API_KEY= abc'``) and keeps the text reading; an unquoted ``=``
followed only by spaces is an empty assignment, so the words after it are the command.
"""

import re

# The value on the line below the assignment, and nothing else on that line: the pasted-key shape. Base64
# padding and its quotes are part of that value, not a second assignment.
_VALUE_BELOW_RE = re.compile(r"[^\s=]++(?:={1,2}[\"']?)?[ \t]*+(?:\r?\n|$)")


def _eq(m: "re.Match[str]") -> int:
    """Index of the ``=`` that separates the match's key from its value."""
    return m.start() + m.group(0).index("=")


def sub_kept(pattern: "re.Pattern[str]", text: str, sub, keep) -> str:
    """``pattern.sub`` with *keep*: a match it vetoes resumes right after its ``=``, so an assignment in the
    text that match kept visible (``API_KEY= DB_PASSWORD=…``) is still read (#179755)."""
    out, pos = [], 0
    while m := pattern.search(text, pos):
        eq = _eq(m) + 1
        if not keep(m):
            out.append(text[pos:eq])
            pos = eq
            continue
        out.append(text[pos:m.start()])
        out.append(sub(m))
        pos = m.end()
    return "".join(out) + text[pos:]


def env_sub(pattern: "re.Pattern[str]", text: str, mask, *, command: bool) -> str:
    """One assignment pass over *text*. A command line vetoes the match for an empty assignment, so the
    words after it stay visible and the rest of its span is scanned again; other text masks as the pattern
    says. The closing quote of the string a value sits in is kept, so masking one quoted assignment cannot
    unbalance the shell text the next pass reads."""
    from agent.redact import _should_redact_assignment  # lazy: agent.redact imports this module

    quoted = quoted_mask(text) if command else None

    def sub(m: "re.Match[str]") -> str:
        key, quote, value = m.group(1), m.group(2), m.group(3)
        if not _should_redact_assignment(key, value, check_keyword=True):
            return m.group(0)
        closer = ""
        if quoted is not None and not quote:
            closer = quoted[m.start() + len(key)]
            # The real closing quote ends the string (its context is empty); an escaped one reads as inside.
            if closer not in ("'", '"') or not value.endswith(closer) or quoted[m.end(3) - 1]:
                closer = ""
        if not quote and not closer and value[0] in ("'", '"'):
            # A spaced value ends this match inside the string, consuming only its opening quote.
            rest = mask(value[1:])
            return f"{key}={value[0]}{'***' if value[0] in rest else rest}"
        masked = mask(value[:-1] if closer else value)
        active = quote or closer
        if quoted is not None and active in ("'", '"') and active in masked:
            masked = "***"  # the mask kept a quote of the string: masking it whole keeps the string closed
        return f"{key}={masked}{closer}" if closer else f"{key}={quote}{masked}{quote}"

    if quoted is None:
        return pattern.sub(sub, text)
    return sub_kept(pattern, text, sub, lambda m: keeps_assignment(m, quoted))


_ShellPart = re.compile(r"[^ \t\n;&|()]+|[\n;&|()]")  # a word, or one shell separator
_DATA_COMMANDS = frozenset({"echo", "printf", "export", "declare", "typeset", "local", "readonly", "set"})
_WRAPPERS = frozenset({"command", "builtin", "env", "sudo"})
_ENV_FLAGS = frozenset({"-e", "--env"})


def _mark_data_arguments(text: str, mask: list[str]) -> None:
    """Mark the ``=`` of an assignment that is an argument rather than a shell prefix: one of ``echo``/
    ``printf``/``export`` (``echo KEY= value``) or of ``-e``/``--env`` (``docker run -e KEY= value``). The
    words after it are data the command writes out or sets, not the program it runs, so they read as text."""
    at_start, data, previous = True, False, ""
    for part in _ShellPart.finditer(text):
        word, start = part.group(), part.start()
        if word in "\n;&|()":
            at_start, data, previous = True, False, ""
            continue
        if at_start and word not in _WRAPPERS:
            data, at_start = word in _DATA_COMMANDS, False
        eq = word.find("=")
        if eq > 0 and (data or previous in _ENV_FLAGS) and mask[part.start() + eq] == "":
            mask[start + eq] = "argument"
        previous = word


def quoted_mask(text: str) -> list[str]:
    """What each character of *text* sits in: ``""`` for executable code, ``"#"`` inside a comment, the
    quote that opens the string holding it, or ``"argument"`` for an assignment a command takes as data.
    A backslash escapes within a string, except in single quotes (``$'…'`` ANSI-C strings escape too); a
    ``#`` that starts a word begins a comment to the line end."""
    mask = [""] * len(text)
    quote, ansi_c = "", False
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and (quote != "'" or ansi_c):
            if quote:  # the escaped character is still inside the string
                mask[i] = quote
                if i + 1 < n:
                    mask[i + 1] = quote
            i += 2
            continue
        if not quote and c == "#" and (i == 0 or text[i - 1] in " \t\n;&|()"):
            end = text.find("\n", i)
            for j in range(i, len(text) if end < 0 else end):
                mask[j] = "#"  # a comment is data, not the command's own words
            if end < 0:
                break
            i = end
            continue
        if c == quote:
            quote = ""
        elif not quote and c in "'\"":
            ansi_c = c == "'" and i > 0 and text[i - 1] == "$"
            quote = c
        mask[i] = quote
        i += 1
    _mark_data_arguments(text, mask)
    return mask


def _separator(m: "re.Match[str]") -> tuple[str, str, str]:
    """The key, and the ``(before, after)`` of its ``=`` in the source text."""
    key = m.group(1)
    sep = m.string[m.start() + len(key):m.start(2)]  # quotes (when any) start the value that follows
    before, _, after = sep.partition("=")
    return key, before, after


def keeps_assignment(m: "re.Match[str]", quoted: list[str]) -> bool:
    """Whether the matched ``NAME=value`` really is the shell's assignment, so its value may be masked.

    An unquoted ``=`` followed only by ASCII spaces ends an empty value: the word after it is the program
    that runs (``API_KEY= rm -rf build``), and masking it hid the program (#179755). A quoted ``=`` is a
    data string, an attached ``=`` or a ``NAME = value`` pair is an assignment, and a value on the line
    below counts when that line holds nothing else."""
    key, before, after = _separator(m)
    if quoted[m.start() + len(key)]:  # a quoted ``=`` is a data string, whatever its whitespace
        return True
    if "\n" in before or "\n" in after:
        return _VALUE_BELOW_RE.match(m.string, m.start(3)) is not None
    if before or not after or after.strip(" \t"):
        return True
    return False


def keeps_spaced_assignment(m: "re.Match[str]", quoted: list[str]) -> bool:
    """The same question for a ``NAME = value`` match: only the attached ``NAME= value`` shape is
    shell-ambiguous, and only when its ``=`` is unquoted."""
    eq = m.start("key") + len(m.group("key"))
    if m.string[eq] != "=":  # ``NAME = value``: whitespace precedes the ``=``, so it is an assignment
        return True
    value_start = m.start("q") if m.group("q") is not None else m.start("uv")
    return not (not m.string[eq + 1:value_start].strip(" \t") and not quoted[eq])
