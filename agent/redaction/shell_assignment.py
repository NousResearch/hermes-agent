"""The shell reading of an assignment inside a command line (#179755).

``agent.redact`` masks ``NAME=value`` the same way in a log line and in a command, but only a command
ends an empty value at the space: ``API_KEY= rm -rf build`` runs ``rm``. The two questions that tells
apart live here, so both the ENV rules and the spaced-config rule ask them.

A quoted ``=`` is data (``printf '%s\n' 'API_KEY= abc'``) and keeps the text reading. An unquoted ``=``
before the program word assigns for the command, so an empty one there leaves the program visible; past
the program word it is an argument the command itself takes (``echo KEY= abc``, ``docker run -e KEY= abc``)
and is data too.
"""

import re
import shlex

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
        # The string the assignment sits in, and its closing quote when the value ends with that quote.
        # They differ: ``"API_KEY= a\"b c"`` sits in a string whose close is not at the end of the value.
        enclosing = quoted[m.start() + len(key)] if quoted is not None else ""
        closer = ""
        if quoted is not None and enclosing in ("'", '"') and not quote:
            # The real closing quote ends the string (its context is empty); an escaped one reads as inside.
            if value.endswith(enclosing) and not quoted[m.end(3) - 1]:
                closer = enclosing
        if not quote and not closer and value[0] in ("'", '"'):
            # A spaced value ends this match inside the string, consuming only its opening quote.
            opening, rest = value[0], mask(value[1:])
            if any(q in rest for q in (quote, enclosing, opening) if q in ("'", '"')):
                rest = "***"  # the mask kept a quote of the string: masking it whole keeps the string closed
            return f"{key}={opening}{rest}"
        masked = mask(value[:-1] if closer else value)
        # ``enclosing`` stands even when the value does not end at the string's close (an escaped quote
        # inside it): a mask that keeps that quote would end the string early, so mask the whole value.
        if any(q in masked for q in (quote, enclosing, closer) if q in ("'", '"')):
            masked = "***"
        return f"{key}={masked}{closer}" if closer else f"{key}={quote}{masked}{quote}"

    if quoted is None:
        return pattern.sub(sub, text)
    return sub_kept(pattern, text, sub, lambda m: keeps_assignment(m, quoted))


_SEPARATORS = "\n;&|()"
_WORD_END = " \t" + _SEPARATORS
# The shell's own words in front of a command (``do KEY= rm …``, ``if KEY= make``) lead to the program the same way.
_WRAPPERS = frozenset({"command", "builtin", "env", "sudo", "time", "nohup", "exec",
                       "if", "then", "elif", "else", "while", "until", "do", "{", "!"})
# Wrapper options whose next word is their value, not the program: ``sudo -u root``, ``env -u OLD_VAR``.
# An attached value (``--user=root``) is one word, so it needs no entry; ``--`` ends the wrapper's options.
_WRAPPER_VALUE_OPTS = {
    "sudo": frozenset({"-u", "--user", "-g", "--group", "-h", "--host", "-p", "--prompt", "-r", "--role",
                       "-t", "--type", "-U", "--other-user", "-C", "--close-from", "-T", "--command-timeout",
                       "-D", "--chdir", "-R", "--chroot", "-a", "--auth-type"}),
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-P"}),
}
# ``env -S``/``--split-string`` takes a value, but env splits it into its own words first, so it is read
# as a whole prefix again: ``env -S '-u OLD_VAR echo' KEY= x`` runs ``echo`` with ``KEY= x`` as data.
_ENV_SPLIT = frozenset({"-S", "--split-string"})
_ENV_SPLIT_INLINE = "--split-string="


def _prefix_step(token: str, wrapper: str, at_start: bool, skip_value: bool,
                 options_end: bool) -> tuple[str, bool, bool, bool]:
    """The reading in front of the program after one word: the value a wrapper's option takes, an option,
    ``--``, an assignment the command receives, a chained wrapper, or the program itself. Returns
    ``(wrapper, at_start, skip_value, options_end)``."""
    if not at_start or skip_value:  # past the program, or the value of the option before: nothing to read
        return wrapper, at_start, False, options_end
    if wrapper and not options_end and token == "--":
        return wrapper, at_start, skip_value, True
    if token in _WRAPPERS:  # ``--`` ended the options of the wrapper before it, not of the next one
        return token, at_start, False, False
    if wrapper and not options_end and token.startswith("-"):
        return wrapper, at_start, token in _WRAPPER_VALUE_OPTS.get(wrapper, ()), options_end
    if "=" in token:  # ``NAME=value`` in front of the program: the command's own assignment
        return wrapper, at_start, skip_value, options_end
    return "", False, skip_value, options_end


def _env_arg(word: str, at_start: bool, skip_value: bool,
             options_end: bool) -> tuple[str, bool, bool, bool]:
    """The value of ``env -S`` read as env reads it: its own options and assignments, then the program. So
    ``-S '-i' DB_PASSWORD= cmd`` keeps the assignment, and ``-S 'echo' KEY= x`` starts the program. A
    wrapper found in there is returned, so the words after the string are read as that wrapper's."""
    try:
        # The shell's quoting comes off the word first: env reads the string it was given, then splits it.
        tokens = shlex.split(" ".join(shlex.split(word)))
    except ValueError:  # unbalanced quoting: read it plainly rather than not at all
        tokens = word.strip("'\" \t").split()
    wrapper = "env"
    for token in tokens:
        wrapper, at_start, skip_value, options_end = _prefix_step(
            token, wrapper, at_start, skip_value, options_end)
    return wrapper, at_start, skip_value, options_end


def _mark_data_arguments(text: str, mask: list[str]) -> None:
    """Mark the ``=`` of an assignment that is an argument rather than a shell prefix: any unquoted
    ``NAME=`` past the program word (``echo KEY= value``, ``docker run -e KEY= value``, ``mytool KEY=
    value``). Those words are data the command writes out or passes on, not variables set for the program
    it runs, so their value reads as text. Only the source decides where words end: an unquoted space or
    ``\\n;&|()``, never a character of a quoted string (``MSG="a; echo b"`` is one word) or a comment."""
    at_start, wrapper, skip_value, options_end, split_arg = True, "", False, False, False
    start, eq, n = -1, -1, len(text)
    i = 0
    while i <= n:
        if i == n:  # the last word ends with the text
            c, code = " ", True
        else:
            if mask[i] == "#":  # a comment is data, not the command's own words
                i += 1
                continue
            c, code = text[i], mask[i] == ""
        if code and c == "\\" and i + 1 < n:  # an escape: the character after it is the word's, not a separator
            if start < 0 and text[i + 1] != "\n":  # a line continuation adds no word of its own
                start = i
            i += 2
            continue
        if start < 0:
            if code and c in _WORD_END:
                if c in _SEPARATORS:
                    at_start, wrapper, skip_value, options_end, split_arg = True, "", False, False, False
            else:
                start = i
        elif code and c in _WORD_END:
            word = text[start:i]
            if split_arg:  # the value of ``env -S``: env's own words, not the command's
                split_arg = False
                wrapper, at_start, skip_value, options_end = _env_arg(
                    word, at_start, skip_value, options_end)
            elif skip_value:  # the value of a wrapper's option: neither an assignment nor the program
                skip_value = False
            elif not at_start:
                if eq > start:
                    mask[eq] = "argument"
            elif wrapper == "env" and not options_end and (
                    word.startswith(_ENV_SPLIT_INLINE) or word.startswith("-S") and len(word) > 2):
                # An attached argument carries its own ``=`` (``--split-string=echo``) or its own quotes
                # (``-S'-i'``): cut the option word and read the rest as env's words.
                cut = len(_ENV_SPLIT_INLINE) if word.startswith(_ENV_SPLIT_INLINE) else 2
                wrapper, at_start, skip_value, options_end = _env_arg(
                    word[cut:], at_start, skip_value, options_end)
            elif eq < 0:  # the program word, or the wrapper and the words it takes before it
                if wrapper == "env" and not options_end and word in _ENV_SPLIT:
                    split_arg = True
                else:
                    wrapper, at_start, skip_value, options_end = _prefix_step(
                        word, wrapper, at_start, skip_value, options_end)
            if c in _SEPARATORS:
                at_start, wrapper, skip_value, options_end, split_arg = True, "", False, False, False
            start, eq = -1, -1
        elif code and c == "=" and eq < 0 and i > start:
            eq = i
        i += 1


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
