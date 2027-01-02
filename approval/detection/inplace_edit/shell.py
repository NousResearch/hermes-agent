"""The shell readers: scopes, command segments, words and redirections, in single passes.

One pass over a command yields its scope table (`$(…)`, groups, backticks), one yields a command's own
segment and the depths of its parentheses, and one yields a word — with the quotes, escapes, comments
and redirections a shell reads before it hands anything to a program.
"""

import re

from approval.detection.parser_budget import _scan_shell


_QUOTES_RE = re.compile(r"['\"]")


def _valid_param_expansion_end(text: str, index: int, end: int) -> int | None:
    """The index after the `}` closing the `${…}` at *index*, or ``None`` when it is not one.

    A parameter expansion carries no unquoted `;`, `&`, `|`, newline or `{` before its `}`: `${n:- 1}`
    and `${u:+ )}` are values, while the `${` of `find ${ ~/.hermes -exec sed -i … {} +` is plain
    text. It is also what a brace list steps over (`{${HOME}/.hermes/config.yaml,/tmp/x}` is one
    list)."""
    index += 2
    while index < end:
        char = text[index]
        if char == "}":
            return index + 1
        if char in ";&|\n{":
            return None
        index += 1
    return None


def _line_end(text: str, index: int) -> int:
    """The index of the newline ending the line *index* is on (the text's length when there is none)."""
    newline = text.find("\n", index)
    return len(text) if newline < 0 else newline


def _has_unbalanced_quote(text: str) -> bool:
    """A quote left open when the command ends, so the word walk cannot tell a command from prose."""
    state = None
    for kind, index, _end, _quote in _scan_shell(text, comments=True):
        if kind == "quote":
            state = None if state else text[index]
    return state is not None


def _blocked(gap: str) -> bool:
    """True when *gap* holds a pipe or a background operator, so the command after it runs in another
    shell of its own. `&&` / `||` keep the next command here, and the `&`/`|` of a redirection
    (`2>&1`, `&>/dev/null`, `>|foo`) is part of a word: a quoted one is skipped by the scan."""
    skip = -1
    redirect_end = -1  # end of the last unquoted `<`/`>`, so its `&`/`|` reads as a redirection
    for kind, index, end, quote in _scan_shell(gap, subst="uq", brace=True, comments=True):
        if kind != "char" or quote is not None or index == skip:
            continue
        char = gap[index]
        if char in "<>":
            redirect_end = end
        elif char == "&" and (redirect_end == index or gap.startswith(">", end)):
            pass  # `2>&1`, `&>`
        elif char == "|" and redirect_end == index:
            pass  # `>|`
        elif char in "|&":
            if not gap.startswith(char * 2, index):
                return True
            # `&&`/`||` run the next command here; skip the second character of the pair.
            skip = index + 1
    return False


def _carried(chain: list[tuple[int, ...]], directories: dict[tuple[int, ...], str | None]) -> str | None:
    """The directory a command in this scope chain sees: its own scope's, else the enclosing one's.

    A `cd` has already been folded into the directory of the scope it applies to (see ``_walk``), so a
    `cd` in a subshell reaches the commands of that subshell and nothing outside it."""
    return next((directories[scope] for scope in chain if scope in directories), None)


def _pipes_into(gap: str) -> bool:
    """True when the operator just before this command is a pipe, so it is a pipeline stage.

    A single `&` only backgrounds the command before it (`sleep 1 & cd X && ...` still moves this
    shell), `&&`/`||` leave the next command here, and `#` starts a comment that runs to the end of
    its line — the same scan that reads the operators therefore never takes a `|` inside one for a
    pipe (`echo $(true # |` on one line, `cd ~/.hermes && sed ...` on the next)."""
    last = ""
    for kind, index, _end, quote in _scan_shell(gap, subst="uq", brace=True, comments=True):
        if kind != "char" or quote is not None:
            continue
        char = gap[index]
        if char.isspace():
            continue
        if char not in "|&":
            last = char
        elif last == char:  # the second character of `&&` / `||`
            last = char * 2
        else:
            last = "|&" if char == "&" and last == "|" else char
    return last in ("|", "|&")


def _basename(word: str) -> str:
    """A command word's program name, without its path, quoting or a Windows ``.exe``."""
    return re.split(r"[\\/]", word)[-1].strip("\"'").lower().removesuffix(".exe")


def _mid_word_paren(text: str, index: int, start: int, opening: bool = False) -> bool:
    r"""Whether the `(`/`)` at *index* is a character of its word rather than a group's own.

    Normalization un-escapes the characters an argument carries (`sed -i s/\)/x/` reaches the walk as
    `s/)/x/`, `sed -i s/\(/x/` as `s/(/x/`), and a word continues past such a parenthesis: it opens
    and closes nothing. A quote after a `)` is not a continuation, the `)"` of
    `echo "$(cd ~/.hermes && sed -i … config.yaml)"` closes the substitution, and a `(` a `$` or `<`
    precedes is a substitution's, not a word's."""
    before, after = (";|&(<>$=", ";|&)'\"") if opening else (";|&(<", ";|&)>'\"")
    return (index > start and not text[index - 1].isspace() and text[index - 1] not in before
            and index + 1 < len(text) and not text[index + 1].isspace()
            and text[index + 1] not in after)


def _scope_parens(text: str) -> list[tuple[int, str, bool]]:
    r"""The `(`/`)`/backtick a scope table is built from, in text order, a `$(` flagged as such.

    The state is the shell's, frame by frame: every scope carries its own quote (`"$(sed -i '1i )' …)"`
    reads the `)` inside the single quotes as text), a backslash escapes the next character, a `#`
    starts a comment, a `${…}` expansion holds no scope of its own, and a backtick inside double quotes
    opens a scope that its own backtick closes. A `(` opens one unless a word carries it (`s/(/x/`,
    `arr=(a b)`, `>(cat)`), a `$(` always does, and a `)` a word continues past (`s/\)/x/`) stays that
    word's character."""
    from approval.detection.patterns import _is_shell_comment_start

    significant: list[tuple[int, str, bool]] = []
    frames: list[tuple[str, str | None]] = [("", None)]  # (its opener, its quote state)
    index = 0
    while index < len(text):
        char = text[index]
        opener, quote = frames[-1]
        if char == "\\" and quote != "'":
            index += 2
            continue
        if char == "'" or char == '"':
            frames[-1] = (opener, char if quote is None else (None if quote == char else quote))
            index += 1
            continue
        if quote == "'":
            index += 1
            continue
        if char == "#" and quote is None and _is_shell_comment_start(text, index):
            index = _line_end(text, index)
            continue
        if char == "$" and text.startswith("$(", index) and quote in (None, '"'):
            significant.append((index, "(", True))
            frames.append(("$(", None))
            index += 2
            continue
        if char == "$" and text.startswith("${", index) and quote in (None, '"'):
            close = _valid_param_expansion_end(text, index, len(text))
            index = close if close is not None else index + 1  # a malformed `${` is plain text
            continue
        if char == "`" and quote in (None, '"'):
            significant.append((index, "`", False))
            if opener == "`":
                frames.pop()  # a backtick scope ends on the next backtick
            else:
                frames.append(("`", None))
            index += 1
            continue
        if quote is not None:
            index += 1
            continue
        if char == "(":
            significant.append((index, "(", False))  # the walk decides if it opens anything
            if not _mid_word_paren(text, index, 0, opening=True):
                frames.append(("(", None))
            index += 1
            continue
        if char == ")":
            significant.append((index, ")", False))
            if opener in ("(", "$(") and not _mid_word_paren(text, index, 0) and len(frames) > 1:
                frames.pop()  # a `)` its word continues past is the word's own character
            index += 1
            continue
        index += 1
    return significant


def _scope_closers(text: str) -> dict[int, int]:
    r"""The closer of every `(`/`$(`/backtick scope in *text*, from one forward pass.

    A scope closes at the `)` it owns: the one that is left when the parentheses after it cannot be
    the scopes that are open, and that no word continues past. Returning the whole table at once is
    what keeps a command of many scopes linear."""
    significant = _scope_parens(text)
    opens_after = [0] * (len(significant) + 1)
    closers_after = [0] * (len(significant) + 1)
    for position in range(len(significant) - 1, -1, -1):
        index, char, _substitution = significant[position]  # a `$(` is an opener by definition
        opens_after[position] = opens_after[position + 1] + (
            char == "(" and (_substitution or not _mid_word_paren(text, index, 0, opening=True)))
        closers_after[position] = closers_after[position + 1] + (char == ")")
    closers: dict[int, int] = {}
    openers: list[tuple[int, str]] = []  # (opener index, its kind), outermost first
    paren_openers = 0  # the scopes a `)` can close: a backtick one ends on a backtick
    for position, (index, char, substitution) in enumerate(significant):
        if char == "(":
            if substitution or not _mid_word_paren(text, index, 0, opening=True):
                openers.append((index, "$(" if substitution else "("))
                paren_openers += 1
            continue
        if char == "`":
            if openers and openers[-1][1] == "`":
                opener, _kind = openers.pop()
                closers[opener] = index
            else:
                openers.append((index, "`"))
            continue
        if not openers:
            continue
        if _mid_word_paren(text, index, 0) \
                and closers_after[position + 1] - opens_after[position + 1] >= paren_openers:
            continue  # this `)` is the word's own, and the scopes still open do not need it
        opener, kind = openers[-1]
        if kind != "`":
            openers.pop()
            paren_openers -= 1
            closers[opener] = index
    return closers


def _scope_cap(
    text: str, scope: tuple[int, ...], closers: dict[int, int], word_start: int,
) -> int | None:
    """The closer of the scope a word sits in, when it can bound that word's command."""
    if not scope:
        return None
    cap = closers.get(scope[-1])
    return cap if cap is not None and cap > word_start else None


def _segment(text: str, start: int, cap: int | None = None) -> str:
    r"""The command segment at *start*.

    `_shell_command_segment` ends the segment at every unquoted `)`, which reads a substitution's
    closer (`echo $(xargs sed -i …)`) but also splits the one normalization un-escaped inside an
    argument: `sed -i s/\)/x/ ~/.hermes/config.yaml` reaches the walk as `s/)/x/`, where that `)` is a
    character of its word and the command runs on to its next argument. Only the closer of the scope
    *start* sits in (*cap*) ends it, together with `;`, `&&`, `||`, a pipe, a newline, a comment and a
    backtick; a `)` inside the command belongs to a substitution or a group of it
    (`(sed -i -e $(echo s/\)/x/) ~/.hermes/config.yaml)`)."""
    end, redirect_end = min(len(text), cap) if cap is not None else len(text), -1
    bounded = text[:end] if end < len(text) else text
    # The groups of this command, counted over its own characters: the scanner hands a `$(…)` back as
    # one span, whose `(` still ends nothing (and whose misjudged end must not look like a closer).
    depths = _segment_depths(bounded, start, end)
    expansion_until = -1
    for kind, index, next_index, quote in _scan_shell(
            bounded, start, end, subst="uq", comments=True):
        char = bounded[index]
        if char == "$" and text.startswith("${", index) and quote in (None, '"') and index >= start:
            close = _valid_param_expansion_end(bounded, index, end)
            if close is not None and close <= _line_end(bounded, index):
                expansion_until = close  # a `(`/`)` of the expansion is the expansion's own
        if kind == "subst" or quote is not None or index < expansion_until:
            continue
        if char in "<>":
            redirect_end = next_index
            continue
        if char == ")":
            if _mid_word_paren(bounded, index, start):
                continue  # a `)` the word continues past is the word's own character
            if depths.get(index):
                continue  # a group of this command: its `)` ends the group, not the command
            end = index  # a `)` no group of this command opened ends it
            break
        if char == "`":
            end = index
            break
        if kind == "comment" or char in ";&|\n":
            if char == "&" and (redirect_end == index or text.startswith(">", next_index)):
                continue  # the `&` of `2>&1` / `&>`
            if char == "|" and redirect_end == index:
                continue  # the `|` of `>|`
            end = index
            break
        redirect_end = -1
    return text[start:end].strip()


def _segment_depths(bounded: str, start: int, end: int) -> dict[int, int]:
    r"""How many groups of a command are open at each of its `)`, the ones of a word excluded.

    Read over the command's own characters, so a `$(…)` the scanner hands back as one span still counts
    the `(` it opens: `(sed -i -e $(echo s/\)/x/) ~/.hermes/config.yaml)` keeps its path argument,
    where the span's own misjudged `)` would otherwise look like the end of the command."""
    depths: dict[int, int] = {}
    depth, redirect_end = 0, -1
    expansion_until = -1
    for kind, index, next_index, quote in _scan_shell(bounded, start, end, comments=True):
        if kind != "char" or quote is not None or index < expansion_until:
            continue
        char = bounded[index]
        if char == "$" and bounded.startswith("${", index):
            close = _valid_param_expansion_end(bounded, index, end)
            if close is not None and close <= _line_end(bounded, index):
                expansion_until = close  # a `(`/`)` of the expansion is the expansion's own
            continue
        if char in "<>":
            redirect_end = next_index
            continue
        if char == "(":
            if not _mid_word_paren(bounded, index, start, opening=True):
                depth += 1
            continue
        if char == ")":
            if _mid_word_paren(bounded, index, start):
                continue  # a `)` the word continues past is the word's own character
            depths[index] = depth
            if depth:
                depth -= 1
                continue
            break  # the `)` that ends this command: what follows is another command's
        if char in ";&|\n":
            if char == "&" and (redirect_end == index or bounded.startswith(">", next_index)):
                continue  # the `&` of `2>&1` / `&>`
            if char == "|" and redirect_end == index:
                continue  # the `|` of `>|`
            if depth:
                redirect_end = -1
                continue  # a separator inside a group of this command is not its end
            break  # a separator ends the command, so no later `)` belongs to it
        redirect_end = -1
    return depths


def _shell_word(text: str, pos: int, end: int, *, parens: bool = False) -> tuple[str, int]:
    r"""The whole word at *pos*, through the substitutions and quoted spaces it carries.

    A shell word is not what its parts look like: `$(echo 1)0` is one word to `xargs`, `s/\)/x/` is
    one to `sed` (normalization un-escapes the `)`), and `'a b'` is one to both. The word reader hands
    those back in pieces, so the word is taken from the text between its own word boundaries - which a
    redirection ends (`~/.hermes/config.yaml</dev/null` names the file, not its redirect). A `${...}`
    is not read as a span: an unclosed one would swallow the words after it (`-name ${x -exec sed …`),
    where a shell word ends at the whitespace no parameter expansion may contain. *parens* ends it at
    an unquoted `(`/`)` too, which a `find` expression spells as its own operator; a value keeps them
    (`-regex \(.*config.yaml\)`)."""
    from approval.detection.shell_commands import unquoted

    stop = "\n;&|<>()" if parens else "\n;&|<>"
    skip_until = -1
    for kind, index, _next_index, quote in _scan_shell(
            text, pos, end, subst="uq", comments=True):
        if index < skip_until:
            continue
        if kind == "char" and quote is None and text.startswith("${", index):
            close = _valid_param_expansion_end(text, index, end)
            if close is not None:
                skip_until = close  # `${n:- 1}` is one word: its spaces are the expansion's own
            continue
        if kind == "char" and quote is None and (
                text[index].isspace() or text[index] in stop):
            return unquoted(text[pos:index]), index
    return unquoted(text[pos:end]), end


def _word_at(text: str, pos: int, end: int, *, parens: bool = False) -> tuple[str, int]:
    """The word at *pos* and the position after it, which is never *pos* itself.

    A word reader stops at a character it cannot start a word with (a `<`/`>` the redirect skipper has
    left, a quote the scanner cannot close): that character is a word of its own, so the walk moves on
    instead of reading it again forever."""
    word, next_pos = _shell_word(text, pos, end, parens=parens)
    return (word, next_pos) if next_pos > pos else (text[pos], pos + 1)


def _skip_redirect(text: str, pos: int, end: int) -> int:
    """The offset after a redirection at *pos*, its target read without a `${…}` span.

    ``wrappers._skip_redirects`` reads the target with the shell word reader, which takes `${…}` as one
    span: in `find 2>/tmp/${ ~/.hermes -exec sed -i …` it jumps from `${` to the `}` of a later `{}`
    and swallows the directory between them."""
    from approval.detection.wrappers import _LEADING_REDIRECT_RE

    while (match := _LEADING_REDIRECT_RE.match(text, pos)) and match.end() < end:
        target = match.end()
        while target < end and text[target] != "\n" and text[target].isspace():
            target += 1
        if target >= end:
            return pos
        _, next_pos = _shell_word(text, target, end)
        if next_pos <= target:
            return pos  # a redirect whose target never arrives (`>`, `>;`): nothing to skip
        pos = next_pos
    return pos
