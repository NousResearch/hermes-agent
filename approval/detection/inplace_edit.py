"""`sed -i` / `perl -i` / `ruby -i` on a Hermes config.yaml or env file.

Moved out of :mod:`approval.detection.patterns` (size cap): ``DANGEROUS_PATTERNS_COMPILED`` swaps this
matcher in for its rows. Those rows searched the whole command for a protected path, so
``cd ~/.hermes && sed -i s/a/b/ config.yaml`` was unflagged — after the `cd` the operand is a bare
relative word with nothing to bind it to the policy file, so the agent could rewrite its own
approvals — while a path inside a quoted replacement program
(``sed -i 's|~/.hermes/config.yaml|x|' README.md``) or a `.bak` sibling tripped a prompt.

This matcher reads the command shape instead: a `cd` carries into the commands of its own shell scope,
the in-place flag and every operand come from the option grammar, and only a program or file operand
that resolves to the protected file counts — a heredoc body, a quoted replacement program, a `.bak`
sibling or an `ssh` payload's prose therefore reads as what it is.

Note it stays inside the dangerous (approvable) layer: nothing here is a hardline floor.
"""

import enum
import functools
import posixpath
import re

from approval.detection.parser_budget import _scan_shell

IN_PLACE_HERMES_EDIT_DESCRIPTION = "in-place edit of Hermes config/env"

# The in-place editors, versioned names (perl5.38.2, ruby3.3) included.
_EDITOR_NAME_RE = re.compile(r"(sed|perl|ruby)(?:-?[\d.]+)?")
# Cheap gates ahead of the word walk: without an editor word there is nothing to resolve.
_EDITOR_HINT_RE = re.compile(r"\b(?:sed|perl|ruby)")
# Short letters that take the PROGRAM as their value: sed's -e script / -f file, perl's -e / -E
# script, ruby's -e script (its -E is an encoding, a plain value below).
_SCRIPT_SOURCE_SHORT = {"sed": frozenset("ef"), "perl": frozenset("eE"), "ruby": frozenset("e")}
# Short letters whose value is the rest of the token (or the next word): sed's -l LINE_LENGTH,
# perl's -I/-M/-m/-F/-0/-x, ruby's -I/-r/-C/-E/-F/-K. The value is data, so it ends the flag cluster
# (`-Mfeature`, `-rpathname`, `-I/tmp/dir` are not -f/-e flags).
_VALUE_SHORT = {"sed": frozenset("l"), "perl": frozenset("IMmF0x"), "ruby": frozenset("ICEKr")}
_SCRIPT_SOURCE_LONG = frozenset({"--expression", "--file"})
_IN_PLACE_EDITORS = frozenset(_SCRIPT_SOURCE_SHORT)
# Commands that may run another shell command: `ssh host '<shell>'` is inspected the same way.
_CARRIERS = frozenset({"cd", "ssh"})
_MAX_REMOTE_DEPTH = 3
# ssh's short options that take the next word as their value (`-p 22`, `-i key`, `-o K=V`), so that
# value is never mistaken for the destination host.
_SSH_SHORT_WITH_VALUE = frozenset("bcDEeFIiJLlmOoPpQRSW")
# The Hermes home in the canonical form _resolve() returns, and the file names it (or a profile)
# keeps the approval policy and credentials in. Neighbours (config.yaml.bak, .env.example) are not
# them. `.op.env` is the operator-set env file the path patterns also protect.
_HERMES_HOME = "~/.hermes"
_PROTECTED_FILE_NAMES = frozenset({"config.yaml", ".env", ".op.env"})
# Spellings of the two homes a shell reaches for; the home fold rewrites the resolved absolute
# paths into them. Lowercased for comparison: the detection variant lowercases non-flag words.
_HOME_SPELLINGS = (
    ("$hermes_home", _HERMES_HOME), ("${hermes_home}", _HERMES_HOME),
    ("$home", "~"), ("${home}", "~"), ("~", "~"),
)
# Text after a protected path that can still name it: `$u`, `${u:+\ }` and `{,\ }` splice the word
# (`config.yaml` and `config.yaml ` both reach the file), `$(...)` substitutes it, `*`/`?` glob it.
# Those prompt rather than resolve; anything else after the name (`.bak`, `-old`) is a sibling.
_EXPANSION_TAIL_RE = re.compile(r"[${`*?]")
_QUOTES_RE = re.compile(r"['\"]")
# An editor word carrying an in-place flag, for a command whose quoting keeps the walk from finding
# command words at all. Flag spelling as loose as the removed rows' (`-i`, `-pi`, `-i.bak`); the gap
# between the two is bounded so a long line of editor words stays linear.
_IN_PLACE_FLAG_RE = re.compile(r"\b(?:sed|perl|ruby)\b[^\n;&|]{0,300}?(?:^|\s)-[^\s]*i\b")


class _Pending(enum.Enum):
    """No `cd` is waiting. A waiting one is a path, or None when its target cannot be resolved."""

    NONE = enum.auto()


_NO_PENDING = _Pending.NONE


def _has_unbalanced_quote(text: str) -> bool:
    """A quote left open when the command ends, so the word walk cannot tell a command from prose."""
    state = None
    for kind, index, _end, _quote in _scan_shell(text, comments=True):
        if kind == "quote":
            state = None if state else text[index]
    return state is not None


def _carry(
    gap: str, scopes: list[str | None], pending: _Pending | str | None,
) -> _Pending | str | None:
    """Apply the shell syntax between two commands to the `cd` state; the new pending is returned.

    A `cd` reaches the next command through `&&`, `;` and a newline, and keeps its directory across
    a `||` (whose right side runs only when the `cd` failed, so the success path still moved). `|`
    and `&` run what follows in another process, so they clear it. `(` opens a subshell that
    inherits the directory its parent already reached and keeps its own `cd`s to itself; `)` gives
    the parent's back."""
    index = 0
    while index < len(gap):
        char = gap[index]
        if char == "#":  # a comment runs to the end of the line
            newline = gap.find("\n", index)
            index = len(gap) if newline < 0 else newline
            continue
        if char == "(":
            if pending is not _NO_PENDING:  # the parent shell ran that `cd` before opening the group
                scopes[-1], pending = pending, _NO_PENDING
            scopes.append(scopes[-1])
        elif char == ")":
            if len(scopes) > 1:
                scopes.pop()
            pending = _NO_PENDING
        elif char in "|&":
            repeated = gap.startswith(char * 2, index)
            index += repeated
            if not repeated:
                pending = _NO_PENDING
        index += 1
    return pending


def _pipelines_into(gap: str) -> bool:
    """The gap ends with `|` / `&` (not `&&` / `||`): the next command runs in another process."""
    tail = gap.rstrip()
    if tail.endswith("|"):
        return not tail.endswith("||")
    return tail.endswith("&") and not tail.endswith("&&")


def _command_name(word: str) -> str | None:
    """``cd``, ``ssh`` or an in-place editor family for a command word, else ``None``."""
    name = re.split(r"[\\/]", word)[-1].strip("\"'").lower().removesuffix(".exe")
    if name in _CARRIERS:
        return name
    match = _EDITOR_NAME_RE.fullmatch(name)
    return match.group(1) if match else None


def _is_absolute(word: str) -> bool:
    return word.startswith(("/", "\\")) or bool(re.match(r"[a-z]:", word))


def _resolve(word: str, cwd: str | None) -> str | None:
    """A file operand as a canonical path (`~` = user home), or ``None`` when it cannot be read.

    A relative operand resolves against the tracked `cd`. An expansion this cannot evaluate
    (`$DIR/x`, `~other/x`) stays unknown rather than guessed, and so does a `..` that would climb
    above an unknown directory."""
    lowered = word.lower()
    path = next((root + word[len(spelling):] for spelling, root in _HOME_SPELLINGS
                 if lowered == spelling or lowered.startswith(spelling + "/")), None)
    if path is None:
        if "$" in word or word.startswith("~"):
            return None
        if not _is_absolute(word):
            if cwd is None:
                return None
            path = f"{cwd}/{word}"
        else:
            path = word
    path = posixpath.normpath(path)
    return None if path.startswith("..") else path


def _protected_name(directory: str, name: str) -> bool:
    """*directory* holds *name*, an exact protected file name or a prefix of one that expands to it."""
    if _is_protected(f"{directory}/{name}"):
        return True
    spliced = _EXPANSION_TAIL_RE.split(name, maxsplit=1)[0]
    return spliced != name and _is_protected(f"{directory}/{spliced}")


def _protected_word(word: str, cwd: str | None) -> bool:
    """Whether a file operand names a protected file, exactly or through a suffix that can become it."""
    path = _resolve(word, cwd)
    if path is not None and _protected_name(*posixpath.split(path)):
        return True
    # The suffix can hold a slash of its own (`config.yaml${u/x/ }`), so read the word's own tail too.
    spliced = _EXPANSION_TAIL_RE.split(word, maxsplit=1)[0]
    return spliced != word and _is_protected(_resolve(spliced, cwd) or "")


def _is_protected(path: str) -> bool:
    """*path* is a Hermes policy/credential file: the home's own, or a profile's (one, laid out the same)."""
    if not path.startswith(_HERMES_HOME + "/"):
        return False
    parts = path[len(_HERMES_HOME) + 1:].split("/")
    if parts[0] == "profiles":
        parts = parts[2:]
    return len(parts) == 1 and parts[0] in _PROTECTED_FILE_NAMES


def _cd_target(args: list[str], cwd: str | None) -> str | None:
    """Directory a `cd` lands in (`~` for a bare `cd`), or ``None`` when it cannot be resolved."""
    redirect_target = False
    for token in args:
        if redirect_target:  # the word a redirection writes to is not the directory
            redirect_target = False
            continue
        if not token.strip("<>&"):
            redirect_target = True
            continue
        if token.isdigit() or token.startswith("-") and token != "-":
            continue  # an fd number, or -L / -P / -e
        if token == "-":
            return None  # OLDPWD is not known here
        return _resolve(token, cwd)
    return "~"


def _is_in_place_long(editor: str, option: str) -> bool:
    """`--in-place`, and for sed the unambiguous getopt_long prefixes of it (`--in`, `--in=.bak`)."""
    if option == "--in-place":
        return True
    return editor == "sed" and len(option) >= 3 and "--in-place".startswith(option)


def _file_operands(editor: str, args: list[str]) -> tuple[bool, str | None, list[str]]:
    """``(in-place flag, program word, FILE operand words)`` of one sed/perl/ruby invocation.

    Option grammar, not text search: `-e`/`--expression`/`-f`/`--file` take the program (the rest of
    the token, or the next word), and sed/perl/ruby take one program operand when none of those was
    given (sed's script, perl/ruby's script file). `-i` takes its backup suffix the same way, so the
    rest of that token is a suffix, not more flags. Everything after `--` is an operand."""
    script_short, value_short = _SCRIPT_SOURCE_SHORT[editor], _VALUE_SHORT[editor]
    in_place, program, operands, program_seen, options = False, None, [], False, True
    index = 0
    while index < len(args):
        token = args[index]
        index += 1
        if options and token == "--":
            options = False
        elif options and token.startswith("-") and token != "-":
            if token.startswith("--"):
                option, equals, _ = token.partition("=")
                if option in _SCRIPT_SOURCE_LONG:
                    program_seen = True
                    if not equals:
                        program = args[index] if index < len(args) else None
                        index += 1
                elif _is_in_place_long(editor, option):
                    in_place = True
                continue
            for position, char in enumerate(token[1:]):
                if char == "i":
                    in_place = True  # -i[SUFFIX]: the rest of the token is the backup suffix
                    break
                if char not in script_short and char not in value_short:
                    continue
                ends_value = position == len(token) - 2
                if char in script_short:
                    program_seen = True
                    if ends_value:
                        program = args[index] if index < len(args) else None
                index += ends_value
                break
        elif not program_seen:
            program_seen, program = True, token  # the program itself, not a file to rewrite
        else:
            operands.append(token)
    return in_place, program, operands


def _editor_hit(editor: str, args: list[str], cwd: str | None) -> str | None:
    """The protected path one in-place editor invocation rewrites, if any."""
    in_place, program, operands = _file_operands(editor, args)
    if not in_place:
        return None
    # The program word is normally a script. An in-place editor spelled with the policy file there
    # (`sed${IFS}-i ~/.hermes/config.yaml`, or an `--expression ''` whose empty value the normalizer
    # drops) rewrites it just as badly, and the rows this replaced prompted for it.
    for operand in (*operands, *((program,) if program else ())):
        if _protected_word(operand, cwd):
            return operand
    return None


@functools.lru_cache(maxsize=1)
def _protected_path_re():
    """The protected path spellings, with a sibling (`config.yaml.bak`) excluded."""
    from approval.detection.patterns import _HERMES_CONFIG_PATH, _HERMES_ENV_PATH
    return re.compile(rf"(?:{_HERMES_CONFIG_PATH}|{_HERMES_ENV_PATH})(?![\w.-])")


def _text_hit(text: str) -> str | None:
    """Last resort for a command nothing can parse (a heredoc body joined onto one line): an
    in-place editor flag followed by a protected path on the same line, as the removed rows read it."""
    for line in text.split("\n"):
        flag = _IN_PLACE_FLAG_RE.search(line)
        if flag and (hit := _protected_path_re().search(line, flag.end())):
            return hit.group(0)
    return None


class InPlaceHermesEditMatcher:
    """An in-place editor whose FILE operand is a Hermes ``config.yaml`` / env file.

    The walk resolves operands the way the shell would: a `cd` into the home (or a profile) sets the
    directory for the following `&&` / `;` commands, so `cd ~/.hermes && sed -i s/a/b/ config.yaml`
    and `cd $HERMES_HOME && perl -pi -e s/a/b/ .env` are the policy file. An absolute or home-relative
    operand needs no `cd`; `sed -i s/a/b/ README.md` and `~/.hermes/config.yaml.bak` stay clean. An
    `ssh host '<command>'` payload is inspected as the remote shell command it is.
    """

    def search(self, text: str) -> str | None:
        if "i" not in text or not _EDITOR_HINT_RE.search(text):
            return None
        if (hit := self._walk(text)) is not None:
            return hit
        # One unbalanced quote (`echo ${x#'}; sed -i ...`) puts the rest of the line inside a phantom
        # quote, where no command word is found. Read the same command again without quote syntax: the
        # operands stay operands (a quoted program is still the skipped program operand), and a body
        # the shell never sees as commands (`cat <<EOF` with a quote in it) ends on the path text.
        if not _has_unbalanced_quote(text):
            return None
        unquoted = _QUOTES_RE.sub("", text)
        return self._walk(unquoted) or _text_hit(unquoted)

    def _walk(self, text: str, depth: int = 0) -> str | None:
        from approval.detection.patterns import (
            _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans,
            _shell_command_segment, _shell_segment_tokens,
        )

        scopes: list[str | None] = [None]  # the directory of each open shell scope, outermost first
        pending: _Pending | str | None = _NO_PENDING
        previous_end = 0
        for word_start, _word_end, word in _iter_shell_command_word_spans(text):
            gap = text[previous_end:word_start]
            pending = _carry(gap, scopes, pending)
            if pending is not _NO_PENDING:
                scopes[-1], pending = pending, _NO_PENDING
            segment = _shell_command_segment(text, word_start)
            previous_end = max(previous_end, word_start + len(segment))
            name = _command_name(_deobfuscate_shell_word_for_detection(word))
            if name is None:
                continue
            tokens = _shell_segment_tokens(segment, 0)
            if tokens is None:  # quoting the tokenizer cannot read: fall back to the path text
                if name in _IN_PLACE_EDITORS and _protected_path_re().search(segment):
                    return segment
            elif name == "cd":
                # A `cd` piped or backgrounded (`ls | cd X && ...`) never reaches this shell.
                pending = (_NO_PENDING if _pipelines_into(gap)
                           else _cd_target(tokens[1:], scopes[-1]))
            elif name == "ssh":
                if (hit := self._remote_hit(tokens[1:], depth)) is not None:
                    return hit
            elif (hit := _editor_hit(name, tokens[1:], scopes[-1])) is not None:
                return hit
        return None

    def _remote_hit(self, args: list[str], depth: int) -> str | None:
        """The protected path a `ssh [options] host <command>` payload rewrites, read as the remote shell would."""
        if depth >= _MAX_REMOTE_DEPTH:
            return None
        index = 0
        while index < len(args) and args[index].startswith("-"):
            # -p 22 (a separate value) versus -p22 / --option=K=V (attached); the value is not the host.
            index += 2 if len(args[index]) == 2 and args[index][1] in _SSH_SHORT_WITH_VALUE else 1
        return self._walk(" ".join(args[index + 1:]), depth + 1)  # args[index] is the destination
