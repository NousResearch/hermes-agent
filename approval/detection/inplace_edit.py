"""`sed -i` / `perl -i` / `ruby -i` on a Hermes config.yaml or env file.

Moved out of :mod:`approval.detection.patterns` (size cap): ``DANGEROUS_PATTERNS_COMPILED`` swaps this
matcher in for its rows. Those rows searched the whole command for a protected path, so
``cd ~/.hermes && sed -i s/a/b/ config.yaml`` was unflagged — after the `cd` the operand is a bare
relative word with nothing to bind it to the policy file, so the agent could rewrite its own
approvals — while a path inside a quoted replacement program
(``sed -i 's|~/.hermes/config.yaml|x|' README.md``) or a `.bak` sibling tripped a prompt.

This matcher reads the command shape instead: `cd` state carries through `&&` / `;`, the in-place
flag comes from the option grammar, and only FILE operands are resolved — so program text and
siblings stay quiet.
"""

import functools
import posixpath
import re

from approval.detection.parser_budget import _scan_shell

IN_PLACE_HERMES_EDIT_DESCRIPTION = "in-place edit of Hermes config/env"

# The in-place editors, versioned names (perl5.38.2, ruby3.3) included.
_EDITOR_NAME_RE = re.compile(r"(sed|perl|ruby)(?:-?[\d.]+)?")
# Cheap gates ahead of the word walk: without an editor word there is nothing to resolve.
_EDITOR_HINT_RE = re.compile(r"\b(?:sed|perl|ruby)")
# Which short option letters take the program as a value: sed's -e script / -f file, perl's and
# ruby's -e / -E script. Any character before them is another flag (`-pi` = -p + -i).
_SCRIPT_SOURCE_SHORT = {"sed": frozenset("ef"), "perl": frozenset("eE"), "ruby": frozenset("eE")}
_SCRIPT_SOURCE_LONG = frozenset({"--expression", "--file"})
_IN_PLACE_EDITORS = frozenset(_SCRIPT_SOURCE_SHORT)
# Operators after which a `cd` still governs the next command. A pipeline (`|`, `||`, `&`) runs it
# in a subshell, so the parent directory is left alone; a `(`/`{` group inherits it.
_SEPARATOR_OPERATORS = frozenset({"&&", "||", ";", "|", "&", "(", "{"})
_CD_CARRYING_OPERATORS = frozenset({"&&", ";", "\n", "(", "{"})
_CD_DROPPING_OPERATORS = frozenset({"|", "||", "&"})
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
# Text after a protected path that can still expand away and name it: `$u`, `${u:+\ }` and `{,\ }`
# splice the word (`config.yaml` and `config.yaml ` both reach the file), `$(...)` substitutes it.
# Those prompt rather than resolve; anything else after the name (`.bak`, `-old`) is a sibling.
_EXPANSION_TAIL_RE = re.compile(r"[${`]")
_QUOTES_RE = re.compile(r"['\"]")
# An editor word carrying an in-place flag, for a command whose quoting keeps the walk from finding
# command words at all. Flag spelling as loose as the removed rows' (`-i`, `-pi`, `-i.bak`); the gap
# between the two is bounded so a long line of editor words stays linear.
_IN_PLACE_FLAG_RE = re.compile(r"\b(?:sed|perl|ruby)\b[^\n;&|]{0,300}?(?:^|\s)-[^\s]*i\b")


def _has_unbalanced_quote(text: str) -> bool:
    """A quote left open when the command ends, so the word walk cannot tell a command from prose."""
    state = None
    for kind, index, _end, _quote in _scan_shell(text, comments=True):
        if kind == "quote":
            state = None if state else text[index]
    return state is not None


def _operator_before(command: str, start: int) -> str | None:
    """The list operator (or bare newline) introducing the command at *start*."""
    head = command[:start].rstrip()
    for tail in (head[-2:], head[-1:]):
        if tail in _SEPARATOR_OPERATORS:
            return tail
    return "\n" if "\n" in command[len(head):start] else None


def _editor_name(word: str) -> str | None:
    """``cd`` or an in-place editor family for a command word, else ``None``."""
    name = re.split(r"[\\/]", word)[-1].strip("\"'").lower().removesuffix(".exe")
    if name == "cd":
        return "cd"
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


def _protected_word(word: str, cwd: str | None) -> bool:
    """Whether a file operand names a protected file, exactly or through a suffix that can become it."""
    if (path := _resolve(word, cwd)) is not None and _is_protected(path):
        return True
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
    for token in args:
        if token.startswith("-") and token != "-":
            continue  # -L / -P / -e
        if token == "-":
            return None  # OLDPWD is not known here
        return _resolve(token, cwd)
    return "~"


def _file_operands(editor: str, args: list[str]) -> tuple[bool, str | None, list[str]]:
    """``(in-place flag, program word, FILE operand words)`` of one sed/perl/ruby invocation.

    Option grammar, not text search: an `-e`/`--expression`/`-f`/`--file` value — attached
    (`-e's/a/b/'`) or its own word — is program text, and so is the single program operand
    sed/perl/ruby take when no such option was given (sed's script, perl/ruby's script file).
    Everything after `--` is an operand."""
    script_short = _SCRIPT_SOURCE_SHORT[editor]
    in_place, program, operands, program_seen, options = False, None, [], False, True
    index = 0
    while index < len(args):
        token = args[index]
        index += 1
        if options and token == "--":
            options = False
        elif options and token.startswith("-") and token != "-":
            if token.startswith("--"):
                option, _, value = token.partition("=")
                if option in _SCRIPT_SOURCE_LONG:
                    program_seen = True
                    index += 0 if value else 1
                elif option == "--in-place" or token.startswith("--in-place="):
                    in_place = True
                continue
            cluster = token[1:].split(".", 1)[0]  # a backup suffix (-i.bak) is not another flag
            for position, char in enumerate(cluster):
                if char in script_short:
                    program_seen = True
                    index += position == len(cluster) - 1
                    break
                in_place = in_place or char == "i"
        elif not program_seen:
            program_seen, program = True, token  # the program itself, not a file to rewrite
        else:
            operands.append(token)
    return in_place, program, operands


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
    operand needs no `cd`; `sed -i s/a/b/ README.md` and `~/.hermes/config.yaml.bak` stay clean.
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

    def _walk(self, text: str) -> str | None:
        from approval.detection.patterns import (
            _deobfuscate_shell_word_for_detection, _iter_shell_command_word_spans,
            _shell_command_segment, _shell_segment_tokens,
        )

        cwd: str | None = None
        pending: str | None = None  # the directory the last `cd` asked for
        for word_start, _end, word in _iter_shell_command_word_spans(text):
            if pending is not None:
                operator = _operator_before(text, word_start)
                if operator in _CD_CARRYING_OPERATORS:
                    cwd, pending = pending, None
                elif operator in _CD_DROPPING_OPERATORS:
                    pending = None
            name = _editor_name(_deobfuscate_shell_word_for_detection(word))
            if name is None:
                continue
            segment = _shell_command_segment(text, word_start)
            tokens = _shell_segment_tokens(segment, 0)
            if tokens is None:  # quoting the tokenizer cannot read: fall back to the path text
                if name in _IN_PLACE_EDITORS and _protected_path_re().search(segment):
                    return segment
            elif name == "cd":
                pending = _cd_target(tokens[1:], cwd)
            elif name in _IN_PLACE_EDITORS:
                in_place, program, operands = _file_operands(name, tokens[1:])
                if not in_place:
                    continue
                # The program word is normally a script; an in-place editor spelled with the policy file
                # there (`sed${IFS}-i ~/.hermes/config.yaml`) is a rewrite of it that sed rejects, and the
                # rows this replaced prompted for it.
                for operand in (*operands, *((program,) if program else ())):
                    if _protected_word(operand, cwd):
                        return operand
        return None
