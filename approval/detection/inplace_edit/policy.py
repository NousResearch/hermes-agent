"""Which file an operand names: the protected Hermes paths, and how a word spells one.

A `cd`/`find` operand resolves to the policy file here (`.bak` siblings and quoted replacement programs
are not it), a shell brace list names each file it expands to, and the flags of `sed`, `perl` and `ruby`
say which argument is the program and which are the file operands.
"""

import functools
import posixpath
import re

from approval.detection.inplace_edit.shell import _valid_param_expansion_end


IN_PLACE_HERMES_EDIT_DESCRIPTION = "in-place edit of Hermes config/env"


# The in-place editors, versioned names (perl5.38.2, ruby3.3) included.
_EDITOR_NAME_RE = re.compile(r"(sed|perl|ruby)(?:-?[\d.]+)?")


# Cheap gates ahead of the word walk: without an editor word there is nothing to resolve.
_EDITOR_HINT_RE = re.compile(r"\b(?:sed|perl|ruby)")


# Commands that may run another shell command: `ssh host '<shell>'` is inspected the same way.
_CARRIERS = frozenset({"cd", "ssh"})


# Short letters that take the PROGRAM as their value: sed's -e script / -f file, perl's -e / -E
# script, ruby's -e script (its -E is an encoding, a plain value below).
_SCRIPT_SOURCE_SHORT = {"sed": frozenset("ef"), "perl": frozenset("eE"), "ruby": frozenset("e")}


# Short letters whose value is the rest of the token or the next word: sed's -l lines, perl's
# -I/-M/-m/-F, ruby's -I/-C/-E/-r/-F. A value is data, so it ends the flag cluster (`-Mfeature`,
# `-I/tmp/dir` are not more flags).
_VALUE_SHORT = {"sed": frozenset("l"), "perl": frozenset("IMmF"), "ruby": frozenset("ICEFr")}


# perl's -x and ruby's -K attach their value to the flag itself, so the cluster ends there without
# taking the next word (`ruby -K -i -pe` keeps -i a flag). perl's -0 also attaches, but only its octal
# digits do, so the flag walk skips those and keeps reading the switches after them.
_ATTACHED_VALUE_SHORT = {"perl": frozenset("x"), "ruby": frozenset("K")}


_SCRIPT_SOURCE_LONG = frozenset({"--expression", "--file"})


_IN_PLACE_EDITORS = frozenset(_SCRIPT_SOURCE_SHORT)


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


# An editor word carrying an in-place flag, for a command whose quoting keeps the walk from finding
# command words at all. Flag spelling as loose as the removed rows' (`-i`, `-pi`, `-i.bak`), plus the
# long spelling and the prefixes getopt accepts (`--in-place`, `--in-place=`, `--in`); the gap between
# the two is bounded so a long line of editor words stays linear.
_IN_PLACE_FLAG_RE = re.compile(
    r"\b(?:sed|perl|ruby)\b[^\n;&|]{0,300}?(?:^|\s)(?:-[^\s]*i\b|--in(?:-place)?(?:=|\b))")


def _is_absolute(word: str) -> bool:
    return word.startswith(("/", "\\")) or bool(re.match(r"[a-z]:", word))


def _spelled(word: str, cwd: str | None) -> str | None:
    """A file operand with its home spelling folded and a relative one joined to *cwd*.

    ``None`` when the operand LEADS with an expansion this cannot evaluate (`$DIR/x`, `~other/x`); one
    further in (`config.yaml${u}`) stays, since a caller splits it off before `.`/`..` collapse."""
    lowered = word.lower()
    for spelling, root in _HOME_SPELLINGS:
        if lowered == spelling or lowered.startswith(spelling + "/"):
            return root + word[len(spelling):]
    if word.startswith(("$", "~")):
        return None
    if not _is_absolute(word):
        return None if cwd is None else f"{cwd}/{word}"
    return word


def _resolve(word: str, cwd: str | None) -> str | None:
    """A file operand as a canonical path (`~` = user home), or ``None`` when it cannot be read.

    A relative operand resolves against the tracked `cd`. An expansion this cannot evaluate stays
    unknown rather than guessed, and so does a `..` that would climb above an unknown directory."""
    path = _spelled(word, cwd)
    if path is None:
        return None
    path = posixpath.normpath(path)
    return None if path.startswith("..") else path


def _brace_list(word: str) -> tuple[str, list[str], str] | None:
    """The first brace list of *word* that a shell would expand, as ``(prefix, items, suffix)``.

    The list ends at its own `}` (a nested `{…}` is stepped over) and only a comma at that depth splits
    it, so `{${HOME}/.hermes/config.yaml,/tmp/x}` holds two spellings. A `${…}` parameter expansion is
    not a list, and neither is a `{…}` without a comma."""
    start = 0
    while (start := word.find("{", start)) >= 0:
        if start and word[start - 1] == "$":
            start = _valid_param_expansion_end(word, start - 1, len(word)) or start + 1
            continue
        opened = _brace_items(word, start)
        if opened is None:
            start += 1  # an unmatched `{` names itself: a later list still expands
            continue
        items, end = opened
        if len(items) > 1:
            return word[:start], items, word[end + 1:]
        start = end + 1
    return None


def _brace_items(word: str, start: int) -> tuple[list[str], int] | None:
    """The items of the brace list opening at *start*, and the index of its closing ``}``."""
    items: list[str] = []
    depth, piece, index = 0, start + 1, start + 1
    while index < len(word):
        char = word[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            if not depth:
                items.append(word[piece:index])
                return items, index
            depth -= 1
        elif char == "," and not depth:
            items.append(word[piece:index])
            piece = index + 1
        index += 1
    return None


def _brace_branches(word: str, limit: int = 64) -> list[str]:
    """The spellings a word's brace lists name (`config.yaml{,.bak}` -> both spellings).

    Every list is expanded, as a shell does (`~/.{hermes,tmp}/config.{yaml,yml}` names four spellings),
    up to *limit* of them; a word without a list comes back as it is."""
    branches = [word]
    while (expanded := _expand_brace_lists(branches, limit)) is not None:
        branches = expanded
    return branches


def _expand_brace_lists(branches: list[str], limit: int) -> list[str] | None:
    """One round of brace expansion over *branches*, or ``None`` when nothing was left to expand."""
    expanded: list[str] = []
    changed = False
    for branch in branches:
        parts = _brace_list(branch)
        if parts is None:
            expanded.append(branch)
            continue
        prefix, items, suffix = parts
        if len(expanded) + len(items) > limit:
            expanded.append(branch)  # a list too wide to follow: the word stays as it is
            continue
        expanded.extend(prefix + item + suffix for item in items)
        changed = True
    return expanded if changed else None


def _protected_word(word: str, cwd: str | None) -> bool:
    """Whether an operand names the Hermes policy/credential path, or expands to one."""
    return any(_protected_operand(branch, cwd) for branch in _brace_branches(word))


def _protected_operand(word: str, cwd: str | None) -> bool:
    """Whether one spelling is the Hermes policy/credential path, or a word that expands into it.

    The whole resolved path counts first, so a profile may be a glob
    (`~/.hermes/profiles/*/config.yaml`) and an env file may carry one (`profiles/work*/.env`). Then
    the part before an expansion: the name's own tail (a globbed profile as the directory, as in
    `profiles/*/config.yaml*`) and the word's own tail (`${u/x/ }` holds a slash of its own) — split
    while the home spelling is folded and `..` is still literal, so a suffix cannot normalize the
    name into another one (`config.yaml${u/../}`)."""
    if (path := _resolve(word, cwd)) is not None and _is_protected(path):
        return True
    spelled = _spelled(word, cwd)
    if spelled is None:  # a relative operand whose directory is unknown: only its own prefix helps
        prefix = _EXPANSION_TAIL_RE.split(word, maxsplit=1)[0]
        return prefix != word and _is_protected(_resolve(prefix, cwd) or "")
    directory, name = posixpath.split(spelled)
    trimmed = _EXPANSION_TAIL_RE.split(name, maxsplit=1)[0]
    prefix = _EXPANSION_TAIL_RE.split(spelled, maxsplit=1)[0]
    return (trimmed != name and _is_protected(posixpath.normpath(f"{directory}/{trimmed}"))) or (
        prefix != spelled and _is_protected(posixpath.normpath(prefix)))


def _is_protected(path: str) -> bool:
    """*path* is a Hermes policy/credential file: the home's own, or a profile's (one, laid out the same)."""
    if not path.startswith(_HERMES_HOME + "/"):
        return False
    parts = path[len(_HERMES_HOME) + 1:].split("/")
    if parts[0] == "profiles":
        parts = parts[2:]
    return len(parts) == 1 and parts[0] in _PROTECTED_FILE_NAMES


def _is_in_place_long(editor: str, option: str) -> bool:
    """`--in-place`, and for sed the unambiguous getopt_long prefixes of it (`--in`, `--in=.bak`)."""
    if option == "--in-place":
        return True
    return editor == "sed" and len(option) >= 3 and "--in-place".startswith(option)


def _option_value(args: list[str], index: int) -> tuple[str | None, int]:
    """The word an option takes as its value, unless there is none or it is itself an option.

    An empty value is already gone (`''` is deleted by the normalizer), so the word after such an
    option can be the FILE operand: keeping it as a program word is what makes
    `sed -i -e '' ~/.hermes/config.yaml` prompt, and never taking a dash-led word keeps
    `perl -I '' -pi` reading `-pi` as flags."""
    following = args[index] if index < len(args) else None
    if following is None or following.startswith("-"):
        return None, index
    return following, index + 1


def _file_operands(editor: str, args: list[str]) -> tuple[bool, list[str], list[str]]:
    """``(in-place flag, program words, FILE operand words)`` of one sed/perl/ruby invocation.

    Option grammar, not text search: `-e`/`--expression`/`-f`/`--file` take a program (the rest of the
    token, or the next word), and sed/perl/ruby take one program operand when none of those was given
    (sed's script, perl/ruby's script file). `-i` takes a backup suffix the same way, so the rest of
    its token is a suffix and not another option. Everything after `--` is a file operand."""
    script_short = _SCRIPT_SOURCE_SHORT[editor]
    value_short = _VALUE_SHORT[editor]
    attached_only = _ATTACHED_VALUE_SHORT.get(editor, frozenset())
    in_place, programs, operands, script_seen, options = False, [], [], False, True
    index = 0
    while index < len(args):
        token = args[index]
        index += 1
        if options and token == "--":
            options = False
            continue
        if options and token.startswith("-") and token != "-":
            if token.startswith("--"):
                option, equals, _ = token.partition("=")
                if option in _SCRIPT_SOURCE_LONG:
                    script_seen = True
                    if not equals:
                        value, index = _option_value(args, index)
                        if value is not None:
                            programs.append(value)
                elif _is_in_place_long(editor, option):
                    in_place = True
                continue
            cluster = token[1:]
            position = 0
            while position < len(cluster):
                char = cluster[position]
                if char == "i":
                    in_place = True  # -i[SUFFIX]: the rest of the token is the backup suffix
                    break
                if char == "0" and editor == "perl":
                    # perl's -0 takes only its own octal digits (`-0777pi`): they are the value, and the
                    # switches after them still count.
                    position += 1
                    while position < len(cluster) and cluster[position] in "01234567":
                        position += 1
                    continue
                if char in attached_only:
                    break
                if char not in script_short and char not in value_short:
                    position += 1
                    continue
                if char in script_short:
                    script_seen = True
                if position == len(cluster) - 1:  # the option ends the token: its value is the next word
                    value, index = _option_value(args, index)
                    if char in script_short and value is not None:
                        programs.append(value)
                break
        elif not script_seen:  # the program itself, not a file to rewrite
            script_seen = True
            programs.append(token)
        else:
            operands.append(token)
    return in_place, programs, operands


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
