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
sibling or the prose of an `ssh` payload therefore reads as what it is.

Note it stays inside the dangerous (approvable) layer: nothing here is a hardline floor.
"""

import fnmatch
import functools
import posixpath
import re

from approval.detection.parser_budget import _scan_shell
from approval.detection.remote_power import UNREADABLE, _remote_command

IN_PLACE_HERMES_EDIT_DESCRIPTION = "in-place edit of Hermes config/env"

# The in-place editors, versioned names (perl5.38.2, ruby3.3) included.
_EDITOR_NAME_RE = re.compile(r"(sed|perl|ruby)(?:-?[\d.]+)?")
# Cheap gates ahead of the word walk: without an editor word there is nothing to resolve.
_EDITOR_HINT_RE = re.compile(r"\b(?:sed|perl|ruby)")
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
# Commands that may run another shell command: `ssh host '<shell>'` is inspected the same way.
_CARRIERS = frozenset({"cd", "ssh"})
# Programs that hand their argv to another program, which the word walk stops before.
_LAUNCHERS = frozenset({"busybox", "xargs", "find"})
# xargs' options that take the next word as their value (`-n 1`, `-I {}`); the rest are flags.
_XARGS_VALUE_OPTIONS = frozenset("adILnPsE")
# Their long spells, whose value is the next word unless it is attached with `=`.
_XARGS_LONG_VALUE_OPTIONS = frozenset({
    "--arg-file", "--delimiter", "--max-args", "--max-chars", "--max-procs", "--process-slot-var",
})
# `-i`, `-e` and `-l` take an OPTIONAL value, and only attached (`-iI`, `-l2`): the word after them is
# the next token, never their value — swallowing it would hide the command `xargs -iI sed -i …` runs.
_XARGS_OPTIONAL_ATTACHED = frozenset("iel")
_MAX_REMOTE_DEPTH = 3
_MAX_LAUNCHER_DEPTH = 3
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
# command words at all. Flag spelling as loose as the removed rows' (`-i`, `-pi`, `-i.bak`), plus the
# long spelling and the prefixes getopt accepts (`--in-place`, `--in-place=`, `--in`); the gap between
# the two is bounded so a long line of editor words stays linear.
_IN_PLACE_FLAG_RE = re.compile(
    r"\b(?:sed|perl|ruby)\b[^\n;&|]{0,300}?(?:^|\s)(?:-[^\s]*i\b|--in(?:-place)?(?:=|\b))")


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


def _command_name(word: str) -> str | None:
    """``cd``, ``ssh`` or an in-place editor family for a command word, else ``None``."""
    name = _basename(word)
    if name in _CARRIERS or name in _LAUNCHERS:
        return name
    match = _EDITOR_NAME_RE.fullmatch(name)
    return match.group(1) if match else None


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
            start = _expansion_end(word, start - 1)
            continue
        opened = _brace_items(word, start)
        if opened is None:
            return None  # an unclosed list: nothing to expand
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


def _cd_target(args: list[str], cwd: str | None) -> str | None:
    """Directory a `cd` lands in (`~` for a bare `cd`), or ``None`` when it cannot be resolved."""
    redirect_target = False
    for index, token in enumerate(args):
        if not token.strip("<>&"):  # a redirection operator (`2>`, `&>`, `>&1`)
            redirect_target = True
            continue
        if redirect_target:  # its target is a file, not the directory
            redirect_target = False
            continue
        if token.startswith("-") and token != "-":
            continue  # -L / -P / -e
        if token == "-":
            return None  # OLDPWD is not known here
        if token.isdigit() and args[index + 1:index + 2] and args[index + 1][:1] in "<>":
            continue  # the fd number of the redirection that follows (`2>`), not a directory name
        return _resolve(token, cwd)
    return "~"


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


def _is_protected_dir(path: str | None) -> bool:
    """Whether *path* is a directory whose own `config.yaml`/`.env` is protected: the Hermes home, the
    profiles root, or one profile."""
    if path in (_HERMES_HOME, _HERMES_HOME + "/profiles"):
        return True
    if path is None or not path.startswith(_HERMES_HOME + "/"):
        return False
    tail = path[len(_HERMES_HOME) + 1:]
    return tail.startswith("profiles/") and tail.count("/") == 1


# `find` options that come before its paths; every other dash word starts the expression.
_FIND_PATH_OPTION_RE = re.compile(r"-(?:H|L|P|O[0-3]?)$")
# `find` tests whose next word is their value: a `)` or `,` written there is that value (`-name ,`),
# not a shell closer and not GNU find's `,` list operator.
_FIND_VALUE_TESTS = frozenset({
    "-name", "-iname", "-path", "-ipath", "-wholename", "-iwholename", "-lname", "-ilname", "-regex",
    "-iregex", "-printf", "-fprintf", "-maxdepth", "-mindepth", "-type", "-xtype", "-perm", "-user",
    "-group", "-uid", "-gid", "-inum", "-links", "-size", "-mtime", "-mmin", "-ctime", "-cmin",
    "-atime", "-amin", "-newer", "-anewer", "-cnewer", "-used", "-samefile", "-fstype",
    "-fprint", "-fprint0", "-fls",
})
# The few tests whose own words are more than one: `-fprintf FILE FORMAT` takes two.
_FIND_VALUE_ARITY = {"-fprintf": 2}


def _find_value_arity(token: str) -> int:
    """How many words a `find` test takes as its argument (`0` when it takes none)."""
    if token in _FIND_VALUE_ARITY:
        return _FIND_VALUE_ARITY[token]
    return 1 if token in _FIND_VALUE_TESTS else 0


def _find_paths(args: list[str], cwd: str | None) -> list[str]:
    """Every directory a `find` search starts from: its path operands, or `.` when it names none."""
    index = 0
    while index < len(args) and (args[index] == "--" or _FIND_PATH_OPTION_RE.fullmatch(args[index])
                                 or args[index] == "-D"):
        index += 2 if args[index] == "-D" else 1  # -D takes its debug option as the next word
    paths = []
    while index < len(args) and not args[index].startswith(("-", "(", "!", ")")):
        if (resolved := _resolve(args[index], cwd)) is not None:
            paths.append(resolved)
        index += 1
    default = _resolve(".", cwd)
    return paths or ([default] if default is not None else [])


def _find_tokens(expression: list[str]):
    """Yield ``(token, is_value)`` for a `find` expression: the words a value-taking test takes are its
    own arguments, so a `)` or `,` spelled there is a value and neither a closer nor an operator."""
    values_left = 0
    for token in expression:
        is_value = values_left > 0
        values_left = values_left - 1 if is_value else _find_value_arity(token)
        yield token, is_value


# Shell syntax a `-name` pattern can carry: what such a pattern matches is not in the text, so it
# cannot be the reason a search misses a protected file (`find ~/.hermes -name ${x -exec sed -i …`).
_OPAQUE_NAME_RE = re.compile(r"[$`(){}\\]")


def _find_name_filters(expression: list[str]) -> list[tuple[str, bool]]:
    """The `-name`/`-iname` patterns that narrow a `find` expression, and whether each ignores case.

    A negated one (`! -name x`) only narrows its branch, so it is left out; an expression with a
    boolean operator or a group (`-o`, `(`, `)`) is read as unfiltered, since what it reaches cannot
    be told from the text alone."""
    if any(not is_value and token in ("-o", "-or", "(", ")", ",")
           for token, is_value in _find_tokens(expression)):
        return []
    tokens = list(_find_tokens(expression))
    filters = []
    for index, (token, is_value) in enumerate(tokens):
        if is_value or token not in ("-name", "-iname"):
            continue
        if index > 0 and not tokens[index - 1][1] and tokens[index - 1][0] in ("!", "-not"):
            continue  # a negated name only narrows: the branch is taken to reach anything else
        if index + 1 < len(tokens):
            pattern = tokens[index + 1][0]
            if _OPAQUE_NAME_RE.search(pattern):
                return []  # what it matches is not in the text, so it excludes nothing
            filters.append((pattern, token == "-iname"))
    return filters


def _find_expression_start(args: list[str]) -> int:
    """Index where a `find` expression begins, past the options and paths before it."""
    index = 0
    while index < len(args) and (args[index] == "--" or _FIND_PATH_OPTION_RE.fullmatch(args[index])
                                 or args[index] == "-D"):
        index += 2 if args[index] == "-D" else 1  # -D takes its debug option as the next word
    while index < len(args) and not args[index].startswith(("-", "(", "!", ")")):
        index += 1
    return index


def _find_actions(args: list[str]) -> list[tuple[list[str], list[str], bool]]:
    """Each `-exec`/`-execdir` argv, the expression tokens that precede it, and whether it is a dir.

    A `;`, or a `+` right after `{}`, ends an action, and the text of an action is its command's own:
    a `-name` inside one (`-exec echo -name foo ;`) is that command's argument, not a `find` filter,
    and a filter written after an action only narrows the actions that follow it."""
    actions: list[tuple[list[str], list[str], bool]] = []
    expression: list[str] = []
    values_left = 0
    index = _find_expression_start(args)
    while index < len(args):
        token = args[index]
        is_value = values_left > 0  # `-printf -exec …`: that `-exec` is the test's own value
        values_left = values_left - 1 if is_value else _find_value_arity(token)
        if not is_value and token in ("-exec", "-execdir"):
            end = index + 1
            while end < len(args) and args[end] != ";" and not (args[end] == "+" and args[end - 1] == "{}"):
                end += 1
            if end > index + 1:
                actions.append((list(expression), args[index + 1:end], args[index] == "-execdir"))
            index = end + 1
            continue
        expression.append(args[index])
        index += 1
    return actions


def _find_target(expression: list[str], paths: list[str]) -> str | None:
    """The path a `find … -exec … {} +` hands over, when that action can reach a protected file.

    A start path that is a protected directory or the protected file itself settles it; a search from
    somewhere else only counts when the `-name`/`-iname` filters *before* that action can match a
    protected file name, so `find ~/.hermes -name '*.md' -exec sed -i … {} +` stays quiet while
    `-name config.yaml`, `-name '*.yaml'` and an unfiltered `find ~/.hermes -exec … {} +` do not."""
    reachable = [path for path in paths if _is_protected_dir(path) or _is_protected(path)]
    if not reachable:
        return None
    filters = _find_name_filters(expression)
    if not filters:
        return reachable[0]
    for pattern, ignore_case in filters:
        for name in _PROTECTED_FILE_NAMES:
            if fnmatch.fnmatch(name.lower() if ignore_case else name,
                               pattern.lower() if ignore_case else pattern):
                return reachable[0]
    return None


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


def _expansion_end(text: str, index: int) -> int:
    """The index of the `}` closing the `${` expansion at *index*, or the next index after it.

    A `${…}` holds no brace list of its own (`{${HOME}/.hermes/config.yaml,/tmp/x}` is one list), and an
    expansion that never closes is left as the plain text it is."""
    close = text.find("}", index + 2)
    return close + 1 if close >= 0 else index + 2  # an unclosed `${` is stepped over as text


def _line_end(text: str, index: int) -> int:
    """The index of the newline ending the line *index* is on (the text's length when there is none)."""
    newline = text.find("\n", index)
    return len(text) if newline < 0 else newline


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
            index = _expansion_end(text, index)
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
            close = bounded.find("}", index + 2)
            if 0 <= close < _line_end(bounded, index):
                expansion_until = close + 1  # a `(`/`)` of the expansion is the expansion's own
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
            close = bounded.find("}", index + 2)
            if 0 <= close < _line_end(bounded, index):
                expansion_until = close + 1  # a `(`/`)` of the expansion is the expansion's own
            continue
        if char in "<>":
            redirect_end = next_index
            continue
        if char == "(":
            if not _mid_word_paren(bounded, index, start, opening=True):
                depth += 1
            continue
        if char == ")":
            depths[index] = depth
            if depth:
                if not _mid_word_paren(bounded, index, start):
                    depth -= 1
                continue
            break  # the `)` that ends this command: what follows is another command's
        if char in ";&|\n":
            if char == "&" and (redirect_end == index or bounded.startswith(">", next_index)):
                continue  # the `&` of `2>&1` / `&>`
            if char == "|" and redirect_end == index:
                continue  # the `|` of `>|`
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
    for kind, index, _next_index, quote in _scan_shell(
            text, pos, end, subst="uq", comments=True):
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


def _launcher_words(segment: str) -> list[str]:
    r"""The words of a bounded launcher segment, with redirects stripped.

    `shell_commands._words` hands a substitution back in pieces (`$`, `(`, `echo`, …), which would
    split `xargs -n $(echo 1)0 sed -i … ~/.hermes/config.yaml`'s own value away from its option, so the
    segment is read word by word with the redirects skipped first (`xargs < files.txt sed -i …`)."""
    words: list[str] = []
    pos, end = 0, len(segment)
    while pos < end:
        if (after := _skip_redirect(segment, pos, end)) != pos:
            pos = after
            continue
        if segment[pos].isspace():
            pos += 1
            continue
        word, pos = _word_at(segment, pos, end)
        words.append(word)  # an empty `''` is a word of its own (`busybox sed -i '' s/a/b/ …`)
    return words


def _find_words(text: str, start: int, cap: int | None = None) -> list[str]:
    """The words a `find` command at *start* is given, up to the boundary of that command.

    A `find` expression spends `;` on its `-exec … ;` actions and `(`/`)` on its escaped groups (which
    the normalizer leaves bare), and a second command may follow it: the walk stops at the shell
    operators that end the command — a `#` comment, `&&`, `||`, a pipe, a newline, and a `;` outside an
    open action — honors the `&`/`|` of a redirection (`2>&1`, `&>`, `>|`) the way a command segment
    does, and reads each word with the same redirect-aware reader, a `(`/`)` as its own word."""
    from approval.detection.patterns import _is_shell_comment_start

    words: list[str] = []
    pos, in_action, parens, values_left = start, False, 0, 0
    end = min(len(text), cap) if cap is not None else len(text)
    bounded = text[:end] if end < len(text) else text  # a backtick scope ends where the cap does
    while pos < end:
        if (after := _skip_redirect(bounded, pos, end)) != pos:
            pos = after
            continue
        char = bounded[pos]
        if char != "\n" and char.isspace():
            pos += 1
            continue
        if char == "#" and _is_shell_comment_start(bounded, pos):
            break  # a comment runs to the end of its line: it is not one of find's words
        if char in "\n;&|":
            if char == ";" and in_action:
                words.append(char)  # the `;` that ends an -exec action, not the end of the command
                in_action = False
                pos += 1
                continue
            break
        if in_action:
            # An action's own command keeps its words whole (`env FOO=a)b sed -i …` hands `FOO=a)b`
            # over as one argument), so it is read the way a launcher's segment is.
            value, pos = _word_at(bounded, pos, end)
            words.append(value)
            if value == ";" or (value == "+" and words[-2:-1] == ["{}"]):
                in_action = False  # a quoted `;` ends an action the way the shell hands it over
            continue
        if values_left > 0 and char not in "\n;&|#":
            # Every word a test before it takes is that test's own, whatever it spells: a `)` of its
            # own (`-name x\)`), a group (`-regex \\(.*config.yaml\\)`) or a bare comma (`-name ,`).
            value, pos = _word_at(bounded, pos, end)
            words.append(value)
            values_left -= 1
            continue
        if char in "()":
            # The normalized text leaves `\(`/`\)` bare, and the word reader drops a bare `(`: the
            # grouping of an expression has to survive as a word of its own. A `)` no group here opened
            # belongs to a substitution around this command (`diff <(find …)`).
            if char == ")" and parens == 0:
                break
            parens = max(0, parens + (1 if char == "(" else -1))
            words.append(char)
            pos += 1
            continue
        token, word_end = _word_at(bounded, pos, end, parens=True)
        if word_end <= pos:
            pos += 1
            continue
        is_value = not in_action and values_left > 0  # a test's own word, whatever it spells
        values_left = (values_left - 1 if is_value else _find_value_arity(token)) if not in_action else 0
        words.append(token)
        if not is_value:
            if not in_action and token in ("(", ")"):  # a quoted group is still a group of the expression
                parens = max(0, parens + (1 if token == "(" else -1))
            if token in ("-exec", "-execdir"):
                in_action = True
            elif in_action and (token == ";" or (token == "+" and words[-2:-1] == ["{}"])):
                in_action = False  # `+` ends an action only right after `{}` (`-exec echo + {} ;` does not)
        pos = word_end
    return words


def _xargs_command(args: list[str]) -> int:
    """Index of the command `xargs` runs, past its own options (GNU's grammar, `--` included)."""
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            return index + 1
        if not token.startswith("-") or token == "-":
            return index
        index += 1
        if token.startswith("--"):
            name, equals, _ = token.partition("=")
            index += bool(name in _XARGS_LONG_VALUE_OPTIONS and not equals)
            continue
        for position, char in enumerate(token[1:]):
            if char in _XARGS_OPTIONAL_ATTACHED:
                break  # `-iI` / `-l2`: an attached value only, the next word belongs to the command
            if char in _XARGS_VALUE_OPTIONS:
                # `-n1` carries its value, `-0n 1` takes the next word (a bundle ends on the value).
                index += position == len(token) - 2
                break
    return index


def _find_depths(args: list[str]) -> tuple[int | None, int]:
    """The ``-maxdepth`` / ``-mindepth`` a `find` expression asks for; the last of each wins.

    Both bound (and `-mindepth 1` drops the start path itself from the entries), and an unreadable
    depth is unbounded, as `find` treats it."""
    maxdepth: int | None = None
    mindepth = 0
    in_action = False
    values_left = 0
    for index in range(_find_expression_start(args), len(args)):
        argument = args[index]
        if in_action:
            if argument == ";" or (argument == "+" and args[index - 1:index] == ["{}"]):
                in_action = False
            values_left = 0  # an action's command arms nothing, as in `_find_words`
            continue
        is_value = values_left > 0  # a test's own word (`-fprintf -maxdepth 0`) bounds nothing
        values_left = values_left - 1 if is_value else _find_value_arity(argument)
        if is_value:
            continue
        if argument in ("-exec", "-execdir"):
            in_action = True
        elif argument in ("-maxdepth", "-mindepth") and index + 1 < len(args):
            try:
                value: int | None = max(0, int(args[index + 1]))
            except ValueError:
                value = None
            if argument == "-maxdepth":
                maxdepth = value
            else:
                mindepth = 0 if value is None else value
    return maxdepth, mindepth


def _launcher_candidates(
    name: str, args: list[str], cwd: str | None,
) -> list[tuple[list[str], str | None, tuple]]:
    """Each program a launcher word hands over, as ``(its argv, the path `{}` stands for, dirs)``.

    `busybox APP`, `xargs [options] CMD`, and every `find … -exec/-execdir CMD … {} ;|+` — whose
    placeholder is only set when that action's own expression can reach a protected file. An
    `-execdir` action runs in the directory of each file found, so a relative operand there resolves
    against every protected directory the search reaches."""
    if name == "busybox":  # busybox [applet] [args...]
        return [(args, None, (cwd,))]
    if name == "xargs":  # xargs [options] [command [args...]]
        return [(args[_xargs_command(args):], None, (cwd,))]
    paths = _find_paths(args, cwd)  # find [paths] [expression] -exec|-execdir [args...] {} ;|+
    maxdepth, mindepth = _find_depths(args)
    reached: list[str] = []
    for path in (candidate for candidate in paths if _is_protected_dir(candidate) or _is_protected(candidate)):
        if mindepth == 0:
            # The start path is itself an entry (`-mindepth 1` drops it), and `-execdir` runs beside it.
            reached.append(posixpath.dirname(path))
        if _is_protected(path):
            continue  # a file named directly: only the directory beside it can hold a relative operand
        if maxdepth is None or maxdepth >= 1:
            reached.append(path)  # depth-1 entries live directly in the start directory
            if path == f"{_HERMES_HOME}/profiles" and (maxdepth is None or maxdepth >= 2):
                reached.append(f"{path}/_")  # a deeper entry lives inside one profile directory
    # `-execdir` runs in the directory of each file found, so the caller's own directory says nothing
    # about the operand (`cd ~/.hermes && find /tmp/project/config.yaml -execdir sed -i … config.yaml`).
    # A relative operand of an `-execdir` action resolves against the directory of the file found, so
    # the caller's own directory says nothing about it (an explicit `~/.hermes/config.yaml` operand
    # still counts, which is what the empty fallback keeps).
    return [(action, _find_target(expression, paths), (tuple(dict.fromkeys(reached)) or (None,))
             if is_execdir else (cwd,))
            for expression, action, is_execdir in _find_actions(args)]


def _launched_editors(
    name: str, args: list[str], cwd: str | None, depth: int = 0,
    outer: tuple[str | None, tuple] | None = None,
) -> list[tuple[str, list[str], str | None, tuple]]:
    """The in-place editors a launcher word runs, as ``(family, the editor's own args)``.

    `busybox sed -i …`, `xargs [-options] sed -i …` and every `find … -exec/-execdir sed -i … {} ;|+`
    hand their argv to a program the word walk stops at. Each argv is peeled the way a command segment
    is — env assignments and wrappers (`sudo`, `env`, `nice`, …) included — so the editor behind them
    is read even as `xargs sudo sed -i …` or `find … -exec env LC_ALL=C sed -i … {} +`."""
    from approval.detection.shell_commands import _as_text, _commands

    launched: list[tuple[str, list[str], str | None, tuple]] = []
    for candidate, placeholder, directories in _launcher_candidates(name, args, cwd):
        if outer is not None:
            # A launcher inside an action (`find … -exec busybox sed -i … {} +`) hands that action's
            # own `{}` and its `-execdir` directories on to the editor it starts.
            placeholder = outer[0] if outer[0] is not None else placeholder
            directories = outer[1] or directories
        for command in _commands(_as_text(candidate)):
            if (family := _command_name(command.name)) in _IN_PLACE_EDITORS:
                launched.append((family, command.argv[1:], placeholder, directories))
            elif depth < _MAX_LAUNCHER_DEPTH and command.name in _LAUNCHERS:
                # A nested `find` names its own paths, so it takes none of this action's `{}`/directories
                # (`cd ~/.hermes && busybox find /tmp -execdir sed -i … config.yaml ;` runs nowhere).
                inner = None if command.name == "find" else (placeholder, directories)
                launched.extend(_launched_editors(command.name, command.argv[1:], cwd, depth + 1, inner))
                break  # this launcher reads the rest of its own command itself (the peeler only
                # guesses at `find … -execdir CMD`, and that guess would carry these directories)
    return launched


def _editor_hit(
    editor: str, args: list[str], cwd: str | None, placeholder: str | None = None,
) -> str | None:
    """The protected path one in-place editor invocation rewrites, if any."""
    in_place, programs, operands = _file_operands(editor, args)
    if not in_place:
        return None
    # A program word is normally a script, but an in-place editor spelled with the policy file there
    # (`sed${IFS}-i ~/.hermes/config.yaml`, or an `-e ''` the normalizer empties) rewrites it too, and
    # the rows this replaced prompted for it.
    for word in (*operands, *programs):
        if _protected_word(word, cwd):
            return word
    # `find <path> … -exec sed -i … {} +` names its file at run time, so the search decides (see
    # `_find_target`): the caller passes that path only when it can reach a protected file.
    if placeholder is not None and (not operands or any("{}" in word for word in operands)):
        return placeholder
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
    directory for the command that follows it in the same shell, so
    `cd ~/.hermes && sed -i s/a/b/ config.yaml` and `cd $HERMES_HOME && perl -pi -e s/a/b/ .env` are
    the policy file. An absolute or home-relative operand needs no `cd`; `sed -i s/a/b/ README.md` and
    `~/.hermes/config.yaml.bak` stay clean. An `ssh host '<command>'` payload is inspected as the
    remote shell command it is.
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
            _COMMAND_WRAPPER_WORDS, _deobfuscate_shell_word_for_detection,
            _iter_shell_command_word_spans, _shell_command_segment, _shell_segment_tokens,
        )
        from approval.detection.self_repo_guard import _scope_keys

        spans = sorted(_iter_shell_command_word_spans(text))
        # Each word's own enclosing `(`/`$(`/backtick: an assignment or an option value before it
        # (`FOO=$(true) cd X`, `sudo -u $(whoami) cd X`) opened and closed its own scope.
        scopes = _scope_keys(text, [word_start for word_start, _end, _word in spans])
        closers = _scope_closers(text)  # every scope's closer, in one pass over the command
        directories: dict[tuple[int, ...], str | None] = {(): None}  # what each shell scope reached
        pending: dict[tuple[int, ...], str | None] = {}  # the `cd` its next command will see
        last_end: dict[tuple[int, ...], int] = {}  # end of the last command read in that scope
        for word_start, word_end, word in spans:
            scope = scopes[word_start]
            chain = [scope[:depth_] for depth_ in range(len(scope), -1, -1)]
            cap = _scope_cap(text, scope, closers, word_start)
            segment = _segment(text, word_start, cap)
            deobfuscated = _deobfuscate_shell_word_for_detection(word)
            # A wrapper's segment runs on into the program after it, so only a program word ends a
            # command; the end is what tells a later word it is inside this one.
            command_end = (word_end if _basename(deobfuscated) in _COMMAND_WRAPPER_WORDS
                           else word_start + len(segment))
            # A scope whose own command is still open (`echo $(` around us) has an end past this word:
            # its text is inside that command, so the gap starts after every *finished* one.
            gap = text[max((end for key in chain if (end := last_end.get(key, 0)) <= word_start),
                           default=0):word_start]
            for key in chain:
                if word_start < last_end.get(key, 0):
                    continue  # inside that scope's still-open command: the `$(true)` of `cd /tmp/$(true)`
                # The `cd` this scope was about to reach: an operator between it and this command (a
                # pipe binding the command that ran it) means it never moved this shell.
                if key in pending:
                    if _blocked(text[last_end.get(key, 0):word_start]):
                        pending.pop(key)
                    else:
                        directories[key] = pending.pop(key)
                last_end[key] = command_end
            directory = _carried(chain, directories)
            directories[scope] = directory
            name = _command_name(deobfuscated)
            if name is None:
                continue
            # A launcher's own argv is read with the redirect-aware reader: its own segment for
            # `busybox`/`xargs` (`xargs < files.txt sed -i …`, `2>&1`), and the expression reader for
            # `find`, whose `-exec … ;` actions and escaped groups spend the segment's boundaries.
            if name == "find":
                tokens = _find_words(text, word_start, cap)
            elif name in _LAUNCHERS:
                tokens = _launcher_words(segment)
            else:
                tokens = _shell_segment_tokens(segment, 0)
            if tokens is None:  # quoting the tokenizer cannot read: fall back to the path text
                if name in _IN_PLACE_EDITORS and _protected_path_re().search(segment):
                    return segment
            elif name == "cd":
                # A `cd` piped from another process (`ls | cd X`) never moves this shell; one that is
                # merely backgrounded (`cd X &`) still ran here, and the operator after it decides.
                if not _pipes_into(gap):
                    pending[scope] = _cd_target(tokens[1:], directory)
            elif name in _LAUNCHERS:
                if (hit := self._launcher_hit(name, tokens[1:], directory)) is not None:
                    return hit
            elif name == "ssh":
                if (hit := self._remote_hit(_segment(text, word_end, cap), depth)) is not None:
                    return hit
            elif (hit := _editor_hit(name, tokens[1:], None if "-execdir" in gap else directory)) is not None:
                # An `-execdir` action's command resolves its relative operands against the file it finds,
                # not against this shell's directory (`cd ~/.hermes && busybox find /tmp -execdir …`).
                return hit
        return None

    def _launcher_hit(self, name: str, args: list[str], cwd: str | None) -> str | None:
        """The protected path an in-place editor behind a launcher (`busybox`, `xargs`, `find`) rewrites."""
        for family, launched, placeholder, directories in _launched_editors(name, args, cwd):
            for directory in directories:
                if (hit := _editor_hit(family, launched, directory, placeholder)) is not None:
                    return hit
        return None

    def _remote_hit(self, rest: str, depth: int) -> str | None:
        """The protected path an `ssh [options] host <command>` payload rewrites, read as ssh does."""
        if depth >= _MAX_REMOTE_DEPTH:
            return None
        remote = _remote_command(rest)
        if remote == UNREADABLE:  # a redirect among ssh's own words: read the text instead
            return _text_hit(rest)
        return self._walk(remote, depth + 1) if remote else None
