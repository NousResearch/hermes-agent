"""What a `find` command hands to another program.

Its paths, expression, actions and depths: `-exec/-execdir CMD … {} ;|+` names its file at run time, so
which directories an action can reach decides whether `{}` — or a relative operand — is the policy file.
"""

import fnmatch
import re
from approval.detection.inplace_edit.policy import (
    _HERMES_HOME, _PROTECTED_FILE_NAMES, _is_protected, _resolve
)
from approval.detection.inplace_edit.shell import (
    _skip_redirect, _word_at
)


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


# Shell syntax a `-name` pattern can carry: what such a pattern matches is not in the text, so it
# cannot be the reason a search misses a protected file (`find ~/.hermes -name ${x -exec sed -i …`).
_OPAQUE_NAME_RE = re.compile(r"[$`{}\\]")


def _is_protected_dir(path: str | None) -> bool:
    """Whether *path* is a directory whose own `config.yaml`/`.env` is protected: the Hermes home, the
    profiles root, or one profile."""
    if path in (_HERMES_HOME, _HERMES_HOME + "/profiles"):
        return True
    if path is None or not path.startswith(_HERMES_HOME + "/"):
        return False
    tail = path[len(_HERMES_HOME) + 1:]
    return tail.startswith("profiles/") and tail.count("/") == 1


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


def _find_words(
    text: str, start: int, cap: int | None = None, execdir: list[tuple[int, int]] | None = None,
) -> list[str]:
    """The words a `find` command at *start* is given, up to the boundary of that command.

    A `find` expression spends `;` on its `-exec … ;` actions and `(`/`)` on its escaped groups (which
    the normalizer leaves bare), and a second command may follow it: the walk stops at the shell
    operators that end the command — a `#` comment, `&&`, `||`, a pipe, a newline, and a `;` outside an
    open action — honors the `&`/`|` of a redirection (`2>&1`, `&>`, `>|`) the way a command segment
    does, and reads each word with the same redirect-aware reader, a `(`/`)` as its own word."""
    from approval.detection.patterns import _is_shell_comment_start

    words: list[str] = []
    pos, in_action, parens, values_left, action_start = start, False, 0, 0, None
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
            if execdir is not None and action_start is not None and not any(
                    action_start == begin for begin, _finish in execdir):
                execdir.append((action_start, end))  # the text of one `-execdir` action's command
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
                action_start = pos if token == "-execdir" else None
            elif in_action and (token == ";" or (token == "+" and words[-2:-1] == ["{}"])):
                in_action = False  # `+` ends an action only right after `{}` (`-exec echo + {} ;` does not)
        pos = word_end
    return words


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
