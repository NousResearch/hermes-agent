"""What `busybox` and `xargs` hand to another program, and the editors behind a launcher.

Their own option grammars come first, then the program they run: a launcher's argv is peeled like a
command segment (wrappers and env assignments included), and a nested launcher keeps its own paths.
"""

import posixpath

from approval.detection.inplace_edit.find import (
    _find_actions, _find_depths, _find_paths, _find_target, _is_protected_dir,
)
from approval.detection.inplace_edit.policy import (
    _CARRIERS, _EDITOR_NAME_RE, _HERMES_HOME, _IN_PLACE_EDITORS, _is_protected,
)
from approval.detection.inplace_edit.shell import _basename, _skip_redirect, _word_at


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


_MAX_LAUNCHER_DEPTH = 3


def _command_name(word: str) -> str | None:
    """``cd``, ``ssh`` or an in-place editor family for a command word, else ``None``."""
    name = _basename(word)
    if name in _CARRIERS or name in _LAUNCHERS:
        return name
    match = _EDITOR_NAME_RE.fullmatch(name)
    return match.group(1) if match else None


def _launcher_words(segment: str, offsets: list[int] | None = None) -> list[str]:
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
        start = pos
        word, pos = _word_at(segment, pos, end)
        words.append(word)  # an empty `''` is a word of its own (`busybox sed -i '' s/a/b/ …`)
        if offsets is not None:
            offsets.append(start)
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
                if command.name == "find":
                    # A nested `find` names its own paths and its own `{}`, but it runs in the directory
                    # of the file this action found (`find ~/.hermes -execdir find . -exec sed -i …`).
                    for directory in directories or (cwd,):
                        launched.extend(
                            _launched_editors("find", command.argv[1:], directory, depth + 1))
                else:
                    launched.extend(_launched_editors(command.name, command.argv[1:], cwd, depth + 1,
                                                      (placeholder, directories)))
                break  # this launcher reads the rest of its own command itself (the peeler only
                # guesses at `find … -execdir CMD`, and that guess would carry these directories)
    return launched
