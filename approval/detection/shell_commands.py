"""What a command line runs, read from the author's own quoting: one argv per launched program.

The regex rules scan flattened text, where `\\;` has become a separator and a quoted sentence looks like
code. A rule that depends on which program receives which argument reads these argvs instead, so
`git commit -m "git checkout -f"` is one commit and every `-exec` of a `find` is its own command.

A guard against accidents, not a security boundary: variables, scripts on disk and computed strings
are not followed.
"""

import re
import shlex
from collections.abc import Iterator
from typing import NamedTuple

from approval.detection.ansi_c import expand_ansi_c_quotes
from approval.detection.parser_budget import _scan_shell
from approval.detection.quoted_newlines import _heredoc_bodies

# Depth of `bash -c` / `eval` / `su -c` / ssh strings followed inside one another.
_MAX_CARRIED = 3
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*=)(.*)", re.DOTALL)
# A pipeline launching one of these may run its heredoc body; any other body is that program's input.
_RUNS_HEREDOC = frozenset({"sh", "bash", "zsh", "ksh", "dash", "ssh", "su", "runuser", "eval", "source", "xargs"})
_LIST_SEPARATOR_RE = re.compile(r"&&|\|\||;")


class ShellCommand(NamedTuple):
    argv: list[str]  # the program and its arguments, quotes removed, wrappers and redirections left out
    from_find: bool  # launched by a find -exec/-execdir action

    @property
    def name(self) -> str:
        return re.split(r"[\\/]", self.argv[0])[-1].lower().removesuffix(".exe")


def read_shell(command: str, *, remote: bool = False) -> Iterator[tuple[str, list[ShellCommand]]]:
    """``(text, commands)`` for *command* and for each string it hands to another shell; with *remote*,
    also for what ssh sends to its host."""
    from approval.detection.patterns import _LINE_CONTINUATION_RE

    text = _LINE_CONTINUATION_RE.sub(r"\1", expand_ansi_c_quotes(_drop_heredoc_input(command)))
    frontier, seen = [text], {text}
    for depth in range(_MAX_CARRIED + 1):
        carried: list[str] = []
        for source in frontier:
            commands = list(_commands(source))
            yield source, commands
            for launched in commands if depth < _MAX_CARRIED else ():
                payload = _carried_text(launched, remote)
                if payload and payload not in seen:
                    seen.add(payload)
                    carried.append(payload)
        frontier = carried


def _drop_heredoc_input(command: str) -> str:
    """*command* without heredoc bodies that are some program's input (`git commit -F - <<EOF`,
    `-m "$(cat <<'EOF'`). A body a
    shell reads, or a file written here and run later in the same command, stays."""
    from approval.detection.fetch_exec import heredoc_scan_sources
    from approval.detection.patterns import _SHELL_NAMES_RE

    spans = _heredoc_bodies(command)
    if not spans or command in heredoc_scan_sources(command, _SHELL_NAMES_RE)[1:]:
        return command
    kept, cursor, runs = [], 0, False
    for start, end in spans:
        opener = command[command.rfind("\n", cursor, start - 1) + 1:start]
        if "<<" in opener:  # else: a second body of the same line
            pipeline = next(part for part in _LIST_SEPARATOR_RE.split(opener) if "<<" in part)
            runs = any(launched.name in _RUNS_HEREDOC for launched in _commands(pipeline))
        if not runs:
            kept.append(command[cursor:start])
            cursor = end
    return "".join(kept) + command[cursor:]


def _commands(text: str, from_find: bool = False) -> Iterator[ShellCommand]:
    from approval.detection.patterns import _env_split_payload, _iter_shell_command_starts, _shell_command_segment
    from approval.detection.wrappers import _wrapper_prefix_end

    for start in _iter_shell_command_starts(text):
        segment = _shell_command_segment(text, start)
        argv = _words(segment, _wrapper_prefix_end(segment, 0))
        if not argv:
            continue
        command = ShellCommand(argv, from_find)
        yield command
        if command.name == "env" and (split := _env_split_payload(argv)):  # `env -S 'rm -f' {}`
            yield from _commands(split, from_find)
        if command.name == "find":
            for action in _find_actions(argv):
                yield from _commands(_as_text(action), from_find=True)


def unquoted(word: str) -> str:
    """*word* with one level of quoting removed, as the launched program receives it: the quotes inside
    a `bash -c "echo '...'"` payload are that shell's to read."""
    out = []
    for kind, i, j, quote in _scan_shell(word, subst="uq", brace=True):
        if kind == "esc" and (quote is None or word[i + 1] in '$`"\\'):
            out.append(word[i + 1:j])
        elif kind != "quote":
            out.append(word[i:j])
    return "".join(out)


def _words(segment: str, pos: int) -> list[str]:
    from approval.detection.patterns import _read_shell_word
    from approval.detection.wrappers import _skip_redirects

    words = []
    while pos < len(segment):
        start, end, _ = _read_shell_word(segment, _skip_redirects(segment, pos))
        if start == end:  # the `<(` of a process substitution
            pos = end + 1
            continue
        words.append(unquoted(segment[start:end]))
        pos = end
    return words


def _find_actions(argv: list[str]) -> Iterator[list[str]]:
    """The argv of each -exec/-execdir. A lone `+` ends one only right after `{}`."""
    index = 1
    while index < len(argv):
        index += 1
        if argv[index - 1] not in ("-exec", "-execdir"):
            continue
        end = index
        while end < len(argv) and argv[end] != ";" and not (argv[end] == "+" and argv[end - 1] == "{}"):
            end += 1
        if end > index:
            yield argv[index:end]
        index = end + 1


def _as_text(argv: list[str]) -> str:
    """*argv* spelled for the shell readers; an assignment keeps its bare name (`env MSG='a b' rm`)."""
    return " ".join(match[1] + shlex.quote(match[2]) if (match := _ASSIGNMENT_RE.fullmatch(arg)) else shlex.quote(arg)
                    for arg in argv)


def _carried_text(command: ShellCommand, remote: bool) -> str | None:
    from approval.detection.patterns import _SHELL_NAMES, _bash_exec_payload, _eval_payload
    from approval.detection.remote_power import UNREADABLE, _remote_command
    from approval.detection.wrappers import _su_command_payload

    name, args = command.name, command.argv[1:]
    if name in _SHELL_NAMES:
        return _bash_exec_payload(args)[1]
    if name == "eval":
        return _eval_payload(args)
    if name in ("su", "runuser"):
        return _su_command_payload(args)
    if name == "ssh" and remote:
        sent = _remote_command(shlex.join(args))
        return None if sent == UNREADABLE else sent
    return None
