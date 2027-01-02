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
from approval.detection.funsub import funsub_bodies
from approval.detection.parser_budget import _scan_backtick_end, _scan_shell, charge
from approval.detection.quoted_newlines import _HEREDOC_OPENER_RE, _heredoc_bodies

# Depth of `bash -c` / `eval` / `su -c` / ssh strings followed inside one another.
_MAX_CARRIED = 3
_CASE_RE, _ESAC_RE = re.compile(r"\bcase\s.*?\sin\b", re.DOTALL), re.compile(r"\besac\b")
_STRAY_PAREN_RE = re.compile(r"\$\{(?:[^{}()]|\$\([^()]*\))*(?<!\$)[()]")  # `${x%)}`, not `${x:-$(date)}`
_EXPANSION_RE = re.compile(r"\\.|\$\(|`", re.DOTALL)
_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*=)(.*)", re.DOTALL)
_LOGIN_SHELLS = frozenset({"sudo", "doas"})  # left bare once wrappers are peeled: `sudo -i`
_SHELLS = frozenset({"sh", "bash", "zsh", "ksh", "dash", "fish", "csh", "tcsh", "ash"})
# A pipeline launching one of these may run its heredoc body; any other body is that program's input.
_RUNS_HEREDOC = _SHELLS | _LOGIN_SHELLS | {"ssh", "su", "runuser", "eval", "source", "xargs"}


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

    frontier = list(dict.fromkeys(
        _LINE_CONTINUATION_RE.sub(r"\1", expand_ansi_c_quotes(_drop_heredoc_input(script, remote)))
        for script in (command, *funsub_bodies(command))))
    seen = set(frontier)
    for depth in range(_MAX_CARRIED + 1):
        carried: list[str] = []
        for source in frontier:
            commands = list(_commands(source))
            yield source, commands
            for launched in commands if depth < _MAX_CARRIED else ():
                sent = _carried_text(launched, remote) or ""
                for script in (sent, *funsub_bodies(sent)):
                    payload = _drop_heredoc_input(script, remote, carried=True)
                    if payload and payload not in seen:
                        seen.add(payload)
                        carried.append(payload)
        frontier = carried


def _drop_heredoc_input(command: str, remote: bool, *, carried: bool = False) -> str:
    """*command* without heredoc bodies that are some program's input (`git commit -F - <<EOF`,
    `-m "$(cat <<'EOF'`). A body a shell reads, or a file written here and run later in the same
    command, stays. What ssh reads never runs here, so it stays only with *remote*. In a string *carried*
    to another shell, a body also stays when its output is the command (`bash -c "$(cat <<EOF`), when a
    login shell or a container's shell reads it, or when the string runs some script.

    The commands this shell runs to build a dropped body (`$(...)` and backticks) are put after the rest, where
    a quote one of them leaves open hides nothing."""
    from approval.detection.fetch_exec import heredoc_scan_sources
    from approval.detection.patterns import _SHELL_NAMES_RE

    spans = _heredoc_bodies(command)
    if not spans or carried and any("<<" in launched.argv[0] for launched in _commands(command)):
        return command
    if carried and any(map(_runs_script, _commands(_without(command, spans)))):
        return command
    file_runs = command in heredoc_scan_sources(command, _SHELL_NAMES_RE)[1:]
    kept, cursor, expanded = [], 0, []
    clear = 0  # how much of the text without bodies is known to end outside quotes and substitutions
    line, line_at, openers = "", 0, iter(())
    for index, (start, end) in enumerate(spans):
        opener_at = command.rfind("\n", 0, start - 1) + 1
        opener = command[opener_at:start]
        if _HEREDOC_OPENER_RE.search(opener):  # else: a later body of the same line
            line, line_at, openers = opener, opener_at, _HEREDOC_OPENER_RE.finditer(opener)
        opened = next(openers, None)
        launched = list(_commands(_heredoc_pipeline(line, opened.start()))) if opened else []
        sent_away = not remote and any(program.name == "ssh" for program in launched)
        runs = (file_runs and not sent_away) or any(
            _runs_heredoc(program, remote) or carried and _starts_shell(program) for program in launched)
        if not runs:
            kept.append(command[cursor:start])
            cursor = end
            substitutions = _substitutions(command[start:end])
            if substitutions and opened:
                before = _without(command[:line_at + opened.start()], spans[:index])
                quote, nested = _open_quote(before[clear:])
                clear = clear if quote or nested else len(before)
                # A quoted marker stops the expansion, unless the heredoc is itself text in double quotes
                # (`ssh host "cat <<'EOF'`): then this shell expands it before anything reads the marker.
                if quote == "'" or quote is None and re.search(r"['\"\\]", opened[0]):
                    substitutions = []
            expanded += [_drop_heredoc_input(text, remote) for text in substitutions]
    return "\n".join(["".join(kept) + command[cursor:], *expanded])


def _open_quote(text: str) -> tuple[str | None, bool]:
    """(the quote *text* leaves open, whether it ends inside a substitution, which has quotes of its own)."""
    quote, nested, at = None, False, 0
    while True:
        for kind, i, j, _ in _scan_shell(text, at, subst="uq", stop_unterminated=True, comments=True):
            if kind == "quote":
                quote = None if quote else text[i]
            elif j is None:
                quote, nested, at = None, True, i + (1 if text[i] == "`" else 2)
                break
        else:
            return quote, nested


def _substitutions(body: str) -> list[str]:
    """The commands in each `$(...)` and backtick pair of a heredoc body, where quotes are plain text and a
    backslash escapes."""
    charge(len(body))
    found, at = [], 0
    while opener := _EXPANSION_RE.search(body, at):
        start = at = opener.end()
        if opener[0] == "`":
            at = _scan_backtick_end(body, opener.start()) or len(body) + 1
            found.append(re.sub(r"\\([`$\\])", r"\1", body[start:at - 1]))
        elif opener[0] == "$(":
            end, at = _closing_paren(body, start)
            found.append(body[start:end])
    return found


def _closing_paren(body: str, start: int) -> tuple[int, int]:
    """(where the `$(` before *start* closes, where to look for the next one).

    Not every `)` is told apart: one can end a pattern (`case x in x)`) or stand in `${x%)}`. When it is unclear
    which one closes, the last that can is taken, and the next `$(` is looked for from the first."""
    end, after = _first_closing_paren(body, start)
    if "<<" not in body[start:end if after > end else None]:  # not past *end*: unclear
        return end, after
    charge(len(body) - start)  # the body of a nested heredoc is text: no quote or parenthesis in it counts
    pieces, cursor = [body[:start]], start
    for first, last in _heredoc_bodies(body[start:]):
        pieces += [body[cursor:start + first], " " * (last - first)]
        cursor = start + last
    return _first_closing_paren("".join(pieces) + body[cursor:], start)


def _first_closing_paren(body: str, start: int) -> tuple[int, int]:
    depth, plain = 1, []  # *plain*: what stands outside quotes, with a `_` for the rest
    closing: list[int] = []
    bare_end, unclear = start, False
    for kind, i, _, quote in _scan_shell(body, start, subst="q", comments=True):
        bare = kind == "char" and quote is None
        plain.append(body[i] if bare else "_")
        if not bare:
            continue
        bare_end = i + 1
        if body[i] in "()":
            depth += 1 if body[i] == "(" else -1
            if body[i] == ")":
                closing.append(i)
            if not depth and not unclear:
                text = "".join(plain)
                unclear = bool(_STRAY_PAREN_RE.search(text) or _CASE_RE.search(text) and _ESAC_RE.search(body, start))
                if not unclear:
                    return i, i + 1
    # Both ends stand outside quotes, so that nothing this text leaves open hides what is read after it.
    return (closing[-1], closing[0]) if closing else (bare_end, start)


def _heredoc_pipeline(line: str, opener: int) -> str:
    """The pipeline of *line* around the `<<` at *opener*. A separator inside a closed quote is part of an
    argument (`ssh host 'cd app; bash' <<EOF`); inside a quote the line leaves open it separates
    (`-m "$(cd app; cat <<EOF`)."""
    cuts: list[int] = []
    quoted: list[int] = []
    for kind, i, _, quote in _scan_shell(line, comments=True):
        if kind == "quote":
            quoted.clear()
        elif kind == "char" and (line[i] == ";" or line[i:i + 2] in ("&&", "||")):
            (quoted if quote else cuts).append(i)
    cuts += quoted
    first = max((cut for cut in cuts if cut < opener), default=0)
    return line[first:min((cut for cut in cuts if cut > opener), default=len(line))].lstrip(";&|")


def _runs_heredoc(command: ShellCommand, remote: bool) -> bool:
    """Whether *command* may run its stdin as shell code. For ssh that is the host's login shell or a
    shell the remote command starts, and it counts only with *remote*."""
    from approval.detection.remote_power import _remote_command

    if command.name != "ssh":
        return command.name in _RUNS_HEREDOC and not _only_checks_syntax(command)
    if not remote:
        return False
    sent = _remote_command(shlex.join(command.argv[1:]))
    if not sent or "<<" in sent:  # no remote command, or the body is part of it (`ssh host "$(cat <<EOF`)
        return True
    launched = list(_commands(sent))
    return not launched or any(_runs_heredoc(program, remote) for program in launched)


def _without(command: str, spans: list[tuple[int, int]]) -> str:
    ends = [0, *(end for _, end in spans)]
    return "".join(command[a:b] for a, b in zip(ends, [*(start for start, _ in spans), len(command)]))


def _starts_shell(command: ShellCommand) -> bool:
    """`sudo -i`, `fish`, `docker exec -i app sh`."""
    return command.name in _LOGIN_SHELLS or not _only_checks_syntax(command) and any(
        word.rpartition("/")[2] in _SHELLS for word in command.argv)


def _runs_script(command: ShellCommand) -> bool:
    """`bash job.sh`, `. ./env`, `./job.sh`: maybe the file a heredoc wrote, under a new name."""
    if command.name in _SHELLS:
        return not _only_checks_syntax(command) and any(arg[:1] not in ("-", "+") for arg in command.argv[1:])
    return command.name in (".", "source") or command.argv[0].startswith("./")


def _only_checks_syntax(command: ShellCommand) -> bool:
    """`bash -n`, `sh -nv`: the shell reads its input and runs none of it. An interactive shell ignores -n."""
    from approval.detection.patterns import _BASH_OPTIONS_WITH_ARG

    checks, args = False, iter(command.argv[1:])
    if command.name not in _SHELLS:
        return False
    for arg in args:
        if arg in ("-", "--") or arg[:1] not in ("-", "+"):
            break
        if arg == "--no-execute":  # fish
            checks = True
        letters = "" if arg.startswith("--") else arg[1:]
        if "i" in letters:
            return False
        if "n" in letters:
            checks = arg[0] == "-"
        if (arg in _BASH_OPTIONS_WITH_ARG or "o" in letters.lower()) and next(args, "") == "noexec":
            checks = arg[0] == "-"
    return checks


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
