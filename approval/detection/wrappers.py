"""Command-position normalization for the hardline floor (detection-only rewrites).

The ``_CMDPOS``-anchored hardline rules see a verb only where the shell would run it. Two bounded
projections put a verb that IS run back on that anchor:

* ``strip_wrapper_prefixes`` blanks a leading chain of exec wrappers from a fixed set (``nice``,
  ``timeout 5``, ``command``, ``doas -u x``, a ``busybox`` / ``toybox`` applet selector ...), parsing each wrapper's own option grammar so an
  option operand is never mistaken for the program (``timeout -s KILL 5 reboot``).
* ``carried_command_variants`` re-scans the LITERAL command string a carrier would run: GNU
  ``env -S`` / ``--split-string``, the ``-c`` / ``--command`` argument of ``su`` / ``runuser`` / ``script``, ``watch``,
  the shell alias a ``git -c alias.x=!...`` calls, the command a ``tmux`` window, ``run-shell`` or ``tmux -c`` starts,
  plus wrapper-peeled spellings of ``sh -c`` payloads, and the argv a ``find -exec`` / ``-execdir`` /
  ``-ok`` / ``-okdir`` action runs. Computed strings (``sh -c "$(...)"``, ``echo cmd | sh``) are out
  of reach for a static scan.

This is heuristic hardening of the in-process approval floor, not a security boundary.
"""

import functools
import itertools
import os
import re
import shlex

from approval.detection.ansi_c import expand_ansi_c_quotes
from approval.detection.env_split import _env_split_payload
from approval.detection.git_options import GIT_GLOBAL_OPTIONS_WITH_VALUE
from approval.detection.parser_budget import _scan_shell
from approval.detection.shell_tokens import _shell_segment_tokens

# Adapted from Adolanium's wrapper-operand parser in #58643.
_WRAPPER_WORDS = frozenset({
    "sudo", "doas", "env", "exec", "nohup", "setsid", "time",
    "command", "builtin", "nice", "ionice", "stdbuf", "timeout", "xargs",
    # From Yuan Li's wrapper list in #131590.
    "prlimit", "flock", "unbuffer", "screen",
    # From Sora-bluesky's wrapper list in #71996; `runuser` runs an argv only with -u (_is_wrapper).
    "systemd-run", "runuser",
})

# Positional words a wrapper reads before the program: `flock /tmp/x.lock reboot` locks the file first.
_WRAPPER_LEADING_POSITIONALS = {"flock": 1}

_MULTI_CALL_WORDS = frozenset({"busybox", "toybox"})

_WRAPPER_STR_OPERAND = {
    "sudo": {"-u", "-g", "-h", "-p", "-U", "-D", "-R", "-T", "-a", "-c", "-r", "-t",
             "--user", "--group", "--host", "--prompt", "--chdir", "--auth-type", "--login-class",
             "--role", "--type", "--chroot", "--command-timeout", "--other-user"},
    "doas": {"-u", "-C"},
    # -S / --split-string carry the command itself: carried_command_variants scans that payload.
    "env": {"-u", "-C", "-a", "-S",
            "--unset", "--chdir", "--argv0", "--split-string"},
    "exec": {"-a"},
    "flock": {"-w", "-E", "--wait", "--timeout", "--conflict-exit-code", "--start", "--length"},
    "prlimit": {"-p", "--pid", "-o", "--output"},
    "screen": {"-S", "-c", "-e", "-h", "-p", "-s", "-t", "-T"},
    "ionice": {"-c", "-p", "--class", "--pid"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "time": {"-f", "-o", "--format", "--output"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "watch": {"-n", "-q", "-s", "--interval", "--equexit", "--shotsdir"},
    "runuser": {"-u", "-g", "-G", "-s", "-c", "-w", "--user", "--group", "--supp-group", "--shell", "--command",
                "--session-command", "--whitelist-environment"},
    "systemd-run": {"-H", "-M", "-C", "-u", "-p", "-E", "--host", "--machine", "--capsule", "--unit", "--property",
                    "--description", "--slice", "--expand-environment", "--service-type", "--uid", "--gid", "--nice",
                    "--working-directory", "--root-directory", "--setenv", "--output", "--json", "--job-mode",
                    "--background", "--path-property", "--socket-property", "--timer-property", "--on-active",
                    "--on-boot", "--on-startup", "--on-unit-active", "--on-unit-inactive", "--on-calendar"},
    "xargs": {"-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s",
              "--arg-file", "--delimiter", "--max-args", "--max-procs", "--max-chars",
              "--process-slot-var"},
}

_WRAPPER_NUM_OPERAND = {
    "sudo": {"-C", "--close-from"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-n", "--classdata"},
}

# Modes in which the wrapper runs no program: a lookup or query (`command -v reboot`, `ionice -p 1`), a config
# check (`doas -C conf cmd`), or help and version output.
_WRAPPER_QUERY_OPTIONS = {
    "command": {"-v", "-V"}, "ionice": {"-p", "--pid", "--pgid", "--uid"},
    "doas": {"-C"},
    "flock": {"-h", "--help", "-V", "--version"},
    "prlimit": {"-p", "--pid", "-h", "--help", "-V", "--version"},
    "runuser": {"-h", "--help", "-V", "--version"},
    # `screen -r name` / `-x name` reattach to a session called name, `-Q` asks one a question; they start no
    # program (list modes: _SCREEN_LIST_RE). `-X` is not here: `screen -X screen cmd` / `-X exec cmd` run cmd.
    "screen": {"-r", "-x", "-Q"},
    "systemd-run": {"-h", "--help", "--version"},
    "xargs": {"--help", "--version"},
    # `sudo -k cmd` / `--reset-timestamp cmd` still run cmd; only these modes take no command.
    "sudo": {"-l", "--list", "-v", "--validate", "-K", "--remove-timestamp"},
}

# screen's list modes, `-ls` / `-list` / `-wipe` (also after no-value flags, `-dls`): screen walks the word
# itself, not getopt, and reads the next word as a session-name filter (`screen -list reboot`), never a program.
_SCREEN_LIST_RE = re.compile(r"-(?:(?![ScehpstT])[A-Za-z])*?l[si][A-Za-z]*|-wipe")

# sudo's no-operand long options. getopt_long takes any unambiguous prefix of the full set (`--us` is --user).
_SUDO_LONG_FLAGS = frozenset({
    "--askpass", "--background", "--bell", "--preserve-env", "--edit", "--set-home", "--help", "--login",
    "--reset-timestamp", "--non-interactive", "--preserve-groups", "--stdin", "--shell", "--version",
})

# A redirection before (or between) the words of a simple command (`2>/dev/null reboot`, `<<EOF reboot`); not
# a process substitution. Its target word (a heredoc's delimiter) follows.
_LEADING_REDIRECT_RE = re.compile(r"[^\S\n]*+(?:\d+|&)?(?:>>|>&|>\||<>|<&|<<<|<<-?|>|<)(?![<(])")

# A quoted Windows path to a program (`"C:\Program Files\x\tool.exe"`): its directory may hold spaces, which the
# rules' unquoted path prefix cannot read. Group 2 is the file name.
_QUOTED_WINDOWS_PROGRAM_RE = re.compile(r"""\s*(["'])[A-Za-z]:[\\/][^"'$`\n]*[\\/]([^"'$`\\/\s]+)\1(?=[\s;&|<>()]|$)""")

# A line continuation next to a blank is a blank between words (`systemd-run --scope \` + newline).
_BLANK_CONTINUATION_RE = re.compile(r"(?<=\s)\\\n|(?<!\\)\\\n(?=\s)")

# GNU timeout durations: optional `+`, decimal/exponent, hex integer, inf/infinity, one s/m/h/d
# suffix (`-` is rejected); the numeric options (nice -n, ionice -n, sudo -C) take a plain integer.
_WRAPPER_DURATION_RE = re.compile(
    r"\+?(?:(?i:inf(?:inity)?)|0[xX][0-9a-fA-F]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[smhd]?")
_WRAPPER_NUMBER_RE = re.compile(r"[+-]?\d+")

# su / runuser: options that take a separate value (util-linux su-common.c), and the command option.
_SU_VALUE_SHORT = frozenset("sgGwu")
_SU_VALUE_LONG = frozenset({"--shell", "--group", "--supp-group", "--whitelist-environment", "--user"})
_SU_COMMAND_LONG = frozenset({"--command", "--session-command"})
# The same for util-linux `script`, which runs its -c string through the shell.
_SCRIPT_VALUE_SHORT = frozenset("IOBTmEo")
_SCRIPT_VALUE_LONG = frozenset({"--log-in", "--log-out", "--log-io", "--log-timing", "--logging-format", "--echo",
                                "--output-limit"})

# Carriers nested deeper than this are not read: the scan reports them unread and the floors refuse.
_MAX_CARRIER_DEPTH = 5

# find's primaries that run a program on each match (findutils' insert_exec_ok). The program's argv
# ends at a `;` word, or for -exec / -execdir at a `+` right after a `{}` word.
_FIND_ACTIONS = {"-exec": True, "-execdir": True, "-ok": False, "-okdir": False}
# findutils' and BSD find's primaries that own the next word, whatever it looks like (`-name -fprintf`). -newerXY
# is matched by prefix; -fprintf also owns a format (_find_action_payloads).
_FIND_OPERAND_PRIMARIES = frozenset(
    "-Bmin -Bnewer -Btime -amin -anewer -atime -cmin -cnewer -context -ctime -files0-from -flags -fls -fprint"
    " -fprint0 -fprintf -fstype -gid -group -ilname -iname -inum -ipath -iregex -iwholename -links -lname -maxdepth"
    " -mindepth -mmin -mnewer -mtime -name -path -perm -printf -regex -regextype -samefile -size -type -uid -used"
    " -user -wholename -xattrname -xtype".split())
# As its first argument these make find print and exit. Further on, one may be another primary's operand.
_FIND_INFO_OPTIONS = frozenset({"--help", "-help", "--version", "-version"})
# Words that open, join or negate find expressions: never the program of an action.
_FIND_EXPRESSION_WORDS = frozenset({"(", ")", "!", ","})


def _short_bundle(base: str, word: str) -> tuple[str, str | None, str]:
    """getopt walk of a short-option bundle: (leading flags, first option owning a value, the rest of
    the word). The rest is that option's attached value (`xargs -IfooI` sets -I to `fooI`)."""
    valued = _WRAPPER_STR_OPERAND.get(base, set()) | _WRAPPER_NUM_OPERAND.get(base, set())
    for index, char in enumerate(word[1:], start=2):
        if "-" + char in valued:
            return word[1:index - 1], "-" + char, word[index:]
    return word[1:], None, ""


def _long_option(base: str, word: str) -> str:
    """The full name of an abbreviated sudo long option (`--chd=x` -> `--chdir=x`); other words unchanged."""
    name, equals, value = word.partition("=")
    if base != "sudo" or not name.startswith("--"):
        return word
    known = {o for o in itertools.chain(_WRAPPER_STR_OPERAND["sudo"], _WRAPPER_NUM_OPERAND["sudo"],
                                        _WRAPPER_QUERY_OPTIONS["sudo"], _SUDO_LONG_FLAGS) if o.startswith("--")}
    hits = [o for o in known if o.startswith(name)]
    return hits[0] + equals + value if name not in known and len(hits) == 1 else word


def _skip_redirects(command: str, pos: int) -> int:
    """Offset after any redirections (operator and target word) at *pos*."""
    from approval.detection.patterns import _read_shell_word

    while (match := _LEADING_REDIRECT_RE.match(command, pos)):
        ws, we, _ = _read_shell_word(command, match.end())
        if ws == we:
            return pos
        pos = we
    return pos


def _option_kind(base: str, word: str) -> str | None:
    """'str' / 'num' when *word* is an option of *base* owning the NEXT word, else None."""
    option = word
    if not word.startswith("--"):
        _, option, attached = _short_bundle(base, word)
        if option is None or attached:
            return None
    if option in _WRAPPER_STR_OPERAND.get(base, ()):
        return "str"
    return "num" if option in _WRAPPER_NUM_OPERAND.get(base, ()) else None


def _is_query_option(base: str, word: str) -> bool:
    if base == "screen" and _SCREEN_LIST_RE.fullmatch(word):
        return True
    queries = _WRAPPER_QUERY_OPTIONS.get(base, set())
    if word.startswith("--"):
        return word.split("=", 1)[0] in queries
    # Short bundles: `command -pv reboot` still only looks reboot up, but in `sudo -ul reboot` the
    # `l` is -u's value and reboot runs.
    flags, option, _ = _short_bundle(base, word)
    return option in queries or any("-" + char in queries for char in flags)


def _is_env_split_option(base: str, word: str) -> bool:
    if base != "env":
        return False
    if word.startswith("--"):
        return word.split("=", 1)[0] == "--split-string"
    return _short_bundle(base, word)[1] == "-S"


def _program_after_double_dash(command: str, base: str, pos: int, positionals: int, read_word) -> int:
    """Where the program starts after a wrapper's `--` (*read_word* is the detector's shell-word reader): it
    ends the options, not the positionals still unread (`timeout -- 5 cmd`'s duration, `flock -- lockfile
    cmd`'s lock file)."""
    if base == "timeout":
        _, end, word = read_word(command, pos)
        return end if _WRAPPER_DURATION_RE.fullmatch(word) else pos
    for _ in range(positionals):
        pos = read_word(command, _skip_redirects(command, pos))[1]
    return pos


def _is_leading_positional(base: str, word: str, remaining: int) -> bool:
    """Whether *word* is a positional the wrapper reads before its program: timeout's duration,
    flock's lock file (*remaining* counts those still unread)."""
    return remaining > 0 or (base == "timeout" and bool(_WRAPPER_DURATION_RE.fullmatch(word)))


def _is_wrapper(command: str, base: str, pos: int, read_word) -> bool:
    """Whether the program *base*, whose arguments start at *pos*, runs the argv after its options.
    `runuser -u USER [--] CMD` does; without -u the first word is a login name (`runuser root -c ...`)."""
    if base != "runuser":
        return base in _WRAPPER_WORDS
    while True:
        _, pos, word = read_word(command, _skip_redirects(command, pos))
        if not word.startswith("-") or word in ("-", "--"):
            return False
        if word.split("=", 1)[0] == "--user" or (word[1] != "-" and _short_bundle(base, word)[1] == "-u"):
            return True
        if "=" not in word and _option_kind(base, word):
            pos = read_word(command, pos)[1]


def _wrapper_prefix_end(command: str, start: int, wrappers: list[int] | None = None) -> int:
    """Offset where the real program after any leading wrappers begins (*start* when none). *wrappers*
    collects the offset of each wrapper word in the chain (not its option values)."""
    from approval.detection.patterns import (
        _ENV_ASSIGNMENT_RE, _deobfuscate_shell_word_for_detection, _read_shell_word,
    )

    pos, seen_prefix = start, False
    while True:
        # `2>/dev/null reboot`: the shell applies a redirection and runs the next word.
        if (after := _skip_redirects(command, pos)) != pos:
            pos, seen_prefix = after, True
        ws, we, word = _read_shell_word(command, pos)
        if ws == we:
            return start  # prefix with no program: nothing executes
        if _ENV_ASSIGNMENT_RE.fullmatch(word):
            pos, seen_prefix = we, True  # `X=1 nice reboot`
            continue
        # Quote/escape-spelled wrappers (`n\\ice`, `'nice'`) are still the wrapper.
        base = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower()
        if base in _MULTI_CALL_WORDS:
            # `busybox "reboot"`: the applet is argv[1]; peel so it gets command-word dequoting.
            # An option first (`busybox --help reboot`, `--install`) runs no applet.
            nws, nwe, nword = _read_shell_word(command, we)
            if nws == nwe or nword.startswith("-"):
                return ws if seen_prefix else start
            seen_prefix, pos = True, we
            continue
        if not _is_wrapper(command, base, we, _read_shell_word):
            return ws if seen_prefix else start
        wrapper_start = ws if seen_prefix else start
        seen_prefix, pos = True, we
        if wrappers is not None:
            wrappers.append(ws)
        positionals = _WRAPPER_LEADING_POSITIONALS.get(base, 0)
        while True:  # this wrapper's options / assignments / leading positional
            pos = _skip_redirects(command, pos)
            ows, owe, oword = _read_shell_word(command, pos)
            oword = _long_option(base, oword)
            if ows == owe or oword == "--":
                pos = _program_after_double_dash(command, base, owe, positionals, _read_shell_word) if ows != owe else owe
                break
            if oword.startswith("-") and oword != "-":
                if _is_query_option(base, oword):
                    return start
                if _is_env_split_option(base, oword):
                    # The split string is the program AND its leading args (`env -S 'echo' reboot`
                    # prints): keep env as the program; carried_command_variants scans the payload.
                    return wrapper_start
                if "=" in oword:
                    pos = owe  # --opt=value carries its own operand
                    continue
                kind = _option_kind(base, oword)  # case-sensitive: `sudo -H` vs `sudo -h host`
                if kind is None:
                    pos = owe  # no-operand flag
                    continue
                vws, vwe, value = _read_shell_word(command, owe)
                if vws == vwe:
                    pos = owe
                    continue
                if kind == "num" and not _WRAPPER_NUMBER_RE.fullmatch(value):
                    return start  # invalid operand: the wrapper errors here
                pos = vwe
                continue
            if base == "env" and _ENV_ASSIGNMENT_RE.fullmatch(oword):
                pos = owe
                continue
            if _is_leading_positional(base, oword, positionals):
                positionals, pos = max(positionals - 1, 0), owe
                continue
            break


def strip_wrapper_prefixes(command: str) -> str:
    """Blank every leading wrapper chain so the real verb sits at the ``_CMDPOS`` anchor; a quoted Windows
    program path is reduced to its file name."""
    from approval.detection.patterns import _iter_shell_command_starts, _splice

    # Starts are not discovered in offset order (`if` bodies come after later commands), so sort
    # and drop overlaps before splicing against the original offsets.
    cuts, blanked = [], _BLANK_CONTINUATION_RE.sub("  ", command)  # same offsets
    for start in _iter_shell_command_starts(command):
        end = _wrapper_prefix_end(blanked, start)
        if quoted := _QUOTED_WINDOWS_PROGRAM_RE.match(command, end):
            cuts.append((start, quoted.end(), " " + quoted[2]))
        elif end > start:
            cuts.append((start, end, " "))
    edits, last_end = [], -1
    for start, end, text in sorted(cuts):
        if start >= last_end:
            edits.append((start, end, text))
            last_end = end
    return _splice(command, edits)


def _su_command_payload(args: list[str], script: bool = False) -> str | None:
    """The ``-c`` / ``--command`` string of a ``su`` / ``runuser`` (or *script*) argv (getopt permutes, so
    it may follow the user name), or None. ``script [FILE] -- CMD ARGS`` joins the words into that string.
    Help and version options before it run nothing; past the user name some systems hand them to the shell."""
    value_short, value_long = (_SCRIPT_VALUE_SHORT, _SCRIPT_VALUE_LONG) if script else (_SU_VALUE_SHORT, _SU_VALUE_LONG)
    index, positional = 0, False
    while index < len(args):
        token = args[index]
        index += 1
        if token in ("--help", "--version") and not positional:
            return None
        if token == "--":
            return " ".join(args[index:]) if script else None
        option, equals, value = token.partition("=")
        if option in _SU_COMMAND_LONG:
            return value if equals else (args[index] if index < len(args) else None)
        if option in value_long:
            index += 0 if equals else 1
            continue
        if not re.fullmatch(r"-[a-zA-Z].*", token):
            positional = positional or not token.startswith("--")
            continue
        for offset, char in enumerate(token[1:], start=2):
            if char == "c":
                return token[offset:] or (args[index] if index < len(args) else None)
            if char in "hV" and not positional:
                return None
            if script and char == "t":
                break  # `-t[FILE]`: only an attached value
            if char in value_short:
                index += 0 if token[offset:] else 1
                break
    return None


def _command_words(command: str) -> list[tuple[str, int, int]]:
    """``(value, start, end)`` for each argv word of one bounded *command*. The value is the word as
    the program receives it, quotes and escapes removed; a substitution stays whole and as written,
    so a `;` or `)` inside `$(...)` or `$((...))` neither splits a word nor ends the list.
    Redirections (`2>/dev/null`, `> out`) are the shell's, not the program's, and are left out."""
    words, value, begin = [], [], None
    for kind, i, j, quote in _scan_shell(command, subst="uq", brace=True):
        if kind == "esc" and command[i + 1] == "\n":
            continue  # a line continuation is gone before the shell splits words
        if kind == "char" and quote is None and command[i].isspace():
            if begin is not None:
                words.append(("".join(value), begin, i))
                value, begin = [], None
            continue
        # `\;>/dev/null`: an operator ends the word before it, except its own fd number.
        if (kind == "char" and quote is None and (command[i] in "<>" or command.startswith("&>", i)) and begin is not None
                and not re.fullmatch(r"(?:\d+|&)?[<>]*", command[begin:i])):
            words.append(("".join(value), begin, i))
            value, begin = [], None
        if begin is None:
            begin = i
        if kind == "esc":
            # In double quotes a backslash escapes only $ ` " \ and stays before anything else.
            value.append(command[i + 1] if quote is None or command[i + 1] in '$`"\\' else command[i:j])
        elif kind != "quote":
            value.append(command[i:j])
    if begin is not None:
        words.append(("".join(value), begin, len(command)))
    argv, target = [], False
    for word in words:
        if target:
            target = False  # the file a bare `>` or `2>` names
        elif redirect := _LEADING_REDIRECT_RE.match(command, word[1], word[2]):
            target = redirect.end() == word[2]
        else:
            argv.append(word)
    return argv


def _owns_next_word(word: str) -> bool:
    return word in _FIND_OPERAND_PRIMARIES or word.startswith("-newer")


def _argv_source(command: str, words: list[tuple[str, int, int]]) -> str:
    """The source text of *words*, without the redirections between them (`git >/tmp/out push`)."""
    return " ".join(command[start:end] for _, start, end in words)


def _find_action_payloads(command: str):
    """The source text of the program and arguments each action of one bounded find *command* runs.
    find runs that argv itself, so its first word sits at a command position. The operand of a known
    primary is skipped (`-name -exec -o ...`). One of a primary not listed here is followed by an
    expression word, never a program; an action word followed by anything else makes find reject the
    command, so reading it as an action only refuses what would not run. find rejects the whole
    command when an action has no program or no terminator, so nothing after one is read."""
    words = _command_words(command)  # words[0] is find
    if len(words) > 1 and words[1][0] in _FIND_INFO_OPTIONS:
        return
    action = 1
    while action + 1 < len(words):
        name = words[action][0]
        if _owns_next_word(name):
            action += 2
            # The format is skipped only where it would be read as a primary: in `-fprintf $OUT -exec cmd`
            # the expansion may hold both words.
            if name == "-fprintf" and action < len(words) and _owns_next_word(words[action][0]):
                action += 1
            continue
        program, plus = action + 1, _FIND_ACTIONS.get(name)
        if (plus is None or words[program][0].startswith("-")
                or words[program][0] in _FIND_EXPRESSION_WORDS):
            action += 1
            continue
        stop = program
        while stop < len(words) and not (words[stop][0] == ";" or (
                plus and words[stop][0] == "+" and words[stop - 1][0] == "{}")):
            stop += 1
        if stop in (program, len(words)):
            return
        yield _argv_source(command, words[program:stop])
        action = stop + 1


def _watch_payloads(command: str):
    """What one bounded watch *command* runs: its words joined with blanks, read by `sh -c`; with -x the argv
    itself, returned as written. Help and version options run nothing."""
    words, index, argv, valueless_d = _command_words(command), 1, False, False

    def read(first: int) -> str:
        return _argv_source(command, words[first:]) if argv else " ".join(word[0] for word in words[first:])

    while index < len(words) and (word := words[index][0]).startswith("-"):
        index += 1
        # -d owns the rest of its bundle and accepts any text there: `watch -dh cmd` and `-dn cmd` run cmd.
        flags, attached, _ = ("" if word.startswith("--") else _short_bundle("watch", word)[0]).partition("d")
        if word in ("--help", "--version") or "h" in flags or "v" in flags:
            return
        argv = argv or word == "--exec" or "x" in flags
        if "=" not in word and _option_kind("watch", word):
            if attached and not valueless_d and index < len(words):
                if words[index][0].startswith("-"):
                    continue
                # `-dn 1 cmd` on a watch whose -d takes no value (busybox): the 1 is -n's. Read on that way too.
                yield read(index)
                valueless_d = True
            index += 1
    if index < len(words):
        yield read(index)


def _env_payloads(command: str):
    if (tokens := _shell_segment_tokens(command, 0)) and (payload := _env_split_payload(tokens)):
        yield payload


def _su_payloads(command: str, script: bool = False):
    if (tokens := _shell_segment_tokens(command, 0)) and (payload := _su_command_payload(tokens[1:], script)):
        yield payload


def _git_alias_payloads(command: str):
    """The shell alias one bounded git *command* defines with `-c` and calls (`git -c alias.x='!CMD' x ARGS`): git
    runs CMD through the shell with ARGS appended. An alias without `!` is more git arguments, which may define or
    call another alias. An alias that is never called runs nothing."""
    argv, aliases = [(word, command[start:end]) for word, start, end in _command_words(command)[1:]], {}
    while True:
        index = 0
        while index < len(argv) and (option := argv[index][0]).startswith("-"):
            index += 2 if option in GIT_GLOBAL_OPTIONS_WITH_VALUE else 1
            if option == "-c" and index <= len(argv):
                key, _, value = argv[index - 1][0].partition("=")
                aliases[key.lower().removesuffix(".command")] = value  # alias.NAME or alias.NAME.command
        # Each definition is used once, so a loop ends; git refuses one.
        body = aliases.pop("alias." + argv[index][0].lower(), "") if index < len(argv) else ""
        args = argv[index + 1:]
        if body.startswith("!"):
            yield " ".join([body[1:], *(source for _, source in args)])
        if not body or body.startswith("!"):
            return
        try:
            argv = [(word, shlex.quote(word)) for word in shlex.split(body)] + args
        except ValueError:
            return  # an unclosed quote: git runs nothing


# tmux commands that run a program, with their short options that own a value (tmux(1)).
_TMUX_RUNNERS = {
    "new-session": "ceFfnstxy", "new-window": "ceFnt", "split-window": "ceFlpt", "respawn-pane": "cet",
    "respawn-window": "cet", "run-shell": "cdt",
}
_TMUX_ALIASES = {"new": "new-session", "neww": "new-window", "splitw": "split-window", "respawnp": "respawn-pane",
                 "respawnw": "respawn-window", "run": "run-shell"}


def _tmux_options(words: list[tuple[str, str]], index: int, valued: str) -> tuple[int, str]:
    """The index after the options at *index*, and the value of the last `-c` among them."""
    c_value = ""
    while index < len(words) and re.match(r"-.", option := words[index][0]):
        index += 1
        if option == "--":
            break
        owner = next((at for at, char in enumerate(option) if char in valued), None)
        if owner is None:
            continue
        value = option[owner + 1:]
        if not value and index < len(words):  # the value is the next word, not the rest of this one
            value, index = words[index][0], index + 1
        if option[owner] == "c":
            c_value = value
    return index, c_value


def _tmux_payloads(command: str):
    """What the commands of one bounded tmux *command* run (`tmux new -d CMD \\; splitw CMD`): one word is a shell
    string, several are an argv. tmux ends a command at any word ending in `;` (`-s a\\; splitw`), not in `\\;`.
    Without a command, its own `-c CMD` is a shell string."""
    argv = [(value, command[start:stop]) for value, start, stop in _command_words(command)]
    index, shell_command = _tmux_options(argv, 1, "cfLST")
    if index >= len(argv):
        if shell_command:
            yield shell_command
        return
    words = []
    for value, source in argv[index:]:
        if len(value) > 1 and value.endswith(";") and not value.endswith("\\;"):
            words += [(value[:-1], shlex.quote(value[:-1])), (";", ";")]  # the source holds the `;`, maybe quoted
        else:
            words.append((value, source))
    index = 0
    while index < len(words):
        end = next((at for at in range(index, len(words)) if words[at][0] == ";"), len(words))
        name = words[index][0]
        valued = _TMUX_RUNNERS.get(_TMUX_ALIASES.get(name, name))
        first = end if valued is None else _tmux_options(words, index + 1, valued)[0]
        if first < end:
            yield words[first][0] if first + 1 == end else " ".join(source for _, source in words[first:end])
        index = end + 1


# Carrier name -> reader of one bounded command, yielding what that command runs.
_CARRIER_READERS = {
    "env": _env_payloads,
    "find": _find_action_payloads,
    "gfind": _find_action_payloads,
    "git": _git_alias_payloads,
    "runuser": _su_payloads,
    "script": functools.partial(_su_payloads, script=True),
    "su": _su_payloads,
    "tmux": _tmux_payloads,
    "watch": _watch_payloads,
}


def _carried_payloads(command: str):
    """Literal command strings that env -S, su -c, runuser -c, script -c, watch, a called git shell alias, a tmux
    command or a shell -c would run, and the argv of each find action."""
    from approval.detection.patterns import (
        _deobfuscate_shell_word_for_detection, _execution_flag_findings, _iter_shell_command_word_spans,
        _iter_top_level_shell_segments, _shell_command_segment,
    )

    command = expand_ansi_c_quotes(command)  # `env -S $'cmd'`; `$';'` is find's `;`, as `$'-exec'` is its -exec
    for _, payload in _execution_flag_findings(command):
        if payload:
            yield payload
    for segment in _iter_top_level_shell_segments(command, whole_redirects=True):
        for start, _, word in _iter_shell_command_word_spans(segment):
            name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower()
            if reader := _CARRIER_READERS.get(name):
                # Bound the carrier at its own command's end: in `echo "$(su -c 'x')"` the `)"` closing
                # the substitution is not su's argv and would leave the tokenizer an unmatched quote.
                yield from reader(_shell_command_segment(segment, start))


def carried_command_variants(command: str, capped: list[str] | None = None):
    """Detection variants for literal carried command strings, recursing a bounded depth; each is
    wrapper-peeled and command-start marked like the top-level command."""
    from approval.detection.patterns import _command_detection_variants

    seen, frontier = {command}, [command]
    for _ in range(_MAX_CARRIER_DEPTH):
        nested = []
        for source in frontier:
            for payload in _carried_payloads(source):
                if payload in seen:
                    continue
                seen.add(payload)
                yield from _command_detection_variants(payload, capped=capped, floors=True)
                # A literal heredoc body inside the payload is text here too, as at the top level.
                payload = _blank_literal_heredoc_bodies(payload)
                nested.append(payload)
                peeled = strip_wrapper_prefixes(payload)
                yield from _command_detection_variants(peeled, capped=capped, floors=True)
                # The peeled form can expose a carrier the raw walk stops before (`xargs su -c ...`).
                if peeled not in seen:
                    seen.add(peeled)
                    nested.append(peeled)
        frontier = nested
    if capped is not None:  # a carrier past the limit was not read: the caller must refuse, not pass it
        capped.extend(source for source in frontier if any(p not in seen for p in _carried_payloads(source)))


def hardline_detection_variants(command: str, capped: list[str] | None = None):
    """The shared detection variants plus the hardline-only command-position projections:
    exec wrappers (nice, timeout, command, doas ...) peeled using the original quote state so the
    verb lands on the _CMDPOS anchor, and literal command strings carried by env -S / su -c /
    runuser -c / sh -c / watch / git alias / tmux / find -exec scanned as commands of their own. Kept out of the dangerous
    layer, whose unanchored rules (pipe-to-shell sinks) would read a peeled `|| sudo bash` as
    `| bash`."""
    from approval.detection.patterns import _command_detection_variants
    from approval.detection.quoted_newlines import _mask_quoted_newlines

    seen = set()
    # The peel and carrier scans read a literal heredoc body (`cat <<'EOF'`) as the text it is.
    masked = _blank_literal_heredoc_bodies(_mask_quoted_newlines(command))
    stripped = strip_wrapper_prefixes(masked)
    # The peeled command gets the full variant set, not just normalization: a quoted verb behind a
    # wrapper (`nice "reboot"`) needs the same dequoting the bare `"reboot"` gets.
    # Its carried payloads too: `xargs sh -c 'nice reboot'` only exposes `sh -c` once peeled.
    peeled = itertools.chain(
        _command_detection_variants(stripped, capped=capped, floors=True),
        carried_command_variants(stripped, capped)) if stripped != masked else ()
    carried = carried_command_variants(_blank_literal_heredoc_bodies(command), capped)
    for variant in itertools.chain(_command_detection_variants(command, capped=capped, floors=True), peeled, carried):
        for candidate in (variant, dequote_rm_operands(variant) if "rm" in variant.lower() else variant):
            if candidate not in seen:
                seen.add(candidate)
                yield candidate


def _blank_literal_heredoc_bodies(command: str) -> str:
    """*command* with literal heredoc bodies blanked (newlines kept, so offsets and lines survive)."""
    spans = literal_heredoc_bodies(command)
    for start, end in reversed(spans):
        command = command[:start] + re.sub(r"[^\n]", " ", command[start:end]) + command[end:]
    return command


_MAX_RM_OPERANDS = 64
# Quote-removing a word with one of these would turn quoted text into syntax (`"/etc;backup"`).
_RM_OPERAND_SYNTAX = frozenset(";|&()<>`")


def dequote_rm_operands(variant: str) -> str:
    """*variant* with each quoted operand word of an ``rm`` command quote-removed, as the shell
    passes it (``"/"./*`` -> ``/./*``), so the rm rules judge the whole word, not its quoted prefix.
    A word that would contain whitespace or a shell operator is left alone: it is one operand, not
    several, and its quoted `;` is not a separator."""
    from approval.detection.patterns import (
        _RE_FLAGS, _RM_FLAG_PREFIX, _read_shell_word, _scan_shell, _splice, _strip_shell_word_syntax,
    )

    edits, cursor = [], 0
    for match in re.finditer(_RM_FLAG_PREFIX, variant, _RE_FLAGS):
        pos = match.end()
        if pos < cursor:
            continue
        for _ in range(_MAX_RM_OPERANDS):
            word_start, word_end, word = _read_shell_word(variant, pos)
            if word_start == word_end:
                break
            # A quoted glob char is a literal name (`"$HOME"/"*"`): removing its quotes would make it a glob.
            if ("'" in word or '"' in word) and not any(
                    kind == "char" and quote and word[i] in "*?[" for kind, i, _, quote in _scan_shell(word)):
                plain = _strip_shell_word_syntax(word)
                if plain and not any(char.isspace() or char in _RM_OPERAND_SYNTAX for char in plain):
                    edits.append((word_start, word_end, plain))
            pos = word_end
        cursor = pos
    return _splice(variant, edits) if edits else variant


# `cat <<'EOF'` / `tee f <<"EOF"`: a quoted delimiter makes the body literal, and these programs
# only copy it. Any other consumer may run it (`bash`, `ssh host`, `cat <<'EOF' | sh`).
_QUOTED_HEREDOC_RE = re.compile(r"""<<-?[ \t]*(['"])([A-Za-z0-9_.-]+)\1([^\n]*)\n""")
_LITERAL_HEREDOC_READERS = frozenset({"cat", "tee"})
_MAX_HEADER_CONTINUATIONS = 8


def _continues(line: str) -> bool:
    """True when *line* ends in an unescaped ``\\`` (a line continuation)."""
    return (len(line) - len(line.rstrip("\\"))) % 2 == 1


def literal_heredoc_bodies(command: str) -> list[tuple[int, int]]:
    """Spans of quoted-delimiter heredoc bodies that a literal reader only copies."""
    spans, cursor = [], 0
    for match in _QUOTED_HEREDOC_RE.finditer(command):
        if match.start() < cursor:
            continue  # inside an earlier body: text, not a redirection
        line_start = command.rfind("\n", 0, match.start()) + 1
        words = re.split(r"[;&|(]", command[line_start:match.start()])[-1].split()
        if not words or os.path.basename(words[0]).lower() not in _LITERAL_HEREDOC_READERS:
            continue
        # A `\`-newline continues the header (`cat <<'EOF' \` then `| sh`): the body starts after it.
        # Past a few continued lines the body is treated as runnable (never blanked), keeping this linear.
        header, body_start = match.group(3), match.end()
        for _ in range(_MAX_HEADER_CONTINUATIONS + 1):
            if not _continues(header) or re.search(r"[|;&]", header):
                break
            line_end = command.find("\n", body_start)
            line_end = len(command) if line_end < 0 else line_end
            header, body_start = header[:-1] + command[body_start:line_end], line_end + 1
        if re.search(r"[|;&]", header) or _continues(header) or body_start > len(command):
            continue
        # Only `<<-` strips leading tabs, so only there does a tab-indented delimiter line close the body.
        indent = r"\t*" if match.group(0).startswith("<<-") else ""
        close = re.compile("^" + indent + re.escape(match.group(2)) + "$", re.MULTILINE).search(command, body_start)
        cursor = close.end() if close else len(command)
        spans.append((body_start, close.start() if close else cursor))
    return spans
