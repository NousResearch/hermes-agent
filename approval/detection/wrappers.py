"""Command-position normalization for the hardline floor (detection-only rewrites).

The ``_CMDPOS``-anchored hardline rules see a verb only where the shell would run it. Two bounded
projections put a verb that IS run back on that anchor:

* ``strip_wrapper_prefixes`` blanks a leading chain of exec wrappers from a fixed set (``nice``,
  ``timeout 5``, ``command``, ``doas -u x``, a ``busybox`` / ``toybox`` applet selector ...), parsing each wrapper's own option grammar so an
  option operand is never mistaken for the program (``timeout -s KILL 5 reboot``).
* ``carried_command_variants`` re-scans the LITERAL command string a carrier would run: GNU
  ``env -S`` / ``--split-string``, the ``-c`` / ``--command`` argument of ``su`` / ``runuser`` / ``flock`` and the
  other ``_CARRIERS``, the ``-c`` script of a shell among a launcher's arguments (``find -exec sh -c``), plus
  wrapper-peeled spellings of ``sh -c`` payloads. Computed strings (``sh -c "$(...)"``) and scripts read
  from stdin (``echo cmd | sh``) are out of reach for a static scan.

This is heuristic hardening of the in-process approval floor, not a security boundary.
"""

import itertools
import os
import re
import shlex

# Adapted from Adolanium's wrapper-operand parser in #58643.
_WRAPPER_WORDS = frozenset({
    "sudo", "doas", "env", "exec", "nohup", "setsid", "time",
    "command", "builtin", "nice", "ionice", "stdbuf", "timeout", "xargs",
    # From Yuan Li's wrapper list in #131590.
    "prlimit", "flock", "unbuffer", "screen",
})

# Positional words a wrapper reads before the program: `flock /tmp/x.lock reboot` locks the file first.
_WRAPPER_LEADING_POSITIONALS = {"flock": 1}
_FLOCK_COMMAND_OPTIONS = frozenset({"-c", "--command"})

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
    "flock": {"-w", "-E", "--wait", "--timeout", "--conflict-exit-code"},
    "prlimit": {"-p", "--pid", "-o", "--output"},
    "screen": {"-S", "-c", "-e", "-h", "-p", "-s", "-t", "-T"},
    "ionice": {"-c", "-p", "--class", "--pid"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "time": {"-f", "-o", "--format", "--output"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "xargs": {"-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s",
              "--arg-file", "--delimiter", "--max-args", "--max-procs", "--max-chars",
              "--process-slot-var"},
}

_WRAPPER_NUM_OPERAND = {
    "sudo": {"-C", "--close-from"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-n", "--classdata"},
}

# Lookup / query modes name a program without running it (`command -v reboot`, `ionice -p 1`).
_WRAPPER_QUERY_OPTIONS = {
    "command": {"-v", "-V"}, "ionice": {"-p", "--pid", "--pgid", "--uid"},
    # `screen -r name` / `-x name` reattach to a session called name; they start no program (list modes:
    # _SCREEN_LIST_RE).
    "screen": {"-r", "-x"},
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

# A redirection before (or between) the words of a simple command (`2>/dev/null reboot`); not a heredoc or a
# process substitution. Its target word follows.
_LEADING_REDIRECT_RE = re.compile(r"[^\S\n]*+(?:\d+|&)?(?:>>|>&|>\||<>|<&|<<<|>|<)(?![<(])")

# GNU timeout durations: optional `+`, decimal/exponent, hex integer, inf/infinity, one s/m/h/d
# suffix (`-` is rejected); the numeric options (nice -n, ionice -n, sudo -C) take a plain integer.
_WRAPPER_DURATION_RE = re.compile(
    r"\+?(?:(?i:inf(?:inity)?)|0[xX][0-9a-fA-F]+|(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)[smhd]?")
_WRAPPER_NUMBER_RE = re.compile(r"[+-]?\d+")

# su / runuser: options that take a separate value (util-linux su-common.c), and the command option.
_SU_VALUE_SHORT = frozenset("sgGwu")
_SU_VALUE_LONG = frozenset({"--shell", "--group", "--supp-group", "--whitelist-environment", "--user"})
_SU_COMMAND_LONG = frozenset({"--command", "--session-command"})

# script (util-linux): the same, for its own options (`script -O log -c "…"`).
_SCRIPT_VALUE_SHORT = frozenset("IOBTmEo")
_SCRIPT_VALUE_LONG = frozenset({"--log-in", "--log-out", "--log-io", "--log-timing", "--logging-format", "--echo", "--output-limit"})

# watch (procps): options that take a separate value, also as the last letter of a bundle (`-dn 5`).
_WATCH_VALUE_OPTION_RE = re.compile(r"-[A-Za-z]*[nqs]|--(?:interval|equexit|shotsdir)")
# `-x` runs the words as they are, without a shell. What follows n, q, s or d in a bundle is that option's value.
_WATCH_EXEC_OPTION_RE = re.compile(r"-[A-Zabce-moprt-z]*x.*|--exec")

# Programs that run a shell named among their own arguments on this host (`find . -exec sh -c "…" \\;`).
_SHELL_LAUNCHERS = frozenset({
    "systemd-run", "runuser", "nsenter", "pkexec", "strace", "ltrace", "unshare", "setpriv", "find", "entr", "parallel",
    "fd", "bwrap", "numactl", "setarch", "dbus-run-session",
})
# The options of find and fd that a command follows.
_EXEC_ACTION_RES = {"find": re.compile(r"-(?:exec|ok)(?:dir)?"), "fd": re.compile(r"-[A-Za-z]*[xX]|--exec(?:-batch)?")}
# Programs with words of their own before the one they start that no option announces (`bwrap --bind A B`, `chroot DIR`).
_LOOSE_LAUNCHERS = frozenset({"bwrap", "setarch", "chroot", "taskset", "chrt"})
# Shells the structural -c scan of the shared detector leaves out.
_OTHER_SHELLS = frozenset({"ash", "rbash", "fish", "csh", "tcsh"})

_MAX_CARRIER_DEPTH = 3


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


def _is_wrapper_option(base: str, word: str, remaining: int) -> bool:
    """Whether *word* is an option the peel may drop. The ``-c`` after flock's lock file (*remaining* positionals
    read) stays with its script: carried_command_variants scans that."""
    if base == "flock" and not remaining and word in _FLOCK_COMMAND_OPTIONS:
        return False
    return word.startswith("-") and word != "-"


def _is_leading_positional(base: str, word: str, remaining: int) -> bool:
    """Whether *word* is a positional the wrapper reads before its program: timeout's duration,
    flock's lock file (*remaining* counts those still unread)."""
    return remaining > 0 or (base == "timeout" and bool(_WRAPPER_DURATION_RE.fullmatch(word)))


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
        if base not in _WRAPPER_WORDS:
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
            if _is_wrapper_option(base, oword, positionals):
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
    """Blank every leading wrapper chain so the real verb sits at the ``_CMDPOS`` anchor."""
    from approval.detection.patterns import _iter_shell_command_starts, _splice

    # Starts are not discovered in offset order (`if` bodies come after later commands), so sort
    # and drop overlaps before splicing against the original offsets.
    cuts = sorted(
        (start, end) for start in _iter_shell_command_starts(command)
        if (end := _wrapper_prefix_end(command, start)) > start
    )
    edits, last_end = [], -1
    for start, end in cuts:
        if start >= last_end:
            edits.append((start, end, " "))
            last_end = end
    return _splice(command, edits)


def _watch_command_payload(args: list[str]) -> str | None:
    """What ``watch`` runs: its words from the first non-option on, joined by spaces for ``sh -c``, or kept
    apart with ``-x``."""
    index, join = 0, " ".join
    while index < len(args) and args[index].startswith("-"):
        if args[index] == "--":
            index += 1
            break
        if _WATCH_EXEC_OPTION_RE.fullmatch(args[index]):
            join = shlex.join
        index += 2 if _WATCH_VALUE_OPTION_RE.fullmatch(args[index]) else 1
    return join(args[index:]) or None


def _program_name(word: str) -> str:
    return re.split(r"[\\/]", word)[-1].lower()


def _launcher_words(command: str) -> list[str]:
    """The words of the launcher *command*, redirections left out and an unquoted ``$(pidof web)`` in one piece."""
    from approval.detection.patterns import _read_shell_word, _shell_segment_tokens  # health: allow PLC0415 -- patterns and this module use each other

    words: list[str] = []
    end = 0
    while True:
        start, end, word = _read_shell_word(command, _skip_redirects(command, end))
        if start == end:
            return words
        tokens = _shell_segment_tokens(word, 0, script=True)
        words.append(tokens[0] if tokens and len(tokens) == 1 else word)


def _launched_commands(name: str, args: list[str]):
    """The word lists that may be the command the launcher *name* starts. A word right after an option may be
    that option's value, so the next one counts too (``strace -o trace sh``, ``strace -f sh``)."""
    if action := _EXEC_ACTION_RES.get(name):
        for index, word in enumerate(args):
            if action.fullmatch(word):
                yield from _launched_commands("", args[index + 1:])
        return
    after_option = False
    for index, word in enumerate(args):
        if word == "--":
            yield from _launched_commands("", args[index + 1:])
            return
        if word.startswith("-"):
            after_option = "=" not in word
            continue
        yield args[index:]
        if _program_name(word) in _LOOSE_LAUNCHERS:
            name = _program_name(word)
        elif not after_option and name not in _LOOSE_LAUNCHERS:
            return
        after_option = False


def _shell_script(words: list[str]) -> str | None:
    """The ``-c`` script of the shell command *words*. Another launcher or wrapper comes back whole, to be read
    as a command of its own (``find -exec sudo sh -c``); any other program's arguments are its data."""
    from approval.detection.patterns import _SHELL_NAMES, _bash_exec_payload  # health: allow PLC0415 -- patterns and this module use each other; the parser imports of its other functions are lazy too

    program, args = _program_name(words[0]) if words else "", words[1:]
    if program == "fish":  # only fish spells -c out, as `--command X` or `--command=X`
        args = [part for option in args for part in (
            ("-c", option.partition("=")[2]) if option.startswith("--command=")
            else ("-c",) if option == "--command" else (option,))]
    if program in _OTHER_SHELLS or program in _SHELL_NAMES:
        return _bash_exec_payload(args)[1]
    return shlex.join(words) if program in _CARRIERS or program in _WRAPPER_WORDS or program in _MULTI_CALL_WORDS else None


def _carried_payload(name: str, args: list[str]) -> str | None:
    """The command string the carrier *name* reads from its own *args* and hands to a shell, or None."""
    if name == "watch":
        return _watch_command_payload(args)
    if name == "sg":  # sg [-] GROUP [[-c] COMMAND]
        words = [word for word in args if word not in ("-", "-c")]
        return words[1] if len(words) > 1 else None
    if name in _FLOCK_COMMAND_OPTIONS:  # what is left of `flock FILE -c COMMAND` once flock and its file are peeled
        return args[0] if args else None
    if name == "trap":
        words = args[1:] if args[:1] == ["--"] else args
        return words[0] if words else None
    if name == "script":
        return _su_command_payload(args, _SCRIPT_VALUE_SHORT, _SCRIPT_VALUE_LONG)
    return _su_command_payload(args) if name in ("su", "runuser") else None


_CARRIERS = _SHELL_LAUNCHERS | _OTHER_SHELLS | _FLOCK_COMMAND_OPTIONS | {"env", "su", "script", "sg", "watch", "trap"}


def _su_command_payload(
        args: list[str], value_short: frozenset[str] = _SU_VALUE_SHORT, value_long: frozenset[str] = _SU_VALUE_LONG) -> str | None:
    """The ``-c`` / ``--command`` string of a ``su`` / ``runuser`` / ``script`` argv (getopt permutes, so it may
    follow the user name), or None."""
    index = 0
    while index < len(args):
        token = args[index]
        index += 1
        if token == "--":
            return None
        option, equals, value = token.partition("=")
        if option in _SU_COMMAND_LONG:
            return value if equals else (args[index] if index < len(args) else None)
        if option in value_long:
            index += 0 if equals else 1
            continue
        if not re.fullmatch(r"-[a-zA-Z].*", token):
            continue
        for offset, char in enumerate(token[1:], start=2):
            if char == "c":
                return token[offset:] or (args[index] if index < len(args) else None)
            if char in value_short:
                index += 0 if token[offset:] else 1
                break
    return None


def _carried_payloads(command: str):
    """Literal command strings that a shell -c or one of the _CARRIERS (env -S, su -c, watch …) would run."""
    from approval.detection.patterns import (
        _deobfuscate_shell_word_for_detection, _env_split_payload, _execution_flag_findings,
        _iter_shell_command_word_spans, _iter_top_level_shell_segments, _shell_command_segment,
        _shell_segment_tokens,
    )

    for _, payload in _execution_flag_findings(command, faithful=True):
        if payload:
            yield payload
    for segment in _iter_top_level_shell_segments(command, subst="q"):
        for start, _, word in _iter_shell_command_word_spans(segment):
            name = re.split(r"[\\/]", _deobfuscate_shell_word_for_detection(word))[-1].lower()
            if name not in _CARRIERS:
                continue
            # Bound the carrier at its own command's end: in `echo "$(su -c 'x')"` the `)"` closing
            # the substitution is not su's argv and would leave the tokenizer an unmatched quote.
            # env -S reads its string itself: an escaped `$` is an error to it, not a substitution.
            own = _shell_command_segment(segment, start)
            tokens = _launcher_words(own) if name in _SHELL_LAUNCHERS else _shell_segment_tokens(own, 0, script=name != "env")
            if not tokens:
                continue
            payloads = [_env_split_payload(tokens) if name == "env" else _carried_payload(name, tokens[1:])]
            if name in _OTHER_SHELLS:
                payloads.append(_shell_script(tokens))
            elif name in _SHELL_LAUNCHERS:
                payloads += map(_shell_script, _launched_commands(name, tokens[1:]))
            yield from filter(None, payloads)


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


def hardline_detection_variants(command: str, capped: list[str] | None = None):
    """The shared detection variants plus the hardline-only command-position projections:
    exec wrappers (nice, timeout, command, doas ...) peeled using the original quote state so the
    verb lands on the _CMDPOS anchor, and literal command strings carried by env -S / su -c /
    runuser -c / sh -c scanned as commands of their own. Kept out of the dangerous layer, whose
    unanchored rules (pipe-to-shell sinks) would read a peeled `|| sudo bash` as `| bash`."""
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
