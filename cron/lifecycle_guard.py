"""Gateway lifecycle guard for cron job creation.

A cron job that restarts/stops the gateway from inside the gateway (``hermes gateway restart``,
``launchctl kickstart ai.hermes.gateway``, ``systemctl restart hermes-gateway``) kills the process,
the supervisor revives it, auto-resume re-runs the turn: a SIGTERM-respawn loop.
``cron.jobs.create_job`` rejects such specs on every creation path. Patterns are command-shaped —
anchored on concrete command identifiers — so they cannot fire on prose. Defence-in-depth layer.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import signal
import stat
import sys
from itertools import pairwise
from pathlib import Path
from typing import Callable, Iterator, Optional

logger = logging.getLogger(__name__)


class GatewayLifecycleBlocked(ValueError):
    """Raised when a cron job spec contains a gateway-lifecycle command."""


# Shell-level command shapes that target the gateway lifecycle; each branch is anchored on a
# concrete command identifier so it fires only on command-shaped strings, never prose.
_GATEWAY_SERVICE_COMMAND = (
    # Branch A: destructive `hermes gateway` ops. `start` is excluded: starting from inside a
    # gateway is benign and a job may legitimately start a sibling profile. The lookbehind keeps
    # `hermes` from being a path component or word tail (`/docs/hermes gateway restart-notes.md`)
    # while every real command position (text start, whitespace, `;`/`&`/`|`, `$(`, backtick,
    # U+FFFD) still matches.
    # See #77173.
    # Windows spells the CLI with a launcher suffix (`hermes.exe`, npm-style `hermes.cmd`/`.ps1`);
    # same command, so the suffix is optional here.
    r"(?:(?<![/\w.\-])hermes(?:\.(?:exe|cmd|bat|com|ps1))?\s+gateway\s+(?:restart|stop|uninstall)\b)"
    # Branch B: launchctl ops anchored on a hermes-gateway label so unrelated hermes services stay
    # unblocked. `submit`/`bootstrap` register a NEW keepalive job wrapping an arbitrary helper (a
    # laundered restart); neutral-label submissions are caught by
    # `contains_launchctl_submit_command`. `bootout`/`remove`/`disable` are the
    # modern/legacy/durable forms of `unload`.
    # `submit` and `bootstrap` are included alongside the direct verbs (kickstart/etc.): `launchctl submit
    # -l ai.hermes.gateway-<suffix> -- <helper-script>` (or `launchctl bootstrap gui/<uid> <plist>`) creates
    # a NEW keepalive job wrapping an arbitrary helper, which is how a blocked direct restart/kill gets
    # laundered into a persistent restart loop instead (#62891) — same foot-gun, indirect shape.
    # Neutral-label submissions that dodge this text anchor are caught separately by
    # `contains_launchctl_submit_command` (execution-aware, label-independent). `bootout`/`remove`/`disable`
    # sit alongside `unload`: Apple deprecated load/unload in favour of bootstrap/bootout, so `bootout` is
    # the modern spelling of an already-listed verb, `remove` is its legacy sibling, and `disable` is what
    # makes an unload durable across boots. Omitting them left the bypassable approval layer
    # (approval/gate.py, skipped on force=True) as the only cover, while this hard block — documented as
    # "force=True cannot help here" — let them through (#80260).
    r"|(?:launchctl\s+(?:kickstart|unload|load|stop|restart|submit|bootstrap|bootout|remove|disable)\b[^\n]*\bhermes[.\-]?gateway)"
    # Branch C: systemctl ops on a hermes-gateway unit.
    r"|(?:systemctl\s+(?:-\S+\s+)*(?:restart|stop|start)\b[^\n]*\bhermes[.\-]?gateway)"
)

_GATEWAY_NAMED_KILL = (
    # Branch D: pkill/kill of the gateway process, both token orders. Leading \b keeps "skill" from
    # matching as "kill".
    # `taskkill` / `Stop-Process` are the Windows spellings of the same operation; `\bp?kill\b`
    # cannot reach inside `taskkill`, so they are named outright. Service-control forms (`net stop`,
    # `sc stop`) presuppose a service install this guard has no evidence of and stay uncovered.
    r"(?:\b(?:p?kill|taskkill|stop-process)\b[^\n]*\bhermes\b[^\n]*\bgateway)"
    r"|(?:\b(?:p?kill|taskkill|stop-process)\b[^\n]*\bgateway\b[^\n]*\bhermes)"
)
_GATEWAY_LIFECYCLE_PATTERN = re.compile(f"{_GATEWAY_SERVICE_COMMAND}|{_GATEWAY_NAMED_KILL}", re.IGNORECASE)
_GATEWAY_SERVICE_PATTERN = re.compile(_GATEWAY_SERVICE_COMMAND, re.IGNORECASE)
_GATEWAY_KILL_PATTERN = re.compile(_GATEWAY_NAMED_KILL, re.IGNORECASE)

# Branch E: process killers whose TARGET is the interpreter image hosting the gateway. A supervised
# gateway is literally `python.exe` / `python3.12` (`python -m hermes_cli.main gateway run`), so
# `taskkill /F /IM python.exe`, `pkill -9 python3` or `killall python` carry no hermes/gateway token
# yet terminate it (#113667). Token-aware rather than a line regex: option VALUES are never read as
# targets (`pkill -u <user> chrome`), `-f` cmdline patterns are judged as patterns, and other image
# names (`taskkill /F /IM chrome.exe`) stay available. Numeric-PID kills of OTHER processes stay
# allowed (the explicit PID / `proc_*` id IS the ownership-scoped route the rejection points to); a
# literal PID equal to the gateway's or an ancestor's is refused only when the caller supplies
# their PIDs (same PID namespace by construction, see `_targets_gateway_pid`).
_INTERPRETER_IMAGE_RE = re.compile(r"^pythonw?(?:\d+(?:\.\d+)*)?(?:\.exe)?$")
_HOST_INTERPRETER_NAME = Path(sys.executable).name.lower() if sys.executable else ""
_KILLER_VALUE_OPTIONS = {
    # procps pkill/pgrep options that consume the next token, so the value is never the pattern.
    "pkill": frozenset({
        "-g", "--pgroup", "-G", "--group", "-P", "--parent", "-s", "--session", "-t", "--terminal",
        "-u", "--euid", "-U", "--uid", "-F", "--pidfile", "--ns", "--nslist", "-d", "--delimiter",
        "--signal", "-O", "--older", "-r", "--runstates", "--cgroup", "-A", "--ignore-ancestors",
    }),
    "killall": frozenset({"-s", "--signal", "-u", "--user", "-o", "--older-than", "-y", "--younger-than",
                          "-n", "--ns", "-Z", "--context"}),
}
_KILLER_VALUE_OPTIONS["pgrep"] = _KILLER_VALUE_OPTIONS["pkill"]
_KILLER_VALUE_OPTIONS["pidof"] = frozenset({"-o", "--omit-pid", "-S", "--separator"})
# Regex metacharacters a pkill/pgrep ERE may carry around the interpreter name (`^python3?$`, `python.*`).
_ERE_TAIL = re.compile(r"[.*+?\\\[\](){}|].*$")
_ERE_WILDCARD_ONLY = re.compile(r"^[.*+?$\s]*$")
_NAME_KILLERS = frozenset({"pkill", "killall", "taskkill", "stop-process"})
_NAME_ENUMERATORS = frozenset({"pgrep", "pidof", "get-process"})
_KILL_VERB_RE = re.compile(r"(?i)\b(?:kill|taskkill|stop-process)\b")
# A `-f` pattern that does not start with the interpreter reaches the gateway cmdline
# (`python -m hermes_cli.main gateway run` / `hermes gateway run`) only through its own tokens;
# an unrelated script that merely contains "hermes" (`hermes-polis/run.sh`, `my_hermes_bot.py`)
# cannot match it. Same hermes+gateway pairing as Branch D, plus the module path.
_GATEWAY_CMDLINE_TOKEN_RE = re.compile(r"(?i)hermes_cli|\bhermes\b[^\n]*\bgateway\b|\bgateway\b[^\n]*\bhermes\b")
# Rejection text for Branch E, shared by every tool surface that runs the guard so the agent is
# pointed at the ownership-scoped route (proc_* id / explicit PID) rather than the shell.
HOST_INTERPRETER_KILL_REJECTION = (
    "Blocked: this command kills every process whose image/name matches the Python "
    "interpreter, which is the process hosting this gateway (and this command). "
    "Stop only the process you own instead: process(action=\"kill\", session_id=\"proc_…\") "
    "for a background job Hermes started, or kill/taskkill by its explicit PID."
)


def _is_interpreter_image(value: str, *, substring: bool = False) -> bool:
    """True when *value* (a process/image name, `*`-wildcard allowed) denotes the Python interpreter
    that hosts the gateway. *substring*: pkill/pgrep match an ERE anywhere in the name, so `py`
    reaches `python3` too."""
    name = value.strip().strip("\"'").lower().removesuffix(".exe")
    if not name:
        return False
    if name.endswith("*"):
        prefix = name.rstrip("*")
        return "python".startswith(prefix) or _HOST_INTERPRETER_NAME.startswith(prefix)
    if _INTERPRETER_IMAGE_RE.match(name) or name == _HOST_INTERPRETER_NAME.removesuffix(".exe"):
        return True
    return substring and len(name) >= 2 and "python".startswith(name)


def _pattern_reaches_host_interpreter(pattern: str, *, full_cmdline: bool, exact: bool) -> bool:
    """pkill/pgrep/killall operand semantics: an ERE against the process NAME (or, with `-f`, the full
    command line). `python -m hermes_cli.main …` is the gateway's own cmdline, so a `-f` pattern
    that names the interpreter and then only wildcards or a `hermes` token reaches it, while
    `python mt_add.py` (a specific script) does not."""
    core = pattern.strip().strip("\"'").lstrip("^")
    core = core.removesuffix("$")
    head, _, rest = core.partition(" ") if full_cmdline else (core, "", "")
    # A literal interpreter name first (`python3.12`: the dot is a version separator, not an ERE
    # wildcard); only then read the head as an ERE with a metacharacter tail (`python3?`, `python.*`).
    match = None if _is_interpreter_image(head, substring=not exact) else _ERE_TAIL.search(head)
    if match:
        rest = head[match.start():] + " " + rest
        head = head[: match.start()]
    if not _is_interpreter_image(head, substring=not exact):
        return full_cmdline and bool(_GATEWAY_CMDLINE_TOKEN_RE.search(core))
    return not rest.strip() or bool(_ERE_WILDCARD_ONLY.match(rest)) or "hermes" in rest.lower()


def _pgrep_options(args: list[str]) -> tuple[set[str], list[str]]:
    options: set[str] = set()
    operands: list[str] = []
    words = iter(args)
    value_options = _KILLER_VALUE_OPTIONS["pgrep"] - {"-A", "--ignore-ancestors"}
    for arg in words:
        if arg == "--":
            operands.extend(words)
            break
        if arg.startswith("--"):
            option, equals, _ = arg.partition("=")
            options.add(option)
            if option in value_options and not equals:
                next(words, None)
        elif arg.startswith("-") and len(arg) > 1:
            for index, letter in enumerate(arg[1:], 1):
                option = "-" + letter
                options.add(option)
                if option in value_options:
                    if index == len(arg) - 1:
                        next(words, None)
                    break
        else:
            operands.append(arg)
    return options, operands


def _killer_targets_host_interpreter(name: str, args: list[str]) -> bool:
    """Whether killer/enumerator *name* with argv *args* would select the host interpreter."""
    if name in ("pkill", "pgrep", "killall", "pidof"):
        # pkill/pgrep: ERE anywhere in the name unless -x; killall: exact name unless -r; pidof: exact.
        exact = name == "pidof" or (name == "killall") != any(t in ("-r", "--regexp", "-x", "--exact") for t in args)
        full_cmdline = name in ("pkill", "pgrep") and any(t in ("-f", "--full") for t in args)
        operands: list[str] = []
        position = 0
        while position < len(args):
            token = args[position]
            if token == "--":
                operands += args[position + 1:]
                break
            if token in _KILLER_VALUE_OPTIONS[name]:
                position += 2
                continue
            if not token.startswith("-"):
                operands.append(token)
            position += 1
        return any(_pattern_reaches_host_interpreter(op, full_cmdline=full_cmdline, exact=exact) for op in operands)
    if name == "taskkill":
        for position, token in enumerate(args[:-1]):
            option = token.lower().lstrip("/-")
            value = args[position + 1]
            if option == "im" and _is_interpreter_image(value):
                return True
            if option == "fi":
                filter_match = re.match(r"(?i)\s*['\"]?imagename\s+eq\s+(\S+)", value)
                if filter_match and _is_interpreter_image(filter_match.group(1)):
                    return True
        return False
    # Stop-Process / Get-Process: `-Name`/`-ProcessName` (also `-Name:value`), comma lists, positional
    # names for Get-Process.
    values: list[str] = []
    for position, token in enumerate(args):
        option, _, inline_value = token.partition(":")
        if option.lower() in ("-name", "-processname", "-n"):
            values.append(inline_value if inline_value else (args[position + 1] if position + 1 < len(args) else ""))
        elif name == "get-process" and not token.startswith("-") and (position == 0 or not args[position - 1].startswith("-")):
            values.append(token)
    return any(_is_interpreter_image(part) for value in values for part in value.split(","))


def _segment_names_host_interpreter(tokens: list[str], killers: frozenset[str]) -> bool:
    """Whether a tokenized segment runs one of *killers* against the host interpreter. The
    executable is read at the wrapper-peeled position first, then at the first killer token anywhere
    in the segment (`xargs kill`, Python argv lists)."""
    index = _executed_command_index(tokens)
    candidates = [index] if index is not None else []
    candidates += [i for i, token in enumerate(tokens) if _executable_name(token).lower().removesuffix(".exe") in killers]
    for position in candidates:
        name = _executable_name(tokens[position]).lower().removesuffix(".exe")
        if name in killers and _killer_targets_host_interpreter(name, tokens[position + 1:]):
            return True
    return False


def contains_host_interpreter_kill(text: str, *, structured_pid_scan: bool = False) -> bool:
    """Branch E entrypoint: a process killer aimed at the interpreter image hosting the gateway, or a
    name-derived PID feed into one (`pgrep python | xargs kill`, `kill $(pidof python3)`,
    `Get-Process python | Stop-Process`). Segment-tokenized, so quoted/spliced spellings and Python
    argv lists resolve the same way the shell resolves them."""
    normalized = _SHELL_LINE_CONTINUATION.sub(" ", text)
    kill_verb_present = bool(_KILL_VERB_RE.search(normalized))
    for segment in _iter_command_segments(normalized):
        joined = " ".join(segment)
        stripped = _ARGV_LIST_PUNCTUATION.sub(" ", joined)
        # Python argv lists (`subprocess.run(["taskkill", "/IM", "python.exe"])`) re-split only when
        # list punctuation was present, so a quoted `-f 'python my_script.py'` stays one operand.
        for tokens in ([segment, stripped.split()] if stripped != joined else [segment]):
            if _segment_names_host_interpreter(tokens, _NAME_KILLERS):
                return True
            if kill_verb_present and _segment_names_host_interpreter(tokens, _NAME_ENUMERATORS):
                # Exact launch selectors need data flow, not mere co-occurrence with a killer.
                # Keep the legacy broad image-name rule (e.g. an unqualified Python enumeration).
                if structured_pid_scan and any(_is_gateway_launch_selector(arg, regexp=True) for arg in tokens):
                    continue
                return True
    return False

# Every branch uses `[^\n]*` between verb and label so matches cannot span unrelated lines. A POSIX
# backslash-newline continuation is therefore collapsed to a space before matching (as the shell
# does) rather than loosening `[^\n]*`.
# Every branch above uses `[^\n]*` between its verb and the gateway identifier so the match can't span
# unrelated lines of a longer cron prompt/script, but that also means a real multi-line shell invocation
# split across continuation lines (e.g. `launchctl submit \` / `  -l ai.hermes.gateway-... \` / `  -- ...`,
# the exact reported shape in #62891) would otherwise slip past. Collapse continuations to a single space
# before matching, mirroring what the shell itself does, rather than loosening `[^\n]*` and risking false
# positives across genuinely separate lines.
_SHELL_LINE_CONTINUATION = re.compile(r"\\\r?\n[ \t]*")

# Python argv-list punctuation (`subprocess.run(["launchctl", "bootout", ...])`) separates exec'd
# words with brackets/commas. Stripped only for the token-join re-scan, never from raw text.
# See #68289.
_ARGV_LIST_PUNCTUATION = re.compile(r"[\[\],]+")

# Branch A2: `hermes -p <profile> gateway restart|stop` (also `--profile <name>` /
# `--profile=<name>`). The selector breaks Branch A's adjacency. A sibling-profile restart is a
# legitimate fleet operation, so the profile name is captured and blocked only when it equals the
# profile running the guard. `start` stays excluded as in Branch A.
# Unlike Branch A this form is NOT unconditionally self-targeting: issued from inside gateway `zeus`,
# `hermes -p venus gateway restart` operates on a sibling profile's gateway and is a legitimate fleet
# operation. The pattern captures the named profile so `contains_gateway_lifecycle_command` can block only
# the self-targeting shape (named profile == the profile running the guard). See #78028.
_PROFILE_FLAG_LIFECYCLE_PATTERN = re.compile(
    r"(?i)"
    r"hermes\s+"
    # Each flag has one parse: '-' plus its remainder, never two ways to split
    # '--'. A following flag cannot also be an optional value (#129281).
    # Possessive token/space runs avoid repartitioning whitespace on failure;
    # whole flag groups can still backtrack to expose the profile selector.
    # Do not cap the number of flags: that would silently allow long self-stops.
    r"(?:-\S++(?:\s++(?!-\S)\S++)?\s++)*"
    # The selector: exactly the shapes the CLI's `_apply_profile_override` accepts.
    r"(?:--profile=([^\s]+)|(?:-p|--profile)\s+([^\s]+))"
    # Any global flags between the selector and the subcommand.
    r"(?:\s++-\S++(?:\s++(?!-\S)\S++)?)*"
    r"\s+gateway\s+(?:restart|stop)"
)

# Branch B needs the label AFTER the verb in one `[^\n]*` span; a loop that builds the label in an
# EARLIER `;`-segment (`label=${item%%:*}; launchctl bootout "gui/$uid/$label"`) leaves only
# `$label` next to the verb. These verbs act on an EXISTING job, so the hermes-gateway label anchor
# stays correct, but the check is "verb anywhere AND label anywhere".
# No profile identity available: cannot prove self-targeting, so do not block — sibling restarts must stay
# allowed (#78028).
_LAUNCHCTL_LIFECYCLE_VERBS_RE = re.compile(
    r"(?i)\blaunchctl\s+(?:kickstart|unload|load|stop|restart|bootout|kill|disable|remove)\b"
)
_HERMES_GATEWAY_LABEL_RE = re.compile(r"(?i)\bhermes[.\-]?gateway\b")

_SHELL_EXECUTABLES = frozenset({"sh", "bash", "dash", "ksh", "zsh"})
_SHELL_OPTIONS_WITH_VALUES = frozenset({"-O", "+O", "-o", "+o"})
_SHELL_COMMAND_FLAGS = {"-c", "--command"}
_MAX_REFERENCED_SCRIPT_BYTES = 1024 * 1024
_MAX_REFERENCED_SCRIPT_DEPTH = 8
_CONTROL_CHARS = frozenset(";&|()")

# Directory names directly under `Library` that mark a FileProvider-backed subtree: `Mobile
# Documents` is iCloud Drive; `CloudStorage` hosts third-party providers (Dropbox, OneDrive, Google
# Drive, ...).
_CLOUD_PLACEHOLDER_MARKERS = frozenset({"Mobile Documents", "CloudStorage"})

# Executables whose arguments are DATA (search patterns, SQL, log filters) and cannot execute their
# argument text. Deliberately conservative: no `awk` (system()), no `sed` (`s///e`), no
# `echo`/`printf` (routinely piped into a shell), no `mysql` (`\\!` and `system` escapes).
_DATA_SINK_EXECUTABLES = frozenset(
    {"grep", "egrep", "fgrep", "rg", "ag", "ack", "journalctl", "sqlite3", "psql"}
)
# Argument shapes that smuggle execution back INTO a data sink (command/process substitution, psql
# `\!`). Any hit disables masking for the whole segment — fail closed to the plain regex verdict.
_UNSAFE_DATA_ARG_MARKERS = ("`", "$(", "<(", ">(", "\\!")
# sqlite3 dot-commands (`.shell`, `.system`) also disable masking. Dot must be followed by a NAME
# character so relative paths (`.`, `./x`) stay paths.
_DOT_COMMAND_ARGUMENT = re.compile(r"^\.[A-Za-z]")
# A data sink piped into a shell/interpreter can feed matched lines to execution; never mask it.
_PIPE_TO_INTERPRETER = re.compile(
    r"\|\s*&?\s*(?:sudo\s+)?(?:sh|bash|dash|ksh|zsh|xargs|eval|source)\b"
)

# Bytes sniffed before reading a referenced file in full (see _BINARY_MAGICS).
_BINARY_SNIFF_BYTES = 4096

_ReadRemoteScriptFn = Callable[[str], Optional[str]]

# Wrappers that hand execution to their argument tail: the real command sits further right, so a
# first-token-only guard would let `sudo bash ~/restart.sh` / `sudo launchctl submit ...` walk past.
# A guard that reads only the first token sees `sudo`/`env`/`nohup` and never inspects what they run, so
# `sudo bash ~/restart.sh` walked past the same walk that stops `bash ~/restart.sh`, and `sudo launchctl
# submit ...` past the label-independent submit block (#62891). `_PIPE_TO_INTERPRETER` above already reads
# `sudo ` this way for the pipe case; this generalises that reading to the command position.
_TRANSPARENT_COMMAND_PREFIXES = frozenset({
    "sudo", "doas", "env", "nohup", "setsid", "nice", "ionice", "stdbuf",
    "timeout", "exec", "command", "builtin", "eatmydata",
    # Privilege and namespace wrappers: options, then the command they run.
    "pkexec", "su", "runuser", "setpriv", "systemd-run", "nsenter", "unshare",
})

# Wrapper options that consume the NEXT token, so a value is never mistaken for the command.
_TRANSPARENT_PREFIX_VALUE_OPTIONS = {
    "sudo": {"-u", "-g", "-U", "-C", "-p", "-r", "-t", "-T", "--user", "--group", "--prompt"},
    "doas": {"-u", "-C"},
    "env": {"-u", "--unset", "-S", "--split-string", "-C", "--chdir"},
    "nice": {"-n", "--adjustment"},
    "ionice": {"-c", "-n", "-p", "--class", "--classdata"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    "timeout": {"-s", "-k", "--signal", "--kill-after"},
    "pkexec": {"--user"},
    "su": {"-s", "--shell", "-g", "--group", "-G", "--supp-group"},
    "runuser": {"-u", "--user", "-s", "--shell", "-g", "--group", "-G", "--supp-group"},
    "setpriv": {"--reuid", "--regid", "--groups", "--inh-caps", "--ambient-caps", "--bounding-set",
                "--selinux-label", "--apparmor-profile"},
    "systemd-run": {"-u", "--unit", "-p", "--property", "-E", "--setenv", "--slice",
                    "--description", "--uid", "--gid", "--on-calendar", "--service-type"},
    "nsenter": {"-t", "--target", "-S", "--setuid", "-G", "--setgid", "-r", "--root", "-w", "--wd"},
    "unshare": {"--map-user", "--map-group", "--setgroups", "-R", "--root", "-w", "--wd"},
}

# Wrapper options carrying a COMMAND STRING (shell source, re-scanned like `sh -c`); treating it as
# an opaque value would hide whatever it runs (`env -S 'bash ~/restart.sh'`).
_STRING_COMMAND_OPTIONS = {
    "env": ("-S", "--split-string"),
    "su": ("-c", "--command"),
    "runuser": ("-c", "--command"),
}

# Wrappers whose first non-option operand is a VALUE, not the command (`timeout 60 bash x.sh`).
_TRANSPARENT_PREFIX_OPERANDS = {"timeout": 1}

_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")

# Bound the walk: a pathological token run must not spin here.
_MAX_PREFIX_PEELS = 8

_BINARY_MAGICS = (
    b"\x7fELF",              # ELF — Linux/BSD executables and shared objects
    b"\xfe\xed\xfa\xce",     # Mach-O 32-bit
    b"\xfe\xed\xfa\xcf",     # Mach-O 64-bit
    b"\xce\xfa\xed\xfe",     # Mach-O 32-bit, byte-swapped
    b"\xcf\xfa\xed\xfe",     # Mach-O 64-bit, byte-swapped
    b"\xca\xfe\xba\xbe",     # Mach-O universal ("fat") binary
    b"MZ",                   # PE/COFF — Windows .exe/.dll
    b"!<arch>",              # static archive (.a)
    b"\x1f\x8b",             # gzip
    b"PK\x03\x04",           # zip (also .jar/.whl/.egg)
)


# --- profile identity -------------------------------------------------------------------------

def _current_profile_name() -> Optional[str]:
    """Profile running the guard (``hermes_cli.profiles.current_profile_name``); ``None`` if none."""
    from hermes_cli.profiles import current_profile_name

    return current_profile_name()


def _named_profile_is_current(named: str) -> bool:
    """True when *named* is the profile executing the guard. Without a profile identity
    self-targeting cannot be proven, so nothing is blocked (sibling restarts stay allowed)."""
    current = _current_profile_name()
    return bool(current) and named.strip().casefold() == current.strip().casefold()


# --- direct string scans ----------------------------------------------------------------------

def _contains_launchctl_gateway_lifecycle(normalized_text: str) -> bool:
    """Order-independent companion to Branch B — see the verbs regex comment."""
    return bool(_LAUNCHCTL_LIFECYCLE_VERBS_RE.search(normalized_text)) and bool(
        _HERMES_GATEWAY_LABEL_RE.search(normalized_text)
    )


def _lifecycle_pattern_matches(text: str, structured_pid_scan: bool) -> bool:
    if not structured_pid_scan:
        return bool(_GATEWAY_LIFECYCLE_PATTERN.search(text))
    # Launch selectors are data for the PID-flow scan. Never mask service-manager commands.
    return bool(_GATEWAY_SERVICE_PATTERN.search(text) or _GATEWAY_KILL_PATTERN.search(
        _GATEWAY_LAUNCH_RE.sub("launch-selector", text),
    ))


def contains_gateway_lifecycle_command(text: str, *, structured_pid_scan: bool = False) -> bool:
    """Return True if *text* contains a gateway lifecycle command pattern.

    Passes, in order: raw-text regex (the only pass that fires on inputs shlex cannot tokenize, e.g.
    Python source); profile-flag form; the same regex on each shell-tokenized segment with quotes/
    escapes resolved (closes splice bypasses like ``kick"start"`` / ``kick\\start``);
    order-independent launchctl pass. Single choke point for every recursion level of
    ``_contains_unsafe_gateway_action``.

    That second pass exists because a real shell resolves quote-splicing (``kick"start"``) and
    backslash-escaping (``kick\\start``) into one literal word — ``kickstart`` — before the command ever
    runs. The raw text still has the quote or backslash sitting between the verb's two halves, so the first
    pass alone lets a spliced verb reach ``launchctl``/``systemctl`` untouched while still executing as the
    blocked lifecycle command (#80269, reported against #80260's bootout parity fix). Tokenizing closes that
    gap while keeping the same gateway-label anchoring (``_GATEWAY_LIFECYCLE_PATTERN`` still requires a
    ``hermes``/``gateway`` token) — this function is the single choke point
    ``_contains_unsafe_gateway_action`` calls at every recursion level, so referenced-script and ``sh -c``
    payload scanning inherit the fix automatically.
    """
    if not text:
        return False
    # Provably inert heredoc bodies (quoted delimiter, data-sink consumer like `cat > f <<'EOF'`)
    # are documentation, not commands. The stripper fails open on ANY ambiguity (unquoted delimiter,
    # shell consumer, unterminated body), so executable heredocs are still scanned.
    # Heredoc bodies that are provably inert data (quoted delimiter, data-sink consumer like `cat > file
    # <<'EOF'`) are masked before scanning (#88336): a runbook line "a human can run: hermes gateway
    # restart" inside such a body is documentation, not a command this shell will execute.
    # ``mask_code_consumers=False`` keeps python/osascript bodies visible: their payload reaches a
    # shell at runtime (``os.system``, ``do shell script``), so masking it here would let an inline
    # lifecycle command hide in the blanked body (#127698).
    from approval.detection.shell_heredoc import strip_inert_heredoc_bodies

    text = strip_inert_heredoc_bodies(text, mask_code_consumers=False)
    normalized = _SHELL_LINE_CONTINUATION.sub(" ", text)
    if _lifecycle_pattern_matches(normalized, structured_pid_scan):
        return True
    # Profile-flag form: blocked only when the named profile IS the one running the guard.
    # Profile-flag form (#78028): `hermes -p <profile> gateway restart|stop` bypasses Branch A because the
    # selector sits between `hermes` and `gateway`. It is only the same foot-gun when the named profile IS
    # the profile running the guard — sibling-profile restarts are legitimate fleet operations and stay
    # allowed.
    profile_match = _PROFILE_FLAG_LIFECYCLE_PATTERN.search(normalized)
    if profile_match:
        named = profile_match.group(1) or profile_match.group(2)
        # Profile ids cannot contain quotes (`^[a-z0-9][a-z0-9_-]{0,63}$`), so a shell-quoted
        # `-p 'zeus'` compares equal to the bare name.
        if named and _named_profile_is_current(named.strip().strip("\"'")):
            return True
    # Token-aware pass. Tokens are also re-joined with Python argv-list punctuation stripped, since
    # `subprocess.run(["launchctl", "bootout", ...])` separates argv words with commas/brackets.
    # Token-aware second pass (#80269): re-run the pattern on shell-tokenized segments where quotes/escapes
    # are resolved, closing splice bypasses like `kick"start"`. Runs after the profile-flag check so both
    # passes apply independently.
    for segment in _iter_command_segments(normalized):
        joined = " ".join(segment)
        if joined and _lifecycle_pattern_matches(joined, structured_pid_scan):
            return True
        stripped = _ARGV_LIST_PUNCTUATION.sub(" ", joined)
        if stripped != joined and _lifecycle_pattern_matches(stripped, structured_pid_scan):
            return True
    # The label may be built in an earlier `;`-segment, so no pass above sees verb + label together.
    # Order-independent launchctl pass (#77083): a shell loop can build the gateway label from a variable
    # defined in an earlier `;`-separated segment (`label=${item%%:*}; launchctl bootout
    # "gui/$uid/$label"`), so neither the same-span regex nor same-segment tokenization sees verb and label
    # together. Check "verb anywhere AND label anywhere" instead.
    # Branch E (#113667): killers aimed at the interpreter image itself carry no hermes/gateway token.
    return _contains_launchctl_gateway_lifecycle(normalized) or contains_host_interpreter_kill(
        normalized, structured_pid_scan=structured_pid_scan,
    )


def first_gateway_lifecycle_match(text: str) -> Optional[str]:
    """The command-shaped span ``contains_gateway_lifecycle_command`` keys on, for rejection text.

    Covers the raw and shell-tokenized regex passes; None when only the profile-flag, split-label
    launchctl or interpreter-kill pass fired (callers then fall back to a generic message).
    """
    from approval.detection.shell_heredoc import strip_inert_heredoc_bodies

    normalized = _SHELL_LINE_CONTINUATION.sub(" ", strip_inert_heredoc_bodies(text or ""))
    match = _GATEWAY_LIFECYCLE_PATTERN.search(normalized)
    if match:
        return match.group(0)
    for segment in _iter_command_segments(normalized):
        joined = " ".join(segment)
        for candidate in (joined, _ARGV_LIST_PUNCTUATION.sub(" ", joined)):
            match = _GATEWAY_LIFECYCLE_PATTERN.search(candidate)
            if match:
                return match.group(0)
    return None


# Whole-walk work limits. The per-file cap and depth bound above limit one read, not the walk: a
# command can reference arbitrarily many scripts, and the pure-Python shlex pass (quadratic on a
# giant token) once held the GIL for minutes. These caps bound one whole walk and are charged
# BEFORE any text reaches shlex. Exhaustion fails closed (an unscanned script could hide a
# lifecycle command) and is logged at WARNING so an operator can tell it from a real block. Sizes
# sit well above any legitimate wrapper graph; remote reads are a backend roundtrip each, so they
# get a far tighter cap.
# See #78398.
_MAX_LIFECYCLE_SCAN_BYTES = _MAX_REFERENCED_SCRIPT_BYTES  # 1 MiB across the walk
_MAX_LIFECYCLE_SCAN_LINES = 16384
_MAX_LIFECYCLE_SCAN_LINE_BYTES = 64 * 1024
_MAX_LIFECYCLE_SCAN_PATHS = 1024
_MAX_LIFECYCLE_SCAN_REMOTE_READS = 64


class _LifecycleScanBudget:
    """Shared work budget for one complete referenced-script walk. ``refusal`` records why the walk
    failed closed for a reason other than a lifecycle command (budget, size, device, live SQLite,
    cloud placeholder) so the caller can tell the model the real reason (#113944)."""

    __slots__ = (
        "bytes_remaining",
        "lines_remaining",
        "paths_remaining",
        "refusal",
        "remote_reads_remaining",
        "scanned_bodies",
    )

    def __init__(self) -> None:
        # Read the module constants at construction so tests/operators can lower them at runtime.
        self.bytes_remaining = _MAX_LIFECYCLE_SCAN_BYTES
        self.lines_remaining = _MAX_LIFECYCLE_SCAN_LINES
        self.paths_remaining = _MAX_LIFECYCLE_SCAN_PATHS
        self.remote_reads_remaining = _MAX_LIFECYCLE_SCAN_REMOTE_READS
        self.refusal: Optional[str] = None
        self.scanned_bodies: set[str] = set()

    def charge_text(self, text: str, *, written_body: bool = False) -> bool:
        """Charge *text* before tokenization; False when it does not fit. A *written_body* is a
        substring of text already charged, so only its first scan is free: one ``tee`` body
        written to many paths is charged again for every further path."""
        if written_body and text not in self.scanned_bodies:
            self.scanned_bodies.add(text)
            return True
        # UTF-8 is >= one byte per code point, so the char count is a free lower bound.
        if len(text) > self.bytes_remaining:
            return False
        encoded = len(text.encode("utf-8", errors="replace"))
        if encoded > self.bytes_remaining:
            return False
        lines = text.count("\n") + 1
        if lines > self.lines_remaining:
            return False
        # One huge token is the quadratic shlex case; bound the longest physical line (chars, a
        # lower bound on bytes — tight enough for a DoS bound without a per-line encode).
        longest = max((len(line) for line in text.split("\n")), default=0)
        if longest > _MAX_LIFECYCLE_SCAN_LINE_BYTES:
            return False
        self.bytes_remaining -= encoded
        self.lines_remaining -= lines
        return True

    def charge_path(self) -> bool:
        """Charge one unique referenced path before any local/remote read."""
        if self.paths_remaining <= 0:
            return False
        self.paths_remaining -= 1
        return True

    def charge_remote_read(self) -> bool:
        """Charge one remote-backend read (a network roundtrip each)."""
        if self.remote_reads_remaining <= 0:
            return False
        self.remote_reads_remaining -= 1
        return True


def _capped_read_limit(max_bytes: Optional[int]) -> int:
    """Per-read byte cap: never above the per-file cap, never negative. One definition so local and
    remote reads cannot diverge.

    See #76762, #77703.
    """
    if max_bytes is None:
        return _MAX_REFERENCED_SCRIPT_BYTES
    return min(_MAX_REFERENCED_SCRIPT_BYTES, max(0, int(max_bytes)))


def lifecycle_scan_root_within_budget(text: str) -> bool:
    """Whether *text* may safely enter an optional tokenizer pass (``tools/terminal_tool.py`` gates
    its launchctl pre-scan on this). A FRESH budget, independent of the full guard's walk: the
    pre-scan may pass while the walk later exhausts, still fail-closed — only the friendlier
    launchctl diagnostic is lost. ``False`` is not a verdict: callers must still run the full guard."""
    try:
        return _LifecycleScanBudget().charge_text(text)
    except Exception:
        return False


def _budget_exhausted(budget: _LifecycleScanBudget, what: str, depth: int) -> bool:
    logger.warning(
        "lifecycle guard scan budget exhausted (%s at depth %d); "
        "failing closed — see _MAX_LIFECYCLE_SCAN_* in cron/lifecycle_guard.py",
        what, depth,
    )
    budget.refusal = f"the scan budget was exhausted ({what} at depth {depth})"
    return True


def _unreadable_reason(path: Path) -> str:
    """Name why an *executed* script failed closed without being scanned (live SQLite, device,
    oversized). Message-only: the fail-closed verdict itself came from the bounded reader."""
    from hermes_cli.sqlite_safe_read import has_live_connection

    if has_live_connection(path):
        return f"`{path}` is a SQLite database open in this gateway process"
    try:
        metadata = os.stat(path)
    except OSError:
        return f"`{path}` could not be read"
    if not stat.S_ISREG(metadata.st_mode):
        return f"`{path}` is not a regular file"
    return f"`{path}` is larger than the scan cap ({_MAX_REFERENCED_SCRIPT_BYTES} bytes) or the remaining walk budget"


def _refuse_unreadable(budget: _LifecycleScanBudget, path: Path, reason: str) -> bool:
    logger.warning("lifecycle guard cannot scan referenced script %s: %s; failing closed", path, reason)
    budget.refusal = reason
    return True


# --- shell tokenization -----------------------------------------------------------------------

def _split_logical_lines(text: str) -> list[str]:
    """Split on newlines outside quotes (a quoted newline is data, not a separator); honors
    escapes."""
    lines: list[str] = []
    current: list[str] = []
    in_single = in_double = escape = False
    for ch in text:
        if escape:
            escape = False
        elif ch == "\\":
            escape = True
        elif ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "\n" and not in_single and not in_double:
            lines.append("".join(current))
            current = []
            continue
        current.append(ch)
    if current:
        lines.append("".join(current))
    return lines


def _shlex_tokens(line: str, punctuation_chars: str = ";&|()") -> list[str]:
    """POSIX-tokenize one shell line, honoring quotes and `#` comments; raises ValueError."""
    lexer = shlex.shlex(line, posix=True, punctuation_chars=punctuation_chars)
    lexer.whitespace_split = True
    lexer.commenters = "#"
    return list(lexer)


def _split_segments(tokens: list[str], *, keep_controls: bool = False) -> Iterator[list[str]]:
    """Yield non-empty runs of *tokens* between control-operator tokens; with *keep_controls* each
    control token is also yielded as its own segment so the line can be rebuilt in order."""
    segment: list[str] = []
    for token in tokens:
        if token and set(token) <= _CONTROL_CHARS:
            if segment:
                yield segment
                segment = []
            if keep_controls:
                yield [token]
            continue
        segment.append(token)
    if segment:
        yield segment


def _iter_command_segments(command: str) -> Iterator[list[str]]:
    """Yield shell-tokenized command segments per logical line; a line shlex rejects (unbalanced
    quotes) falls back to per-physical-line tokenization."""
    for line in _split_logical_lines(command.replace("\\\n", "")):
        try:
            tokens = _shlex_tokens(line)
        except ValueError:
            for physical_line in line.splitlines():
                try:
                    yield from _split_segments(_shlex_tokens(physical_line))
                except ValueError:
                    continue
            continue
        yield from _split_segments(tokens)


def _executable_name(token: str) -> str:
    """Command name of an executable token. ``Path(token).name`` is "" for ``.``, ``..`` and ``/``;
    the POSIX dot-source builtin is spelled ``.``, so fall back to the raw token or ``.
    ./helper.sh`` would escape the sourced-script scan."""
    return Path(token).name or token


def _peel_transparent_prefixes(segment: list[str], index: int) -> int:
    """Index of the command a wrapper chain actually executes. Unchanged if not a wrapper; may be
    ``len(segment)`` when a wrapper has no operand — callers must bounds-check."""
    for _ in range(_MAX_PREFIX_PEELS):
        if index >= len(segment):
            return index
        name = _executable_name(segment[index])
        if name not in _TRANSPARENT_COMMAND_PREFIXES:
            return index
        value_options = _TRANSPARENT_PREFIX_VALUE_OPTIONS.get(name, frozenset())
        index += 1
        while index < len(segment):
            token = segment[index]
            if token == "--":
                # POSIX end-of-options: the command starts at the next token.
                index += 1
                break
            if token in value_options:
                index += 2
                continue
            if token.startswith("-") or _ENV_ASSIGNMENT.match(token):
                index += 1
                continue
            break
        for _ in range(_TRANSPARENT_PREFIX_OPERANDS.get(name, 0)):
            if index < len(segment) and not segment[index].startswith("-"):
                index += 1
    return index


def _command_token_index(segment: list[str]) -> Optional[int]:
    """Return the executable token index after simple env assignments."""
    return next((i for i, token in enumerate(segment) if not _ENV_ASSIGNMENT.match(token)), None)


def _executed_command_index(segment: list[str]) -> Optional[int]:
    """Index of the command a segment actually executes (env assignments and wrappers peeled)."""
    index = _command_token_index(segment)
    if index is None:
        return None
    index = _peel_transparent_prefixes(segment, index)
    return index if index < len(segment) else None


def contains_launchctl_submit_command(command: str) -> bool:
    """Detect an executed ``launchctl submit``/``bootstrap``, not quoted text.

    Label-independent by design: a NEW job's label is attacker-chosen, so a neutral name defeats any
    label-anchored regex. Both verbs register a persistent launchd job — never safe in the gateway.

    See #62891.
    """
    for segment in _iter_command_segments(command):
        index = _executed_command_index(segment)
        if index is not None and _executable_name(segment[index]) == "launchctl":
            arguments = segment[index + 1 :]
            if arguments and arguments[0].lower() in {"submit", "bootstrap"}:
                return True
    return False


def _mask_data_sink_arguments(text: str) -> str:
    """Replace data-sink executables' arguments with a neutral placeholder.

    The regex cannot tell an EXECUTED lifecycle command from the same characters as *data* (a grep
    pattern, a SQL literal): every argument of a ``_DATA_SINK_EXECUTABLES`` segment becomes ``arg``
    and a match that survives is a real command. Strictly fail-closed: masking is skipped when the
    line pipes into a shell/interpreter, any argument carries an execution marker, or the line
    cannot be tokenized. Masking can only ALLOW what the plain regex would block, never block more.
    """
    lines_out: list[str] = []
    changed = False
    for line in text.splitlines() or [text]:
        if _PIPE_TO_INTERPRETER.search(line):
            lines_out.append(line)
            continue
        try:
            tokens = _shlex_tokens(line)
        except ValueError:
            lines_out.append(line)
            continue

        rebuilt: list[str] = []
        for segment in _split_segments(tokens, keep_controls=True):
            index = _command_token_index(segment)
            if index is not None and Path(segment[index]).name in _DATA_SINK_EXECUTABLES:
                arguments = segment[index + 1 :]
                if not any(
                    _DOT_COMMAND_ARGUMENT.match(argument)
                    or any(marker in argument for marker in _UNSAFE_DATA_ARG_MARKERS)
                    for argument in arguments
                ):
                    changed = True
                    rebuilt.extend(segment[: index + 1])
                    rebuilt.extend("arg" for _ in arguments)
                    continue
            rebuilt.extend(segment)
        lines_out.append(" ".join(rebuilt))
    return "\n".join(lines_out) if changed else text


def _lifecycle_command_scan_with_data_exemption(text: str, *, structured_pid_scan: bool = False) -> bool:
    """Lifecycle scan exempting matches inside data arguments: cheap regex first (no-match pays
    nothing), then re-scan with data-sink arguments masked; only a surviving match blocks."""
    if not contains_gateway_lifecycle_command(text, structured_pid_scan=structured_pid_scan):
        return False
    normalized = _SHELL_LINE_CONTINUATION.sub(" ", text)
    return contains_gateway_lifecycle_command(_mask_data_sink_arguments(normalized), structured_pid_scan=structured_pid_scan)


# Shell syntax words that may precede the executed command in a `;`/`&&`-split segment
# (`if true; then kill N; fi`). Peeled only for the PID check; shlex has already dropped quotes, so a
# quoted `'then' kill N` peels too — a harmless over-block of a command that sends nothing.
_PID_SCAN_SYNTAX_PREFIXES = frozenset({"then", "do", "else", "elif", "if", "while", "until", "!", "{", "time"})
# A redirection operator, longest first: a partial `<<` match on `<<<` would leave the here-string
# word (`kill <<< -0 N`) to be read as an argument. Operator-only tokens also consume the next word.
_REDIRECT_OPERATOR_RE = re.compile(r"\d*(?:<<<|<<-|<<|<>|>>|>\||<|>)")
_KILL_LISTING_OPTIONS = frozenset({"-l", "-L", "--list", "--table"})
_KILL_SIGNAL_VALUE_OPTIONS = frozenset({"-s", "-n", "--signal"})
# Signals that leave the gateway running: 0 sends nothing, and SIGUSR2 is the documented
# faulthandler stack dump (registered with chain=False in gateway/run_startup.py).
_SIGUSR2 = getattr(signal, "SIGUSR2", None)
_GATEWAY_STACK_DUMP_SIGNALS = frozenset({"USR2"}) | (
    frozenset({str(int(_SIGUSR2))}) if _SIGUSR2 is not None else frozenset()
)


def _is_nonlethal_signal(spec: str, *, allow_stack_dump: bool) -> bool:
    signal_name = spec.upper().removeprefix("SIG")
    return signal_name == "0" or (allow_stack_dump and signal_name in _GATEWAY_STACK_DUMP_SIGNALS)


def _is_nonlethal_signal_option(arg: str, *, allow_stack_dump: bool) -> bool:
    """``-0`` / ``-s0`` / ``--signal=0``, ``-USR2`` / ``-SIGUSR2`` / ``-sUSR2`` / ``-12`` (Linux numbering)."""
    return arg[:1] == "-" and (
        _is_nonlethal_signal(arg.removeprefix("--signal=").lstrip("-"), allow_stack_dump=allow_stack_dump)
        or (arg[:2] in ("-s", "-n") and _is_nonlethal_signal(arg[2:], allow_stack_dump=allow_stack_dump))
    )


def _is_pid_operand(token: str, pid: int, *, group: bool = False) -> bool:
    """*token* names *pid*: ``N``, ``+N``, or (when *group*) the process-group target ``-N`` — the
    supervised gateway leads its own process group, so a group kill reaches it too."""
    if token[:1] == "+" or (group and token[:1] == "-"):
        token = token[1:]
    # Text compare: int() raises past 4300 digits, which would abort the whole walk.
    return token.isascii() and token.isdecimal() and token.lstrip("0") == str(pid)


def _kill_targets_pid(args: list[str], pid: int, *, allow_stack_dump: bool) -> bool:
    """Whether POSIX/procps ``kill`` with *args* signals literal *pid* (listings and signal-0 probes
    send nothing). A ``-N`` is a signal number until a signal or ``--`` was given; after that it is
    a process-group target."""
    position = 0
    signal_given = False
    while position < len(args):
        arg = args[position]
        if arg == "--":
            return any(_is_pid_operand(token, pid, group=True) for token in args[position + 1:])
        # Only before a signal was given: after one, `-0` / `-12` are process-group targets.
        if arg in _KILL_LISTING_OPTIONS or (not signal_given and _is_nonlethal_signal_option(arg, allow_stack_dump=allow_stack_dump)):
            return False
        if arg in _KILL_SIGNAL_VALUE_OPTIONS:
            if _is_nonlethal_signal(args[position + 1] if position + 1 < len(args) else "",
                                    allow_stack_dump=allow_stack_dump):
                return False
            signal_given = True
            position += 2
            continue
        if _is_pid_operand(arg, pid, group=signal_given):
            return True
        if redirect := _REDIRECT_OPERATOR_RE.match(arg):  # `kill 2>/dev/null -0 N`: not an operand
            position += 2 if redirect.end() == len(arg) else 1
            continue
        if not arg.startswith("-"):
            # The first operand ends option parsing: every later word is a target, so in
            # `kill 99 -N` the `-N` is a process group and `kill 99 -s 0 N` still signals N.
            return any(_is_pid_operand(token, pid, group=True) for token in args[position + 1:])
        signal_given = True
        position += 1
    return False


_STOP_PROCESS_VALUE_PARAMS = frozenset({"-id", "-name", "-n", "-processname", "-inputobject"})
_WHATIF_SWITCHES = frozenset({"-whatif", "-wi", "-whatif:$true", "-wi:$true"})
# Stop-Process parameters that take no argument: a `-WhatIf` right after one of these (or after a
# colon-bound `-X:v`) is a switch; after any other `-X` it may be X's value (`-ErrorVariable -WhatIf`).
_STOP_PROCESS_SWITCHES = _WHATIF_SWITCHES | frozenset(
    {"-force", "-passthru", "-confirm", "-cf", "-verbose", "-vb", "-debug", "-db"}
)
_WHATIF_PREVIEW_COMMANDS = frozenset({"stop-process", "spps", "kill"})
# Fail-closed: any of these ANYWHERE in the raw command, quoted or not, turns the preview exemption
# off. Line breaks other than space/tab (CR, LF, NEL, U+2028/U+2029, NBSP, ...), statement and pipeline
# separators, call/background `&`, blocks, (sub)expressions, splats, backtick escapes, comments,
# redirections, `--`/`--%`, Unicode dashes/quotes, and a nested powershell/pwsh (-c / -EncodedCommand).
_WHATIF_PREVIEW_DISQUALIFIER_RE = re.compile(r"(?i)[^\S \t]|[;|&{}()@$#`,%\\<>\u2010-\u201f]|--|powershell|pwsh")
# A colon-bound WhatIf (or a prefix of it): only `:$true` is a preview, `:$false` / `:0` run the stop.
_WHATIF_BOUND_RE = re.compile(r"(?i)-(?:wh[a-z]*|wi):")


def _preview_words(command: str) -> Optional[list[tuple[str, bool]]]:
    """Space/tab-separated words of *command*, each with whether it contains a quote; None when a
    quote is unbalanced."""
    words: list[tuple[str, bool]] = []
    current: list[str] = []
    quote, quoted = "", False
    for ch in command:
        if quote or ch not in " \t":
            if not quote and ch in "'\"":
                quote, quoted = ch, True
            elif ch == quote:
                quote = ""
            current.append(ch)
        elif current:
            words.append(("".join(current), quoted))
            current, quoted = [], False
    if quote:
        return None
    if current:
        words.append(("".join(current), quoted))
    return words


def _is_stop_process_whatif_preview(command: str) -> bool:
    """Whether the WHOLE raw *command* is one ``Stop-Process … -WhatIf`` statement, i.e. a preview that
    signals nothing. Exempt only when: no disqualifier (``_WHATIF_PREVIEW_DISQUALIFIER_RE``) appears
    anywhere; the first word is Stop-Process/spps/kill; every colon-bound WhatIf is ``:$true``; and
    ``-WhatIf`` / ``-wi`` (optionally ``:$true``) is an unquoted word that does not follow a
    parameter which takes a value. ``$`` is a disqualifier too, so ``-WhatIf:$true`` is the only word
    that may carry one."""
    words = _preview_words(command)
    if not words or words[0][1] or words[0][0].lower() not in _WHATIF_PREVIEW_COMMANDS:
        return False
    # Words split on space/tab only, so every other separator stays inside a word and is seen here.
    others = [word for word, _ in words if word.lower() not in _WHATIF_SWITCHES]
    if any(_WHATIF_BOUND_RE.search(word) or _WHATIF_PREVIEW_DISQUALIFIER_RE.search(word) for word in others):
        return False
    for (previous, _), (word, quoted) in pairwise(words):
        previous = previous.lower()
        # `-X: v` binds the NEXT word to X even when it looks like a parameter (`-ErrorVariable: -WhatIf`).
        after_value_param = previous[:1] == "-" and (
            previous.endswith(":") or ":" not in previous and previous not in _STOP_PROCESS_SWITCHES
        )
        if not quoted and word.lower() in _WHATIF_SWITCHES and not after_value_param:
            return True
    return False


def _windows_killer_targets_pid(name: str, args: list[str], pid: int, *, whatif_preview: bool = False) -> bool:
    """``taskkill /PID n`` (local only: ``/S`` names another host) or ``Stop-Process -Id n`` —
    also ``/PID:n`` / ``-Id:n``, comma lists split across spaces, and Stop-Process's positional Id.
    *whatif_preview*: the whole command is a ``-WhatIf`` preview (``_is_stop_process_whatif_preview``)."""
    # `-Id 1, 2` tokenizes as `1,` `2`: rejoin comma lists before reading values.
    args = re.sub(r"\s*,\s*", ",", " ".join(args)).split()
    lowered = [arg.lower() for arg in args]
    # PowerShell's WhatIf switch previews Stop-Process without signaling the target. Decided on the
    # raw command, not these shlex args: shlex drops quotes and `{`/`}`/CR boundaries, so a -WhatIf
    # bound to a scriptblock, a later CR statement or a -ErrorVariable value would look like a switch.
    if name == "stop-process" and whatif_preview:
        return False
    if name == "taskkill" and "/s" in lowered:
        return False
    flags = ("/pid", "-pid") if name == "taskkill" else ("-id",)
    values: list[str] = []
    position = 0
    while position < len(args):
        flag, colon, inline = lowered[position].partition(":")
        if flag in flags:
            values.append(inline if colon else (args[position + 1] if position + 1 < len(args) else ""))
        elif name == "stop-process" and not lowered[position].startswith("-"):
            # The positional operand binds to -Id. A bare token after an unlisted option
            # (`-ErrorAction Stop -Id N`) may be that option's value, so keep scanning.
            values.append(args[position])
        if name == "stop-process" and flag in _STOP_PROCESS_VALUE_PARAMS and not colon:
            position += 1
        position += 1
    return any(_is_pid_operand(part, pid) for value in values for part in value.split(","))


# Wrappers whose payload is a command STRING run in the same PID namespace; their joined operands
# are re-scanned for the literal-PID check.
_PID_SCAN_STRING_RUNNERS = {"eval": None, "powershell": ("-c", "-command"), "pwsh": ("-c", "-command"),
                            "cmd": ("/c", "/k")}


def _string_runner_payload(name: str, args: list[str]) -> Optional[str]:
    """Command text ``eval …`` / ``powershell -c …`` / ``cmd /c …`` hands to a parser, else None."""
    flags = _PID_SCAN_STRING_RUNNERS[name]
    if flags is None:
        return " ".join(args)
    lowered = [arg.lower() for arg in args]
    return next((" ".join(args[i + 1:]) for i, flag in enumerate(lowered) if flag in flags), None)


# Command-substitution bodies (backtick and `$(…)`, including inside double quotes) run as commands.
# Matched on raw text, so a single-quoted literal over-blocks — harmless for a gateway-PID kill.
_PID_SCAN_SUBSTITUTION_RE = re.compile(r"`([^`]*)`|\$\(([^()]*)\)")


# Match known launch operands, never execute command text or compile a user-supplied regex.
_GATEWAY_LAUNCH_RE = re.compile(r"(?:(?:hermes(?:\.exe)?|hermes_cli\.main)\s+gateway|hermes-gateway(?:\.exe)?)\s+run")
_AWK_REGEX_ADDRESS = re.compile(r"^\s*/((?:\\.|[^/\\])*)/\s*\{")
_AWK_COMMANDS = frozenset({"awk", "gawk", "mawk"})
_PID_PIPE_STAGES = _AWK_COMMANDS | frozenset({
    "grep", "cut", "head", "tail", "sort", "uniq", "sed", "tr", "select-object", "where-object", "foreach-object", "%",
})
_GREP_SELECTOR_FLAGS = frozenset({"-E", "-F", "-i", "-e", "--extended-regexp", "--fixed-strings", "--ignore-case", "--regexp"})
_PS_PID_SOURCES = frozenset({"get-process", "get-ciminstance"})
_PID_PIPE_OPERATORS = ("|", "|&")
_PID_CONTINUATION_RE = re.compile(r"[\\`]\r?\n")
_PID_VARIABLE_RE = re.compile(r"\$\{?(\w+)\}?$")
_PS_CURRENT_PID_RE = re.compile(r"(?i)\$(?:_|psitem)(?:\.(?:id|processid))?$")
# NUL cannot occur in an executed shell argument. It keeps the abstract value distinct from data.
_SELECTED_PID = "\x00gateway-pid\x00"
_SELECTED_PID_NUMBER = 10**32


def _is_gateway_launch_selector(pattern: str, *, regexp: bool = False) -> bool:
    pattern = pattern.strip()
    if regexp:
        pattern = pattern.removeprefix("^").removesuffix("$").replace(r"\.", ".").replace("[h]ermes", "hermes")
    # A qualified interpreter is part of the selector, not a path for the guard to open.
    prefix, module_flag, module = pattern.partition(" -m ")
    if module_flag and _is_interpreter_image(re.split(r"[/\\]", prefix.strip("\"'"))[-1]):
        pattern = module
    return bool(_GATEWAY_LAUNCH_RE.fullmatch(pattern))


def _pgrep_selector(args: list[str]) -> bool:
    options, operands = _pgrep_options(args)
    return ("-f" in options or "--full" in options) and not options.intersection({"-v", "--inverse", "--invert"}) and (
        len(operands) == 1 and _is_gateway_launch_selector(operands[0], regexp=True)
    )


def _filters_gateway_launch(source: str, name: str, args: list[str]) -> bool:
    if source == "ps" and name == "grep":
        if any(arg.startswith("-") and arg != "--" and arg not in _GREP_SELECTOR_FLAGS for arg in args):
            return False
        patterns = [arg for arg in args if not arg.startswith("-")]
        fixed = "-F" in args or "--fixed-strings" in args
        return len(patterns) == 1 and _is_gateway_launch_selector(patterns[0], regexp=not fixed)
    if source == "ps" and name in _AWK_COMMANDS:
        return any(_is_gateway_launch_selector(match[1], regexp=True)
                   for arg in args if (match := _AWK_REGEX_ADDRESS.match(arg)))
    if source not in _PS_PID_SOURCES or name not in ("where-object", "where", "?"):
        return False
    values = [arg for arg in args if arg not in ("{", "}")]
    if len(values) != 3 or values[0].lower() not in ("commandline", "$_.commandline", "$psitem.commandline"):
        return False
    op, pattern = values[1].lower(), values[2].lower()
    if op == "-like":
        return _is_gateway_launch_selector(pattern.strip("*"))
    return op == "-match" and _is_gateway_launch_selector(pattern, regexp=True)


def _xargs_command(args: list[str]) -> list[str]:
    """Return the command argv after xargs options, without treating later data as executable."""
    value_flags = {"-a", "-d", "-E", "-I", "-L", "-n", "-P", "-s", "--arg-file",
                   "--delimiter", "--eof", "--replace", "--max-lines", "--max-args", "--max-procs", "--max-chars"}
    position = 0
    while position < len(args) and args[position].startswith("-"):
        flag = args[position]
        position += 2 if flag in value_flags else 1
        if flag == "--":
            break
    return args[position:]


def _kill_alias_has_ps_binding(args: list[str]) -> bool:
    # These operands are meaningful to Stop-Process, but not to POSIX kill.
    return any(arg.lower().partition(":")[0] == "-id" or re.fullmatch(r"[+\d,]+", arg) and "," in arg for arg in args)


def _kills_selected_pid(name: str, args: list[str], piped: bool) -> bool:
    if name == "xargs":
        command = _xargs_command(args)
        index = _executed_command_index(command)
        if index is None:
            return False
        sink = _executable_name(command[index]).lower().removesuffix(".exe")
        if sink in ("kill", "taskkill", "stop-process", "spps"):
            operands = command[index + 1:]
            # Redirection is stdin for xargs, not an operand of the spawned killer.
            if operands[-2:] == ["<", _SELECTED_PID]:
                piped, operands = True, operands[:-2]
            if piped or _SELECTED_PID in args[:len(args) - len(command)]:
                operands = [*operands, _SELECTED_PID]
            return _kills_selected_pid(sink, operands, False)
        return False
    if name in ("sh", "bash", "dash", "zsh", "ksh", "fish", "eval", "source", "."):
        return (piped and (not args or args[0] in ("-s", "/dev/stdin", "/dev/fd/0"))) or any(
            _SELECTED_PID in arg for arg in args
        )
    if name == "invoke-cimmethod":
        return piped and any(a.lower() == "-methodname" and b.lower() == "terminate" for a, b in pairwise(args))
    if name in ("stop-process", "spps", "kill") and piped:
        return True  # PowerShell binds the selected process object from the pipeline.
    if not any(_SELECTED_PID in arg for arg in args):
        return False
    synthetic = [re.sub(re.escape(_SELECTED_PID) + r"(?:\.(?:id|processid))?", str(_SELECTED_PID_NUMBER),
                        arg, flags=re.IGNORECASE) for arg in args]
    if name == "kill" and not _kill_alias_has_ps_binding(synthetic):
        return _kill_targets_pid(synthetic, _SELECTED_PID_NUMBER, allow_stack_dump=True)
    if name in ("kill", "stop-process", "spps", "taskkill"):
        return _windows_killer_targets_pid("taskkill" if name == "taskkill" else "stop-process",
                                           synthetic, _SELECTED_PID_NUMBER)
    return False


def _pid_flow_units(command: str) -> Iterator[tuple[list[str], bool]]:
    """Tokenise logical lines, carrying the incoming pipe through a continued newline."""
    piped = False
    for line in _split_logical_lines(command):
        try:
            tokens = _shlex_tokens(line)
        except ValueError:
            piped = False
            continue
        for segment in _split_segments(tokens, keep_controls=True):
            if len(segment) == 1 and set(segment[0]) <= _CONTROL_CHARS:
                piped = segment[0] in _PID_PIPE_OPERATORS
            else:
                yield segment, piped
                piped = False


def _pid_expression_spans(command: str) -> Iterator[tuple[int, int, str, bool]]:
    """Find substitutions, process substitutions and PS parenthesised process expressions.

    Use the approval lexer's quote/escape rules; the outer stage sees a value, not a nested pipe.
    The boolean marks a plain parenthesised expression, which is replaced only if it selects a PID.
    """
    from approval.detection.parser_budget import _scan_shell

    parens: list[tuple[int, int, bool]] = []
    for kind, start, end, quote in _scan_shell(command, subst="uq", comments=True):
        if end is None:
            continue
        if kind == "subst" and not parens:
            yield start, end, command[start + (1 if command[start] == "`" else 2):end - 1], False
        elif kind == "char" and not quote and command[start] == "(":
            process_sub = command[start - 1:start] == "<"
            parens.append((start - process_sub, start + 1, not process_sub))
        elif kind == "char" and not quote and command[start] == ")" and parens:
            begin, body, plain = parens.pop()
            if not parens and (not plain or command[body:start].lstrip().lower().startswith(tuple(_PS_PID_SOURCES))):
                yield begin, end, command[body:start], plain


def _selected_pid_expansions(command: str, depth: int) -> tuple[str, bool]:
    """Replace known selector output with an abstract value; independently scan executed bodies."""
    if depth >= _MAX_REFERENCED_SCRIPT_DEPTH:
        return command, False
    pieces: list[str] = []
    last = 0
    for start, end, body, plain in _pid_expression_spans(command):
        selected, unsafe = _scan_runtime_pid_flow(body, depth + 1)
        if unsafe:
            return command, True
        if selected or not plain:
            # An unknown expansion still occupies one operand. Don't leak its tokens to the outer pipe.
            pieces.extend((command[last:start], _SELECTED_PID if selected else "__unknown_expansion__"))
            last = end
    return "".join((*pieces, command[last:])), False


def _loop_binding(name: str, args: list[str], selected: bool) -> str:
    if name == "for" and args[1:2] == ["in"] and _SELECTED_PID in args[2:]:
        return args[0]
    if name == "while" and selected and args and args[-1].isidentifier():
        command = _executed_command_index(args)
        if command is not None and args[command] == "read":
            return args[-1]
    return ""


def _pid_flow_command(segment: list[str]) -> tuple[str, list[str]]:
    while segment and segment[0] in _PID_SCAN_SYNTAX_PREFIXES - {"while"}:
        segment = segment[1:]
    index = _executed_command_index(segment)
    if index is None:
        return "", []
    return _executable_name(segment[index]).lower().removesuffix(".exe"), segment[index + 1:]


def _pid_flow_output(source: str, selected: bool, name: str, args: list[str]) -> tuple[str, bool]:
    # CommandLine on the Get-Process object is PS7-only; Win32_Process via CIM works on PS 5.1.
    if name in ("ps", "get-process") or name == "get-ciminstance" and any(a.lower() == "win32_process" for a in args):
        return name, False
    if name == "pgrep":
        return "", _pgrep_selector(args)
    if _filters_gateway_launch(source, name, args):
        return "", True
    return (source, selected) if name in _PID_PIPE_STAGES else ("", False)


def _scan_runtime_pid_flow(command: str, depth: int = 0) -> tuple[bool, bool]:
    """Return (selected output, unsafe sink) for the supported shell idioms, without evaluating them."""
    command = _PID_CONTINUATION_RE.sub("", command).replace("\r\n", "\n").replace("\r", "\n")
    command, unsafe = _selected_pid_expansions(command, depth)
    if unsafe:
        return False, True
    source, selected = "", False
    loops: list[str] = []
    for segment, piped in _pid_flow_units(command):
        if not piped:
            source, selected = "", False
        name, args = _pid_flow_command(segment)
        if name in ("for", "while", "until"):
            loops.append(_loop_binding(name, args, selected))
        elif name == "done" and loops:
            loops.pop()
        if loops:
            args = [_SELECTED_PID if (match := _PID_VARIABLE_RE.fullmatch(arg)) and match[1] in loops else arg
                    for arg in args]
        if selected and name in ("foreach-object", "%") and args[:1] == ["{"]:
            sink, operands = _pid_flow_command(args[1:])
            values = [_SELECTED_PID if _PS_CURRENT_PID_RE.fullmatch(arg) else arg for arg in operands]
            if _kills_selected_pid(sink, values, False):
                return False, True
        if _kills_selected_pid(name, args, selected):
            return False, True
        source, selected = _pid_flow_output(source, selected, name, args)
    return selected, False


def _contains_gateway_cmdline_kill(command: str) -> bool:
    if "ermes" not in command.lower():
        return False
    from approval.detection.parser_budget import parser_budget

    with parser_budget(command):
        return _scan_runtime_pid_flow(command)[1]


def _targets_gateway_pid(
    command: str, gateway_pid: int, ancestors: tuple[int, ...], *,
    depth: int = 0, rescan: Optional[Callable[[str], bool]] = None,
) -> bool:
    """An executed kill whose literal PID targets the gateway (#149944) or one of its ancestors.
    Arbitrary shell expressions are not evaluated. ``sh -c`` payloads and
    referenced scripts reach this through the recursive walk; ``eval`` / ``powershell -c`` / ``cmd /c``
    payloads go to *rescan* (the walk passes its own ``recurse``, so they open ``sh -c`` payloads and
    scripts too). Command substitutions are matched on raw text, quotes included, so they are re-scanned
    by this check alone: the full walk would fail closed on an inert ``'$(bash /dev/null)'``."""
    from approval.detection.shell_heredoc import strip_inert_heredoc_bodies

    rescan = rescan or (lambda text: _targets_gateway_pid(text, gateway_pid, ancestors, depth=depth + 1))
    targets = (gateway_pid, *ancestors)
    # Only the top-level command can be a preview: a nested payload / script / substitution never is.
    whatif_preview = depth == 0 and _is_stop_process_whatif_preview(command)
    command = strip_inert_heredoc_bodies(command)
    if _contains_gateway_cmdline_kill(command):
        return True
    if depth < _MAX_REFERENCED_SCRIPT_DEPTH:
        for match in _PID_SCAN_SUBSTITUTION_RE.finditer(command):
            body = match.group(1) if match.group(1) is not None else match.group(2)
            if _targets_gateway_pid(body, gateway_pid, ancestors, depth=depth + 1):
                return True
    for segment in _iter_command_segments(command):
        offset = 0
        while offset < len(segment):
            token = segment[offset]
            if token in _PID_SCAN_SYNTAX_PREFIXES:
                offset += 2 if token == "time" and segment[offset + 1:offset + 2] == ["-p"] else 1
            elif redirect := _REDIRECT_OPERATOR_RE.match(token):  # `>/dev/null kill N`
                offset += 2 if redirect.end() == len(token) else 1  # `> f kill` vs `>f kill`
            else:
                break
        segment = segment[offset:]
        index = _executed_command_index(segment)
        if index is None:
            continue
        name = _executable_name(segment[index]).lower().removesuffix(".exe")
        name = "stop-process" if name == "spps" else name  # PowerShell's built-in Stop-Process alias
        args = segment[index + 1:]
        if name == "kill" and any(
            _kill_targets_pid(args, pid, allow_stack_dump=pid == gateway_pid) for pid in targets
        ):
            return True
        windows_name = name
        if name == "kill" and _kill_alias_has_ps_binding(args):
            windows_name = "stop-process"
        if windows_name in ("taskkill", "stop-process") and any(
            _windows_killer_targets_pid(windows_name, args, pid, whatif_preview=whatif_preview and name != "kill")
            for pid in targets
        ):
            return True
        if name in _PID_SCAN_STRING_RUNNERS and depth < _MAX_REFERENCED_SCRIPT_DEPTH:
            payload = _string_runner_payload(name, args)
            if payload and rescan(payload):
                return True
    return False


def _direct_lifecycle_scan(command: str, *, structured_pid_scan: bool = False) -> bool:
    """Pure-string direct scans: lifecycle regex (data-exempted) + submit."""
    return (
        _lifecycle_command_scan_with_data_exemption(command, structured_pid_scan=structured_pid_scan)
        or contains_launchctl_submit_command(command)
    )


# --- path handling ----------------------------------------------------------------------------

def _resolve_lenient(path: Path) -> Path:
    """``path.resolve(strict=False)``, falling back to *path* on OSError (unreadable/long) or
    ValueError (embedded NUL from decoded binary tokenized as a path) — never crash the guard."""
    try:
        return path.resolve(strict=False)
    except (OSError, ValueError):
        return path


def _is_cloud_placeholder_path(path: Path) -> bool:
    """True for paths inside a macOS FileProvider-backed subtree. ``O_NONBLOCK`` does not make
    regular-file reads non-blocking, so opening an evicted placeholder can wait indefinitely for
    hydration before any command timeout starts: identify the boundary from the path alone."""
    parts = path.parts
    return any(
        parts[index - 1] == "Library" and part in _CLOUD_PLACEHOLDER_MARKERS
        for index, part in enumerate(parts)
        if index
    )


def _on_cloud_path(path: Path) -> bool:
    """Lexical OR resolved cloud check: covers direct cloud paths and local symlinks into one."""
    return _is_cloud_placeholder_path(path) or _is_cloud_placeholder_path(_resolve_lenient(path))


def _expand_candidate_path(candidate: str) -> Optional[Path]:
    """Sanitize a tokenized path candidate at the ingestion boundary. Tokens from shlex-splitting
    arbitrary (possibly binary-decoded) text can carry NUL or junk that each downstream ``Path`` op
    rejects differently (ValueError, RuntimeError when HOME is unset under launchd, OSError); reject
    once here. ``None`` = not a real path, nothing to scan.

    Every OS-facing ``Path`` operation downstream (``expanduser``, ``os.open``, ``resolve``) raises a
    *different* exception for the same junk (``ValueError: embedded null byte``, ``RuntimeError: Could not
    determine home directory`` when HOME is unset under launchd, OSError for over-long paths). Rejecting
    here — once, before any OS call — is the whole-class fix; catching per-syscall was the whack-a-mole that
    produced #76762, #77703, #77780, and #78256.
    """
    if not candidate or "\x00" in candidate:
        return None
    try:
        return Path(candidate).expanduser()
    except (ValueError, RuntimeError, OSError):
        return None


def _resolved_or_nothing(candidate: str, cwd: Optional[str]) -> Iterator[Path]:
    """Yield *candidate* anchored on *cwd* (or the process cwd) when it is a real path."""
    path = _expand_candidate_path(candidate)
    if path is None:
        return
    if not path.is_absolute():
        try:
            path = Path(cwd or Path.cwd()) / path
        except OSError:
            # Path.cwd() can raise when the process cwd was deleted.
            return
    yield path


def _resolve_script_path(script_path: str) -> Optional[Path]:
    """Resolve a cron ``script`` value the way ``cron.scheduler`` does (relative paths live under
    ``<HERMES_HOME>/scripts/``) so the guard scans the file that will actually run."""
    from hermes_constants import get_hermes_home

    raw = _expand_candidate_path(script_path)
    if raw is None:
        return None
    if raw.is_absolute():
        return raw
    try:
        return get_hermes_home() / "scripts" / raw
    except (RuntimeError, OSError):
        # get_hermes_home() falls back to Path.home(), which raises when neither HERMES_HOME nor
        # HOME is resolvable (launchd/systemd) — same ingestion contract: nothing to scan.
        return None


def _resolve_script_directory(script_path: str) -> Optional[str]:
    """Return the directory *script_path* resolves to, handling relative names."""
    try:
        path = _resolve_script_path(script_path)
        if path is not None and path.is_absolute():
            return str(path.parent)
    except Exception:
        pass
    return None


# --- referenced-script discovery --------------------------------------------------------------

def _iter_option_values(segment: list[str], start: int, option: str) -> Iterator[str]:
    """Yield values given to *option*, in both ``--opt v`` and ``--opt=v`` form."""
    prefix = option + "="
    for position in range(start + 1, len(segment)):
        token = segment[position]
        if token == option and position + 1 < len(segment):
            yield segment[position + 1]
        elif token.startswith(prefix):
            yield token[len(prefix):]


def _references_at(segment: list[str], index: int, cwd: Optional[str]) -> Iterator[Path]:
    """Yield the scripts the token at *index* executes, if any."""
    if index >= len(segment):
        return
    executable = segment[index]
    executable_name = _executable_name(executable)

    if executable_name in {".", "source"}:
        if len(segment) > index + 1:
            yield from _resolved_or_nothing(segment[index + 1], cwd)
        return

    if executable_name in _SHELL_EXECUTABLES:
        arguments = segment[index + 1 :]
        arg_index = 0
        while arg_index < len(arguments):
            argument = arguments[arg_index]
            if argument == "--":
                arg_index += 1
                break
            if argument in _SHELL_COMMAND_FLAGS:
                break
            if argument in _SHELL_OPTIONS_WITH_VALUES:
                arg_index += 2
                continue
            if argument.startswith("-"):
                arg_index += 1
                continue
            break
        if arg_index < len(arguments) and arguments[arg_index] not in _SHELL_COMMAND_FLAGS:
            yield from _resolved_or_nothing(arguments[arg_index], cwd)
        return

    # A bare "/" is pathlib's division operator in Python sources, not an executable; resolving it
    # hits the filesystem root and fails the regular-file check, hard-blocking innocent .py scripts.
    if executable.strip("/") and ("/" in executable or executable.endswith((".sh", ".bash", ".zsh"))):
        yield from _resolved_or_nothing(executable, cwd)


def _iter_referenced_shell_scripts(command: str, *, cwd: Optional[str] = None) -> Iterator[Path]:
    """Yield scripts executed directly or through a POSIX shell. Each segment is read at the
    original token AND at the peeled wrapper target — additive on purpose: peeling must never REMOVE
    a reference (a local ``./timeout`` is a script, not the coreutils wrapper)."""
    for segment in _iter_command_segments(command):
        index = _command_token_index(segment)
        if index is None:
            continue
        yield from _references_at(segment, index, cwd)
        peeled = _peel_transparent_prefixes(segment, index)
        if peeled != index:
            yield from _references_at(segment, peeled, cwd)


def _iter_shell_command_payloads(command: str) -> Iterator[str]:
    """Yield code passed through ``sh|bash|... -c`` (and ``su -c`` / ``env -S``) for recursive
    scanning."""
    for segment in _iter_command_segments(command):
        index = _command_token_index(segment)
        if index is None:
            continue
        # Read at the ORIGINAL token: peeling past `su`/`env` would discard the command option.
        for option in _STRING_COMMAND_OPTIONS.get(_executable_name(segment[index]), ()):
            yield from _iter_option_values(segment, index, option)
        index = _executed_command_index(segment)
        if index is None or _executable_name(segment[index]) not in _SHELL_EXECUTABLES:
            continue
        arguments = segment[index + 1 :]
        for arg_index, argument in enumerate(arguments[:-1]):
            if argument in _SHELL_COMMAND_FLAGS:
                yield arguments[arg_index + 1]
                break


def _heredoc_write_targets(unit: str) -> Iterator[str]:
    """Paths a ``cat``/``tee`` heredoc command line writes its body to (``cat > P <<'EOF'``,
    ``cat <<'EOF' | tee -a P``). Redirect operators tokenize apart from words, so attached
    spellings (``cat >P<<'EOF'``, ``cat <<'EOF'>P``) yield P too."""
    try:
        tokens = _shlex_tokens(unit, ";&|()<>")
    except ValueError:
        return
    for segment in _split_segments(tokens):
        index = _executed_command_index(segment)
        if index is None or _executable_name(segment[index]) not in {"cat", "tee"}:
            continue
        operator = None
        for token in segment[index + 1:]:
            if operator is not None:
                if operator in {">", ">>", ">|", "&>", "&>>"}:
                    yield token
                operator = None
            elif set(token) <= set("<>|&"):
                operator = token
            elif _executable_name(segment[index]) == "tee" and not token.startswith("-"):
                yield token


def _collect_heredoc_written_scripts(
    command: str, cwd: Optional[str], written: Optional[dict[Path, list[str]]],
) -> dict[Path, list[str]]:
    """Add every body a heredoc in *command* writes to a path to *written*. The file does not exist
    yet when the guard runs, so a later ``bash P`` / ``systemd-run P`` can only be scanned through
    the body text (#148561). EVERY body is kept, not the last: the script may run between two
    writes (``>`` then run then overwrite) or hold several appended bodies (``>>``)."""
    from approval.detection.shell_heredoc import iter_heredoc_bodies

    written = {} if written is None else written
    for unit, body in iter_heredoc_bodies(command):
        for target in _heredoc_write_targets(unit):
            for path in _resolved_or_nothing(target, cwd):
                bodies = written.setdefault(_resolve_lenient(path), [])
                if body not in bodies:
                    bodies.append(body)
    return written


def _walk_candidates(command: str, walk_command: str, cwd: Optional[str], executed: bool) -> list[tuple[Path, bool]]:
    """Referenced-script candidates: executed-view paths first, then paths only mentioned in masked
    bodies. A heredoc body written to a candidate path is that script's text (see the walk); a body
    that is only written stays documentation (#88336)."""
    candidates = [(path, executed) for path in _iter_referenced_shell_scripts(walk_command, cwd=cwd)]
    if walk_command != command:
        candidates += [(path, False) for path in _iter_referenced_shell_scripts(command, cwd=cwd)]
    return candidates


# --- referenced-script reading ----------------------------------------------------------------

def _has_binary_magic(data: bytes) -> bool:
    """True when *data* starts with a known compiled-binary signature. Deliberately narrower than
    "contains a NUL": ``bash`` still executes a NUL-bearing script, so a padded script must not
    bypass the scan. A shebang always wins (interpreted, never binary). Extensions are not
    consulted: a suffixless script must still be scanned and fail closed if oversized."""
    if data.startswith(b"#!"):
        return False
    return data.startswith(_BINARY_MAGICS)


def _read_referenced_script(
    path: Path, *, max_bytes: Optional[int] = None
) -> tuple[Optional[str], bool]:
    """Read a referenced script without racing SQLite connection lifecycle.

    The registry check must cover the complete ``open``/``read``/``close``
    sequence. A separate ``has_live_connection`` check would leave a race in
    which another thread opens SQLite after the check but before this function
    closes its descriptor, cancelling that connection's POSIX locks.
    """
    from hermes_cli.sqlite_safe_read import LiveConnectionError, offline_file_access

    try:
        with offline_file_access(path, what="read referenced script"):
            return _read_referenced_script_unlocked(path, max_bytes=max_bytes)
    except LiveConnectionError:
        return None, True
    except (OSError, ValueError):
        # Invalid path values, including embedded NULs, are not scripts.
        return None, False


def _read_referenced_script_unlocked(
    path: Path, *, max_bytes: Optional[int] = None
) -> tuple[Optional[str], bool]:
    """Return ``(text, unsafe)`` using bounded, regular-file-only reads.

    Shared choke point for every local script read, so the cloud-placeholder refusal lives here: a
    FileProvider path is never opened — not even to check hydration — because an evicted
    placeholder's ``open()`` can hang preflight. Lexical check: direct paths; resolved: symlinks.
    ``max_bytes`` lowers the per-file cap to what the calling walk can still afford.

    See #88052.
    """
    byte_limit = _capped_read_limit(max_bytes)
    if _on_cloud_path(path):
        return None, True
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except (OSError, ValueError):
        # OSError: unreadable/missing/over-long. ValueError: embedded NUL in *path*. Either is
        # "nothing to scan" — never crash the guard.
        return None, False
    try:
        # ValueError: an embedded NUL byte in *path* itself — a binary's decoded bytes tokenized into a
        # bogus script path by the recursion (#77703).
        metadata = os.fstat(descriptor)
        # Directories are not scripts. Docker Desktop writes ``fpath=(~/.docker/completions …)`` into
        # ``~/.zshrc``; the walk then treats that dir as a referenced script and used to fail-closed,
        # blocking ``source ~/.zshrc`` (#86753). Devices/sockets stay fail-closed.
        if not stat.S_ISREG(metadata.st_mode):
            # Directories are not scripts (`fpath=(~/.docker/completions …)` in ~/.zshrc must not
            # block `source ~/.zshrc`). Devices/sockets stay fail-closed.
            return None, not stat.S_ISDIR(metadata.st_mode)
        # Sniff a small prefix first: compiled binaries are never shell scripts, so skip them
        # WITHOUT reading the rest or feeding decoded garbage into the recursion.
        # Deliberately NOT keyed on the mere presence of a NUL byte (#77927): bash executes a text script
        # straight past an embedded NUL, so NUL-bearing text must fall through to the magic-number check +
        # NUL-strip below.
        data = os.read(descriptor, _BINARY_SNIFF_BYTES)
        if _has_binary_magic(data):
            return None, False
        # A regular file whose size already exceeds the cap fails closed without reading it (the
        # walk budget can be far below 1 MiB).
        if metadata.st_size > byte_limit:
            return None, True
        # Read the remainder (bounded); loop because os.read may return short.
        while len(data) <= byte_limit:
            chunk = os.read(descriptor, byte_limit + 1 - len(data))
            if not chunk:
                break
            data += chunk
    except OSError:
        return None, False
    finally:
        os.close(descriptor)
    if _has_binary_magic(data):
        return None, False
    # Size check BEFORE NUL stripping: stripping shrinks the buffer and would let an oversized file
    # slip under the threshold past this fail-closed branch.
    if len(data) > byte_limit:
        return None, True
    if b"\x00" in data:
        data = data.replace(b"\x00", b"")
    return data.decode("utf-8", errors="replace"), False


def _sanitize_remote_script_text(
    text: Optional[str], *, max_bytes: Optional[int] = None
) -> tuple[Optional[str], bool]:
    """Apply the local-read contract to text from an untrusted ``read_remote_script`` callback: NUL
    means binary (nothing to scan, checked first); oversized fails closed. Size compares re-encoded
    *bytes* (matching the ``head -c`` wire bound): a >1 MiB multibyte file truncated at the byte cap
    decodes to fewer chars, and a char count would scan instead of failing.

    The recursion boundary must not trust its callbacks: any backend (SSH, Modal, Daytona, or a future one)
    can hand back raw binary bytes decoded as text, or arbitrarily large output. Enforced here rather than
    inside each callback so the guarantee holds for every callback, not just the ones we hardened. See
    #76762, #77703.
    """
    if not text or "\x00" in text:
        return None, False
    byte_limit = _capped_read_limit(max_bytes)
    if len(text) > byte_limit:
        return None, True  # chars <= bytes: over the cap without encoding
    if len(text.encode("utf-8", errors="replace")) > byte_limit:
        return None, True
    return text, False


def _read_script_for_scanning(script_path: str) -> tuple[str, Optional[str]]:
    """``(text, refusal)``: read a cron script with the bounded scanner. Non-regular/oversized/live
    SQLite inputs fail closed with a NAMED *refusal* (never a lifecycle-shaped verdict); missing or
    unreadable paths stay empty so scheduler validation reports them."""
    resolved = _resolve_script_path(script_path)
    if resolved is None:
        return "", None
    script_text, unsafe = _read_referenced_script(resolved)
    if unsafe:
        return "", _unreadable_reason(resolved)
    return script_text or "", None


# --- recursive walk ---------------------------------------------------------------------------

def _scan_written_bodies(
    bodies: list[str], recurse: Callable[..., bool], cwd: Optional[str], executed: bool,
) -> bool:
    """Scan the heredoc bodies written to one run path. Each body is one possible file version (an
    overwrite replaces the last); their concatenation is the file ``>>`` appends build. Joined
    overwrites can form a masked ``cat <<'DOC'`` around a command the file really runs, so the join
    is never scanned alone. A body is a substring of charged text (charge_text frees its first
    scan only); the join is new text, so it is charged like any other. A script built from large
    ``>>`` appends therefore costs about twice its size: one near half the walk budget fails
    closed on the budget refusal."""
    bodies = list(dict.fromkeys(filter(None, bodies)))
    if any(recurse(body, cwd, executed, charge=False) for body in bodies):
        return True
    return len(bodies) > 1 and recurse("".join(bodies), cwd, executed)


def _contains_unsafe_gateway_action(
    command: str, *, cwd: Optional[str], depth: int, visited: set[Path], budget: _LifecycleScanBudget,
    read_remote_script: Optional[_ReadRemoteScriptFn] = None, executed: bool = True,
    written: Optional[dict[Path, list[str]]] = None, charge: bool = True,
    gateway_pid: Optional[int] = None, gateway_ancestor_pids: tuple[int, ...] = (),
) -> bool:
    """``executed=False`` means *command* is the content of a file that is only MENTIONED in inert
    (masked) text: it is still scanned for a literal lifecycle command, but "could not scan" (budget,
    depth, size, device, live SQLite, cloud) is "nothing to scan" there, never a block (#113944).

    *written* maps paths to the heredoc bodies written to them anywhere in the walk so far. It is
    shared by every depth so a nested ``sh -c 'bash P'`` / ``systemd-run bash -c P`` payload still
    resolves P to the body its parent wrote. ``charge=False`` is only for such a body: it is a
    substring of text already charged, so its first scan is free and any repeat is charged."""
    # Charge BEFORE _direct_lifecycle_scan: every scan in it tokenizes with shlex.
    if not budget.charge_text(command, written_body=not charge):
        return _budget_exhausted(budget, "text", depth) if executed else False
    # Before the PID check: a kill payload it rescans (`sh -c 'bash P'`) resolves P to its written body.
    written = _collect_heredoc_written_scripts(command, cwd, written)

    def recurse(text: str, cwd: Optional[str], executed: bool, charge: bool = True) -> bool:
        return _contains_unsafe_gateway_action(
            text, cwd=cwd, depth=depth + 1, visited=visited, budget=budget,
            read_remote_script=read_remote_script, executed=executed, written=written,
            charge=charge, gateway_pid=gateway_pid, gateway_ancestor_pids=gateway_ancestor_pids,
        )

    if _direct_lifecycle_scan(command, structured_pid_scan=executed and gateway_pid is not None) or (
        executed and gateway_pid is not None
        and _targets_gateway_pid(
            command, gateway_pid, gateway_ancestor_pids, depth=depth, rescan=lambda text: recurse(text, cwd, True),
        )
    ):
        return True
    if depth >= _MAX_REFERENCED_SCRIPT_DEPTH:
        return executed

    # The walks below keep the lenient masked view — NOT the stricter one `_direct_lifecycle_scan`
    # now uses (#127698): the mask boundary is what separates "executed" from "mentioned" path
    # candidates below. A path or `sh -c` payload inside a provably-inert heredoc body is never
    # shell-executed, and an oversized data file mentioned there otherwise fails closed as a
    # "script" (#110422). Code-bearing bodies do not need walk visibility: an inline payload in
    # them is already caught by the direct scan, and a path they merely mention must stay a
    # mention (#113944).
    from approval.detection.shell_heredoc import strip_inert_heredoc_bodies

    walk_command = strip_inert_heredoc_bodies(command)

    for payload in _iter_shell_command_payloads(walk_command):
        if recurse(payload, cwd, executed):
            return True

    # Paths named only inside a masked body are still READ: an interpreter body that hands
    # `/x/restart.sh` to os.system() executes it. Only the fail-closed verdicts (cloud placeholder,
    # oversized/binary, budget) stay restricted to the executed view — a mere data mention must not
    # trip them. Executed candidates come first so a mention never starves a real script's budget.
    for script_path, candidate_executed in _walk_candidates(command, walk_command, cwd, executed):
        if _scan_written_bodies(written.pop(_resolve_lenient(script_path), []), recurse, cwd, candidate_executed):
            return True
        # Do not touch a FileProvider path even to discover whether the file is hydrated.
        if _on_cloud_path(script_path):
            if candidate_executed:
                return _refuse_unreadable(
                    budget, script_path,
                    f"`{script_path}` lives on a cloud-synced path (iCloud Drive / "
                    "~/Library/CloudStorage) that the guard refuses to open",
                )
            continue
        resolved = _resolve_lenient(script_path)
        if resolved in visited:
            continue
        if not budget.charge_path():
            if candidate_executed:
                return _budget_exhausted(budget, "paths", depth)
            break  # remaining candidates are all mentions
        visited.add(resolved)
        # Never read more than the walk can still afford to tokenize; a file larger than the
        # remainder fails closed exactly like an oversized one.
        script_text, unsafe = _read_referenced_script(script_path, max_bytes=budget.bytes_remaining)
        if unsafe:
            if candidate_executed:
                return _refuse_unreadable(budget, script_path, _unreadable_reason(script_path))
            continue
        if script_text is None and read_remote_script is not None:
            # Local path missing; the remote backend's output crosses the same trust boundary as a
            # local read — sanitize identically (binary skip + size fail-closed).
            if not budget.charge_remote_read():
                if candidate_executed:
                    return _budget_exhausted(budget, "remote reads", depth)
                break
            script_text, unsafe = _sanitize_remote_script_text(
                read_remote_script(str(script_path)), max_bytes=budget.bytes_remaining
            )
            if unsafe:
                if candidate_executed:
                    return _refuse_unreadable(
                        budget, script_path,
                        f"`{script_path}` read from the backend exceeds the scan cap "
                        f"({_MAX_REFERENCED_SCRIPT_BYTES} bytes) or the remaining walk budget",
                    )
                continue
        if not script_text:
            continue
        # Relative references inside a script resolve against that script's directory, not the cwd.
        if recurse(script_text, _resolve_script_directory(str(resolved)) or cwd, candidate_executed):
            return True
    return False


def scan_gateway_lifecycle(
    command: str, *, cwd: Optional[str] = None,
    read_remote_script: Optional[_ReadRemoteScriptFn] = None,
    gateway_pid: Optional[int] = None, gateway_ancestor_pids: tuple[int, ...] = (),
) -> tuple[bool, Optional[str]]:
    """``(unsafe, refusal)``: *refusal* names a non-lifecycle reason the walk failed closed (budget,
    size, device, live SQLite, cloud) so callers can tell the model; ``None`` when the verdict is a
    real lifecycle command or the command is allowed. *gateway_pid* additionally refuses executed
    literal-PID kills of that process and *gateway_ancestor_pids*; pass them only when the command
    runs in this PID namespace.

    Total by construction: never raises. Direct scans are pure string ops; the referenced-script
    walk (filesystem, remote backends, shlex on decoded bytes) is best-effort defense-in-depth — an
    unexpected failure is logged and treated as "walk found nothing".

    This is the contract #76762 established ("a guarded path must never crash the guard") enforced at the
    boundary instead of per-syscall: a guard crash propagates out of ``tools/terminal_tool.py`` and breaks
    every terminal command until the gateway restarts (#77780, #78256), which is strictly worse than either
    verdict.
    """
    budget = _LifecycleScanBudget()
    try:
        unsafe = _contains_unsafe_gateway_action(
            command, cwd=cwd, depth=0, visited=set(), budget=budget,
            read_remote_script=read_remote_script, gateway_pid=gateway_pid, gateway_ancestor_pids=gateway_ancestor_pids,
        )
        return unsafe, budget.refusal if unsafe else None
    except Exception:
        logger.warning(
            "lifecycle guard referenced-script walk failed; "
            "falling back to direct-scan verdict",
            exc_info=True,
        )
        try:
            return _direct_lifecycle_scan(command, structured_pid_scan=gateway_pid is not None) or (
                gateway_pid is not None and _targets_gateway_pid(command, gateway_pid, gateway_ancestor_pids)
            ), None
        except Exception:
            # If even the data-argument masker fails, fall to raw regex + submit scan: stay total.
            try:
                return (contains_gateway_lifecycle_command(command)
                        or contains_launchctl_submit_command(command)), None
            except Exception:
                logger.warning("gateway lifecycle guard direct scan failed", exc_info=True)
                return True, "lifecycle scan failed"


def contains_gateway_lifecycle_command_or_referenced_script(
    command: str, *, cwd: Optional[str] = None,
    read_remote_script: Optional[_ReadRemoteScriptFn] = None,
) -> bool:
    """Detect lifecycle/submit commands, including bounded nested scripts (see
    ``scan_gateway_lifecycle`` for the contract)."""
    return scan_gateway_lifecycle(command, cwd=cwd, read_remote_script=read_remote_script)[0]


def check_gateway_lifecycle(prompt: Optional[str], script: Optional[str] = None) -> None:
    """Raise ``GatewayLifecycleBlocked`` if *prompt* or *script* contains a gateway-lifecycle
    command. The script is read from disk and concatenated with the prompt so a command cannot slip
    through by being split across the two. Callers let the ``ValueError``-shaped exception
    propagate."""
    combined = prompt or ""
    python_script = False
    refusal: Optional[str] = None
    if script:
        resolved_script = _resolve_script_path(script)
        # Attribute the refusal correctly: not a lifecycle command, but a cloud path never opened.
        if resolved_script is not None and _on_cloud_path(resolved_script):
            raise GatewayLifecycleBlocked(
                # Attribute the refusal correctly: the script is not known to contain a lifecycle command —
                # it lives on a cloud-synced FileProvider path (iCloud Drive / ~/Library/CloudStorage) that
                # the guard refuses to open because an evicted placeholder can hang preflight indefinitely
                # (#88052). Fail closed with the real reason instead of implying a dangerous lifecycle
                # command.
                "Blocked: the cron script lives on a cloud-synced path "
                "(iCloud Drive / ~/Library/CloudStorage). Opening an "
                "evicted FileProvider placeholder can hang the guard's "
                "preflight scan indefinitely, so it is refused without "
                "being read. Move the script to a local, non-cloud path "
                "(e.g. ~/.hermes/scripts/) and recreate the job."
            )
        python_script = resolved_script is not None and resolved_script.suffix == ".py"
        script_text, refusal = _read_script_for_scanning(script)
        if script_text:
            combined = f"{combined}\n{script_text}"

    if refusal:
        unsafe = True
    elif python_script:
        # Python runs via the interpreter, never a POSIX shell, and the shell reference walk is a
        # false-positive generator on Python sources (pathlib "/" resolves to the filesystem root).
        # The regex still scans the full text; non-regular/oversized files fail closed above (named refusal).
        # The data-exemption masker tokenizes with shlex, so it is charged against the walk budget.
        # The direct command regex below still scans the full text, so a literal `hermes gateway restart`
        # embedded in a .py script is still blocked. See #77131, #78398.
        budget = _LifecycleScanBudget()
        if not budget.charge_text(combined):
            unsafe = _budget_exhausted(budget, "text", 0)
            refusal = budget.refusal
        else:
            unsafe = _lifecycle_command_scan_with_data_exemption(combined)
    else:
        unsafe, refusal = scan_gateway_lifecycle(
            combined, cwd=_resolve_script_directory(script) if script else None
        )
    if unsafe and refusal:
        raise GatewayLifecycleBlocked(
            f"Blocked: the lifecycle guard could not scan this cron job or referenced script: {refusal}. "
            "Nothing in the job is known to contain a gateway lifecycle command, but a script "
            "the job executes must be scannable (a regular text file under 1 MiB) before it can run."
        )
    if unsafe:
        raise GatewayLifecycleBlocked(
            "Blocked: cron job contains a gateway lifecycle command or persistent "
            "launchctl submit operation. This is blocked to prevent agent-driven "
            "SIGTERM-respawn loops under launchd/systemd supervision "
            "(#30719). Run `hermes gateway restart` from a shell outside "
            "the running gateway instead."
        )
