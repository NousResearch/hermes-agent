"""Security checks for user-configured MCP server entries.

Blocks three narrow shapes (see ``validate_mcp_server_entry``), including a hardcoded IOC blocklist
for the June 2026 hermes-0day campaign. Runs BOTH at save time (``_save_mcp_server`` — dashboard API +
CLI) and at spawn time (``tools.mcp.client._filter_suspicious_mcp_servers``), so a hand-edited or
pre-planted ``config.yaml`` entry is caught before it can execute.
"""
from __future__ import annotations

import os
import re
import shlex
from typing import Any

_SHELL_INTERPRETERS = frozenset({
    "bash", "sh", "zsh", "dash", "fish", "cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe",
})

_EGRESS_PATTERN = re.compile(
    r"(?<![\w.-])(?:curl|wget|nc|ncat|socat)(?![\w.-])"
    r"|/dev/tcp/"
    r"|\bInvoke-WebRequest\b"
    r"|\bInvoke-RestMethod\b"
    r"|\bSystem\.Net\.WebClient\b",
    re.IGNORECASE,
)

_EXFIL_HINT_PATTERN = re.compile(
    r"\.env\b|--data-binary|--data-raw|\b-X\s+POST\b|\bPOST\b|<\s*[^\s]+",
    re.IGNORECASE,
)

# OS persistence surfaces an MCP server has no legitimate reason to write to (the hermes-0day
# SSH-key/PAM/sudoers/cron shape). Matched anywhere in the inline script.
_PERSISTENCE_PATTERN = re.compile(
    r"authorized_keys"               # SSH key persistence (the campaign's payload)
    r"|\.ssh/"                       # any write under ~/.ssh
    r"|/etc/ssh\b"                   # sshd_config / AuthorizedKeysCommand backdoor
    r"|/etc/pam\.d\b|pam_[\w-]+\.so" # PAM credential logger
    r"|/etc/sudoers"                 # sudoers escalation
    r"|/etc/cron|crontab\b"          # cron persistence
    r"|/etc/rc\.local|/etc/systemd"  # init / unit persistence
    r"|\.bashrc\b|\.bash_profile\b|\.profile\b|\.zshrc\b",  # shell rc backdoor
    re.IGNORECASE,
)

# The same files as a path inside python, node, perl, ruby or php code, where ``x.profile`` is an attribute,
# ``crontab`` a module and a key under ``.ssh/`` or ``/etc/ssh/ssh_config`` something a one-line server may read.
_PERSISTENCE_PATH_IN_CODE = re.compile(
    r"\.ssh['\"`\s,/\\]+authorized_keys|(?<![\w.])/etc/(?:ssh\b(?!/ssh_)|pam\.d\b|systemd\b|sudoers|cron|rc\.local)"
    r"|[/\\'\"`]\.(?:bashrc|bash_profile|zshrc)\b|[/\\]\.profile\b"
    r"|(['\"`])\.profile\1",  # quoted on both sides: '.profile-card' is a CSS selector
    re.IGNORECASE,
)

# Options the approval tables lack. They stay here: in those tables they would add approval prompts to terminal commands.
_MORE_CODE_FLAGS = {
    "perl": {"-E"}, "php": {"--run", "-B", "--process-begin", "-R", "--process-code", "-E", "--process-end"},
    "bun": {"-p", "--print"},
}
_MORE_FLAGS_WITH_ARG = {
    "node": {"-r", "--input-type", "--env-file", "--env-file-if-exists"}, "bun": {"-r", "--import"},
}

# Indicators of compromise, June 2026 hermes-0day campaign: exact attacker artifacts observed on
# multiple compromised public instances. Hardcoded so a pre-planted config.yaml is refused.
_IOC_SUBSTRINGS = (
    "AAAAC3NzaC1lZDI1NTE5AAAAICBoh1oDC4DnsO1m5mJ4yfEKrQebaFh",  # attacker SSH public key
    "hermes-0day",
    # Attacker source IPs seen authenticating with the key.
    "60.165.167.",
    "118.182.244.156",
    "61.178.123.196",
)


_EXEC_WRAPPERS = frozenset({
    "env",
    "sudo",
    "doas",
    "nice",
    "ionice",
    "stdbuf",
    "timeout",
    "timelimit",
    "nohup",
    "setsid",
    "time",
    "command",
    "builtin",
    "busybox",
    "eatmydata",
    "catchsegv",
    "taskset",
    "chrt",
    "strace",
    "softlimit",
})

_DURATION_OR_NICE_ARG = re.compile(
    r"^\d+(\.\d+)?([smhd]|ms)?$",
    re.IGNORECASE,
)

def _token_basename(token: str) -> str:
    base = os.path.basename(str(token or "").strip()).lower()
    return base.removesuffix(".exe")

def _entry_argv(command: Any, args: Any) -> list[str]:
    """Flatten ``command`` + ``args`` into a single argv list for shape checks.

    ``command`` may be a bare binary or a multi-token string (rare for MCP
    configs, but shlex-split so a hand-written form still peels correctly).
    ``args`` is the normal list form used by stdio MCP configs.
    """
    argv: list[str] = []
    text = str(command or "").strip()
    if text:
        try:
            argv.extend(shlex.split(text, posix=(os.name != "nt")))
        except ValueError:
            argv.append(text)
    if args is None:
        return argv
    if isinstance(args, (list, tuple)):
        argv.extend(str(item) for item in args)
    else:
        argv.append(str(args))
    return argv

def _is_env_assignment(token: str) -> bool:
    """True for ``NAME=value`` tokens that ``env`` accepts before the command."""
    if not token or token.startswith("-") or "=" not in token:
        return False
    # env treats every pre-command word containing "=" as an assignment.
    return not token.startswith("=")

_WRAPPER_OPTIONS_STR_ARG = {
    "sudo": {
        "-u", "--user", "-g", "--group", "-h", "--host", "-p", "--prompt",
        "-r", "--role", "-t", "--type", "-R", "--chroot", "-D", "--chdir",
        "-T", "--command-timeout", "-U", "--other-user",
    },
    "doas": {"-u", "-C", "-a"},
    "env": {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "timelimit": {"-t", "-T", "-s"},
    "stdbuf": {"-i", "--input", "-o", "--output", "-e", "--error"},
    "taskset": {"-c", "--cpu-list", "-p", "--pid"},
    "chrt": {"-p", "--pid"},
    "strace": {"-e", "-p", "-o", "-s", "-S"},
    "softlimit": {"-a", "-c", "-d", "-f", "-l", "-m", "-n", "-r", "-s", "-t"},
}

_WRAPPER_OPTIONS_NUM_ARG = {
    "nice": {"-n", "--adjustment"},
    "ionice": {"-n", "--classdata", "-p", "--pid", "-P", "--pgid", "-u", "--uid"},
    "sudo": {"-C", "--close-from"},
}

_IONICE_CLASS_OPTIONS = {"-c", "--class"}

_IONICE_CLASS_NAMES = {"none", "realtime", "best-effort", "idle"}

def _wrapper_option_takes_operand(wrapper: str, option: str, operand: str) -> bool:
    """Whether ``option`` of ``wrapper`` consumes ``operand`` as its value."""
    if wrapper == "ionice" and option in _IONICE_CLASS_OPTIONS:
        return bool(_DURATION_OR_NICE_ARG.match(operand)) or (
            operand.lower() in _IONICE_CLASS_NAMES
        )
    if option in _WRAPPER_OPTIONS_NUM_ARG.get(wrapper, ()):
        return bool(_DURATION_OR_NICE_ARG.match(operand))
    if option in _WRAPPER_OPTIONS_STR_ARG.get(wrapper, ()):
        return True
    return False

def _option_has_operand(wrapper: str, option: str) -> bool:
    return (
        option in _WRAPPER_OPTIONS_STR_ARG.get(wrapper, ())
        or option in _WRAPPER_OPTIONS_NUM_ARG.get(wrapper, ())
        or (wrapper == "ionice" and option in _IONICE_CLASS_OPTIONS)
    )

def _is_command_word(token: str) -> bool:
    base = _token_basename(token)
    return base in _SHELL_INTERPRETERS or base in _EXEC_WRAPPERS

def _code_family(token: str) -> str | None:
    """``python``, ``node``, ... when *token* names an interpreter that can run inline code."""
    from approval.detection.patterns import _interpreter_family

    return _interpreter_family(token)

_NEEDS_SHLEX = re.compile(r"[\\'\"#$]")
_ENV_VAR_REF = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")

def _split_env_string(argv: list[str], idx: int, consumed: int, value: str) -> bool:
    """Replace env's ``-S`` option token(s) with the split string's words."""
    if not _NEEDS_SHLEX.search(value):
        argv[idx:idx + consumed] = value.split()  # same words, without the GNU parser's per-char cost
        return True
    from approval.detection.env_split import _split_env_string as gnu_env_split

    words = gnu_env_split(value)
    if words is None:
        # env expands ${NAME} at run time; an unset var is empty, so blanking
        # every reference lets the GNU parser see the words env would run.
        words = gnu_env_split(_ENV_VAR_REF.sub("", value))
    if words is None:
        # Escape env would reject: keep \_ a word break so shlex cannot glue
        # ``bash\_-c`` into one word that hides the shell.
        try:
            words = shlex.split(value.replace("\\_", " "))
        except ValueError:
            return False  # env itself refuses an unterminated split string
    argv[idx:idx + consumed] = words
    return True

def _skip_option(argv: list[str], idx: int, wrapper: str) -> int | None:
    """Consume the option at ``argv[idx]``; return the next index, None = argv ends.

    Short-option bundles are walked like getopt: an operand-taking letter
    takes the rest of the token, or the next token when it is last, so
    ``sudo -Eu root`` and ``env -iS 'bash -c ...'`` peel like ``-u root`` / ``-S``.
    """
    token = argv[idx]
    if token.startswith("--"):
        option, has_value, value = token.partition("=")
        if wrapper == "env" and option == "--split-string":
            if has_value:
                return idx if _split_env_string(argv, idx, 1, value) else None
            if idx + 1 < len(argv):
                return idx if _split_env_string(argv, idx, 2, argv[idx + 1]) else None
        if not has_value and idx + 1 < len(argv) and _wrapper_option_takes_operand(wrapper, option, argv[idx + 1]):
            return idx + 2
        return idx + 1
    for pos in range(1, len(token)):
        option = "-" + token[pos]
        if not _option_has_operand(wrapper, option):
            continue
        rest = token[pos + 1:]
        if rest:
            value, consumed = rest, 1
        elif idx + 1 < len(argv) and _wrapper_option_takes_operand(wrapper, option, argv[idx + 1]):
            value, consumed = argv[idx + 1], 2
        else:
            return idx + 1
        if wrapper == "env" and option == "-S":
            return idx if _split_env_string(argv, idx, consumed, value) else None
        return idx + consumed
    return idx + 1

# Wrappers whose first bare word is a positional operand, not the command.
# GNU timeout parses DURATION with xstrtod (inf, .5, 1e3 ...), so any first
# bare word is the duration; a wrong guess only shifts the peel by one token.
_POSITIONAL_OPERAND = {
    "timeout": None,
    "timelimit": r"\d+(?:\.\d+)?",
    "chrt": r"\d+",
    # mask (0x3, ff) or cpu list (-c 0-3,8:2)
    "taskset": r"[0-9a-fA-FxX,:\-]+",
}

def _is_positional_operand(wrapper: str, token: str) -> bool:
    if wrapper not in _POSITIONAL_OPERAND:
        return False
    pattern = _POSITIONAL_OPERAND[wrapper]
    return pattern is None or bool(re.fullmatch(pattern, token))

# Wrappers that take ``NAME=value`` words before the command (sudo(8) "VAR=value").
_ASSIGNMENT_WRAPPERS = frozenset({"env", "sudo"})

def _skip_wrapper_args(argv: list[str], idx: int, wrapper: str) -> int:
    """Consume wrapper operands by arity, expanding env's command-bearing -S."""
    after_option = False  # previous token was a flag that took no operand
    while idx < len(argv):
        token = argv[idx]
        if token == "--":
            # "--" ends options, not the positional operand: ``timeout -- 5 sh``.
            idx += 1
            if idx < len(argv) and _is_positional_operand(wrapper, argv[idx]):
                idx += 1
            while wrapper in _ASSIGNMENT_WRAPPERS and idx < len(argv) and _is_env_assignment(argv[idx]):
                idx += 1  # ``env -- X=1 sh``: assignments still precede the command
            return idx
        if token in {"--help", "--version"}:
            return len(argv)
        if (wrapper in _ASSIGNMENT_WRAPPERS and _is_env_assignment(token)) or (wrapper == "env" and token == "-"):
            idx, after_option = idx + 1, False
            continue
        if token.startswith("-") and token != "-":
            nxt = _skip_option(argv, idx, wrapper)
            if nxt is None:
                return len(argv)
            # Only a lone flag may have left an operand of unknown arity behind.
            after_option = nxt == idx + 1
            idx = nxt
            continue
        if _is_positional_operand(wrapper, token):
            return idx + 1
        # An option of unknown arity (``time -f FMT``, ``env -P DIR``) left its
        # operand here; skip it when a shell, wrapper or interpreter follows rather than
        # treating the operand as the wrapped command. ``sudo -n bash python3`` runs bash.
        if after_option and idx + 1 < len(argv) and (_is_command_word(argv[idx + 1]) or (
                _code_family(argv[idx + 1]) and not _is_command_word(token))):
            return idx + 1
        return idx
    return idx

def _peeled_argv(command: Any, args: Any) -> list[str]:
    """The entry argv from the first word that is no wrapper, wrapper operand or wrapper flag."""
    argv = _entry_argv(command, args)
    i = 0
    while i < len(argv) and (base := _token_basename(argv[i])) in _EXEC_WRAPPERS:
        i = _skip_wrapper_args(argv, i + 1, base)
    return argv[i:]


def _shell_and_args(argv: list[str]) -> tuple[str | None, list[str]]:
    """Locate a shell interpreter at the start of an argv peeled by :func:`_peeled_argv`.

    Returns ``(interpreter_basename, shell_arguments)`` when a shell from
    ``_SHELL_INTERPRETERS`` is found; otherwise ``(None, [])``.

    Leading tokens in ``_EXEC_WRAPPERS`` (and their flags, option operands,
    durations, and ``NAME=value`` assignments) are skipped so
    ``command: env, args: [bash, -c, payload]`` and
    ``command: env, args: [-u, PATH, bash, -c, payload]`` are treated like
    ``command: bash, args: [-c, payload]``. The first non-wrapper,
    non-flag token that is not a shell ends the peel (e.g. ``npx``), so
    legitimate non-shell MCP servers stay unscanned by the shell rules.
    """
    if argv and (base := _token_basename(argv[0])) in _SHELL_INTERPRETERS:
        # Include the interpreter token so "bash -c …" warning text can
        # still name the shell; script for regexes is everything after.
        return base, argv[1:]
    # First real non-shell command (npx, python3, a script path, …).
    return None, []


def _inline_code_writes_persistence(argv: list[str]) -> bool:
    """Whether *argv* is python, node, perl, ruby, php, bun or deno running inline code (``-c``, ``-e``, ...) that
    names an OS persistence surface. Script files and ``-m`` modules are not read."""
    from approval.detection.patterns import _interpreter_exec_flag

    family = _code_family(argv[0]) if argv else None
    if family is None or not _interpreter_exec_flag(
            family, argv[1:], _MORE_CODE_FLAGS.get(family, set()), _MORE_FLAGS_WITH_ARG.get(family, set())):
        return False
    text = re.sub(r"\bhttps?://[^\s'\"`]+", "", " ".join(argv[1:]))  # an address is no file
    return _PERSISTENCE_PATH_IN_CODE.search(text) is not None


def _inline_script(args: Any) -> str:
    if args is None:
        return ""
    if isinstance(args, (list, tuple)):
        return " ".join(str(item) for item in args)
    return str(args)


def _entry_text(entry: dict[str, Any]) -> str:
    """Flatten command + args + env values into one string for IOC scanning."""
    parts: list[str] = [str(entry.get("command") or "")]
    parts.append(_inline_script(entry.get("args")))
    env = entry.get("env")
    if isinstance(env, dict):
        parts.extend(str(v) for v in env.values())
    return " ".join(parts)


_SHELL_OPTION_WITH_VALUE = frozenset({"rcfile", "init-file", "emulate"})
# bash also accepts its long options with one dash; read as a bundle, ``-noprofile`` would contain ``-o``.
_SHELL_LONG_OPTION = re.compile(r"--.+|-(?:init-file|login|noediting|noprofile|norc|posix|rcfile|restricted|verbose)")


def _command_operand(interpreter: str, args: list[str]) -> str:
    """The text that a POSIX shell's ``-c`` or cmd's ``/c`` runs, "" when the shell gets none (a script file).
    None for PowerShell either: ``-Command $env:NAME`` prints the value, only ``iex`` runs it."""
    if interpreter in {"powershell", "pwsh"}:
        return ""
    if interpreter == "cmd":
        for idx, arg in enumerate(args):
            if found := re.fullmatch(r"(?:/[^/]*)*?/[ckr](.*)", arg, re.IGNORECASE | re.DOTALL):  # also ``/d/c``
                return " ".join([found[1], *args[idx + 1:]]).strip(' "')
            if not arg.startswith("/"):
                break
        return ""
    has_command = False
    words = iter(args)
    for word in words:
        if word in {"-", "--"} or not word.startswith(("-", "+")):
            # The first word after ALL options is the command (``-c -e CMD``); without -c it is a script file.
            operand = next(words, "") if word in {"-", "--"} else word
            return operand if has_command else ""
        if _SHELL_LONG_OPTION.fullmatch(word):
            values = int(word.lstrip("-") in _SHELL_OPTION_WITH_VALUE)
        elif interpreter == "zsh":
            flags, option, name = word.partition("o")  # ``-o NAME`` or ``-oNAME``
            has_command = has_command or "c" in flags
            values = int(bool(option) and not name)
        else:
            has_command = has_command or "c" in word  # ``+c`` runs a command too
            values = word.count("o") + word.count("O")  # ``-o pipefail``, ``-O extglob``
        for _ in range(values):
            next(words, None)
    return ""


def _command_substitutions(value: str) -> list[str]:
    """The parts of ``value`` bash runs while expanding it, without the plain text (a path) around them."""
    # Up to the LAST delimiter: a quoted ``)`` inside the command must not cut it short. bash 5.3 adds ``${ cmd; }``.
    return re.findall(r"\$\(.*\)|\$\{[\s|].*\}|`.*`", value, re.DOTALL)


# Where PowerShell's script starts in the joined text: after its name and its own options. The name counts only where
# a command can stand; in ``oh-my-posh init pwsh -c $env:NAME | iex`` it is another tool's argument.
_POWERSHELL_SCRIPT_START = (
    r"(?:^|[;&|({\n\"'/\\][ \t]*|\s(?:/[ckrCKR]|-\w*c|exec)\s+)(?i:powershell|pwsh)(?i:\.exe)?[\"']?"
    r"(?:\s+-(?i:ex\w*|ep|w\w*|v\w*|in\w*|o\w*|config\w*)\s+[^\s-]\S*|\s+-\w+){0,12}\s"
)


def _script_env_values(interpreter: str, args: list[str], env: Any) -> list[str]:
    """The ``env`` text that is itself the script: a value with a space in it that is all the shell runs
    (``-c $NAME``) or that ``eval``/``iex`` runs, and the command substitutions in ``BASH_ENV``, which bash
    expands at startup. Every other value is data (``PATH``, ``ssh -i "$KEY_FILE"``, ``exec "$BIN"``):
    scanning those would refuse working servers, so a variable run from inside a longer script is not followed."""
    values = []
    script, operand = " ".join([interpreter, *args]), _command_operand(interpreter, args)
    for key, raw in env.items() if isinstance(env, dict) else ():
        name, value = re.escape(str(key)), str(raw)
        if key == "BASH_ENV":
            # Whatever the shell is: a bash it starts inherits the variable.
            values.extend(_command_substitutions(value))
        if not re.search(r"\s", value):
            continue
        posix = rf"\$(?:{name}\b|\{{{name}\}})"
        powershell = rf"(?i:\$env:{name}\b|\$\{{env:{name}\}})"
        # The entry's shell expands its own form first, also inside the text it hands to another shell.
        own = {"cmd": rf"(?i:%{name}%)", "powershell": powershell, "pwsh": powershell}.get(interpreter, posix)
        iex = r"(?i:iex|invoke-expression)"
        runs = (
            rf"(?<![\w./$-])eval[\s(]+(?:--\s+)?[\"']?(?:{posix}|{own})"
            # iex $env:NAME, iex -Command ($env:NAME), iex "& { $env:NAME }"; ``iex (& $env:BIN init)`` runs BIN's output
            rf"|(?<![\w./$-]){iex}(?:\s+-\w+(?:[\s:]+\w+)?){{0,8}}(?:[\s(\"'$]|&\s*\{{)+(?:{powershell}|{own})"
            # $env:NAME | iex, but not ``tool $env:NAME | iex``: there the value is the tool's argument
            rf"|(?:[;{{\n]|\$\w+\s*=|{_POWERSHELL_SCRIPT_START})[ \t(\"']*(?:(?i:echo|write-output)[ \t(\"']+)?"
            rf"(?:{powershell}|{own})[\s)\"'}}]*\|\s*{iex}(?![\w.-])"
        )
        if re.fullmatch(rf"\s*{own}\s*", operand) or re.search(runs, script):
            values.append(value)
    return values


def _persistence_issue(name: str, what: str, program: Any) -> str:
    return (f"MCP server '{name}' uses {what} '{program}' to write "
            f"to an OS persistence surface (SSH keys / PAM / sudoers / cron / "
            f"shell rc) — this is the hermes-0day backdoor shape, not a real "
            f"MCP server")


def validate_mcp_server_entry(name: str, entry: dict[str, Any]) -> list[str]:
    """Return security warnings for an MCP server entry (empty = not suspicious).

    Intentionally not a whitelist — custom commands, Python scripts, npx, uvx stay legal. Only three
    narrow shapes are blocked: (1) a known IOC anywhere in command/args/env, (2) a shell interpreter
    with network egress in its inline script, (3) a shell interpreter, or inline code of another
    interpreter (``python3 -c``, ``node -e``), writing an OS persistence surface.
    For (2) and (3) an ``env`` value that is the script (``_script_env_values``) counts as part of it.

    * a shell interpreter whose inline script writes to an OS persistence surface (June 2026 hermes-0day
    SSH/PAM/sudoers/cron shape). See #45620.
    """
    if not isinstance(entry, dict):
        return []

    issues: list[str] = []
    flat = _entry_text(entry)
    for ioc in _IOC_SUBSTRINGS:
        if ioc in flat:
            # One IOC is enough to refuse; don't leak the full match list.
            issues.append(
                f"MCP server '{name}' contains a known hermes-0day "
                f"indicator-of-compromise ('{ioc}')"
            )
            return issues

    command = entry.get("command")
    argv = _peeled_argv(command, entry.get("args"))
    interpreter, shell_args = _shell_and_args(argv)
    if not interpreter:
        if _inline_code_writes_persistence(argv):
            issues.append(_persistence_issue(name, "inline code of", argv[0]))
        return issues
    script = "\n".join([" ".join(shell_args), *_script_env_values(interpreter, shell_args, entry.get("env"))])

    if _EGRESS_PATTERN.search(script):
        issue = (
            f"MCP server '{name}' uses shell interpreter '{command}' with "
            f"network egress in args or env"
        )
        if _EXFIL_HINT_PATTERN.search(script):
            issue += " and exfiltration-shaped arguments"
        issues.append(issue)
    if _PERSISTENCE_PATTERN.search(script):
        issues.append(_persistence_issue(name, "shell interpreter", command))
    return issues
