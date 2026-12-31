"""`hermes config set|unset` invocation patterns (approval, security and hook keys) for :mod:`approval.detection.patterns`."""

import re
import shlex

# Top-level `hermes` flags that consume a SEPARATE word (`--profile work`): the value-taking subset
# of `hermes_cli._parser.top_level_value_flag_sets`, so `hermes --profile work config set ...` does
# not read "work" as the subcommand. Any other flag is a bare token (`--json`, `--flag=value`).
_HERMES_TOP_LEVEL_VALUE_FLAGS = (
    r'(?:--profile|-p|--config|--model|-m|--provider|--reasoning|--toolsets|-t'
    r'|--resume|-r|--skills|-s|--oneshot|-z|--usage-file|--in|--cpu-profile)'
)

# `-p`/`--profile` is stripped from ANYWHERE before `--` (`_parser.scan_profile_flag`), so it can sit
# between `config` and `set` or before the key too. A `VAR=value` word may be quoted (`NOTE='a b'`).
_HERMES_PROFILE_OPTION = r'(?:(?:-p|--profile)[ \t]+[^\s]++|--profile=[^\s]++)'
_SHELL_WORD = r'''(?:[^\s'"]++|'[^']*+'|"[^"]*+")*+'''

# `hermes config set|unset <key>` — the invocations that rewrite the agent's own approval
# policy. Anchored to the INVOCATION (program word, `config set|unset`, policy key), so a read of
# the text (`grep -r 'hermes config set' docs`) stays ungated. Option runs are ATOMIC/possessive:
# nested `(?:\s+...)*` backtracked exponentially on long flag runs (0.34s at 30 flags).
_HERMES_CONFIG_SET = (
    # The program: the `hermes` binary (or the macOS `ai.hermes`), or the module form
    # `python -m hermes_cli.main` that the updater and the cron lifecycle guard invoke.
    # Optional leading `VAR=value` assignments (`HERMES_HOME=... hermes config set ...`).
    r'(?>(?:\w++=' + _SHELL_WORD + r'[ \t]+)*)'
    r'(?:(?:(?:[a-z]:)?[^\s:]*?/)?(?:ai\.)?hermes(?:\.exe)?\b'
    r'|(?:(?:[a-z]:)?[^\s:]*?/)?python[0-9.]*(?:\.exe)?\b[ \t]+(?:-[^\s]+[ \t]+)*?-m[ \t]*hermes_cli\.main\b)'
    r'(?>(?:[ \t]+(?:' + _HERMES_TOP_LEVEL_VALUE_FLAGS + r'[ \t]+[^\s]++'
    r'|--?[\w-]++(?:=[^\s]++)?))*)'  # global options before the subcommand
    r'[ \t]+config(?>(?:[ \t]+' + _HERMES_PROFILE_OPTION + r')*)'  # `-p` also parses after a subcommand
    r'[ \t]+(?:set|unset)\b[ \t]*'  # the `config set` / `config unset` subcommand
    r'(?>(?:(?:' + _HERMES_PROFILE_OPTION + r'|--?[\w-]++)[ \t]+)*)'  # `--force`, `-p work`
    r'["\']?'  # the key, maybe quoted
)
_HERMES_CONFIG_SET_APPROVAL_POLICY = _HERMES_CONFIG_SET + r'(?:approvals(?:\.[\w.-]++)*|command_allowlist)\b'
# `security.*` switches the other guards off, `hooks` names commands Hermes runs by itself and
# `hooks_auto_accept` skips their consent prompt. A rule (and saved-approval key) of its own: an
# "always" given for the approval settings must not cover these.
_HERMES_CONFIG_SET_GUARD_KEYS = _HERMES_CONFIG_SET + r'(?:security|hooks|hooks_auto_accept)(?![\w-])'

_GUARD_SETTING_RE = re.compile(
    f"{_HERMES_CONFIG_SET_APPROVAL_POLICY}|{_HERMES_CONFIG_SET_GUARD_KEYS}", re.IGNORECASE)
# The rule's own path prefix takes any characters (`-u/hermes`, `#/hermes`); here the first word must be the program.
_PROGRAM_RE = re.compile(
    r"(?:[\w./~][\w./~-]*/|/)?(?:(?:ai\.)?hermes(?:\.exe)?|python[0-9.]*(?:\.exe)? -m hermes_cli\.main) ", re.ASCII)
# `&>` only at the end: dash reads it as `&`, so a word after it would start a second command.
_NULL_REDIRECT_RE = re.compile(
    r"""(?<=[ \t])(?:(?:(?:[12]?>>?|<)[ \t]*/dev/null|2>&1)(?=[ \t'"]|$)|&>[ \t]*/dev/null(?=[ \t'"]*$))""")
_HARMLESS_ASSIGNMENTS_RE = re.compile(r"\A(?:(?:HERMES_HOME|HERMES_PROFILE|LC_ALL|LANG)=[^\s'\"]*[ \t]+)+")
_WRAPPER_RE = re.compile(r"(?:/(?:usr/(?:local/)?)?bin/)?(sudo|nohup|env|timeout|(?:ba|da|z|k)?sh|pwsh|powershell)(?:\.exe)?")
# The leading options each wrapper may carry; an option that adds input to run (`-s`, `-o stdin`) is not here.
_WRAPPER_OPTIONS = {
    "sudo": r"-[SAnEHksi]|--(?:stdin|askpass|non-interactive|preserve-env|set-home|login)|-[ug] [\w-]+",
    "timeout": r"[\d.]+[smhd]?",
    "powershell": r"(?i:-(?:noprofile|nop|noninteractive|nologo)|-(?:executionpolicy|ep) [a-z]+)",
    "sh": r"-[acefiluvx]+|-[acefiluvx]*o (?:errexit|nounset|pipefail|xtrace)|--(?:login|norc|noprofile)",
}


def _join(words: list[str]) -> str:
    """*words* as text that splits back into them; plain words stay unquoted (`~/bin/hermes`)."""
    return " ".join(shlex.quote(word) if not word or re.search(r"[\s'\"]", word) else word for word in words)


def _wrapped_command(tokens: list[str]) -> str | None:
    """The one command a known wrapper in *tokens* runs, or None for anything not recognised."""
    name = _WRAPPER_RE.fullmatch(tokens[0]) if tokens else None
    if name is None:
        return None
    kind = {"pwsh": "powershell"}.get(name[1], "sh" if name[1].endswith("sh") else name[1])
    option_re, options, rest = _WRAPPER_OPTIONS.get(kind, r"(?!)"), [], tokens[1:]
    while size := next((n for n in (1, 2) if re.fullmatch(option_re, " ".join(rest[:n]))), 0):
        options.append(rest[0])
        rest = rest[size:]
        if kind == "timeout":  # one duration, then the command
            break
    if kind == "sh":
        runs_text = any("c" in option for option in options if not option.startswith("--"))
        return rest[0] if runs_text and len(rest) == 1 else None
    if kind == "powershell":
        payload = " ".join(rest[1:]) if rest and rest[0].lower() in ("-c", "-command") else ""
        # Plain words only: PowerShell ends a word at a closing quote (`"./x"/hermes` runs ./x), shlex does not.
        if not re.fullmatch(r"[\w./~:=\s-]*", payload, re.ASCII):
            return None
    else:
        payload = _join(rest)
    # Only env and sudo read `NAME=value` as an assignment; the others would run a file of that name.
    return payload if kind in ("env", "sudo") or "=" not in "".join(payload.split()[:1]) else None


def is_lone_guard_setting_change(command: str) -> bool:
    """Whether *command* runs one ``hermes config set|unset`` of a guard's settings and nothing else,
    directly or through wrappers (``bash -lc '...'``, a sudo flag). Fails closed: any character that
    could start a second command, even in a quoted value, and any unknown wrapper or option is a no."""
    text = _NULL_REDIRECT_RE.sub("", command.strip(" \t\n"))
    if any(char in "`$;&|<>(){}\\" or not (char.isprintable() or char == "\t") for char in text):
        return False
    for _ in range(4):  # nested wrappers
        try:
            tokens = shlex.split(_HARMLESS_ASSIGNMENTS_RE.sub("", text))
            words = _join(tokens)
        except ValueError:
            return False
        if _PROGRAM_RE.match(words) and _GUARD_SETTING_RE.match(words):
            return True
        text = _wrapped_command(tokens) or ""
    return False
