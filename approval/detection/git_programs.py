"""The commands git itself starts because the command line told it to.

`git -c core.pager='CMD' log`, `GIT_SSH_COMMAND='CMD' git fetch` and `git -c alias.x='!CMD' x` all run CMD,
so the rules judge CMD as if it had been typed. The keys and variables are the ones git's documentation
(git-config, git, gitattributes, git-archive, git-send-email) gives a command or a program for a value.

Settings already stored in a config file are not read, and neither are commands a git subcommand takes as its
own argument (`rebase --exec`, `bisect run`).
"""

import re
import shlex
from collections.abc import Iterable, Iterator
from itertools import product

from approval.detection.ansi_c import expand_ansi_c_quotes
from approval.detection.git_options import GIT_GLOBAL_OPTIONS_WITH_VALUE
from approval.detection.parser_budget import charge

# Values git hands to the shell. A key is lowercased before the match; `.+` is the user's own name in it.
_COMMAND_KEY_RE = re.compile(
    r"core\.(?:sshcommand|pager|editor|fsmonitor|alternaterefscommand)|sequence\.editor|pager\..+"
    r"|diff\.external|diff\..+\.(?:command|textconv)|merge\..+\.driver|filter\..+\.(?:clean|smudge|process)"
    r"|(?:difftool|mergetool|guitool|browser|man)\..+\.cmd|interactive\.difffilter"
    r"|remote\..+\.(?:uploadpack|receivepack)|uploadpack\.packobjectshook|gc\.recentobjectshook|hook\..+\.command"
    r"|gpg\.ssh\.defaultkeycommand|tar\..+\.command|trailer\..+\.(?:command|cmd)|sendemail\.(?:.+\.)?\w+cmd"
    r"|imap\.tunnel|instaweb\.httpd", re.DOTALL)
# Values that name one program, started without a shell.
_PROGRAM_KEY_RE = re.compile(
    r"core\.(?:askpass|gitproxy)|gpg\.(?:.+\.)?program|(?:difftool|mergetool|browser|man)\..+\.path"
    r"|sendemail\.(?:.+\.)?smtpserver", re.DOTALL)
# Values that are a command only when they start with `!` (or, for a credential helper, name a path).
_BANG_KEY_RE = re.compile(r"credential\.(?:.+\.)?helper|submodule\..+\.update", re.DOTALL)

_COMMAND_VARIABLES = frozenset({
    "GIT_SSH_COMMAND", "GIT_PAGER", "GIT_EDITOR", "GIT_SEQUENCE_EDITOR", "GIT_EXTERNAL_DIFF"})
_PROGRAM_VARIABLES = frozenset({"GIT_SSH", "GIT_ASKPASS", "GIT_PROXY_COMMAND"})
# Git falls back to these, but so do other programs: read only next to a git command.
_SHARED_COMMAND_VARIABLES = frozenset({"PAGER", "VISUAL", "EDITOR"})
_SHARED_PROGRAM_VARIABLES = frozenset({"SSH_ASKPASS"})

_ASSIGNMENT_RE = re.compile(r"([A-Za-z_]\w*)=(.*)", re.DOTALL)
# `GIT_PAGER=cat` turns the pager off, `pager.log=false` is a switch, `GIT_EDITOR=:` opens nothing.
_INERT_VALUES = frozenset({"cat", "true", "false", ":"})
_DECLARING_BUILTINS = frozenset({"export", "declare", "typeset", "local", "readonly"})
# An argument that can stand unquoted, `$HOME` and globs included: the shell that runs an alias saw them expanded.
_PLAIN_ARGUMENT_RE = re.compile(r"[\w./:=@%+,${}~*?\[\]-]+")
_QUOTE_CHARS = str.maketrans("", "", "'\"\\")
# Cheap test before the shell readers run: no setting reaches git without one of these.
_NAMES_A_SETTING_RE = re.compile(r"(?<!\S)-c(?:\s|\S+=)|--config|(?:GIT_\w+|PAGER|VISUAL|EDITOR|SSH_ASKPASS)=")
# Budget units per payload character: each payload gets a full pass of every rule, which the scanners do not charge.
_UNITS_PER_CHAR, _UNITS_PER_PAYLOAD = 10, 500


def with_git_programs(command: str) -> Iterator[str]:
    """*command*, then every command git would start for it, those inside one another included."""
    pending, seen = [command], {command}
    for source in pending:
        yield source
        for payload in git_program_payloads(source):
            if payload not in seen:
                charge(_UNITS_PER_PAYLOAD + _UNITS_PER_CHAR * len(payload))
                seen.add(payload)
                pending.append(payload)


def git_program_payloads(command: str) -> Iterator[str]:
    """The commands git would start for *command*, as shell text."""
    plain = expand_ansi_c_quotes(command).replace("\\\n", "").translate(_QUOTE_CHARS)
    if "git" in plain.lower() and _NAMES_A_SETTING_RE.search(plain):
        yield from (payload for payload in _payloads(command) if payload not in _INERT_VALUES)


def _payloads(command: str) -> Iterator[str]:
    from approval.detection.shell_commands import read_shell

    # A shell started by this command inherits what it exports, so every setting counts for every git command in
    # it, and each value a variable takes is judged: which one git sees is not worked out.
    shells = list(read_shell(command))
    variables = _variables(text for text, _ in shells)
    git_commands = [launched.argv for _, commands in shells for launched in commands if launched.name == "git"]
    for name, values in variables.items():
        if name in _COMMAND_VARIABLES or git_commands and name in _SHARED_COMMAND_VARIABLES:
            yield from filter(None, values)
        elif name in _PROGRAM_VARIABLES or git_commands and name in _SHARED_PROGRAM_VARIABLES:
            yield from map(shlex.quote, filter(None, values))
    config = _environment_config(variables)
    yield from _configured_programs(config)
    inherited: dict[str, list[str]] = {}
    for key, value in config:
        if key.startswith("alias."):
            inherited.setdefault(key, []).append(value)
    for argv in git_commands:
        yield from _git_command_payloads(argv[1:], inherited, variables, {}, frozenset())


def _variables(texts: Iterable[str]) -> dict[str, list[str]]:
    """Every value *texts* give each variable: before a command, through `env`, or with `export`."""
    from approval.detection.patterns import _iter_shell_command_starts, _shell_command_segment
    from approval.detection.shell_commands import _words
    from approval.detection.wrappers import _wrapper_prefix_end

    variables: dict[str, dict[str, None]] = {}
    for text in texts:
        for start in _iter_shell_command_starts(text):
            segment = _shell_command_segment(text, start)
            if "=" not in segment:
                continue
            program = _wrapper_prefix_end(segment, 0)
            words = _words(segment[:program], 0)
            argv = _words(segment, program)
            if argv and (argv[0] in _DECLARING_BUILTINS or _ASSIGNMENT_RE.fullmatch(argv[0])):
                words += argv
            for match in filter(None, map(_ASSIGNMENT_RE.fullmatch, words)):
                variables.setdefault(match[1], {})[match[2]] = None
    return {name: list(values) for name, values in variables.items()}


def _environment_config(variables: dict[str, list[str]]) -> list[tuple[str, str]]:
    """The git config that GIT_CONFIG_KEY_n / GIT_CONFIG_VALUE_n and GIT_CONFIG_PARAMETERS add up to."""
    config = [_entry(setting) for value in variables.get("GIT_CONFIG_PARAMETERS", ()) for setting in _split(value)]
    for name, keys in variables.items():
        if name.startswith("GIT_CONFIG_KEY_"):
            for key, value in product(keys, variables.get(name.replace("KEY", "VALUE", 1), ())):
                charge(1)
                config.append((key.lower(), value))
    return config


def _git_command_payloads(words: list[str], inherited: dict[str, list[str]], variables: dict[str, list[str]],
                          aliases: dict[str, str], used: frozenset[str]) -> Iterator[str]:
    """What one git command starts for its `-c` / `--config-env` options and for the alias it calls. An alias
    with `!` runs through the shell with the remaining arguments appended; one without is more git arguments,
    which may define or call another alias. An alias that is never called runs nothing."""
    charge(len(words))
    config, index = [], 0
    while index < len(words) and words[index].startswith("-"):
        option, equals, value = words[index].partition("=")
        index += 1
        if option in GIT_GLOBAL_OPTIONS_WITH_VALUE and not equals:
            value, index = "".join(words[index:index + 1]), index + 1
        config += _option_config(option, value, variables)
    subcommand, args = "".join(words[index:index + 1]), words[index + 1:]
    if subcommand == "clone":  # `git clone -c key=value` applies to the clone itself
        for position, word in enumerate(args):
            if word in ("-c", "--config"):
                config += map(_entry, args[position + 1:position + 2])
            elif match := re.match(r"--config=|-c", word):
                config.append(_entry(word[match.end():]))
    yield from _configured_programs(config)
    aliases = aliases | {key: value for key, value in config if key.startswith("alias.")}
    name = "alias." + subcommand.lower()
    spellings = (name, name + ".command") if subcommand and name not in used else ()  # git refuses a loop
    # An option wins over the environment.
    bodies = [aliases[key] for key in spellings if key in aliases] or [
        body for key in spellings for body in inherited.get(key, ())]
    if used and not bodies:
        yield " ".join(["git", *map(_argument, words[index:])])
    for body in bodies:
        if body.startswith("!"):
            yield " ".join([body[1:], *map(_argument, args)])
        elif expanded := _split(body):
            yield from _git_command_payloads(expanded + args, inherited, variables, aliases, used | {name})


def _option_config(option: str, value: str, variables: dict[str, list[str]]) -> list[tuple[str, str]]:
    if option == "-c":
        return [_entry(value)]
    if option == "--config-env":
        key, _, name = value.rpartition("=")
        return [(key.lower(), setting) for setting in variables.get(name, ())]
    return []


def _configured_programs(config: list[tuple[str, str]]) -> Iterator[str]:
    for key, value in config:
        if not value:
            continue
        if _COMMAND_KEY_RE.fullmatch(key):
            yield value
        elif _PROGRAM_KEY_RE.fullmatch(key):
            yield shlex.quote(value.partition(" for ")[0] if key == "core.gitproxy" else value)
        elif _BANG_KEY_RE.fullmatch(key) and value[0] in "!/":
            yield value.removeprefix("!")


def _entry(setting: str) -> tuple[str, str]:
    key, _, value = setting.partition("=")
    return key.lower(), value


def _split(text: str) -> list[str]:
    charge(len(text))
    try:
        return shlex.split(text)
    except ValueError:
        return []  # an unclosed quote: git runs nothing


def _argument(word: str) -> str:
    return word if _PLAIN_ARGUMENT_RE.fullmatch(word) else shlex.quote(word)
