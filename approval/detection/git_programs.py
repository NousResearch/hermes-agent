"""The shell alias a git command defines with `-c` and calls: `git -c alias.x='!CMD' x` runs CMD."""

import shlex
from collections.abc import Iterator

from approval.detection.git_options import GIT_GLOBAL_OPTIONS_WITH_VALUE


def git_program_payloads(command: str) -> Iterator[str]:
    """Git runs CMD of `git -c alias.x='!CMD' x ARGS` through the shell with ARGS appended. An alias without `!`
    is more git arguments, which may define or call another alias. An alias that is never called runs nothing."""
    from approval.detection.shell_commands import read_shell

    if "alias." not in command.lower():
        return
    for _, commands in read_shell(command):
        for launched in commands:
            if launched.name == "git":
                yield from _alias_payloads(launched.argv[1:])


def _alias_payloads(argv: list[str]) -> Iterator[str]:
    aliases: dict[str, str] = {}
    while True:
        index = 0
        while index < len(argv) and (option := argv[index]).startswith("-"):
            index += 2 if option in GIT_GLOBAL_OPTIONS_WITH_VALUE else 1
            if option == "-c" and index <= len(argv):
                key, _, value = argv[index - 1].partition("=")
                aliases[key.lower().removesuffix(".command")] = value  # alias.NAME or alias.NAME.command
        # Each definition is used once, so a loop ends; git refuses one.
        body = aliases.pop("alias." + argv[index].lower(), "") if index < len(argv) else ""
        args = argv[index + 1:]
        if body.startswith("!"):
            yield " ".join([body[1:], *map(shlex.quote, args)])
        if not body or body.startswith("!"):
            return
        try:
            argv = shlex.split(body) + args
        except ValueError:
            return  # an unclosed quote: git runs nothing
