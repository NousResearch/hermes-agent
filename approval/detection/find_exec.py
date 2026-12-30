"""`find ... -exec <wrapper> rm`: the mass delete the `-exec rm` text rule cannot see past the wrapper."""

from collections.abc import Iterator

from approval.detection.shell_commands import read_shell

# The text rule's own key, so one saved approval covers both spellings.
FIND_EXEC_RM_DESCRIPTION = "find -exec/-execdir rm"


def find_exec_rm_findings(command: str) -> Iterator[str]:
    """The rule's key when any -exec/-execdir action of a find in *command* launches rm. An argument named
    rm (`-exec grep rm {} +`) is data, and a script the action passes to a shell is not read."""
    if "-exec" in command and "rm" in command and any(
            launched.from_find and launched.name == "rm"
            for _, commands in read_shell(command, remote=True) for launched in commands):
        yield FIND_EXEC_RM_DESCRIPTION
