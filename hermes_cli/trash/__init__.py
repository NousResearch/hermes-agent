"""Recoverable removal: move files to this machine's Trash instead of deleting them.

- ``freedesktop``: the freedesktop.org Trash specification (put, list, restore), one ``rename`` per
  item inside its own volume, never a copy-then-unlink.
- ``command``: the ``hermes trash`` subcommand handler and its text / JSON output.
"""

from hermes_cli.trash.command import cmd_trash

__all__ = ["cmd_trash"]
