"""Classic CLI prompt_toolkit UI helpers split out of ``hermes_cli/cli_tui_mixin.py``.

- ``inline_commands``: which slash commands Enter runs at once (mid-turn or UI-thread) instead of
  queueing them for the next turn.
"""

from hermes_cli.cli_tui.inline_commands import enter_inline_command

__all__ = ["enter_inline_command"]
