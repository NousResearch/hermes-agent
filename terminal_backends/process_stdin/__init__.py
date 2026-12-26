"""Text sent to a background process's stdin (``process_manage`` write / submit / close).

- ``command_check``: the terminal command check for that text, run on each finished line once the
  process's stdin is known to be writable and before the line end is written to it.

Import the topic module directly; this package re-exports nothing.
"""

__all__: list[str] = []
