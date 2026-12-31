"""User-facing capture notes shared by the cua driver and the tool.

Separate from ``backend``: a v1.0.8 process that outlives ``hermes update`` keeps ``backend`` in memory and loads the
capture code from the new files on its first computer-use action.
"""

# Exact capture note for a local macOS window that yielded no pixels and no elements (no probe ran).
MAC_EMPTY_CAPTURE_HINT = ("macOS returned no pixels or elements for this window; CuaDriver may be missing Accessibility "
                          "or Screen Recording permission. Check CuaDriver under System Settings > Privacy & Security "
                          "> Accessibility and Screen Recording, then run `hermes computer-use doctor`")
