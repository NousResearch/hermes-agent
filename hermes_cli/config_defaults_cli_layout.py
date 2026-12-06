"""Launch and layout defaults for the terminal composer."""

CLI_LAYOUT_DEFAULTS = {
    # False restores the Ctrl+J submit fallback on POSIX terminals where Enter sends LF.
    "cli_multiline_shortcuts": True,
    # Launch flags and HERMES_TUI select the interface explicitly.
    "interface": "cli",
    # The modern layout uses glyph rows. The classic layout uses boxed panels.
    "cli_layout": "modern",
}
