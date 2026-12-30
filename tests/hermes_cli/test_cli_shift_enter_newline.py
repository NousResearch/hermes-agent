"""Verify Shift+Enter byte sequences parse to the same key tuple Alt+Enter
produces, so the existing Alt+Enter newline handler in `cli.py` fires for
terminals that emit a distinct Shift+Enter under the Kitty keyboard protocol
or xterm modifyOtherKeys mode.
"""

from __future__ import annotations

import pytest

from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
from prompt_toolkit.keys import Keys

from hermes_cli.pt_input_extras import install_shift_enter_alias

SHIFT_ENTER_SEQUENCES = (
    "\x1b[13;2u",      # Kitty / CSI-u, modifier=2 (Shift)
    "\x1b[27;2;13~",   # xterm modifyOtherKeys=2
    "\x1b[27;2;13u",
)

@pytest.fixture(autouse=True)
def _ensure_alias_installed():
    """Make every test idempotent — install the alias once per test run."""
    install_shift_enter_alias()

def test_install_registers_all_three_sequences():
    for seq in SHIFT_ENTER_SEQUENCES:
        assert seq in ANSI_SEQUENCES, f"missing mapping for {seq!r}"
        assert ANSI_SEQUENCES[seq] == (Keys.Escape, Keys.ControlM)
