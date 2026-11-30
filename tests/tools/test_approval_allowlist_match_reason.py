"""Tests for the allowlist match reason — why a command did NOT match command_allowlist.

``hermes approvals test`` answers "what would the approval system do?", but when a
command is refused by the allowlist shortcut the operator only sees "no rule
matched". The reason is usually one of three specific, actionable things:

* the command carries an unquoted shell operator, so the allowlist shortcut
  never applies to it (the command must be split into a single clean command);
* the hardline scan could not read the whole command, so the allowlist cannot
  pre-approve it (only a human may);
* no entry in ``command_allowlist`` matched the command text at all.

``_matching_permanent_allowlist_entry`` returns the matched entry today; this
adds the reason for the non-match so the CLI can report it.
"""

import pytest

from tools import approval as A
from tools import approval_floors


@pytest.fixture
def allowlist(monkeypatch):
    """Install a command_allowlist for the duration of a test."""
    def _install(entries):
        monkeypatch.setattr(A, "_permanent_set", lambda: set(entries), raising=False)
    return _install


class TestMatchReason:
    def test_matching_entry_reports_no_reason(self, allowlist):
        allowlist(["hermes peer *"])
        entry, reason = approval_floors._permanent_allowlist_match("hermes peer list")
        assert entry == "hermes peer *"
        assert reason is None

    def test_no_pattern_reports_no_matching_entry(self, allowlist):
        allowlist(["hermes peer *"])
        entry, reason = approval_floors._permanent_allowlist_match("git status")
        assert entry is None
        assert reason == "no_matching_entry"

    def test_shell_operator_reports_compound_command(self, allowlist):
        allowlist(["hermes peer *"])
        entry, reason = approval_floors._permanent_allowlist_match("hermes peer list 2>&1")
        assert entry is None
        assert reason == "compound_command"

    def test_empty_command_reports_empty_command(self, allowlist):
        allowlist(["hermes peer *"])
        entry, reason = approval_floors._permanent_allowlist_match("   ")
        assert entry is None
        assert reason == "empty_command"

    def test_scan_incomplete_reports_scan_incomplete(self, allowlist, monkeypatch):
        allowlist(["hermes peer *"])
        monkeypatch.setattr(
            approval_floors, "hardline_scan_incomplete", lambda command: True, raising=False)
        entry, reason = approval_floors._permanent_allowlist_match("hermes peer list")
        assert entry is None
        assert reason == "scan_incomplete"

    def test_scan_incomplete_outranks_compound_command(self, allowlist, monkeypatch):
        """The scan-incomplete verdict is the one that needs a human, so it wins."""
        allowlist(["hermes peer *"])
        monkeypatch.setattr(
            approval_floors, "hardline_scan_incomplete", lambda command: True, raising=False)
        entry, reason = approval_floors._permanent_allowlist_match("hermes peer list 2>&1")
        assert entry is None
        assert reason == "scan_incomplete"

    def test_existing_helper_still_returns_entry_only(self, allowlist):
        """The boolean helper keeps its contract — only the new function gains the reason."""
        allowlist(["hermes peer *"])
        assert approval_floors._matching_permanent_allowlist_entry("hermes peer list") == "hermes peer *"
        assert approval_floors._matching_permanent_allowlist_entry("git status") is None
        assert approval_floors._command_matches_permanent_allowlist("hermes peer list") is True
