"""Tests for the allowlist report in ``hermes approvals test`` output.

A command refused by the allowlist shortcut used to report only "no rule
matched", so the operator had to guess between an unquoted shell operator, an
unreadable hardline scan and a genuinely absent allowlist entry. The verdict now
carries an ``allowlist`` block naming the matched entry or the reason.
"""

import argparse
import json

import pytest

from tools import approval as A
from hermes_cli import approvals_test as at


@pytest.fixture
def allowlist(monkeypatch):
    """Install a command_allowlist for the duration of a test."""
    def _install(entries):
        monkeypatch.setattr(A, "_permanent_set", lambda: set(entries), raising=False)
    return _install


def _verdict(command):
    return at.evaluate_command(command)


class TestAllowlistReport:
    def test_matched_entry_is_reported(self, allowlist):
        allowlist(["hermes peer *"])
        report = _verdict("hermes peer list")["allowlist"]
        assert report["matched_entry"] == "hermes peer *"
        assert report["match_reason"] is None

    def test_compound_command_names_the_shell_operator_reason(self, allowlist):
        allowlist(["hermes peer *"])
        report = _verdict("hermes peer list 2>&1")["allowlist"]
        assert report["matched_entry"] is None
        assert report["match_reason"] == "compound_command"
        assert "shell operator" in report["explanation"]

    def test_absent_entry_names_the_no_match_reason(self, allowlist):
        allowlist(["hermes peer *"])
        report = _verdict("git status")["allowlist"]
        assert report["match_reason"] == "no_matching_entry"
        assert "no entry" in report["explanation"]

    def test_every_reason_has_a_human_explanation(self, allowlist):
        allowlist(["hermes peer *"])
        for command in ("hermes peer list", "hermes peer list 2>&1", "git status", "   "):
            report = _verdict(command)["allowlist"]
            assert report["match_reason"] is None or report["explanation"]

    def test_report_is_present_even_when_the_command_is_allowed_by_yolo(self, allowlist, monkeypatch):
        """The allowlist verdict is reported regardless of which guard decided the outcome."""
        allowlist(["hermes peer *"])
        monkeypatch.setattr(A, "_YOLO_MODE_FROZEN", True, raising=False)
        report = _verdict("git status")["allowlist"]
        assert report["match_reason"] == "no_matching_entry"


class TestOutput:
    def test_text_output_shows_the_matched_entry(self, allowlist, capsys):
        allowlist(["hermes peer *"])
        at.approvals_test_command(argparse.Namespace(
            command_words=["hermes", "peer", "list"], env_type="local", json=False))
        out = capsys.readouterr().out
        assert "allowlist:" in out
        assert "hermes peer *" in out

    def test_text_output_shows_the_reason_when_not_matched(self, allowlist, capsys):
        allowlist(["hermes peer *"])
        at.approvals_test_command(argparse.Namespace(
            command_words=["hermes", "peer", "list", "2>&1"], env_type="local", json=False))
        out = capsys.readouterr().out
        assert "not matched" in out
        assert "shell operator" in out

    def test_json_output_carries_the_allowlist_block(self, allowlist, capsys):
        allowlist(["hermes peer *"])
        at.approvals_test_command(argparse.Namespace(
            command_words=["git", "status"], env_type="local", json=True))
        payload = json.loads(capsys.readouterr().out)
        assert payload["allowlist"]["match_reason"] == "no_matching_entry"
        assert payload["allowlist"]["matched_entry"] is None
