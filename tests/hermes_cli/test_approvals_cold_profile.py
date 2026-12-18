"""Approval previews never initialize a cold profile, and only an unread hardline scan blocks under ``off``."""

from __future__ import annotations

import pytest

from approval import floors, gate
from approval.detection import patterns
from hermes_cli.approvals_compare import mode_outcome
from hermes_cli.approvals_test import evaluate_command


def test_preview_reads_cold_profile_config_without_initializing_it(tmp_path, monkeypatch):
    cold = tmp_path / "cold"
    cold.mkdir()
    (cold / "config.yaml").write_text("approvals:\n  deny: ['*vault*']\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(cold))

    verdict = evaluate_command("cat /srv/vault/key", env_type="local", mode="manual", trace=False)

    assert verdict["verdict"] == "user-deny"  # the active profile's own deny rule decided it
    assert sorted(p.name for p in cold.iterdir()) == ["config.yaml"]  # no SOUL.md, backups or layout dirs


@pytest.mark.parametrize(("hardline_unread", "off_outcome"), [(False, "run"), (True, "block")])
def test_off_blocks_only_an_unread_hardline_scan(monkeypatch, hardline_unread, off_outcome):
    scan = patterns._SCAN_INCOMPLETE_DESCRIPTION
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(gate, "is_current_session_yolo_enabled", lambda: False)
    monkeypatch.setattr(floors, "_match_user_deny_rule", lambda command: None)
    monkeypatch.setattr(floors, "_command_matches_permanent_allowlist", lambda command: False)
    monkeypatch.setattr(patterns, "hardline_scan_incomplete", lambda command: hardline_unread)
    monkeypatch.setattr(gate, "_command_findings", lambda command: [(scan, scan)])
    monkeypatch.setattr(gate, "_pending_findings", lambda findings, approved: ([scan], scan))

    verdict = evaluate_command("synthetic-placeholder", env_type="local", mode="manual", trace=False)

    assert verdict["verdict"] == "ask-approval" and verdict["human_only"] is True
    assert verdict["incomplete"] is hardline_unread
    assert mode_outcome(verdict, "manual") == "ask"
    assert mode_outcome(verdict, "off") == off_outcome
