"""Tests for the advisory SkillEvaluator Tier 1 install scan.

The adapter (tools/skillevaluator_scan.py) must:
- classify secrets-class vs advisory findings correctly,
- degrade to an unavailable (no-op) report on every failure mode,
- never raise out of the install path helper.
"""

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.skillevaluator_scan import (
    Tier1Report,
    _parse_report,
    format_tier1_report,
    run_tier1_scan,
    tier1_advisory_enabled,
)

def _report_json(findings):
    return {
        "overall_passed": not findings,
        "results": [
            {"validator": "PII Scan", "passed": not findings, "findings": findings},
            {"validator": "Unicode Smuggling Detection", "passed": True, "findings": []},
        ],
    }

def _finding(check, severity="high", message="msg", file="SKILL.md", line=3):
    return {
        "check_name": check,
        "severity": severity,
        "message": message,
        "file_path": file,
        "line_number": line,
        "suggestion": "fix it",
    }

class TestParseReport:
    def test_clean_report(self):
        report = _parse_report(_report_json([]))
        assert report.available
        assert report.passed
        assert report.findings == []

    def test_pii_email_is_advisory_not_secrets(self):
        report = _parse_report(_report_json([
            _finding("emails", message="Non-placeholder email address: git@github.com"),
        ]))
        assert len(report.findings) == 1
        assert report.advisory_findings == report.findings
        assert report.secrets_findings == []

    def test_database_credentials_is_secrets_class(self):
        report = _parse_report(_report_json([
            _finding("database_credentials", severity="critical"),
        ]))
        assert len(report.secrets_findings) == 1
        assert report.advisory_findings == []

    def test_malformed_findings_skipped(self):
        raw = _report_json([_finding("emails")])
        raw["results"][0]["findings"].append("not-a-dict")
        report = _parse_report(raw)
        assert len(report.findings) == 1

    def test_incomplete_check_excluded_from_verdict(self):
        """A fail-with-zero-findings incomplete validator (e.g. SkillSpector
        consistency-check trip) must not fail the advisory verdict."""
        raw = _report_json([])
        raw["results"].append({
            "validator": "Security Scan",
            "passed": False,
            "status": "incomplete",
            "findings": [],
        })
        report = _parse_report(raw)
        assert report.passed
        assert report.findings == []
        assert report.incomplete_checks == ["Security Scan"]

    def test_incomplete_check_findings_preserved(self):
        """Partial evidence from an incomplete validator is kept as findings
        (Nir Paz review) — only the validator's pass/fail verdict is excluded."""
        raw = _report_json([])
        raw["results"].append({
            "validator": "Security Scan",
            "passed": False,
            "status": "incomplete",
            "findings": [_finding("hardcoded_secrets", severity="critical")],
        })
        report = _parse_report(raw)
        assert len(report.findings) == 1
        assert report.findings[0].is_secrets_class
        assert report.incomplete_checks == ["Security Scan"]
        # findings present -> report is not clean, even though the only
        # failing validator was incomplete
        assert not report.passed

class TestRunTier1Scan:
    def test_scanner_missing_degrades(self, tmp_path):
        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value=None):
            report = run_tier1_scan(tmp_path)
        assert not report.available
        assert report.findings == []

    def test_scanner_timeout_degrades(self, tmp_path):
        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value="/usr/bin/skillevaluator"), \
             mock.patch("tools.skillevaluator_scan.subprocess.run",
                        side_effect=subprocess.TimeoutExpired(cmd="x", timeout=1)):
            report = run_tier1_scan(tmp_path)
        assert not report.available

    def test_scanner_launch_failure_degrades(self, tmp_path):
        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value="/usr/bin/skillevaluator"), \
             mock.patch("tools.skillevaluator_scan.subprocess.run", side_effect=OSError("boom")):
            report = run_tier1_scan(tmp_path)
        assert not report.available

    def test_no_json_report_degrades(self, tmp_path):
        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value="/usr/bin/skillevaluator"), \
             mock.patch("tools.skillevaluator_scan.subprocess.run",
                        return_value=subprocess.CompletedProcess([], 1, "", "")):
            report = run_tier1_scan(tmp_path)
        assert not report.available

    def test_real_report_parsed(self, tmp_path):
        """subprocess.run mocked to drop a real-shaped report into outdir."""
        payload = _report_json([_finding("emails")])

        def fake_run(cmd, **kwargs):
            outdir = Path(cmd[cmd.index("-o") + 1])
            (outdir / "skillevaluator-output-1.json").write_text(json.dumps(payload))
            return subprocess.CompletedProcess(cmd, 1, "", "")

        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value="/usr/bin/skillevaluator"), \
             mock.patch("tools.skillevaluator_scan.subprocess.run", side_effect=fake_run):
            report = run_tier1_scan(tmp_path)
        assert report.available
        assert not report.passed
        assert len(report.findings) == 1
        assert report.findings[0].check == "emails"

class TestFormatReport:
    def test_unavailable_is_empty(self):
        assert format_tier1_report(Tier1Report(available=False)) == ""

    def test_findings_show_location_and_secrets_tag(self):
        report = _parse_report(_report_json([
            _finding("database_credentials", severity="critical",
                     message="Database connection string with credentials"),
            _finding("emails", message="Non-placeholder email address: a@b.com", line=8),
        ]))
        text = format_tier1_report(report)
        assert "[SECRETS]" in text
        assert "SKILL.md:3" in text
        assert "SKILL.md:8" in text

    def test_incomplete_checks_noted(self):
        raw = _report_json([])
        raw["results"].append({
            "validator": "Security Scan",
            "passed": False,
            "status": "incomplete",
            "findings": [],
        })
        text = format_tier1_report(_parse_report(raw))
        assert "Security Scan" in text

    def test_limit_truncates(self):
        findings = [_finding("emails", message=f"m{i}", line=i) for i in range(1, 15)]
        report = _parse_report(_report_json(findings))
        text = format_tier1_report(report, limit=5)
        assert "9 more" in text

class TestConfigGate:

    def test_disabled_via_config(self):
        with mock.patch("hermes_cli.config.load_config",
                        return_value={"skills": {"tier1_advisory": False}}):
            assert not tier1_advisory_enabled()

    def test_string_false_disabled(self):
        with mock.patch("hermes_cli.config.load_config",
                        return_value={"skills": {"tier1_advisory": "false"}}):
            assert not tier1_advisory_enabled()

    def test_config_error_defaults_enabled(self):
        with mock.patch("hermes_cli.config.load_config", side_effect=RuntimeError):
            assert tier1_advisory_enabled()

class TestInstallPathHelper:
    """_print_tier1_advisory must never raise and never block."""

    def test_helper_never_raises_on_scanner_error(self, tmp_path):
        from hermes_cli.skills_hub import _print_tier1_advisory
        console = mock.MagicMock()
        with mock.patch("tools.skillevaluator_scan.run_tier1_scan",
                        side_effect=RuntimeError("boom")):
            _print_tier1_advisory(tmp_path, console)  # must not raise

    def test_helper_silent_when_unavailable(self, tmp_path):
        from hermes_cli.skills_hub import _print_tier1_advisory
        console = mock.MagicMock()
        with mock.patch("tools.skillevaluator_scan.run_tier1_scan",
                        return_value=Tier1Report(available=False)):
            _print_tier1_advisory(tmp_path, console)
        console.print.assert_not_called()

    def test_helper_silent_when_disabled(self, tmp_path):
        from hermes_cli.skills_hub import _print_tier1_advisory
        console = mock.MagicMock()
        with mock.patch("tools.skillevaluator_scan.tier1_advisory_enabled",
                        return_value=False), \
             mock.patch("tools.skillevaluator_scan.run_tier1_scan") as scan:
            _print_tier1_advisory(tmp_path, console)
        scan.assert_not_called()
        console.print.assert_not_called()

    def test_helper_prints_findings_and_continues(self, tmp_path):
        from hermes_cli.skills_hub import _print_tier1_advisory
        console = mock.MagicMock()
        report = _parse_report(_report_json([
            _finding("emails", message="Non-placeholder email: a@b.com"),
        ]))
        with mock.patch("tools.skillevaluator_scan.run_tier1_scan",
                        return_value=report):
            _print_tier1_advisory(tmp_path, console)
        assert console.print.called


# Real reports, trimmed and with local paths rewritten. The two skills are a small one that
# carries a Slack webhook and an email address, and an ordinary skill with only advisories.
# Each v1.x pair was produced by `skillevaluator tier1` from v1.2.1 and v1.4.0 and has the same
# shape. The v0.1.0 report came from `skillevaluator validate`.
FIXTURES = Path(__file__).parent / "fixtures" / "skillevaluator"
V1_SECRET_FIXTURES = ["v1_2_1_tier1_secret_skill.json", "v1_4_0_tier1_secret_skill.json"]
V1_CLEAN_FIXTURES = ["v1_2_1_tier1_clean_skill.json", "v1_4_0_tier1_clean_skill.json"]
V010_FIXTURE = "v0_1_0_validate_secret_skill.json"


def _fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class TestGroupedReport:
    """v1.2.1 and later report findings as ``finding_groups`` and give their own verdict."""

    @pytest.mark.parametrize("name", V1_SECRET_FIXTURES)
    def test_secret_skill_fails_and_names_the_webhook(self, name):
        report = _parse_report(_fixture(name))
        assert report.available
        assert not report.passed
        assert {f.check for f in report.secrets_findings} == {"slack-webhook-url", "webhook_urls"}
        assert all(f.location() == "SKILL.md:11" for f in report.secrets_findings)

    @pytest.mark.parametrize("name", V1_SECRET_FIXTURES)
    def test_email_stays_advisory(self, name):
        report = _parse_report(_fixture(name))
        emails = [f for f in report.advisory_findings if f.check == "emails"]
        assert [f.location() for f in emails] == ["SKILL.md:14"]

    @pytest.mark.parametrize("name", V1_CLEAN_FIXTURES)
    def test_advisories_alone_keep_the_passing_verdict(self, name):
        report = _parse_report(_fixture(name))
        assert report.passed
        assert report.findings
        assert report.secrets_findings == []

    def test_both_versions_parse_to_the_same_findings(self):
        old, new = (_parse_report(_fixture(n)) for n in V1_SECRET_FIXTURES)
        assert old.findings == new.findings
        assert old.passed == new.passed

    def test_missing_suggestion_is_empty_text(self):
        report = _parse_report(_fixture(V1_SECRET_FIXTURES[1]))
        assert "None" not in {f.suggestion for f in report.findings}
        assert "" in {f.suggestion for f in report.findings}

    def test_without_a_verdict_a_high_finding_fails(self):
        raw = _fixture(V1_SECRET_FIXTURES[1])
        raw.pop("overall_passed")
        assert not _parse_report(raw).passed

    def test_without_a_verdict_advisories_pass(self):
        raw = _fixture(V1_CLEAN_FIXTURES[1])
        raw.pop("overall_passed")
        assert _parse_report(raw).passed

    def test_skipped_validator_is_named_as_not_run(self):
        raw = _fixture(V1_CLEAN_FIXTURES[1])
        raw["results"].append({"validator": "Skillspector", "status": "skipped", "skipped": True})
        raw["incomplete_scans"] = ["skillspector"]
        report = _parse_report(raw)
        assert report.incomplete_checks == ["skillspector", "Skillspector"]
        assert "Skillspector" in format_tier1_report(report)


def _fake_scanner(calls, v1=True):
    """Stand in for the binary: v1.x answers `tier1`, v0.1.0 does not know it (exit 2, no report)."""
    def fake_run(cmd, **kwargs):
        calls.append(cmd[1])
        outdir = Path(cmd[cmd.index("-o") + 1])
        if cmd[1] == "tier1" and v1:
            (outdir / "skillevaluator-tier1.json").write_text(json.dumps(_fixture(V1_SECRET_FIXTURES[1])))
            return subprocess.CompletedProcess(cmd, 1, "", "")
        if cmd[1] == "tier1":
            return subprocess.CompletedProcess(cmd, 2, "", "Error: No such command")
        (outdir / "skillevaluator-output-20260101000000.json").write_text(json.dumps(_fixture(V010_FIXTURE)))
        return subprocess.CompletedProcess(cmd, 1, "", "")
    return fake_run


class TestScannerVersions:
    def test_v1_scanner_is_called_once_with_tier1(self, tmp_path):
        calls = []
        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value="/usr/bin/skillevaluator"), \
             mock.patch("tools.skillevaluator_scan.subprocess.run", side_effect=_fake_scanner(calls)):
            report = run_tier1_scan(tmp_path)
        assert calls == ["tier1"]
        assert report.available
        assert {f.check for f in report.secrets_findings} == {"slack-webhook-url", "webhook_urls"}

    def test_v010_scanner_falls_back_to_validate(self, tmp_path):
        calls = []
        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value="/usr/bin/skillevaluator"), \
             mock.patch("tools.skillevaluator_scan.subprocess.run", side_effect=_fake_scanner(calls, v1=False)):
            report = run_tier1_scan(tmp_path)
        assert calls == ["tier1", "validate"]
        assert report.available
        assert not report.passed
        assert [f.check for f in report.secrets_findings] == ["webhook_urls"]
        assert [f.check for f in report.advisory_findings] == ["emails"]

    def test_timeout_on_tier1_does_not_start_a_second_scan(self, tmp_path):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd[1])
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

        with mock.patch("tools.skillevaluator_scan.shutil.which", return_value="/usr/bin/skillevaluator"), \
             mock.patch("tools.skillevaluator_scan.subprocess.run", side_effect=fake_run):
            report = run_tier1_scan(tmp_path)
        assert calls == ["tier1"]
        assert not report.available
