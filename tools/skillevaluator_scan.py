#!/usr/bin/env python3
"""Advisory NVIDIA SkillEvaluator Tier 1 scan for skill installs — alongside (never instead of) skills_guard,
the enforcement layer. Contract: warn, don't block (the upstream PII scanner false-positives on
``git@github.com`` / ``op://``); prompt only for secrets-class criticals (``--force`` / non-interactive proceed
with a loud warning); a missing/crashing/timed-out/unparseable scanner is a no-op. Toggle
``skills.tier1_advisory`` (default on). Binary: ``uv tool install --python 3.13
"skillevaluator @ git+https://github.com/NVIDIA/SkillEvaluator.git@v0.1.0"``."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

SCANNER_BIN = "skillevaluator"
# Keyless, deterministic checks (schema/quality are index-pipeline hygiene, not install-time signal). `security`
# invokes NVIDIA SkillSpector (static rules, no LLM); when absent it reports status="incomplete".
TIER1_CHECKS = "pii,unicode,lint,license,security"
SCAN_TIMEOUT_SECONDS = 120

# pii_patterns.yaml categories indicating a possible REAL credential (not PII hygiene) — the only prompt-worthy ones.
SECRETS_CLASS_CHECKS = frozenset({"database_credentials", "hardcoded_secrets", "jwt_tokens", "webhook_urls",
                                  "aws_identifiers", "github_tokens", "private_keys"})
# v1.2.1+ names its secret detections itself (``slack-webhook-url`` under "Secrets Detection"), so a group
# category of SECRET marks the class too. Its PII category stays advisory unless the name is listed above.
SECRETS_CLASS_CATEGORIES = frozenset({"secret"})


@dataclass
class Tier1Finding:
    check: str          # e.g. "emails", "database_credentials"
    validator: str      # e.g. "PII Scan"
    severity: str       # "critical" | "high" | "medium" | "low" | "info"
    message: str
    file: str = ""
    line: int = 0
    suggestion: str = ""
    category: str = ""  # v1.2.1+ only: "SECRET", "PII", "QUALITY", ...

    @property
    def is_secrets_class(self) -> bool:
        return self.check in SECRETS_CLASS_CHECKS or self.category.lower() in SECRETS_CLASS_CATEGORIES

    def location(self) -> str:
        return f"{self.file}:{self.line}" if self.file and self.line else self.file or "?"


@dataclass
class Tier1Report:
    available: bool                 # scanner ran and produced a report
    passed: bool = True
    findings: list[Tier1Finding] = field(default_factory=list)
    incomplete_checks: list[str] = field(default_factory=list)
    error: str = ""                 # why the scan is unavailable (debug only)

    @property
    def advisory_findings(self) -> list[Tier1Finding]:
        return [f for f in self.findings if not f.is_secrets_class]

    @property
    def secrets_findings(self) -> list[Tier1Finding]:
        return [f for f in self.findings if f.is_secrets_class]


def tier1_advisory_enabled() -> bool:
    """``skills.tier1_advisory`` (default True; safe because the scan is a no-op without the binary)."""
    try:
        from hermes_cli.config import load_config
        skills_cfg = load_config().get("skills") or {}
        value = skills_cfg.get("tier1_advisory", True) if isinstance(skills_cfg, dict) else True
        return value.strip().lower() not in ("false", "0", "no", "off") if isinstance(value, str) else bool(value)
    except Exception:
        return True


def _parse_grouped_report(report: dict) -> Tier1Report:
    """Reduce a v1.2.1+ ``tier1`` report (``finding_groups``, one entry per check with its occurrences). The report
    carries its own verdict (``overall_passed``) and low/medium advisories do not fail it, so that verdict is used,
    falling back to "no critical/high finding" when it is missing. A skipped or incomplete validator is named."""
    findings: list[Tier1Finding] = []
    severe = False
    for group in report.get("finding_groups", []) or []:
        if not isinstance(group, dict):
            continue
        validators = group.get("validators") or ["unknown"]
        severity = str(group.get("severity", "info")).lower()
        severe = severe or severity in ("critical", "high")
        findings.extend(Tier1Finding(
            check=str(group.get("check_name", "")), validator=str(validators[0]), severity=severity,
            message=str(group.get("message", ""))[:200], file=str(occ.get("file_path") or ""),
            line=int(occ.get("line_number") or 0), suggestion=str(group.get("suggestion") or "")[:200],
            category=str(group.get("category") or ""))
            for occ in group.get("occurrences", []) or [] if isinstance(occ, dict))
    names = [str(i.get("validator") if isinstance(i, dict) else i) for i in report.get("incomplete_scans", []) or []]
    for res in report.get("results", []) or []:
        if isinstance(res, dict) and (res.get("skipped") or str(res.get("status", "")).lower() == "incomplete"):
            names.append(str(res.get("validator") or "unknown"))
    incomplete = [n for i, n in enumerate(names) if n and n not in names[:i]]
    overall = report.get("overall_passed")
    return Tier1Report(available=True, passed=overall if isinstance(overall, bool) else not severe,
                       findings=findings, incomplete_checks=incomplete)


def _parse_report(report: dict) -> Tier1Report:
    """Reduce a SkillEvaluator JSON report to install-relevant findings. Findings from ``status == "incomplete"``
    validators are kept (partial evidence is evidence) but excluded from the pass/fail signal."""
    if "finding_groups" in report:
        return _parse_grouped_report(report)
    findings: list[Tier1Finding] = []
    incomplete: list[str] = []
    failed = False
    for res in report.get("results", []) or []:
        validator = str(res.get("validator", "unknown"))
        if str(res.get("status", "")).lower() == "incomplete":
            incomplete.append(validator)
        else:
            failed = failed or not res.get("passed", True)
        findings.extend(Tier1Finding(
            check=str(f.get("check_name", "")), validator=validator, severity=str(f.get("severity", "info")).lower(),
            message=str(f.get("message", ""))[:200], file=str(f.get("file_path", "")),
            line=int(f.get("line_number") or 0), suggestion=str(f.get("suggestion", ""))[:200])
            for f in res.get("findings", []) or [] if isinstance(f, dict))
    return Tier1Report(available=True, passed=not failed and not findings, findings=findings,
                       incomplete_checks=incomplete)


def run_tier1_scan(skill_dir: Path, timeout: int = SCAN_TIMEOUT_SECONDS) -> Tier1Report:
    """Run SkillEvaluator Tier 1 over one skill dir; any failure returns ``available=False``, never raises."""
    unavailable = lambda why: Tier1Report(available=False, error=why)
    if shutil.which(SCANNER_BIN) is None:
        return unavailable("scanner not on PATH")
    with tempfile.TemporaryDirectory(prefix="se-tier1-") as outdir:
        # v1.2.1+ scans with `tier1` and writes skillevaluator-tier1.json. v0.1.0 has no such scan command (it exits
        # 2 with a usage error), so it gets the old `validate` call, which writes skillevaluator-output-*.json.
        commands = [[SCANNER_BIN, "tier1", str(skill_dir), "-r", "json", "-o", outdir],
                    [SCANNER_BIN, "validate", str(skill_dir), "--checks", TIER1_CHECKS, "--no-dedup",
                     "-r", "json", "-o", outdir]]
        for cmd in commands:
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                                      stdin=subprocess.DEVNULL, timeout=timeout, check=False)
            except subprocess.TimeoutExpired:
                return unavailable(f"scan timed out after {timeout}s")
            except OSError as exc:
                return unavailable(f"scanner failed to launch: {exc}")
            if proc.returncode != 2 or list(Path(outdir).glob("skillevaluator-*.json")):
                break
        if not (reports := sorted(Path(outdir).glob("skillevaluator-tier1.json"))
                or sorted(Path(outdir).glob("skillevaluator-output-*.json"))):
            return unavailable("scanner produced no JSON report")
        try:
            parsed = json.loads(reports[-1].read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, OSError) as exc:
            return unavailable(f"unparseable report: {exc}")
        return _parse_report(parsed) if isinstance(parsed, dict) else unavailable("unexpected report shape")


def _visible(text: str) -> str:
    """*text* with control characters and newlines spelled out: it quotes the scanned skill."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


def format_tier1_report(report: Tier1Report, limit: int = 10) -> str:
    """Plain-text advisory summary for console display ("" when unavailable)."""
    if not report.available:
        return ""
    lines: list[str] = []
    if not report.findings:
        lines.append("SkillEvaluator Tier 1: no findings from completed checks." if report.incomplete_checks
                     else "SkillEvaluator Tier 1: no findings.")
    else:
        lines.append(f"SkillEvaluator Tier 1 (advisory): {len(report.findings)} finding(s) — informational, "
                     "verify before relying on this skill.")
        shown = report.secrets_findings + report.advisory_findings
        lines.extend(f"  [{'SECRETS' if f.is_secrets_class else _visible(f.severity.upper())}] "
                     f"{_visible(f.location())} — {_visible(f.message)}"
                     for f in shown[:limit])
        if len(shown) > limit:
            lines.append(f"  … and {len(shown) - limit} more")
    if report.incomplete_checks:
        lines.append(f"  (not run: {_visible(', '.join(report.incomplete_checks))} — no opinion from these checks)")
    return "\n".join(lines)
