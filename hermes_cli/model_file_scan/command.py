"""``hermes security scan-model``: the full report, with hashes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hermes_cli.model_file_scan.findings import LIMITS, FileScan, Severity, printable
from hermes_cli.model_file_scan.folder import scan_path
from hermes_cli.model_file_scan.locate import default_folders
from hermes_cli.model_file_scan.reference import OfficialTemplateError, compare_template, official_template

_MAX_PATH = 1000


def _as_json(scans: list[FileScan]) -> str:
    return json.dumps({
        "limits": LIMITS,
        "files": [{
            "path": str(scan.path),
            "source": scan.source or None,
            "sha256": scan.sha256,
            "claims": scan.claims,
            "official_template": scan.reference or None,
            "findings": [{"severity": f.severity.label, "check": f.check, "message": f.message,
                          "excerpt": f.excerpt} for f in scan.findings],
            "not_checked": scan.skipped,
        } for scan in scans],
    }, indent=2)


def _file_lines(scan: FileScan) -> list[str]:
    lines = [printable(str(scan.path), _MAX_PATH)]
    if scan.source:
        lines.append(f"  source       {printable(scan.source)} (from the folder names, not verified)")
    if scan.sha256:
        lines.append(f"  sha256       {scan.sha256}")
    if scan.claims:
        lines.append("  file says    " + "; ".join(f"{k}: {v}" for k, v in scan.claims.items()) + " (not verified)")
    if scan.reference:
        lines.append(f"  official     {scan.reference}")
    for finding in sorted(scan.findings, key=lambda f: -f.severity):
        lines.append(f"  {finding.severity.label:<12} {finding.message}")
        if finding.excerpt:
            lines.append(f"               > {finding.excerpt}")
    lines += [f"               {line}" for line in scan.template_diff]
    lines += [f"  not checked  {item}" for item in scan.skipped]
    if not scan.findings:
        lines.append("  no warnings")
    return lines


def _as_text(scans: list[FileScan]) -> str:
    counts = {s: sum(f.severity is s for scan in scans for f in scan.findings) for s in Severity}
    partial = sum(bool(scan.skipped) for scan in scans)
    summary = (f"{len(scans)} file{'' if len(scans) == 1 else 's'}: {counts[Severity.DANGER]} danger, {counts[Severity.WARNING]} warning, "
               f"{counts[Severity.NOTE]} note" + (f"; {partial} not fully checked" if partial else ""))
    return "\n\n".join(["\n".join(_file_lines(scan)) for scan in scans] + [f"{summary}\n{LIMITS}"])


def _fail(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def cmd_scan_model(args: argparse.Namespace) -> int:
    """0: nothing at the ``--fail-on`` level; 1: something was; 2: the scan could not be made."""
    paths = [Path(p).expanduser() for p in args.paths] or default_folders()
    if args.official and not args.paths:
        return _fail("--official needs the path of the model it is the official version of")
    if missing := [str(p) for p in paths if not p.exists()]:
        return _fail(f"no such file or folder: {', '.join(missing)}")
    try:
        official = official_template(args.official) if args.official else None
    except OfficialTemplateError as exc:
        return _fail(str(exc))
    scans = [scan for path in paths for scan in scan_path(path, with_hash=not args.no_hash)]
    if not scans:
        return _fail("no model files found; pass the path of a model file or folder")
    if official is not None:
        if not any(scan.templates for scan in scans):
            return _fail("--official: none of these files carries a chat template to compare")
        for scan in scans:
            compare_template(scan, official, args.official)
    print(_as_json(scans) if args.json else _as_text(scans))
    threshold = Severity[args.fail_on.upper()]
    return int(any(scan.worst is not None and scan.worst >= threshold for scan in scans))
