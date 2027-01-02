"""``hermes evidence`` subcommand parser."""

from __future__ import annotations

from pathlib import Path

from hermes_cli.subcommands._shared import add_json_flag


def _cmd_evidence(args):
    from hermes_cli.evidence_cmd import cmd_evidence

    return cmd_evidence(args)


def build_evidence_parser(subparsers) -> None:
    """Attach the ``evidence`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "evidence", help="Collect a work handoff: plan, diff, test receipts, screenshots",
        description="Capture one manifest of a piece of software work (plan revision, code state, "
            "JUnit test receipts, screenshots and videos) in this profile, and re-check it later.")
    actions = parser.add_subparsers(dest="evidence_action", required=True)
    cap = actions.add_parser(
        "capture", help="Record the current plan, code state, tests and browser evidence",
        description="Evidence files are copied into this profile's home. Attachments a JUnit "
            "report names ([[ATTACHMENT|path]]) are tied to their test.")
    cap.add_argument("--name", help="Manifest name (default: <project folder>-<branch>)")
    cap.add_argument("--project", metavar="DIR", help="Project checkout (default: current directory)")
    cap.add_argument("--plan", type=Path, metavar="FILE", help="Plan file whose revision to record")
    cap.add_argument("--junit", type=Path, action="append", metavar="XML", help="JUnit XML report (repeatable)")
    cap.add_argument("--screenshot", type=Path, action="append", metavar="FILE", help="Screenshot (repeatable)")
    cap.add_argument("--video", type=Path, action="append", metavar="FILE", help="Video recording (repeatable)")
    cap.add_argument("--expect", action="append", choices=["screenshot", "video"],
                     help="Evidence kind that must exist; its absence is listed as an omission")
    add_json_flag(cap, "Print the manifest as JSON")
    show = actions.add_parser("show", help="Re-check a manifest against the disk and print it")
    show.add_argument("name", help="Manifest name (see: hermes evidence list)")
    add_json_flag(show, "Print the re-checked manifest as JSON")
    listing = actions.add_parser("list", help="Manifests captured in this profile")
    add_json_flag(listing, "Print one JSON array")
    parser.set_defaults(func=_cmd_evidence)
