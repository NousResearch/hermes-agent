"""``hermes security`` subcommand parser."""

from __future__ import annotations

import argparse
import sys
from typing import Callable

from hermes_cli.subcommands._shared import add_json_flag


def security_command(args: argparse.Namespace) -> None:
    """Run ``hermes security <subcommand>`` (``audit`` when none is given) and exit with its code."""
    if getattr(args, "security_command", None) == "scan-model":
        from hermes_cli.model_file_scan.command import cmd_scan_model

        sys.exit(cmd_scan_model(args))
    from hermes_cli.security_audit import cmd_security_audit

    sys.exit(cmd_security_audit(args))


def build_security_parser(subparsers, *, cmd_security: Callable) -> None:
    """Attach the ``security`` subcommand to ``subparsers``."""
    security_parser = subparsers.add_parser(
        "security", help="Supply-chain audit (OSV.dev), and static checks on local model files",
        description="audit (the default): on-demand vulnerability scan against OSV.dev. Covers the Hermes "
            "venv (installed PyPI dists), Python deps declared by plugins under "
            "~/.hermes/plugins/, and pinned npx/uvx MCP servers in config.yaml. "
            "Does NOT scan globally-installed packages or editor/browser extensions. "
            "scan-model: static checks on local model files, without loading them.")
    security_subparsers = security_parser.add_subparsers(
        dest="security_command", metavar="<subcommand>")

    audit_parser = security_subparsers.add_parser(
        "audit", help="Run a one-shot supply-chain audit",
        description="Query OSV.dev for known vulnerabilities in installed components.")
    add_json_flag(audit_parser, "Emit machine-readable JSON instead of human-readable text")
    audit_parser.add_argument(
        "--fail-on", default="critical", choices=["low", "moderate", "high", "critical"],
        help="Exit non-zero when any finding meets this severity (default: critical)")
    audit_parser.add_argument(
        "--skip-venv", action="store_true", help="Skip scanning the Hermes Python venv")
    audit_parser.add_argument(
        "--skip-plugins", action="store_true", help="Skip scanning plugin requirements files")
    audit_parser.add_argument(
        "--skip-mcp", action="store_true", help="Skip scanning pinned MCP servers in config.yaml")
    audit_parser.set_defaults(func=cmd_security)

    scan_parser = security_subparsers.add_parser(
        "scan-model", help="Check local model files without loading them",
        description="Read model files without running them and report suspicious chat templates, malformed "
            "or padded GGUF files, code in pickle checkpoints, custom Python, and each file's source and "
            "SHA-256. A scan with no warnings does not prove a model is safe.")
    scan_parser.add_argument(
        "paths", nargs="*", metavar="PATH",
        help="Model file or folder (default: LM Studio's and Hermes' model folders)")
    add_json_flag(scan_parser, "Emit machine-readable JSON instead of human-readable text")
    scan_parser.add_argument(
        "--official", metavar="SOURCE",
        help="Compare chat templates with the official one: a .jinja, .json or .gguf file, or the "
            "publisher's Hugging Face org/name (the only option that uses the network)")
    scan_parser.add_argument(
        "--no-hash", action="store_true", help="Skip SHA-256, which has to read every byte")
    scan_parser.add_argument(
        "--fail-on", default="danger", choices=["note", "warning", "danger"],
        help="Exit 1 when any finding meets this severity (default: danger)")
    scan_parser.set_defaults(func=cmd_security)
    security_parser.set_defaults(func=cmd_security)
