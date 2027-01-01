"""CLI subcommand parser for ``hermes mail``."""

from __future__ import annotations

import argparse
import sys


def cmd_mail(args: argparse.Namespace) -> None:
    from hermes_cli.mail_ui import run_mail_cli

    rc = run_mail_cli(
        subcommand=getattr(args, "mail_action", None),
        username=getattr(args, "username", None),
        rotate=bool(getattr(args, "rotate", False)),
    )
    if rc:
        sys.exit(rc)


def build_mail_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "mail",
        help="Claim and manage your Hermes Mail address, approvals, held mail, and calendar",
    )
    mail_sub = parser.add_subparsers(dest="mail_action")

    mail_sub.add_parser("status", help="Show current Hermes Mail address, mode, and counts")

    claim_p = mail_sub.add_parser("claim", help="Claim your permanent Hermes Mail address")
    claim_p.add_argument("username", nargs="?", help="Preferred permanent handle before @domain")

    cal_p = mail_sub.add_parser("calendar", help="Show or rotate private calendar subscription links")
    cal_p.add_argument("--rotate", action="store_true", help="Rotate the private calendar subscription token")

    parser.set_defaults(func=cmd_mail)
