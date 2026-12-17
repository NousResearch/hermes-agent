"""``hermes browser`` subcommand parser."""

from __future__ import annotations

import argparse
import sys


def _run_decisions(args) -> int:
    """``hermes browser decisions``: print (or ``--clear``) this profile's browser decision log."""
    import json
    import time

    from browser import decision_log

    if args.clear:
        print("✓ Decision log cleared." if decision_log.clear() else "Nothing to clear.")
        return 0
    entries = decision_log.read_entries()
    if args.json:
        for entry in entries:
            print(json.dumps(entry, sort_keys=True))
        return 0
    if not entries:
        state = "on" if decision_log.enabled() else "off (set browser.decision_log: true to record)"
        print(f"No browser decisions recorded in the last 30 days. Logging is {state}.")
        return 0
    for entry in entries:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(entry.get("ts", 0)))
        reason = f"  ({entry['reason']})" if entry.get("reason") else ""
        print(f"{when}  {entry.get('decision', '?'):<7}  {entry.get('host', '?')}{reason}")
    return 0


def build_browser_parser(subparsers) -> None:
    """Attach the ``browser`` subcommand to ``subparsers``."""
    browser_parser = subparsers.add_parser(
        "browser", help="Browser helpers (close a browser locking its profile, show the decision log)",
        description="Helpers for real-profile browsing (browser.use_real_profile). "
            "close-profile terminates the browser process tree holding your "
            "default profile so Hermes can copy it — DESTRUCTIVE (unsaved tabs "
            "in that browser are lost). The agent runs this only after you "
            "approve closing the browser.")
    browser_subparsers = browser_parser.add_subparsers(dest="browser_action")
    browser_close = browser_subparsers.add_parser(
        "close-profile",
        help="Close the browser locking your real profile (asks nothing — "
             "run only with the user's explicit OK; loses unsaved tabs)")
    browser_close.add_argument(
        "--browser",
        help="Override detected default browser (chrome/edge/brave/brave-origin/chromium)")

    browser_decisions = browser_subparsers.add_parser(
        "decisions",
        help="Show which sites the agent's browser opened or refused (needs browser.decision_log: true)")
    browser_decisions.add_argument("--clear", action="store_true", help="Delete the decision log")
    browser_decisions.add_argument("--json", action="store_true", help="One JSON object per line")

    # Desktop-only plumbing (help hidden): Electron main reads the real-profile browser's cookies through it
    # to sign the in-app browser in (hermes_cli/browser_preview_signins.py).
    browser_export = browser_subparsers.add_parser("export-signins", help=argparse.SUPPRESS)
    browser_export.add_argument("--json", action="store_true")

    def _dispatch_browser(_args):
        from hermes_cli.browser_connect import (
            UNSUPPORTED_CHANNEL, close_browser_holding_profile, detect_default_chromium,
            real_profile_data_dir)

        action = getattr(_args, "browser_action", None)
        if action == "export-signins":
            from hermes_cli.browser_preview_signins import run_export_signins
            return run_export_signins(_args)
        if action == "decisions":
            return _run_decisions(_args)
        if action != "close-profile":
            browser_parser.print_help()
            return 2
        browser = getattr(_args, "browser", None) or detect_default_chromium()
        if not browser or browser == UNSUPPORTED_CHANNEL:
            print("✗ No supported Chromium default browser detected.", file=sys.stderr)
            return 1
        src = real_profile_data_dir(browser)
        if not src:
            print(f"✗ Could not resolve the {browser} profile directory.", file=sys.stderr)
            return 1
        closed, msg = close_browser_holding_profile(src)
        if closed:
            print(f"✓ {msg}")
            return 0
        print(f"✗ {msg}", file=sys.stderr)
        return 1

    browser_parser.set_defaults(func=_dispatch_browser)
