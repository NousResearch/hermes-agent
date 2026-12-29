#!/usr/bin/env python3
"""Record a HAR file while driving a website with Playwright.

Usage:
  python3 har_capture.py <url> <output.har> [--wait SECONDS] \
      [--action "fill:SELECTOR:TEXT"] [--action "press:SELECTOR:KEY"] \
      [--action "click:SELECTOR"] [--action "goto:URL"] [--action "sleep:SECONDS"]

Actions run in order after page load. The HAR embeds request/response bodies
(record_har_content='embed') so derived clients can see payload shapes.

NOTE: a failing action raises before the HAR is flushed -- you get no file.
Fix the selector (try --headed to watch) and rerun.
"""
import argparse
import contextlib
import os
import stat
import sys
import time

from playwright.sync_api import sync_playwright


def _owner_only(path: str) -> None:
    """Drop group/other access from an existing HAR file. The owner's own bits stay, so a file
    made read-only on purpose still refuses the write; another user's file is left as it is."""
    if os.path.isfile(path):
        with contextlib.suppress(PermissionError):
            os.chmod(path, stat.S_IMODE(os.stat(path).st_mode) & 0o700)


def run_action(page, spec: str) -> None:
    parts = spec.split(":", 2)
    kind = parts[0]
    if kind == "fill":
        page.fill(parts[1], parts[2])
    elif kind == "press":
        page.press(parts[1], parts[2])
    elif kind == "click":
        page.click(parts[1])
    elif kind == "goto":
        page.goto(parts[1] + (":" + parts[2] if len(parts) > 2 else ""))
    elif kind == "sleep":
        time.sleep(float(parts[1]))
    else:
        raise ValueError(f"unknown action: {spec}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("har_path")
    ap.add_argument("--wait", type=float, default=3.0,
                    help="seconds to idle at the end so late XHRs land in the HAR")
    ap.add_argument("--action", action="append", default=[],
                    help="fill:SEL:TEXT | press:SEL:KEY | click:SEL | goto:URL | sleep:SECS")
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args()

    # A HAR holds live cookies and tokens. The browser driver writes it and inherits this
    # mask, so the file it creates is not readable by other users.
    os.umask(0o077)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chromium", headless=not args.headed)
        context = browser.new_context(
            record_har_path=args.har_path,
            record_har_content="embed",  # keep response bodies in the HAR
        )
        page = context.new_page()
        page.goto(args.url, wait_until="domcontentloaded")
        for spec in args.action:
            run_action(page, spec)
            try:
                page.wait_for_load_state("networkidle", timeout=15000)
            except Exception:
                pass  # some pages never fully idle; the trailing --wait covers it
        time.sleep(args.wait)
        context.close()  # flushes the HAR
        _owner_only(args.har_path)  # a file that was already there, or a folder whose ACL beats the mask
        browser.close()
    print(f"HAR written: {args.har_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
