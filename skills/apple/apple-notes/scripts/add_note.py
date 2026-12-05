#!/usr/bin/env python3
"""Create an Apple Note without $EDITOR or a TTY.

`memo notes -a` opens $EDITOR, so an agent running headless (gateway, cron)
cannot use it. This helper calls Notes.app through osascript instead. The
AppleScript below is a constant: the folder and the note HTML are passed as
osascript arguments (`on run argv`), so user text is never spliced into script
source.

    python3 add_note.py --title "Groceries" --body "milk, eggs" [--folder Notes]
    python3 add_note.py --title "Draft" --body-file draft.txt
"""
from __future__ import annotations

import argparse
import html
import subprocess
import sys
from pathlib import Path

SCRIPT = """on run argv
    set folderName to item 1 of argv
    set noteBody to item 2 of argv
    tell application "Notes"
        if folderName is "" then
            make new note with properties {body:noteBody}
        else
            make new note at folder folderName with properties {body:noteBody}
        end if
    end tell
end run"""


def note_html(title: str, body: str) -> str:
    """Notes.app uses the first line of the body as the note title."""
    lines = "".join(f"<div>{html.escape(line) or '<br>'}</div>" for line in body.splitlines())
    return f"<div><h1>{html.escape(title)}</h1></div>{lines}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create an Apple Note non-interactively.")
    parser.add_argument("--title", required=True)
    parser.add_argument("--folder", default="", help="Notes folder name (default: the default folder)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--body", default="", help="Note text")
    group.add_argument("--body-file", help="UTF-8 text file with the note text")
    args = parser.parse_args(argv)

    try:
        body = Path(args.body_file).read_text(encoding="utf-8") if args.body_file else args.body
    except (OSError, UnicodeDecodeError) as exc:
        print(f"cannot read --body-file: {exc}", file=sys.stderr)
        return 1
    cmd = ["osascript", "-e", SCRIPT, args.folder, note_html(args.title, body)]
    try:
        result = subprocess.run(
            cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False
        )
    except FileNotFoundError:
        print("osascript not found: this helper needs macOS", file=sys.stderr)
        return 127
    except subprocess.TimeoutExpired:
        print("osascript timed out (is Notes.app waiting for an Automation prompt?)", file=sys.stderr)
        return 124
    except OSError as exc:  # e.g. E2BIG: the note is too large to pass as an argument
        print(f"cannot run osascript: {exc}", file=sys.stderr)
        return 1
    if result.returncode != 0:
        print(result.stderr.strip() or "osascript failed", file=sys.stderr)
        return result.returncode
    print(f"Created note {args.title!r}" + (f" in folder {args.folder!r}" if args.folder else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
