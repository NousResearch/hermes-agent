"""``hermes desktop --draft-file``: hand the app a local draft to show unsent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

LAUNCH_DRAFT_MAX_BYTES = 32 * 1024  # mirrors apps/desktop/electron/launch-draft.ts


def launch_draft_args(args: argparse.Namespace) -> list[str]:
    """Electron flags for ``--draft-file`` / ``--draft-source``, checked up front.

    The app reads and caps the file itself; checking here turns a typo or an
    oversized file into an immediate CLI error instead of a notice in a window.
    The path is made absolute because Electron runs from another directory.
    """
    raw = getattr(args, "draft_file", None)
    if not raw:
        if getattr(args, "draft_source", None):
            print("✗ --draft-source needs --draft-file.")
            sys.exit(2)
        return []
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        print(f"✗ Draft file not found: {path}")
        sys.exit(2)
    size = path.stat().st_size
    if size > LAUNCH_DRAFT_MAX_BYTES:
        print(f"✗ Draft file is {size} bytes; the limit is {LAUNCH_DRAFT_MAX_BYTES} bytes ({LAUNCH_DRAFT_MAX_BYTES // 1024} KB).")
        sys.exit(2)
    flags = [f"--draft-file={path}"]
    source = getattr(args, "draft_source", None)
    if source:
        flags.append(f"--draft-source={source}")
    return flags
