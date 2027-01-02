"""``@<path>`` import lines in a ``.hermes.md`` / ``HERMES.md``."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Optional

# A line that is exactly ``@<path>`` (no leading whitespace), Claude Code's CLAUDE.md import syntax.
_IMPORT_LINE_RE = re.compile(r"^@(\S.*?)\s*$")


def expand_imports(content: str, base_dir: Path, read: Callable[[Path], Optional[str]]) -> str:
    """Replace each ``@<path>`` line with that file's body, ONE level deep.

    *path* is relative to *base_dir* (the HERMES.md directory), or absolute (``~`` expands). *read* answers
    the target's scanned body, "" when it is missing or empty, or None when the prompt builder refuses it
    (outside the project, or deny-listed): the last two leave a one-line notice instead of a silent hole.
    ``@`` lines inside an imported file stay literal pointers, so the prompt is bounded by the lines written
    here. *read* scans each import on its own, so one flagged file is blocked without blocking the rest; the
    caller still scans and caps the whole result.
    """
    out: list[str] = []
    for line in content.splitlines():
        match = _IMPORT_LINE_RE.match(line)
        if not match:
            out.append(line)
            continue
        name = match.group(1)
        body = read(base_dir / Path(os.path.expanduser(name)))  # an absolute target replaces base_dir
        if body is None:
            out.append(f"[HERMES.md import refused (outside the project or deny-listed): {name}]")
        elif not body:
            out.append(f"[HERMES.md import missing or empty: {name}]")
        else:
            out.append(f"### Imported: {name}\n\n{body}\n")
    return "\n".join(out)
