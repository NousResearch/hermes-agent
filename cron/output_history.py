"""Chronological access to cron output documents."""

import stat
from pathlib import Path


def newest_outputs(directory: Path) -> list[tuple[int, Path]]:
    """Return (write time in ns, path) newest first, breaking ties by name.

    The filename holds profile wall time, which can go backwards. Like chained
    job context, use the file's mtime as the write instant. Restoring a backup
    must preserve mtimes to preserve that order.
    """
    outputs = []
    for path in directory.glob("*.md"):
        try:
            info = path.stat()
        except OSError:
            # Retention may have removed a file while a reader was listing it.
            continue
        if stat.S_ISREG(info.st_mode):
            outputs.append((info.st_mtime_ns, path))
    return sorted(outputs, reverse=True)
