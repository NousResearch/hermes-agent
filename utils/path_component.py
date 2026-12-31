"""One value turned into a single path component (a file or directory name)."""

import hashlib
import os
import sys
from pathlib import Path


def _length(name: str) -> int:
    """*name* in the unit this host limits to 255: UTF-16 units on Windows and macOS, else bytes. Raises
    UnicodeEncodeError for a name the host cannot store (a lone surrogate, which JSON can carry)."""
    size = len(os.fsencode(name))
    return len(name.encode("utf-16-le", "surrogatepass")) // 2 if sys.platform in {"win32", "darwin"} else size


def path_component(value: object, *, suffix: str = "") -> str:
    """The name to store *value* under: itself, stripped, when this host can hold it as a direct child,
    else ``unknown-<digest>``. Never empty, never another directory, and the same value always gets the
    same name, so whoever wrote a file and whoever looks for it agree. *suffix* is what the caller appends
    to the name; it counts towards the length limit."""
    text = str(value or "").strip()
    try:
        usable = not (
            text in {"", ".", ".."} or "/" in text or "\\" in text or "\0" in text or Path(text).drive
            or _length(text + suffix) > 255
        )
    except UnicodeEncodeError:
        usable = False
    if usable and os.name == "nt":  # Windows drops trailing dots and spaces ("..." is the parent itself)
        usable = bool(text.strip(" .")) and not any(ord(c) < 32 or c in '<>:"|?*' for c in text)
    return text if usable else f"unknown-{hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()[:12]}"
