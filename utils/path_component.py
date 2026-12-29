"""Whether one value may become a single path component (a file or directory name)."""

from pathlib import Path


def safe_path_component(value: object, *, what: str = "path component") -> str:
    """*value* as one path component, stripped; ValueError when it could name anything but a direct
    child: empty, a separator, a drive, control characters, over 255 characters, or only dots and
    spaces (Windows drops trailing ones, so ``".. ."`` is ``..`` there). ``what`` names it in the error."""
    text = str(value or "").strip()
    if (
        not text.strip(" .") or "/" in text or "\\" in text or Path(text).drive
        or len(text) > 255 or any(ord(c) < 32 or ord(c) == 127 for c in text)
    ):
        raise ValueError(f"Invalid {what}: {str(value)[:120]!r}")
    return text
