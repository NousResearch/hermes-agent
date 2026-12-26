"""Resolve an operator-configured preview upload. No model-supplied paths or bytes."""

import base64
import mimetypes
import os
import stat
from urllib.parse import urlsplit

from hermes_constants import get_hermes_home

MAX_BYTES = 512 * 1024


def _grants():
    from hermes_cli.config import load_config_readonly

    return load_config_readonly().get("preview_uploads", {})


def resolve_upload(alias: str) -> dict:
    """Bind a single profile-local file to an exact HTTPS page and input."""
    grants = _grants()
    grant = grants.get(alias) if isinstance(grants, dict) else None
    if not isinstance(grant, dict):
        raise ValueError
    name, url, selector = (grant.get(k) for k in ("file", "url", "selector"))
    if not all(isinstance(x, str) and x.strip() for x in (name, url, selector)):
        raise ValueError
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError
    if name in (".", "..") or any(c in name for c in "/\\:"):
        raise ValueError
    folder = get_hermes_home() / "preview-uploads"
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags | getattr(os, "O_BINARY", 0)), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError
        data = stream.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError
    return {
        "name": name,
        "url": url,
        "selector": selector,
        "mime": mimetypes.guess_type(name)[0] or "application/octet-stream",
        "data": base64.b64encode(data).decode("ascii"),
    }
