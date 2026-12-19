"""macOS: run the user's browser for a real-profile session from a Hermes-owned clone of its app bundle.

LaunchServices tells running apps apart by bundle path. A headless browser started from
``/Applications/Google Chrome.app`` therefore counts as the user's running Chrome: a Dock click or
``open -a`` activates that windowless process and opens nothing (#108387). The same bundle at another path
is another running app. The clone is byte-identical, so the vendor's signature, and with it the Keychain
access the copied cookies need, still holds.
"""

from __future__ import annotations

import ctypes
import errno
import logging
import os
import plistlib
import shutil
import sys
from pathlib import Path

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


def _clones_root() -> Path:
    # Inside the snapshot store: owner-only, out of backups, deleted when consent is turned off.
    return get_hermes_home() / "browser-profile" / "apps"


def _clone_tree(src: Path, dst: Path) -> None:
    """clonefile(2): copy-on-write and atomic, so ``dst`` is a whole bundle or absent. Raises ``OSError`` where
    the volume cannot clone, rather than fall back to a byte copy of an app of more than 1 GB."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.clonefile(os.fsencode(src), os.fsencode(dst), ctypes.c_uint32(0)) != 0:
        code = ctypes.get_errno()
        if code != errno.EEXIST:  # another Hermes process cloned this version first
            raise OSError(code, os.strerror(code), str(dst))


def isolated_binary(binary: str) -> str:
    """``binary`` inside a clone of its app bundle, made once per browser version; ``binary`` itself off macOS or
    when it can't be cloned (the session still works, with the Dock collision)."""
    if sys.platform != "darwin":
        return binary
    app = next((p for p in Path(binary).parents if p.suffix == ".app"), None)
    if app is None:
        return binary
    try:
        with open(app / "Contents" / "Info.plist", "rb") as fh:
            version = str(plistlib.load(fh)["CFBundleShortVersionString"])
        clone = _clones_root() / f"{app.stem}-{version}" / app.name
        if not clone.is_dir():
            clone.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            _clone_tree(app, clone)
    except (OSError, KeyError, plistlib.InvalidFileException) as exc:
        logger.warning("real-profile: could not clone %s, so opening it from the Dock may do nothing while "
                       "Hermes browses: %s", app, exc)
        return binary
    return str(clone / Path(binary).relative_to(app))


def prune_clones(binary: str) -> None:
    """Delete every clone but the one holding ``binary`` (a browser update leaves the old version's behind). Call
    only while no real-profile browser of this home runs."""
    root = _clones_root()
    if root not in Path(binary).parents:
        return
    keep = Path(binary).relative_to(root).parts[0]
    for entry in root.iterdir():
        if entry.name != keep:
            shutil.rmtree(entry, ignore_errors=True)
