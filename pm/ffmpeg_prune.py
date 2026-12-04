"""Prune non-runtime docs and SDK build files from staged BtbN FFmpeg trees."""
from __future__ import annotations

from pathlib import Path

from pm.filesystem import remove_tree, retry_held

_BTBN_TARGETS = frozenset({"win32-x64", "win32-arm64", "linux-x64", "linux-arm64"})
_PRUNE_DIRS = ("doc", "man", "include", "lib/pkgconfig")
_WIN_DEV_LIB_SUFFIXES = (".lib", ".def", ".dll.a")


def prune_btbn_ffmpeg(staged: Path, target: str) -> None:
    """Drop docs, headers, and link-only artifacts while keeping binaries, shared libs, presets, and LICENSE.txt."""
    if target not in _BTBN_TARGETS:
        return
    for rel in _PRUNE_DIRS:
        path = staged / rel
        if path.is_dir() and not path.is_symlink():
            retry_held(lambda p=path: remove_tree(p))
    lib_dir = staged / "lib"
    if not lib_dir.is_dir() or lib_dir.is_symlink():
        return
    is_win = target.startswith("win32")
    for item in list(lib_dir.iterdir()):
        if is_win and not item.is_dir() and item.name.lower().endswith(_WIN_DEV_LIB_SUFFIXES):
            retry_held(lambda p=item: p.unlink(missing_ok=True))
        elif not is_win and item.is_symlink() and item.name.endswith(".so"):
            # Unversioned *.so links are link-time only; DT_NEEDED resolves SONAME *.so.<major>.
            retry_held(lambda p=item: p.unlink(missing_ok=True))
    if not any(lib_dir.iterdir()):
        retry_held(lib_dir.rmdir)
