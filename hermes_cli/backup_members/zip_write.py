"""Add one file to an archive."""

from __future__ import annotations

import zipfile
from pathlib import Path

from hermes_cli.backup_members.sandbox import SandboxLocation, add_sandbox_file


def _discard_failed_zip_members(zf: zipfile.ZipFile, filelist_len: int) -> None:
    """Drop the member(s) created by a failed write, both from the central directory and the file.

    ZipFile.write finalizes its destination member while unwinding a source-read
    failure, so the partial bytes can otherwise become a CRC-valid archive member.
    This runs immediately after that failed write, so the dropped bytes are the tail
    of the file: truncate at the first dropped local header and rewind start_dir so
    later members overwrite it. Leaving the bytes (with a valid local header) would
    still expose a ghost member to streaming readers. Rebuilding NameToInfo from the
    surviving file list also restores the previous entry when a duplicate name failed.
    """
    if len(zf.filelist) <= filelist_len:
        return
    offset = zf.filelist[filelist_len].header_offset
    zf.fp.seek(offset)
    zf.fp.truncate()
    zf.start_dir = offset
    del zf.filelist[filelist_len:]
    zf.NameToInfo.clear()
    zf.NameToInfo.update((info.filename, info) for info in zf.filelist)


def _write_zip_file(zf: zipfile.ZipFile, path: Path, arcname: str, sandbox: SandboxLocation | None = None) -> None:
    """Write one member while keeping a failed partial write out of the central directory."""
    filelist_len = len(zf.filelist)
    try:
        if sandbox:
            add_sandbox_file(zf, sandbox, arcname)
        else:
            zf.write(path, arcname=arcname)
    except Exception:
        _discard_failed_zip_members(zf, filelist_len)
        raise
