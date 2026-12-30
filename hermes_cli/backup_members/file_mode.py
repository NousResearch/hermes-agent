"""The permission bits a restored file gets."""

from __future__ import annotations

import stat


def restored_file_mode(kept: int | None, new_file_mode: int | None, archive_mode: int) -> int | None:
    """*kept* is the mode of the file being replaced, None when there is none; *archive_mode* the member's."""
    if kept is None:
        if new_file_mode is None:
            return None
        # A fresh home would otherwise lose +x on every script (systemd units
        # then fail 203/EXEC).  Only the execute bits come from the archive,
        # and only where the umask lets the matching read bit through; never
        # setuid/setgid/sticky, for the reason below.
        return new_file_mode | (archive_mode & 0o111 & (new_file_mode >> 2))
    # Deliberately NOT a faithful mode copy: setuid/setgid are dropped.
    # *kept* has all twelve bits of ``stat.S_IMODE``, and the content
    # replacing this file comes from the archive.
    # Carrying the elevated bits across would let archive-controlled bytes
    # take over an existing setuid/setgid file, so ``hermes import`` would
    # hand whoever produced the zip the identity that file runs as.  Nothing
    # constrains that to Hermes' own state either: the ``_external/`` branch
    # of ``run_import`` publishes members under ``$HOME`` (provider paths).  The
    # sticky bit is kept — it is inert on a regular file.
    return kept & ~(stat.S_ISUID | stat.S_ISGID)
