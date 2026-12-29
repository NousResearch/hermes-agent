"""AMR-NB voice transcode helpers for AMR-only voice platforms (WeCom).

Lives outside ``gateway/platforms/base.py`` because that file is at its code-health
FILE_LINES cap; the audio delivery and TTS layers import from here. Mirrors
``transcode_to_ogg_opus``: best-effort ffmpeg, never raises, and the caller keeps
the source file when the transcode fails."""

import contextlib
import logging
import os
import shutil
import subprocess
import tempfile

logger = logging.getLogger(__name__)

AMR_MAGIC = b"#!AMR\n"


def looks_like_amr(path: str) -> bool:
    """True when the file starts with the ``#!AMR`` magic: real AMR bytes, not a renamed
    MP3/WAV (command providers occasionally write those under an ``.amr`` name, and an
    Opus/MP3 payload in an ``.amr`` container is unplayable on the device)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(6).startswith(AMR_MAGIC)
    except OSError:
        return False


def transcode_to_amr(path: str, *, timeout: int = 60, output_path: str | None = None) -> str | None:
    """Best-effort ffmpeg transcode to AMR-NB (8 kHz mono, 12.2k) for AMR-only voice
    platforms (e.g. WeCom): the written ``.amr`` path (a NEW temp file unless
    ``output_path`` is given; caller cleans up), or None when ffmpeg is missing/fails.
    Requires an ffmpeg built with the ``libopencore_amrnb`` ENCODER - decoder-only builds
    (macOS Homebrew, the bundled macOS ffmpeg) return None and the caller degrades to a
    file attachment. ``output_path`` may equal ``path`` (in-place); the encode goes through
    a sidecar so a failed run never truncates the source."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    if output_path is None:
        fd, amr_path = tempfile.mkstemp(prefix="voice_transcode_", suffix=".amr")
        os.close(fd)
    else:
        amr_path = output_path
    in_place = os.path.abspath(str(path)) == os.path.abspath(amr_path)
    work_path = amr_path + ".tmp.amr" if in_place else amr_path
    try:
        result = subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(path),
             "-acodec", "libopencore_amrnb", "-ar", "8000", "-ac", "1", "-b:a", "12.2k",
             "-f", "amr", work_path],
            capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, check=False)
        if result.returncode == 0 and os.path.getsize(work_path) > 0:
            if in_place:
                os.replace(work_path, amr_path)
            return amr_path
        logger.warning("ffmpeg AMR transcode of %s failed (returncode=%s): %s", path,
                       result.returncode, (result.stderr or b"").decode("utf-8", errors="replace")[:500])
    except Exception:
        logger.warning("voice transcode to AMR failed for %s", path, exc_info=True)
    with contextlib.suppress(OSError):
        os.unlink(work_path)
    return None
