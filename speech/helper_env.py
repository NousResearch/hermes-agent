"""Environment for the media tools Hermes runs on audio and video files."""

from __future__ import annotations


def media_helper_env() -> dict[str, str]:
    """Child environment for ffmpeg, ffprobe and afconvert: everything they need, no Hermes credentials.

    They decode files that senders and providers supply and never call a provider. An environment
    that cannot be built is an ``OSError``, like a tool that cannot start: callers take their
    no-tool path and never fall back to the full environment.
    """
    try:
        # Imported here: terminal_backends.local loads the config stack, and the audio modules
        # that call this are imported by the CLI at startup.
        from terminal_backends.local import hermes_subprocess_env

        return hermes_subprocess_env()
    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- raised again; a config backend outage is a SystemExit
        raise OSError(f"no environment for the media tool: {type(exc).__name__}: {exc}") from exc
