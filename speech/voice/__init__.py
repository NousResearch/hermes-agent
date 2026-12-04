"""Voice mode shared by the CLI, TUI and desktop app.

- ``mode``: push-to-talk capture and playback.
- ``live``: live voice session logic.
- ``client_config``: the resolver behind ``/api/audio/voice-config``.
- ``realtime/``: xAI realtime speech-to-speech voice (settings and the live session).
- ``wake_gate``: the wake-name gate for shared voice channels.
"""
