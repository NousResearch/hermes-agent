"""Voice mode shared by the CLI, TUI and desktop app.

- ``mode``: push-to-talk capture and playback.
- ``live_engines``: the live (speech-to-speech) engine table, ``auto`` resolution, status and sessions.
- ``live_policy``: the persona, delegation policy, hand-off tools and greeting every live engine shares.
- ``live`` / ``grok_live`` / ``gemini_live``: the GPT-Live, Grok Voice and Gemini Live engines.
- ``client_config``: the resolver behind ``/api/audio/voice-config``.
- ``realtime/``: xAI realtime speech-to-speech voice (settings and the live session).
- ``wake_gate``: the wake-name gate for shared voice channels.
"""
