"""Voice mode shared by the CLI, TUI and desktop app.

- ``mode``: push-to-talk capture and playback.
- ``live``: GPT-Live session logic and the voice chat mode / readiness resolvers.
- ``gemini_live``: Gemini Live engine (ephemeral-token minting, locked setup, capabilities).
- ``client_config``: the resolver behind ``/api/audio/voice-config``.
"""
