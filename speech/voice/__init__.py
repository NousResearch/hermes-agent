"""Voice mode shared by the CLI, TUI and desktop app.

- ``mode``: push-to-talk capture and playback.
- ``live_engines``: the live (speech-to-speech) engine table, ``auto`` resolution, status and sessions.
- ``live_policy``: the persona, delegation policy, hand-off tools and greeting every live engine shares.
- ``live`` / ``grok_live`` / ``gemini_live`` / ``elevenlabs_live`` / ``openrouter_live``: the GPT-Live, Grok Voice, Gemini Live,
  ElevenLabs Realtime and OpenRouter Realtime engines.
- ``client_config``: the resolver behind ``/api/audio/voice-config``.
- ``grok_live_client``: the Python client of Grok Voice for the CLI and Discord voice channels.
- ``live_delegation``: live-voice hand-offs to Hermes turns for those Python surfaces.
- ``wake_gate``: the wake-name gate for shared voice channels.
"""
