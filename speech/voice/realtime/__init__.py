"""xAI realtime speech-to-speech voice (``wss://api.x.ai/v1/realtime``).

- ``config``: the ``voice.realtime`` settings, tool schemas and the ``session.update`` payload.
  Cheap to import: surfaces that only mint a token (the TUI gateway) import it alone.
- ``session``: the live session: mic → socket → server VAD → transcripts, and the supervisor
  brain's speech playback and ``consult_hermes`` / ``steer_hermes`` calls.
"""
