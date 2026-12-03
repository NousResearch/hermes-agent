"""Realtime (xAI speech-to-speech) supervisor voice in the gateway.

- ``mixin``: ``GatewayVoiceRealtimeMixin``, the ``GatewayRunner`` methods that own each
  (profile, guild) supervisor controller and the speaker-ownership checks.
- ``bridge``: ``DiscordVoiceTurnRunner``, which turns a supervisor consult into a gateway turn.
"""
