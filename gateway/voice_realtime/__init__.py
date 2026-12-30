"""Grok Voice (live speech-to-speech) hand-offs in the gateway, for Discord voice channels.

- ``calls``: ``GrokVoiceCalls``, the per-guild live sessions the gateway injects into an adapter
  that offers a ``voice_call_transport`` (wake-name gate, transcript attribution, fallback note).
- ``mixin``: ``GatewayVoiceRealtimeMixin``, the ``GatewayRunner`` methods that own each
  (profile, guild) hand-off controller and the speaker-ownership checks.
- ``bridge``: ``DiscordVoiceTurnRunner``, which turns a hand-off into a gateway turn.
"""
