"""Grok Voice (live speech-to-speech) hand-offs in the gateway, for Discord voice channels.

- ``mixin``: ``GatewayVoiceRealtimeMixin``, the ``GatewayRunner`` methods that own each
  (profile, guild) hand-off controller and the speaker-ownership checks.
- ``bridge``: ``DiscordVoiceTurnRunner``, which turns a hand-off into a gateway turn.
"""
