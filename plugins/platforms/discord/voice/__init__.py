"""Discord voice reception helpers.

Modules: ``speaker`` (who an unmapped voice SSRC belongs to when Discord has not sent
SPEAKING for it: the per-packet roster decision and how it folds into a buffer).
"""

from plugins.platforms.discord.voice.speaker import note_packet_speaker, packet_speaker

__all__ = ["note_packet_speaker", "packet_speaker"]
