"""Discord voice reception helpers.

Modules: ``receiver`` (``VoiceReceiver``: RTP capture, NaCl + DAVE decrypt, per-SSRC Opus decode,
silence-delimited utterances, PCM to WAV); ``speaker`` (who an unmapped voice SSRC belongs to when
Discord has not sent SPEAKING for it: the per-packet roster decision and how it folds into a buffer).
"""

from plugins.platforms.discord.voice.receiver import VoiceReceiver
from plugins.platforms.discord.voice.speaker import note_packet_speaker, packet_speaker

__all__ = ["VoiceReceiver", "note_packet_speaker", "packet_speaker"]
