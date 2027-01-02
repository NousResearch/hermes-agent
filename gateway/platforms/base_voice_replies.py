"""Whether an adapter's replies are spoken: what the platform can deliver, and what it does by default."""


class VoiceReplies:
    # Replies can be delivered as voice. False (an agent peer, a text-only bridge) keeps every reply
    # text whatever ``voice.auto_tts`` or ``/voice`` say: A2A has no native send_voice, so a
    # synthesized reply failed delivery instead of the text arriving (#90103).
    supports_voice_replies: bool = True
    # Voice-first surface (a device with a speaker): replies are spoken by default instead of
    # following ``voice.auto_tts``; ``/voice off`` in a chat still wins.
    speaks_replies_by_default: bool = False
    _auto_tts_default: bool
    _auto_tts_enabled_chats: set[str]
    _auto_tts_disabled_chats: set[str]

    def _should_auto_tts_for_chat(self, chat_id: str) -> bool:
        """Voice-incapable adapters never speak. Otherwise /voice on|tts wins over off, then voice.auto_tts (#16007)."""
        if self.supports_voice_replies is False:
            return False
        return chat_id in self._auto_tts_enabled_chats or (
            chat_id not in self._auto_tts_disabled_chats and bool(self._auto_tts_default))
