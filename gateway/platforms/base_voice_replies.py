"""Whether an adapter's replies are spoken: what the platform can deliver, and what it does by default."""


class VoiceReplies:
    # Replies can be delivered as voice. False (an agent peer, a text-only bridge) keeps every reply
    # text whatever ``voice.auto_tts`` or ``/voice`` say: A2A has no native send_voice, so a
    # synthesized reply failed delivery instead of the text arriving (#90103).
    supports_voice_replies: bool = True
    # Voice-first surface (a device with a speaker): replies are spoken by default instead of
    # following ``voice.auto_tts``; ``/voice off`` in a chat still wins.
    speaks_replies_by_default: bool = False
