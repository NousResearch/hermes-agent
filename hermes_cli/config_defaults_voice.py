"""Voice defaults shared by configuration loaders and the gateway."""

VOICE_DEFAULTS = {
    # How the Desktop voice conversation is wired:
    #   chained  — STT → Hermes turn → TTS (the stt.* / tts.* providers below)
    #   gpt-live — one full-duplex voice model (OpenAI GPT-Live) owns the mic and speaker and
    #              DELEGATES every real request to Hermes (any model / provider you have
    #              selected); needs an OpenAI API key. $0.05/min voice layer billing.
    "voice_chat_mode": "chained",
    "gpt_live": {
        "model": "gpt-live-1",
        "voice": "marin",  # marin | quartz | ripple | vesper | willow | stone | gleam | meridian | ...
        # Extra sentences appended to the live model's conversation persona (tone, pacing, language).
        "instructions": "",
        # optional "api_key" / "base_url" keys override the OpenAI audio credentials for this mode only
    },
    "record_key": "ctrl+b",
    "submit_mode": "direct",  # TUI: direct submits immediately; draft = editable transcript
    "max_recording_seconds": 120,
    "auto_tts": False,
    "auto_tts_mode": "all",  # all (legacy) | voice_only (audio only after voice input)
    # Desktop remote clients call STT/TTS providers DIRECTLY (config + key fetched over
    # authenticated REST at session start) instead of relaying via the gateway.
    "client_direct": True,
    "beep_enabled": True,  # record start/stop beeps in CLI voice mode
    "beep_volume": 0.3,  # beep amplitude multiplier, 0.0-1.0
    "thinking_sound": True,  # ambient bubble sound while the agent works (volume = beep_volume)
    "silence_threshold": 200,  # RMS below this = silence (0-32767)
    "silence_duration": 3.0,  # seconds of silence before auto-stop
    "barge_in": True,  # interrupt the agent / stop TTS when the user starts talking
    # Trip suppression after TTS onset (mic stays live the whole turn).
    "barge_in_grace_seconds": 0.5,
    # Speech trigger = quiet-room floor x this (floor calibrated BEFORE playback).
    "barge_in_threshold_multiplier": 3.0,
    # Saying EXACTLY one of these (case-insensitive, punctuation ignored) ends the voice chat
    # instead of going to the agent. [] disables.
    "stop_phrases": ["stop"],
    # Realtime voice backend — xAI Grok S2S WebSocket. Two brains (see
    # "brain" below): "supervisor" (default) lets grok-voice chat and
    # delegate real work to the agent; "ears" keeps the agent as the only
    # brain (server VAD + transcription; replies via the normal TTS
    # pipeline). Needs xAI credentials. When enabled, /voice on listens
    # continuously (record key pauses/resumes). On/off keys read a quoted
    # "false"/"no"/"0" as off (speech.voice.realtime.config).
    "realtime": {
        "enabled": False,
        "model": "grok-voice-latest",
        # Realtime WebSocket endpoint. Browser surfaces mint their
        # ephemeral token at the matching https://.../client_secrets, so
        # a proxy/self-hosted URL keeps every surface coherent.
        "url": "wss://api.x.ai/v1/realtime",
        # "supervisor" (default): grok-voice chats instantly and delegates
        #   real work to Hermes via a consult tool (chat-supervisor
        #   pattern); grok speaks its own replies and the consult summaries.
        # "ears": every utterance becomes a Hermes turn; replies speak via
        #   the normal TTS pipeline (grok is muted). CLI and Discord only —
        #   desktop/dashboard realtime is always supervisor.
        "brain": "supervisor",
        "voice": "eve",                 # supervisor speech voice (S2S roster)
        "narrate_progress": False,      # CLI/Discord opt-in: speak tool-progress lines during consults
        "instructions": "",             # extra lines appended to the supervisor prompt
        # Supervisor mic policy while speech plays: false (default) mutes
        # the mic so open speakers can't feed the assistant its own voice;
        # true keeps it hot for voice barge-in (wear headphones).
        "full_duplex": False,
        # Server VAD tuning; null = server default (threshold 0.85,
        # prefix padding 333 ms). Out-of-range values keep the default.
        "vad_threshold": None,          # (0, 1]; higher = needs louder speech
        "vad_silence_ms": None,         # silence that ends the turn
        "vad_prefix_padding_ms": None,  # audio kept before speech onset
        "language_hint": "",            # BCP-47 transcription bias; "" = auto
        "keyterms": [],                 # vocabulary bias (max 100 terms, 50 chars each)
        # CLI/TUI: auto-pause after this many silent seconds — a hot mic
        # streams billable audio. 0 disables.
        "idle_pause_seconds": 120,
        # Also use the realtime backend in Discord voice channels (the
        # gateway must be running and the bot joined via /voice join).
        # The supervisor brain then converses instantly in the VC and
        # delegates work to Hermes; the ears brain swaps the classic
        # silence-detection + Whisper pipeline for server-side VAD +
        # streaming transcription.
        "discord": False,
        # Discord crowded-room gate: with the wake gate active an
        # utterance must start or end with a wake name (the bot's name,
        # "Hermes", or wake_names) or it is ignored. "auto" activates
        # the gate only while 2+ humans are in the VC; true/false force.
        "require_wake_name": "auto",
        "wake_names": [],               # extra 1-2 word names (max 16)
        # Also post supervisor consult replies to the bound Discord text
        # channel. Default is voice-only; session history keeps the text.
        "discord_text_mirror": False,
    },
}
