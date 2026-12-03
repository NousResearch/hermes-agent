"""Voice defaults shared by configuration loaders and the gateway."""

VOICE_DEFAULTS = {
    # How the Desktop voice conversation is wired (speech/voice/live_engines.py):
    #   auto        — the first live engine below whose key resolves for this profile
    #                 (gpt-live, then grok-live, then gemini-live), else chained
    #   chained     — STT → Hermes turn → TTS (the stt.* / tts.* providers below)
    #   gpt-live    — OpenAI GPT-Live speech-to-speech over WebRTC; a ChatGPT sign-in (the plan's
    #                 voice allowance) or an OpenAI API key ($0.05/min voice layer billing)
    #   grok-live   — xAI Grok Voice speech-to-speech over WebSocket; a SuperGrok / X Premium+
    #                 sign-in or an xAI API key
    #   gemini-live — Google Gemini Live speech-to-speech over WebSocket; needs a Gemini API key
    #                 (no Google plan covers Live)
    # A live engine answers small talk, general knowledge and arithmetic itself and hands real
    # work (tools, files, accounts, current information) to Hermes, which answers with the model
    # and tools you have selected. Existing configs keep "chained" (config migration v58).
    "voice_chat_mode": "auto",
    # The live voice greets you ("Hey, what can I do?") as soon as a call connects.
    "greeting": True,
    "gpt_live": {
        # Which credential GPT-Live runs on (speech/voice/live_auth.py):
        #   auto         — your ChatGPT sign-in first, then the OpenAI API key when the plan
        #                  refuses the call or its voice allowance is used up
        #   subscription — the ChatGPT sign-in only (hermes auth add openai-codex)
        #   api_key      — the OpenAI API key only
        "auth": "auto",
        "model": "gpt-live-1",
        "voice": "cedar",  # cedar | marin | quartz | ripple | vesper | willow | stone | gleam | meridian | ...
        # Extra sentences appended to the live model's conversation persona (tone, pacing, language).
        "instructions": "",
        # optional "api_key" / "base_url" keys override the OpenAI audio credentials for this mode only
    },
    "grok_live": {
        # auto (your SuperGrok / X Premium+ sign-in first, then the xAI API key when the plan
        # refuses or its allowance is used up) | subscription (hermes auth add xai-oauth) | api_key
        "auth": "auto",
        "model": "grok-voice-latest",
        "voice": "ara",  # ara | eve | rex | sal | leo
        # Extra sentences appended to the Grok Voice persona (tone, pacing, language).
        "instructions": "",
        # optional "api_key" overrides XAI_API_KEY / the xAI OAuth login for this mode only
    },
    "gemini_live": {
        "model": "gemini-3.8-live",
        "voice": "Kore",  # Kore | Laomedeia | Puck | Charon | Fenrir | Aoede | Zephyr | ...
        # Extra sentences appended to the Gemini Live voice persona (tone, pacing, language).
        "instructions": "",
        # Let Gemini ground answers with its own Google Search instead of asking Hermes.
        "google_search": False,
        "turn_detection": "balanced",  # patient | balanced | snappy
        # optional "api_key" key overrides GEMINI_API_KEY / GOOGLE_API_KEY
    },
    "record_key": "ctrl+b",
    "submit_mode": "direct",  # TUI: direct submits immediately; draft = editable transcript
    "max_recording_seconds": 120,
    "auto_tts": False,
    "auto_tts_mode": "all",  # all (legacy) | voice_only (audio only after voice input)
    # Desktop remote clients call STT/TTS providers DIRECTLY (config + key fetched over
    # authenticated REST at session start) instead of relaying via the gateway.
    "client_direct": True,
    # Brief, speakable reply guidance on spoken voice turns (agent/voice_turn_route.py).
    "concise_responses": True,
    # Your own words for every voice conversation (language, tone, pace): added to each spoken turn
    # (chained mode) and to the GPT-Live persona. Typed turns never see them.
    "instructions": "",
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
    # Desktop Voice Chat live STT (/api/audio/transcribe-stream while the user speaks):
    #   auto — Voice Chat streams whenever the STT provider has a live wire (openai, xai,
    #          elevenlabs, streaming plugins); dictation follows stt.streaming
    #   on   — Voice Chat AND dictation stream; off — Voice Chat transcribes the recorded clip
    "streaming_stt": "auto",
    # Desktop Voice Chat end-of-turn hold (ms) while streaming STT: endpoint_ms once the live
    # transcript reads as finished (sentence punctuation, a question or command), up to
    # endpoint_max_ms while it trails off ("and", "um", "the"). A changed silence_duration wins.
    "endpoint_ms": 600,
    "endpoint_max_ms": 1400,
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
