"""Voice and text-to-speech (``tts:``) defaults shared by configuration loaders and the gateway."""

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
    # Desktop chained voice conversation: ask the model to open each spoken reply with a short
    # <spoken>…</spoken> block that is read aloud and hidden on screen, so the voice says
    # something brief and natural while the full written reply stays in the chat
    # (speech/voice/spoken_reply.py). CLI/TUI voice mode would show the block: Desktop only.
    "spoken_reply": False,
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
}

TTS_DEFAULTS = {
    # "edge" (free) | "elevenlabs" (premium) | "openai" | "xai" | "minimax" | "mistral" |
    # "gemini" | "deepinfra" | "neutts" (local) | "kittentts" (local) | "piper" (local)
    "provider": "edge",
    # A cloud engine that fails at runtime (quota, outage) retries the sentence once on this
    # named built-in, e.g. "edge" (free, no key). Configuration errors (ValueError) are not
    # retried. Empty string = disabled.
    "fallback_provider": "",
    # Seconds a local engine (Piper, KittenTTS) stays loaded after the last speech toggle
    # turns off, so a quick re-activation (wake word, voice-chat restart) skips the reload.
    # 0 unloads immediately.
    "keep_warm_seconds": 60,
    "streaming": {
        # Shortest first sentence (chars) spoken on its own by streaming TTS; shorter openers
        # ride with the next sentence. 20 suits English; CJK voice setups use ~6.
        "min_len": 20,
    },
    "edge": {
        # Popular: AriaNeural, JennyNeural, AndrewNeural, BrianNeural, SoniaNeural
        "voice": "en-US-AriaNeural",
    },
    "elevenlabs": {
        "voice_id": "pNInz6obpgDQGcFmaJgB",  # Adam
        "model_id": "eleven_multilingual_v2",
    },
    "openai": {
        "model": "gpt-4o-mini-tts",
        # gpt-4o-mini-tts voices: alloy, ash, ballad, cedar, coral, echo, fable, marin, nova,
        # onyx, sage, shimmer, verse
        "voice": "alloy",
        # Forwarded verbatim in the request body for OpenAI-compatible servers whose cloned
        # voices demand it (400 consent_required otherwise); "" sends nothing.
        "consent_attestation": "",
        # Raw PCM rate for streaming playback. OpenAI emits 24 kHz; a compatible endpoint that
        # reports its rate (X-Audio-Sample-Rate header) overrides this automatically.
        "pcm_sample_rate": 24000,
    },
    "gemini": {
        "model": "gemini-2.5-flash-preview-tts",
        "voice": "Kore",
        # Gemini 3.1: aux-model rewrite inserts [audio tags] into the TTS script only.
        "audio_tags": False,
        # Optional local text file with performance direction; may include a `{transcript}`
        # placeholder, else the live transcript is appended.
        "persona_prompt_file": "",
    },
    "xai": {
        "voice_id": "eve",  # or a custom voice ID (docs.x.ai custom voices)
        "language": "en",  # BCP-47 code ("en", "pt-BR") or "auto"
        "speed": 1.0,  # 0.7–1.5
        "auto_speech_tags": False,  # insert expressive audio tags via LLM rewrite
        "optimize_streaming_latency": 0,  # 0–2, trades quality for lower latency
        "sample_rate": 24000,  # 22050 / 24000 / 44100 / 48000
        "bit_rate": 128000,  # MP3 bitrate; only applies when codec=mp3
    },
    "mistral": {
        "model": "voxtral-mini-tts-2603",
        "voice_id": "c69964a6-ab8b-4f8a-9465-ec0925096ec8",  # Paul - Neutral
    },
    "minimax": {"model": "speech-02-hd", "voice_id": "English_expressive_narrator"},
    "kittentts": {
        "model": "KittenML/kitten-tts-nano-0.8-int8",  # nano 25MB; micro 41MB; mini 80MB
        "voice": "Jasper",
    },
    "neutts": {
        "ref_audio": "",  # path to reference voice audio (empty = bundled default)
        "ref_text": "",   # path to reference voice transcript (empty = bundled default)
        "model": "neuphonic/neutts-air-q4-gguf",  # HuggingFace model repo
        "device": "cpu",  # cpu, cuda, or mps
    },
    "piper": {
        # Voice name (downloaded on first use) or absolute path to a .onnx file; list:
        # github.com/OHF-Voice/piper1-gpl/blob/main/docs/VOICES.md. Optional keys: voices_dir
        # (~/.hermes/cache/piper-voices/), use_cuda, length_scale (2.0 = twice as slow),
        # noise_scale, noise_w_scale, volume, normalize_audio.
        "voice": "en_US-lessac-medium",
    },
    "deepinfra": {
        "model": "",  # empty = first tts-tagged model from the live catalog
        "voice": "default",
        # optional "base_url" key overrides DEEPINFRA_BASE_URL for TTS only
    },
}
