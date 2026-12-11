"""Voice defaults shared by configuration loaders and the gateway, and the voice-only
secrets (``VOICE_ENV_VARS``) merged into ``OPTIONAL_ENV_VARS``."""

from hermes_cli.config_defaults_env import _tool

VOICE_DEFAULTS = {
    # How the Desktop voice conversation is wired:
    #   chained  — STT → Hermes turn → TTS (the stt.* / tts.* providers below)
    #   gpt-live — one full-duplex voice model (OpenAI GPT-Live) owns the mic and speaker and
    #              DELEGATES every real request to Hermes (any model / provider you have
    #              selected); needs an OpenAI API key. $0.05/min voice layer billing.
    #   gemini-live — one full-duplex Google Gemini Live model (default gemini-4-live) owns the mic
    #              and speaker and DELEGATES every real request to Hermes; needs a Gemini key in
    #              .env (GEMINI_LIVE_API_KEY, GEMINI_API_KEY or GOOGLE_API_KEY); no OpenAI key needed.
    "voice_chat_mode": "chained",
    "gpt_live": {
        "model": "gpt-live-1",
        "voice": "marin",  # marin | quartz | ripple | vesper | willow | stone | gleam | meridian | ...
        # Extra sentences appended to the live model's conversation persona (tone, pacing, language).
        "instructions": "",
        # optional "api_key" / "base_url" keys override the OpenAI audio credentials for this mode only
    },
    "gemini_live": {
        "model": "gemini-4-live",
        "voice": "Kore",  # any prebuilt Gemini voice, e.g. Kore | Puck | Charon | Zephyr
        # auto|minimal = lowest latency; low|medium|high = background reasoning (gemini-4-live only)
        "thinking_level": "auto",
        # Extra sentences appended to the live model's conversation persona (tone, pacing, language).
        "instructions": "",
        # optional "base_url" overrides the API root (proxy). The key lives ONLY in .env, never here:
        # GET /api/config would expose it.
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
}

VOICE_ENV_VARS = {
    "VOICE_TOOLS_OPENAI_KEY": _tool(
        "OpenAI API key for voice transcription (Whisper) and OpenAI TTS",
        "OpenAI API Key (for Whisper STT + TTS)", "https://platform.openai.com/api-keys",
        tools=["voice_transcription", "openai_tts"]),
    "GEMINI_LIVE_API_KEY": _tool(
        "Gemini API key for the gemini-live voice chat mode (falls back to GEMINI_API_KEY / GOOGLE_API_KEY)",
        "Gemini Live API key", "https://aistudio.google.com/app/apikey", tools=["voice_live"]),
}
