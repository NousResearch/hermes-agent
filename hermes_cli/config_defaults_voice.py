"""Voice defaults shared by configuration loaders and the gateway."""

VOICE_DEFAULTS = {
    # How the Desktop voice conversation is wired (speech/voice/live_engines.py):
    #   auto        — the first live engine below whose key resolves for this profile
    #                 (gpt-live, then grok-live, then gemini-live), else chained
    #   chained     — STT → Hermes turn → TTS (the stt.* / tts.* providers below)
    #   gpt-live    — OpenAI GPT-Live speech-to-speech over WebRTC; a ChatGPT sign-in (the plan's
    #                 voice allowance), an OpenAI API key ($0.05/min voice layer billing), or a
    #                 Nous account with paid access (its credits, per second; signing in to Nous
    #                 makes auto pick it)
    #   grok-live   — xAI Grok Voice speech-to-speech over WebSocket; a SuperGrok / X Premium+
    #                 sign-in or an xAI API key
    #   gemini-live — Google Gemini Live speech-to-speech over WebSocket; needs a Gemini API key
    #                 (no Google plan covers Live)
    #   elevenlabs-live — ElevenLabs Realtime speech-to-speech over WebSocket; needs an ElevenLabs
    #                 API key ($0.08/min + model tokens, from the plan's credits); never picked by auto
    # A live engine answers small talk, general knowledge and arithmetic itself and hands real
    # work (tools, files, accounts, current information) to Hermes, which answers with the model
    # and tools you have selected. Existing configs keep "chained" (config migration v58).
    "voice_chat_mode": "auto",
    # The live voice greets you ("Hey, what can I do?") as soon as a call connects.
    "greeting": True,
    "gpt_live": {
        # Which credential GPT-Live runs on (speech/voice/live_auth.py):
        #   auto         — your ChatGPT sign-in first, then the OpenAI API key, then your Nous
        #                  account with paid access last (its credits, through the Nous tool
        #                  gateway); a credential that cannot take the call moves it to the next
        #   subscription — the ChatGPT sign-in only (hermes auth add openai-codex)
        #   api_key      — the OpenAI API key only
        #   nous         — the Nous credits only (billed per second)
        "auth": "auto",
        # Unset: gpt-live-1.2 on Nous credits, gpt-live-1.1 on an OpenAI key (the ChatGPT sign-in
        # always runs gpt-live-1.1-codex). gpt-live-1.2 | gpt-live-1.1 | gpt-live-1 (deprecated)
        "model": "",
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
        # The CLI (/voice on) runs Grok Voice when voice_chat_mode is "grok-live" (auto stays
        # chained in the CLI, so an upgrade never starts a metered live call). The keys below
        # are for the CLI and Discord; the Desktop renderer ignores them.
        # Mic policy while the voice speaks: false mutes the mic so open speakers cannot feed
        # it its own words; true keeps it hot for barge-in (wear headphones).
        "full_duplex": False,
        # CLI: pause listening after this many silent seconds (a hot mic streams metered
        # audio). 0 disables.
        "idle_pause_seconds": 120,
        # Also run Grok Voice in Discord voice channels (/voice join): it converses in the
        # channel and hands real work to Hermes.
        "discord": False,
        # Discord crowded rooms: an utterance must start or end with a wake name (the bot's
        # name, "Hermes", or wake_names) or it is ignored. "auto" = only while 2+ humans
        # are in the channel; true/false force it.
        "require_wake_name": "auto",
        "wake_names": [],  # extra 1-2 word names (max 16)
        # Also post hand-off replies to the bound Discord text channel (default voice-only;
        # the session history keeps the text either way).
        "discord_text_mirror": False,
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
    "elevenlabs_live": {
        "model": "eleven_realtime_v1_mini",  # eleven_realtime_v1_mini | eleven_realtime_v1_max
        "voice": "brian",  # an ElevenLabs Realtime voice name
        # Extra sentences appended to the ElevenLabs voice persona (tone, pacing, language).
        "instructions": "",
        # optional "api_key" overrides ELEVENLABS_API_KEY for this mode only
    },
    "record_key": "ctrl+b",
    "submit_mode": "direct",  # TUI: direct submits immediately; draft = editable transcript
    "max_recording_seconds": 120,
    # PortAudio device for CLI/TUI voice: an index or a name substring from `/voice devices`;
    # null = system default. Wake word has its own wake_word.input_device.
    "input_device": None,
    "output_device": None,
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
    # Desktop Voice Chat (chained mode) spoken filler lines: the short acknowledgement said while
    # the model is quiet, and the progress lines said while a tool keeps running
    # (apps/desktop/src/lib/voice-acknowledgement.ts). The renderer ships English defaults; a
    # non-empty line list replaces its localized copy for that slot.
    "acks": {
        "enabled": True,
        # How long a turn may stay quiet (or a tool run) before the acknowledgement line.
        "delay_ms": 700,
        # One tool running this long without reply text gets a progress line.
        "progress_tool_ms": 4000,
        # At most one progress line per this interval.
        "progress_every_ms": 10000,
        # Or a turn this long with no spoken line at all (short tools, model thinking).
        "progress_quiet_ms": 12000,
        # Line overrides per slot. Empty = the renderer's built-in copy. The acknowledgement slots
        # say one line; progress slots alternate the first line and the second one (repeat the same
        # line to stop alternating).
        "lines": {
            "ack": [],              # quiet turn, no tool ("One moment.")
            "ack_code": [],         # local/shell tool running ("Working on it.")
            "ack_web": [],          # web tool running ("Checking that now.")
            "steer": [],            # words joined the running turn ("Got it, adding that.")
            "progress_code": [],    # code/default/read/search progress lines (first, then alternate)
            "progress_default": [],
            "progress_read": [],
            "progress_search": [],
        },
    },
}
