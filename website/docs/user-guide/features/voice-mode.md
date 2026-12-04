---
sidebar_position: 10
title: "Voice Mode"
description: "Real-time voice conversations with Hermes Agent — CLI, Telegram, Discord (DMs, text channels, and voice channels)"
---

# Voice Mode

Hermes Agent supports full voice interaction across CLI and messaging platforms. Talk to the agent using your microphone, hear spoken replies, and have live voice conversations in Discord voice channels.

If you want a practical setup walkthrough with recommended configurations and real usage patterns, see [Use Voice Mode with Hermes](../../guides/use-voice-mode-with-hermes.md).

For hands-free session start — saying "hey hermes" (or any phrase) to open a fresh voice session on the CLI, TUI, or desktop app — see [Wake Word](./wake-word.md).

## Prerequisites

Before using voice features, make sure you have:

1. **Hermes Agent installed** — via the install script (see [Installation](../../getting-started/installation.md))
2. **An LLM provider configured** — run `hermes model` or set your preferred provider credentials in `~/.hermes/.env`
3. **A working base setup** — run `hermes` to verify the agent responds to text before enabling voice

:::tip
The `~/.hermes/` directory and default `config.yaml` are created automatically the first time you run `hermes`. You only need to create `~/.hermes/.env` manually for API keys.
:::

:::tip Nous Portal covers both
A paid [Nous Portal](./tool-gateway.md) subscription supplies the LLM (step 2) **and** OpenAI TTS via the Tool Gateway — no separate OpenAI key needed. On a fresh install, `hermes setup --portal` wires both up at once.
:::

## Overview

| Feature | Platform | Description |
|---------|----------|-------------|
| **Interactive Voice** | CLI | Press Ctrl+B to record, agent auto-detects silence and responds |
| **Auto Voice Reply** | Telegram, Discord | Agent sends spoken audio alongside text responses |
| **Voice Channel** | Discord | Bot joins VC, listens to users speaking, speaks replies back |

## Requirements

### Python Packages

Use `hermes tools` to configure voice providers. Missing built-in feature
requirements go through PM, subject to `security.allow_lazy_installs` and the
target's dependency support. Restart Hermes if the selected dependency
environment changes.

A bundled app includes its supported engine dependencies. Docker includes a
curated subset and disables on-demand installs. Do not use pip to modify a
signed payload or the system Python. For a manual development environment,
select the required extras in the
[development setup](../../developer-guide/contributing.md#development-setup).

| Extra | Packages | Required For |
|-------|----------|-------------|
| `voice` | `sounddevice`, `numpy`, and Faster-Whisper where supported | CLI audio and optional local STT |
| `messaging` | `discord.py[voice]`, `python-telegram-bot`, `aiohttp` | Discord & Telegram bots |
| `tts-premium` | `elevenlabs` | ElevenLabs TTS provider |

Local Faster-Whisper is excluded on native Windows ARM64 and Intel macOS.
Use a cloud or command-based STT provider on those targets. `audio-io` contains
the microphone/playback dependencies without local STT. The `all` extra does
not mean every voice or wake engine.

NeuTTS is a separate optional runtime and downloads models on first use.
Do not install its dependencies into a signed app or system Python.

:::info
`discord.py[voice]` installs **PyNaCl** (for voice encryption) and **opus bindings** automatically. This is required for Discord voice channel support.
:::

### System Dependencies

```bash
# macOS
brew install portaudio ffmpeg opus
brew install espeak-ng   # for NeuTTS

# Ubuntu/Debian
sudo apt install portaudio19-dev ffmpeg libopus0
sudo apt install espeak-ng   # for NeuTTS
```

| Dependency | Purpose | Required For |
|-----------|---------|-------------|
| **PortAudio** | Microphone input and audio playback | CLI voice mode |
| **ffmpeg** | Audio format conversion (MP3 → Opus, PCM → WAV) | All platforms |
| **Opus** | Discord voice codec | Discord voice channels |
| **espeak-ng** | Phonemizer backend | Local NeuTTS provider |

### API Keys

Add to `~/.hermes/.env`:

```bash
# Speech-to-Text — local provider needs NO key at all
# PM prepares local Faster-Whisper on supported targets; no STT API key is needed.
GROQ_API_KEY=your-key                 # Groq Whisper — fast, free tier (cloud)
VOICE_TOOLS_OPENAI_KEY=your-key       # OpenAI Whisper — paid (cloud)

# Text-to-Speech (optional — Edge TTS and NeuTTS work without any key)
ELEVENLABS_API_KEY=***           # ElevenLabs — premium quality
# VOICE_TOOLS_OPENAI_KEY above also enables OpenAI TTS
```

:::tip
If `faster-whisper` is installed, voice mode works with **zero API keys** for STT. The model (~150 MB for `base`) downloads automatically on first use.
:::

The first download normally comes from `huggingface.co`. If that host is unavailable on your network, export an accessible mirror in the shell or service that starts Hermes:

```bash
HF_ENDPOINT=https://your-hugging-face-mirror.example
HF_HUB_DISABLE_XET=1
```

Disabling Xet avoids authentication failures from Xet's separate CAS hosts when a mirror is in use. After the model is cached, Hermes loads that snapshot without an online revision check.

---

## CLI Voice Mode

Voice mode is available in both the **classic CLI** (`hermes chat`) and the **TUI** (`hermes --tui`). Behavior is identical across both — same slash commands, same VAD silence detection, same streaming TTS, same hallucination filter. The TUI additionally forwards crash-forensic logs to `~/.hermes/logs/` so push-to-talk failures on exotic audio backends can be reported with a full stack trace rather than disappearing silently.

### Quick Start

Start the CLI and enable voice mode:

```bash
hermes                # Start the interactive CLI
```

Then use these commands inside the CLI:

```
/voice          Toggle voice mode on/off
/voice on       Enable voice mode
/voice off      Disable voice mode
/voice tts      Toggle TTS output
/voice status   Show current state
```

### How It Works

1. Start the CLI with `hermes` and enable voice mode with `/voice on`
2. **Press Ctrl+B** — a beep plays (880Hz), recording starts
3. **Speak** — a live audio level bar shows your input: `● [▁▂▃▅▇▇▅▂] ❯`
4. **Stop speaking** — after 3 seconds of silence, recording auto-stops
5. **Two beeps** play (660Hz) confirming the recording ended
6. Audio is transcribed via Whisper and sent to the agent
7. If TTS is enabled, the agent's reply is spoken aloud
8. Recording **automatically restarts** — speak again without pressing any key

This loop continues until you press **Ctrl+B** during recording (exits continuous mode) or 3 consecutive recordings detect no speech.

:::tip
The record key is configurable via `voice.record_key` in `~/.hermes/config.yaml` (default: `ctrl+b`).
:::

### Silence Detection

Two-stage algorithm detects when you've finished speaking:

1. **Speech confirmation** — waits for audio above the RMS threshold (200) for at least 0.3s, tolerating brief dips between syllables
2. **End detection** — once speech is confirmed, triggers after 3.0 seconds of continuous silence

If no speech is detected at all for 15 seconds, recording stops automatically.

Both `silence_threshold` and `silence_duration` are configurable in `config.yaml`. You can also disable the record start/stop beeps with `voice.beep_enabled: false`.

### Ending a voice chat by voice

Say **"stop"** — and nothing else — to end the voice conversation hands-free. The match is deliberately strict: the whole utterance (case-insensitive, surrounding punctuation ignored) must equal a configured phrase, so "stop doing that and try X instead" still reaches the agent normally. Customize the phrase list with `voice.stop_phrases` in `config.yaml` (e.g. `["stop", "goodbye hermes"]`), or set it to `[]` to disable. Phrases can be in any language (e.g. `["отбой", "стоп"]` with `stt.language: ru`). The desktop app honours the same list; while `voice.stop_phrases` is left at its default it also accepts a few English extras ("goodbye", "never mind", "cancel", …), and a customised list replaces them. A voice chat also ends on its own after three consecutive silent cycles (no speech detected).

**Typing** a bare stop phrase while a voice chat is active works the same way on every surface (CLI, TUI, desktop): the message ends the voice chat instead of being sent to the agent. Outside a voice chat, typed "stop" is an ordinary message.

### Live transcription (streaming STT)

Set `stt.streaming: true` to transcribe while you speak instead of after you stop. Partial text appears as you talk (in the classic CLI and TUI input placeholder, and in the Desktop dictation pill), and the transcript is ready when you stop speaking instead of after a full upload.

```yaml
stt:
  provider: openai        # or xai, elevenlabs
  streaming: true
  openai:
    streaming_model: gpt-live-transcribe   # the default; the one OpenAI model that streams text mid-utterance
```

| Provider | Live endpoint | Notes |
|---|---|---|
| `openai` | Realtime transcription session | Needs your own `OPENAI_API_KEY`; the Nous-managed audio gateway serves file transcription only |
| `xai` | `wss://api.x.ai/v1/stt` | Needs `XAI_API_KEY` (the Grok OAuth login is not used for live STT) |
| `elevenlabs` | Scribe v2 realtime | `ELEVENLABS_API_KEY` |
| plugin | `TranscriptionProvider.streaming_capable` | Plugins opt in with `open_stream_session()` |

Live transcription covers CLI and TUI voice mode and Desktop dictation. Local whisper, Groq, Mistral and DeepInfra keep using the file path. If a live session can't open, or fails mid-recording, Hermes transcribes the recording as usual, so turning this on never loses a take.

### Streaming TTS

When TTS is enabled, the agent speaks its reply **sentence-by-sentence** as it generates text — you don't wait for the full response. This works with **every TTS provider**:

1. Buffers text deltas into complete sentences (min 20 chars)
2. Strips markdown formatting, emoji, and `<think>` blocks
3. Plays audio per sentence in real-time — providers with a chunked PCM API (ElevenLabs, OpenAI) stream raw audio for the lowest time-to-first-word; every other provider (including the default Edge) synthesizes and plays each sentence as it completes

The same pipeline runs in the classic CLI, the TUI, and the desktop app. In a desktop voice conversation the reply text is fed **live** into a per-reply speech WebSocket as the model generates it, so speech overlaps generation — one socket and one audio clock per reply, no per-sentence connection gaps.

### Desktop remote: client-direct voice (lowest-hop path)

When Hermes Desktop is connected to a **remote gateway**, audio does not need to be relayed through the gateway at all. At voice-session start the desktop fetches the active profile's resolved STT/TTS settings (provider, model, language/voice, and credential) from the gateway over the authenticated REST channel (`GET /api/audio/voice-config`) and then calls the providers **directly**:

- **Dictation / voice input:** the mic recording goes straight from your desktop to the profile's STT provider; only the resulting *text* is sent to the gateway as the prompt.
- **Spoken replies:** the reply text is already streaming to the desktop over the chat socket, so the desktop synthesizes it locally with the profile's TTS provider and plays it — the gateway link never carries audio.

There is nothing to configure on the client: the profile you're talking to is the single source of truth for providers and keys, exactly as if the gateway had done the work itself. Keys are held in the desktop's memory for the session only — never written to disk on the client.

Providers that can only run on the gateway host (local whisper, `edge` TTS, command providers, plugins) automatically fall back to the relay path (`/api/audio/transcribe` and the speech WebSocket), as does any older backend without the endpoint. The Webapp (the desktop UI in a browser) always relays: a browser tab cannot call a provider that does not allow cross-origin requests (such as Nous-managed audio), and its keys stay on the host. To force the relay for every provider, set:

```yaml
voice:
  client_direct: false
```

Client-direct wire support: OpenAI (incl. Nous-managed audio), Groq, Mistral, and DeepInfra via the OpenAI-compatible shapes, xAI Grok STT, and ElevenLabs STT + TTS. xAI configured through OAuth stays on the relay (the OAuth bearer refreshes server-side).

### Desktop: GPT-Live voice chat mode (full duplex, delegates to Hermes)

The chained loop above is one of two voice chat modes in the desktop app. The other replaces the whole STT → turn → TTS chain with **one full-duplex voice model**, OpenAI's `gpt-live-1`: it listens while it speaks, handles interruptions, backchannels and background noise itself, and has **no tools of its own**. Whenever you ask for real work it *delegates* to Hermes, which answers as usual — with whatever model and provider the session has selected, the full toolset, memory and approvals — and the voice paraphrases the answer aloud.

```yaml
voice:
  voice_chat_mode: gpt-live     # chained (default) | gpt-live
  gpt_live:
    voice: marin                # marin, cedar, quartz, ripple, vesper, willow, stone, gleam, meridian, …
    instructions: ""            # optional extra persona sentences (tone, pace, language)
```

Requirements: an OpenAI API key (`OPENAI_API_KEY`, `VOICE_TOOLS_OPENAI_KEY`, or `voice.gpt_live.api_key`). The voice layer is billed by OpenAI at **$0.05 per minute of session time** (idle time counts); the Hermes turn is billed on its own provider as always. The mode is also in Settings → Voice → *Voice Chat Mode*.

How it works: pressing the voice button opens a WebRTC session from the desktop to GPT-Live; the desktop only ever receives a session id and an SDP answer — the key stays on the gateway host, which performs the session creation (`POST /api/audio/voice-live/session`). Each `session.delegation.created` becomes a normal turn on the open chat (the bubble shows what you said; the recent spoken exchange rides the model input as a per-turn note, never the system prompt, so the reply is speakable prose). Tool activity is fed to the voice as quiet context ("Hermes is working: terminal") so it can tell you what is happening if you ask; the final answer is streamed back sentence by sentence. Saying the stop phrase ends the conversation. If `gpt-live` is selected but no key resolves, the button falls back to the chained mode with a notice.

Not supported in this mode: the Nous-managed audio proxy (direct key only), the CLI/TUI (`/voice` keeps the chained loop), and the `tts` tool (it keeps using `tts.provider`).

### Voice chat model

Spoken turns can run on a different (usually faster) model than the one you type to. Set the `voice_chat` auxiliary slot, in Settings → Models → Auxiliary models on Desktop, in `hermes model` → Auxiliary models, or in config.yaml:

```yaml
auxiliary:
  voice_chat:
    provider: openrouter          # "auto" = the session's model (default)
    model: google/gemini-3-flash-preview   # empty with a provider = that provider's fast model
    reasoning_effort: none        # default: reasoning off on voice turns (see below)
```

Reasoning is off on voice turns by default, also when the slot is left on `auto` and the session's model answers. A model that cannot switch reasoning off (gpt-6-astra, mandatory-thinking Claude, routes whose catalog marks it mandatory) gets its lowest accepted level instead, and a route that rejects the disable at runtime is remembered for the next voice turn. Set any level, or `""` to use the session's effort.

It applies to every chained voice turn: CLI and TUI voice mode, the Desktop voice conversation, and voice notes on messaging platforms. The voice turn has the full toolset; only the model answering it changes. The next typed message goes back to the session's model, and so do memory and skill reviews after the turn. Usage is recorded under the `voice_chat` task, so the session keeps the model you picked as its own.

The voice model never forces a compaction: when the conversation is already larger than its context window, that turn runs on the session's model and a one-time notice says so. GPT-Live voice chat ignores this slot, because there the voice layer already is the fast model and delegates real work to the session's model.

### Barge-in

You can interrupt the agent at ANY point in its turn — the microphone stays live from the moment you finish speaking until the reply has fully played (full duplex):

- **Interject while it's thinking** — in continuous voice mode, speaking during LLM generation (before any audio plays) interrupts the in-flight turn and your interjection becomes the next message, the same as typing over a running turn.
- **Talk over it** — speaking while the agent's reply plays cuts playback the moment you start talking and submits what you said. The detector calibrates its noise floor against the *quiet room* at turn start (never against the playback itself), so speaker bleed can't deafen it and normal speech reliably trips it.
- **Type or press the record key** — sending a new message or hitting the push-to-talk key stops playback instantly on every surface.
- **Say "stop"** — the stop phrase works in both phases: mid-generation it interrupts the turn AND ends the voice chat; mid-playback it cuts the speech and ends the chat.

Tuning (config.yaml): `voice.barge_in: false` disables it; `voice.barge_in_threshold_multiplier` (default `3.0`) scales the speech trigger over the quiet-room floor — lower is more sensitive; the desktop app also scales its playback-phase trigger by it, so a quiet Bluetooth headset that can't interrupt a reply can use e.g. `1.5`; `voice.barge_in_grace_seconds` (default `0.5`) suppresses trips right after playback starts. Set `HERMES_VOICE_DEBUG=1` to stream per-block VAD diagnostics (calibrated floor, RMS, trip decisions) to stderr for live tuning.

The agent **knows** it was interrupted: the next message carries a short note telling the model its spoken reply was cut off, so it can react naturally ("rude!") or pick up where it left off instead of being oblivious.

### Hallucination Filter

Whisper sometimes generates phantom text from silence or background noise ("Thank you for watching", "Subscribe", etc.). The agent filters these out using a set of 26 known hallucination phrases across multiple languages, plus a regex pattern that catches repetitive variations.

### Realtime Input Backend (xAI Grok S2S)

A realtime voice pipeline backed by xAI's [Speech to Speech API](https://docs.x.ai/developers/model-capabilities/audio/speech-to-speech) over WebSocket. Instead of record → local VAD → batch Whisper, the mic streams continuously to `grok-voice` and the **server** does the voice-activity detection and transcription — lower latency endpointing, streaming ASR with vocabulary biasing, and natural barge-in.

By default (`brain: supervisor`, see [below](#supervisor-brain-chat-supervisor-pattern)) grok-voice is Hermes' voice: it talks to you directly and hands anything real to the Hermes agent — full toolset, approvals, memory, prompt cache — through a consult tool. The opt-in `brain: ears` keeps the S2S session **ears only**: every utterance becomes a Hermes turn and replies are spoken by your normal `tts.provider` (pick `xai` for the same voice roster as S2S so the whole loop is one voice). `ears` applies to the CLI/TUI and Discord; the desktop app and web dashboard always run the supervisor brain.

```yaml
# ~/.hermes/config.yaml
voice:
  realtime:
    enabled: true               # default brain: supervisor — grok-voice speaks, consults Hermes
    # brain: "ears"             # opt-in (CLI/Discord): every utterance is a Hermes turn
    model: "grok-voice-latest"
    # vad_threshold: 0.85       # optional server VAD tuning
    # vad_silence_ms: 800
    # language_hint: "en"       # BCP-47 transcription bias
    # keyterms: ["Hermes", "Nous Research"]
    idle_pause_seconds: 120     # auto-pause the hot mic after silence (0 = never)

# ears brain only — the supervisor speaks for itself:
#   voice.auto_tts: true        # speak replies when voice mode turns on
#   tts.provider: "xai"         # any TTS provider works; xai shares the S2S voice roster
```

Requires xAI credentials (`XAI_API_KEY` in `~/.hermes/.env`, or xAI OAuth via `hermes auth add xai`). No local STT provider is needed — transcription happens server-side.

Usage differences from classic voice mode:

- `/voice on` **starts listening immediately** — no push-to-talk. Just talk; the server endpoints your utterance. With the default supervisor brain grok-voice answers (and consults Hermes for real work); with `brain: ears` the transcript becomes the agent turn.
- The record key (Ctrl+B) **pauses/resumes** listening instead of starting a recording.
- Barge-in (`ears` brain) uses the server's VAD: speaking during playback cuts TTS; speaking during generation interrupts the agent turn (`voice.barge_in: false` switches to half-duplex — the mic is suppressed while the agent works or speaks). The supervisor brain has its own half-duplex rules — see [Supervisor notes](#supervisor-brain-chat-supervisor-pattern) below.
- Saying **"stop"** still ends the voice chat; typed stop phrases work too.
- After `idle_pause_seconds` with no speech, listening auto-pauses (the always-hot mic streams billable audio to xAI; don't leave it running overnight). Press the record key to resume.
- If the realtime connection fails or dies, voice mode falls back to the classic push-to-talk recorder automatically.

#### Supervisor brain (chat-supervisor pattern)

`voice.realtime.brain` picks who answers your voice:

- **`supervisor`** (default) — grok-voice speaks as Hermes' voice and converses with you **instantly** (greetings, chit-chat, follow-ups), delegating anything real — facts, files, code, commands, web — to Hermes through a `consult_hermes` tool. Hermes runs the task as a normal turn in the background while you keep talking; tool progress can be spoken as short verbatim lines (`narrate_progress`), and when the task finishes grok summarizes the result aloud. The full text always lands in the session (the terminal transcript in the CLI; the chat/session history on the other surfaces).
- **`ears`** (CLI/TUI and Discord only) — every utterance becomes a Hermes turn; replies speak via your `tts.provider`. Maximum fidelity: you always hear Hermes' own words. The desktop app and web dashboard ignore this setting and always run the supervisor brain.

```yaml
voice:
  realtime:
    enabled: true
    brain: "supervisor"       # the default; shown for clarity
    voice: "eve"              # any S2S voice, or a custom voice ID
    narrate_progress: true    # "Running terminal command." while consults run
    instructions: ""          # optional extra lines for the voice persona
```

The supervisor brain is shared across surfaces: the CLI/TUI runs it locally
(half-duplex mic gating), while the **desktop app**, the **Webapp**
(`hermes webapp`) and the **web dashboard** hold the xAI socket directly in
the browser — the backend mints an ephemeral token (`voice.realtime_token`
RPC) and hands over the same server-built session config, and browser echo
cancellation gives **full duplex on open speakers**. Browser surfaces are
supervisor-only. In the desktop app and the Webapp, the composer's voice
conversation button (or its hotkey) starts the realtime conversation whenever
`voice.realtime.enabled` is on, in the redesigned interface and in classic
alike, and consults run as normal turns in the open chat. The dashboard's
**Chat** page has a **Voice chat** button at the top of its side panel (in the
model and tools sheet on a phone); its consults run in a dedicated session
created for the call, which appears in the session list like any other, so
the full answers can be read or resumed there after the call.

#### Discord voice channels

Set `voice.realtime.discord: true` (alongside `enabled: true`; both must be
on) and the gateway's Discord bot uses the realtime backend inside voice
channels after `/voice join`:

```yaml
voice:
  realtime:
    enabled: true
    discord: true
    brain: "supervisor"   # default; or "ears"
```

- **`supervisor`** — grok-voice lives in the VC: it answers instantly through
  the voice connection, delegates real work to Hermes (`consult_hermes`), and
  speaks the result summary when the turn finishes. Consults run as normal
  turns in your conversation with the bot in the bound text channel — the same
  session (and the same `channel_prompt`) your typed messages use, so you can
  type a follow-up about something you asked by voice. Consult replies are
  spoken in the VC and not posted to the text channel (opt in with
  `voice.realtime.discord_text_mirror: true`); tool progress is not spoken and
  not posted either (opt in with `voice.realtime.narrate_progress: true`), and
  the channel shows no typing indicator for a voice-only consult. Typed
  messages in the text channel still get their usual tool progress and text
  replies; while a supervisor session is live, their replies are not read
  aloud by classic TTS (grok owns the speaker). The spoken conversation with
  grok is never echoed as text. The bot's speech ducks under you
  the moment you start talking (server-side barge-in — the receive path never
  contains the bot's own audio, so it is always full duplex). With two or more
  humans in the VC, an utterance must start or end with a wake name (`Hermes`,
  the bot name, or `voice.realtime.wake_names`); one person talks naturally.
  `voice.realtime.require_wake_name` is `auto` by default (`true`/`false` override).
- **`ears`** — keeps the classic flow (each utterance becomes an agent turn,
  replies play via your `tts.provider`) but swaps the 1.5-second
  silence-detection + Whisper pipeline for server-side VAD + streaming
  transcription: faster endpointing and better vocabulary handling
  (`keyterms`, `language_hint`).

The supervisor voice plays through the same continuous mixer as the
[voice-channel ambience](../messaging/discord.md) (`discord.voice_fx`), so
the ambient bed and ducking keep working; `voice_fx` does **not** need to be
enabled. If the realtime connection dies, the channel falls back to the
classic transcription pipeline automatically. The VC inactivity timeout
(`discord.voice_channel_inactivity_timeout_seconds`) still disconnects idle
sessions, which also bounds the always-streaming mic cost.

Supervisor notes:

- **Half-duplex by default**: the mic is muted while the assistant speaks, so open laptop speakers can't feed it its own voice (the "it talks to itself" loop). You can still interrupt: **talk clearly over it** — speech well above the tracked speaker-bleed level (`voice.barge_in_threshold_multiplier`, default 3×) cuts playback and opens the mic — or tap the record key to cut the speech instantly while staying in the conversation. Set `voice.realtime.full_duplex: true` for effortless talk-over with headphones.
- grok-voice speaks its own replies (the classic TTS pipeline stays silent while the session is live). The spoken conversation is voice-only — neither side's speech is echoed as text. The sidecar transcription is approximate and is kept only to detect the spoken stop phrase.
- Speaking while Hermes works never interrupts the consult — chat freely, ask for status, or keep going. One consult runs at a time: a new request while Hermes is busy is **not** queued — the voice model tells you so; corrections or additions to the running task go through `steer_hermes` instead.
- If Hermes hits a command-approval prompt mid-consult, the voice says so ("Hermes needs your approval in the terminal").
- The supervisor is instructed to never invent technical results — if it can't answer from the conversation alone, it must consult. Verbatim fidelity still lives in the terminal transcript, not the spoken summary.

Echo note (`ears` brain): with barge-in enabled and open speakers, loud TTS playback can trip the server VAD (the default threshold `0.85` is deliberately high). Use headphones, or set `voice.barge_in: false` for half-duplex. The supervisor brain is half-duplex by default, so this only applies once `full_duplex: true` is set.

#### Realtime settings reference

| Setting | Default | What it does |
|---|---|---|
| `voice.realtime.enabled` | `false` | Turns realtime voice on for the CLI/TUI, the desktop app, the Webapp and the dashboard |
| `voice.realtime.discord` | `false` | Also use it in Discord voice channels (needs `enabled` too) |
| `voice.realtime.brain` | `supervisor` | `supervisor` or `ears`; `ears` applies to the CLI/TUI and Discord only, and any other value means `supervisor` |
| `voice.realtime.model` | `grok-voice-latest` | Realtime model |
| `voice.realtime.voice` | `eve` | The supervisor's speaking voice: an S2S voice name or a custom voice ID |
| `voice.realtime.instructions` | `""` | Extra lines added to the supervisor's prompt |
| `voice.realtime.narrate_progress` | `false` | CLI/TUI and Discord: speak a short line about each tool a consult runs, at most every 12 seconds. The desktop app, the Webapp and the dashboard always do this |
| `voice.realtime.full_duplex` | `false` | CLI/TUI supervisor: keep the mic open while the assistant speaks (use headphones). Discord voice channels are always full duplex, and browser surfaces rely on echo cancellation |
| `voice.realtime.vad_threshold` | server default (`0.85`) | Speech-detection threshold, above 0 and at most 1; higher needs louder speech |
| `voice.realtime.vad_silence_ms` | server default | Milliseconds of silence that end your turn |
| `voice.realtime.vad_prefix_padding_ms` | server default (`333`) | Milliseconds of audio kept from just before you start speaking, so the first syllable isn't cut off |
| `voice.realtime.language_hint` | `""` (detect) | BCP-47 language code that biases transcription, such as `en` |
| `voice.realtime.keyterms` | `[]` | Words to bias transcription toward, up to 100 terms of at most 50 characters. Hermes always adds a few of its own (`Hermes`, `repository`, `branch` and similar), and the desktop app adds the workspace's folder names |
| `voice.realtime.idle_pause_seconds` | `120` | CLI/TUI: pause the always-on mic after this many seconds without speech (`0` = never) |
| `voice.realtime.url` | `wss://api.x.ai/v1/realtime` | Realtime endpoint, for a proxy or self-hosted endpoint. Browser tokens are minted at the matching `https://…/client_secrets` |
| `voice.realtime.require_wake_name` | `auto` | Discord: `auto` asks for a wake name only while two or more people are in the voice channel; `true` or `false` forces it |
| `voice.realtime.wake_names` | `[]` | Discord: extra wake names, up to 16 (only the first two words of each count). The bot's name and `Hermes` always work |
| `voice.realtime.discord_text_mirror` | `false` | Discord: also post consult replies in the bound text channel |

`voice.barge_in` (default `true`) and `voice.barge_in_threshold_multiplier` (default `3.0`, used only when above `1`) are shared with classic voice mode and apply to realtime too.

The on/off settings (`enabled`, `discord`, `narrate_progress`, `full_duplex`, `discord_text_mirror` and `voice.barge_in`) also accept text: only `"true"`, `"yes"`, `"on"` or `"1"` turn one on, so a quoted `"false"`, `"no"` or `"0"` is off. Leaving a setting out keeps its default; a number outside its range is ignored and keeps the default too.

---

## Gateway Voice Reply (Telegram & Discord)

If you haven't set up your messaging bots yet, see the platform-specific guides:
- [Telegram Setup Guide](../messaging/telegram.md)
- [Discord Setup Guide](../messaging/discord.md)

Start the gateway to connect to your messaging platforms:

```bash
hermes gateway        # Start the gateway (connects to configured platforms)
hermes gateway setup  # Interactive setup wizard for first-time configuration
```

### Discord: Channels vs DMs

The bot supports two interaction modes on Discord:

| Mode | How to Talk | Mention Required | Setup |
|------|------------|-----------------|-------|
| **Direct Message (DM)** | Open the bot's profile → "Message" | No | Works immediately |
| **Server Channel** | Type in a text channel where the bot is present | Yes (`@botname`) | Bot must be invited to the server |

**DM (recommended for personal use):** Just open a DM with the bot and type — no @mention needed. Voice replies and all commands work the same as in channels.

**Server channels:** The bot only responds when you @mention it (e.g. `@hermesbyt4 hello`). Make sure you select the **bot user** from the mention popup, not the role with the same name.

:::tip
To disable the mention requirement in server channels, add to `~/.hermes/.env`:
```bash
DISCORD_REQUIRE_MENTION=false
```
Or set specific channels as free-response (no mention needed):
```bash
DISCORD_FREE_RESPONSE_CHANNELS=123456789,987654321
```
:::

### Commands

These work in both Telegram and Discord (DMs and text channels):

```
/voice          Toggle voice mode on/off
/voice on       Voice replies only when you send a voice message
/voice tts      Voice replies for ALL messages
/voice off      Disable voice replies
/voice status   Show current setting
```

### Modes

| Mode | Command | Behavior |
|------|---------|----------|
| `off` | `/voice off` | Text only (default) |
| `voice_only` | `/voice on` | Speaks reply only when you send a voice message |
| `all` | `/voice tts` | Speaks reply to every message |

Voice mode setting is persisted across gateway restarts.

### Platform Delivery

| Platform | Format | Notes |
|----------|--------|-------|
| **Telegram** | Voice bubble (Opus/OGG) | Plays inline in chat. ffmpeg converts MP3 → Opus if needed |
| **Discord** | Native voice bubble (Opus/OGG) | Plays inline like a user voice message. Falls back to file attachment if voice bubble API fails |

---

## Discord Voice Channels

The most immersive voice feature: the bot joins a Discord voice channel, listens to users speaking, transcribes their speech, processes through the agent, and speaks the reply back in the voice channel.

### Setup

#### 1. Discord Bot Permissions

If you already have a Discord bot set up for text (see [Discord Setup Guide](../messaging/discord.md)), you need to add voice permissions.

Go to the [Discord Developer Portal](https://discord.com/developers/applications) → your application → **Installation** → **Default Install Settings** → **Guild Install**:

**Add these permissions to the existing text permissions:**

| Permission | Purpose | Required |
|-----------|---------|----------|
| **Connect** | Join voice channels | Yes |
| **Speak** | Play TTS audio in voice channels | Yes |
| **Use Voice Activity** | Detect when users are speaking | Recommended |

**Updated Permissions Integer:**

| Level | Integer | What's Included |
|-------|---------|----------------|
| Text only | `309237763136` | View Channels, Send Messages, Read History, Embeds, Attachments, Threads, Reactions, Create Public Threads |
| Text + Voice | `309240908864` | All above + Connect, Speak |

**Re-invite the bot** with the updated permissions URL:

```
https://discord.com/oauth2/authorize?client_id=YOUR_APP_ID&scope=bot+applications.commands&permissions=309240908864
```

Replace `YOUR_APP_ID` with your Application ID from the Developer Portal.

:::warning
Re-inviting the bot to a server it's already in will update its permissions without removing it. You won't lose any data or configuration.
:::

#### 2. Privileged Gateway Intents

In the [Developer Portal](https://discord.com/developers/applications) → your application → **Bot** → **Privileged Gateway Intents**, enable all three:

| Intent | Purpose |
|--------|---------|
| **Presence Intent** | Detect user online/offline status |
| **Server Members Intent** | Resolve usernames in `DISCORD_ALLOWED_USERS` to numeric IDs (conditional) |
| **Message Content Intent** | Read text message content in channels |

**Message Content Intent** is required. **Server Members Intent** is only needed if your `DISCORD_ALLOWED_USERS` list uses usernames — if you use numeric user IDs, you can leave it OFF. Voice-channel SSRC → user_id mapping comes from Discord's SPEAKING opcode on the voice websocket and does **not** require the Server Members Intent.

#### 3. Opus Codec

The Opus codec library must be installed on the machine running the gateway:

```bash
# macOS (Homebrew)
brew install opus

# Ubuntu/Debian
sudo apt install libopus0
```

The bot auto-loads the codec from:
- **macOS:** `/opt/homebrew/lib/libopus.dylib`
- **Linux:** `libopus.so.0`

#### 4. Environment Variables

```bash
# ~/.hermes/.env

# Discord bot (already configured for text)
DISCORD_BOT_TOKEN=your-bot-token
DISCORD_ALLOWED_USERS=your-user-id

# PM prepares local Faster-Whisper on supported targets; no STT API key is needed.
# GROQ_API_KEY=your-key            # Alternative: cloud-based, fast, free tier

# TTS — optional. Edge TTS and NeuTTS need no key.
# ELEVENLABS_API_KEY=***      # Premium quality
# VOICE_TOOLS_OPENAI_KEY=***  # OpenAI TTS / Whisper
```

### Start the Gateway

```bash
hermes gateway        # Start with existing configuration
```

The bot should come online in Discord within a few seconds.

### Commands

Use these in the Discord text channel where the bot is present:

```
/voice join      Bot joins your current voice channel
/voice channel   Alias for /voice join
/voice leave     Bot disconnects from voice channel
/voice status    Show voice mode and connected channel
```

:::info
You must be in a voice channel before running `/voice join`. The bot joins the same VC you're in.
:::

### How It Works

When the bot joins a voice channel, it:

1. **Listens** to each user's audio stream independently
2. **Detects silence** — 1.5s of silence after at least 0.5s of speech triggers processing
3. **Transcribes** the audio via Whisper STT (local, Groq, or OpenAI)
4. **Processes** through the full agent pipeline (session, tools, memory)
5. **Speaks** the reply back in the voice channel via TTS

### Text Channel Integration

When the bot is in a voice channel:

- Transcripts appear in the text channel: `[Voice] @user: what you said`
  (classic and `ears` pipelines; a realtime `supervisor` conversation is
  voice-only and posts nothing per utterance)
- Agent responses are sent as text in the channel AND spoken in the VC
- The text channel is the one where `/voice join` was issued
- Running `/voice join` from another text channel moves the binding there; speech captured before the move, whether still being transcribed or not yet finished, is dropped, not posted to the new channel
- Spoken turns share your conversation with the bot in that text channel:
  same session history and the same `channel_prompt` as your typed messages

### Echo Prevention

The bot automatically pauses its audio listener while playing TTS replies, preventing it from hearing and re-processing its own output.

### Access Control

Only users allowed by `DISCORD_ALLOWED_USERS` or `DISCORD_ALLOWED_ROLES` can interact via voice; a role is checked for the speaker each time they talk. Other users' audio is silently ignored.

```bash
# ~/.hermes/.env
DISCORD_ALLOWED_USERS=284102345871466496
```

---

## Configuration Reference

### config.yaml

```yaml
# Voice recording (CLI)
voice:
  record_key: "ctrl+b"            # Key to start/stop recording
  max_recording_seconds: 120       # Maximum recording length
  auto_tts: false                  # Enable automatic spoken replies in gateway chats
  auto_tts_mode: "all"             # "all" (legacy default) | "voice_only"
  beep_enabled: true               # Play record start/stop beeps
  silence_threshold: 200           # RMS level (0-32767) below which counts as silence
  silence_duration: 3.0            # Seconds of silence before auto-stop
  stop_phrases: ["stop"]           # Saying exactly one of these ends the voice chat; [] disables

# Speech-to-Text
stt:
  enabled: true                     # set to false to skip auto-transcription —
                                    # the gateway still caches the audio file and
                                    # passes its path to the agent as part of the
                                    # inbound message, useful for custom pipelines
                                    # (diarization, alignment, archival, etc.).
                                    # When enabled, the agent gets the quoted
                                    # transcript followed by a
                                    # "[User sent audio: <path>]" line, so the
                                    # recording stays reachable after STT succeeds
  provider: "local"                  # "local" (free) | "groq" | "openai" | "mistral" | "xai" | "elevenlabs" | "deepinfra"
  language: "en"                     # global hint for every provider; set "" to auto-detect
  local:
    model: "base"                    # tiny, base, small, medium, large-v3, turbo
    language: ""                     # optional ISO-639-1 hint; blank = stt.language, then HERMES_LOCAL_STT_LANGUAGE, then auto-detect
  groq:
    language: ""                     # optional ISO-639-1 hint; blank = stt.language, then HERMES_LOCAL_STT_LANGUAGE, then auto-detect
  # model: "whisper-1"              # Legacy: used when provider is not set

# Text-to-Speech
tts:
  provider: "edge"                 # "edge" (free) | "elevenlabs" | "openai" | "neutts" | "minimax" | "mistral" | "gemini" | "xai" | "kittentts" | "piper"
  edge:
    voice: "en-US-AriaNeural"      # 322 voices, 74 languages
  elevenlabs:
    voice_id: "pNInz6obpgDQGcFmaJgB"    # Adam
    model_id: "eleven_multilingual_v2"   # or eleven_v3, eleven_flash_v2_5, ... (Desktop Settings → Voice accepts any model id)
  openai:
    model: "gpt-4o-mini-tts"
    voice: "alloy"                 # alloy, echo, fable, onyx, nova, shimmer
    base_url: "https://api.openai.com/v1"  # optional: override for self-hosted or OpenAI-compatible endpoints
    # The `text_to_speech` tool accepts an optional per-call `instructions`
    # argument (tone, emotion, pacing, accent, whispering) that is forwarded
    # to `gpt-4o-mini-tts` and to OpenAI-compatible voice-design servers
    # (e.g. Qwen3-TTS-VoiceDesign via oMLX). See OpenAI's voice-design guide:
    # https://platform.openai.com/docs/guides/text-to-speech
  neutts:
    ref_audio: ''
    ref_text: ''
    model: neuphonic/neutts-air-q4-gguf
    device: cpu
```

Blank provider language settings inherit the global `stt.language` value (default `"en"`) before consulting the environment. See [STT language resolution](../configuration.md#speech-to-text-stt) for the auto-detection conditions and command-backend limits.

### Environment Variables

```bash
# Speech-to-Text providers (local needs no key)
# PM prepares local Faster-Whisper on supported targets; no STT API key is needed.
GROQ_API_KEY=...                    # Groq Whisper (fast, free tier)
VOICE_TOOLS_OPENAI_KEY=...         # OpenAI Whisper (paid)

# STT advanced overrides (optional)
STT_GROQ_MODEL=whisper-large-v3-turbo    # Override default Groq STT model
STT_OPENAI_MODEL=whisper-1               # Override default OpenAI STT model
GROQ_BASE_URL=https://api.groq.com/openai/v1     # Custom Groq endpoint
STT_OPENAI_BASE_URL=https://api.openai.com/v1    # Custom OpenAI STT endpoint

# Text-to-Speech providers (Edge TTS and NeuTTS need no key)
ELEVENLABS_API_KEY=***             # ElevenLabs (premium quality)
# VOICE_TOOLS_OPENAI_KEY above also enables OpenAI TTS

# Discord voice channel
DISCORD_BOT_TOKEN=...
DISCORD_ALLOWED_USERS=...
```

### STT Provider Comparison

| Provider | Model | Speed | Quality | Cost | API Key |
|----------|-------|-------|---------|------|---------|
| **Local** | `base` | Fast (depends on CPU/GPU) | Good | Free | No |
| **Local** | `small` | Medium | Better | Free | No |
| **Local** | `large-v3` | Slow | Best | Free | No |
| **Groq** | `whisper-large-v3-turbo` | Very fast (~0.5s) | Good | Free tier | Yes |
| **Groq** | `whisper-large-v3` | Fast (~1s) | Better | Free tier | Yes |
| **OpenAI** | `whisper-1` | Fast (~1s) | Good | Paid | Yes |
| **OpenAI** | `gpt-4o-transcribe` | Medium (~2s) | Best | Paid | Yes |
| **OpenAI** | `gpt-transcribe` | Fast | Best | Paid ($0.0045/min) | Yes |
| **Mistral** | `voxtral-mini-latest` | Fast | Good | Paid | Yes |
| **xAI** | `grok-voice-transcribe-2.0` | Fast | Best | Paid ($0.10/hr batch) | Yes |

Provider priority (automatic fallback): **local** > **groq** > **openai**

### Long recordings and upload limits

Cloud providers cap a single request: OpenAI and Groq accept 25 MB, Mistral 500 MB (60 minutes), xAI 500 MB and ElevenLabs just under 5 GB. Some OpenAI models also have a practical length limit per request: about 7.5 minutes for `gpt-4o-transcribe` and `gpt-4o-mini-transcribe` (their 2,000-token output ceiling) and 10 minutes for `whisper-1` (so each request finishes inside the default 60 s timeout). When a voice note, audio attachment or voice-mode recording is over the active provider's limit, Hermes first re-encodes it to compact 16 kHz mono AAC, which fits most recordings into one request. If it is still too large, Hermes splits it at pauses, transcribes the pieces in order and joins the text. Local providers have no upload limit and are never split. ffmpeg is required for both steps.

### TTS Provider Comparison

| Provider | Quality | Cost | Latency | Key Required |
|----------|---------|------|---------|-------------|
| **Edge TTS** | Good | Free | ~1s | No |
| **ElevenLabs** | Excellent | Paid | ~2s | Yes |
| **OpenAI TTS** | Good | Paid | ~1.5s | Yes |
| **NeuTTS** | Good | Free | Depends on CPU/GPU | No |

NeuTTS uses the `tts.neutts` config block above.

For `openai`, the `text_to_speech` tool accepts an optional `instructions`
argument that unlocks `gpt-4o-mini-tts`'s voice-design capability (tone,
emotion, pacing, accent, whispering). The same field also routes to
OpenAI-compatible voice-design servers mounted via `tts.openai.base_url`
(e.g. Qwen3-TTS-VoiceDesign via oMLX).

---

## Troubleshooting

### "No audio device found" (CLI)

PortAudio is not installed:

```bash
brew install portaudio    # macOS
sudo apt install portaudio19-dev  # Ubuntu
```

If you are running Hermes inside Docker on a Linux desktop, the container also needs access to your host audio socket. See the [Docker audio bridge](../docker.md#optional-linux-desktop-audio-bridge) notes for a PulseAudio/PipeWire-compatible setup.

### Bot doesn't respond in Discord server channels

The bot requires an @mention by default in server channels. Make sure you:

1. Type `@` and select the **bot user** (with the #discriminator), not the **role** with the same name
2. Or use DMs instead — no mention needed
3. Or set `DISCORD_REQUIRE_MENTION=false` in `~/.hermes/.env`

### Bot joins VC but doesn't hear me

- Check your Discord user ID is in `DISCORD_ALLOWED_USERS`
- Make sure you're not muted in Discord
- The bot needs a SPEAKING event from Discord before it can map your audio — start speaking within a few seconds of joining

### Bot hears me but doesn't respond

- Verify STT is available: install `faster-whisper` (no key needed) or set `GROQ_API_KEY` / `VOICE_TOOLS_OPENAI_KEY`
- Check the LLM model is configured and accessible
- Review gateway logs: `tail -f ~/.hermes/logs/gateway.log`

### Bot responds in text but not in voice channel

- TTS provider may be failing — check API key and quota
- Edge TTS (free, no key) is the default fallback
- Check logs for TTS errors

### Whisper returns garbage text

The hallucination filter catches most cases automatically. If you're still getting phantom transcripts:

- Use a quieter environment
- Adjust `silence_threshold` in config (higher = less sensitive)
- Try a different STT model
