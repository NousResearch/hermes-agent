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

:::tip[Nous Portal covers both]
A paid [Nous Portal](./tool-gateway.mdx) subscription supplies the LLM (step 2) **and** OpenAI TTS via the Tool Gateway — no separate OpenAI key needed. On a fresh install, `hermes setup --portal` wires both up at once.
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
| `voice` | `sounddevice`, `numpy` | CLI microphone and playback |
| `whisper` | `faster-whisper` | Optional Whisper models |
| `messaging` | `discord.py[voice]`, `python-telegram-bot`, `aiohttp` | Discord & Telegram bots |
| `tts-premium` | `elevenlabs` | ElevenLabs TTS provider |

Local speech-to-text needs no extra: its engine, TinyASR, comes with Hermes on every
platform. The optional Whisper models are not available on Intel macOS, and Windows
ARM64 has `base` only. The `all` extra does not mean every voice or wake engine.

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
# The local engine comes with Hermes; no STT API key is needed.
GROQ_API_KEY=your-key                 # Groq Whisper — fast, free tier (cloud)
VOICE_TOOLS_OPENAI_KEY=your-key       # OpenAI Whisper — paid (cloud)

# Text-to-Speech (optional — Edge TTS and NeuTTS work without any key)
ELEVENLABS_API_KEY=***           # ElevenLabs — premium quality
# VOICE_TOOLS_OPENAI_KEY above also enables OpenAI TTS
```

:::tip
Voice mode works with **zero API keys** for STT. The local model for your language (about 35 MB) downloads automatically on first use.
:::

The first download normally comes from `huggingface.co`. If that host is unavailable on your network, export an accessible mirror in the shell or service that starts Hermes:

```bash
HF_ENDPOINT=https://your-hugging-face-mirror.example
HF_HUB_DISABLE_XET=1
```

Disabling Xet avoids authentication failures from Xet's separate CAS hosts when a mirror is in use. After the model is cached, Hermes loads that snapshot without an online revision check.

---

## CLI Voice Mode

Voice mode is available in both the **classic CLI** (`hermes chat`) and the **TUI** (`hermes --tui`). Behavior is identical across both — same slash commands, same VAD silence detection, same hallucination filter. A TUI attached to the shared gateway reads a reply aloud once it has finished (the classic CLI starts speaking on its first sentence); `/voice on` turns that on when `voice.auto_tts` is set, `/voice tts` toggles it, and the record key cuts a reply being read. The TUI additionally forwards crash-forensic logs to `~/.hermes/logs/` so push-to-talk failures on exotic audio backends can be reported with a full stack trace rather than disappearing silently.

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

### Choosing the microphone and speaker

By default voice mode uses the system default input and output devices. To pick others, run `/voice status`: it shows the devices in use and lists every audio device by number. Then set either device in `~/.hermes/config.yaml`:

```yaml
voice:
  input_device: "USB Microphone"   # device number, or part of its name; null = system default
  output_device: 3                 # used for beeps, the thinking sound and spoken replies
```

The setting covers push-to-talk recording, barge-in listening and the full-duplex listener, in the classic CLI, the TUI, and Desktop voice capture (dictation and Voice Chat). In Desktop, `input_device` matches a browser-listed device by exact ID or by part of its name — the numeric device IDs from `/voice status` are CLI/TUI-only — and a microphone that is not connected falls back to the system default with a notice. A running Desktop call also follows changes: with no `input_device` set it moves to the new system default (put in headphones and keep talking, still muted if you were), and a chosen microphone that is unplugged mid-call hands over to the default. Set it when your system default is a virtual device on Linux: the app cannot record from a virtual sink's monitor and hears only silence. Each one records at the device's own sample rate, so a microphone that refuses 16 kHz still works. Windows lists every device several times, once per audio system (MME, DirectSound, WASAPI, WDM-KS); the plain name is enough, and Hermes opens the MME entry, as the system default does. If a configured name matches no device, `/voice status` shows `NOT FOUND` with the reason. The wake word has its own `wake_word.input_device`. On macOS, Hermes plays sound through `afplay` (PortAudio output raises a media-library permission prompt there), so `output_device` applies to recording only; elsewhere an MP3/OGG reply is decoded with ffmpeg so it plays on the chosen speaker too.

### Grok Voice in the CLI

With `voice.voice_chat_mode: grok-live`, `/voice on` in the classic CLI (`hermes chat`) opens a live call with xAI's Grok Voice instead of push-to-talk: the same engine, persona and hand-off tools as the [Desktop live engines](#desktop-live-voice-engines-gpt-live-grok-voice-gemini-live-elevenlabs-realtime). Grok keeps the conversation itself (greetings, thanks, "are you there?", how a running task is going); every question or request becomes a normal Hermes turn in the open session (with its tools, approvals and memory), and Hermes' answer is spoken word for word. Your words (`🎙`) and what the voice says (`🔊`) are printed as they happen.

```yaml
voice:
  voice_chat_mode: grok-live   # auto stays on push-to-talk in the CLI
  grok_live:
    voice: ara                 # ara | eve | rex | sal | leo
    full_duplex: false         # true = mic stays hot while it speaks (wear headphones)
    idle_pause_seconds: 120    # pause listening after this much silence (0 = never)
```

It needs an xAI credential (`XAI_API_KEY`, `hermes auth add xai`, or `voice.grok_live.api_key`) and the `voice` extra (sounddevice, numpy, websockets). Listening is continuous: **Ctrl+B** pauses and resumes it (and cuts the voice off mid-sentence), Ctrl+C on an idle call ends it, and saying a stop phrase ends the voice chat. A call that cannot connect (no credential, a refused key) says why and falls back to push-to-talk. `auto` keeps the CLI on push-to-talk so an upgrade never starts a metered live call; the TUI (`hermes --tui`) keeps push-to-talk.

### Response guidance

When your reply will be heard rather than read, Hermes adds a short note to that one message telling the model to answer the way it would out loud: one to three short sentences, no markdown, lists, tables or code blocks, each number said once in one unit system, no URLs read aloud ("the details are in the chat" for long content), no announcement of what it is about to do (the spoken acknowledgement already covers the wait), and a reply that starts with the answer. It applies to:

- a spoken turn in the CLI, the TUI or a Desktop voice conversation;
- a messaging chat whose reply goes out as audio (`/voice tts`, `/voice on` for a voice message, or `voice.auto_tts` when the chat has no `/voice` mode).

Typed turns and text-only chats are unchanged. The note rides the user message, never the system prompt, so the prompt cache is unaffected. To make dictation behave like typed input, turn the note off:

```yaml
voice:
  concise_responses: false
```

This does not change speech recognition, language hints, editable transcription, TTS, tool use, the `auxiliary.voice_chat` model route, or conversation history.

In a Desktop voice conversation, if the model goes quiet before saying anything (a tool starts, or about 0.7 seconds pass), Hermes says one short line itself ("Checking that now.", "Working on it." or "One moment.") so you know it heard you. The lines are synthesized with your TTS voice when the conversation starts (and again after a TTS provider or voice change), so the line plays the moment it is due instead of waiting on synthesis. They follow the language you speak (the app's languages and Italian), whatever language the app itself is in. It does this at most once per turn and never after the model has started talking. After that line, a tool that keeps running for more than 4 seconds with no reply yet gets a short progress line for what it is doing ("Searching the web.", "Reading that page.", "Running a command.", "Still working on it."), at most one every 10 seconds; talking over it cuts it like any reply. A long answer is not read out whole: Voice Chat speaks about the first 60 words (of a list, the intro and the first item; of a table or code, the intro) and then says "The full answer is in the chat."; the live engines do the same and let the voice close it in a sentence or two ("there are three more; the full comparison is in the chat"). Speaking while a turn is still running does not throw that work away: a side question ("what's twelve squared?") or "how's it going?" is handed to the running turn as a note, and the agent answers it in one short sentence and carries on. Only a cancel ("stop", "cancel that", "never mind") interrupts the turn. The agent runtime's own status lines ("Operation interrupted: …") are never read aloud. When speech fails (for example the TTS provider rejects your key), the voice strip says so ("Can't speak replies: ElevenLabs rejected the key.") and the reply stays in the chat as text.

### Voice instructions

Tell Hermes how to talk with you in every voice conversation, in your own words. They go with each spoken turn (after the response guidance above, so they win where they differ) and are added to the live persona of every live engine (GPT-Live, Grok Voice, Gemini Live, ElevenLabs Realtime). Typed messages never see them.

```yaml
voice:
  instructions: "I speak English, sometimes Indonesian. Always reply in English."
```

Use them for the language to answer in, how much detail you want read aloud, or how to pronounce names. `voice.instructions` still applies with `concise_responses: false`. `voice.gpt_live.instructions`, `voice.grok_live.instructions`, `voice.gemini_live.instructions` and `voice.elevenlabs_live.instructions` stay as per-engine additions. In the Desktop app both settings are under **Settings → Voice → Conversation**.

### Silence Detection

Two-stage algorithm detects when you've finished speaking:

1. **Speech confirmation** — waits for audio above the RMS threshold (200) for at least 0.3s, tolerating brief dips between syllables
2. **End detection** — once speech is confirmed, triggers after 3.0 seconds of continuous silence

If no speech is detected at all for 15 seconds, recording stops automatically.

Both `silence_threshold` and `silence_duration` are configurable in `config.yaml`. You can also disable the record start/stop beeps with `voice.beep_enabled: false`.

### Ending a voice chat by voice

Say **"stop"** — and nothing else — to end the voice conversation hands-free. Repeating it ("Stop. Stop.") or addressing Hermes ("Hey Hermes, stop") works too. The match is deliberately strict: the whole utterance (case and punctuation ignored) must be a configured phrase, so "stop doing that and try X instead" still reaches the agent normally. Customize the phrase list with `voice.stop_phrases` in `config.yaml` (e.g. `["stop", "goodbye hermes"]`), or set it to `[]` to disable. Phrases can be in any language (e.g. `["отбой", "стоп"]` with `stt.language: ru`). The desktop app honours the same list; while `voice.stop_phrases` is left at its default it also accepts a few English extras ("goodbye", "never mind", "cancel", …), and a customised list replaces them. A voice chat also ends on its own after three consecutive silent cycles (no speech detected).

**Typing** a bare stop phrase while a voice chat is active works the same way on every surface (CLI, TUI, desktop): the message ends the voice chat instead of being sent to the agent. Outside a voice chat, typed "stop" is an ordinary message.

### Room noise is not a turn

Whisper and the cloud speech-to-text engines often write a sentence for a recording in which nobody speaks. When the microphone is open hands-free (Desktop Voice Chat, CLI and TUI voice mode, a Discord voice channel), Hermes first checks the recording with the voice detector that comes with its local engine, whichever engine transcribes. A recording with no speech in it is dropped, and Hermes keeps listening. There is nothing to set up: the detector (about 6 MB), and `ffmpeg` on a machine that has none, are downloaded in the background the first time they are needed, unless `security.allow_lazy_installs` is off for the agent you talk to.

- Only a clear "nobody spoke" drops a recording. Without the detector, or when it cannot tell within 2 seconds, the recording is transcribed as usual.
- A turn you end yourself (the record key, the Voice Chat button, Mute) is always transcribed. So are dictation, voice notes and audio files.
- Speech from a television or from other people is speech, so it can still become a turn. Mute the microphone or end the call when you leave the room.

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

Live transcription covers CLI and TUI voice mode and Desktop dictation. Local transcription, Groq, Mistral, DeepInfra and Gemini keep using the file path. If a live session can't open, or fails mid-recording, Hermes transcribes the recording as usual, so turning this on never loses a take.

**Desktop Voice Chat** streams on its own, without `stt.streaming`: `voice.streaming_stt` (default `auto`) streams each spoken turn whenever the STT provider above has a live wire and credentials, so the transcript is ready about when you stop talking. `on` also streams dictation; `off` sends Voice Chat back to the recorded-clip path. While streaming, the end-of-turn hold follows the live transcript: `voice.endpoint_ms` (default `600`) once what you said reads as finished (sentence punctuation, a question or a command), up to `voice.endpoint_max_ms` (default `1400`) while it trails off ("and", "um", "the", or a bare "stop"). A `voice.silence_duration` you changed still sets a fixed hold. A spoken stop phrase ends the chat only when nothing follows it: "Stop. Actually, what time is it in Tokyo?" interrupts the reply and asks the new question.

**Live words while you speak (Desktop).** Voice Chat, live calls and dictation show what you are saying as you say it, in muted italics above the voice controls, next to a small waveform of your microphone. The words are display only: the transcript that reaches the agent is the same one as without them, and they disappear the moment your message (or the call's "You said" line) appears in the chat. Where they come from: a live engine's own transcription (GPT-Live and Grok while you speak; Gemini Live sends its transcript only once you stop, so it shows the waveform while you talk), the STT wire above for Voice Chat and streamed dictation, and, for a provider with no live wire, the host re-transcribing what you have said so far about every 0.7 s. That re-transcription is on for local Whisper (`local`, `local_command`; it costs CPU only, roughly 4–8× the final transcription's CPU for a 7–13 s sentence) unless `voice.streaming_stt` is `off`. A paid batch API re-bills the audio on every pass (about 2–4× the final transcription's minutes), so it only runs there after you opt into streaming (`voice.streaming_stt: on`, or `stt.streaming: true` for dictation).

### Streaming TTS

When TTS is enabled, the agent speaks its reply **sentence-by-sentence** as it generates text — you don't wait for the full response. This works with **every TTS provider**:

1. Buffers text deltas into complete sentences (min 20 chars)
2. Strips markdown formatting, emoji, and `<think>` blocks
3. Plays audio per sentence in real-time — providers with a chunked PCM API (ElevenLabs, OpenAI) stream raw audio for the lowest time-to-first-word; every other provider (including the default Edge) synthesizes and plays each sentence as it completes

The same pipeline runs in the classic CLI, the TUI, and the desktop app. In a desktop voice conversation the reply text is fed **live** into a per-reply speech WebSocket as the model generates it, so speech overlaps generation — one socket and one audio clock per reply, no per-sentence connection gaps.

### Desktop remote: client-direct voice (lowest-hop path)

When Hermes Desktop is connected to a **remote machine**, audio does not need to be relayed through the machine at all. At voice-session start the desktop fetches the active agent's resolved STT/TTS settings (provider, model, language/voice, and credential) from the machine over the authenticated REST channel (`GET /api/audio/voice-config`) and then calls the providers **directly**:

- **Dictation / voice input:** the mic recording goes straight from your desktop to the agent's STT provider; the resulting *text* is sent to the machine as the prompt. A Voice Chat recording is also sent to the machine, only to check [whether anybody spoke](#room-noise-is-not-a-turn); your words do not wait for a slow connection.
- **Spoken replies:** the reply text is already streaming to the desktop over the chat socket, so the desktop synthesizes it locally with the agent's TTS provider and plays it — the connection to the machine never carries the spoken reply.

There is nothing to configure on the client: the agent you're talking to is the single source of truth for providers and keys, exactly as if the machine had done the work itself. Keys are held in the desktop's memory for the session only — never written to disk on the client.

Providers that can only run on the machine (local transcription, `edge` TTS, command providers, plugins) automatically fall back to the relay path (`/api/audio/transcribe` and the speech WebSocket), as does any older backend without the endpoint. The Webapp (the desktop UI in a browser) always relays: a browser tab cannot call a provider that does not allow cross-origin requests (such as Nous-managed audio), and its keys stay on the host. To force the relay for every provider, turn off **Settings → Voice → Conversation → Call Voice Providers Directly**, or set:

```yaml
voice:
  client_direct: false
```

Client-direct wire support: OpenAI (incl. Nous-managed audio), Groq, Mistral, and DeepInfra via the OpenAI-compatible shapes, xAI Grok STT, and ElevenLabs STT + TTS. xAI configured through OAuth stays on the relay (the OAuth bearer refreshes server-side).

### Desktop: live voice engines (GPT-Live, Grok Voice, Gemini Live, ElevenLabs Realtime)

The chained loop above is one way to wire the desktop voice chat. The others replace the whole STT → turn → TTS chain with **one full-duplex speech-to-speech model** — the "mouth" — while Hermes stays the "brain". The live model listens while it speaks, handles interruptions and background noise itself, stays quiet while you talk (no "mm-hmm"s, and a pause mid-sentence is not the end of your request), and keeps only the conversation itself: greetings, thanks and "are you there?", "how far along are you?" (from the task's progress, without starting another task), and asking which request you mean. Every question or request (facts, arithmetic, follow-ups about what was already said, anything that needs tools, your files, accounts, apps or memory, current information, or starting and steering work) is *delegated* to Hermes, so one brain answers with its memory and tools; an instant acknowledgement covers the wait. Hermes answers as usual — with whatever model and provider the session has selected, the full toolset, memory and approvals.

| Engine | `voice_chat_mode` | Needs | How Hermes' answer is spoken |
|---|---|---|---|
| OpenAI GPT-Live (`gpt-live-1.2` on Nous credits, `gpt-live-1.1` on a key, WebRTC) | `gpt-live` | a ChatGPT sign-in (`hermes auth add openai-codex`) and/or an OpenAI API key (`OPENAI_API_KEY` / `VOICE_TOOLS_OPENAI_KEY` / `voice.gpt_live.api_key`), or a paid Nous account | said by the voice, which is told to keep Hermes' wording, names and numbers; the plan's voice allowance on ChatGPT, $0.05 per minute on a key, per second from Nous credits |
| xAI Grok Voice (`wss://api.x.ai/v1/realtime`) | `grok-live` | a SuperGrok / X Premium+ sign-in (`hermes auth add xai-oauth`), `XAI_API_KEY`, or `voice.grok_live.api_key` | spoken word for word as it streams |
| Google Gemini Live (constrained WebSocket) | `gemini-live` | `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `voice.gemini_live.api_key` | said by the voice, which is told to say it word for word |
| ElevenLabs Realtime (`wss://api.elevenlabs.io/v1/convai/realtime`, OpenAI Realtime protocol) | `elevenlabs-live` | `ELEVENLABS_API_KEY` (the key ElevenLabs TTS/STT use) or `voice.elevenlabs_live.api_key` | the voice is asked to say each sentence word for word; $0.08 per minute plus model tokens, paid from the ElevenLabs plan's credits; a call ends at ElevenLabs' 10-minute session cap and the notice offers **Call again** |

```yaml
voice:
  voice_chat_mode: auto         # auto (new installs) | chained | gpt-live | grok-live | gemini-live | elevenlabs-live
  greeting: true                # the voice says "Hey, what can I do?" when a call connects
  gpt_live:
    auth: auto                  # auto (ChatGPT sign-in, then the API key, then a paid Nous account last) | subscription | api_key | nous
    model: ""                   # unset: gpt-live-1.2 on Nous credits, gpt-live-1.1 on an OpenAI key; a set model
                                #   (gpt-live-1.2 | gpt-live-1.1 | gpt-live-1, deprecated) applies to both; a
                                #   ChatGPT sign-in always runs gpt-live-1.1-codex
    voice: cedar                # cedar, marin, quartz, ripple, vesper, willow, stone, gleam, meridian, …
    instructions: ""            # optional extra persona sentences (tone, pace, language)
  grok_live:
    auth: auto                  # auto (SuperGrok / X Premium+ sign-in first, then the API key) | subscription | api_key
    model: grok-voice-latest
    voice: ara                  # ara, eve, rex, sal, leo
    instructions: ""
  gemini_live:
    model: gemini-3.8-live      # any bidiGenerateContent model your key lists
    voice: Kore                 # Kore, Laomedeia, Puck, Charon, Aoede, …
    instructions: ""
    google_search: false        # let Gemini ground answers itself instead of asking Hermes
    turn_detection: balanced    # patient | balanced | snappy
  elevenlabs_live:
    model: eleven_realtime_v1_mini  # eleven_realtime_v1_mini (fastest) | eleven_realtime_v1_max (reasons first)
    voice: brian                # an ElevenLabs Realtime voice name
    instructions: ""
```

`auto` mounts the first engine whose key resolves **for the profile you are talking to**, in the order GPT-Live, Grok Voice, Gemini Live, and falls back to chained when none does. Signing in to a Nous account with paid access makes GPT-Live ready, so `auto` mounts it on your Nous credits when you have no ChatGPT sign-in or OpenAI key (or they cannot take the call), the same way signing in to Nous makes Nous the speech-to-text and text-to-speech default. ElevenLabs Realtime is never picked by `auto` (many profiles hold an ElevenLabs key for speech alone); select it explicitly. New installs default to `auto`; an existing config that never picked an engine is pinned to `chained` on upgrade, so nothing starts billing a live voice model unasked. The composer's voice menu lists every engine with the one `auto` would pick, and greys out the ones without a key; Settings → Voice → **Call Type** is the same switch. In the redesigned Desktop and Webapp, the line under **Call Type** tells you what the call button starts. Choose **Set up** on an engine to see its account, model, voice and instructions without changing the call type. Configured engines open automatically, and searching for a voice setting opens its engine. An engine selected explicitly without its key falls back to chained with a notice. A key being present is not proof the vendor accepts it: when `auto`'s engine refuses the session (a rejected key, an account without access, a vendor outage), that call moves on to the next engine with a key, then to chained, and one notice says which engine it used and why. An engine you chose explicitly is never swapped: its failure is reported with the vendor's reason.

Grok Voice, Gemini Live and ElevenLabs Realtime run on your own xAI, Google or ElevenLabs account. GPT-Live runs on your own ChatGPT sign-in or OpenAI key, or on a paid Nous account's credits (see [GPT-Live on Nous credits](#gpt-live-on-nous-credits)). The chained loop works with Nous alone (Nous-managed speech-to-text and text-to-speech). In the voice menu, an engine without a credential has a row that opens **Settings → Providers → API keys** on that vendor's key, and GPT-Live and Grok Voice also get a sign-in row.

#### Subscription or API key

GPT-Live and Grok Voice run on either a consumer subscription sign-in (ChatGPT for GPT-Live; SuperGrok / X Premium+ through `hermes auth add xai-oauth` for Grok Voice) or your own API key. `voice.gpt_live.auth` and `voice.grok_live.auth` choose, per engine:

| `auth` | Uses | When a credential cannot take the call (refused, allowance used up, rejected key, server error, no connection) |
|---|---|---|
| `auto` (default) | the sign-in first, then the API key; on GPT-Live a paid Nous account last | the call moves to the next credential (the API key, billed per minute; on GPT-Live then your Nous credits, billed per second) and a notice says so |
| `subscription` | the sign-in only | the call does not start; the notice offers **Use <vendor> API key**, which switches the engine to `api_key` |
| `api_key` | the API key only (`voice.<engine>.api_key`, else the env/Keys-page key) | the vendor's error |
| `nous` (GPT-Live only) | your Nous credits only | the gateway's reason (see below) |

With `auth: auto` (the default), GPT-Live runs on your own credentials first, your ChatGPT sign-in then your OpenAI key, and on your Nous account (paid access) last. When an earlier credential cannot take the call (ChatGPT refuses it or the voice allowance is spent, OpenAI rejects the key or is out of quota, a server error, or no connection), the call moves on to the next one with a notice that names both and the reason, so a ChatGPT-plan or key user whose own credential fails keeps talking on Nous credits (billed per second). When Nous, the last credential, cannot take the call either, the call fails with the gateway's reason. An explicit pick never moves: `auth: subscription`, `api_key` or `nous` fails with the reason, and a rejected OpenAI key under `api_key` is reported, never replaced.

In the Desktop app, **Settings → Voice → Conversation** shows, under the engine picker, each live engine's sign-in and key (connected or not, with **Sign in** and **Add API key** buttons), the choice above, and which credential the next call will use. The status route reports the same per engine (`auth`, `credentials.subscription`, `credentials.api_key`, `source`), never the credentials. Gemini Live has no subscription option: no Google plan covers the Live API (the Google AI plan in other apps is a text-models-only pilot), so it always needs a Gemini API key. ElevenLabs Realtime likewise runs only on an ElevenLabs API key, billed to that plan's credits.

**Update Desktop and Hermes together.** The voice engines, the per-engine sign-in and key rows and the `auth` choice are served by the Hermes backend the app talks to, local or remote. A backend older than the app shows no account rows under the engine picker and cannot start an engine it does not know yet (such as ElevenLabs Realtime); run `hermes update` on that machine.

How it works: the vendor key never leaves the machine. For GPT-Live the machine exchanges the desktop's WebRTC offer for the session (`POST /api/audio/voice-live/session`); for Grok Voice, Gemini Live and ElevenLabs Realtime it mints a short-lived token with the persona and the hand-off tools (`ask_hermes`, `steer_hermes`, `cancel_hermes`) locked in, and the desktop dials the vendor with that token. The token fetch is prewarmed when you hover the voice button, so a call starts without waiting on it. Each delegation becomes a normal turn on the open chat (the bubble shows what you said; the recent spoken exchange rides the model input as a per-turn note, never the system prompt, so the reply is speakable prose); `steer_hermes` redirects the turn already running. The voice acknowledges a hand-off by restating it in a few words ("I'll grab the top three stories from Hacker News.") and stays conversational while Hermes works: it keeps up small talk itself, and a side question goes to Hermes without stopping or restarting that task (the voice only acknowledges it): GPT-Live's joins the running task as a note, and Grok Voice, Gemini Live and ElevenLabs Realtime ask it right after the task's result, and confirms a change or a cancel out loud. Tool activity is fed to the voice as quiet context so it can tell you what is happening if you ask; a task that runs 12 seconds with nobody speaking gets one short spoken progress line from that context, then at most one every 20 seconds, never while you talk. The answer is streamed back sentence by sentence, but never over you: while you are talking, or the voice is answering something you just asked, the rest of the answer waits for a quiet moment (and is dropped if you have since asked for something new). Hanging up does not stop a delegated turn: it finishes in the chat. When the turn stops to ask you something (a clarify question) or for permission (a command, folder or site approval), every Desktop voice chat, live or chained, asks it out loud once ("Which table should I book? Your options: 1, 7 pm; 2, 8 pm." / "Hermes wants to run …. Should it go ahead? Say yes or no.") and your next words answer it: a choice by name or position ("the second one", "option 3", "the last"), or "yes / go ahead" and "no / don't" for an approval. The card on screen keeps working as usual. Saying the stop phrase ends the conversation.

GPT-Live on a ChatGPT subscription: with no OpenAI key, GPT-Live runs on the profile's ChatGPT sign-in (the same one ChatGPT models use) as `gpt-live-1.1-codex` (the id the Codex app sends), dialed through ChatGPT's own voice-call endpoint, and the voice menu's "Sign in with ChatGPT" row starts that sign-in. With `auth: auto` the sign-in is used even when an OpenAI key exists; the key (then, on a paid Nous account, your Nous credits) takes over when ChatGPT cannot take the call: it refuses it, the plan's weekly voice allowance is spent (ChatGPT answers 429 "Voice is unavailable until usage resets…"), or it errors or cannot be reached. That endpoint has its own voice catalog (`sol`, `arbor`, `breeze`, `cove`, `ember`, `juniper`, `maple`, `spruce`, `vale`); an API-only `voice.gpt_live.voice` such as `cedar` is left out and ChatGPT's default voice speaks. A call on an OpenAI key or Nous credits, also one that took over from ChatGPT, replaces a voice from that catalog with `cedar`; the saved setting stays. The status route reports which credential is in use (`source`: `voice.gpt_live.api_key`, `OpenAI API key`, `ChatGPT subscription` or `Nous subscription`).

#### GPT-Live on Nous credits

Signed in to a Nous account with paid access (a subscription or purchased credits), GPT-Live runs through the Nous tool gateway (`tool-gateway.<your tool gateway domain>/api/passthrough/openai-live`), billed per second to your Nous credits, with no ChatGPT sign-in or OpenAI key needed. With `voice_chat_mode: auto` and `voice.gpt_live.auth: auto` (both the defaults), the call button starts GPT-Live on Nous as soon as you sign in when you hold no ChatGPT sign-in or OpenAI key, and Settings → Voice shows GPT-Live as *Ready: signed in to Nous*; with either of those, they go first and Nous takes the call when they cannot. A choice you made stays: a config pinned to `chained`, another engine, or `auth: subscription`/`api_key` is never changed by signing in. Free Nous accounts cannot use it; their call button keeps Voice Chat (Nous speech-to-text and text-to-speech). The session is the same API session a key opens, on `gpt-live-1.2` unless `voice.gpt_live.model` names another model (the API voices such as `cedar` and `marin`, the same `session.*` data-channel events, client delegation); your Nous login stays on the machine, as a key would. Hanging up stops your microphone and the voice at once, tells the session to close, and asks the gateway once to end it, with the Nous login that opened the call (so switching Nous accounts mid-call still closes it). A close the gateway does not confirm is not retried: the gateway settles unclosed sessions itself within about five minutes, so a missed close costs at most a few minutes of billing. An expired Nous login is shown as one that refreshes when a call starts (status never refreshes it); the call refreshes it and, if the account turns out to have no paid access, says so. There is no fixed session cap while your credits last, but OpenAI ends any single session after 2 hours. `gpt-live-1.2` can also take live video, but the Nous gateway cannot bill it yet and refuses a call that offers video; Hermes calls are audio only.

When the gateway refuses the call, the notice says why: **402**, you are out of Nous credits (top up, or add an OpenAI key); **403**, the account has no paid access (free accounts cannot use it); **429**, too many live calls are open on your account. The status route reports `credentials.nous` (a paid Nous account can run GPT-Live) and `source: "Nous subscription"` when the next call would use it, never the token.

Not supported in these modes: the Nous-managed audio proxy for speech-to-text and text-to-speech (GPT-Live on Nous credits uses its own gateway route), the CLI/TUI (`/voice` keeps the chained loop), and the `tts` tool (it keeps using `tts.provider`).

### Voice chat model

Spoken turns can run on a different (usually faster) model than the one you type to. Set the `voice_chat` auxiliary slot, in Settings → Models → Auxiliary models on Desktop, in `hermes model` → Auxiliary models, or in config.yaml:

```yaml
auxiliary:
  voice_chat:
    provider: openrouter          # "auto" = the session's model (default)
    model: google/gemini-3-flash-preview   # empty with a provider = that provider's fast model
    reasoning_effort: none        # default: reasoning off on voice turns ("" = the session's)
```

Reasoning is off on voice turns by default, also when the slot is left on `auto` and the session's model answers: a fast spoken reply matters more than a thought-through one. A model that cannot switch reasoning off (gpt-6-astra, mandatory-thinking Claude, routes whose catalog marks it mandatory) gets its lowest accepted level instead, and a route that rejects the disable at runtime is remembered for the next voice turn. When GPT-Live, Grok Voice or Gemini Live hands a task to Hermes, that delegation runs with the same effort on the session's own model (never the voice chat model). The next typed turn sends the session's effort again.

The cost: on native Anthropic, voice and typed turns with different thinking settings use different message-cache namespaces, so each switch rewrites the conversation prefix. Set any level, or `""` to inherit the session's thinking on voice turns and delegations (one cache namespace, slower replies).

It applies to every chained voice turn: CLI and TUI voice mode, the Desktop voice conversation, and voice notes on messaging platforms. The voice turn has the full toolset; only the model answering it changes. The next typed message goes back to the session's model, and so do memory and skill reviews after the turn. Usage is recorded under the `voice_chat` task, so the session keeps the model you picked as its own.

The voice model never forces a compaction: when the conversation is already larger than its context window, that turn runs on the session's model and a one-time notice says so. The live voice engines ignore this slot, because there the voice layer already is the fast model and delegates real work to the session's model.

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

# The local engine comes with Hermes; no STT API key is needed.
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

### Grok Voice in voice channels

With `voice.grok_live.discord: true`, `/voice join` puts Grok Voice in the call instead of the record → STT → agent → TTS loop: it converses in the channel and hands real work to Hermes as turns in the bound text channel's session, then says Hermes' answer. The join reply names the pipeline that engaged, and a call that loses Grok Voice for good falls back to classic transcription with a note in the text channel.

```yaml
voice:
  grok_live:
    discord: true
    require_wake_name: auto      # auto: with 2+ people in the call, start or end with a wake name
    wake_names: []               # extra names; the bot's own name and "Hermes" always count
    discord_text_mirror: false   # true: also post Hermes' answers to the text channel
```

With two or more people in the channel, only an utterance that starts or ends with a wake name ("Hermes, check the build") can start work, so a side conversation never does. Hand-offs are voice-only by default (no `[Voice]` echo, no tool-progress bubbles in the text channel); the session history keeps the full text either way. The voice needs the voice mixer, which is installed for the call automatically, and an xAI credential on the gateway host.

### Optional Discord transcription modes

`discord.voice_stt.mode` defaults to `configured`, preserving the normal STT
provider and native agent-turn policy. A fresh voice-channel join can opt into
`openai_contextual` or `openai_live_high`. Both require `stt.enabled: true`.
Changing the mode while connected does not replace the latched mode; leave and
rejoin to apply it. The default keeps native Grok Voice and its mixer when
configured. Selecting either OpenAI mode gives it the microphone for that join;
Grok Voice does not run alongside it.

```yaml
discord:
  voice_stt:
    mode: configured  # configured | openai_contextual | openai_live_high
```

`openai_contextual` converts completed utterances through the normal validated
file pipeline and explicitly selects the OpenAI backend with `gpt-transcribe`.
It retains preprocessing, cleanup, and `pre_transcription` hooks (source:
`discord`). The OpenAI backend uses the stored STT selection for billing:
with `stt.provider` unset or set to `nous`, only the managed audio route is
eligible, even if a direct OpenAI key is available. Any other stored provider
(including `local`) uses the configured OpenAI credentials and endpoint for
this opt-in, which can incur charges. The native GPT context fields apply
only when the final model and actual client endpoint qualify. A failed request
never activates another configured STT provider.

`openai_live_high` streams explicitly mapped, currently authorized speaker PCM
to the fixed direct OpenAI WebSocket endpoint. It requires a direct key from
`stt.openai.api_key`, `VOICE_TOOLS_OPENAI_KEY`, or `OPENAI_API_KEY`, in that
precedence order. A configured foreign `stt.openai.base_url` is rejected before
any key is used or an alternative key is considered. It never uses a managed
fallback or retries through another billing route. This opt-in can incur direct
OpenAI transcription charges independently of the chat model.

Live mode uses `session.update`, session type `transcription`, 24 kHz mono PCM,
null turn detection, `gpt-live-transcribe`, and `delay: high`. Context defaults
come from `stt.openai.prompt`, `keywords`, and `languages`; overrides may be set
under `discord.voice_stt.openai_live`. Language syntax validation does not prove
provider support. The [model-specific live guide](https://developers.openai.com/api/docs/guides/realtime-transcription)
demonstrates this contract, while the SDK's delay comment still names only
`gpt-realtime-whisper`; the documented example and that SDK comment disagree.
Availability, entitlement, and audio quality have not been verified with paid calls.

Capture is capped at 60 seconds per utterance, with at most four SSRC buffers,
five seconds of queued PCM, and four live speaker sessions. Commits require the
entire captured source to have streamed successfully. Remap, pause, receiver
replacement, revoked authorization, or disabled STT invalidate pending work.
Authorization, enablement, source generations, and receiver/controller identity
are checked for each append and commit, including leave-time flush. An already
started send cannot be recalled. Disabling STT closes live sessions; rejoin to
create a new live controller after re-enabling it.

Connection, send, and completion limits are 10, 5, and 20 seconds; sessions roll
over between turns after 3300 seconds. `discord.voice_stt.openai_live.send_timeout_seconds`,
`discord.voice_stt.openai_live.completion_timeout_seconds`, and
`discord.voice_stt.openai_live.max_session_seconds` may lower their respective
limits but cannot raise them. `discord.voice_stt.openai_live.model` and
`discord.voice_stt.openai_live.delay` must remain `gpt-live-transcribe` and `high`. Early event storage is bounded to 16 item IDs, eight
events per ID, and 64 completed-item tombstones. Redirects are rejected and the
transport logger does not propagate handshake or audio/transcript payload logs.

Live mode consumes raw decoded PCM: it does not pass through file preprocessing,
silence trimming, or `pre_transcription` hooks. Unmapped, incomplete, dropped, or
failed live turns are discarded without a paid file-transcription fallback.
`configured` retains native single-member inference when Discord omits SPEAKING;
the explicit modes require a SPEAKING identity mapping.

### Text Channel Integration

When the bot is in a voice channel:

- Transcripts appear in the text channel: `[Voice] @user: what you said`
- Agent responses are sent as text in the channel AND spoken in the VC
- The text channel is the one where `/voice join` was issued
- Running `/voice join` from another text channel moves the binding there; speech captured before the move, whether still being transcribed or not yet finished, is dropped, not posted to the new channel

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
  max_recording_seconds: 120       # Maximum recording length (CLI, TUI, Desktop); 0 = no limit
  auto_tts: false                  # Enable automatic spoken replies in gateway chats
  auto_tts_mode: "all"             # "all" (legacy default) | "voice_only"
  concise_responses: true          # Brief, speakable replies when the reply is heard (CLI, TUI, Desktop, messaging)
  instructions: ""                 # Your own words for every voice conversation (spoken turns + every live engine)
  beep_enabled: true               # Play record start/stop beeps
  beep_volume: 0.3                 # Beep loudness, 0.0-1.0 (also the thinking sound's)
  thinking_sound: true             # Soft bubble sound while the agent works
  silence_threshold: 200           # RMS level (0-32767) below which counts as silence
  silence_duration: 3.0            # Seconds of silence before auto-stop
  streaming_stt: "auto"            # Desktop Voice Chat live STT: auto | on (also dictation) | off
  endpoint_ms: 600                 # Desktop Voice Chat hold once the live transcript reads finished
  endpoint_max_ms: 1400            # ...and while it trails off ("and", "um")
  stop_phrases: ["stop"]           # Saying one of these and nothing else ends the voice chat; [] disables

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
  provider: "local"                  # "local" (free) | "groq" | "openai" | "mistral" | "xai" | "elevenlabs" | "deepinfra" | "gemini"; unset = autodetect
  language: "en"                     # global hint for every provider; set "" to auto-detect
  local:
    model: "tinyasr"                 # tinyasr, or a Whisper size: tiny, base, small, medium, large-v3, turbo
    language: ""                     # optional ISO-639-1 hint; blank = detected per clip (Whisper: stt.language)
  groq:
    language: ""                     # optional ISO-639-1 hint; blank = stt.language, then HERMES_LOCAL_STT_LANGUAGE, then auto-detect
  elevenlabs:
    model_id: "scribe_v2"            # scribe_v2 | scribe_v1
    language_code: ""                # ISO-639-3 hint ("eng", "spa"); blank = stt.language
    tag_audio_events: false          # mark (laughter), (applause) ... in the transcript
    diarize: false                   # label who is speaking
  # model: "whisper-1"              # Legacy: used when provider is not set

# Text-to-Speech
tts:
  provider: "edge"                 # "edge" (free) | "elevenlabs" | "openai" | "neutts" | "minimax" | "mistral" | "gemini" | "xai" | "deepinfra" | "kittentts" | "piper"
  edge:
    voice: "en-US-AriaNeural"      # 322 voices, 74 languages
  elevenlabs:
    voice_id: "pNInz6obpgDQGcFmaJgB"    # Adam
    model_id: "eleven_multilingual_v2"   # or eleven_v3, eleven_flash_v2_5, ... (Desktop Settings → Voice accepts any model id)
  openai:
    model: "gpt-4o-mini-tts"
    voice: ""                      # unset: marin (gpt-*-tts on OpenAI / Nous), alloy (tts-1, custom base_url)
    instructions: "Speak warmly and conversationally, at a natural, relaxed pace."  # gpt-*-tts models only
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
  deepinfra:
    model: ""                      # blank = the first text-to-speech model DeepInfra lists
    voice: "default"
```

Blank provider language settings inherit the global `stt.language` value (default `"en"`) before consulting the environment. See [STT language resolution](../configuration.mdx#speech-to-text-stt) for the auto-detection conditions and command-backend limits.

### Environment Variables

```bash
# Speech-to-Text providers (local needs no key)
# The local engine comes with Hermes; no STT API key is needed.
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

Cloud providers cap a single request: OpenAI and Groq accept 25 MB, Mistral 500 MB (60 minutes), xAI 500 MB, Gemini 70 MB and ElevenLabs just under 5 GB. Some OpenAI models also have a practical length limit per request: about 7.5 minutes for `gpt-4o-transcribe` and `gpt-4o-mini-transcribe` (their 2,000-token output ceiling) and 10 minutes for `whisper-1` (so each request finishes inside the default 60 s timeout). When a voice note, audio attachment or voice-mode recording is over the active provider's limit, Hermes first re-encodes it to compact 16 kHz mono AAC, which fits most recordings into one request. If it is still too large, Hermes splits it at pauses, transcribes the pieces in order and joins the text. Local providers have no upload limit and are never split. ffmpeg is required for both steps.

### OpenAI transcription prompts and keywords

For the Python STT pipeline, `gpt-transcribe` accepts a contextual prompt and vocabulary keywords:

```yaml
stt:
  provider: openai
  prompt: "General vocabulary for prompt-capable providers."
  openai:
    model: gpt-transcribe
    prompt: "A discussion of Hermes and Nous Research."
    keywords: ["Hermes", "Nous Research"]
```

The added `stt.openai.prompt` and `stt.openai.keywords` settings apply only
when the final model is exactly `gpt-transcribe` and the constructed SDK client's base
URL is `https://api.openai.com/v1` (optional trailing slash, default or port 443,
no user information, query, or fragment). Custom and managed compatible endpoints
retain the generic `stt.prompt`; native prompt and keyword fields are not added there.
These settings do not change provider selection, language mapping, endpoints, or credentials.

A `pre_transcription` hook may change the model before context is chosen. A hook's
explicit prompt wins; `{"prompt": ""}` clears the prompt and prevents configured
prompt fallback, even when another hook changes the model. Otherwise the native
OpenAI prompt takes precedence over the generic prompt. Hooks merge fields in
registration order, with the last valid string for each field winning.

Hermes checks the effective, untruncated native prompt against its **5000-character
acceptance ceiling**, then retains the existing **896-character tail cap** (224 times
4 characters). Only that tail is sent. The ceiling is a Hermes limit, not a claim
about the provider's numeric maximum or full forwarding of 5000 characters.

Keywords accept a string or a list of strings. A single integer saved by the CLI
is treated as one keyword. Use a list of quoted strings to preserve leading zeros.
CLI JSON-list strings are decoded,
for example:

```bash
hermes config set stt.openai.keywords '["Hermes", "Nous Research"]'
```

A string beginning with `[` after leading whitespace is reserved for JSON-list
syntax; malformed JSON is rejected. For a literal bracket-prefixed keyword, use
an explicit list, such as `keywords: ["[Hermes]"]`.

Non-string list members are rejected. Keywords must not contain `<`, `>`, carriage
returns, or line feeds, including at their edges before whitespace is trimmed.
Hermes sends `prompt` as the SDK argument and merges `keywords` into a copied
`extra_body`, preserving unrelated fields.

`gpt-transcribe` receives comma-separated hints as separate entries in `languages`.
Models with a single `language` field auto-detect when several hints are set.
Native language-array support, automatic detection, config roundtrips,
and multipart coverage are credited separately to itkonen's
[#103867](https://github.com/NousResearch/hermes-agent/pull/103867).

See OpenAI's [speech-to-text guide](https://developers.openai.com/api/docs/guides/speech-to-text)
and [transcription create reference](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create).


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

- Verify STT is available: run `hermes tools` → Speech-to-Text (local needs no key) or set `GROQ_API_KEY` / `VOICE_TOOLS_OPENAI_KEY`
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
