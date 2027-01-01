---
sidebar_position: 8
title: "Use Voice Mode with Hermes"
description: "A practical guide to setting up and using Hermes voice mode across CLI, Telegram, Discord, and Discord voice channels"
---

# Use Voice Mode with Hermes

Python dependency commands on this page use a
[PM-prepared source checkout](../reference/package-management.md#developer-workflow).
After a dependency change, reactivate the checkout and restart Hermes.

This guide is the practical companion to the [Voice Mode feature reference](../user-guide/features/voice-mode.md).

If the feature page explains what voice mode can do, this guide shows how to actually use it well.

:::tip
[Nous Portal](../integrations/nous-portal.md) bundles both the LLM and TTS through one OAuth — voice mode works end-to-end with no extra credentials.
:::

## What voice mode is good for

Voice mode is especially useful when:
- you want a hands-free CLI workflow
- you want spoken responses in Telegram or Discord
- you want Hermes sitting in a Discord voice channel for live conversation
- you want quick idea capture, debugging, or back-and-forth while walking around instead of typing

## Choose your voice mode setup

There are four different voice experiences in Hermes.

| Mode | Best for | Platform |
|---|---|---|
| Interactive microphone loop | Personal hands-free use while coding or researching | CLI |
| Voice replies in chat | Spoken responses alongside normal messaging | Telegram, Discord |
| Live voice channel bot | Group or personal live conversation in a VC | Discord voice channels |
| Dictation (voice typing) | Speaking a message into the composer instead of typing | Desktop |

A good path is:
1. get text working first
2. enable voice replies second
3. move to Discord voice channels last if you want the full experience

## Step 1: make sure normal Hermes works first

Before touching voice mode, verify that:
- Hermes starts
- your provider is configured
- the agent can answer text prompts normally

```bash
hermes
```

Ask something simple:

```text
What tools do you have available?
```

If that is not solid yet, fix text mode first.

## Step 2: install the right extras

### CLI microphone + playback

```bash
cd ~/.hermes/hermes-agent && python -c "import pm; pm.sync_venv(['voice'], explicit=True)"
```

### Messaging platforms

```bash
cd ~/.hermes/hermes-agent && python -c "import pm; pm.sync_venv(['messaging'], explicit=True)"
```

### Premium ElevenLabs TTS

```bash
cd ~/.hermes/hermes-agent && python -c "import pm; pm.sync_venv(['tts-premium'], explicit=True)"
```

### Local NeuTTS (optional)

The declared `neutts` dependency requires Python below 3.14. The Hermes runtime
requires Python 3.14, so requesting this extra does not install NeuTTS there.
Choose a compatible provider. A separately managed NeuTTS command provider
needs its own supported Python environment.

### Combined voice and messaging setup

```bash
python -c "import pm; pm.sync_venv(['voice', 'messaging', 'tts-premium', 'edge-tts'], explicit=True)"
```

The `all` extra is not every optional feature. It does not include these voice
and messaging extras.

## Step 3: install system dependencies

### macOS

```bash
brew install portaudio ffmpeg opus
brew install espeak-ng
```

### Ubuntu / Debian

```bash
sudo apt install portaudio19-dev ffmpeg libopus0
sudo apt install espeak-ng
```

Why these matter:
- `portaudio` → microphone input / playback for CLI voice mode
- `ffmpeg` → audio conversion for TTS and messaging delivery
- `opus` → Discord voice codec support
- `espeak-ng` → phonemizer backend for NeuTTS

## Step 4: choose STT and TTS providers

Hermes supports both local and cloud speech stacks.

### Easiest / cheapest setup

Use local STT and free Edge TTS:
- STT provider: `local`
- TTS provider: `edge`

This is usually the best place to start.

### Environment file example

Add to `~/.hermes/.env`:

```bash
# Cloud STT options (local needs no key)
GROQ_API_KEY=***
VOICE_TOOLS_OPENAI_KEY=***

# Premium TTS (optional)
ELEVENLABS_API_KEY=***
```

### Provider recommendations

#### Speech-to-text

- `local` → best default for privacy and zero-cost use
- `groq` → very fast cloud transcription
- `openai` → good paid fallback

#### Text-to-speech

- `edge` → free and good enough for most users
- `neutts` → free local/on-device TTS
- `elevenlabs` → best quality
- `openai` → good middle ground
- `mistral` → multilingual, native Opus

### If you use `hermes setup`

Setup requests declared Python extras through PM. It cannot override their
Python-version or platform markers:

The declared `neutts` dependency requires Python below 3.14. The Hermes runtime
requires Python 3.14, so requesting this extra does not install NeuTTS there.
Choose a compatible provider. A separately managed NeuTTS command provider
needs its own supported Python environment.

Select another provider if a dependency cannot run on your platform.

## Step 5: recommended config

```yaml
voice:
  record_key: "ctrl+b"
  submit_mode: "direct"  # TUI: direct | draft
  max_recording_seconds: 120
  auto_tts: false
  auto_tts_mode: "all"  # all (legacy default) | voice_only
  concise_responses: true
  beep_enabled: true
  silence_threshold: 200
  silence_duration: 3.0

stt:
  provider: "local"
  local:
    model: "tinyasr"

tts:
  provider: "edge"
  edge:
    voice: "en-US-AriaNeural"
```

This is a good conservative default for most people.

In the TUI, `voice.submit_mode` controls what happens after transcription:

- `direct` (default) submits the transcript immediately.
- `draft` puts the transcript in the composer so you can edit or cancel it before pressing Enter.

For editable voice drafts, set:

```yaml
voice:
  submit_mode: "draft"
```

If you want local TTS instead, switch the `tts` block to:

```yaml
tts:
  provider: "neutts"
  neutts:
    ref_audio: ''
    ref_text: ''
    model: neuphonic/neutts-air-q4-gguf
    device: cpu
```

## Use case 1: CLI voice mode

## Turn it on

Start Hermes:

```bash
hermes
```

Inside the CLI:

```text
/voice on
```

### Recording flow

Default key:
- `Ctrl+B`

Workflow:
1. press `Ctrl+B`
2. speak
3. wait for silence detection to stop recording automatically
4. Hermes transcribes and responds
5. if TTS is on, it speaks the answer
6. the loop can automatically restart for continuous use

### Useful commands

```text
/voice
/voice on
/voice off
/voice tts
/voice status
```

### Good CLI workflows

#### Walk-up debugging

Say:

```text
I keep getting a docker permission error. Help me debug it.
```

Then continue hands-free:
- "Read the last error again"
- "Explain the root cause in simpler terms"
- "Now give me the exact fix"

#### Research / brainstorming

Great for:
- walking around while thinking
- dictating half-formed ideas
- asking Hermes to structure your thoughts in real time

#### Accessibility / low-typing sessions

If typing is inconvenient, voice mode is one of the fastest ways to stay in the full Hermes loop.

## Tuning CLI behavior

### Silence threshold

If Hermes starts/stops too aggressively, tune:

```yaml
voice:
  silence_threshold: 250
```

Higher threshold = less sensitive.

### Silence duration

If you pause a lot between sentences, increase:

```yaml
voice:
  silence_duration: 4.0
```

### Record key

If `Ctrl+B` conflicts with your terminal or tmux habits:

```yaml
voice:
  record_key: "ctrl+space"
```

## Use case 2: voice replies in Telegram or Discord

This mode is simpler than full voice channels.

Hermes stays a normal chat bot, but can speak replies.

### Start the gateway

```bash
hermes gateway
```

### Turn on voice replies

Inside Telegram or Discord:

```text
/voice on
```

or

```text
/voice tts
```

### Modes

| Mode | Meaning |
|---|---|
| `off` | text only |
| `voice_only` | speak only when the user sent voice |
| `all` | speak every reply |

### When to use which mode

- `/voice on` if you want spoken replies only for voice-originating messages
- `/voice tts` if you want a full spoken assistant all the time

### Good messaging workflows

#### Telegram assistant on your phone

Use when:
- you are away from your machine
- you want to send voice notes and get quick spoken replies
- you want Hermes to function like a portable research or ops assistant

#### Discord DMs with spoken output

Useful when you want private interaction without server-channel mention behavior.

## Use case 3: Discord voice channels

This is the most advanced mode.

Hermes joins a Discord VC, listens to user speech, transcribes it, runs the normal agent pipeline, and speaks replies back into the channel.

## Required Discord permissions

In addition to the normal text-bot setup, make sure the bot has:
- Connect
- Speak
- preferably Use Voice Activity

Also enable privileged intents in the Developer Portal:
- Presence Intent
- Server Members Intent
- Message Content Intent

## Join and leave

In a Discord text channel where the bot is present:

```text
/voice join
/voice leave
/voice status
```

### What happens when joined

- users speak in the VC
- Hermes detects speech boundaries
- transcripts are posted in the associated text channel
- Hermes responds in text and audio
- the text channel is the one where `/voice join` was issued

### Best practices for Discord VC use

- keep `DISCORD_ALLOWED_USERS` tight
- use a dedicated bot/testing channel at first
- verify STT and TTS work in ordinary text-chat voice mode before trying VC mode

## Use case 4: Desktop dictation (voice typing)

The Desktop app has two voice paths: voice conversations (a spoken turn to the agent) and dictation (your voice becomes the text in the composer). This section covers dictation, which is the fastest way to get long, mixed-language messages into a chat without typing.

### What you need

The local path needs **no API key**. The `faster-whisper` model (~150 MB for `base`, more for larger models) downloads automatically on first use, and dictation then works offline.

```yaml
stt:
  provider: local
  language: ""             # "" = auto-detect; recommended for mixed-language speech.
                           # default "en" biases every provider toward English even if
                           # a provider-specific hint is set, so single-language users
                           # can keep "en" (or "zh", "fr", ...) instead.
  local:
    model: small           # tiny | base | small | medium | large-v3 | turbo
    language: ""           # blank inherits stt.language (set above); then HERMES_LOCAL_STT_LANGUAGE; then auto-detect
```

Pick the model by trade-off:

| Model | Feel | Good for |
|---|---|---|
| `tiny` / `base` | fastest, weakest | short commands, quiet rooms |
| `small` | good balance on Apple Silicon | everyday bilingual dictation |
| `medium` / `large-v3` | slower, most accurate | names, technical vocabulary, accents |
| `turbo` | fast, near-`large-v3` | if download size and latency are acceptable |

### Zero-cost cloud alternative: Groq Whisper

Groq hosts `whisper-large-v3-turbo` (default) and `whisper-large-v3` on a free tier. Create a key at `console.groq.com`, put `GROQ_API_KEY=...` in `~/.hermes/.env`, then:

```yaml
stt:
  provider: groq
```

This is the best free option when local transcription is not accurate enough for your accent or your mix of languages.

### Real-time subtitles while you dictate (Desktop)

This is the feature that makes Desktop dictation feel live: **while you speak, your words appear on screen as subtitles in muted italics above the voice controls, next to the mic waveform — free, offline, no API key, and on by default.** For local Whisper it is produced by re-transcribing what you have said so far about every 0.7 s (CPU only, roughly 4-8x the CPU of the final transcription). The live text is the same text the agent receives; it just appears early. The final transcript is submitted when you stop speaking, exactly as before.

If the machine works too hard or the subtitles feel jumpy, turn the live preview off — the transcript that reaches the agent is unchanged:

```yaml
voice:
  streaming_stt: off       # "auto" (default) | "on" | "off"
```

Providers with a live wire (`openai`, `xai`, `elevenlabs`, streaming plugins) can stream the subtitles instead of re-transcribing: set `stt.streaming: true` (or `voice.streaming_stt: on`). Local Whisper and Groq keep using the file path for the final transcript — a recorded clip is transcribed when you stop — which is fine for normal composer dictation.

### Troubleshooting

- **Config edits seem ignored.** Restart the Desktop app after changing `stt.*` or `voice.*`; the voice subsystem reads its config at session start.
- **Mixed-language dictation comes out wrong.** If global `stt.language` is `"en"`, English is biased even when the provider-specific `language` is blank. Set global `stt.language: ""` for auto-detection, or set the provider-specific hint to the language you actually speak.
- **Dictation is slow on `large-v3`.** Drop to `small` or `turbo`, or switch to Groq's free hosted models.
- **Apple Silicon runs local Whisper on CPU (int8), not MPS.** The transcriber deliberately loads on CPU to avoid native device autodetection crashes, so a `device: mps` hint is not honored and GPU-class speed is not what local Whisper gives you. The Desktop's live-words preview re-transcribes on that same CPU path; if the fan spins up or text lags, set `voice.streaming_stt: off`.
- **Nothing is recognized at all.** Check `hermes doctor` and the microphone permission for the Desktop app in macOS System Settings → Privacy & Security.

Verified on macOS 27 (Apple Silicon), Hermes Desktop v1.1.2, cua-driver 0.87.0: local Whisper (`turbo`, then `small`) on CPU int8 transcribes mixed Chinese/English dictation responsively, and the Desktop's live-words preview keeps up, once the app has been restarted after the config change.

## Voice quality recommendations

### Best quality setup

- STT: local `large-v3` or Groq `whisper-large-v3`
- TTS: ElevenLabs

### Best speed / convenience setup

- STT: local `base` or Groq
- TTS: Edge

### Best zero-cost setup

- STT: local
- TTS: Edge

## Common failure modes

### "No audio device found"

Install `portaudio`.

### "Bot joins but hears nothing"

Check:
- your Discord user ID is in `DISCORD_ALLOWED_USERS`
- you are not muted
- privileged intents are enabled
- the bot has Connect/Speak permissions

### "It transcribes but does not speak"

Check:
- TTS provider config
- API key / quota for ElevenLabs or OpenAI
- `ffmpeg` install for Edge conversion paths

### "Whisper outputs garbage"

Try:
- quieter environment
- higher `silence_threshold`
- different STT provider/model
- shorter, clearer utterances

### "It works in DMs but not in server channels"

That is often mention policy.

By default, the bot needs an `@mention` in Discord server text channels unless configured otherwise.

## Suggested first-week setup

If you want the shortest path to success:

1. get text Hermes working
2. run `hermes setup tts` to enable voice support
3. use CLI voice mode with local STT + Edge TTS
4. then enable `/voice on` in Telegram or Discord
5. only after that, try Discord VC mode

That progression keeps the debugging surface small.

## Where to read next

- [Voice Mode feature reference](../user-guide/features/voice-mode.md)
- [Messaging Gateway](../user-guide/messaging/index.md)
- [Discord setup](../user-guide/messaging/discord.md)
- [Telegram setup](../user-guide/messaging/telegram.md)
- [Configuration](../user-guide/configuration.mdx)
