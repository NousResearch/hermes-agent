---
title: "Fal Music — Generate music, sound effects and audio scenes via fal.ai"
sidebar_label: "Fal Music"
description: "Generate music, sound effects and audio scenes via fal.ai"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Fal Music

Generate music, sound effects and audio scenes via fal.ai.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/creative/fal-music` |
| Path | `optional-skills/creative/fal-music` |
| Version | `1.0.0` |
| Author | Teknium (@teknium1), Hermes Agent |
| License | MIT |
| Platforms | linux, macos, windows |
| Tags | `music`, `audio`, `sound-effects`, `fal`, `elevenlabs`, `minimax`, `lyria`, `stable-audio`, `ace-step`, `generation` |
| Related skills | [`songwriting-and-ai-music`](../../bundled/creative/creative-songwriting-and-ai-music.md), [`heartmula`](../../optional/creative/creative-heartmula.md) |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# fal-music — hosted music and sound-effect generation

One script, one key, fourteen hosted models. Use this when the user wants an actual
audio file (a track, a jingle, a full song with lyrics, a sound effect) and has no
GPU for `heartmula`. Cloud generation takes
15–120 s and costs from under a cent to about $3 per call (ElevenLabs Music at 5 min);
no local model download.

## When to Use

- "Make me a lofi track / cinematic score / synthpop song with these lyrics"
- Background music or SFX for a video (`hyperframes`, `kanban-video-orchestrator` pipelines)
- A quick sound effect ("door creak", "8-bit coin pickup", "rain loop")
- A short voiced scene: several speakers, effects and ambience timed in one track
  (radio-drama beat, game cutscene line, podcast cold open) — `seed-audio`
- The user has a fal.ai account; any fal key works, saved as `FAL_MUSIC_KEY`

Do NOT use for plain narration of a text (use the `text_to_speech` tool) or for local/offline
generation (use `heartmula`).

## Models

| id | endpoint | length | lyrics | pick it when |
|----|----------|--------|--------|--------------|
| `elevenlabs-music` (default) | `elevenlabs/music/v2.5` | 10–300 s | no (prompt describes vocals) | best general quality, vocal or instrumental, `--seed`; $0.60 / output minute, rounded up |
| `minimax-music-3` | `minimax/music-3` | 1–300 s | yes, `[verse]`/`[chorus]` tags | full songs with your lyrics, WAV out, seedable |
| `minimax-music-2.6` | `fal-ai/minimax-music/v2.6` | model-decided | yes | cheaper MiniMax tier, `--instrumental` flag |
| `lyria3` / `lyria3-pro` | `fal-ai/lyria3[/pro]` | ~30 s fixed | no | Google Lyria clips; prompt + optional `--negative-prompt` |
| `lyria3.5` | `google/lyria-3.5` | model-decided | no | newest Lyria (Sep 2026); prompt only, MP3 + optional lyrics text |
| `mureka-9.6` | `mureka/v9.6/generate/song` | 120–300 s or model-decided | yes (prompt then steers style) | Mureka's newest song model; $0.15 / song with lyrics, $0.50 prompt-only |
| `mureka-9.5` | `mureka/v9.5/generate/song` | 120–300 s or model-decided | yes (prompt then steers style) | previous Mureka tier, same price |
| `mureka-9` | `mureka/v9/generate/song` | model-decided | yes (prompt then steers style) | cheapest vocal songs from your lyrics ($0.045 / song; $0.30 prompt-only) |
| `mureka-9-instrumental` | `mureka/v9/generate/instrumental` | model-decided | no | $0.045 instrumental tracks, prompt ≤ 1,024 chars |
| `stable-audio-3` | `fal-ai/stable-audio-3/medium/text-to-audio` | 1–380 s | no | long instrumentals, licensed training data, `--negative-prompt`, `--seed` |
| `ace-step` | `fal-ai/ace-step` | 5–240 s | yes | cheapest ($0.0002 / s ≈ 83 min per $1); prompt is a comma-separated tag list |
| `seed-audio` | `bytedance/seed-audio-1.5/text-to-audio` | model-decided, up to 6 min | lines quoted in the prompt | voiced scenes: dialogue + SFX + ambience on one timeline, `[0s-3s]` timing marks; $0.15 / output minute |
| `elevenlabs-sfx` | `elevenlabs/sound-effects/v3` | 0.5–30 s | n/a | sound effects (SFX v3, Nov 2026), `--loop` for seamless loops |
| `elevenlabs-sfx-v2` | `fal-ai/elevenlabs/sound-effects/v2` | 0.5–22 s | n/a | previous SFX generation, same knobs |

Prices come from fal's model pages at authoring time and change; `--dry-run` never
bills. Only elevenlabs-music, ace-step, seed-audio and the Mureka entries publish a per-unit price in
fal's model API; the rest bill per fal's dashboard rate card.

## Procedure

1. Set the skill directory at the start of every `terminal` call that uses it (a shell
   variable does not carry over to the next call). Hermes expands `${HERMES_SKILL_DIR}`
   to this skill's installed directory in any profile:
   ```bash
   SKILL_DIR="${HERMES_SKILL_DIR}"
   ```
2. Get an interpreter with the fal SDK. `hermes pm environment` builds (or reuses) an
   isolated one from Hermes's own pinned `fal` extra and prints its Python. Set `PY`
   at the start of every `terminal` call too:
   ```bash
   PY="$(hermes pm environment fal-music --extra fal)"
   test -n "$FAL_MUSIC_KEY" || echo "FAL_MUSIC_KEY missing — https://fal.ai/dashboard/keys"
   ```
   Loading this skill passes the saved `FAL_MUSIC_KEY` to the `terminal` tool. Hermes
   keeps its own `FAL_KEY` out of the terminal, so a user who has only that one saves
   the same key again: `hermes config set FAL_MUSIC_KEY <key>`.
3. Turn the request into a style prompt. Genre, mood, tempo/BPM, instrumentation,
   vocal type, era, and "instrumental" when no vocals are wanted. The
   `songwriting-and-ai-music` skill's craft (structure tags, style painting)
   transfers directly to `--lyrics` / `--prompt` here. For a `seed-audio` scene,
   write a script instead: each speaker's voice and emotion, the exact lines in
   quotes, and the effects, with `[Ns-Ms]` marks. Those marks set the length
   (the model has no `--duration`): a 10 s request ending at `[9s-10s]` came
   back 10.00 s.
4. Preview the payload, then generate:
   ```bash
   "$PY" "$SKILL_DIR/scripts/fal_music.py" --model elevenlabs-music \
     --prompt "warm lofi hip hop, dusty drums, mellow Rhodes, vinyl crackle, 80 BPM" \
     --duration 45 --instrumental --dry-run
   "$PY" "$SKILL_DIR/scripts/fal_music.py" --model elevenlabs-music \
     --prompt "..." --duration 45 --instrumental -o lofi.mp3
   ```
   Lyrics-driven song:
   ```bash
   "$PY" "$SKILL_DIR/scripts/fal_music.py" --model minimax-music-3 \
     --prompt "upbeat synthpop, bright female vocals, 120 BPM" \
     --lyrics $'[verse]\nNeon lights on empty streets\n[chorus]\nRun with me tonight' \
     --duration 90 -o song.wav
   ```
   Voiced scene (Seed Audio 1.5):
   ```bash
   "$PY" "$SKILL_DIR/scripts/fal_music.py" --model seed-audio \
     --prompt "Two speakers. [0s-3s] A tense old man whispers: 'Did you hear that?' [3s-5s] A heavy wooden door creaks open. [5s-9s] A young woman answers nervously: 'It is just the wind, grandpa.' Soft rain ambience throughout." \
     -o scene.mp3
   ```
   Sound effect:
   ```bash
   "$PY" "$SKILL_DIR/scripts/fal_music.py" --model elevenlabs-sfx \
     --prompt "heavy wooden door creaks open slowly, stone hallway reverb" --duration 4 -o door.mp3
   ```
   Give the `terminal` call `timeout=600`: the default 180 s can end a long track or a
   busy queue early. The script prints `queued: request_id=...` and then `generated: <url>`
   on stderr as it goes. If a run is cut off after either line, the job is already
   billed, so do not generate again. Download the URL, or look it up by request ID
   (the endpoint is in the Models table):
   ```bash
   "$PY" -c "import os, fal_client; print(fal_client.SyncClient(key=os.environ['FAL_MUSIC_KEY']).result('<endpoint>', '<request_id>'))"
   ```
5. The script prints JSON with `output`, `url`, and any extra fields the endpoint
   returned (`seed`, `duration`, `lyrics`). `output` is an absolute path; return the file as `MEDIA:<output>`
   and mention the seed when the model returned one so the user can iterate.
6. Iterate by changing one thing at a time (prompt wording, duration, seed). For a
   longer piece than the model allows, generate sections and concatenate with
   ffmpeg (`ffmpeg -f concat -safe 0 -i list.txt -c copy out.mp3`).

## Pitfalls

- **`--duration` is clamped, never rejected** — 500 s on `minimax-music-3` becomes
  300 s. Models with no length knob (`lyria3`, `lyria3.5`, `minimax-music-2.6`) drop it and
  the script prints a `note: ... ignored` line on stderr; the `--list` table shows
  each model's range. `elevenlabs-sfx` without `--duration` lets the model infer
  length from the prompt.
- **`minimax-music-3` requires lyrics**; the script sends `[inst]` when you pass
  none, which makes the track instrumental. Do not pass prose as lyrics — use the
  bracketed structure tags.
- **`seed-audio` is speech-led**: a prompt without quoted lines to speak fails with
  `The prompt must include the complete text to be spoken`. For music-only or
  SFX-only audio pick another model. Its length follows the script; a lead-in
  like "five seconds of music first" was not honored in testing, while
  `[3s-5s]` timing marks between lines were.
- **`ace-step`'s prompt is a tag list** (`"lofi, chill, jazzy piano, 85 bpm"`), not
  a sentence. Sentences still run but steer poorly.
- **ElevenLabs music bills per started minute** — 61 s costs two minutes. Round
  durations down to the minute boundary when cost matters.
- **Copyrighted references** ("sounds like &lt;artist>", song titles) are refused or
  stripped by ElevenLabs and MiniMax; describe the style instead.
- **`fal_client` errors with "User is locked. Reason: Exhausted balance"** means
  the fal account needs a top-up, not a code problem. Surface the message.
- The script only forwards keys each endpoint's OpenAPI schema declares; `--seed`
  on a model without a seed knob is dropped with a stderr note, not an error.

## Verification

- `python fal_music.py --list` prints all fourteen models.
- `--dry-run` shows the exact endpoint + payload before any billable call.
- After generation, `ffprobe -hide_banner out.mp3` reports a duration close to
  the requested one (ElevenLabs/MiniMax may land ±10 %); for `seed-audio`, compare
  against the last timing mark and transcribe to confirm every line was spoken.
